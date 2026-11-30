"""Run the prompt-enhancer LLM with transformers (CUDA 4-bit via bitsandbytes, else bf16 on CPU)."""

from __future__ import annotations

import logging
import threading
import warnings
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.paths import join_huggingface_revision

if TYPE_CHECKING:
    from zvisiongenerator.downloads.target import DownloadTarget

logger = logging.getLogger(__name__)

_END_TOKEN = "<|im_end|>"
# Subtracted once from the logit of every token already generated in this request; stops songs from repeating a verse.
# transformers runs custom processors before its temperature and top-k warpers.
_PRESENCE_PENALTY = 1.5
# Generation-config keys that leave decoding at transformers' defaults (the app passes temperature and do_sample itself).
_NEUTRAL_GENERATION_KEYS = frozenset({"eos_token_id", "bos_token_id", "pad_token_id", "use_cache", "temperature", "do_sample", "transformers_version", "_from_model_config"})


def _uses_graph_decode(model_type: str | None, repo_quantized: bool, generation_config: Any) -> bool:
    """Return whether the CUDA-graph decode loop applies to this model.

    The loop uses the same sampling as *generate*, though seeded texts differ. It applies only to the measured setup: a
    Qwen3.5 text model whose repo carries no quantization of its own and whose generation config sets no sampling fields.
    Other families can break under capture.
    """
    return model_type == "qwen3_5_text" and not repo_quantized and set(generation_config.to_diff_dict()) <= _NEUTRAL_GENERATION_KEYS


def _load_processor(repo: str, revision: str | None, processor: DownloadTarget | None, tokenizer: Any) -> Any | None:
    """Return the multimodal processor of the enhancer model, or ``None`` when it cannot read images.

    The processor comes from the repo itself. When *processor* is given, the image and video processors come from that
    target's files and the tokenizer and chat template from the repo's own *tokenizer*.

    Args:
        repo: A local folder or a Hugging Face repo id.
        revision: The revision of *repo*, or ``None``.
        processor: The declared target that holds the image and video processor files the repo lacks, or ``None``.
        tokenizer: The repo's tokenizer.

    Returns:
        The processor, or ``None`` when the config has no ``vision_config`` or no processor can be built.
    """
    from transformers import AutoConfig

    try:
        if getattr(AutoConfig.from_pretrained(repo, revision=revision), "vision_config", None) is None:
            return None
        if processor is None:
            from transformers import AutoProcessor

            built = AutoProcessor.from_pretrained(repo, revision=revision)
            return built if getattr(built, "image_processor", None) is not None else None
        from transformers import AutoImageProcessor, AutoVideoProcessor, Qwen3VLProcessor

        source = {"pretrained_model_name_or_path": processor.repo_id, "revision": processor.revision}
        return Qwen3VLProcessor(
            image_processor=AutoImageProcessor.from_pretrained(**source),
            tokenizer=tokenizer,
            video_processor=AutoVideoProcessor.from_pretrained(**source),
            chat_template=tokenizer.chat_template,
        )
    except Exception as exc:  # noqa: BLE001 - a repo whose processor cannot be built is used as a text-only model
        logger.warning("Could not build the image processor of %s; it is used as a text-only model: %s", repo, exc)
        return None


def _text_view(model: Any) -> Any:
    """Return the model text generation runs on: a causal-LM view that shares the weights of a Qwen3.5 multimodal *model*.

    CUDA-graph capture fails on the multimodal model (its 3-D position ids are computed on the host), so Qwen3.5 text
    runs on a ``Qwen3_5ForCausalLM`` built on the meta device whose ``model`` and ``lm_head`` are the multimodal model's
    own modules; it holds no weights of its own. Any other model is returned as it is.
    """
    import torch

    if model.config.model_type != "qwen3_5":
        return model
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    with torch.device("meta"):
        view = Qwen3_5ForCausalLM(model.config.get_text_config())
    view.model = model.model.language_model
    view.lm_head = model.lm_head
    view.generation_config = model.generation_config
    return view.eval()


def _make_stopping_criteria(cancelled: Callable[[], bool] | None) -> Any:
    from transformers import StoppingCriteria, StoppingCriteriaList

    class _CancelCriteria(StoppingCriteria):
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return bool(cancelled is not None and cancelled())

    return StoppingCriteriaList([_CancelCriteria()])


def _make_presence_penalty(prompt_len: int) -> Any:
    """Return a logits processor list that penalises each token generated after the first *prompt_len* ids."""
    from transformers import LogitsProcessor, LogitsProcessorList

    class _PresencePenalty(LogitsProcessor):
        def __call__(self, input_ids: Any, scores: Any) -> Any:
            generated = input_ids[:, prompt_len:]
            if generated.shape[1] == 0:
                return scores
            seen = scores.new_zeros(scores.shape)
            seen.scatter_(1, generated, 1.0)
            return scores - _PRESENCE_PENALTY * seen

    return LogitsProcessorList([_PresencePenalty()])


def _make_text_streamer(tokenizer: Any) -> Any:
    """Return a ``TextStreamer`` that collects finalized text in its ``texts`` list instead of printing it."""
    from transformers import TextStreamer

    class _CollectingStreamer(TextStreamer):
        def __init__(self) -> None:
            super().__init__(tokenizer, skip_special_tokens=True)
            self.texts: list[str] = []

        def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
            if text:
                self.texts.append(text)

    return _CollectingStreamer()


class TransformersPromptEnhancer:
    """A loaded transformers LM that streams chat completions with thinking disabled and, when the model can see, describes images.

    Attributes:
        sees_images: Whether the loaded model reads images (``describe`` works).
    """

    def __init__(self, repo: str, revision: str | None, *, processor: DownloadTarget | None = None) -> None:
        """Load the model of *repo*, as a multimodal model when it can see images.

        Args:
            repo: A local folder or a Hugging Face repo id.
            revision: The revision of *repo*, or ``None``.
            processor: The declared target with the image and video processor files a built-in repo lacks, or ``None``.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        from zvisiongenerator.backends.cuda.driver import cuda_driver_hint

        self.repo = repo
        self.revision = revision
        self.on_cuda = torch.cuda.is_available()
        hint = cuda_driver_hint(self.on_cuda, getattr(torch.version, "cuda", None))
        if hint:
            warnings.warn(f"The prompt enhancer runs on the CPU. {hint}", stacklevel=2)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
            kwargs: dict[str, Any] = {"revision": revision, "dtype": torch.bfloat16}
            if self.on_cuda:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
                kwargs["device_map"] = "cuda"
            self._processor = _load_processor(repo, revision, processor, self._tokenizer)
            self._model = (AutoModelForImageTextToText if self._processor is not None else AutoModelForCausalLM).from_pretrained(repo, **kwargs)
        except Exception as exc:  # noqa: BLE001 - surface any loader failure with the model name
            raise RuntimeError(f"Could not load prompt enhancer model {join_huggingface_revision(repo, revision)}: {exc}") from exc
        self._model.eval()
        self.sees_images = self._processor is not None
        self._text_model = _text_view(self._model) if self.sees_images else self._model
        self._graph_decode = self.on_cuda and _uses_graph_decode(self._text_model.config.model_type, self._model.hf_quantizer.pre_quantized, self._model.generation_config)
        end_id = self._tokenizer.convert_tokens_to_ids(_END_TOKEN)
        if end_id == self._tokenizer.unk_token_id:
            end_id = None
        self._eos_ids = [token for token in {end_id, self._tokenizer.eos_token_id} if isinstance(token, int) and token >= 0]

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int,
        max_tokens: int,
        temperature: float,
        cancelled: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Yield text deltas for *messages*; stop early when *cancelled* returns True."""
        import torch

        if self._text_model is None:
            raise RuntimeError("The prompt enhancer model has been released.")
        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        # The chat template already contains any BOS token; adding special tokens again would duplicate it.
        inputs = self._tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self._text_model.device)
        torch.manual_seed(seed)
        if self._graph_decode:
            yield from self._stream_graph(inputs["input_ids"], max_tokens=max_tokens, temperature=temperature, cancelled=cancelled)
        else:
            yield from self._stream_generate(inputs, max_tokens=max_tokens, temperature=temperature, cancelled=cancelled)

    def _stream_graph(self, input_ids: Any, *, max_tokens: int, temperature: float, cancelled: Callable[[], bool] | None) -> Iterator[str]:
        """Yield text deltas decoded one CUDA-graph replay per token, on the caller's thread."""
        import torch

        from zvisiongenerator.backends.cuda.enhancer_decode import graph_tokens

        streamer = _make_text_streamer(self._tokenizer)

        try:
            for token in graph_tokens(self._text_model, input_ids, max_tokens=max_tokens, temperature=temperature, penalty=_PRESENCE_PENALTY):
                if token in self._eos_ids:
                    break
                streamer.put(torch.tensor([token]))
                yield from streamer.texts
                streamer.texts.clear()
                if cancelled is not None and cancelled():
                    break
            streamer.end()
            yield from streamer.texts
            streamer.texts.clear()
        except Exception as exc:  # noqa: BLE001 - one clear error for any failure on the graph path
            raise RuntimeError(f"Prompt enhancement failed: {exc}") from exc

    def _stream_generate(self, inputs: Any, *, max_tokens: int, temperature: float, cancelled: Callable[[], bool] | None) -> Iterator[str]:
        """Yield text deltas from transformers ``generate`` running on a worker thread."""
        import torch
        from transformers import TextIteratorStreamer

        streamer = TextIteratorStreamer(self._tokenizer, skip_prompt=True, skip_special_tokens=True)
        errors: list[BaseException] = []

        def _run() -> None:
            try:
                with torch.inference_mode():
                    self._text_model.generate(
                        **inputs,
                        max_new_tokens=max_tokens,
                        # Temperature 0 means greedy (as on MLX); transformers rejects sampling at 0.
                        **({"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}),
                        eos_token_id=self._eos_ids or None,
                        pad_token_id=self._pad_token_id(),
                        streamer=streamer,
                        stopping_criteria=_make_stopping_criteria(cancelled),
                        logits_processor=_make_presence_penalty(inputs["input_ids"].shape[1]),
                    )
            except BaseException as exc:  # noqa: BLE001 - re-raised on the consumer thread
                errors.append(exc)
                streamer.end()

        worker = threading.Thread(target=_run, name="ziv-prompt-enhancer", daemon=True)
        worker.start()
        for text in streamer:
            if text:
                yield text
        worker.join()
        if errors:
            raise RuntimeError(f"Prompt enhancement failed: {errors[0]}") from errors[0]

    def _pad_token_id(self) -> int | None:
        """Return the tokenizer's pad id, else the first end token, else ``None``."""
        if self._tokenizer.pad_token_id is not None:
            return self._tokenizer.pad_token_id
        return self._eos_ids[0] if self._eos_ids else None

    def describe(self, image: Any, instruction: str, *, max_tokens: int, cancelled: Callable[[], bool] | None = None) -> str:
        """Return a greedy, thinking-off description of the PIL *image* that follows *instruction*.

        Args:
            image: The PIL image to describe; the caller has already shrunk it.
            instruction: What to say about the image.
            max_tokens: The most new tokens to generate.
            cancelled: Ends the generation early when it returns True.

        Raises:
            RuntimeError: When the model cannot read images, has been released, or the generation fails.
        """
        import torch

        if self._model is None:
            raise RuntimeError("The prompt enhancer model has been released.")
        if self._processor is None:
            raise RuntimeError("This prompt enhancer model cannot read images.")
        messages = [{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": instruction}]}]
        inputs = self._processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True, enable_thinking=False).to(self._model.device)
        try:
            with torch.inference_mode():
                output = self._model.generate(
                    **inputs,
                    do_sample=False,
                    max_new_tokens=max_tokens,
                    eos_token_id=self._eos_ids or None,
                    pad_token_id=self._pad_token_id(),
                    stopping_criteria=_make_stopping_criteria(cancelled),
                )
        except Exception as exc:  # noqa: BLE001 - one clear error for any failure while describing
            raise RuntimeError(f"Describing the image failed: {exc}") from exc
        return self._tokenizer.decode(output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

    def close(self) -> None:
        """Drop the weights and free CUDA cache."""
        from zvisiongenerator.backends.cuda.memory import release_memory

        self._model = None
        self._text_model = None
        self._processor = None
        self._tokenizer = None
        release_memory()
