"""Run the prompt-enhancer LLM on Apple Silicon with mlx-vlm (checkpoints that can see) or mlx-lm (text only)."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.utils.paths import join_huggingface_revision

if TYPE_CHECKING:
    from PIL import Image

_UNSUPPORTED_TYPE_RE = re.compile(r"Model type (\S+) not supported")
_END_TOKEN = "<|im_end|>"
# Subtracted once from the logit of every token already generated in this request; stops songs from repeating a verse.
_PRESENCE_PENALTY = 1.5


def _presence_penalty_processor(penalty: float) -> Callable[[Any, Any], Any]:
    """Return a logits processor that subtracts *penalty* once from each token generated so far.

    mlx-lm and mlx-vlm call it the same way: on the raw logits before the sampler applies temperature, as the CUDA processor does.

    mlx-lm's own presence penalty looks at a sliding window that includes the prompt, so it cannot be used here. The
    processor sees the whole token history on every call; its first call holds only the prompt and fixes where
    generated tokens begin.
    """
    prompt_len: int | None = None

    def processor(tokens: Any, logits: Any) -> Any:
        nonlocal prompt_len
        import mlx.core as mx

        if prompt_len is None:
            prompt_len = len(tokens)
            return logits
        generated = tokens[prompt_len:]
        # Counting then clamping to 1 penalises a repeated token once, not once per occurrence.
        counts = mx.zeros((logits.shape[-1],), dtype=logits.dtype).at[generated].add(1)
        return logits - penalty * mx.minimum(counts, 1)

    return processor


def _load(repo: str, revision: str | None) -> tuple[Any, Any]:
    """Load *repo* with mlx-lm, retrying once for ``*_text`` model types mlx-lm does not register."""
    from mlx_lm import load

    try:
        return load(repo, revision=revision)
    except ValueError as exc:
        match = _UNSUPPORTED_TYPE_RE.search(str(exc))
        if match is None or not match.group(1).endswith("_text"):
            raise RuntimeError(f"Could not load prompt enhancer model {join_huggingface_revision(repo, revision)}: {exc}") from exc
        base_type = match.group(1).removesuffix("_text")
        try:
            return load(repo, revision=revision, model_config={"model_type": base_type})
        except Exception as retry_exc:  # noqa: BLE001 - surface any loader failure with the model name
            raise RuntimeError(f"Could not load prompt enhancer model {join_huggingface_revision(repo, revision)} (also tried model type '{base_type}'): {retry_exc}") from retry_exc
    except Exception as exc:  # noqa: BLE001 - surface any loader failure with the model name
        raise RuntimeError(f"Could not load prompt enhancer model {join_huggingface_revision(repo, revision)}: {exc}") from exc


def _has_vision(repo: str, revision: str | None) -> bool:
    """Report whether the checkpoint's ``config.json`` declares a vision tower (a non-empty ``vision_config``)."""
    folder = Path(repo)
    try:
        if folder.is_dir():
            config_path = folder / "config.json"
        else:
            from huggingface_hub import hf_hub_download

            config_path = Path(hf_hub_download(repo, "config.json", revision=revision))
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - surface any read failure with the model name
        raise RuntimeError(f"Could not read the config of prompt enhancer model {join_huggingface_revision(repo, revision)}: {exc}") from exc
    # Mirrors mlx-vlm's own test for a text-only checkpoint, which treats an empty ``vision_config`` as absent.
    return config.get("vision_config") not in (None, {})


def _load_vlm(repo: str, revision: str | None) -> tuple[Any, Any]:
    """Load *repo* with mlx-vlm, which returns the model and its processor."""
    from mlx_vlm import load

    try:
        return load(repo, revision=revision)
    except Exception as exc:  # noqa: BLE001 - surface any loader failure with the model name
        raise RuntimeError(f"Could not load prompt enhancer model {join_huggingface_revision(repo, revision)}: {exc}") from exc


def _add_end_token_to_stopping_criteria(tokenizer: Any) -> None:
    """Make *tokenizer*'s mlx-vlm stopping criteria end on ``<|im_end|>``, as the mlx-lm path does with ``add_eos_token``.

    mlx-vlm seeds the criteria from the model config's ``eos_token_id`` only, which for ChatML checkpoints can omit the turn-end token.
    """
    criteria = getattr(tokenizer, "stopping_criteria", None)
    end_id = tokenizer.convert_tokens_to_ids(_END_TOKEN)
    if criteria is None or not isinstance(end_id, int) or end_id == getattr(tokenizer, "unk_token_id", None):
        return
    if end_id not in criteria.eos_token_ids:
        criteria.add_eos_token_ids(end_id)


class MlxPromptEnhancer:
    """A loaded chat model that streams completions with thinking disabled.

    A checkpoint with a vision tower loads once through mlx-vlm and serves both text and image descriptions
    (``sees_images`` is True); any other checkpoint loads through mlx-lm and only writes text.
    """

    # Class defaults keep an instance without a loaded model well-defined (and let tests build one without loading).
    sees_images: bool = False
    _processor: Any = None

    def __init__(self, repo: str, revision: str | None) -> None:
        self.repo = repo
        self.revision = revision
        self.sees_images = _has_vision(repo, revision)
        if self.sees_images:
            self._model, self._processor = _load_vlm(repo, revision)
            self._tokenizer = getattr(self._processor, "tokenizer", self._processor)
            _add_end_token_to_stopping_criteria(self._tokenizer)
            return
        self._model, self._tokenizer = _load(repo, revision)
        # ChatML models (Qwen) end turns with <|im_end|>; other tokenizers map it to unk (or nothing), and
        # registering unk as a stop token would cut rewrites short.
        end_id = self._tokenizer.convert_tokens_to_ids(_END_TOKEN)
        if isinstance(end_id, int) and end_id != getattr(self._tokenizer, "unk_token_id", None):
            self._tokenizer.add_eos_token(_END_TOKEN)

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
        import mlx.core as mx

        from zvisiongenerator.backends.mac.memory import release_memory

        if self._model is None:
            raise RuntimeError("The prompt enhancer model has been released.")
        # A previous image/video pass leaves its buffers in MLX's cache; return them so a tight fit has room to generate.
        release_memory()
        mx.random.seed(seed)
        if self._processor is None:
            responses = self._text_responses(messages, max_tokens, temperature)
        else:
            responses = self._vlm_responses(messages, None, max_tokens, temperature, penalise=True)
        for response in responses:
            if cancelled is not None and cancelled():
                return
            if response.text:
                yield response.text

    def describe(
        self,
        image: Image.Image,
        instruction: str,
        *,
        max_tokens: int,
        cancelled: Callable[[], bool] | None = None,
    ) -> str:
        """Return the model's description of *image* for *instruction*; greedy, thinking off.

        Raises:
            RuntimeError: If the model cannot see images or has been released.
        """
        from zvisiongenerator.backends.mac.memory import release_memory

        if self._model is None:
            raise RuntimeError("The prompt enhancer model has been released.")
        if self._processor is None:
            raise RuntimeError("The prompt enhancer model cannot see images.")
        release_memory()
        messages = [{"role": "user", "content": instruction}]
        pieces: list[str] = []
        for response in self._vlm_responses(messages, [image], max_tokens, 0.0, penalise=False):
            if cancelled is not None and cancelled():
                break
            pieces.append(response.text)
        return "".join(pieces).strip()

    def close(self) -> None:
        """Drop the weights and return MLX's buffer cache to the system."""
        from zvisiongenerator.backends.mac.memory import release_memory

        self._model = None
        self._tokenizer = None
        self._processor = None
        self.sees_images = False
        release_memory()

    def _text_responses(self, messages: list[dict[str, str]], max_tokens: int, temperature: float) -> Iterator[Any]:
        """Stream *messages* through mlx-lm."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler

        prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        return stream_generate(
            self._model,
            self._tokenizer,
            prompt,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=temperature),
            logits_processors=[_presence_penalty_processor(_PRESENCE_PENALTY)],
        )

    def _vlm_responses(
        self,
        messages: list[dict[str, str]],
        images: list[Image.Image] | None,
        max_tokens: int,
        temperature: float,
        *,
        penalise: bool,
    ) -> Iterator[Any]:
        """Stream *messages* through mlx-vlm with *images* (None for a text-only request)."""
        from mlx_vlm import apply_chat_template, stream_generate
        from mlx_vlm.sample_utils import make_sampler

        prompt = apply_chat_template(
            self._processor,
            self._model.config,
            messages,
            add_generation_prompt=True,
            num_images=len(images or ()),
            enable_thinking=False,
        )
        return stream_generate(
            self._model,
            self._processor,
            prompt,
            image=images,
            max_tokens=max_tokens,
            sampler=make_sampler(temp=temperature),
            logits_processors=[_presence_penalty_processor(_PRESENCE_PENALTY)] if penalise else None,
        )
