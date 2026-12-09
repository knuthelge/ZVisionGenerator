"""Tests for the load, the presence penalty, the decode path choice and image description of the transformers prompt enhancer."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from zvisiongenerator.backends.cuda import prompt_enhancer  # noqa: E402

_PROMPT = [5, 6, 7]


class _TextStreamerStandIn:
    """Hand every put token's decoded text to ``on_finalized_text``, as the real streamer does for a finished word."""

    ends = 0

    def __init__(self, tokenizer, skip_special_tokens=False):
        self.tokenizer = tokenizer

    def put(self, value):
        self.on_finalized_text(self.tokenizer.decode(value.tolist()))

    def end(self):
        _TextStreamerStandIn.ends += 1
        self.on_finalized_text("")


@pytest.fixture
def fake_transformers(monkeypatch):
    """Install a stand-in ``transformers`` module; importing the real one costs seconds and only its base classes are used."""
    module = types.ModuleType("transformers")
    module.LogitsProcessor = type("LogitsProcessor", (), {})
    module.LogitsProcessorList = list
    module.StoppingCriteria = type("StoppingCriteria", (), {})
    module.StoppingCriteriaList = list
    module.TextIteratorStreamer = MagicMock()
    module.TextStreamer = _TextStreamerStandIn
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=MagicMock())
    module.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=MagicMock())
    module.AutoModelForImageTextToText = types.SimpleNamespace(from_pretrained=MagicMock())
    module.AutoConfig = types.SimpleNamespace(from_pretrained=MagicMock(return_value=types.SimpleNamespace(vision_config=None)))
    module.AutoProcessor = types.SimpleNamespace(from_pretrained=MagicMock())
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


@pytest.fixture
def enhancer_and_model(fake_transformers, monkeypatch):
    """A prompt enhancer over a mocked tokenizer and model; the prompt is three tokens long."""
    tokenizer = MagicMock()
    tokenizer.convert_tokens_to_ids.return_value = 7
    tokenizer.eos_token_id = 3
    tokenizer.unk_token_id = 0
    tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([_PROMPT])}
    model = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    fake_transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    fake_transformers.AutoModelForCausalLM.from_pretrained.return_value = model
    return prompt_enhancer.TransformersPromptEnhancer("owner/repo", None), model


def _processor():
    (processor,) = prompt_enhancer._make_presence_penalty(len(_PROMPT))
    return processor


class TestPresencePenalty:
    def test_generate_passes_the_penalty_to_the_model(self, enhancer_and_model):
        enhancer, model = enhancer_and_model
        list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.7))
        processors = model.generate.call_args.kwargs["logits_processor"]
        assert len(processors) == 1
        # A token generated once is lowered by the penalty while the prompt is untouched.
        input_ids = torch.tensor([[*_PROMPT, 2]])
        assert processors[0](input_ids, torch.zeros(1, 8))[0].tolist() == [0, 0, -1.5, 0, 0, 0, 0, 0]

    def test_only_generated_tokens_are_penalised_once_each(self):
        scores = torch.arange(8, dtype=torch.float32).unsqueeze(0)
        # The prompt holds 5, 6 and 7; the output so far holds 1 three times and 2 once.
        input_ids = torch.tensor([[*_PROMPT, 1, 2, 1, 1]])
        out = _processor()(input_ids, scores.clone())
        expected = scores.clone()
        expected[0, 1] -= 1.5
        expected[0, 2] -= 1.5
        assert torch.equal(out, expected)

    def test_prompt_tokens_repeated_in_the_output_are_penalised(self):
        out = _processor()(torch.tensor([[*_PROMPT, 5]]), torch.zeros(1, 8))
        assert out[0].tolist() == [0, 0, 0, 0, 0, -1.5, 0, 0]

    def test_nothing_is_penalised_before_the_first_token(self):
        scores = torch.randn(1, 8)
        assert torch.equal(_processor()(torch.tensor([_PROMPT]), scores.clone()), scores)


_PINNED_DIFF = {"_from_model_config": True, "eos_token_id": 248044, "transformers_version": "5.21.0", "use_cache": True}


def _generation_config(**diff):
    return types.SimpleNamespace(to_diff_dict=lambda: {**_PINNED_DIFF, **diff})


class TestGraphDecodeGate:
    @pytest.mark.parametrize("model_type", ["qwen3_5_text", "gemma4_unified_text"])
    def test_pinned_models_use_the_graph(self, model_type):
        assert prompt_enhancer._uses_graph_decode(model_type, False, _generation_config()) is True

    def test_top_k_top_p_and_suppressed_tokens_of_the_repo_are_applied_by_the_graph(self):
        config = _generation_config(top_k=64, top_p=0.95, suppress_tokens=[7, 8], temperature=1.0, do_sample=True)
        assert prompt_enhancer._uses_graph_decode("gemma4_unified_text", False, config) is True

    def test_other_repo_sampling_settings_keep_generate(self):
        assert prompt_enhancer._uses_graph_decode("qwen3_5_text", False, _generation_config(repetition_penalty=1.1)) is False
        assert prompt_enhancer._uses_graph_decode("gemma4_unified_text", False, _generation_config(min_p=0.05)) is False

    def test_other_model_types_and_quantized_repos_keep_generate(self):
        assert prompt_enhancer._uses_graph_decode("qwen3_5", False, _generation_config()) is False
        assert prompt_enhancer._uses_graph_decode("gemma4_unified", False, _generation_config()) is False
        assert prompt_enhancer._uses_graph_decode("qwen3_5_text", True, _generation_config()) is False


class TestGraphSampling:
    def test_the_repo_settings_become_the_arguments_of_the_graph_decode(self):
        config = _generation_config(top_k=64, top_p=0.95, suppress_tokens=[7, 8], temperature=1.0)
        assert prompt_enhancer._graph_sampling(config) == {"top_k": 64, "top_p": 0.95, "suppress": [7, 8]}

    def test_a_repo_without_them_leaves_the_decode_defaults(self):
        assert prompt_enhancer._graph_sampling(_generation_config()) == {}


def _graph_tokens(tokens, pulled):
    def fake(*args, **kwargs):
        for token in tokens:
            pulled.append(token)
            yield token

    return fake


def _use_graph(enhancer, monkeypatch, tokens, pulled):
    enhancer._graph_decode = True
    enhancer._tokenizer.decode.side_effect = lambda ids: "".join(chr(96 + i) for i in ids)
    monkeypatch.setattr("zvisiongenerator.backends.cuda.enhancer_decode.graph_tokens", _graph_tokens(tokens, pulled))


class TestGraphStreaming:
    def test_the_generation_config_sampling_is_passed_to_the_decode(self, enhancer_and_model, monkeypatch):
        enhancer, model = enhancer_and_model
        model.generation_config = _generation_config(top_k=64, top_p=0.95, suppress_tokens=[7])
        received = {}

        def fake(*args, **kwargs):
            received.update(kwargs)
            yield 1

        enhancer._graph_decode = True
        enhancer._tokenizer.decode.side_effect = lambda ids: "a"
        monkeypatch.setattr("zvisiongenerator.backends.cuda.enhancer_decode.graph_tokens", fake)
        list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.7))
        assert (received["top_k"], received["top_p"], received["suppress"]) == (64, 0.95, [7])
        assert (received["temperature"], received["penalty"]) == (0.7, prompt_enhancer._PRESENCE_PENALTY)

    def test_eos_ends_the_stream_without_being_passed_on(self, enhancer_and_model, monkeypatch):
        enhancer, model = enhancer_and_model
        pulled: list[int] = []
        _TextStreamerStandIn.ends = 0
        _use_graph(enhancer, monkeypatch, [1, 2, 7, 4], pulled)
        deltas = list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.7))
        assert "".join(deltas) == "ab"
        assert pulled == [1, 2, 7]
        assert _TextStreamerStandIn.ends == 1
        model.generate.assert_not_called()

    def test_cancel_stops_after_the_token_that_saw_it(self, enhancer_and_model, monkeypatch):
        enhancer, _ = enhancer_and_model
        pulled: list[int] = []
        _use_graph(enhancer, monkeypatch, [1, 2, 4], pulled)
        deltas = list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.7, cancelled=lambda: len(pulled) >= 2))
        assert "".join(deltas) == "ab"
        assert pulled == [1, 2]

    def test_a_decode_failure_is_raised_without_falling_back_to_generate(self, enhancer_and_model, monkeypatch):
        enhancer, model = enhancer_and_model
        boom = RuntimeError("CUDA out of memory")

        def failing(*args, **kwargs):
            yield 1
            raise boom

        enhancer._graph_decode = True
        enhancer._tokenizer.decode.side_effect = lambda ids: "a"
        monkeypatch.setattr("zvisiongenerator.backends.cuda.enhancer_decode.graph_tokens", failing)
        with pytest.raises(RuntimeError) as caught:
            list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.7))
        assert caught.value.__cause__ is boom
        model.generate.assert_not_called()


def _vision_config(fake_transformers):
    fake_transformers.AutoConfig.from_pretrained.return_value = types.SimpleNamespace(vision_config=object())


@pytest.fixture
def vision_parts(fake_transformers, monkeypatch):
    """A tokenizer, a multimodal model and a stand-in text view, wired into the fake ``transformers`` and the CPU load path."""
    tokenizer = MagicMock()
    tokenizer.convert_tokens_to_ids.return_value = 7
    tokenizer.eos_token_id = 3
    tokenizer.unk_token_id = 0
    tokenizer.pad_token_id = 1
    model = MagicMock()
    view = MagicMock()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.version, "cuda", None)
    monkeypatch.setattr(prompt_enhancer, "_text_view", lambda mm: view)
    fake_transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
    fake_transformers.AutoModelForImageTextToText.from_pretrained.return_value = model
    _vision_config(fake_transformers)
    return types.SimpleNamespace(tokenizer=tokenizer, model=model, view=view, transformers=fake_transformers)


class TestLoad:
    def test_a_repo_with_vision_loads_multimodal_and_runs_text_on_the_view(self, vision_parts):
        vision_parts.transformers.AutoProcessor.from_pretrained.return_value = MagicMock()
        enhancer = prompt_enhancer.TransformersPromptEnhancer("owner/repo", "rev")
        assert enhancer.sees_images is True
        assert enhancer._model is vision_parts.model
        assert enhancer._text_model is vision_parts.view
        vision_parts.transformers.AutoModelForImageTextToText.from_pretrained.assert_called_once()
        vision_parts.transformers.AutoModelForCausalLM.from_pretrained.assert_not_called()

    def test_the_multimodal_load_keeps_todays_kwargs(self, vision_parts):
        prompt_enhancer.TransformersPromptEnhancer("owner/repo", "rev")
        args, kwargs = vision_parts.transformers.AutoModelForImageTextToText.from_pretrained.call_args
        assert args == ("owner/repo",)
        assert kwargs == {"revision": "rev", "dtype": torch.bfloat16}

    def test_the_gate_reads_the_text_config_and_the_multimodal_generation_config(self, vision_parts, monkeypatch):
        seen = {}

        def gate(model_type, repo_quantized, generation_config):
            seen.update(model_type=model_type, quantized=repo_quantized, generation_config=generation_config)
            return True

        monkeypatch.setattr(prompt_enhancer, "_uses_graph_decode", gate)
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.version, "cuda", "12.8")
        vision_parts.transformers.BitsAndBytesConfig = MagicMock()
        vision_parts.view.config.model_type = "qwen3_5_text"
        vision_parts.model.hf_quantizer.pre_quantized = False
        enhancer = prompt_enhancer.TransformersPromptEnhancer("owner/repo", None)
        assert enhancer._graph_decode is True
        assert seen == {"model_type": "qwen3_5_text", "quantized": False, "generation_config": vision_parts.model.generation_config}

    def test_a_repo_without_vision_loads_text_only(self, fake_transformers, monkeypatch):
        model = MagicMock()
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        monkeypatch.setattr(torch.version, "cuda", None)
        fake_transformers.AutoModelForCausalLM.from_pretrained.return_value = model
        enhancer = prompt_enhancer.TransformersPromptEnhancer("owner/repo", None)
        assert enhancer.sees_images is False
        assert enhancer._model is model
        assert enhancer._text_model is model
        fake_transformers.AutoModelForImageTextToText.from_pretrained.assert_not_called()
        with pytest.raises(RuntimeError, match="cannot read images"):
            enhancer.describe(object(), "x", max_tokens=5)

    def test_a_vision_repo_whose_processor_cannot_be_built_loads_text_only(self, vision_parts):
        vision_parts.transformers.AutoProcessor.from_pretrained.side_effect = OSError("no preprocessor_config.json")
        enhancer = prompt_enhancer.TransformersPromptEnhancer("owner/repo", None)
        assert enhancer.sees_images is False
        vision_parts.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once()
        vision_parts.transformers.AutoModelForImageTextToText.from_pretrained.assert_not_called()

    def test_a_processor_that_cannot_be_built_is_logged_with_the_model_and_the_reason(self, vision_parts, caplog):
        vision_parts.transformers.AutoProcessor.from_pretrained.side_effect = OSError("no preprocessor_config.json")
        with caplog.at_level("WARNING", logger=prompt_enhancer.logger.name):
            assert prompt_enhancer._load_processor("owner/repo", None) is None
        assert [(record.levelname, "owner/repo" in record.getMessage(), "no preprocessor_config.json" in record.getMessage()) for record in caplog.records] == [("WARNING", True, True)]

    def test_a_processor_that_is_only_a_tokenizer_counts_as_none(self, vision_parts):
        vision_parts.transformers.AutoProcessor.from_pretrained.return_value = types.SimpleNamespace(image_processor=None)
        assert prompt_enhancer._load_processor("owner/repo", None) is None


class TestStopTokens:
    def _stops(self, vision_parts, *, generation_eos, end_id, eos, unk=99):
        vision_parts.tokenizer.convert_tokens_to_ids.return_value = end_id
        vision_parts.tokenizer.unk_token_id = unk
        vision_parts.tokenizer.eos_token_id = eos
        vision_parts.model.generation_config.eos_token_id = generation_eos
        return sorted(prompt_enhancer.TransformersPromptEnhancer("owner/repo", None)._eos_ids)

    def test_the_turn_end_of_a_model_generation_config_stops_it(self, vision_parts):
        assert self._stops(vision_parts, generation_eos=[1, 106, 50], end_id=3, eos=1, unk=3) == [1, 50, 106]

    def test_a_single_generation_eos_id_counts(self, vision_parts):
        assert self._stops(vision_parts, generation_eos=248044, end_id=7, eos=7) == [7, 248044]

    def test_a_missing_generation_eos_changes_nothing(self, vision_parts):
        assert self._stops(vision_parts, generation_eos=None, end_id=7, eos=3) == [3, 7]


class TestLoadProcessor:
    def test_a_repo_without_vision_config_has_no_processor(self, fake_transformers):
        assert prompt_enhancer._load_processor("owner/repo", None) is None
        fake_transformers.AutoProcessor.from_pretrained.assert_not_called()

    def test_the_repo_builds_its_own_processor_at_its_revision(self, fake_transformers):
        _vision_config(fake_transformers)
        built = MagicMock()
        fake_transformers.AutoProcessor.from_pretrained.return_value = built
        assert prompt_enhancer._load_processor("owner/repo", "rev") is built
        fake_transformers.AutoProcessor.from_pretrained.assert_called_once_with("owner/repo", revision="rev")


class TestDescribe:
    def _enhancer(self, vision_parts):
        vision_parts.transformers.AutoProcessor.from_pretrained.return_value = MagicMock()
        enhancer = prompt_enhancer.TransformersPromptEnhancer("owner/repo", None)
        inputs = MagicMock()
        inputs.__getitem__.side_effect = lambda key: torch.tensor([[5, 6, 7]])
        enhancer._processor.apply_chat_template.return_value.to.return_value = inputs
        vision_parts.model.generate.return_value = torch.tensor([[5, 6, 7, 11, 12]])
        vision_parts.tokenizer.decode.return_value = "  a bearded man  "
        return enhancer, inputs

    def test_the_prompt_holds_the_image_and_the_instruction_with_thinking_off(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        image = object()
        enhancer.describe(image, "Describe it.", max_tokens=160)
        args, kwargs = enhancer._processor.apply_chat_template.call_args
        assert args == ([{"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "Describe it."}]}],)
        assert kwargs == {"tokenize": True, "return_dict": True, "return_tensors": "pt", "add_generation_prompt": True, "enable_thinking": False}

    def test_the_floating_point_inputs_are_cast_to_bf16_for_a_model_whose_weights_are_quantized(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        enhancer.describe(object(), "x", max_tokens=160)
        enhancer._processor.apply_chat_template.return_value.to.assert_called_once_with(vision_parts.model.device, torch.bfloat16)

    def test_decoding_is_greedy_with_the_end_tokens_and_runs_on_the_multimodal_model(self, vision_parts):
        enhancer, inputs = self._enhancer(vision_parts)
        enhancer.describe(object(), "x", max_tokens=160, cancelled=lambda: False)
        vision_parts.model.generate.assert_called_once()
        kwargs = vision_parts.model.generate.call_args.kwargs
        assert kwargs["do_sample"] is False
        assert kwargs["max_new_tokens"] == 160
        assert sorted(kwargs["eos_token_id"]) == [3, 7]
        assert kwargs["pad_token_id"] == 1
        assert len(kwargs["stopping_criteria"]) == 1
        vision_parts.view.generate.assert_not_called()

    def test_only_the_new_tokens_are_decoded_and_the_text_is_stripped(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        assert enhancer.describe(object(), "x", max_tokens=160) == "a bearded man"
        (new_tokens,) = vision_parts.tokenizer.decode.call_args.args
        assert new_tokens.tolist() == [11, 12]
        assert vision_parts.tokenizer.decode.call_args.kwargs == {"skip_special_tokens": True}

    def test_the_stopping_criteria_follow_cancelled(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        enhancer.describe(object(), "x", max_tokens=160, cancelled=lambda: True)
        (criteria,) = vision_parts.model.generate.call_args.kwargs["stopping_criteria"]
        assert criteria(torch.tensor([[1]]), None) is True

    def test_a_generation_failure_is_one_runtime_error(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        boom = RuntimeError("CUDA out of memory")
        vision_parts.model.generate.side_effect = boom
        with pytest.raises(RuntimeError, match="Describing the image failed") as caught:
            enhancer.describe(object(), "x", max_tokens=160)
        assert caught.value.__cause__ is boom

    def test_a_released_enhancer_cannot_describe_or_generate(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        enhancer.close()
        with pytest.raises(RuntimeError, match="released"):
            enhancer.describe(object(), "x", max_tokens=5)
        with pytest.raises(RuntimeError, match="released"):
            list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=5, temperature=0.7))

    def test_text_generation_runs_on_the_view(self, vision_parts):
        enhancer, _ = self._enhancer(vision_parts)
        vision_parts.tokenizer.return_value.to.return_value = {"input_ids": torch.tensor([_PROMPT])}
        list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.0))
        vision_parts.view.generate.assert_called_once()
        vision_parts.model.generate.assert_not_called()
