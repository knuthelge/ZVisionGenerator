"""Tests for the macOS prompt enhancer: the mlx-lm text path, the mlx-vlm path and the presence penalty (run without MLX)."""

from __future__ import annotations

import json
import sys
import types
from unittest.mock import MagicMock

import numpy as np
import pytest
from PIL import Image

from zvisiongenerator.backends.mac import prompt_enhancer

_PROMPT = [5, 6, 7]


class _Counts(np.ndarray):
    """A numpy array with MLX's ``.at[index].add(value)``, which accumulates over repeated indices."""

    @property
    def at(self):
        array = self

        class _At:
            def __getitem__(self, index):
                class _Op:
                    @staticmethod
                    def add(value):
                        out = np.array(array, copy=True).view(_Counts)
                        np.add.at(out, index, value)
                        return out

                return _Op()

        return _At()


@pytest.fixture
def fake_mlx(monkeypatch):
    """Install stand-ins for ``mlx.core`` and ``mlx_lm``; ``stream_generate`` records its keyword arguments."""
    mx = types.SimpleNamespace(
        random=types.SimpleNamespace(seed=MagicMock()),
        zeros=lambda shape, dtype: np.zeros(shape, dtype=dtype).view(_Counts),
        minimum=np.minimum,
    )
    mlx_pkg = types.ModuleType("mlx")
    mlx_pkg.core = mx
    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.stream_generate = MagicMock(return_value=iter([types.SimpleNamespace(text="hi")]))
    sample_utils = types.ModuleType("mlx_lm.sample_utils")
    sample_utils.make_sampler = MagicMock(return_value="sampler")
    monkeypatch.setitem(sys.modules, "mlx", mlx_pkg)
    monkeypatch.setitem(sys.modules, "mlx.core", mx)
    monkeypatch.setitem(sys.modules, "mlx_lm", mlx_lm)
    monkeypatch.setitem(sys.modules, "mlx_lm.sample_utils", sample_utils)
    monkeypatch.setattr("zvisiongenerator.backends.mac.memory.release_memory", MagicMock())
    return mlx_lm


def _penalised(processor, generated: list[int], scores: np.ndarray) -> np.ndarray:
    """Run *processor* the way mlx-lm does: once on the prompt, then once after each generated token."""
    processor(np.array(_PROMPT), scores.copy())
    return processor(np.array([*_PROMPT, *generated]), scores.copy())


class TestPresencePenalty:
    def test_generate_passes_the_penalty_to_mlx_lm(self, fake_mlx):
        enhancer = object.__new__(prompt_enhancer.MlxPromptEnhancer)
        enhancer._model = "model"
        enhancer._tokenizer = MagicMock()
        list(enhancer.generate([{"role": "user", "content": "x"}], seed=1, max_tokens=10, temperature=0.7))
        (processor,) = fake_mlx.stream_generate.call_args.kwargs["logits_processors"]
        out = _penalised(processor, [2], np.zeros((1, 8)))
        assert out[0].tolist() == [0, 0, -1.5, 0, 0, 0, 0, 0]

    def test_only_generated_tokens_are_penalised_once_each(self, fake_mlx):
        scores = np.arange(8, dtype=np.float32)[None, :]
        # The prompt holds 5, 6 and 7; the output so far holds 1 three times and 2 once.
        out = _penalised(prompt_enhancer._presence_penalty_processor(1.5), [1, 2, 1, 1], scores)
        expected = scores.copy()
        expected[0, 1] -= 1.5
        expected[0, 2] -= 1.5
        assert np.array_equal(out, expected)

    def test_nothing_is_penalised_before_the_first_token(self, fake_mlx):
        processor = prompt_enhancer._presence_penalty_processor(1.5)
        scores = np.arange(8, dtype=np.float32)[None, :]
        assert np.array_equal(processor(np.array(_PROMPT), scores.copy()), scores)

    def test_each_request_gets_its_own_processor(self, fake_mlx):
        # A processor remembers where its prompt ended, so a second request must not reuse the first one's.
        enhancer = object.__new__(prompt_enhancer.MlxPromptEnhancer)
        enhancer._model = "model"
        enhancer._tokenizer = MagicMock()
        for _ in range(2):
            fake_mlx.stream_generate.return_value = iter([])
            list(enhancer.generate([], seed=1, max_tokens=1, temperature=0.7))
        first, second = (call.kwargs["logits_processors"][0] for call in fake_mlx.stream_generate.call_args_list)
        assert first is not second


_END_ID = 7


def _vlm_tokenizer(eos_ids: list[int], *, end_id: object = _END_ID, unk_id: int | None = 0) -> MagicMock:
    """Return a tokenizer stand-in carrying mlx-vlm's stopping criteria (``eos_token_ids`` and ``add_eos_token_ids``)."""
    criteria = types.SimpleNamespace(eos_token_ids=list(eos_ids))
    criteria.add_eos_token_ids = lambda token_id: criteria.eos_token_ids.append(token_id)
    tokenizer = MagicMock()
    tokenizer.stopping_criteria = criteria
    tokenizer.unk_token_id = unk_id
    tokenizer.convert_tokens_to_ids.return_value = end_id
    return tokenizer


@pytest.fixture
def fake_mlx_vlm(monkeypatch, fake_mlx):
    """Install a stand-in for ``mlx_vlm``; ``stream_generate`` and ``apply_chat_template`` record their calls."""
    mlx_vlm = types.ModuleType("mlx_vlm")
    tokenizer = _vlm_tokenizer([1])
    processor = types.SimpleNamespace(tokenizer=tokenizer)
    model = types.SimpleNamespace(config=types.SimpleNamespace(model_type="qwen3_5"))
    mlx_vlm.load = MagicMock(return_value=(model, processor))
    mlx_vlm.apply_chat_template = MagicMock(return_value="rendered prompt")
    mlx_vlm.stream_generate = MagicMock(side_effect=lambda *a, **k: iter([types.SimpleNamespace(text="a"), types.SimpleNamespace(text=""), types.SimpleNamespace(text="b ")]))
    sample_utils = types.ModuleType("mlx_vlm.sample_utils")
    sample_utils.make_sampler = MagicMock(return_value="vlm sampler")
    mlx_vlm.sample_utils = sample_utils
    monkeypatch.setitem(sys.modules, "mlx_vlm", mlx_vlm)
    monkeypatch.setitem(sys.modules, "mlx_vlm.sample_utils", sample_utils)
    mlx_vlm.model = model
    mlx_vlm.processor = processor
    return mlx_vlm


def _write_config(folder, config: dict) -> str:
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(folder)


def _vision_enhancer(fake_mlx_vlm) -> prompt_enhancer.MlxPromptEnhancer:
    enhancer = object.__new__(prompt_enhancer.MlxPromptEnhancer)
    enhancer.sees_images = True
    enhancer._model = fake_mlx_vlm.model
    enhancer._processor = fake_mlx_vlm.processor
    enhancer._tokenizer = fake_mlx_vlm.processor.tokenizer
    return enhancer


class TestHasVision:
    def test_a_vision_config_means_the_checkpoint_can_see(self, tmp_path):
        repo = _write_config(tmp_path, {"model_type": "qwen3_5", "vision_config": {"depth": 12}})
        assert prompt_enhancer._has_vision(repo, None) is True

    @pytest.mark.parametrize("config", [{"model_type": "qwen3"}, {"model_type": "qwen3", "vision_config": {}}, {"vision_config": None}])
    def test_a_missing_or_empty_vision_config_means_text_only(self, tmp_path, config):
        assert prompt_enhancer._has_vision(_write_config(tmp_path, config), None) is False

    def test_a_hub_repo_reads_its_config_at_the_pinned_revision(self, tmp_path, monkeypatch):
        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"vision_config": {"depth": 1}}), encoding="utf-8")
        download = MagicMock(return_value=str(config_path))
        monkeypatch.setattr("huggingface_hub.hf_hub_download", download)
        assert prompt_enhancer._has_vision("org/model", "abc123") is True
        download.assert_called_once_with("org/model", "config.json", revision="abc123")

    def test_an_unreadable_config_names_the_model(self, tmp_path):
        with pytest.raises(RuntimeError, match=r"Could not read the config of prompt enhancer model"):
            prompt_enhancer._has_vision(str(tmp_path), None)


class TestLoadSelection:
    def test_a_checkpoint_with_vision_loads_once_through_mlx_vlm(self, fake_mlx, fake_mlx_vlm, tmp_path):
        repo = _write_config(tmp_path, {"vision_config": {"depth": 1}})
        fake_mlx.load = MagicMock()
        enhancer = prompt_enhancer.MlxPromptEnhancer(repo, "rev")
        fake_mlx_vlm.load.assert_called_once_with(repo, revision="rev")
        fake_mlx.load.assert_not_called()
        assert enhancer.sees_images is True

    def test_a_text_only_checkpoint_loads_through_mlx_lm(self, fake_mlx, fake_mlx_vlm, tmp_path):
        repo = _write_config(tmp_path, {"model_type": "qwen3"})
        tokenizer = MagicMock()
        tokenizer.convert_tokens_to_ids.return_value = _END_ID
        tokenizer.unk_token_id = 0
        fake_mlx.load = MagicMock(return_value=("lm model", tokenizer))
        enhancer = prompt_enhancer.MlxPromptEnhancer(repo, "rev")
        fake_mlx.load.assert_called_once_with(repo, revision="rev")
        fake_mlx_vlm.load.assert_not_called()
        tokenizer.add_eos_token.assert_called_once_with("<|im_end|>")
        assert enhancer.sees_images is False

    def test_an_mlx_vlm_load_failure_names_the_model(self, fake_mlx_vlm, tmp_path):
        repo = _write_config(tmp_path, {"vision_config": {"depth": 1}})
        fake_mlx_vlm.load.side_effect = ValueError("boom")
        with pytest.raises(RuntimeError, match=r"Could not load prompt enhancer model .*boom"):
            prompt_enhancer.MlxPromptEnhancer(repo, None)

    def test_the_turn_end_token_stops_the_mlx_vlm_path(self, fake_mlx, fake_mlx_vlm, tmp_path):
        repo = _write_config(tmp_path, {"vision_config": {"depth": 1}})
        enhancer = prompt_enhancer.MlxPromptEnhancer(repo, None)
        assert enhancer._tokenizer.stopping_criteria.eos_token_ids == [1, _END_ID]

    def test_a_stop_token_already_registered_is_not_added_twice(self):
        tokenizer = _vlm_tokenizer([1, _END_ID])
        prompt_enhancer._add_end_token_to_stopping_criteria(tokenizer)
        assert tokenizer.stopping_criteria.eos_token_ids == [1, _END_ID]

    @pytest.mark.parametrize("end_id", [0, None, "x"])
    def test_an_unknown_end_token_is_not_registered(self, end_id):
        tokenizer = _vlm_tokenizer([1], end_id=end_id, unk_id=0)
        prompt_enhancer._add_end_token_to_stopping_criteria(tokenizer)
        assert tokenizer.stopping_criteria.eos_token_ids == [1]


class TestVisionText:
    def test_text_runs_through_mlx_vlm_without_an_image(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
        out = list(enhancer.generate(messages, seed=3, max_tokens=50, temperature=0.7))
        assert out == ["a", "b "]
        kwargs = fake_mlx_vlm.stream_generate.call_args.kwargs
        assert kwargs["image"] is None
        assert kwargs["max_tokens"] == 50
        assert kwargs["sampler"] == "vlm sampler"
        fake_mlx_vlm.sample_utils.make_sampler.assert_called_once_with(temp=0.7)
        fake_mlx.stream_generate.assert_not_called()
        sys.modules["mlx.core"].random.seed.assert_called_once_with(3)

    def test_the_prompt_is_rendered_with_thinking_off_and_no_image_slot(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        messages = [{"role": "user", "content": "u"}]
        list(enhancer.generate(messages, seed=1, max_tokens=5, temperature=0.7))
        args, kwargs = fake_mlx_vlm.apply_chat_template.call_args
        assert args == (fake_mlx_vlm.processor, fake_mlx_vlm.model.config, messages)
        assert kwargs == {"add_generation_prompt": True, "num_images": 0, "enable_thinking": False}
        assert fake_mlx_vlm.stream_generate.call_args.args[:3] == (fake_mlx_vlm.model, fake_mlx_vlm.processor, "rendered prompt")

    def test_text_keeps_the_presence_penalty(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        list(enhancer.generate([], seed=1, max_tokens=5, temperature=0.7))
        (processor,) = fake_mlx_vlm.stream_generate.call_args.kwargs["logits_processors"]
        assert _penalised(processor, [2], np.zeros((1, 8)))[0].tolist() == [0, 0, -1.5, 0, 0, 0, 0, 0]

    def test_cancelling_stops_the_stream(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        out = list(enhancer.generate([], seed=1, max_tokens=5, temperature=0.7, cancelled=lambda: True))
        assert out == []

    def test_a_released_model_cannot_generate(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        enhancer.close()
        with pytest.raises(RuntimeError, match="released"):
            list(enhancer.generate([], seed=1, max_tokens=5, temperature=0.7))


class TestDescribe:
    def test_one_pil_image_is_described_greedily(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        image = Image.new("RGB", (4, 4))
        text = enhancer.describe(image, "what is here", max_tokens=160)
        assert text == "ab"
        kwargs = fake_mlx_vlm.stream_generate.call_args.kwargs
        assert kwargs["image"] == [image]
        assert kwargs["image"][0] is image
        assert kwargs["max_tokens"] == 160
        fake_mlx_vlm.sample_utils.make_sampler.assert_called_once_with(temp=0.0)
        assert kwargs["logits_processors"] is None

    def test_the_prompt_carries_one_image_slot_and_thinking_off(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        enhancer.describe(Image.new("RGB", (4, 4)), "what is here", max_tokens=10)
        args, kwargs = fake_mlx_vlm.apply_chat_template.call_args
        assert args[2] == [{"role": "user", "content": "what is here"}]
        assert kwargs["num_images"] == 1
        assert kwargs["enable_thinking"] is False

    def test_cancelling_returns_what_was_written_so_far(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        assert enhancer.describe(Image.new("RGB", (4, 4)), "x", max_tokens=10, cancelled=lambda: True) == ""

    def test_a_text_only_model_cannot_describe(self, fake_mlx):
        enhancer = object.__new__(prompt_enhancer.MlxPromptEnhancer)
        enhancer._model = "model"
        enhancer._tokenizer = MagicMock()
        assert enhancer.sees_images is False
        with pytest.raises(RuntimeError, match="cannot see images"):
            enhancer.describe(Image.new("RGB", (4, 4)), "x", max_tokens=10)

    def test_a_released_model_cannot_describe(self, fake_mlx, fake_mlx_vlm):
        enhancer = _vision_enhancer(fake_mlx_vlm)
        enhancer.close()
        assert enhancer.sees_images is False
        with pytest.raises(RuntimeError, match="released"):
            enhancer.describe(Image.new("RGB", (4, 4)), "x", max_tokens=10)
