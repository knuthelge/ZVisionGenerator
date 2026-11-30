"""Contract: the text view of a Qwen3.5 multimodal model shares its weights and decodes like it, on the pinned transformers.

The enhancer runs text on a ``Qwen3_5ForCausalLM`` whose ``model`` and ``lm_head`` are the multimodal model's own modules
(see ``_text_view``). This fails when a transformers release renames those modules or changes what the view needs.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import Qwen3_5Config  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration  # noqa: E402

from zvisiongenerator.backends.cuda.prompt_enhancer import _text_view, _uses_graph_decode  # noqa: E402


def _tiny_config() -> Qwen3_5Config:
    return Qwen3_5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 4,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 16,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25},
        },
        vision_config={"depth": 1, "hidden_size": 16, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32},
    )


@pytest.fixture(scope="module")
def meta_model():
    with torch.device("meta"):
        return Qwen3_5ForConditionalGeneration(_tiny_config())


def test_the_multimodal_model_exposes_the_modules_the_view_shares(meta_model) -> None:
    assert isinstance(meta_model.model.language_model, torch.nn.Module)
    assert isinstance(meta_model.lm_head, torch.nn.Module)
    with torch.device("meta"):
        text_only = Qwen3_5ForCausalLM(meta_model.config.get_text_config())
    assert {name for name, _ in text_only.named_children()} >= {"model", "lm_head"}


def test_the_view_shares_the_multimodal_modules_and_generation_config(meta_model) -> None:
    view = _text_view(meta_model)

    assert isinstance(view, Qwen3_5ForCausalLM)
    assert view.model is meta_model.model.language_model
    assert view.lm_head is meta_model.lm_head
    assert view.generation_config is meta_model.generation_config
    assert view.training is False


def test_the_graph_gate_reads_the_text_config_of_the_view(meta_model) -> None:
    view = _text_view(meta_model)
    neutral = SimpleNamespace(to_diff_dict=dict)

    assert meta_model.config.model_type == "qwen3_5"
    assert view.config.model_type == "qwen3_5_text"
    assert callable(meta_model.generation_config.to_diff_dict)
    assert _uses_graph_decode(view.config.model_type, False, neutral) is True
    assert _uses_graph_decode(meta_model.config.model_type, False, neutral) is False


def test_the_view_holds_no_weights_of_its_own(meta_model) -> None:
    view = _text_view(meta_model)

    shared = {id(parameter) for module in (meta_model.model.language_model, meta_model.lm_head) for parameter in module.parameters()}
    assert {id(parameter) for parameter in view.parameters()} == shared


def test_a_model_of_another_type_is_returned_as_it_is() -> None:
    model = type("Other", (), {"config": type("Config", (), {"model_type": "qwen3_vl"})()})()

    assert _text_view(model) is model


def test_the_view_decodes_text_like_the_multimodal_model() -> None:
    torch.manual_seed(0)
    model = Qwen3_5ForConditionalGeneration(_tiny_config()).eval()
    view = _text_view(model)
    ids = torch.tensor([[3, 4, 5, 6, 7]])

    with torch.no_grad():
        assert torch.equal(model(input_ids=ids).logits, view(input_ids=ids).logits)
        assert model.generate(ids, max_new_tokens=6, do_sample=False).tolist() == view.generate(ids, max_new_tokens=6, do_sample=False).tolist()
