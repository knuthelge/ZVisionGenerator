"""Contract: the text view of a Qwen3.5 or Gemma 4 (12B) multimodal model shares its weights and decodes like it, and Gemma's static cache, whose sliding layers are rings of their window, decodes like a full pass, on the pinned transformers.

The enhancer runs text on a causal LM (``Qwen3_5ForCausalLM`` or ``Gemma4UnifiedForCausalLM``) whose
``model`` and ``lm_head`` are the multimodal model's own modules (see ``_text_view``). This fails when a transformers release
renames those modules or changes what the view needs, or when a static cache stops matching an ordinary decode.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from transformers import Qwen3_5Config  # noqa: E402
from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig  # noqa: E402
from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM, Gemma4UnifiedForConditionalGeneration  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5ForConditionalGeneration  # noqa: E402

from zvisiongenerator.backends.cuda.enhancer_decode import _forward, _prefill, _static_cache  # noqa: E402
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


_GEMMA_TEXT = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 6,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "num_global_key_value_heads": 1,
    "head_dim": 16,
    "global_head_dim": 16,
    "layer_types": ["sliding_attention"] * 2 + ["full_attention"] + ["sliding_attention"] * 2 + ["full_attention"],
    "sliding_window": 4,
    "max_position_embeddings": 256,
}
_GEMMA_VISION = {"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8, "patch_size": 4}


def _gemma_config() -> Gemma4UnifiedConfig:
    return Gemma4UnifiedConfig(text_config={**_GEMMA_TEXT, "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 0}, vision_config=_GEMMA_VISION)


def test_the_gemma_view_shares_the_multimodal_modules_and_generation_config() -> None:
    with torch.device("meta"):
        model = Gemma4UnifiedForConditionalGeneration(_gemma_config())

    view = _text_view(model)

    assert isinstance(view, Gemma4UnifiedForCausalLM)
    assert view.model is model.model.language_model
    assert view.lm_head is model.lm_head
    assert view.generation_config is model.generation_config
    assert {id(parameter) for parameter in view.parameters()} == {id(parameter) for module in (model.model.language_model, model.lm_head) for parameter in module.parameters()}
    assert _uses_graph_decode(view.config.model_type, False, SimpleNamespace(to_diff_dict=dict)) is True


def _stepped_logits(model, config, ids, prompt: int, chunk: int):
    """Return the logits after each token from *prompt* on, the prompt fed *chunk* tokens at a time and then one token per pass."""
    with torch.no_grad():
        cache = _static_cache(config, ids.shape[1], min(chunk, prompt))
        stepped = [_prefill(model, cache, ids[:, :prompt], min(chunk, prompt))]
        stepped += [_forward(model, cache, input_ids=ids[:, i : i + 1]).logits[0, -1] for i in range(prompt, ids.shape[1] - 1)]
    return torch.stack(stepped), cache


# (prompt tokens, chunk): inside the 4-token window; longer than it; more than twice it, with a last chunk shorter than the rest.
@pytest.mark.parametrize(("prompt", "chunk"), [(3, 8), (7, 3), (11, 3), (11, 4), (13, 1)])
def test_a_static_cache_decodes_gemma_past_its_sliding_window_like_a_full_pass(prompt, chunk) -> None:
    """Sliding layers hold a ring of the window, and every position, prompt or generated, still attends to exactly its own window."""
    config = _gemma_config().get_text_config()
    torch.manual_seed(0)
    model = Gemma4UnifiedForCausalLM(config).eval()
    ids = torch.randint(2, 60, (1, 28))

    stepped, cache = _stepped_logits(model, config, ids, prompt, chunk)
    with torch.no_grad():
        full = model(input_ids=ids).logits[0, prompt - 1 : -1]

    assert torch.allclose(stepped, full, atol=1e-4)
    rings = [layer for layer in cache.layers if layer.is_sliding and layer.is_initialized]
    assert rings
    assert all(layer.keys.shape[2] == 4 + min(chunk, prompt) - 1 for layer in rings)
