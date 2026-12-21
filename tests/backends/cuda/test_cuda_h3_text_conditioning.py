"""Tests for the H3 transformer's text front end, on a tiny random transformer and the CPU.

The lean forward on the text a front end refined must equal the stock forward that refines the text itself, to the last bit, at every
timestep, with the user LoRAs merged into the token refiner or applied by PEFT to the context embedder.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from tests.backends.cuda._h3_helpers import layout_inputs, lora_factors, rowwise_projections, tiny_layout, tiny_transformer  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3 import lora as h3_lora  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.lean_forward import install_lean_forward  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.text_conditioning import detach_front_end  # noqa: E402

_CPU = torch.device("cpu")
_REFINER_MODULE = "token_refiner.refiner_blocks.0.attn.to_out.0"


def _call(timestep: float = 0.5) -> dict:
    layout = tiny_layout()
    rows = layout.text_tokens + len(layout.audio_indices) + len(layout.video_indices)
    return {**layout_inputs(layout), "timestep": torch.tensor([timestep]), "timestep_indices": torch.zeros(rows, dtype=torch.long), "return_dict": False, **layout.kwargs}


def _forward(transformer, call: dict) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        return transformer(**call)


def _assert_same(got: tuple[torch.Tensor, torch.Tensor], want: tuple[torch.Tensor, torch.Tensor]) -> None:
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def _refined(transformer, call: dict) -> dict:
    """Detach *transformer*'s front end, run it on the call's text, give it the lean forward, and return the call with the refined text."""
    refined = detach_front_end(transformer).refine(call["encoder_hidden_states"], _CPU)
    install_lean_forward(transformer)
    return {**call, "encoder_hidden_states": refined}


def _transformer():
    """Return the tiny transformer with row-wise patch projections and heads, so the lean forward's chunked GEMMs round as the stock ones do."""
    return rowwise_projections(tiny_transformer())


class TestRefinedText:
    def test_every_forward_of_a_clip_takes_the_same_text_and_is_bit_identical_to_one_that_refines_it_itself(self):
        transformer = _transformer()
        reference = _transformer()
        refined = _refined(transformer, _call())

        for timestep in (0.05, 0.5, 0.999, 0.9, 0.4, 0.1):
            call = {"timestep": torch.tensor([timestep])}
            _assert_same(_forward(transformer, {**refined, **call}), _forward(reference, {**_call(), **call}))


class TestDetached:
    def test_the_transformer_keeps_no_weight_of_the_embedder_or_the_refiner(self):
        transformer = tiny_transformer()
        held = {name for name, _ in transformer.named_parameters() if name.startswith(("context_embedder.", "token_refiner."))}
        total = sum(parameter.numel() for parameter in transformer.parameters())
        front = sum(parameter.numel() for name, parameter in transformer.named_parameters() if name in held)
        assert held and front > 0

        detach_front_end(transformer)

        assert sum(parameter.numel() for parameter in transformer.parameters()) == total - front
        assert not [name for name, _ in transformer.named_parameters() if name.startswith(("context_embedder.", "token_refiner."))]

    def test_the_refined_modules_are_not_referenced_after_the_refine_and_a_front_end_refines_once(self):
        front_end = detach_front_end(tiny_transformer())

        front_end.refine(_call()["encoder_hidden_states"], _CPU)

        assert front_end._context_embedder is None and front_end._token_refiner is None
        with pytest.raises(RuntimeError, match="already used"):
            front_end.refine(_call()["encoder_hidden_states"], _CPU)


class TestUserLoras:
    def test_a_lora_merged_into_the_token_refiner_is_in_the_refined_text(self):
        factors = lora_factors({_REFINER_MODULE: (64, 64)}, 4, seed=7)
        call = _call()

        def merged():
            transformer = _transformer()
            h3_lora.merge_refiner(transformer, {module: (down, up, 0.5) for module, (down, up) in factors.items()})
            return transformer

        plain = _forward(_transformer(), call)
        want = _forward(merged(), call)
        assert not torch.equal(plain[0], want[0])  # the merge changes the output

        transformer = merged()
        _assert_same(_forward(transformer, _refined(transformer, call)), want)

    def test_a_peft_adapter_on_the_context_embedder_is_in_the_refined_text(self):
        pytest.importorskip("peft")  # installed on Windows and Linux only
        generator = torch.Generator().manual_seed(3)
        state = {
            "transformer.context_embedder.lora_A.weight": torch.randn(4, 48, generator=generator),
            "transformer.context_embedder.lora_B.weight": torch.randn(64, 4, generator=generator) * 0.5,
        }
        call = _call()

        def adapted():
            transformer = _transformer()
            transformer.load_lora_adapter(state, prefix="transformer", adapter_name="style")
            transformer.set_adapters(["style"], [0.7])
            return transformer

        plain = _forward(_transformer(), call)
        want = _forward(adapted(), call)
        assert not torch.equal(plain[0], want[0])  # the adapter changes the output

        transformer = adapted()
        _assert_same(_forward(transformer, _refined(transformer, call)), want)
