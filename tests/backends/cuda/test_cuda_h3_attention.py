"""Tests for the H3 INT8 attention processor and its install, with a fake comfy-kitchen and no GPU.

The fake ``int8_attention`` is SDPA on ``[B, H, S, D]``, so the processor must equal diffusers' stock one exactly; a wrong layout
or a wrong scale would show. CI runs on macOS, where comfy-kitchen is not installed, so the module is always injected. The fake
prequantize step keeps copies of the tensors it is given and the fake attend step is SDPA over them: what these tests can show is the
processor's own order of operations and that it lets go of the bfloat16 tensors before the kernel; the kernels' bits are the GPU's.
"""

from __future__ import annotations

import gc
import re
import sys
import weakref
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Attention, MiniMaxH3AttnProcessor, _apply_rotary_emb  # noqa: E402
from tests.backends.cuda._h3_helpers import layout_inputs, tiny_layout, tiny_transformer  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3 import backend as h3_backend  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3 import stored_copy, text_conditioning  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.attention import Int8AttnProcessor, _rotate_in_place, install_int8_attention  # noqa: E402

_DEVICE = torch.device("cpu")
_EXT_ERROR = "Extension file not found: _C.so"
_WARNING_PREFIX = "MiniMax H3 is using its standard attention"


def _fake_comfy_kitchen(monkeypatch: pytest.MonkeyPatch, *, available: bool = True, ext_error: str | None = None) -> SimpleNamespace:
    """Inject a comfy-kitchen whose ``int8_attention`` is SDPA, and return its call record."""
    record = SimpleNamespace(calls=[], prequantized=[], attended=[])

    def int8_attention(q, k, v, *, scale=None, attn_mask=None):
        record.calls.append({"shape": tuple(q.shape), "scale": scale, "attn_mask": attn_mask})
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)

    def prequantize(q, k, v, *, scale=None, attn_mask=None):
        record.prequantized.append({"shape": tuple(q.shape), "scale": scale, "attn_mask": attn_mask, "bases": [weakref.ref(t._base if t._base is not None else t) for t in (q, k, v)]})
        return SimpleNamespace(q=q.clone(), k=k.clone(), v=v.clone(), scale=scale, attn_mask=attn_mask)

    def attend(quantized):
        record.attended.append([ref() is None for ref in record.prequantized[-1]["bases"]])  # were the three inputs freed by now?
        return torch.nn.functional.scaled_dot_product_attention(quantized.q, quantized.k, quantized.v, attn_mask=quantized.attn_mask, scale=quantized.scale)

    package = ModuleType("comfy_kitchen")
    package.int8_attention = int8_attention
    package.prequantize_int8_attention = prequantize
    package.int8_attention_from_prequantized = attend
    package.int8_attention_is_available = lambda device=None: available
    cuda = ModuleType("comfy_kitchen.backends.cuda")
    cuda._EXT_ERROR = ext_error
    monkeypatch.setitem(sys.modules, "comfy_kitchen", package)
    monkeypatch.setitem(sys.modules, "comfy_kitchen.backends", ModuleType("comfy_kitchen.backends"))
    monkeypatch.setitem(sys.modules, "comfy_kitchen.backends.cuda", cuda)
    return record


def _layer(*, fused: bool = False) -> MiniMaxH3Attention:
    torch.manual_seed(0)
    layer = MiniMaxH3Attention(hidden_size=64, heads=2, dim_head=32).eval()
    if fused:
        layer.fuse_projections()
    return layer


def _rotary(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    angles = torch.randn(rows, 16, generator=torch.Generator().manual_seed(5))
    return angles.cos(), angles.sin()


# --- the processor ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("rotary", [False, True])
def test_the_processor_equals_the_stock_one(monkeypatch: pytest.MonkeyPatch, fused: bool, rotary: bool) -> None:
    record = _fake_comfy_kitchen(monkeypatch)
    layer = _layer(fused=fused)
    hidden = torch.randn(1, 9, 64, generator=torch.Generator().manual_seed(1))
    rotary_emb = _rotary(9) if rotary else None
    with torch.no_grad():
        want = layer(hidden, rotary_emb)
        layer.set_processor(Int8AttnProcessor(sys.modules["comfy_kitchen"].int8_attention))
        got = layer(hidden, rotary_emb)
    assert torch.allclose(got, want, atol=1e-6)
    assert record.calls == [{"shape": (1, 2, 9, 32), "scale": None, "attn_mask": None}]


def test_the_processor_forwards_a_mask_to_the_kernel(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _fake_comfy_kitchen(monkeypatch)
    layer = _layer()
    hidden = torch.randn(1, 9, 64, generator=torch.Generator().manual_seed(1))
    mask = torch.rand(1, 1, 9, 9, generator=torch.Generator().manual_seed(2)) > 0.3
    mask |= torch.eye(9, dtype=torch.bool)  # every row keeps one key
    with torch.no_grad():
        want = layer(hidden, None, mask)
        layer.set_processor(Int8AttnProcessor(sys.modules["comfy_kitchen"].int8_attention))
        got = layer(hidden, None, mask)
    assert torch.allclose(got, want, atol=1e-6)
    assert record.calls[0]["attn_mask"] is mask


def _split_processor() -> Int8AttnProcessor:
    package = sys.modules["comfy_kitchen"]
    return Int8AttnProcessor(package.int8_attention, package.prequantize_int8_attention, package.int8_attention_from_prequantized)


@pytest.mark.parametrize("fused", [False, True])
@pytest.mark.parametrize("rotary", [False, True])
def test_the_split_processor_equals_the_one_shot_processor_bit_for_bit(monkeypatch: pytest.MonkeyPatch, fused: bool, rotary: bool) -> None:
    record = _fake_comfy_kitchen(monkeypatch)
    layer = _layer(fused=fused)
    hidden = torch.randn(1, 9, 64, generator=torch.Generator().manual_seed(1))
    rotary_emb = _rotary(9) if rotary else None
    with torch.no_grad():
        layer.set_processor(Int8AttnProcessor(sys.modules["comfy_kitchen"].int8_attention))
        want = layer(hidden, rotary_emb)
        layer.set_processor(_split_processor())
        got = layer(hidden, rotary_emb)
    assert torch.equal(got, want)
    assert [call["shape"] for call in record.prequantized] == [(1, 2, 9, 32)] and record.prequantized[0]["scale"] is None


def test_the_split_processor_forwards_a_mask_to_the_quantize_step(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _fake_comfy_kitchen(monkeypatch)
    layer = _layer()
    layer.set_processor(_split_processor())
    hidden = torch.randn(1, 9, 64, generator=torch.Generator().manual_seed(1))
    mask = torch.eye(9, dtype=torch.bool)[None, None]
    with torch.no_grad():
        layer(hidden, None, mask)
    assert record.prequantized[0]["attn_mask"] is mask


@pytest.mark.parametrize("rotary", [False, True])
def test_the_split_processor_lets_go_of_the_queries_keys_and_values_before_the_kernel_runs(monkeypatch: pytest.MonkeyPatch, rotary: bool) -> None:
    record = _fake_comfy_kitchen(monkeypatch)
    layer = _layer()
    layer.set_processor(_split_processor())
    hidden = torch.randn(1, 9, 64, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        layer(hidden, _rotary(9) if rotary else None)
    gc.collect()
    assert record.attended == [[True, True, True]]


def test_the_processor_takes_both_split_steps_or_neither() -> None:
    with pytest.raises(ValueError, match="both or neither"):
        Int8AttnProcessor(lambda *a, **k: None, prequantize=lambda *a, **k: None)


# --- the in-place rotary embedding -----------------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(("head_dim", "rotary_dim"), [(32, 16), (32, 32), (128, 96), (16, 2)])
def test_the_in_place_rotation_equals_diffusers_rotary_embedding_bit_for_bit(dtype: torch.dtype, head_dim: int, rotary_dim: int) -> None:
    generator = torch.Generator().manual_seed(7)
    states = (torch.randn(2, 11, 3, head_dim, generator=generator) * 3).to(dtype)
    angles = torch.randn(11, rotary_dim, generator=generator) * 20
    cos, sin = angles.cos(), angles.sin()
    want = _apply_rotary_emb(states, cos, sin)

    got = states.clone()
    _rotate_in_place(got, cos, sin)

    assert torch.equal(got, want)


def test_the_in_place_rotation_changes_nothing_but_the_rotated_channels() -> None:
    states = torch.randn(1, 5, 2, 32, generator=torch.Generator().manual_seed(3)).to(torch.bfloat16)
    cos, sin = _rotary(5)
    rotated = states.clone()
    _rotate_in_place(rotated, cos, sin)
    assert torch.equal(rotated[..., 16:], states[..., 16:])
    assert not torch.equal(rotated[..., :16], states[..., :16])


# --- the install -----------------------------------------------------------------------------------------------------


def test_the_install_sets_the_processor_on_every_attention_module(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_comfy_kitchen(monkeypatch)
    transformer = tiny_transformer()
    assert len(transformer.attn_processors) == 3  # two blocks and one refiner block
    install_int8_attention(transformer, _DEVICE)
    assert all(isinstance(processor, Int8AttnProcessor) for processor in transformer.attn_processors.values())
    assert all(processor._prequantize is not None and processor._attend is not None for processor in transformer.attn_processors.values())


def test_a_tiny_transformer_runs_the_same_with_the_installed_processor(monkeypatch: pytest.MonkeyPatch) -> None:
    record = _fake_comfy_kitchen(monkeypatch)
    transformer = tiny_transformer()
    layout = tiny_layout()
    rows = layout.text_tokens + len(layout.audio_indices) + len(layout.video_indices)
    call = {**layout_inputs(layout), "timestep": torch.tensor([0.5]), "timestep_indices": torch.zeros(rows, dtype=torch.long), "return_dict": False, **layout.kwargs}
    with torch.no_grad():
        want = transformer(**call)
        install_int8_attention(transformer, _DEVICE)
        got = transformer(**call)
    assert len(record.prequantized) == 3 and not record.calls
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_a_failed_extension_load_keeps_the_processors_and_warns_with_the_loaders_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_comfy_kitchen(monkeypatch, available=False, ext_error=_EXT_ERROR)
    transformer = tiny_transformer()
    with pytest.warns(UserWarning, match=f"^{_WARNING_PREFIX}.*{re.escape(_EXT_ERROR)}$"):
        install_int8_attention(transformer, _DEVICE)
    assert all(type(processor) is MiniMaxH3AttnProcessor for processor in transformer.attn_processors.values())


def test_a_card_below_sm75_keeps_the_processors_without_a_warning(monkeypatch: pytest.MonkeyPatch, recwarn: pytest.WarningsRecorder) -> None:
    _fake_comfy_kitchen(monkeypatch, available=False, ext_error=None)
    transformer = tiny_transformer()
    install_int8_attention(transformer, _DEVICE)
    assert all(type(processor) is MiniMaxH3AttnProcessor for processor in transformer.attn_processors.values())
    assert not [warning for warning in recwarn if str(warning.message).startswith(_WARNING_PREFIX)]


# --- the backend's call site -----------------------------------------------------------------------------------------


def test_load_transformer_installs_the_attention_on_the_loaded_transformer(monkeypatch: pytest.MonkeyPatch) -> None:
    transformer = SimpleNamespace(transformer_blocks=[])
    installs: list[tuple[Any, Any]] = []
    lean: list[Any] = []
    monkeypatch.setattr(stored_copy, "load_copy", lambda *_args, **_kwargs: transformer)
    monkeypatch.setattr(h3_backend, "install_int8_attention", lambda tr, device: installs.append((tr, device)))
    monkeypatch.setattr(h3_backend, "install_lean_forward", lambda tr: lean.append(tr))
    monkeypatch.setattr(text_conditioning, "detach_front_end", lambda tr: "front end")  # the stand-in has no text front end
    model = SimpleNamespace(copy_dir="copy", device=_DEVICE, loras=(), preset=SimpleNamespace(ffn_chunk_tokens=None))
    assert h3_backend._load_transformer(model, []) == (transformer, "front end")
    assert installs == [(transformer, _DEVICE)]
    assert lean == [transformer]
