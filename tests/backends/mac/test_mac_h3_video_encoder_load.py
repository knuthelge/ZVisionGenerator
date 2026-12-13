"""Tests for loading the encoder half of the MiniMax H3 video VAE: the fork's module and MLX run on tiny arrays, the checkpoint is a fake."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from mlx.utils import tree_flatten  # noqa: E402

from zvisiongenerator.backends.mac.h3_video_encoder import _is_encoder_key, load_video_vae_encoder  # noqa: E402

PARTS = ("encoder", "decoder", "quant_conv", "post_quant_conv")
ENCODER_KEYS = ["encoder.bias", "encoder.weight", "quant_conv.bias", "quant_conv.weight"]


class _Block(nn.Module):
    """One part of the VAE: a conv weight in the MLX layout and a bias."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = mx.zeros((2, 1, 1, 1, 3))
        self.bias = mx.zeros((2,))


class _TinyVae(nn.Module):
    """The four parts of the fork's ``VideoVAE``."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        for name in PARTS:
            setattr(self, name, _Block())


class _Checkpoint(dict):
    """A checkpoint that records the tensors read from it."""

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.read: list[str] = []

    def __getitem__(self, key: str) -> Any:
        self.read.append(key)
        return super().__getitem__(key)


def _checkpoint() -> _Checkpoint:
    """Return a checkpoint in torch's conv layout ``(C_out, C_in, kD, kH, kW)``, the decoder's tensors alongside the encoder's."""
    tensors: dict[str, Any] = {}
    for index, name in enumerate(PARTS):
        tensors[f"{name}.weight"] = mx.arange(6, dtype=mx.float32).reshape(2, 3, 1, 1, 1) + 10 * index
        tensors[f"{name}.bias"] = mx.full((2,), float(index), dtype=mx.float32)
    tensors["decoder.mask_token"] = mx.zeros((1, 4))
    return _Checkpoint(tensors)


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    import minimax_h3_mlx.load as load
    import minimax_h3_mlx.video_vae as video_vae

    checkpoint = _checkpoint()
    opened: list[str] = []
    monkeypatch.setattr(load, "read_video_vae_config", lambda folder: SimpleNamespace(folder=folder))
    monkeypatch.setattr(video_vae, "VideoVAE", _TinyVae)
    monkeypatch.setattr(mx, "load", lambda path: (opened.append(path), checkpoint)[1])
    return SimpleNamespace(folder=tmp_path, checkpoint=checkpoint, opened=opened)


def test_only_the_encoder_tensors_are_read_and_the_decoder_is_dropped(rig: SimpleNamespace) -> None:
    model = load_video_vae_encoder(rig.folder)

    assert rig.opened == [str(rig.folder / "source" / "model.safetensors")]
    assert sorted(rig.checkpoint.read) == ENCODER_KEYS
    assert all(_is_encoder_key(key) for key in rig.checkpoint.read)
    assert sorted(key for key, _ in tree_flatten(model.parameters())) == ENCODER_KEYS


def test_a_conv_weight_moves_to_the_mlx_layout_and_stays_float32(rig: SimpleNamespace) -> None:
    model = load_video_vae_encoder(rig.folder)

    assert model.encoder.weight.shape == (2, 1, 1, 1, 3)
    assert model.encoder.weight.dtype == mx.float32
    assert bool(mx.array_equal(model.encoder.weight, rig.checkpoint["encoder.weight"].transpose(0, 2, 3, 4, 1)))
    assert bool(mx.array_equal(model.quant_conv.bias, rig.checkpoint["quant_conv.bias"]))


@pytest.mark.parametrize(("change", "message"), [("missing", "1 missing"), ("unexpected", "1 unexpected")])
def test_a_missing_or_unexpected_encoder_tensor_is_an_error(rig: SimpleNamespace, change: str, message: str) -> None:
    if change == "missing":
        del rig.checkpoint["quant_conv.bias"]
    else:
        rig.checkpoint["encoder.extra.weight"] = mx.zeros((2,))

    with pytest.raises(KeyError, match=message):
        load_video_vae_encoder(rig.folder)
