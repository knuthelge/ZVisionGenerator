"""Load the encoder half of the MiniMax H3 video VAE on macOS (MLX).

Encoding frames (an Extend's tail, keyframes and references) needs only ``encoder.*`` and ``quant_conv.*``. The ViT decoder
holds almost all of the checkpoint (about 10 GB of the VAE's float32 weights against 0.7 GB of encoder), so the fork's
``load_video_vae``, which materialises every tensor, would put the decoder in memory for nothing. This loader builds the same
module, drops the decoder and ``post_quant_conv`` before anything is evaluated, and reads and evaluates only the encoder tensors,
as the CUDA backend's ``load_vae_encoder`` does. The weights, their layout, the float32 dtype and the tiling are the fork's, so
the encoded moments are identical to those of ``load_video_vae``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

__all__ = ["ENCODER_PREFIXES", "is_encoder_key", "load_video_vae_encoder"]

ENCODER_PREFIXES = ("encoder.", "quant_conv.")  # not ``post_quant_conv.``: that one belongs to the decoder


def is_encoder_key(key: str) -> bool:
    """Return whether the checkpoint tensor *key* belongs to the encoder (``encoder.*`` or ``quant_conv.*``)."""
    return key.startswith(ENCODER_PREFIXES)


def load_video_vae_encoder(model_dir: str | Path) -> Any:
    """Return the fork's ``VideoVAE`` of a released ``video_vae/`` folder with only its encoder side loaded.

    The module is built from the same config as ``load_video_vae``, its decoder and ``post_quant_conv`` are replaced by identities
    before any weight is evaluated, and only the ``encoder.*`` and ``quant_conv.*`` tensors are read from the checkpoint. The
    result supports ``encode`` and ``_encode_clip``; decoding with it is not possible.

    Args:
        model_dir: The ``video_vae`` folder (``config.json``, ``source/config.json`` and ``source/model.safetensors``).

    Raises:
        KeyError: If the checkpoint lacks an encoder tensor the module expects, or carries one it does not.
    """
    import mlx.core as mx
    from minimax_h3_mlx.load import read_video_vae_config
    from minimax_h3_mlx.video_vae import VideoVAE
    from mlx import nn
    from mlx.utils import tree_flatten, tree_unflatten

    model_dir = Path(model_dir)
    model = VideoVAE(read_video_vae_config(model_dir))
    model.decoder = nn.Identity()
    model.post_quant_conv = nn.Identity()
    expected = {key for key, _ in tree_flatten(model.parameters())}

    tensors = mx.load(str(model_dir / "source" / "model.safetensors"))  # lazy: nothing is read until a tensor is evaluated
    weights: dict[str, mx.array] = {}
    unexpected: list[str] = []
    for key in [key for key in tensors if is_encoder_key(key)]:
        if key not in expected:
            unexpected.append(key)
            continue
        tensor = tensors[key]
        if tensor.ndim == 5:
            # The fork's layout change, on its CPU stream for the same reason: torch's (C_out, C_in, kD, kH, kW) to MLX's (C_out, kD, kH, kW, C_in).
            with mx.stream(mx.cpu):
                tensor = mx.contiguous(tensor.transpose(0, 2, 3, 4, 1))
                mx.eval(tensor)
        weights[key] = tensor

    missing = sorted(expected - weights.keys())
    if missing or unexpected:
        raise KeyError(f"Video VAE encoder mismatch: {len(missing)} missing (e.g. {missing[:4]}), {len(unexpected)} unexpected (e.g. {unexpected[:4]}).")
    model.update(tree_unflatten(list(weights.items())))
    mx.eval(model.parameters())
    return model
