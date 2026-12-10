"""Run the MiniMax H3 transformer's attention on comfy-kitchen's INT8 kernel, where the card and the install allow it.

The transformer's attention modules take a processor, diffusers' public extension point. :class:`Int8AttnProcessor` is that
processor with the attention call replaced; :func:`install_int8_attention` sets it on every attention module of a transformer,
or leaves diffusers' SDPA in place and warns when comfy-kitchen's extension failed to load. Nothing here touches diffusers' process-global attention backend,
so the VAEs keep SDPA.

``Int8AttnProcessor.__call__`` is copied from ``MiniMaxH3AttnProcessor.__call__`` in diffusers 0.42.0 (Apache-2.0, Copyright 2025 The
MiniMax Team and The HuggingFace Team); only the attention call and the memory the call holds differ. Every operation, dtype and order of
floating-point operations before the kernel is the stock one, so the rotary embedding is applied in place rather than by diffusers'
``_apply_rotary_emb``, which builds four copies of the rotated channels and a full copy of the tensor. Re-check it against the pinned diffusers after every upgrade.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["Int8AttnProcessor", "install_int8_attention"]


def _rotate_in_place(states: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> None:
    """Rotate the leading ``cos.shape[-1]`` channels of every head of *states* ``(batch, seq_len, heads, head_dim)``, in place.

    Each element goes through the same bfloat16 multiplies and add as diffusers' ``_apply_rotary_emb`` (``x * cos + rotate_half(x) * sin``,
    every operation rounded to the dtype of *states*), so the result is bit-identical; only the temporaries are two halves of the rotated
    channels at a time. *states* must not alias a tensor that is read later.
    """
    import torch

    half = cos.shape[-1] // 2
    cos = cos.to(states.dtype)[None, :, None, :]
    sin = sin.to(states.dtype)[None, :, None, :]
    first, second = states[..., :half], states[..., half : 2 * half]
    # rotate_half is (-second, first): (-second) * sin == -(second * sin) exactly, and a + (-b) == a - b exactly.
    low = first * cos[..., :half]
    cross = second * sin[..., :half]
    low.sub_(cross)
    torch.mul(first, sin[..., half:], out=cross)
    first.copy_(low)  # `first` is not read again: the second half's x1 term is already in `cross`
    del low
    second.mul_(cos[..., half:])
    second.add_(cross)


class Int8AttnProcessor:
    """Attention processor for ``MiniMaxH3Attention`` that attends with an INT8 kernel taking ``[B, H, S, D]`` tensors.

    With *prequantize* and *attend*, the bfloat16 queries, keys and values are quantized first and released before the kernel runs, so
    the kernel's output is the only large tensor beside the quantized ones. Without them the kernel takes the bfloat16 tensors itself.

    Args:
        attention: ``comfy_kitchen.int8_attention``, or a stand-in with its ``(q, k, v, *, scale, attn_mask)`` signature.
        prequantize: ``comfy_kitchen.prequantize_int8_attention``, or a stand-in with the same signature.
        attend: ``comfy_kitchen.int8_attention_from_prequantized``, or a stand-in taking what *prequantize* returns.
    """

    def __init__(
        self,
        attention: Callable[..., torch.Tensor],
        prequantize: Callable[..., Any] | None = None,
        attend: Callable[[Any], torch.Tensor] | None = None,
    ) -> None:
        if (prequantize is None) != (attend is None):
            raise ValueError("prequantize and attend go together: pass both or neither.")
        self._attention = attention
        self._prequantize = prequantize
        self._attend = attend

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the self-attention of *hidden_states* through *attn*'s projections, norms and rotary embedding."""
        if attn.fused_projections:
            query, key, value = attn.to_qkv(hidden_states).chunk(3, dim=-1)
        else:
            query = attn.to_q(hidden_states)
            key = attn.to_k(hidden_states)
            value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

        query = attn.norm_q(query)
        key = attn.norm_k(key)

        if rotary_emb is not None:
            _rotate_in_place(query, *rotary_emb)
            _rotate_in_place(key, *rotary_emb)

        dtype = query.dtype
        # The split path and the in-place rotation assume attn_mask is None (the sampler never passes one); the split path prepares masks differently from the one-shot path.
        # [B, S, H, D] -> [B, H, S, D] as views; the last dimension stays contiguous, which the kernel requires.
        if self._prequantize is None or self._attend is None:
            hidden_states = self._attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale=None, attn_mask=attention_mask)
        else:
            quantized = self._prequantize(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale=None, attn_mask=attention_mask)
            del query, key, value
            hidden_states = self._attend(quantized)
            del quantized
        hidden_states = hidden_states.transpose(1, 2).flatten(2, 3).to(dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        return hidden_states


def install_int8_attention(transformer: Any, device: torch.device) -> None:
    """Set :class:`Int8AttnProcessor` on every attention module of *transformer* when comfy-kitchen's INT8 kernel runs on *device*.

    Otherwise the transformer keeps diffusers' SDPA. When the kernel is unavailable because comfy-kitchen recorded a CUDA
    extension load error, the error is raised as a warning; a card below compute capability 7.5 falls back silently.

    Args:
        transformer: The H3 transformer (any module with diffusers' ``set_attn_processor``).
        device: The CUDA device the transformer will run on.
    """
    import comfy_kitchen
    from comfy_kitchen.backends import cuda

    if comfy_kitchen.int8_attention_is_available(device):
        transformer.set_attn_processor(Int8AttnProcessor(comfy_kitchen.int8_attention, comfy_kitchen.prequantize_int8_attention, comfy_kitchen.int8_attention_from_prequantized))
    elif cuda._EXT_ERROR:
        warnings.warn(f"MiniMax H3 is using its standard attention: the INT8 attention kernel could not load: {cuda._EXT_ERROR}", stacklevel=2)
