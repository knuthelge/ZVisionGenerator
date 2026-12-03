"""Run the MiniMax H3 transformer's attention on comfy-kitchen's INT8 kernel, where the card and the install allow it.

The transformer's attention modules take a processor, diffusers' public extension point. :class:`Int8AttnProcessor` is that
processor with the attention call replaced; :func:`install_int8_attention` sets it on every attention module of a transformer,
or leaves diffusers' SDPA in place and warns when comfy-kitchen's extension failed to load. Nothing here touches diffusers' process-global attention backend,
so the VAEs keep SDPA.

``Int8AttnProcessor.__call__`` is copied from ``MiniMaxH3AttnProcessor.__call__`` in diffusers 0.42.0 (Apache-2.0, Copyright 2025 The
MiniMax Team and The HuggingFace Team); only the attention call differs. Re-check it against the pinned diffusers after every upgrade.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["Int8AttnProcessor", "install_int8_attention"]


class Int8AttnProcessor:
    """Attention processor for ``MiniMaxH3Attention`` that attends with an INT8 kernel taking ``[B, H, S, D]`` tensors.

    Args:
        attention: ``comfy_kitchen.int8_attention``, or a stand-in with its ``(q, k, v, *, scale, attn_mask)`` signature.
    """

    def __init__(self, attention: Callable[..., torch.Tensor]) -> None:
        self._attention = attention

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return the self-attention of *hidden_states* through *attn*'s projections, norms and rotary embedding."""
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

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
            query = _apply_rotary_emb(query, *rotary_emb)
            key = _apply_rotary_emb(key, *rotary_emb)

        # [B, S, H, D] -> [B, H, S, D] as views; the last dimension stays contiguous, which the kernel requires.
        hidden_states = self._attention(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2), scale=None, attn_mask=attention_mask).transpose(1, 2)
        hidden_states = hidden_states.flatten(2, 3).type_as(query)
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
        transformer.set_attn_processor(Int8AttnProcessor(comfy_kitchen.int8_attention))
    elif cuda._EXT_ERROR:
        warnings.warn(f"MiniMax H3 is using its standard attention: the INT8 attention kernel could not load: {cuda._EXT_ERROR}", stacklevel=2)
