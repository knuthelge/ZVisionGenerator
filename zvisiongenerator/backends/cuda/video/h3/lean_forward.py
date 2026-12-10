"""Run the MiniMax H3 transformer's forward without the per-modality embeddings living through the whole block stack.

The stock forward keeps ``video_embeds`` and ``audio_embeds`` (float32, 21 KiB per row) bound to locals from the packing of the
sequence until it returns, so they sit on the GPU beside every block's activations although nothing reads them after the
packing. :func:`install_lean_forward` gives a transformer a forward that is the stock one with those two released as soon as they
are packed. Every operation, dtype and order of floating-point operations is the stock one, so the outputs are bit-identical.

One difference: ``encoder_hidden_states`` is the text the context embedder and the token refiner already produced (see
``text_conditioning``), so the forward does not run them. They are computed once per clip, not per forward, and the transformer has
neither module (``detach_front_end``).

``_forward`` is copied from ``MiniMaxH3Transformer3DModel.forward`` in diffusers 0.42.0 (Apache-2.0, Copyright 2025 The MiniMax Team
and The HuggingFace Team), without the gradient-checkpointing and ``return_dict`` branches this inference path never takes.
Re-check it against the pinned diffusers after every upgrade.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["install_lean_forward"]


def _forward(
    self: Any,
    hidden_states: torch.Tensor,
    audio_hidden_states: torch.Tensor,
    encoder_hidden_states: torch.Tensor,
    timestep: torch.Tensor,
    timestep_indices: torch.Tensor,
    token_tags: torch.Tensor,
    position_ids: torch.Tensor,
    video_indices: torch.Tensor,
    audio_indices: torch.Tensor,
    text_indices: torch.Tensor,
    attention_kwargs: dict[str, Any] | None = None,
    return_dict: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the video and audio velocity of the packed sequence, as the stock forward with ``return_dict=False`` does."""
    from diffusers.models.modeling_utils import get_parameter_dtype
    from diffusers.models.transformers.transformer_minimax_h3 import MINIMAX_H3_MODALITY_NUM

    if return_dict:
        raise ValueError("The lean forward returns a tuple; call it with return_dict=False.")
    if position_ids.ndim != 2 or position_ids.shape[-1] != 3:
        raise ValueError(f"`position_ids` must be a `(seq_len, 3)` tensor, got {list(position_ids.shape)}.")
    sequence_length = position_ids.shape[0]
    if token_tags.shape != (sequence_length,) or timestep_indices.shape != (sequence_length,):
        raise ValueError(
            "`token_tags` and `timestep_indices` must both be `(seq_len,)` tensors matching `position_ids`, got "
            f"{list(token_tags.shape)} and {list(timestep_indices.shape)} for seq_len={sequence_length}."
        )

    rotary_emb = self.rope(position_ids)

    video_embeds = self.proj_in(hidden_states.to(get_parameter_dtype(self.proj_in)))
    audio_embeds = self.audio_proj_in(audio_hidden_states.to(get_parameter_dtype(self.audio_proj_in)))

    hidden_states = encoder_hidden_states.new_zeros((encoder_hidden_states.shape[0], sequence_length, encoder_hidden_states.shape[-1]))
    hidden_states = hidden_states.index_copy(1, text_indices, encoder_hidden_states)
    hidden_states = hidden_states.index_copy(1, video_indices, video_embeds.to(encoder_hidden_states.dtype))
    del video_embeds  # the float32 rows are packed; nothing reads them again
    hidden_states = hidden_states.index_copy(1, audio_indices, audio_embeds.to(encoder_hidden_states.dtype))
    del audio_embeds

    temb = self.time_proj(timestep)
    temb = self.time_embedder(temb.to(get_parameter_dtype(self.time_embedder)))

    adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

    for block in self.transformer_blocks:
        hidden_states = block(hidden_states, temb, adaln_indices, rotary_emb)

    hidden_states = self.norm_out(hidden_states, temb, timestep_indices).to(get_parameter_dtype(self.proj_out))
    video_output = self.proj_out(hidden_states).index_select(1, video_indices)
    audio_output = self.audio_proj_out(hidden_states).index_select(1, audio_indices)
    return video_output, audio_output


def install_lean_forward(transformer: Any) -> None:
    """Make *transformer* run :func:`_forward`, which releases the video and audio embeddings once they are packed.

    The forward keeps diffusers' LoRA scaling wrapper, so PEFT adapters behave as in the stock one. Module calls, forward hooks
    and the AdaLN fold are untouched. The transformer is then called with ``return_dict=False``, as the sampler does.

    Args:
        transformer: The H3 transformer (a ``MiniMaxH3Transformer3DModel``).
    """
    from diffusers.utils.peft_utils import apply_lora_scale

    transformer.forward = types.MethodType(apply_lora_scale("attention_kwargs")(_forward), transformer)
