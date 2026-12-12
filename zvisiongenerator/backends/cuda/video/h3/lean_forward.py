"""Run the MiniMax H3 transformer's forward with far fewer full-sequence tensors alive at once.

The stock forward and block forward are written for clarity, not for a sequence of 80,000 rows: they keep the float32 video and
audio embeddings (21 KiB per row each) through every block, hold the block input, the attention output and the modulated norm
beside the new hidden states, index the AdaLN table into several full-sequence tensors, and run the output norm and both heads over
every row. :func:`install_lean_forward` gives a transformer and its blocks forwards that do the same arithmetic in this order:

- the patch projections run per row chunk and write straight into the packed sequence;
- each block frees the attention output and the modulated norms as soon as they are used, runs the norm and its modulation per row
  chunk, and adds the gated attention and feed-forward outputs into the block input in place (so the block returns its input);
- the output norm and each head run per row chunk over only the rows the head's modality owns, into one preallocated output.

Every operation, dtype and order of floating-point operations is the stock one and each is row-wise, so the outputs are identical, except
the last digits of the output heads: the four float32 GEMMs run in row chunks (the two patch projections and the two heads) can round
differently when given fewer rows.
The lean forwards are for inference: they write into tensors in place.

One more difference: ``encoder_hidden_states`` is the text the context embedder and the token refiner already produced (see
``text_conditioning``), so the forward does not run them. They are computed once per clip, not per forward, and the transformer has
neither module (``detach_front_end``).

``_forward`` is copied from ``MiniMaxH3Transformer3DModel.forward`` and ``_block_forward`` from ``MiniMaxH3TransformerBlock.forward`` in
diffusers 0.42.0 (Apache-2.0, Copyright 2025 The MiniMax Team and The HuggingFace Team), without the gradient-checkpointing and
``return_dict`` branches this inference path never takes. Re-check both against the pinned diffusers after every upgrade.
"""

from __future__ import annotations

import types
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["install_lean_forward"]

# Rows a row-wise step handles at once: 8192 rows are 84 MiB of bfloat16 hidden states (twice that in float32), so the
# temporaries of a step stay small beside the full sequence however long it is. Tests lower it to exercise several chunks.
_ROW_CHUNK = 8192


def _spans(rows: int) -> Iterator[slice]:
    """Yield the slices of at most ``_ROW_CHUNK`` rows that cover ``range(rows)``."""
    for start in range(0, rows, _ROW_CHUNK):
        yield slice(start, min(start + _ROW_CHUNK, rows))


def _pack_rows(packed: torch.Tensor, projection: Any, rows: torch.Tensor, indices: torch.Tensor) -> None:
    """Project *rows* ``(batch, n, in)`` through *projection* and write them at the sequence positions *indices* of *packed*, a chunk at a time."""
    from diffusers.models.modeling_utils import get_parameter_dtype

    dtype = get_parameter_dtype(projection)
    for span in _spans(rows.shape[1]):
        packed.index_copy_(1, indices[span], projection(rows[:, span].to(dtype)).to(packed.dtype))


def _project_rows(norm_out: Any, head: Any, packed: torch.Tensor, temb: torch.Tensor, timestep_indices: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return *head* of *norm_out* of the rows *indices* of *packed* ``(batch, seq_len, hidden)``, a chunk of rows at a time."""
    import torch
    from diffusers.models.modeling_utils import get_parameter_dtype

    dtype = get_parameter_dtype(head)
    output = torch.empty((packed.shape[0], indices.shape[0], head.out_features), dtype=dtype, device=packed.device)
    for span in _spans(indices.shape[0]):
        rows = indices[span]
        output[:, span] = head(norm_out(packed.index_select(1, rows), temb, timestep_indices[rows]).to(dtype))
    return output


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

    packed = encoder_hidden_states.new_zeros((encoder_hidden_states.shape[0], sequence_length, encoder_hidden_states.shape[-1]))
    packed.index_copy_(1, text_indices, encoder_hidden_states)
    _pack_rows(packed, self.proj_in, hidden_states, video_indices)
    _pack_rows(packed, self.audio_proj_in, audio_hidden_states, audio_indices)

    temb = self.time_proj(timestep)
    temb = self.time_embedder(temb.to(get_parameter_dtype(self.time_embedder)))

    adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags

    for block in self.transformer_blocks:
        packed = block(packed, temb, adaln_indices, rotary_emb)

    video_output = _project_rows(self.norm_out, self.proj_out, packed, temb, timestep_indices, video_indices)
    audio_output = _project_rows(self.norm_out, self.audio_proj_out, packed, temb, timestep_indices, audio_indices)
    return video_output, audio_output


def _modulated_norm(norm: Any, hidden_states: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, adaln_indices: torch.Tensor) -> torch.Tensor:
    """Return ``norm(hidden_states) * (1.0 + scale[adaln_indices]) + shift[adaln_indices]``, computed a chunk of rows at a time."""
    rows = hidden_states.shape[1]
    if rows <= _ROW_CHUNK:
        return norm(hidden_states) * (1.0 + scale.index_select(0, adaln_indices)) + shift.index_select(0, adaln_indices)
    modulated = None
    for span in _spans(rows):
        indices = adaln_indices[span]
        part = norm(hidden_states[:, span]) * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)
        if modulated is None:
            modulated = part.new_empty((hidden_states.shape[0], rows, part.shape[-1]))
        modulated[:, span] = part
    return modulated


def _add_gated_(hidden_states: torch.Tensor, branch: torch.Tensor, gate: torch.Tensor, adaln_indices: torch.Tensor) -> None:
    """Add ``gate[adaln_indices] * branch`` to *hidden_states* in place, a chunk of rows at a time; *branch* is overwritten by its gated rows."""
    for span in _spans(hidden_states.shape[1]):
        rows = branch[:, span]
        rows.mul_(gate.index_select(0, adaln_indices[span]))
        hidden_states[:, span].add_(rows)


def _block_forward(
    self: Any,
    hidden_states: torch.Tensor,
    temb: torch.Tensor,
    adaln_indices: torch.Tensor,
    rotary_emb: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return *hidden_states* after the block, which is updated in place: the stock block forward with its temporaries released as soon as used."""
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(temb)

    modulated = _modulated_norm(self.norm1, hidden_states, scale_msa, shift_msa, adaln_indices)
    attn_output = self.attn(modulated, rotary_emb, attention_mask)
    del modulated
    _add_gated_(hidden_states, attn_output, gate_msa, adaln_indices)
    del attn_output

    modulated = _modulated_norm(self.norm2, hidden_states, scale_mlp, shift_mlp, adaln_indices)
    ff_output = self.ff(modulated)
    del modulated
    _add_gated_(hidden_states, ff_output, gate_mlp, adaln_indices)

    return hidden_states


def install_lean_forward(transformer: Any) -> None:
    """Make *transformer* and its blocks run :func:`_forward` and :func:`_block_forward`, which hold far fewer full-sequence tensors at once.

    The forward keeps diffusers' LoRA scaling wrapper, so PEFT adapters behave as in the stock one. Module calls, forward hooks
    and the AdaLN fold are untouched. The transformer is then called with ``return_dict=False``, as the sampler does. A block
    updates the hidden states it is given in place and returns them, so call the blocks only through the transformer.

    Args:
        transformer: The H3 transformer (a ``MiniMaxH3Transformer3DModel``).
    """
    from diffusers.utils.peft_utils import apply_lora_scale

    transformer.forward = types.MethodType(apply_lora_scale("attention_kwargs")(_forward), transformer)
    for block in transformer.transformer_blocks:
        block.forward = types.MethodType(_block_forward, block)
