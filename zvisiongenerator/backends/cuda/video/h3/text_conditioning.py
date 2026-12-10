"""Run the H3 transformer's text front end once per clip, so it is not on the GPU while the transformer denoises.

The transformer turns the text encoder's output into the text rows of its sequence with a context embedder and a token refiner
(about 1.4 GiB of bfloat16 weights). Neither takes a timestep, a position or any other row: the result depends on the text alone, yet
every forward would run them. :func:`detach_front_end` takes both off the transformer and leaves pass-throughs in their place, so a
forward takes the text already refined, and :meth:`TextFrontEnd.refine` computes it once on the GPU with the very modules the
forward would have run (their LoRA merges, adapters and attention processors included), then lets them go.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

__all__ = ["TextFrontEnd", "detach_front_end"]


class TextFrontEnd:
    """The context embedder and the token refiner of a transformer, taken off it: they stay where they are until :meth:`refine` runs them once.

    Args:
        context_embedder: The module that projects the text encoder's output to the transformer's width.
        token_refiner: The module that refines the projected text.
    """

    def __init__(self, context_embedder: Any, token_refiner: Any) -> None:
        self._context_embedder: Any = context_embedder
        self._token_refiner: Any = token_refiner

    def refine(self, embeds: torch.Tensor, device: Any) -> torch.Tensor:
        """Return the transformer's text rows for the text encoder's *embeds*, on *device*, and let go of both modules.

        This is what a forward would compute first: the embeds cast to the embedder's dtype, the embedder, then the refiner. The modules
        move to *device* for it and are dropped afterwards, so the caller frees the GPU memory they held.

        Args:
            embeds: The text conditioning ``(1, rows, text_dim)`` from the text encoder.
            device: The GPU the transformer runs on.

        Raises:
            RuntimeError: If the front end was already refined (it is single-use).
        """
        import torch
        from diffusers.models.modeling_utils import get_parameter_dtype

        if self._context_embedder is None or self._token_refiner is None:
            raise RuntimeError("The text front end was already used; it runs once per transformer.")
        embedder, refiner = self._context_embedder.to(device), self._token_refiner.to(device)
        self._context_embedder = self._token_refiner = None
        with torch.no_grad():
            return refiner(embedder(embeds.to(device).to(get_parameter_dtype(embedder))))


def detach_front_end(transformer: Any) -> TextFrontEnd:
    """Replace the transformer's context embedder and token refiner with pass-throughs and return the real ones.

    The transformer then takes the text rows :meth:`TextFrontEnd.refine` returns as its ``encoder_hidden_states``. The embedder's
    stand-in keeps its dtype, which the forward casts the text to before the embedder.

    Args:
        transformer: The H3 transformer, with its attention, LoRAs and chunking already set up.
    """
    import torch
    from diffusers.models.modeling_utils import get_parameter_dtype

    front_end = TextFrontEnd(transformer.context_embedder, transformer.token_refiner)
    embedder = torch.nn.Identity()
    embedder.register_buffer("dtype_marker", torch.empty(0, dtype=get_parameter_dtype(transformer.context_embedder)), persistent=False)
    transformer.context_embedder = embedder
    transformer.token_refiner = torch.nn.Identity()
    return front_end
