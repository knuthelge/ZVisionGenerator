"""Pin the stock diffusers MiniMax H3 forward functions that the lean forward copies or reimplements.

Introspection only: no model is built. A failure here after a diffusers bump means a function the lean forward was copied from has
changed: re-copy it, check it against the stock one in ``tests/backends/cuda/test_cuda_h3_lean_forward.py``, then update the digest.
"""

from __future__ import annotations

import hashlib
import inspect
import textwrap

import diffusers
from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AdaLayerNormOut, MiniMaxH3Transformer3DModel, MiniMaxH3TransformerBlock

_STOCK_SOURCE_SHA256 = {
    "MiniMaxH3Transformer3DModel.forward": "3e041a3400d58cf73d69e4eb540317d45b5f9631a73bb8e765447ca446ee1d41",
    "MiniMaxH3TransformerBlock.forward": "7b50739a0a2e2f6edb61b773b3eb0f482ba13ef6a68a64305c991cb20c7534e0",
    "MiniMaxH3AdaLayerNormOut.forward": "bc007bd63e4c2224f01f90def5d668a7b7c67a30234978c38bca9ec86ab470c7",
}


def test_the_stock_functions_the_lean_forwards_were_copied_from_are_those_of_the_pinned_diffusers() -> None:
    """Fail loudly when a diffusers upgrade changes a function ``lean_forward`` copies or reimplements.

    ``_forward`` is the stock ``MiniMaxH3Transformer3DModel.forward``, ``_block_forward`` the stock ``MiniMaxH3TransformerBlock.forward`` and
    ``_project_rows`` runs the stock ``MiniMaxH3AdaLayerNormOut.forward`` and the two output heads over chosen rows; the bit-identity tests
    of the lean forward check each lean copy against the stock function, and this one pins the stock sources they were checked against.
    """
    assert diffusers.__version__ == "0.42.0"
    stock = {
        "MiniMaxH3Transformer3DModel.forward": MiniMaxH3Transformer3DModel.forward.__wrapped__,
        "MiniMaxH3TransformerBlock.forward": MiniMaxH3TransformerBlock.forward,
        "MiniMaxH3AdaLayerNormOut.forward": MiniMaxH3AdaLayerNormOut.forward,
    }
    digests = {name: hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest() for name, function in stock.items()}
    assert digests == _STOCK_SOURCE_SHA256
