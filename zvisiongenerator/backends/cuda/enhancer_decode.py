"""Decode the prompt-enhancer LLM one token per CUDA-graph replay."""

from __future__ import annotations

import functools
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from torch import Tensor

__all__ = ["graph_tokens"]

# transformers' default top-k; its default top-p of 1.0 does nothing.
_TOP_K = 50
# Prompt tokens a Gemma model is given per forward pass. A sliding-attention ring holds this many slots beyond its window, and a
# longer chunk would make the prefill activations (and those slots) cost more memory for no speed.
_PREFILL_CHUNK = 256


def _choose_token(logits: Tensor, seen: Tensor, temperature: float, *, penalty: float, top_k: int = _TOP_K, top_p: float = 1.0, suppressed: Tensor | None = None) -> Tensor:
    """Return the next token id as a ``(1,)`` long tensor, using only operations a CUDA graph can capture.

    Args:
        logits: Next-token logits, shape ``(vocab,)``.
        seen: Float32 0/1 mask of the tokens generated so far.
        temperature: At or below zero picks the argmax; above zero samples from the top *top_k*.
        penalty: Subtracted once from the logit of every seen token.
        top_k: How many of the best tokens a sample may come from.
        top_p: A sample comes from the fewest of those whose probabilities (after temperature) add up to at least this; 1.0 keeps all.
        suppressed: Ids that can never be chosen, or ``None``.
    """
    import torch

    scores = logits.float() - penalty * seen
    if suppressed is not None:
        scores = scores.index_fill(0, suppressed, float("-inf"))
    if temperature <= 0:
        return scores.argmax().view(1)
    top, idx = scores.topk(top_k)
    top = top / temperature
    if top_p < 1.0:
        probs = top.softmax(0)
        # Keep a token while the tokens above it have not yet reached top_p; the best token always stays.
        top = top.masked_fill(probs.cumsum(0) - probs >= top_p, float("-inf"))
    uniform = torch.rand_like(top)
    gumbel = -torch.log(-torch.log(uniform))
    return idx.gather(0, (top + gumbel).argmax().view(1))


@functools.cache
def _ring_layer_class() -> type:
    """Return the cache layer class of a sliding-attention layer (built on first use so that importing this module stays light)."""
    from transformers.cache_utils import StaticLayer

    class _RingLayer(StaticLayer):
        """Keep the newest *slots* tokens of a sliding-attention layer in a ring, written at slots read from a device tensor.

        transformers' own sliding layer counts tokens in a Python int and branches on it (filling, becoming full, rolling), which a
        captured CUDA graph freezes at the position it was captured. This layer's position lives in a device tensor and a token
        goes to slot ``position % slots``, so one write replays correctly at every position. A slot's order does not matter: the
        keys carry their rotary position, and ``_masks`` lets a query see exactly the slots of its window.
        """

        is_sliding = True

        def __init__(self, window: int, slots: int) -> None:
            super().__init__(max_cache_len=slots)
            self.window = window

        def update(self, key_states: Tensor, value_states: Tensor, *args: Any, **kwargs: Any) -> tuple[Tensor, Tensor]:
            """Write the new keys and values into their ring slots and return the whole ring."""
            import torch

            if not self.is_initialized:
                self.lazy_initialization(key_states, value_states)
            count = key_states.shape[-2]
            slots = (torch.arange(count, device=self.device) + self.cumulative_length) % self.max_cache_len
            self.cumulative_length.add_(count)
            self.keys.index_copy_(2, slots, key_states)
            self.values.index_copy_(2, slots, value_states)
            return self.keys, self.values

    return _RingLayer


def _static_cache(config: Any, max_cache_len: int, chunk: int) -> Any:
    """Return a static cache for *max_cache_len* tokens whose sliding-attention layers hold only their window.

    A sliding layer is a ring of ``window + chunk - 1`` slots (at most *max_cache_len*): the earliest query of a chunk of
    *chunk* tokens still sees ``window - 1`` older tokens, which the chunk's own writes must not have overwritten yet.

    Args:
        config: The model config.
        max_cache_len: Prompt length plus the tokens to generate.
        chunk: The most tokens the model is given in one forward pass.
    """
    from transformers import StaticCache

    cache = StaticCache(config=config, max_cache_len=max_cache_len)
    for index, layer in enumerate(cache.layers):
        if getattr(layer, "is_sliding", False):
            # transformers already limits the window to the cache length.
            cache.layers[index] = _ring_layer_class()(window=layer.max_cache_len, slots=min(layer.max_cache_len + chunk - 1, max_cache_len))
    return cache


def _has_ring(cache: Any) -> bool:
    """Return whether *cache* has sliding-attention layers."""
    return any(getattr(layer, "is_sliding", False) for layer in cache.layers)


def _visible(positions: Tensor, slots: int, window: int) -> Tensor:
    """Return the ``(1, 1, queries, slots)`` boolean mask of what queries at *positions* may attend to in a ring of *slots* slots.

    Slot ``j`` holds the newest token at or before the last query whose position is congruent to ``j``; a full-length layer is
    the same ring that never wraps. A query sees the keys at the *window* positions up to and including its own, as in
    transformers' sliding-window mask (``key > query - window``); slots not yet written come out negative and stay hidden.
    """
    import torch

    last = positions[-1]
    held = last - (last - torch.arange(slots, device=positions.device)) % slots
    query = positions[:, None]
    return ((held >= 0) & (held <= query) & (held > query - window))[None, None]


def _masks(cache: Any, positions: Tensor) -> dict[str, Tensor]:
    """Return the attention mask of each layer type, for queries at *positions* (a device tensor, so a captured graph reads it live)."""
    masks: dict[str, Tensor] = {}
    for layer in cache.layers:
        kind = "sliding_attention" if layer.is_sliding else "full_attention"
        if kind not in masks:
            masks[kind] = _visible(positions, layer.max_cache_len, getattr(layer, "window", layer.max_cache_len))
    return masks


def _forward(model: Any, cache: Any, input_ids: Tensor, **options: Any) -> Any:
    """Run *model* on the next tokens *input_ids*, filling *cache*; *options* go to the model as they are.

    A cache with sliding layers needs the attention masks given explicitly, because transformers builds a sliding mask from slot
    order and a ring's slots are not in order. The model still derives the position ids itself, from the cache's sequence length,
    which a layer keeps in a device tensor, so a captured graph reads it live. Without sliding layers the model builds the masks
    itself too.
    """
    import torch

    if _has_ring(cache):
        positions = torch.arange(input_ids.shape[1], device=input_ids.device) + cache.get_seq_length()
        options["attention_mask"] = _masks(cache, positions)
    return model(input_ids=input_ids, past_key_values=cache, use_cache=True, **options)


def _prefill(model: Any, cache: Any, input_ids: Tensor, chunk: int) -> Tensor:
    """Feed the prompt into *cache* and return the logits after its last token.

    A cache with sliding layers takes the prompt *chunk* tokens at a time, because its rings are sized for that; this also keeps the
    activations of a long prompt small. Any other cache takes the whole prompt in one pass.
    """
    length = input_ids.shape[1]
    size = chunk if _has_ring(cache) else length
    for start in range(0, length, size):
        logits = _forward(model, cache, input_ids=input_ids[:, start : start + size], logits_to_keep=1).logits[0, -1]
    return logits


def graph_tokens(
    model: Any,
    input_ids: Tensor,
    *,
    max_tokens: int,
    temperature: float,
    penalty: float,
    top_k: int = _TOP_K,
    top_p: float = 1.0,
    suppress: Sequence[int] = (),
) -> Iterator[int]:
    """Yield up to *max_tokens* generated token ids, replaying one captured CUDA graph per token after the second.

    Args:
        model: A causal LM on CUDA whose cache layers can be made static (Qwen3.5, Gemma 4) and that attends with sdpa.
        input_ids: Prompt ids, shape ``(1, prompt_len)``.
        max_tokens: Number of tokens to generate; at least 2.
        temperature: At or below zero decodes greedily.
        penalty: Presence penalty subtracted from the logit of each token already generated.
        top_k: Sampling draws from this many best tokens.
        top_p: Sampling draws from the smallest set of them whose probabilities add up to at least this.
        suppress: Token ids that are never chosen.
    """
    import torch

    with torch.inference_mode():
        chunk = min(_PREFILL_CHUNK, input_ids.shape[1])
        cache = _static_cache(model.config, input_ids.shape[1] + max_tokens, chunk)
        logits = _prefill(model, cache, input_ids, chunk)
        seen = torch.zeros(logits.shape[-1], device=logits.device)
        suppressed = torch.tensor(list(suppress), dtype=torch.long, device=logits.device) if suppress else None
        choose = {"penalty": penalty, "top_k": top_k, "top_p": top_p, "suppressed": suppressed}
        ids = _choose_token(logits, seen, temperature, **choose).view(1, 1)
        seen.index_fill_(0, ids.view(1), 1.0)
    yield int(ids)

    def step() -> None:
        nxt = _choose_token(_forward(model, cache, input_ids=ids).logits[0, -1], seen, temperature, **choose)
        seen.index_fill_(0, nxt, 1.0)
        ids.copy_(nxt.view(1, 1))

    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.inference_mode(), torch.cuda.stream(side):
        step()
    torch.cuda.current_stream().wait_stream(side)
    yield int(ids)

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph, stream=side, capture_error_mode="thread_local"):
        step()
    for _ in range(max_tokens - 2):
        graph.replay()
        yield int(ids)
