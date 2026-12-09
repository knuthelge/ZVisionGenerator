"""Tests for the CUDA-graph decode loop of the transformers prompt enhancer (CPU tensors, no model, no GPU)."""

from __future__ import annotations

import contextlib
import sys
import types
from unittest.mock import MagicMock

import pytest

torch = pytest.importorskip("torch")

from zvisiongenerator.backends.cuda import enhancer_decode  # noqa: E402

_VOCAB = 100


class TestChooseToken:
    def test_greedy_picks_the_highest_penalised_score(self):
        logits = torch.zeros(_VOCAB)
        logits[3], logits[5] = 5.0, 4.5
        no_history = torch.zeros(_VOCAB)
        assert enhancer_decode._choose_token(logits, no_history, 0.0, penalty=1.5).item() == 3
        # The former leader loses once it is penalised, to a token only 1.0 below it.
        logits[5] = 4.0
        seen = torch.zeros(_VOCAB)
        seen[3] = 1.0
        assert enhancer_decode._choose_token(logits, seen, 0.0, penalty=1.5).item() == 5
        # A tiny temperature samples the same token as greedy.
        assert enhancer_decode._choose_token(logits, seen, 1e-4, penalty=1.5).item() == 5

    def test_sampling_stays_in_the_top_50_and_repeats_under_a_seed(self):
        logits = torch.randn(_VOCAB)
        seen = torch.zeros(_VOCAB)
        seen[logits.argmax()] = 1.0
        top_ids = set((logits - 1.5 * seen).topk(50).indices.tolist())

        def draw() -> list[int]:
            torch.manual_seed(7)
            return [enhancer_decode._choose_token(logits, seen, 1.0, penalty=1.5).item() for _ in range(300)]

        picks = draw()
        assert set(picks) <= top_ids
        assert len(set(picks)) > 1
        assert draw() == picks

        # A high temperature flattens the draw: it reaches rank 49 of ordered logits and nothing beyond it.
        ordered = torch.linspace(1.0, 0.0, _VOCAB)
        torch.manual_seed(3)
        flat = {enhancer_decode._choose_token(ordered, torch.zeros(_VOCAB), 100.0, penalty=1.5).item() for _ in range(2000)}
        assert max(flat) == 49

    def test_top_k_sets_how_many_tokens_a_sample_may_come_from(self):
        ordered = torch.linspace(1.0, 0.0, _VOCAB)
        torch.manual_seed(3)
        flat = {enhancer_decode._choose_token(ordered, torch.zeros(_VOCAB), 100.0, penalty=1.5, top_k=8).item() for _ in range(2000)}
        assert flat == set(range(8))

    def test_top_p_keeps_the_fewest_tokens_whose_probability_reaches_it(self):
        # Probabilities 0.5, 0.3, 0.2 and nothing else: at 0.6 the second token is the one that crosses it and stays, the third goes.
        logits = torch.full((_VOCAB,), -1e9)
        logits[:3] = torch.tensor([0.5, 0.3, 0.2]).log()
        torch.manual_seed(5)

        def draws(top_p: float) -> set[int]:
            return {enhancer_decode._choose_token(logits, torch.zeros(_VOCAB), 1.0, penalty=0.0, top_p=top_p).item() for _ in range(500)}

        assert draws(0.6) == {0, 1}
        assert draws(0.4) == {0}
        assert draws(1.0) == {0, 1, 2}

    def test_suppressed_tokens_are_never_chosen(self):
        logits = torch.zeros(_VOCAB)
        logits[3], logits[5] = 5.0, 4.0
        suppressed = torch.tensor([3])
        assert enhancer_decode._choose_token(logits, torch.zeros(_VOCAB), 0.0, penalty=1.5, suppressed=suppressed).item() == 5
        torch.manual_seed(1)
        picks = {enhancer_decode._choose_token(logits, torch.zeros(_VOCAB), 5.0, penalty=1.5, suppressed=suppressed).item() for _ in range(300)}
        assert 3 not in picks
        assert len(picks) > 1


class _FakeCache:
    instances: list[_FakeCache] = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.layers = []
        _FakeCache.instances.append(self)


@pytest.fixture
def fake_cuda(monkeypatch):
    """Replace the CUDA graph machinery and the static cache so the decode loop runs on CPU tensors."""
    _FakeCache.instances = []
    transformers = types.ModuleType("transformers")
    transformers.StaticCache = _FakeCache
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    graph_class = MagicMock()
    monkeypatch.setattr(torch.cuda, "CUDAGraph", graph_class)
    monkeypatch.setattr(torch.cuda, "graph", lambda *args, **kwargs: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "Stream", MagicMock())
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", MagicMock())
    return graph_class


def _model_with_token(token: int) -> MagicMock:
    logits = torch.zeros(1, 1, _VOCAB)
    logits[0, 0, token] = 10.0
    model = MagicMock()
    model.return_value.logits = logits
    return model


class TestGraphTokens:
    def test_yields_max_tokens_and_sizes_the_cache_for_prompt_plus_budget(self, fake_cuda):
        prompt = torch.tensor([[1, 2, 3, 4]])
        tokens = list(enhancer_decode.graph_tokens(_model_with_token(9), prompt, max_tokens=5, temperature=0.0, penalty=1.5))
        assert len(tokens) == 5
        assert _FakeCache.instances[0].kwargs["max_cache_len"] == 4 + 5

    @pytest.mark.parametrize(
        ("settings", "expected"),
        [({"top_k": 1}, 0), ({"top_p": 0.01}, 0), ({"top_k": 1, "suppress": [0]}, 1)],
        ids=["top_k", "top_p", "suppress"],
    )
    def test_the_sampling_settings_reach_the_choice_of_every_token(self, fake_cuda, settings, expected):
        # At this temperature the 50 best tokens are almost equally likely, so only the setting can make every token the same one.
        model = MagicMock()
        model.return_value.logits = torch.linspace(1.0, 0.0, _VOCAB).view(1, 1, _VOCAB)
        torch.manual_seed(11)
        tokens = list(enhancer_decode.graph_tokens(model, torch.tensor([[1, 2]]), max_tokens=4, temperature=100.0, penalty=0.0, **settings))
        assert tokens == [expected] * 4


class TestStaticCache:
    def test_a_cache_without_sliding_layers_is_the_static_cache_as_it_is(self, fake_cuda):
        cache = enhancer_decode._static_cache("config", 12, 4)
        assert cache is _FakeCache.instances[0]
        assert cache.kwargs == {"config": "config", "max_cache_len": 12}

    def test_sliding_layers_become_rings_of_the_window_plus_the_chunk_and_full_layers_stay(self, monkeypatch):
        from transformers.cache_utils import StaticLayer, StaticSlidingWindowLayer

        sliding = StaticSlidingWindowLayer(max_cache_len=5000, sliding_window=1024)
        full = StaticLayer(max_cache_len=5000)
        linear = types.SimpleNamespace()  # a linear-attention layer (Qwen3.5) has no is_sliding
        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(StaticCache=lambda **kwargs: types.SimpleNamespace(layers=[sliding, full, linear])))
        cache = enhancer_decode._static_cache("config", 5000, 256)
        ring = cache.layers[0]
        assert ring.is_sliding
        assert (ring.window, ring.max_cache_len) == (1024, 1024 + 256 - 1)
        assert cache.layers[1] is full
        assert cache.layers[2] is linear

    def test_a_ring_never_outgrows_a_cache_shorter_than_its_window_and_chunk(self, monkeypatch):
        from transformers.cache_utils import StaticSlidingWindowLayer

        sliding = StaticSlidingWindowLayer(max_cache_len=300, sliding_window=1024)
        monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(StaticCache=lambda **kwargs: types.SimpleNamespace(layers=[sliding])))
        ring = enhancer_decode._static_cache("config", 300, 256).layers[0]
        assert (ring.window, ring.max_cache_len) == (300, 300)

    def test_a_ring_writes_each_token_at_its_position_modulo_the_slots_and_counts_in_a_tensor(self):
        layer = enhancer_decode._ring_layer_class()(window=3, slots=4)
        for token in range(6):
            keys, _ = layer.update(torch.full((1, 1, 1, 2), float(token)), torch.zeros(1, 1, 1, 2))
        assert keys[0, 0, :, 0].tolist() == [4.0, 5.0, 2.0, 3.0]
        assert layer.cumulative_length.item() == 6
