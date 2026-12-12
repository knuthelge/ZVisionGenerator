"""Tests for the H3 lean forward, on a tiny random transformer and the CPU.

The lean forward must return exactly what the stock forward returns, in every packed layout, dtype and row chunking and with a PEFT
adapter in place, and must let go of its temporaries (the float32 embeddings, the attention output, the modulated norms) as soon as they
are used. The fp32 patch projections and heads are compared through a row-wise linear: a GEMM's rounding depends on its row count on a CPU
(and a GPU), so the stock forward's one GEMM over all rows and the lean forward's chunks may differ in the last bit of a float32 sum;
what the lean forward does around the GEMMs must not.
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import textwrap
import weakref
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from tests.backends.cuda._h3_helpers import AUDIO_TAG, PATCH, TEXT_TAG, VIDEO_TAG, layout_inputs, rowwise_projections, tiny_layout, tiny_transformer  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3 import lean_forward  # noqa: E402
from zvisiongenerator.backends.cuda.video.h3.lean_forward import install_lean_forward  # noqa: E402
from zvisiongenerator.backends.cuda.video.token_chunking import chunk_tokens  # noqa: E402


def _call(timestep: float = 0.5) -> dict:
    layout = tiny_layout()
    rows = layout.text_tokens + len(layout.audio_indices) + len(layout.video_indices)
    return {**layout_inputs(layout), "timestep": torch.tensor([timestep]), "timestep_indices": torch.zeros(rows, dtype=torch.long), "return_dict": False, **layout.kwargs}


def _stock(transformer, call: dict) -> tuple[tuple[torch.Tensor, torch.Tensor], dict]:
    """Run the stock forward and return its outputs with *call* carrying the text rows its context embedder and token refiner made.

    The lean forward takes the text already refined, so it is given the very rows the stock forward computed itself.
    """
    refined: list[torch.Tensor] = []
    transformer.token_refiner.register_forward_hook(lambda _module, _args, output: refined.append(output))
    with torch.no_grad():
        outputs = transformer(**call)
    return outputs, {**call, "encoder_hidden_states": refined[0]}


def _refined(call: dict) -> dict:
    """Return *call* with its text refined by the tiny transformer's own front end, for a lean forward that does not compare against the stock one."""
    from zvisiongenerator.backends.cuda.video.h3.text_conditioning import detach_front_end

    refined = detach_front_end(tiny_transformer()).refine(call["encoder_hidden_states"], torch.device("cpu"))
    return {**call, "encoder_hidden_states": refined}


def _transformer(dtype: torch.dtype | None = None, *, rowwise: bool = True):
    """Return the tiny transformer, with every parameter cast to *dtype* when given (else the checkpoint's bf16 / fp32 mix)."""
    transformer = tiny_transformer()
    if dtype is not None:
        transformer = transformer.to(dtype)
    return rowwise_projections(transformer) if rowwise else transformer


def _ref_layout(num_audio: int):
    from zvisiongenerator.utils.h3_ref2va import ref2va_sequence

    tags = [TEXT_TAG] * 4
    return ref2va_sequence(
        tags, [(1, 4, 4)], latent_frames=3, latent_height=8, latent_width=8, audio_latents=num_audio, anchors=["first"], patch=PATCH, audio_channels=2, audio_tag=AUDIO_TAG, video_tag=VIDEO_TAG
    )


def _plain_layout(num_audio: int, anchors: tuple[str, ...]):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

    tags = torch.tensor([TEXT_TAG, TEXT_TAG, VIDEO_TAG, TEXT_TAG])
    return MiniMaxH3PrepareLayoutStep.build_packed_sequence(tags, 3, 8, 8, num_audio, PATCH, 2, AUDIO_TAG, VIDEO_TAG, anchors)


def _case(name: str) -> dict:
    """Return the forward's inputs for the packed layout *name*, with timestep rows that differ by condition and modality."""
    from zvisiongenerator.backends.cuda.video.h3.schedule import row_timesteps

    held_video = held_audio = 0
    if name == "refs":
        packed = _ref_layout(3)
        held_video = packed.keyframe_rows
    elif name == "keyframes":
        packed = _plain_layout(3, ("first", "last"))
        held_video = packed[5]
    elif name == "extend_tail":
        packed = _plain_layout(3, ())
        held_video, held_audio = 16, 2  # the tail's first latent frame and the first two audio latents are held
    elif name == "text_only":
        packed = _plain_layout(3, ())
    elif name == "no_audio":
        packed = _plain_layout(0, ())
    else:
        raise AssertionError(name)
    position_ids, token_tags, video_indices, audio_indices, text_indices = (
        (packed.position_ids, packed.token_tags, packed.video_indices, packed.audio_indices, packed.text_indices) if hasattr(packed, "position_ids") else packed[:5]
    )
    timestep, timestep_indices = row_timesteps(video_indices, audio_indices, len(text_indices), 0.6, 0.7, condition_video_rows=held_video, condition_audio_rows=held_audio)
    generator = torch.Generator().manual_seed(3)
    return {
        "hidden_states": torch.randn(1, len(video_indices), 96, generator=generator),
        "audio_hidden_states": torch.randn(1, len(audio_indices), 32, generator=generator),
        "encoder_hidden_states": torch.randn(1, len(text_indices), 48, generator=generator),
        "timestep": timestep,
        "timestep_indices": timestep_indices,
        "token_tags": token_tags,
        "position_ids": position_ids,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
        "return_dict": False,
    }


_CASES = ["text_only", "no_audio", "keyframes", "refs", "extend_tail"]


def _watch_embeddings(transformer) -> dict[str, weakref.ref]:
    """Track the outputs of the two patch projections and return the references the first block finds still alive."""
    refs: dict[str, weakref.ref] = {}
    transformer.proj_in.register_forward_hook(lambda _m, _a, out: refs.__setitem__("video", weakref.ref(out)))
    transformer.audio_proj_in.register_forward_hook(lambda _m, _a, out: refs.__setitem__("audio", weakref.ref(out)))
    alive: dict[str, weakref.ref] = {}

    def at_first_block(_module, _args) -> None:
        gc.collect()
        alive.update({name: ref for name, ref in refs.items() if ref() is not None})

    transformer.transformer_blocks[0].register_forward_pre_hook(at_first_block)
    return alive


@pytest.mark.parametrize("timestep", [0.05, 0.5, 0.999])
def test_the_lean_forward_is_bit_identical_to_the_stock_forward(timestep: float) -> None:
    want, call = _stock(_transformer(), _call(timestep))
    transformer = _transformer()
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("row_chunk", [4096, 5])
@pytest.mark.parametrize("dtype", [None, torch.float32])
@pytest.mark.parametrize("case", _CASES)
def test_the_lean_forward_is_bit_identical_in_every_layout_dtype_and_chunking(monkeypatch, case: str, dtype, row_chunk: int) -> None:
    """The whole sequence in one chunk, and in chunks of 5 rows that split every modality's rows at odd places; bf16 blocks with fp32 heads, and all fp32."""
    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", row_chunk)
    want, call = _stock(_transformer(dtype), _case(case))
    transformer = _transformer(dtype)
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert [t.shape for t in got] == [t.shape for t in want]
    assert all(a.dtype == b.dtype and torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_the_lean_forward_with_the_real_projections_differs_from_the_stock_one_by_at_most_float_rounding() -> None:
    want, call = _stock(_transformer(rowwise=False), _case("keyframes"))
    transformer = _transformer(rowwise=False)
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.allclose(a, b, rtol=1e-5, atol=1e-5) for a, b in zip(got, want, strict=True))


def test_the_lean_forward_is_bit_identical_with_a_peft_adapter_in_place() -> None:
    pytest.importorskip("peft")
    from peft import LoraConfig

    def adapted():
        transformer = tiny_transformer()
        transformer.add_adapter(LoraConfig(r=4, lora_alpha=8, init_lora_weights=False, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        return rowwise_projections(transformer)

    want, call = _stock(adapted(), _call())
    transformer = adapted()
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_the_lean_forward_with_the_real_float32_projections_in_chunks_stays_within_float_rounding(monkeypatch) -> None:
    """Chunks of 5 rows give the patch projections and heads other GEMM shapes than the stock forward's: all float32 here, so a rounding is a few ulps, not a flipped bfloat16 bit."""
    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", 5)
    want, call = _stock(_transformer(torch.float32, rowwise=False), _case("keyframes"))
    transformer = _transformer(torch.float32, rowwise=False)
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.allclose(a, b, rtol=1e-4, atol=1e-5) for a, b in zip(got, want, strict=True))


@pytest.mark.parametrize("row_chunk", [4096, 5])
def test_the_lean_forward_is_bit_identical_with_adapters_on_the_feed_forward_and_the_attention_and_a_lora_scale(monkeypatch, row_chunk: int) -> None:
    pytest.importorskip("peft")
    from peft import LoraConfig

    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", row_chunk)

    def adapted():
        transformer = tiny_transformer()
        transformer.add_adapter(LoraConfig(r=4, lora_alpha=8, init_lora_weights=False, target_modules=["to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2"]))
        chunk_tokens([block.ff for block in transformer.transformer_blocks], 3)
        return rowwise_projections(transformer)

    want, call = _stock(adapted(), {**_case("extend_tail"), "attention_kwargs": {"scale": 0.5}})
    transformer = adapted()
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def _int8_processor():
    """Return the INT8 attention processor with SDPA stand-ins for comfy-kitchen's kernels, as the attention tests do."""
    from types import SimpleNamespace as Quantized

    from zvisiongenerator.backends.cuda.video.h3.attention import Int8AttnProcessor

    def sdpa(q, k, v, *, scale=None, attn_mask=None):
        return torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, scale=scale)

    return Int8AttnProcessor(
        lambda q, k, v, *, scale=None, attn_mask=None: Quantized(q=q.clone(), k=k.clone(), v=v.clone(), scale=scale, attn_mask=attn_mask),
        lambda x: sdpa(x.q, x.k, x.v, scale=x.scale, attn_mask=x.attn_mask),
    )


@pytest.mark.parametrize("row_chunk", [4096, 5])
def test_the_lean_forward_is_bit_identical_through_the_int8_attention_processor(monkeypatch, row_chunk: int) -> None:
    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", row_chunk)
    want_model = _transformer()
    want_model.set_attn_processor(_int8_processor())
    want, call = _stock(want_model, _case("refs"))
    transformer = _transformer()
    transformer.set_attn_processor(_int8_processor())
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_the_lean_forward_does_not_write_into_its_inputs_and_repeats_on_the_same_refined_text(monkeypatch) -> None:
    """The sampler passes the same refined text and a view of the latents at every step; the transformer has no text front end then."""
    from zvisiongenerator.backends.cuda.video.h3.text_conditioning import detach_front_end

    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", 5)
    call = _case("extend_tail")
    transformer = _transformer()
    refined = detach_front_end(transformer).refine(call["encoder_hidden_states"], torch.device("cpu"))
    call = {**call, "encoder_hidden_states": refined}
    install_lean_forward(transformer)
    assert transformer.context_embedder is None and transformer.token_refiner is None
    before = {name: value.clone() for name, value in call.items() if isinstance(value, torch.Tensor)}
    with torch.no_grad():
        first = transformer(**call)
        second = transformer(**call)
    assert all(torch.equal(call[name], value) for name, value in before.items())
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_the_lean_forward_is_bit_identical_through_the_folded_adaln_tables(monkeypatch) -> None:
    from zvisiongenerator.backends.cuda.video.h3.adaln import build_tables, compute_temb, install_fold

    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", 5)
    call = _case("extend_tail")
    key = tuple(float(v) for v in call["timestep"].tolist())

    def folded(*, lean: bool):
        transformer = _transformer()
        temb = {key: compute_temb(transformer.time_proj, transformer.time_embedder, key, "cpu")}
        install_fold(transformer, [build_tables(block.adaln_proj, temb) for block in transformer.transformer_blocks])
        if lean:
            install_lean_forward(transformer)
        return transformer

    want, call = _stock(folded(lean=False), call)
    with torch.no_grad():
        got = folded(lean=True)(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_the_lean_forward_has_let_go_of_the_embeddings_when_the_first_block_runs() -> None:
    transformer = tiny_transformer()
    install_lean_forward(transformer)
    alive = _watch_embeddings(transformer)
    with torch.no_grad():
        transformer(**_refined(_call()))
    assert alive == {}


def test_the_stock_forward_still_holds_the_embeddings_at_the_first_block() -> None:
    transformer = tiny_transformer()
    alive = _watch_embeddings(transformer)
    with torch.no_grad():
        transformer(**_call())
    assert set(alive) == {"video", "audio"}


def test_forward_hooks_still_fire_around_the_lean_forward() -> None:
    transformer = tiny_transformer()
    install_lean_forward(transformer)
    seen: list[int] = []
    transformer.register_forward_pre_hook(lambda _module, _args, kwargs: seen.append(len(kwargs)), with_kwargs=True)
    with torch.no_grad():
        transformer(**_refined(_call()))
    assert len(seen) == 1


def test_the_lean_forward_returns_a_tuple_only() -> None:
    transformer = tiny_transformer()
    install_lean_forward(transformer)
    with pytest.raises(ValueError, match="return_dict=False"), torch.no_grad():
        transformer(**{**_refined(_call()), "return_dict": True})


# --- memory behaviour ---------------------------------------------------------------------------------------------------------------


class _LiveBytes(torch.utils._python_dispatch.TorchDispatchMode):
    """Count the bytes of the tensor storages that are alive, and the highest count since the last :meth:`reset_peak`.

    Every storage an operation produces is counted until it is freed, so the count follows what a GPU's allocator would hold (without its
    rounding and caching); a view shares its base's storage. Storages that only come in as arguments (weights, inputs) are not counted.
    """

    def __init__(self) -> None:
        super().__init__()
        self.live = 0
        self.peak = 0
        self._sizes: dict[int, int] = {}
        self._outside: set[int] = set()

    def track(self, tensor: torch.Tensor) -> None:
        storage = tensor.untyped_storage()
        pointer = storage.data_ptr()
        if pointer == 0 or pointer in self._sizes or pointer in self._outside:
            return
        self._sizes[pointer] = storage.nbytes()
        self.live += storage.nbytes()
        self.peak = max(self.peak, self.live)
        weakref.finalize(storage, self._free, pointer)

    def _free(self, pointer: int) -> None:
        self.live -= self._sizes.pop(pointer)

    def reset_peak(self) -> None:
        self.peak = self.live

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        for leaf in torch.utils._pytree.tree_leaves((args, kwargs)):
            if isinstance(leaf, torch.Tensor) and leaf.untyped_storage().data_ptr() not in self._sizes:
                self._outside.add(leaf.untyped_storage().data_ptr())
        out = func(*args, **(kwargs or {}))
        for leaf in torch.utils._pytree.tree_leaves(out):
            if isinstance(leaf, torch.Tensor):
                self.track(leaf)
        return out


def _liveness_run(transformer, call: dict) -> SimpleNamespace:
    """Run one forward and return the peak of live bytes above the rotary tables in the packing, in the last block from its feed-forward on, and in the output heads."""
    counter = _LiveBytes()
    marks = SimpleNamespace(feed_forward_peak=0, packing_peak=0, projection_peak=0, sequence_bytes=0, baseline=0)
    first, last = transformer.transformer_blocks[0], transformer.transformer_blocks[-1]

    def at_first_block(_module, args) -> None:
        marks.packing_peak = counter.peak
        marks.sequence_bytes = args[0].untyped_storage().nbytes()

    def at_block_end(_module, _args, _output) -> None:
        counter.reset_peak()

    def at_rope_end(_module, _args, _output) -> None:
        """Count from here: the rotary tables live through the forward in both versions, and the rope's own temporaries are theirs."""
        marks.baseline = counter.live
        counter.reset_peak()

    transformer.rope.register_forward_hook(at_rope_end)
    first.register_forward_pre_hook(at_first_block)
    last.ff.register_forward_pre_hook(lambda _module, _args: counter.reset_peak())
    last.register_forward_hook(lambda _module, _args, output: setattr(marks, "feed_forward_peak", counter.peak))
    last.register_forward_hook(at_block_end)
    with counter, torch.no_grad():
        outputs = transformer(**call)
    marks.projection_peak = counter.peak - sum(t.untyped_storage().nbytes() for t in outputs)  # the velocities are the result, not a temporary
    del outputs
    for name in ("packing_peak", "feed_forward_peak", "projection_peak"):
        setattr(marks, name, getattr(marks, name) - marks.baseline)
    return marks


def _large_case() -> dict:
    """Return a layout of a few thousand rows, so that an activation outweighs the weights and the chunks' temporaries."""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3PrepareLayoutStep

    from zvisiongenerator.backends.cuda.video.h3.schedule import row_timesteps

    packed = MiniMaxH3PrepareLayoutStep.build_packed_sequence(torch.full((4,), TEXT_TAG), 6, 32, 32, 10, PATCH, 2, AUDIO_TAG, VIDEO_TAG, ())
    position_ids, token_tags, video_indices, audio_indices, text_indices = packed[:5]
    timestep, timestep_indices = row_timesteps(video_indices, audio_indices, 4, 0.6, 0.7)
    generator = torch.Generator().manual_seed(4)
    return {
        "hidden_states": torch.randn(1, len(video_indices), 96, generator=generator),
        "audio_hidden_states": torch.randn(1, len(audio_indices), 32, generator=generator),
        "encoder_hidden_states": torch.randn(1, 4, 48, generator=generator),
        "timestep": timestep,
        "timestep_indices": timestep_indices,
        "token_tags": token_tags,
        "position_ids": position_ids,
        "video_indices": video_indices,
        "audio_indices": audio_indices,
        "text_indices": text_indices,
        "return_dict": False,
    }


def test_the_lean_forward_holds_far_fewer_full_sequences_than_the_stock_forward(monkeypatch) -> None:
    """In units of one hidden-size tensor of the sequence (H): packing, the last block's feed-forward and residual phase, and the output heads."""
    monkeypatch.setattr(lean_forward, "_ROW_CHUNK", 64)
    call = _large_case()

    stock = tiny_transformer()
    chunk_tokens([block.ff for block in stock.transformer_blocks], 64)
    stock_marks = _liveness_run(stock, call)
    _, lean_call = _stock(tiny_transformer(), call)

    lean = tiny_transformer()
    chunk_tokens([block.ff for block in lean.transformer_blocks], 64)
    install_lean_forward(lean)
    lean_marks = _liveness_run(lean, lean_call)

    unit = lean_marks.sequence_bytes
    assert unit == stock_marks.sequence_bytes
    assert unit > 100_000
    # Peaks above the rotary tables, in units of the packed sequence; the numbers are what the tiny model measures, with room for chunk temporaries.
    assert lean_marks.packing_peak <= 1.4 * unit  # the sequence and a chunk of embeddings
    assert stock_marks.packing_peak >= 4 * unit  # the sequence beside the float32 embeddings, a bfloat16 copy and the out-of-place copies
    assert lean_marks.feed_forward_peak <= 3.6 * unit  # block input (updated in place), modulated norm and feed-forward output
    assert stock_marks.feed_forward_peak >= 7 * unit
    assert lean_marks.projection_peak <= 1.6 * unit  # the sequence and chunks of the heads' inputs and outputs
    assert stock_marks.projection_peak >= 5 * unit


def _watch_block_temporaries(block) -> dict[str, weakref.ref]:
    """Track the attention output and the two modulated norms of *block* and return those still alive when its feed-forward starts."""
    refs: dict[str, weakref.ref] = {}
    block.attn.register_forward_hook(lambda _m, _a, out: refs.__setitem__("attn_output", weakref.ref(out)))
    block.attn.register_forward_pre_hook(lambda _m, args: refs.__setitem__("attention_input", weakref.ref(args[0])))
    block.ff.register_forward_pre_hook(lambda _m, args: refs.__setitem__("feed_forward_input", weakref.ref(args[0])))
    alive: dict[str, weakref.ref] = {}

    def at_feed_forward(_module, _args) -> None:
        gc.collect()
        alive.update({name: ref for name, ref in refs.items() if name != "feed_forward_input" and ref() is not None})

    block.ff.register_forward_pre_hook(at_feed_forward)
    return alive


def test_a_lean_block_has_let_go_of_the_attention_output_and_the_attention_input_when_the_feed_forward_starts() -> None:
    transformer = tiny_transformer()
    install_lean_forward(transformer)
    alive = _watch_block_temporaries(transformer.transformer_blocks[0])
    with torch.no_grad():
        transformer(**_refined(_call()))
    assert alive == {}


def test_the_stock_block_still_holds_the_attention_output_when_the_feed_forward_starts() -> None:
    transformer = tiny_transformer()
    alive = _watch_block_temporaries(transformer.transformer_blocks[0])
    with torch.no_grad():
        transformer(**_call())
    assert "attn_output" in alive


def test_a_lean_block_updates_and_returns_its_input() -> None:
    transformer = tiny_transformer()
    install_lean_forward(transformer)
    layout = tiny_layout()
    rows = layout.text_tokens + len(layout.audio_indices) + len(layout.video_indices)
    hidden = torch.randn(1, rows, 64).to(torch.bfloat16)
    before = hidden.clone()
    adaln_indices = torch.zeros(rows, dtype=torch.long)
    with torch.no_grad():
        rotary = transformer.rope(layout.kwargs["position_ids"])
        temb = transformer.time_embedder(transformer.time_proj(torch.tensor([0.5])))
        out = transformer.transformer_blocks[0](hidden, temb, adaln_indices, rotary)
    assert out is hidden
    assert not torch.equal(hidden, before)


# --- the pinned diffusers ---------------------------------------------------------------------------------------------------------------

_STOCK_SOURCE_SHA256 = {
    "MiniMaxH3Transformer3DModel.forward": "3e041a3400d58cf73d69e4eb540317d45b5f9631a73bb8e765447ca446ee1d41",
    "MiniMaxH3TransformerBlock.forward": "7b50739a0a2e2f6edb61b773b3eb0f482ba13ef6a68a64305c991cb20c7534e0",
    "MiniMaxH3AdaLayerNormOut.forward": "bc007bd63e4c2224f01f90def5d668a7b7c67a30234978c38bca9ec86ab470c7",
}


def test_the_stock_functions_the_lean_forwards_were_copied_from_are_those_of_the_pinned_diffusers() -> None:
    """Fail loudly when a diffusers upgrade changes a function ``lean_forward`` copies or reimplements: re-copy it, then update the digest.

    ``_forward`` is the stock ``MiniMaxH3Transformer3DModel.forward``, ``_block_forward`` the stock ``MiniMaxH3TransformerBlock.forward`` and
    ``_project_rows`` runs the stock ``MiniMaxH3AdaLayerNormOut.forward`` and the two output heads over chosen rows; the bit-identity tests
    above check each lean copy against the stock function, and this one pins the stock sources they were checked against.
    """
    import diffusers
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3AdaLayerNormOut, MiniMaxH3Transformer3DModel, MiniMaxH3TransformerBlock

    assert diffusers.__version__ == "0.42.0"
    stock = {
        "MiniMaxH3Transformer3DModel.forward": MiniMaxH3Transformer3DModel.forward.__wrapped__,
        "MiniMaxH3TransformerBlock.forward": MiniMaxH3TransformerBlock.forward,
        "MiniMaxH3AdaLayerNormOut.forward": MiniMaxH3AdaLayerNormOut.forward,
    }
    digests = {name: hashlib.sha256(textwrap.dedent(inspect.getsource(function)).encode()).hexdigest() for name, function in stock.items()}
    assert digests == _STOCK_SOURCE_SHA256
