"""Tests for the H3 lean forward, on a tiny random transformer and the CPU.

The lean forward must return exactly what the stock forward returns, at every timestep and with a PEFT adapter in place, and must
have let go of the float32 video and audio embeddings by the time the first block runs.
"""

from __future__ import annotations

import ast
import gc
import inspect
import textwrap
import weakref

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("diffusers")

from tests.backends.cuda._h3_helpers import layout_inputs, tiny_layout, tiny_transformer  # noqa: E402

from zvisiongenerator.backends.cuda.video.h3.lean_forward import install_lean_forward  # noqa: E402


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
    want, call = _stock(tiny_transformer(), _call(timestep))
    transformer = tiny_transformer()
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
    assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))


def test_the_lean_forward_is_bit_identical_with_a_peft_adapter_in_place() -> None:
    pytest.importorskip("peft")
    from peft import LoraConfig

    def adapted():
        transformer = tiny_transformer()
        transformer.add_adapter(LoraConfig(r=4, lora_alpha=8, init_lora_weights=False, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
        return transformer

    want, call = _stock(adapted(), _call())
    transformer = adapted()
    install_lean_forward(transformer)
    with torch.no_grad():
        got = transformer(**call)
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


def _statements(function) -> list[ast.stmt]:
    """Return the top-level statements of *function*'s body, without its docstring."""
    node = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    assert isinstance(node, ast.FunctionDef)
    return [s for s in node.body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]


def _without_gradient_checkpointing(statements: list[ast.stmt]) -> list[ast.stmt]:
    """Replace the stock forward's checkpointing branch in its block loop by the branch this path runs."""
    for statement in statements:
        if isinstance(statement, ast.For):
            statement.body = [s.orelse[0] if isinstance(s, ast.If) and "gradient_checkpointing" in ast.unparse(s.test) else s for s in statement.body]
    return statements


def test_the_lean_forward_is_the_stock_forward_of_the_pinned_diffusers_less_the_known_differences() -> None:
    """Fail loudly when a diffusers upgrade changes the forward the lean copy was taken from: re-copy it, then update this."""
    import diffusers
    from diffusers.models.transformers.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    from zvisiongenerator.backends.cuda.video.h3 import lean_forward

    assert diffusers.__version__ == "0.42.0"
    stock = _without_gradient_checkpointing(_statements(MiniMaxH3Transformer3DModel.forward.__wrapped__))
    # The stock tail is `if not return_dict: return (video, audio)` then the output class; this path returns the tuple.
    assert isinstance(stock[-2], ast.If)
    assert isinstance(stock[-1], ast.Return)
    assert "MiniMaxH3TransformerOutput" in ast.unparse(stock[-1])
    stock = [*stock[:-2], *stock[-2].body]
    lean = _statements(lean_forward._forward)
    # The lean copy moves the two imports into the body, guards return_dict, and releases the embeddings with `del`.
    assert [type(s) for s in lean[:3]] == [ast.ImportFrom, ast.ImportFrom, ast.If]
    assert [lean[0].names[0].name, lean[1].names[0].name] == ["get_parameter_dtype", "MINIMAX_H3_MODALITY_NUM"]
    assert "return_dict" in ast.unparse(lean[2].test)
    lean = [s for s in lean[3:] if not isinstance(s, ast.Delete)]
    # The lean copy takes the text already refined: the two front-end calls are gone and the text rows are ``encoder_hidden_states``.
    stock_text = [ast.unparse(s) for s in stock if "self.context_embedder(" not in ast.unparse(s) and "self.token_refiner(" not in ast.unparse(s)]
    assert [ast.unparse(s) for s in lean] == [text.replace("text_embeds", "encoder_hidden_states") for text in stock_text]
