"""Pin what the macOS LTX backend's BT.709 writer relies on in the vendored ffmpeg command.

``backends/mac/video._install_bt709_writer`` replaces ``build_ffmpeg_command`` in the two vendored modules that call it, and adds
``-vf`` and the colour tags before the output path. The vendored source is read as a syntax tree and the builder is run on its own,
so this runs on Linux, where MLX is not installed. A failure after ``make update-ltx`` means the wrapper no longer fits the builder.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests._paths import REPO_ROOT

PACKAGES = REPO_ROOT / "packages"
VIDEO_VAE = PACKAGES / "ltx_core_mlx" / "model" / "video_vae" / "video_vae.py"
BLOCKS = PACKAGES / "ltx_pipelines_mlx" / "utils" / "blocks.py"
NAME = "build_ffmpeg_command"
PARAMETERS = ["ffmpeg", "out_w", "out_h", "frame_rate", "audio_path", "output_path"]


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"))


def _builder() -> ast.FunctionDef:
    return next(node for node in _tree(VIDEO_VAE).body if isinstance(node, ast.FunctionDef) and node.name == NAME)


def _builder_argv(audio_path: str | None) -> list[str]:
    """Run the vendored builder alone, on a stand-in for nothing else, and return its argv."""
    namespace: dict[str, object] = {}
    exec(compile(ast.Module(body=[_builder()], type_ignores=[]), str(VIDEO_VAE), "exec"), namespace)  # noqa: S102
    return namespace[NAME]("ffmpeg", 704, 480, 24.0, audio_path, "out.mp4")  # type: ignore[operator]


def _calls(tree: ast.Module) -> list[tuple[ast.Call, bool]]:
    """Return every call of the builder by bare name, with whether it sits inside a function body."""
    found: list[tuple[ast.Call, bool]] = []

    def visit(node: ast.AST, in_function: bool) -> None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == NAME:
            found.append((node, in_function))
        inside = in_function or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        for child in ast.iter_child_nodes(node):
            visit(child, inside)

    visit(tree, False)
    return found


def test_the_builder_keeps_its_parameters() -> None:
    args = _builder().args
    assert [arg.arg for arg in [*args.posonlyargs, *args.args]] == PARAMETERS
    assert not args.kwonlyargs and args.vararg is None and args.kwarg is None


@pytest.mark.parametrize("audio_path", [None, "voice.wav"], ids=["silent", "with-audio"])
def test_the_argv_has_no_video_filter_and_ends_with_the_output_path(audio_path) -> None:
    argv = _builder_argv(audio_path)

    assert argv[-1] == "out.mp4"
    assert "-vf" not in argv and "-filter:v" not in argv


@pytest.mark.parametrize("path", [VIDEO_VAE, BLOCKS], ids=["video_vae", "blocks"])
def test_both_call_sites_look_the_name_up_in_their_module_at_call_time(path) -> None:
    tree = _tree(path)
    calls = _calls(tree)

    assert calls, f"{path.name} no longer calls {NAME}"
    assert all(in_function for _, in_function in calls), f"{path.name} calls {NAME} outside a function"
    # The module-level name is what the wrapper replaces: a def in video_vae, an import by name in blocks.
    defined = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    imported = {alias.asname or alias.name for node in tree.body if isinstance(node, ast.ImportFrom) for alias in node.names}
    assert NAME in defined | imported
    # A default value would keep the original alive past the replacement.
    defaults = [default for node in ast.walk(tree) if isinstance(node, ast.arguments) for default in [*node.defaults, *node.kw_defaults]]
    assert not any(isinstance(default, ast.Name) and default.id == NAME for default in defaults)


def test_no_other_vendored_module_builds_the_command() -> None:
    users = {path.relative_to(PACKAGES) for package in ("ltx_core_mlx", "ltx_pipelines_mlx") for path in (PACKAGES / package).rglob("*.py") if NAME in path.read_text(encoding="utf-8")}

    assert users == {VIDEO_VAE.relative_to(PACKAGES), BLOCKS.relative_to(PACKAGES)}
