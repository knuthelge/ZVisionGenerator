"""The cut-out runner: header check, full read, the saved copy and the events of the job."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from tests._images import SIDEWAYS_UPRIGHT_SIZE, is_reddish, write_cutout, write_sideways_photo
from zvisiongenerator.core.types import StageOutcome
from zvisiongenerator.cutout_runner import check_cutout_source, cutout_config, read_cutout_source, run_cutout, save_cutout
from zvisiongenerator.utils.interactive import SkipSignal
from zvisiongenerator.utils.provenance import embed_png_config, read_png_config

_CONFIG = {"model": "m", "generation": {"steps": 4}}


def _save_png(path: Path, *, size: tuple[int, int] = (6, 4), mode: str = "RGB", config: dict | None = _CONFIG, prompt: str | None = "a red lake") -> Path:
    info = PngInfo()
    if prompt is not None:
        info.add_text("Description", prompt)
    if config is not None:
        embed_png_config(info, config)
    Image.new(mode, size, (200, 30, 30, 255)[: len(mode)]).save(path, pnginfo=info)
    return path


def _chain(cut: Image.Image | None = None) -> MagicMock:
    chain = MagicMock()
    chain.cut_out.return_value = cut or Image.new("RGBA", (6, 4), (200, 30, 30, 0))
    return chain


def _events(callback: MagicMock) -> list[str]:
    return [call.args[0]["type"] for call in callback.call_args_list]


def _run(path: Path, chain: MagicMock | None = None, **kwargs):
    callback = MagicMock()
    create = MagicMock(return_value=chain or _chain())
    outcome = run_cutout(path, create_chain=create, progress_callback=callback, **kwargs)
    return outcome, callback, create


def test_the_output_is_named_cutout_then_counted_and_the_original_is_untouched(tmp_path):
    source = _save_png(tmp_path / "a.png")
    before = source.read_bytes()

    first, _, _ = _run(source)
    second, _, _ = _run(source)

    assert first is StageOutcome.success and second is StageOutcome.success
    assert (tmp_path / "a_cutout.png").is_file() and (tmp_path / "a_cutout_2.png").is_file()
    assert source.read_bytes() == before
    with Image.open(tmp_path / "a_cutout.png") as saved:
        assert saved.mode == "RGBA" and saved.getpixel((0, 0))[3] == 0


def test_a_png_config_gets_copied_from_and_transparent(tmp_path):
    source = _save_png(tmp_path / "a.png")

    _run(source)

    config = read_png_config(tmp_path / "a_cutout.png")
    assert config is not None
    assert config["generation"] == {"steps": 4, "transparent": True}
    assert config["model"] == "m"
    assert config["copied_from"].endswith("a.png")


def test_a_jpeg_gives_no_config_but_keeps_the_prompt(tmp_path):
    source = tmp_path / "a.jpg"
    exif = Image.Exif()
    exif[0x010E] = "a red lake"
    Image.new("RGB", (6, 4), (200, 30, 30)).save(source, exif=exif)

    _run(source)

    out = tmp_path / "a_cutout.png"
    assert read_png_config(out) is None
    with Image.open(out) as saved:
        assert saved.info.get("Description") == "a red lake"


def test_a_partly_transparent_source_is_refused_by_both_reads_and_builds_no_chain(tmp_path):
    source = Path(write_cutout(tmp_path / "cut.png"))

    with pytest.raises(ValueError, match=r"^cut\.png already has a transparent background\.$"):
        check_cutout_source(source)
    with pytest.raises(ValueError, match=r"^cut\.png already has a transparent background\.$"):
        read_cutout_source(source)
    outcome, callback, create = _run(source)

    assert outcome is StageOutcome.failed
    create.assert_not_called()
    assert not (tmp_path / "cut_cutout.png").exists()
    assert _events(callback)[-1] == "batch_failed"
    assert callback.call_args_list[-1].args[0]["message"] == "cut.png already has a transparent background."


def test_an_opaque_rgba_source_is_accepted(tmp_path):
    source = _save_png(tmp_path / "rgba.png", mode="RGBA")

    check = check_cutout_source(source)
    cutting = read_cutout_source(source)

    assert (check.width, check.height) == (6, 4)
    assert cutting.image.mode == "RGB"


def test_a_sideways_source_is_cut_upright_and_checked_at_its_upright_size(tmp_path):
    source = Path(write_sideways_photo(tmp_path / "phone.jpg"))
    chain = _chain(Image.new("RGBA", SIDEWAYS_UPRIGHT_SIZE, (0, 0, 0, 0)))

    check = check_cutout_source(source)
    _run(source, chain)

    assert (check.width, check.height) == SIDEWAYS_UPRIGHT_SIZE
    sent = chain.cut_out.call_args.args[0]
    assert sent.size == SIDEWAYS_UPRIGHT_SIZE and sent.mode == "RGB"
    assert is_reddish(sent.getpixel((10, 2)))


def test_the_check_reports_the_prompt_and_refuses_what_is_not_an_image(tmp_path):
    source = _save_png(tmp_path / "a.png")
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"nope")

    assert check_cutout_source(source).prompt == "a red lake"
    with pytest.raises(ValueError, match=r"^broken\.png can't have its background removed: the file isn't a readable image\.$"):
        check_cutout_source(broken)
    with pytest.raises(FileNotFoundError):
        check_cutout_source(tmp_path / "gone.png")
    with pytest.raises(FileNotFoundError):
        read_cutout_source(tmp_path / "gone.png")


def test_a_wide_pixel_format_fails_the_read_with_the_refusal(tmp_path):
    path = tmp_path / "wide.tif"
    Image.new("F", (4, 4)).save(path)

    check_cutout_source(path)
    with pytest.raises(ValueError, match=r"^wide\.tif can't have its background removed: its pixel format \(F\) isn't supported\.$"):
        read_cutout_source(path)


def test_cutout_config_is_pure_and_none_maps_to_none(tmp_path):
    assert cutout_config(None, tmp_path / "a.png") is None
    original = {"model": "m"}

    result = cutout_config(original, tmp_path / "a.png")

    assert result is not None and result["generation"] == {"transparent": True}
    assert original == {"model": "m"}


def test_save_cutout_writes_beside_the_source(tmp_path):
    source = read_cutout_source(_save_png(tmp_path / "a.png"))

    saved = save_cutout(source, Image.new("RGBA", (6, 4), (1, 2, 3, 0)))

    assert saved == tmp_path / "a_cutout.png"


def test_a_stop_before_the_run_leaves_no_file_and_builds_no_chain(tmp_path):
    source = _save_png(tmp_path / "a.png")
    skip = SkipSignal()
    skip._action = "quit"

    outcome, callback, create = _run(source, skip_signal=skip)

    assert outcome is StageOutcome.skipped
    assert _events(callback) == ["batch_started", "prompt_started", "batch_cancelled"]
    create.assert_not_called()
    assert not (tmp_path / "a_cutout.png").exists()


def test_a_stop_after_the_cut_out_leaves_no_file(tmp_path):
    source = _save_png(tmp_path / "a.png")
    skip = SkipSignal()
    chain = _chain()
    chain.cut_out.side_effect = lambda image: (setattr(skip, "_action", "quit"), Image.new("RGBA", (6, 4)))[1]

    outcome, callback, _ = _run(source, chain, skip_signal=skip)

    assert outcome is StageOutcome.skipped
    assert not (tmp_path / "a_cutout.png").exists()
    assert _events(callback)[-1] == "batch_cancelled"
    assert "output_path" not in next(call.args[0] for call in callback.call_args_list if call.args[0]["type"] == "generation_finished")
    chain.close.assert_called_once()


def test_a_failing_cut_out_closes_the_chain_and_fails_the_run(tmp_path):
    source = _save_png(tmp_path / "a.png")
    chain = _chain()
    chain.cut_out.side_effect = RuntimeError("CUDA out of memory")

    outcome, callback, _ = _run(source, chain)

    assert outcome is StageOutcome.failed
    chain.close.assert_called_once()
    assert not (tmp_path / "a_cutout.png").exists()
    finished = next(call.args[0] for call in callback.call_args_list if call.args[0]["type"] == "generation_finished")
    assert finished["status"] == "failed" and "CUDA out of memory" in finished["message"]
    assert _events(callback)[-1] == "batch_failed"


def test_the_events_of_a_successful_run_come_in_order(tmp_path):
    source = _save_png(tmp_path / "a.png")

    outcome, callback, _ = _run(source)

    assert outcome is StageOutcome.success
    assert _events(callback) == [
        "batch_started",
        "prompt_started",
        "generation_started",
        "workflow_started",
        "workflow_stage_started",
        "workflow_stage_completed",
        "workflow_finished",
        "generation_finished",
        "batch_completed",
    ]
    finished = callback.call_args_list[7].args[0]
    assert finished["status"] == "success" and finished["output_path"] == str(tmp_path / "a_cutout.png")
    assert callback.call_args_list[3].args[0]["stage_name"] == "matte"
