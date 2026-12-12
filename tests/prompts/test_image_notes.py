"""Pin how a job's images are found, shrunk and described once each, and what is said when one can't be."""

from __future__ import annotations

import io
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from PIL import Image

from tests._factories import make_extend_source
from zvisiongenerator.core.video_types import ExtendCut
from zvisiongenerator.utils import video_frame
from zvisiongenerator.utils.image_notes import (
    CLIP_END_ROLE,
    FRAME_NOTE_INSTRUCTION,
    NOTE_FRAME,
    NOTE_MAX_PIXELS,
    NOTE_MAX_TOKENS,
    NOTE_REFERENCE,
    REFERENCE_NOTE_INSTRUCTION,
    ClipFrame,
    NoteSources,
    NotesOutcome,
    clip_end_of,
    describe_sources,
    job_note_sources,
    load_note_frame,
    load_note_image,
    unseen_message,
)
from zvisiongenerator.utils.prompt_enhance import ImageNotes


class _Seeing:
    """Describe an image by the path it was read from; raise for the paths in *broken*."""

    sees_images = True

    def __init__(self, broken: tuple[str, ...] = ()):
        self.broken = broken
        self.calls: list[dict] = []

    def describe(self, image, instruction, *, max_tokens, cancelled=None):
        self.calls.append({"image": image, "instruction": instruction, "max_tokens": max_tokens, "cancelled": cancelled})
        if image.info["path"] in self.broken:
            raise RuntimeError("out of memory")
        return f" A picture of {image.info['path']}.\n"


def _read(path: str) -> Image.Image:
    image = Image.new("RGB", (4, 4))
    image.info["path"] = path
    return image


_SOURCES = NoteSources(start="start.png", end="end.png", references=("a.png", "b.png"))


class TestJobNoteSources:
    def test_an_image_job_has_a_start_image_and_references_only(self):
        args = Namespace(image_path="s.png", end_image_path="e.png", reference_paths=["a.png", "b.png"])
        assert job_note_sources(args, mode="image") == NoteSources(start="s.png", end=None, references=("a.png", "b.png"))

    def test_a_video_job_adds_the_last_frame(self):
        args = Namespace(image_path="s.png", end_image_path="e.png", reference_paths=("a.png",))
        assert job_note_sources(args, mode="video") == NoteSources(start="s.png", end="e.png", references=("a.png",))

    def test_an_extend_has_the_clip_end_and_the_references_never_the_start_or_last_image(self):
        args = Namespace(extend_source=make_extend_source(), image_path="s.png", end_image_path="e.png", reference_paths=["a.png"])
        assert job_note_sources(args, mode="video") == NoteSources(clip_end=ClipFrame("/videos/clip.mp4", 48), references=("a.png",))

    def test_an_extend_cut_moves_the_clip_end_to_the_last_kept_frame(self):
        cut = ExtendCut(keep_frames=30, seconds=1.2, original=Path("/videos/clip.mp4"))
        args = Namespace(extend_source=make_extend_source(), extend_cut=cut, reference_paths=None)
        assert job_note_sources(args, mode="video").clip_end == ClipFrame("/videos/clip.mp4", 29)

    def test_an_extend_source_is_ignored_outside_video(self):
        args = Namespace(extend_source=make_extend_source(), image_path="s.png", reference_paths=[])
        assert job_note_sources(args, mode="image") == NoteSources(start="s.png")

    def test_a_job_without_images_is_empty(self):
        assert job_note_sources(Namespace(), mode="video").empty
        assert job_note_sources(Namespace(image_path=None, end_image_path="", reference_paths=[]), mode="image").empty

    def test_empty_means_no_path_at_all(self):
        assert NoteSources().empty
        assert not NoteSources(references=("a.png",)).empty

    def test_a_clip_end_alone_is_a_source(self):
        assert not NoteSources(clip_end=ClipFrame("clip.mp4", 48)).empty


class TestClipEndOf:
    def test_without_a_cut_it_is_the_last_frame_of_the_source(self):
        assert clip_end_of(make_extend_source(frame_count=49), None) == ClipFrame("/videos/clip.mp4", 48)

    def test_with_a_cut_it_is_the_last_kept_frame(self):
        cut = ExtendCut(keep_frames=30, seconds=1.2, original=Path("/videos/original.mp4"))
        assert clip_end_of(make_extend_source(), cut) == ClipFrame("/videos/clip.mp4", 29)


class TestLoadNoteFrame:
    @staticmethod
    def _png(size: tuple[int, int], mode: str = "RGB") -> bytes:
        buffer = io.BytesIO()
        Image.new(mode, size, "red").save(buffer, format="PNG")
        return buffer.getvalue()

    def test_a_large_frame_comes_back_rgb_and_shrunk_to_the_cap(self, monkeypatch):
        seen = []
        monkeypatch.setattr(video_frame, "extract_frame_png_at", lambda path, frame: seen.append((path, frame)) or self._png((2048, 2048), "RGBA"))
        image = load_note_frame(ClipFrame("/videos/clip.mp4", 48))
        assert seen == [(Path("/videos/clip.mp4"), 48)]
        assert image.mode == "RGB" and image.size == (512, 512) and image.size[0] * image.size[1] <= NOTE_MAX_PIXELS

    def test_a_small_frame_is_left_alone(self, monkeypatch):
        monkeypatch.setattr(video_frame, "extract_frame_png_at", lambda path, frame: self._png((64, 32)))
        assert load_note_frame(ClipFrame("clip.mp4", 0)).size == (64, 32)


class TestLoadNoteImage:
    def test_a_large_image_is_shrunk_to_the_cap_with_its_shape(self, tmp_path):
        Image.new("RGB", (2048, 2048), "red").save(tmp_path / "big.png")
        image = load_note_image(str(tmp_path / "big.png"))
        assert image.size[0] * image.size[1] <= NOTE_MAX_PIXELS and image.size == (512, 512)

    def test_a_wide_image_keeps_its_aspect_ratio(self, tmp_path):
        Image.new("RGB", (4000, 1000), "red").save(tmp_path / "wide.png")
        width, height = load_note_image(str(tmp_path / "wide.png")).size
        assert width * height <= NOTE_MAX_PIXELS and abs(width / height - 4) < 0.05

    def test_a_small_image_is_left_alone(self, tmp_path):
        Image.new("RGB", (64, 32), "blue").save(tmp_path / "small.png")
        assert load_note_image(str(tmp_path / "small.png")).size == (64, 32)

    def test_a_transparent_image_comes_back_flat_rgb_on_white(self, tmp_path):
        Image.new("RGBA", (8, 8), (0, 0, 0, 0)).save(tmp_path / "clear.png")
        image = load_note_image(str(tmp_path / "clear.png"))
        assert image.mode == "RGB" and image.getpixel((0, 0)) == (255, 255, 255)


class TestDescribeSources:
    def test_each_source_is_described_once_with_its_roles_instruction(self):
        enhancer = _Seeing()
        outcome = describe_sources(enhancer, _SOURCES, mode="video", read_image=_read)
        assert [(call["image"].info["path"], call["instruction"]) for call in enhancer.calls] == [
            ("start.png", FRAME_NOTE_INSTRUCTION),
            ("end.png", FRAME_NOTE_INSTRUCTION),
            ("a.png", REFERENCE_NOTE_INSTRUCTION),
            ("b.png", REFERENCE_NOTE_INSTRUCTION),
        ]
        assert {call["max_tokens"] for call in enhancer.calls} == {NOTE_MAX_TOKENS} == {160}
        assert outcome == NotesOutcome(
            notes=ImageNotes(start="A picture of start.png.", end="A picture of end.png.", references=("A picture of a.png.", "A picture of b.png.")),
            failures=(),
        )

    def test_the_default_reader_is_the_shrinking_loader(self, tmp_path):
        Image.new("RGB", (2048, 2048), "red").save(tmp_path / "big.png")
        enhancer = _Seeing()
        enhancer.describe = lambda image, instruction, *, max_tokens, cancelled=None: f"{image.size}"
        outcome = describe_sources(enhancer, NoteSources(start=str(tmp_path / "big.png")), mode="image")
        assert outcome.notes.start == "(512, 512)"

    def test_a_failing_image_is_collected_and_the_others_are_still_described(self):
        enhancer = _Seeing(broken=("end.png", "a.png"))
        outcome = describe_sources(enhancer, _SOURCES, mode="video", read_image=_read)
        assert outcome.failures == ("the last frame", "image 1")
        assert outcome.notes == ImageNotes(start="A picture of start.png.", end="", references=("", "A picture of b.png."))
        assert len(enhancer.calls) == 4

    def test_a_reader_that_fails_is_a_failure_too(self):
        def read(path):
            raise FileNotFoundError(path)

        outcome = describe_sources(_Seeing(), NoteSources(start="gone.png"), mode="image", read_image=read)
        assert outcome == NotesOutcome(notes=ImageNotes(), failures=("the start image",))

    def test_a_blank_answer_is_a_failure(self):
        enhancer = _Seeing()
        enhancer.describe = lambda image, instruction, *, max_tokens, cancelled=None: "  \n"
        assert describe_sources(enhancer, NoteSources(start="s.png"), mode="video", read_image=_read).failures == ("the first frame",)

    def test_the_roles_name_the_start_image_by_mode(self):
        broken = _Seeing(broken=("s.png",))
        assert describe_sources(broken, NoteSources(start="s.png"), mode="image", read_image=_read).failures == ("the start image",)
        assert describe_sources(broken, NoteSources(start="s.png"), mode="video", read_image=_read).failures == ("the first frame",)

    def test_a_missing_source_is_not_described_at_all(self):
        enhancer = _Seeing()
        outcome = describe_sources(enhancer, NoteSources(references=("a.png",)), mode="image", read_image=_read)
        assert len(enhancer.calls) == 1 and outcome.notes.start == "" and outcome.failures == ()

    def test_a_cancel_after_the_first_image_raises_and_stops_describing(self):
        enhancer = _Seeing()
        with pytest.raises(RuntimeError, match="cancelled"):
            describe_sources(enhancer, _SOURCES, mode="video", read_image=_read, cancelled=lambda: len(enhancer.calls) >= 1)
        assert len(enhancer.calls) == 1

    def test_the_cancel_callback_is_handed_to_describe(self):
        enhancer = _Seeing()
        stop = lambda: False  # noqa: E731
        describe_sources(enhancer, NoteSources(start="s.png"), mode="image", read_image=_read, cancelled=stop)
        assert enhancer.calls[0]["cancelled"] is stop

    def test_a_describe_that_raises_because_of_a_cancel_is_a_cancel_not_a_failure(self):
        enhancer = _Seeing(broken=("s.png",))
        with pytest.raises(RuntimeError, match="cancelled"):
            describe_sources(enhancer, _SOURCES, mode="video", read_image=_read, cancelled=lambda: True)


_CLIP_END = ClipFrame("clip.mp4", 48)


def _read_frame(frame: ClipFrame) -> Image.Image:
    return _read(f"{frame.path}#{frame.frame}")


class TestClipEnd:
    def test_the_clip_end_is_read_by_read_frame_and_described_first_with_the_frame_instruction(self):
        enhancer = _Seeing()
        read = MagicMock(side_effect=_read_frame)
        outcome = describe_sources(enhancer, NoteSources(clip_end=_CLIP_END, references=("a.png",)), mode="video", read_image=_read, read_frame=read)
        read.assert_called_once_with(_CLIP_END)
        assert [(call["image"].info["path"], call["instruction"]) for call in enhancer.calls] == [("clip.mp4#48", FRAME_NOTE_INSTRUCTION), ("a.png", REFERENCE_NOTE_INSTRUCTION)]
        assert outcome.notes == ImageNotes(clip_end="A picture of clip.mp4#48.", references=("A picture of a.png.",)) and outcome.failures == ()

    def test_a_clip_end_is_remembered_by_its_frame_and_a_remembered_one_is_not_read(self):
        memory = _Memory()
        describe_sources(_Seeing(), NoteSources(clip_end=_CLIP_END), mode="video", read_frame=_read_frame, memory=memory)
        assert memory.notes == {("frame@48", "clip.mp4"): "A picture of clip.mp4#48."}
        read = MagicMock(side_effect=_read_frame)
        again = _Seeing()
        outcome = describe_sources(again, NoteSources(clip_end=_CLIP_END), mode="video", read_frame=read, memory=memory)
        read.assert_not_called()
        assert again.calls == [] and outcome.notes.clip_end == "A picture of clip.mp4#48."

    def test_another_frame_of_the_same_clip_is_not_taken_for_it(self):
        memory = _Memory({("frame@48", "clip.mp4"): "Known."})
        enhancer = _Seeing()
        outcome = describe_sources(enhancer, NoteSources(clip_end=ClipFrame("clip.mp4", 29)), mode="video", read_frame=_read_frame, memory=memory)
        assert len(enhancer.calls) == 1 and outcome.notes.clip_end != "Known."

    def test_a_frame_that_cannot_be_read_is_a_failure_and_the_references_are_still_described(self):
        def read(frame):
            raise RuntimeError("ffmpeg could not read the frame")

        enhancer = _Seeing()
        outcome = describe_sources(enhancer, NoteSources(clip_end=_CLIP_END, references=("a.png",)), mode="video", read_image=_read, read_frame=read)
        assert outcome.failures == (CLIP_END_ROLE,)
        assert outcome.notes == ImageNotes(references=("A picture of a.png.",))
        assert CLIP_END_ROLE in unseen_message(outcome)

    def test_a_cancel_after_the_clip_end_raises(self):
        enhancer = _Seeing()
        with pytest.raises(RuntimeError, match="cancelled"):
            describe_sources(enhancer, NoteSources(clip_end=_CLIP_END, references=("a.png",)), mode="video", read_image=_read, read_frame=_read_frame, cancelled=lambda: len(enhancer.calls) >= 1)
        assert len(enhancer.calls) == 1


class _Memory:
    """A dict-backed note store."""

    def __init__(self, notes: dict[tuple[str, str], str] | None = None):
        self.notes = dict(notes or {})

    def recall(self, kind, path):
        return self.notes.get((kind, path))

    def remember(self, kind, path, note):
        self.notes[(kind, path)] = note


class TestNoteMemory:
    def test_a_described_image_is_remembered_by_its_kind_and_a_remembered_one_is_not_described(self):
        memory = _Memory()
        enhancer = _Seeing()
        describe_sources(enhancer, _SOURCES, mode="video", read_image=_read, memory=memory)
        assert memory.notes == {
            (NOTE_FRAME, "start.png"): "A picture of start.png.",
            (NOTE_FRAME, "end.png"): "A picture of end.png.",
            (NOTE_REFERENCE, "a.png"): "A picture of a.png.",
            (NOTE_REFERENCE, "b.png"): "A picture of b.png.",
        }
        again = _Seeing()
        outcome = describe_sources(again, _SOURCES, mode="video", read_image=_read, memory=memory)
        assert again.calls == [] and outcome.failures == ()
        assert outcome.notes == ImageNotes(start="A picture of start.png.", end="A picture of end.png.", references=("A picture of a.png.", "A picture of b.png."))

    def test_a_remembered_image_keeps_the_place_and_role_of_the_others(self):
        memory = _Memory({(NOTE_REFERENCE, "a.png"): "Known."})
        outcome = describe_sources(_Seeing(broken=("b.png",)), NoteSources(references=("a.png", "b.png")), mode="image", read_image=_read, memory=memory)
        assert outcome.notes.references == ("Known.", "") and outcome.failures == ("image 2",)
        assert (NOTE_REFERENCE, "b.png") not in memory.notes

    def test_a_frame_note_is_not_taken_for_a_reference_note(self):
        memory = _Memory({(NOTE_FRAME, "a.png"): "As a frame."})
        enhancer = _Seeing()
        describe_sources(enhancer, NoteSources(references=("a.png",)), mode="image", read_image=_read, memory=memory)
        assert len(enhancer.calls) == 1

    def test_a_cancelled_description_is_not_remembered(self):
        memory = _Memory()
        with pytest.raises(RuntimeError, match="cancelled"):
            describe_sources(_Seeing(), NoteSources(start="s.png"), mode="image", read_image=_read, cancelled=lambda: True, memory=memory)
        assert memory.notes == {}


class TestMessagesAndContext:
    def test_every_image_described_says_nothing(self):
        assert unseen_message(NotesOutcome(ImageNotes(start="A fox."))) is None

    def test_one_failure_names_its_role_in_the_singular(self):
        message = unseen_message(NotesOutcome(ImageNotes(), ("the last frame",)))
        assert "the last frame" in message and message.endswith(" it.") and " them" not in message

    def test_several_failures_are_all_named_in_order_in_the_plural(self):
        roles = ("the first frame", "image 1", "image 2")
        message = unseen_message(NotesOutcome(ImageNotes(), roles))
        assert [message.index(role) for role in roles] == sorted(message.index(role) for role in roles)
        assert message.endswith(" them.") and " it." not in message
        assert " and image 2" in message

    def test_two_failures_are_joined_without_a_comma(self):
        message = unseen_message(NotesOutcome(ImageNotes(), ("image 1", "image 2")))
        assert "image 1 and image 2" in message and "," not in message
