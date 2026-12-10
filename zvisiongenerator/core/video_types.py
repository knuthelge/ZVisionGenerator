"""Video core types — VideoGenerationRequest, VideoWorkingArtifacts, VideoStage."""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from zvisiongenerator.core.types import StageOutcome

if TYPE_CHECKING:
    from zvisiongenerator.utils.video_probe import VideoProbe


@dataclass(frozen=True)
class AudioTrack:
    """An audio file a clip follows, and where in it the clip's sound starts.

    Attributes:
        path: The audio file.
        start: Seconds into the file where the clip's sound starts (0 or more).
    """

    path: str
    start: float


@dataclass(frozen=True)
class ExtendSource:
    """A checked clip to continue: its displayed geometry, timing, colour tags and the settings recorded in it."""

    path: Path
    # Displayed size: a clip stored sideways and rotated by its display matrix reports the size it is shown at.
    width: int
    height: int
    fps: float
    # The frame rate as ffprobe writes it (e.g. ``30000/1001``), passed to ffmpeg unchanged.
    fps_text: str
    frame_count: int
    has_audio: bool
    # Seconds from the start of the file to the first video frame (an input ``-ss`` is relative to the file start).
    video_start: float
    color_space: str | None = None
    color_primaries: str | None = None
    color_trc: str | None = None
    # Scene and prompt recorded in the file (the action only when a scene was recorded).
    scene: str | None = None
    prompt: str | None = None
    model: str | None = None
    lora: str | None = None
    # The audio file the source followed and where in it the source's sound ended, when it was made from a track.
    audio_track_path: str | None = None
    audio_track_end: float | None = None
    # The probe this value was built from. The source file is never modified, so it stays valid for the whole job;
    # it is not part of the value's identity.
    probe: VideoProbe | None = field(default=None, compare=False, repr=False)

    @property
    def legacy(self) -> bool:
        """Whether the file predates scenes: a single recorded prompt that holds the scene and the action together."""
        return self.scene is None and bool(self.prompt)


@dataclass(frozen=True)
class ExtendCut:
    """The part of a clip an extension keeps when it continues from a point rather than from the end.

    Attributes:
        keep_frames: Frames kept from the start of the clip; the last of them is the frame the extension continues from.
        seconds: The time of that last kept frame on the clip's clock, snapped to the frame (not the time that was asked for).
        original: The clip that was cut, which is untouched and is what the output records as its source.
    """

    keep_frames: int
    seconds: float
    original: Path


@dataclass(frozen=True)
class ExtendSpec:
    """What to append to a source clip: the clip and the number of new frames (a multiple of 8).

    With a *cut*, ``source`` is the temporary clip holding the kept part and ``cut.original`` is the clip it was cut from.
    """

    source: ExtendSource
    frames: int
    cut: ExtendCut | None = None

    @property
    def original_path(self) -> Path:
        """The clip the extension continues as the user knows it: the cut's original, else the source itself."""
        return self.cut.original if self.cut is not None else self.source.path


@dataclass(frozen=True)
class VideoFileUpscaleRequest:
    """Everything one upscale of an existing video file needs: the checked clip, its raw recorded settings and the plan.

    *recorded_config* is the payload embedded in the clip (``None`` when it has none), so the result can carry it on.
    *width* and *height* are the output size; *batch_size* is the frames the engine upscales at once.
    """

    source: ExtendSource
    recorded_config: Mapping[str, Any] | None
    output_dir: str
    width: int
    height: int
    upscale_model: str
    softness: float
    batch_size: int


@dataclass(frozen=True)
class VideoHdrRequest:
    """Everything one HDR copy of an existing video file needs: the checked clip, its raw recorded settings and the look.

    *recorded_config* is the payload embedded in the clip (``None`` when it has none), so the copy can carry it on.
    *look* is ``natural`` or ``vivid``.
    """

    source: ExtendSource
    recorded_config: Mapping[str, Any] | None
    output_dir: str
    look: str


@dataclass(frozen=True)
class LtxVideoUpscaleRequest:
    """Everything one LTX upscale of an existing video file needs (macOS): the checked clip, its recorded settings and the refine.

    *recorded_config* is the payload embedded in the clip (``None`` when it has none), carried on to the result. *width*
    and *height* are the output size. *model_name* is the LTX model that refines the clip, *model_ref* its resolved
    reference; *prompt* is what the refine is told the clip shows (empty when nothing was recorded) and *steps* the refine steps.
    *loras* are the LoRAs the refine loads, each as ``(path, weight)``.
    """

    source: ExtendSource
    recorded_config: Mapping[str, Any] | None
    output_dir: str
    width: int
    height: int
    model_name: str
    model_ref: str
    prompt: str
    seed: int
    steps: int
    loras: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class ExtendSegment:
    """The generated part of an extension: its video and, when the source has sound, its audio as a WAV file.

    The WAV starts ``lead_samples`` before the new part: that lead-in is the model's reconstruction of the source's
    last sound, which fills the end of a source track that is shorter than its video. The new part follows it.
    """

    video_path: Path
    audio_path: Path | None = None
    lead_samples: int = 0


@dataclass(frozen=True)
class VideoGenerationRequest:
    """Immutable — all user/config inputs for a single video generation."""

    # Backend + model
    backend: Any
    model: Any
    prompt: str

    # Model metadata
    model_name: str | None = None
    model_family: str = "unknown"

    # LoRA
    lora_paths: list[str] = field(default_factory=list)
    lora_weights: list[float] = field(default_factory=list)

    # Generation params
    width: int = 704
    height: int = 448
    num_frames: int = 121
    # The clip's frame rate, when the caller knows it; an extension uses its source's. A track clip's recorded end needs it.
    fps: float | None = None
    seed: int = 0
    steps: int = 8
    step_callback: Callable[[dict[str, Any]], None] | None = None

    # I2V params: the first-frame image, and for a family with last-frame support the image the clip ends on
    image_path: str | None = None
    end_image_path: str | None = None
    # Reference images the clip draws its subjects from, in the order the prompt names them; for a family that takes them.
    reference_paths: tuple[str, ...] = ()

    # Upscale params
    upscale: int | None = None
    upscale_steps: int | None = None
    # Called with the path of a temporary video of the half-size render, between the two upscale stages; only with upscale.
    review: Callable[[Path], None] | None = None

    # Audio
    no_audio: bool = False
    # A track the clip follows; its sound is exactly the track from ``start``. ``None`` for generated sound.
    audio_track: AudioTrack | None = None

    # Output
    output_dir: str = "."
    output_format: str = "mp4"
    filename_base: str | None = None
    # A fixed output file name inside ``output_dir`` that the filename stage keeps instead of making one; ``None`` makes one.
    filename: str | None = None
    # Builds the config payload the log stage embeds instead of ``build_video_config_payload``; ``None`` builds that one.
    record: Callable[[VideoWorkingArtifacts], dict[str, Any]] | None = None

    # Planned prompt text from preflight: ``{a|b}`` choices already made and the auto-enhanced rewrite, if any
    resolved_prompt: str | None = None
    enhanced_prompt: str | None = None
    on_prompt_enhanced: Callable[[str], None] | None = None

    # Scene (who and where, look, style, camera) sent before the prompt, as written / with choices made / as rewritten by the enhancer
    scene: str | None = None
    resolved_scene: str | None = None
    enhanced_scene: str | None = None
    # The user's own text, recorded when ``prompt``/``scene`` already hold an enhanced rewrite made before the job (e.g. in the Web UI)
    scene_input: str | None = None
    prompt_input: str | None = None
    # How the text was enhanced (options, model, tier, format), recorded in the saved video; None when it was not
    enhance_record: dict[str, Any] | None = None

    # Extend: the clip to continue and the new frames to add; ``None`` for a plain generation
    extend: ExtendSpec | None = None

    # The texts of parts 2..N of a video made in parts, as sent (set on a chained job only; recorded), and the user's own text for each box when
    # any was sent enhanced (recorded). Each part after part 1 is sent as its own request that carries its text as ``resolved_prompt``.
    next_parts: tuple[str, ...] = ()
    next_parts_input: tuple[str, ...] = ()

    @property
    def sent_scene(self) -> str:
        """Return the scene this request sends: the enhanced scene when it is not blank, else the resolved one (``""`` without a scene)."""
        if self.enhanced_scene and self.enhanced_scene.strip():
            return self.enhanced_scene
        return self.resolved_scene or ""

    @property
    def shown_prompt(self) -> str:
        """Return the text to show for this request: its action as sent (enhanced, else resolved, else as written), or the sent scene when that is blank."""
        action = next((text for text in (self.enhanced_prompt, self.resolved_prompt, self.prompt) if text is not None), "")
        return action if action.strip() else self.sent_scene

    @property
    def audio_track_end(self) -> float | None:
        """Where in the track the clip's sound ends, or ``None`` without a track or a frame rate.

        That is the track's start plus the clip's frames over the frame rate; for an extension, its new frames over the source's
        frame rate.
        """
        track = self.audio_track
        if track is None:
            return None
        frames, fps = (self.extend.frames, self.extend.source.fps) if self.extend is not None else (self.num_frames, self.fps)
        return round(track.start + frames / fps, 6) if fps and fps > 0 else None


@dataclass
class VideoWorkingArtifacts:
    """Mutable — holds working state accumulated by video stages."""

    resolved_prompt: str | None = None
    video_path: Path | None = None
    generation_time: float = 0.0
    # Seconds spent waiting on a review; not part of ``generation_time``.
    review_wait: float = 0.0
    filename: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    # One-line reason set by a stage (or the runner) when the generation fails.
    failure_message: str | None = None
    # Opaque bytes the backend stored in a data box of the clip it wrote; ``log_video_stage`` puts them back last.
    extend_data: bytes | None = None


VideoStage = Callable[[VideoGenerationRequest, VideoWorkingArtifacts], StageOutcome]
