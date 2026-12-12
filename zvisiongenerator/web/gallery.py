"""Own gallery inventory scanning and gallery response serialization."""

from __future__ import annotations

import os
import re
import stat
import sys
import warnings
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from time import time
from typing import Any
from urllib.parse import quote, unquote, urlencode

from PIL import Image, UnidentifiedImageError

from zvisiongenerator.backends import accelerator_memory_budget_or_none, supports_video_extend, video_file_upscale_method
from zvisiongenerator.core.ideogram4 import is_json_caption
from zvisiongenerator.utils.model_metadata import alias_map, model_display_name, model_download_size_label
from zvisiongenerator.utils import app_db
from zvisiongenerator.utils.enhance_record import enhance_record_summary, enhance_reuse_param
from zvisiongenerator.utils.ffmpeg import STAGING_FILE_PREFIX
from zvisiongenerator.utils.filename import unique_output_path
from zvisiongenerator.utils.paths import is_existing_file, resolve_model_path
from zvisiongenerator.utils.provenance import (
    UPSCALE_METHOD_CREATIVE,
    UPSCALE_METHOD_LTX,
    UPSCALE_METHOD_SEEDVR2,
    UPSCALE_WORKFLOW,
    RecordedSettings,
    image_prompt_text,
    config_from_probe,
    optional_float,
    optional_int,
    optional_text,
    read_png_config,
    recorded_settings,
)
from zvisiongenerator.downloads.plans import video_model_downloaded
from zvisiongenerator.utils.audio_peaks import read_waveform_peaks
from zvisiongenerator.utils.model_metadata import model_capabilities
from zvisiongenerator.utils.input_images import IMAGE_EXTENSIONS
from zvisiongenerator.utils.seedvr2 import SeedVR2Setup, seedvr2_tier_label
from zvisiongenerator.utils.upscale import UPSCALE_FACTORS, UpscaleOption, seedvr2_options, seedvr2_video_option, upscale_options, upscale_output_size
from zvisiongenerator.utils.video_probe import ffprobe_json, parse_probe
from zvisiongenerator.utils.video_splice import SPLICE_DIR_PREFIX
from zvisiongenerator.utils.video_upscale import ltx_upscale_problem, ltx_video_option
from zvisiongenerator.web.asset_records import AssetRecords, AssetRecordsError
from zvisiongenerator.web.config import WebUiConfig, preferred_option
from zvisiongenerator.web.gallery_audio import audio_asset_facts, audio_asset_json, is_reusable_audio_config
from zvisiongenerator.web.gallery_index import FactsRead, GalleryIndex, ScannedFile
from zvisiongenerator.web.projects import NO_PROJECT_FILTER, asset_project, project_dir
from zvisiongenerator.web.upload_folders import UPLOADS_FOLDER
from zvisiongenerator.web.upscale_api import ltx_upscale_model
from zvisiongenerator.web.edit_job import EDIT_SOURCE_FIELD, EDIT_WORKFLOW
from zvisiongenerator.web.workspace_contract import WORKFLOW_DEFINITIONS, canonicalize_workflow, default_workflow_for_mode, workflow_mode


VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".webm", ".mkv"})
AUDIO_EXTENSIONS = frozenset({".flac", ".wav", ".mp3", ".m4a", ".ogg"})
_STAGING_DIR_NAMES = frozenset({UPLOADS_FOLDER})
# Scratch names the video tools create beside the finished outputs: the splice's directories (see ``video_splice``),
# and the hidden temp files of an in-place MP4 rewrite and the video upscale's work folders (see ``ffmpeg.staging_path``).
_STAGING_PREFIXES = (SPLICE_DIR_PREFIX, STAGING_FILE_PREFIX)
EXTEND_MISSING_FILE_REASON = "The file is missing."
EXTEND_HDR_COPY_REASON = "HDR copies can't be extended. Extend the original."
_GALLERY_INDEX = GalleryIndex(app_db.app_db_path)
_ASSET_RECORDS = AssetRecords(app_db.app_db_path)


@dataclass(frozen=True)
class GalleryAsset:
    """Represent gallery item metadata derived from one output file."""

    id: str
    name: str
    kind: str
    extension: str
    filesystem_path: str
    modified_at: float
    modified_label: str
    path_label: str
    media_url: str
    detail_url: str
    reuse_workspace_url: str
    reuse_settings_url: str
    prompt: str
    model_label: str
    width: int | None
    height: int | None
    seed: int | None
    steps: int | None
    guidance: float | None
    dimensions_label: str
    seed_label: str
    steps_label: str
    guidance_label: str
    workflow: str | None
    ratio: str | None
    size: str | None
    frame_count: int | None
    reference_image_path: str | None
    lora: str | None
    has_reusable_config: bool
    negative_prompt: str | None = None
    scene: str | None = None
    scene_input: str | None = None
    prompt_input: str | None = None
    # How the prompt was enhanced: ``{settings, model, tier, format}``; None when it was not, or the file predates it.
    enhance: dict[str, Any] | None = None
    scheduler: str | None = None
    model_family: str | None = None
    image_strength: float | None = None
    generation: dict[str, Any] = field(default_factory=dict)
    source: dict[str, Any] | None = None
    # An edit: what it did (``{mode, extend}``); its ``source`` is the picture it started from, and carries no workflow.
    edit: dict[str, Any] | None = None
    # An extension: the clip it continued and the frames it added.
    source_video: str | None = None
    extend_frames: int | None = None
    # The time of the last frame of the source an extension kept, when it continued from a point rather than the end.
    extend_from: float | None = None
    # How many parts a video made with Auto chain has so far (2 or more); None for a video made in one go.
    parts: int | None = None
    # The Longest part, in seconds, a video made with Auto chain was planned under; None when it had no cap.
    longest_part: float | None = None
    # The text sent to parts 2..N of a video made with Auto chain, by position, and the user's own text for each box when any was sent enhanced.
    next_parts: tuple[str, ...] = ()
    next_parts_input: tuple[str, ...] = ()
    # The scene sent to parts 2..N, by position; only when a review changed a scene.
    next_scenes: tuple[str, ...] = ()
    # The image a first-and-last-frame clip ends on.
    end_image_path: str | None = None
    # The audio file a clip followed, where in it the clip's sound started and where it ended.
    audio_track_path: str | None = None
    audio_track_start: float | None = None
    audio_track_end: float | None = None
    # The references an image was made with, in prompt order.
    reference_images: tuple[str, ...] = ()
    # An audio take's facts (kind, duration, peaks, voice, ...; see ``gallery_audio.audio_asset_facts``); empty for images and videos.
    audio: dict[str, Any] = field(default_factory=dict)
    # Whether the user starred the file; read from the stars store per request, never from the facts.
    starred: bool = False
    # The file an adjusted copy was saved from, as ``{path, width, height, workflow, id}``; never read by Reuse.
    copied_from: dict[str, Any] | None = None
    # The generation size an image recorded; ``width``/``height`` are the file's real pixels, which a crop makes differ.
    recorded_width: int | None = None
    recorded_height: int | None = None
    # The file's modification time in nanoseconds; images carry it as ``?v=`` so a rewritten file is fetched again.
    mtime_ns: int = 0
    # The file's whole embedded settings object, as recorded (paths already ``~``-collapsed); empty for a file without settings.
    recorded: dict[str, Any] = field(default_factory=dict)
    # The file's size in bytes.
    file_bytes: int | None = None
    # A video's frame rate in frames per second, as the file reports it; None for other files or when it reports none.
    fps: float | None = None


def list_gallery_assets(output_dir: str) -> list[GalleryAsset]:
    """Scan an output directory for renderable image, video and audio assets.

    The walk only stats files; the facts read from each file come from the gallery index, which reads a file again
    only when it is new or changed.
    """
    root = Path(output_dir)
    if not root.is_dir():
        return []

    files, walk_complete = _scan_output_root(root)
    root_key = _index_root_key(root)
    facts = _GALLERY_INDEX.facts_for(root_key, files, _read_scanned_facts, prune=walk_complete and bool(files))
    starred = _starred_ids()
    assets = [asset for file in files if (asset := _build_gallery_asset(root, file, facts[file.rel_path], starred)) is not None]
    assets.sort(key=lambda item: (item.modified_at, item.id), reverse=True)
    return assets


def gallery_asset_for_output_path(output_dir: str, output_path: str) -> GalleryAsset | None:
    """Build gallery metadata for one generated output under the configured output root.

    The file is read directly: the gallery index is neither consulted nor written. Its star is looked up.
    """
    root = Path(output_dir).expanduser().resolve()
    candidate = Path(output_path).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(root):
        return None
    if _is_hidden_from_inventory(root, resolved):
        return None
    file = _scanned_file(root, resolved)
    if file is None:
        return None
    return _build_gallery_asset(root, file, _read_scanned_facts(file).facts, _starred_ids())


def audio_peaks(output_dir: str, asset_id: str) -> list[int] | None:
    """Return the 100 waveform peaks (0 to 255) of the audio file *asset_id* under *output_dir*, decoding it only the first time.

    The peaks are stored in the gallery index beside the file's other facts, so a second request for the same unchanged file
    decodes nothing. A file the index has not stored yet (new, still being written, or a database that cannot be used) is
    decoded again on the next request. A file that cannot be decoded gives ``[]``, which is not stored.

    Returns:
        The peaks, or ``None`` when *asset_id* is not an audio file under the output root.
    """
    root = Path(output_dir).expanduser().resolve()
    candidate = resolve_output_asset_path(root, asset_id)
    if candidate is None or _asset_kind(candidate) != "audio" or _is_hidden_from_inventory(root, candidate):
        return None
    file = _scanned_file(root, candidate)
    if file is None:
        return None
    root_key = _index_root_key(root)
    facts = _GALLERY_INDEX.cached_facts(root_key, file)
    stored = (facts or {}).get("audio", {}).get("peaks")
    if isinstance(stored, list):
        return [int(peak) for peak in stored]
    try:
        peaks = read_waveform_peaks(file.path)
    except Exception:
        return []
    if facts is not None:
        _GALLERY_INDEX.add_fact(root_key, file, "audio", {**facts.get("audio", {}), "peaks": peaks})
    return peaks


def _index_root_key(root: Path) -> str:
    """Return the key the gallery index stores *root* under: its resolved path."""
    try:
        return str(root.expanduser().resolve())
    except OSError:
        return str(root.expanduser().absolute())


def _starred_ids() -> frozenset[str]:
    """Return the starred IDs; a storage failure warns and gives none, so every file lists unstarred."""
    try:
        return _ASSET_RECORDS.starred_ids()
    except AssetRecordsError as exc:
        warnings.warn(f"The gallery stars could not be read ({exc}); files are listed unstarred.", stacklevel=2)
        return frozenset()


def _scanned_file(root: Path, path: Path) -> ScannedFile | None:
    """Stat *path* and describe it as a media file under *root*; ``None`` when it vanished or is not a regular file."""
    try:
        st = path.stat()
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    return ScannedFile(path.relative_to(root).as_posix(), path, st.st_mtime_ns, st.st_ctime_ns, st.st_mtime, st.st_size)


def _scan_output_root(root: Path) -> tuple[list[ScannedFile], bool]:
    """Walk *root* with stat only and return its media files and whether the walk was error-free.

    Staging directories are never descended into and staging or non-media names are skipped before any stat.
    A file that vanishes during the walk is skipped.
    """
    errors: list[OSError] = []
    files: list[ScannedFile] = []
    for dirpath, dirnames, filenames in os.walk(root, onerror=errors.append):
        dirnames[:] = [name for name in dirnames if not _is_staging_part(name)]
        for name in filenames:
            path = Path(dirpath, name)
            if _is_staging_part(name) or _asset_kind(path) is None:
                continue
            file = _scanned_file(root, path)
            if file is not None:
                files.append(file)
    return files, not errors


def _matches_query(asset: GalleryAsset, needle: str) -> bool:
    """Return whether *needle* (already casefolded) is in what the search reads of the asset.

    That is its recorded prompt and scene, the prompt and scene the user wrote for an enhanced file, the texts and scenes of its later parts (sent and
    your own), a song's lyrics and its file name.
    """
    texts = (asset.prompt, asset.scene, asset.prompt_input, asset.scene_input, *asset.next_parts, *asset.next_parts_input, *asset.next_scenes, asset.audio.get("lyrics"), asset.name)
    return any(needle in text.casefold() for text in texts if text)


def filter_and_sort_assets(
    assets: list[GalleryAsset],
    *,
    media_filter: str,
    sort_order: str,
    project: str | None = None,
    starred: bool = False,
    query: str = "",
) -> list[GalleryAsset]:
    """Apply gallery filter and sort controls to a list of assets.

    A *project* keeps only the assets whose first ID segment is exactly that name. The ``no_project`` filter keeps the
    assets that sit in no project; it is a value of the media filter because a project folder can be named anything.
    With *starred* only starred assets are kept, whatever the media filter and project. A non-blank *query* keeps the
    assets whose prompt, scene, own prompt and own scene (when enhanced), lyrics or file name contains it, ignoring case.
    """
    normalized_filter = media_filter.strip().lower()
    if normalized_filter not in {"all", "image", "video", "audio", NO_PROJECT_FILTER}:
        normalized_filter = "all"
    normalized_sort = sort_order.strip().lower()
    if normalized_sort not in {"newest", "oldest"}:
        normalized_sort = "newest"

    if normalized_filter == NO_PROJECT_FILTER:
        filtered = [asset for asset in assets if asset_project(asset.id) is None]
    else:
        filtered = [asset for asset in assets if normalized_filter == "all" or asset.kind == normalized_filter]
    if project:
        filtered = [asset for asset in filtered if asset_project(asset.id) == project]
    if starred:
        filtered = [asset for asset in filtered if asset.starred]
    needle = query.strip().casefold()
    if needle:
        filtered = [asset for asset in filtered if _matches_query(asset, needle)]
    return sorted(filtered, key=lambda asset: asset.modified_at, reverse=normalized_sort == "newest")


def build_gallery_page_json(assets: list[GalleryAsset], web_config: WebUiConfig, *, page: int, page_size: int) -> dict[str, Any]:
    """Build a paginated gallery response."""
    total_count = len(assets)
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page_assets, _ = _paginate_assets(assets, page=page, page_size=page_size)
    return {
        "assets": [gallery_asset_to_json(asset, web_config) for asset in page_assets],
        "page": page,
        "total_pages": total_pages,
        "total_count": total_count,
    }


def gallery_asset_to_json(asset: GalleryAsset, web_config: WebUiConfig) -> dict[str, Any]:
    """Convert one gallery asset to the current SPA JSON shape."""
    if asset.kind == "audio":
        return {**audio_asset_json(asset, web_config), "project": asset_project(asset.id), "starred": asset.starred}
    created_at = datetime.fromtimestamp(asset.modified_at, tz=timezone.utc).isoformat()
    default_workflow = default_workflow_for_mode(asset.kind)
    # An upscale is regenerated with the workflow that made its source.
    recorded_workflow = asset.source.get("workflow") if asset.source and asset.source.get("workflow") else asset.workflow
    requested_workflow = canonicalize_workflow(recorded_workflow, fallback=default_workflow)
    fallback_reasons: list[str] = []
    workflow_available = True
    if workflow_mode(requested_workflow) != asset.kind:
        requested_workflow = default_workflow
        workflow_available = False
        fallback_reasons.append("workflow_media_mismatch")

    resolved_workflow = requested_workflow
    video_extend = supports_video_extend()
    if resolved_workflow == "extend" and not video_extend:
        resolved_workflow = default_workflow
        workflow_available = False
        fallback_reasons.append("extend_unavailable")
    if WORKFLOW_DEFINITIONS[resolved_workflow]["requires_reference_image"] and asset.reference_image_path is None:
        resolved_workflow = default_workflow
        workflow_available = False
        fallback_reasons.append("missing_reference_image")

    model_options = web_config.image_model_options if workflow_mode(resolved_workflow) == "image" else web_config.video_model_options
    default_model = preferred_option(
        web_config.default_models.image if workflow_mode(resolved_workflow) == "image" else web_config.default_models.video,
        model_options,
    )
    requested_model = None if asset.model_label == "Unavailable" else asset.model_label
    if requested_model is None:
        model_available = True
        resolved_model = None
    else:
        model_available = requested_model in model_options
        resolved_model = requested_model if model_available else default_model
        if not model_available:
            fallback_reasons.append("model_not_configured")

    extending = resolved_workflow == "extend"
    if extending and not _source_video_exists(asset.source_video):
        # The workflow stays extend: the source is chosen again in the Workspace.
        workflow_available = False
        fallback_reasons.append("missing_source_video")
    editing = resolved_workflow == EDIT_WORKFLOW
    if editing and not _edit_source_exists(asset.source):
        # The workflow stays edit: the picture is chosen again in the Workspace.
        workflow_available = False
        fallback_reasons.append("missing_edit_source")

    reuse_params: dict[str, str | list[str]] = {"workflow": resolved_workflow}
    if asset.has_reusable_config:
        reuse_params.update(_reuse_text_params(asset, video=workflow_mode(resolved_workflow) == "video"))
        if resolved_model:
            reuse_params["model"] = resolved_model
        # Always named, even blank: a reused job runs with exactly the source's LoRAs, never the ones already chosen.
        reuse_params["lora"] = asset.lora or ""
        if workflow_mode(resolved_workflow) == "image":
            # Always named, even blank, like the LoRAs. A model that fell back to the default is not the one the level was
            # recorded with (a stored-quant ``<name>@q<bits>`` id is such a case), so the level is not carried over.
            level = asset.generation.get("quantize")
            reuse_params["quantize"] = str(level) if level is not None and model_available else ""
            if not editing:
                reuse_params.update(_reuse_image_finishing_params(asset, img2img=resolved_workflow == "img2img"))
        if asset.steps is not None:
            reuse_params["steps"] = str(asset.steps)
        if asset.guidance is not None and workflow_mode(resolved_workflow) == "image" and not editing:
            reuse_params["guidance"] = f"{asset.guidance:g}"
        if asset.seed is not None:
            reuse_params["seed"] = str(asset.seed)
        if video_extend and asset.kind == "video" and asset.parts is not None:
            # A video made in parts comes back as one job with Auto chain on; the plan is made again for this machine.
            reuse_params["auto_chain"] = "1"
            # Always named, even blank: the video is remade as it was made, with the cap it had or none.
            reuse_params["longest_part"] = "" if asset.longest_part is None else _seconds_param(asset.longest_part)
        if asset.kind == "video":
            reuse_params.update(_reuse_next_part_params(asset))
            if asset.source is None:
                # Always named, even blank: the video is remade as it was made, upscaled with the recorded factor or not at all. A video upscaled from a file names nothing.
                reuse_params["video_upscale_factor"] = _reuse_video_upscale(asset)
        if extending:
            # An extension takes its size, frame rate and length from the source; only the source and the new frames carry over.
            reuse_params.update(_extend_reuse_params(asset, source_missing="missing_source_video" in fallback_reasons))
            # Both boxes are named even when blank: a Reuse that recorded no text keeps them blank instead of taking the source's.
            reuse_params.setdefault("scene", "")
            reuse_params.setdefault("prompt", "")
        elif editing:
            # An edit takes its size from the picture; only the picture, what it did and the text carry over.
            reuse_params.update(_edit_reuse_params(asset, source_missing="missing_edit_source" in fallback_reasons))
        else:
            if asset.ratio is not None:
                reuse_params["ratio"] = asset.ratio
            if asset.size is not None:
                reuse_params["size"] = asset.size
            # Reuse regenerates at the recorded size, not at the real pixels a crop left.
            reuse_width = asset.recorded_width if asset.recorded_width is not None else asset.width
            reuse_height = asset.recorded_height if asset.recorded_height is not None else asset.height
            if reuse_width is not None:
                reuse_params["width"] = str(reuse_width)
            if reuse_height is not None:
                reuse_params["height"] = str(reuse_height)
            if asset.frame_count is not None and workflow_mode(resolved_workflow) == "video":
                reuse_params["frames"] = str(asset.frame_count)
        if asset.audio_track_path is not None and workflow_mode(resolved_workflow) == "video":
            # The track of a clip or of an extension, in the tab the Reuse opens. Not checked for existence: a track that moved fails the job with its own message.
            reuse_params["audio_track_path"] = asset.audio_track_path
            reuse_params["audio_track_start"] = _seconds_param(asset.audio_track_start or 0.0)
        if WORKFLOW_DEFINITIONS[resolved_workflow]["requires_reference_image"] and asset.reference_image_path is not None:
            reuse_params["image_path"] = asset.reference_image_path
            # The last frame travels with its first frame, so a Reuse that falls back to text-to-video drops both.
            if resolved_workflow == "img2vid" and asset.end_image_path is not None:
                reuse_params["end_image_path"] = asset.end_image_path
        if asset.reference_images:
            # A repeated parameter, in prompt order; the Workspace keeps what its model takes.
            reuse_params["reference_path"] = list(asset.reference_images)
        if asset.negative_prompt and workflow_mode(resolved_workflow) == "image" and not editing:
            reuse_params["negative_prompt"] = asset.negative_prompt
        if asset.scheduler and workflow_mode(resolved_workflow) == "image" and not editing:
            reuse_params["scheduler"] = asset.scheduler
        # An upscale is regenerated from its source settings, at the source's size.
        if asset.source is not None and not editing:
            if asset.source.get("width") is not None:
                reuse_params["width"] = str(asset.source["width"])
            if asset.source.get("height") is not None:
                reuse_params["height"] = str(asset.source["height"])
    return {
        "id": asset.id,
        "project": asset_project(asset.id),
        "starred": asset.starred,
        "url": asset.media_url,
        "thumbnail_url": _image_versioned_url(f"/thumbs/{quote(asset.id, safe='/')}", asset.kind, asset.mtime_ns),
        "filename": asset.name,
        "created_at": created_at,
        "workflow": requested_workflow,
        "prompt": asset.prompt or asset.scene or "",
        "scene": asset.scene,
        "model": asset.model_label,
        "model_label": None if asset.model_label == "Unavailable" else model_display_name(asset.model_label),
        "width": asset.width,
        "height": asset.height,
        "ratio": None if _size_differs_from_recorded(asset) else asset.ratio,
        "size": asset.size,
        "frame_count": asset.frame_count,
        "source_video": asset.source_video,
        "extend_frames": asset.extend_frames,
        "image_path": asset.reference_image_path,
        "end_image_path": asset.end_image_path,
        "audio_track_path": asset.audio_track_path,
        "audio_track_start": asset.audio_track_start,
        "audio_track_end": asset.audio_track_end,
        "reference_images": list(asset.reference_images),
        "file_path": asset.filesystem_path,
        "seed": asset.seed,
        "steps": asset.steps,
        "guidance": asset.guidance,
        "lora": asset.lora,
        "fps": asset.fps,
        "file_bytes": asset.file_bytes,
        "recorded": asset.recorded,
        "transparent": asset.generation.get("transparent") is True,
        "media_type": asset.kind,
        "has_reusable_config": asset.has_reusable_config,
        "reuse_state": {
            "requested_workflow": requested_workflow,
            "resolved_workflow": resolved_workflow,
            "workflow_available": workflow_available,
            "requested_model": requested_model,
            "resolved_model": resolved_model,
            "model_available": model_available,
            "fallback_reasons": fallback_reasons,
        },
        "reuse_workspace_url": f"#/workspace?{urlencode(reuse_params, doseq=True)}",
        "details": _asset_details_json(asset),
        "enhance": _asset_enhance_json(asset),
        "upscale": _asset_upscale_json(asset, web_config, resolved_model) if asset.kind == "image" else _video_upscale_json(asset, web_config, requested_model),
        "extend": _asset_extend_json(asset) if asset.kind == "video" and video_extend else None,
    }


def _size_differs_from_recorded(asset: GalleryAsset) -> bool:
    """Return whether an image's real pixel size differs from the generation size it recorded, so its recorded ratio no longer describes it."""
    if asset.kind != "image" or asset.recorded_width is None or asset.recorded_height is None:
        return False
    return (asset.width, asset.height) != (asset.recorded_width, asset.recorded_height)


def _asset_enhance_json(asset: GalleryAsset) -> dict[str, Any] | None:
    """Return how the asset's prompt was enhanced, for the viewer: the one-line summary and the user's own text; None when it was not."""
    if asset.enhance is None:
        return None
    return {"summary": enhance_record_summary(asset.enhance), "prompt_input": asset.prompt_input, "scene_input": asset.scene_input, **asset.enhance}


def _asset_extend_json(asset: GalleryAsset) -> dict[str, Any]:
    """Return whether a video can be extended as ``{"available", "reason"}``; the reason is ``None`` when it can."""
    if _is_hdr_copy(asset):
        return {"available": False, "reason": EXTEND_HDR_COPY_REASON}
    if not Path(asset.filesystem_path).is_file():
        return {"available": False, "reason": EXTEND_MISSING_FILE_REASON}
    return {"available": True, "reason": None}


def _is_hdr_copy(asset: GalleryAsset) -> bool:
    """Return whether *asset* is an HDR copy of a video: its recorded ``generation`` names a look."""
    return "hdr" in asset.generation


def _extend_reuse_params(asset: GalleryAsset, *, source_missing: bool) -> dict[str, str]:
    """Return the Reuse query params that belong to an extension: the source, its new frames and, when the source moved, the flag."""
    params: dict[str, str] = {}
    if asset.source_video:
        params["source_video"] = asset.source_video
    if asset.extend_frames is not None:
        params["extend_frames"] = str(asset.extend_frames)
    if asset.extend_from is not None:
        params["extend_from"] = _seconds_param(asset.extend_from)
    if source_missing:
        params["missing_source_video"] = "true"
    return params


def _edit_source_exists(source: dict[str, Any] | None) -> bool:
    """Return whether the recorded source picture of an edit is still a file."""
    return source is not None and is_existing_file(source.get("path"))


def _edit_reuse_params(asset: GalleryAsset, *, source_missing: bool) -> dict[str, str]:
    """Return the Reuse query params that belong to an edit: the picture, whether it painted and how far it extended.

    The painted area is not stored, so ``edit_repaint`` asks the Workspace for it again. A picture that moved is named
    blank, which empties the Workspace's slot for it: the picture is chosen again.
    """
    params: dict[str, str] = {}
    if source_missing:
        params[EDIT_SOURCE_FIELD] = ""
    elif asset.source is not None:
        params[EDIT_SOURCE_FIELD] = str(asset.source["path"])
    edit = asset.edit or {}
    if edit.get("mode") == "paint":
        params["edit_repaint"] = "true"
    extend = edit.get("extend")
    if extend:
        params["edit_extend_side"] = str(extend["side"])
        params["edit_extend_amount"] = str(extend["amount"])
    return params


def _seconds_param(seconds: float) -> str:
    """Return *seconds* as a query value without trailing zeros (``1.6``, ``90``)."""
    return f"{seconds:.6f}".rstrip("0").rstrip(".") or "0"


def _source_video_exists(path: str | None) -> bool:
    """Return whether the recorded source video of an extension is still a file."""
    return bool(path) and is_existing_file(path)


def _reuse_image_finishing_params(asset: GalleryAsset, *, img2img: bool) -> dict[str, str]:
    """Return the Reuse query params for an image's cut-out, post-processing, in-run upscale and image strength.

    ``transparent`` is always named, so reusing an asset without a cut-out turns it off. An asset upscaled in the
    viewer sends nothing else: its recorded post-processing and upscale describe the viewer upscale, not the render,
    and ``upscale`` with the source's size would render at a fraction of it. The draft keeps its own settings then.
    """
    generation = asset.generation
    params = {"transparent": "true" if generation.get("transparent") is True else "false"}
    if asset.source is not None:
        return params
    for name in ("sharpen", "contrast", "saturation"):
        amount = generation.get(name)
        params[f"{name}_enabled"] = "true" if amount is not None else "false"
        if amount is not None:
            params[f"{name}_amount"] = f"{amount:g}"
    upscale = generation.get("upscale")
    # A SeedVR2 record can't come from an in-run upscale, so it sends nothing and in-run Upscale stays off.
    if isinstance(upscale, dict) and upscale.get("method") == UPSCALE_METHOD_CREATIVE and upscale.get("factor") is not None:
        params["upscale"] = str(upscale["factor"])
        for key, name in (("denoise", "upscale_denoise"), ("steps", "upscale_steps"), ("guidance", "upscale_guidance")):
            if upscale.get(key) is not None:
                params[name] = f"{upscale[key]:g}"
        params["upscale_sharpen"] = "true" if upscale.get("pre_sharpen") is not None else "false"
    if img2img and asset.image_strength is not None:
        params["image_strength"] = f"{asset.image_strength:g}"
    return params


def _reuse_text_params(asset: GalleryAsset, *, video: bool) -> dict[str, str]:
    """Return the Reuse query params for an asset's text: the user's own text, plus the generated text where it differs.

    An enhanced video asset records its generated scene apart from its generated prompt, so the prompt params never
    carry scene text. ``enhanced_scene`` and ``enhanced_prompt`` appear only for a part whose recorded text differs
    from the recorded input of that part: a run that rewrote only the action reuses with the user's scene and the
    enhanced action. Without recorded inputs (plain or older assets) the recorded text is what the user wrote.
    """
    if not video:
        if asset.prompt_input and asset.prompt != asset.prompt_input:
            # An enhanced image: the user's text in Your text and the rewrite (or caption) in Enhanced, with how it was made.
            return {"prompt": asset.prompt_input, "enhanced_prompt": asset.prompt, **_reuse_enhance_params(asset)}
        # A structured caption reuses into the JSON box: as a text prompt its braces would read as {a|b} choices.
        return {"json_prompt": asset.prompt} if is_json_caption(asset.prompt) else {"prompt": asset.prompt}
    if asset.scene_input or asset.prompt_input:
        pairs = {
            "scene": asset.scene_input,
            "prompt": asset.prompt_input,
            "enhanced_scene": asset.scene if asset.scene != asset.scene_input else None,
            "enhanced_prompt": asset.prompt if asset.prompt != asset.prompt_input else None,
        }
    else:
        pairs = {"scene": asset.scene, "prompt": asset.prompt}
    params = {key: value for key, value in pairs.items() if value}
    if params.get("enhanced_scene") or params.get("enhanced_prompt"):
        params.update(_reuse_enhance_params(asset))
    return params


def _reuse_next_part_params(asset: GalleryAsset) -> dict[str, list[str]]:
    """Return the Reuse params of a video's later parts: ``next_part`` for your boxes and ``enhanced_next_part`` for the Enhanced ones, box by box.

    Your boxes are the recorded ``next_parts_input`` when any was recorded, else ``next_parts``. With inputs, an Enhanced box holds the sent text of
    each part that differs from your own text for it and is blank for the others; the param is left out when no box differs.
    """
    if not asset.next_parts_input:
        return {"next_part": list(asset.next_parts)} if asset.next_parts else {}
    count = max(len(asset.next_parts), len(asset.next_parts_input))
    typed = [*asset.next_parts_input, *[""] * (count - len(asset.next_parts_input))]
    sent = [*asset.next_parts, *[""] * (count - len(asset.next_parts))]
    enhanced = [text if text != own else "" for text, own in zip(sent, typed, strict=True)]
    params = {"next_part": typed}
    if any(enhanced):
        params["enhanced_next_part"] = enhanced
    return params


def _reuse_video_upscale(asset: GalleryAsset) -> str:
    """Return the factor a generated video was upscaled by while it was made (a record without ``method``), or ``""`` when it was not."""
    upscale = asset.generation.get("upscale")
    if not isinstance(upscale, dict) or "method" in upscale or upscale.get("factor") is None:
        return ""
    return str(upscale["factor"])


def _reuse_enhance_params(asset: GalleryAsset) -> dict[str, str]:
    """Return the ``enhance`` Reuse param: the recorded options, model, tier and format as JSON, when the asset has them."""
    return enhance_reuse_param(asset.enhance)


@dataclass(frozen=True)
class AssetFailure:
    """Record one file a bulk action could not handle: the ID as requested and why."""

    id: str
    detail: str


@dataclass(frozen=True)
class RemovedAsset:
    """Record one file a delete removed, with the facts a client needs to update its lists.

    Attributes:
        id: The asset ID.
        kind: ``image``, ``video`` or ``audio``.
        project: The project folder the file was in, or ``None`` for the output root.
        starred: Whether the file was starred.
        file_path: The path the gallery listing reported for the file.
    """

    id: str
    kind: str
    project: str | None
    starred: bool
    file_path: str


@dataclass(frozen=True)
class DeleteResult:
    """Hold the outcome of a delete: the files removed and the files that failed, each in request order."""

    deleted: tuple[RemovedAsset, ...]
    failed: tuple[AssetFailure, ...]


def delete_gallery_assets(output_dir: str, asset_ids: list[str]) -> DeleteResult:
    """Delete gallery media assets, handling each file on its own.

    An ID that is not a media file under the output root fails with "Not a valid asset ID."; a file that is already
    gone counts as deleted; a file that cannot be removed fails with the system's reason. The index rows and stars of
    the deleted files are forgotten, and a failure to do so only warns.
    """
    root = Path(output_dir).resolve()
    root_key = _index_root_key(root)
    starred = _starred_ids()
    deleted: list[RemovedAsset] = []
    failed: list[AssetFailure] = []
    for asset_id in dict.fromkeys(asset_ids):
        resolved = resolve_media_asset(root, asset_id)
        if resolved is None:
            failed.append(AssetFailure(asset_id, "Not a valid asset ID."))
            continue
        rel_path, candidate, kind = resolved
        try:
            candidate.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            failed.append(AssetFailure(asset_id, f"Could not delete the file: {exc.strerror or exc}"))
            continue
        deleted.append(RemovedAsset(rel_path, kind, asset_project(rel_path), rel_path in starred, str(Path(output_dir) / rel_path)))
    removed_ids = [item.id for item in deleted]
    _GALLERY_INDEX.forget(root_key, removed_ids)
    _forget_stars(removed_ids)
    return DeleteResult(tuple(deleted), tuple(failed))


def set_asset_starred(asset_id: str, starred: bool) -> str:
    """Star or unstar the file *asset_id* and return its canonical ID.

    The file is not checked for existence, so a star can be set for a file that has just gone; it is forgotten
    by the next delete or kept until then.

    Raises:
        ValueError: If *asset_id* is not a valid asset ID.
        AssetRecordsError: If the star cannot be stored.
    """
    rel_path = normalize_asset_id(asset_id)
    if rel_path is None:
        raise ValueError("Not a valid asset ID.")
    _ASSET_RECORDS.set_starred(rel_path, starred)
    return rel_path


def _forget_stars(asset_ids: list[str]) -> None:
    """Drop the stars of deleted files; a storage failure only warns."""
    try:
        _ASSET_RECORDS.forget(asset_ids)
    except AssetRecordsError as exc:
        warnings.warn(f"The gallery stars could not be updated ({exc}); deleted files may keep a star.", stacklevel=3)


@dataclass(frozen=True)
class MovedAsset:
    """Record one moved file: the asset ID it had and the asset it is now."""

    from_id: str
    asset: GalleryAsset


@dataclass(frozen=True)
class MoveResult:
    """Hold the outcome of a move: the files moved and the files that failed, each in request order."""

    moved: tuple[MovedAsset, ...]
    failed: tuple[AssetFailure, ...]


def move_gallery_assets(output_dir: str, asset_ids: list[str], project: str | None) -> MoveResult:
    """Move gallery assets to the top of a project folder (or of the output root for ``None``), handling each file on its own.

    A move is a rename inside the output root, so modified times are kept. A taken name gets the next free ``_N`` name.
    A file already in the target project is left alone and is in neither list. The target folder is created
    when missing. The index rows of the moved files are re-keyed, so their facts are not read again.

    Raises:
        ValueError: If *project* isn't one plain folder name.
        OSError: If the target folder cannot be created.
    """
    root = Path(output_dir).resolve()
    target = project_dir(root, project)
    target.mkdir(exist_ok=True)
    target_project = None if target == root else project
    moves: list[tuple[str, Path]] = []
    failed: list[AssetFailure] = []
    for asset_id in dict.fromkeys(asset_ids):
        resolved = resolve_media_asset(root, asset_id)
        if resolved is None:
            failed.append(AssetFailure(asset_id, "Not a valid asset ID."))
            continue
        rel_path, source, _kind = resolved
        if not source.is_file():
            failed.append(AssetFailure(asset_id, "The file is missing."))
        elif asset_project(rel_path) != target_project:
            destination = unique_output_path(target, source.stem, source.suffix)
            try:
                os.replace(source, destination)
            except OSError as exc:
                failed.append(AssetFailure(asset_id, f"Could not move the file: {exc.strerror or exc}"))
            else:
                moves.append((rel_path, destination))
    return MoveResult(_rekey_moved(root, moves), tuple(failed))


def _rekey_moved(root: Path, moves: list[tuple[str, Path]]) -> tuple[MovedAsset, ...]:
    """Re-key the index rows of files just moved and build their assets from the stored facts."""
    root_key = _index_root_key(root)
    renamed = [(old_id, _moved_file(root, path)) for old_id, path in moves]
    _GALLERY_INDEX.rename(root_key, renamed)
    _rename_stars([(old_id, file.rel_path) for old_id, file in renamed])
    files = [file for _old_id, file in renamed]
    facts = _GALLERY_INDEX.facts_for(root_key, files, _read_scanned_facts, prune=False)
    starred = _starred_ids()
    moved: list[MovedAsset] = []
    for old_id, file in renamed:
        asset = _build_gallery_asset(root, file, facts[file.rel_path], starred)
        if asset is None:
            raise RuntimeError(f"{file.rel_path} is not a media file after it was moved.")
        moved.append(MovedAsset(old_id, asset))
    return tuple(moved)


def _rename_stars(renames: list[tuple[str, str]]) -> None:
    """Re-key the stars of moved files; a storage failure only warns."""
    try:
        _ASSET_RECORDS.rename(renames)
    except AssetRecordsError as exc:
        warnings.warn(f"The gallery stars could not be updated ({exc}); moved files may lose their star.", stacklevel=3)


def _moved_file(root: Path, path: Path) -> ScannedFile:
    """Describe a file just moved to *path*; it was renamed a moment ago, so a file that is not there is a fault.

    Raises:
        RuntimeError: If *path* is not a regular file.
    """
    file = _scanned_file(root, path)
    if file is None:
        raise RuntimeError(f"{path} is not a file after it was moved.")
    return file


def resolve_output_asset_path(root: Path, asset_id: str) -> Path | None:
    """Resolve an output-root-relative POSIX asset ID safely under the configured root."""
    normalized = normalize_asset_id(asset_id)
    if normalized is None:
        return None
    candidate = (root / normalized).resolve()
    if not candidate.is_relative_to(root):
        return None
    return candidate


def resolve_media_asset(root: Path, asset_id: str) -> tuple[str, Path, str] | None:
    """Resolve *asset_id* to ``(canonical ID, path, kind)`` when it names a media file of a known kind under *root*.

    The ID is normalized and the path is checked to stay inside *root*. The file's existence is not checked, so a
    caller that treats a missing file in its own way (a delete counts it as gone, a move reports it) tests
    ``path.is_file()`` itself. ``None`` means the ID is invalid, escapes the root, or has no media extension.
    """
    rel_path = normalize_asset_id(asset_id)
    candidate = resolve_output_asset_path(root, asset_id)
    kind = _asset_kind(candidate) if candidate is not None else None
    if rel_path is None or candidate is None or kind is None:
        return None
    return rel_path, candidate, kind


def gallery_assets_for_ids(output_dir: str, ids: list[str]) -> list[GalleryAsset]:
    """Return the gallery asset of each of *ids* that is still a media file under *output_dir*, in order.

    The facts of the files come from the gallery index in one batch, without scanning the output root. An ID that is invalid,
    outside the root, of no media kind, or whose file is gone is left out.
    """
    root = Path(output_dir).resolve()
    files: list[ScannedFile] = []
    for asset_id in ids:
        resolved = resolve_media_asset(root, asset_id)
        file = _scanned_file(root, resolved[1]) if resolved is not None else None
        if file is not None:
            files.append(file)
    facts = _GALLERY_INDEX.facts_for(_index_root_key(root), files, _read_scanned_facts, prune=False)
    starred = _starred_ids()
    assets = (_build_gallery_asset(root, file, facts[file.rel_path], starred) for file in files)
    return [asset for asset in assets if asset is not None]


def job_output_files(root: Path, ids: list[str]) -> list[dict[str, str]]:
    """Return ``{id, media_type, filename, thumbnail_url}`` for each of *ids* that is still a media file under *root*, in order.

    One stat per file; the gallery index, its lock and the files' contents are not touched. An ID that is invalid, outside the
    root, of no media kind, or whose file is gone is left out.
    """
    files: list[dict[str, str]] = []
    for asset_id in ids:
        resolved = resolve_media_asset(root, asset_id)
        if resolved is None:
            continue
        rel_path, path, kind = resolved
        try:
            file_stat = path.stat()
        except OSError:
            continue
        if not stat.S_ISREG(file_stat.st_mode):
            continue
        route = "/media" if kind == "audio" else "/thumbs"
        files.append(
            {
                "id": rel_path,
                "media_type": kind,
                "filename": path.name,
                "thumbnail_url": _image_versioned_url(f"{route}/{quote(rel_path, safe='/')}", kind, file_stat.st_mtime_ns),
            }
        )
    return files


def normalize_asset_id(asset_id: str) -> str | None:
    """Return a canonical output-root-relative POSIX asset ID, or None when invalid."""
    text = unquote(str(asset_id)).strip()
    if not text or "\\" in text or re.match(r"^[A-Za-z]:", text):
        return None
    path = PurePosixPath(text)
    if path.is_absolute():
        return None
    parts = path.parts
    if not parts or any(part in {"", ".", ".."} or _is_staging_part(part) for part in parts):
        return None
    return path.as_posix()


def output_source_folder(output_dir: str, source_path: str) -> str | None:
    """Return the folder holding *source_path* when it is an asset under *output_dir*, else ``None``.

    A source outside the output folder, or inside a staging folder such as ``.web_uploads``, is not an asset.
    """
    try:
        root = Path(output_dir).expanduser().resolve()
        source = Path(source_path).expanduser().resolve()
        if not source.is_relative_to(root) or normalize_asset_id(source.relative_to(root).as_posix()) is None:
            return None
    except OSError, ValueError:
        return None
    return str(source.parent)


def _build_gallery_asset(root: Path, file: ScannedFile, facts: dict[str, Any], starred: frozenset[str]) -> GalleryAsset | None:
    """Build the asset of one scanned file from its facts; per-request fields are computed here, never stored.

    The asset is starred when its ID is in *starred*.
    """
    candidate = file.path
    kind = _asset_kind(candidate)
    if kind is None:
        return None
    asset_id = file.rel_path
    metadata = _asset_metadata(candidate, kind, facts)
    return GalleryAsset(
        id=asset_id,
        name=candidate.name,
        kind=kind,
        extension=candidate.suffix.lower().lstrip("."),
        filesystem_path=str(candidate),
        modified_at=file.mtime,
        modified_label=_format_age(file.mtime),
        path_label=asset_id,
        media_url=_image_versioned_url(f"/media/{quote(asset_id, safe='/')}", kind, file.mtime_ns),
        detail_url="",
        reuse_workspace_url="",
        reuse_settings_url="",
        prompt=metadata["prompt"],
        model_label=metadata["model_label"],
        width=metadata["width"],
        height=metadata["height"],
        seed=metadata["seed"],
        steps=metadata["steps"],
        guidance=metadata["guidance"],
        dimensions_label=metadata["dimensions_label"],
        seed_label=metadata["seed_label"],
        steps_label=metadata["steps_label"],
        guidance_label=metadata["guidance_label"],
        workflow=metadata["workflow"],
        ratio=metadata["ratio"],
        size=metadata["size"],
        frame_count=metadata["frame_count"],
        reference_image_path=metadata["reference_image_path"],
        end_image_path=metadata["end_image_path"],
        audio_track_path=metadata["audio_track_path"],
        audio_track_start=metadata["audio_track_start"],
        audio_track_end=metadata["audio_track_end"],
        reference_images=metadata["reference_images"],
        lora=metadata["lora"],
        has_reusable_config=metadata["has_reusable_config"],
        negative_prompt=metadata["negative_prompt"],
        scene=metadata["scene"],
        scene_input=metadata["scene_input"],
        prompt_input=metadata["prompt_input"],
        enhance=metadata["enhance"],
        scheduler=metadata["scheduler"],
        model_family=metadata["model_family"],
        image_strength=metadata["image_strength"],
        generation=metadata["generation"],
        source=_source_with_asset_id(root, metadata["source"]),
        edit=metadata["edit"],
        source_video=metadata["source_video"],
        extend_frames=metadata["extend_frames"],
        extend_from=metadata["extend_from"],
        parts=metadata["parts"],
        longest_part=metadata["longest_part"],
        next_parts=metadata["next_parts"],
        next_parts_input=metadata["next_parts_input"],
        next_scenes=metadata["next_scenes"],
        audio={**metadata["audio"], "bytes": file.size} if metadata["audio"] else metadata["audio"],
        starred=asset_id in starred,
        copied_from=_source_with_asset_id(root, {"path": metadata["copied_from"], "width": None, "height": None, "workflow": None}) if metadata["copied_from"] else None,
        recorded_width=metadata["recorded_width"],
        recorded_height=metadata["recorded_height"],
        mtime_ns=file.mtime_ns,
        recorded=metadata["recorded"],
        file_bytes=file.size,
        fps=metadata["fps"],
    )


def _image_versioned_url(url: str, kind: str, mtime_ns: int) -> str:
    """Return *url* with the file's modification time as ``?v=`` for an image, so a rewritten file is not served from cache."""
    return f"{url}?v={mtime_ns}" if kind == "image" else url


def _asset_metadata(asset_path: Path, kind: str, facts: dict[str, Any]) -> dict[str, Any]:
    """Derive the display and reuse metadata of an asset from the facts read from its file."""
    # Embedded config (PNG tEXt chunk / MP4 container tag) is the only reusable generation settings source.
    config = facts.get("config") or {}
    recorded = recorded_settings(config)
    filename_metadata = _parse_generated_filename(asset_path)
    image_metadata = facts.get("image") or {}

    prompt = recorded.prompt or image_metadata.get("prompt")
    if not prompt and (recorded.scene or (config and (kind == "video" or recorded.workflow == UPSCALE_WORKFLOW))) and not _is_orphan_hdr_copy(recorded):
        # A video that recorded its settings but no prompt (scene-only, or a blank-text extension) and an upscale whose
        # source recorded none stay empty; the file name stands in only for assets with no recorded settings, where it is
        # display text and never reusable text. An HDR copy of a clip with none is such an asset: all it recorded is its look.
        prompt = ""
    else:
        prompt = _coerce_text(prompt or asset_path.stem.replace("_", " "))
    video_metadata = facts.get("video") or {}
    if kind == "image":
        # The file's real pixels come first: a copy that was cropped no longer has the size it was generated at.
        width = optional_int(image_metadata.get("width")) or recorded.width or optional_int(filename_metadata.get("width"))
        height = optional_int(image_metadata.get("height")) or recorded.height or optional_int(filename_metadata.get("height"))
    else:
        width = recorded.width or optional_int(image_metadata.get("width") or filename_metadata.get("width")) or optional_int(video_metadata.get("width"))
        height = recorded.height or optional_int(image_metadata.get("height") or filename_metadata.get("height")) or optional_int(video_metadata.get("height"))

    return {
        "prompt": prompt,
        "model_label": _coerce_text(recorded.model),
        "width": width,
        "height": height,
        "recorded_width": recorded.width,
        "recorded_height": recorded.height,
        "copied_from": recorded.copied_from,
        "seed": recorded.seed,
        "steps": recorded.steps,
        "guidance": recorded.guidance,
        "dimensions_label": f"{width}x{height}" if width is not None and height is not None else "Unavailable",
        "seed_label": str(recorded.seed) if recorded.seed is not None else "Unavailable",
        "steps_label": str(recorded.steps) if recorded.steps is not None else "Unavailable",
        "guidance_label": _format_guidance(recorded.guidance),
        "workflow": recorded.workflow,
        "ratio": recorded.ratio,
        "size": recorded.size,
        "frame_count": recorded.frame_count,
        "reference_image_path": recorded.image_path,
        "end_image_path": recorded.end_image_path,
        "audio_track_path": recorded.audio_track_path,
        "audio_track_start": recorded.audio_track_start,
        "audio_track_end": recorded.audio_track_end,
        "reference_images": recorded.reference_images,
        "lora": recorded.lora,
        "has_reusable_config": is_reusable_audio_config(config) if kind == "audio" else bool(config) and not (kind == "video" and (_is_orphan_upscale(recorded) or _is_orphan_hdr_copy(recorded))),
        "negative_prompt": recorded.negative_prompt,
        "scene": recorded.scene,
        "scene_input": recorded.scene_input,
        "prompt_input": recorded.prompt_input,
        "enhance": recorded.enhance,
        "scheduler": recorded.scheduler,
        "model_family": recorded.model_family,
        "image_strength": recorded.image_strength,
        "generation": recorded.generation,
        "source": recorded.source,
        "edit": recorded.edit,
        "source_video": recorded.source_video,
        "extend_frames": recorded.extend_frames,
        "extend_from": recorded.extend_from,
        "parts": recorded.parts,
        "longest_part": recorded.longest_part,
        "next_parts": recorded.next_parts,
        "next_parts_input": recorded.next_parts_input,
        "next_scenes": recorded.next_scenes,
        "audio": audio_asset_facts(config, facts.get("audio")) if kind == "audio" else {},
        "recorded": config,
        "fps": optional_float(video_metadata.get("fps")),
    }


def _is_orphan_upscale(recorded: RecordedSettings) -> bool:
    """Return whether *recorded* is an upscale of a video that recorded no settings, so there is nothing to reuse."""
    return recorded.workflow == UPSCALE_WORKFLOW and recorded.source is not None and recorded.source.get("workflow") is None


def _is_orphan_hdr_copy(recorded: RecordedSettings) -> bool:
    """Return whether *recorded* is an HDR copy of a video that recorded no settings: the copy's own look and time are all there is, and nothing to reuse."""
    return "hdr" in recorded.generation and recorded.workflow is None


def _asset_details_json(asset: GalleryAsset) -> dict[str, Any]:
    """Return the recorded settings other features read beyond the top-level reuse fields: the family, the ``generation`` block and the source.

    The viewer's Details pane reads the whole settings object from ``recorded``.
    """
    return {
        "model_family": asset.model_family,
        "generation": dict(asset.generation),
        "source": dict(asset.copied_from) if asset.copied_from else (dict(asset.source) if asset.source is not None else None),
    }


def _asset_upscale_json(asset: GalleryAsset, web_config: WebUiConfig, resolved_model: str | None) -> dict[str, Any] | None:
    """Return the upscale menu for an image: the creative factors and the SeedVR2 upscale.

    ``factors`` gives each creative factor's size and whether the refinement model allows it. That model is the
    one recorded in the image, or the default image model when that one is missing or not configured, matching
    what ``POST /api/upscale`` will use. ``seedvr2`` is independent of the image's model: ``None`` where SeedVR2
    is unsupported, else its options (never disabled, possibly warned), tier label and download state.
    """
    if asset.width is None or asset.height is None:
        return None
    model = resolved_model or preferred_option(web_config.default_models.image, web_config.image_model_options)
    if model is None:
        options = [UpscaleOption(factor, *upscale_output_size(asset.width, asset.height, factor), allowed=False, reason="No image model is configured.") for factor in UPSCALE_FACTORS]
    else:
        # The inventory's family gives the same capabilities resolve_defaults uses for POST /api/upscale, without detection.
        family = next((entry.family for entry in web_config.image_inventory if entry.name == model), "unknown")
        options = upscale_options(asset.width, asset.height, model_capabilities(family), web_config.app_config)
    setup = web_config.seedvr2
    seedvr2_menu = seedvr2_options(asset.width, asset.height, setup.tier, budget_bytes=setup.budget_bytes) if setup is not None else []
    return {"factors": [asdict(option) for option in options], "seedvr2": _seedvr2_upscale_json(seedvr2_menu, setup)}


def _seedvr2_upscale_json(options: list[UpscaleOption], setup: SeedVR2Setup | None) -> dict[str, Any] | None:
    """Return the SeedVR2 part of the upscale menu for *options*, or ``None`` when SeedVR2 is unsupported."""
    if setup is None:
        return None
    model = setup.tier.model
    return {
        "options": [asdict(option) for option in options],
        "model": seedvr2_tier_label(model, setup.weights),
        "downloaded": setup.downloaded,
        "download_size_label": None if setup.downloaded else model_download_size_label(model, sys.platform),
    }


def _video_upscale_json(asset: GalleryAsset, web_config: WebUiConfig, recorded_model: str | None) -> dict[str, Any] | None:
    """Return the upscale menu for a video: one 2× option by this platform's method, or ``None`` where it can't be offered.

    Windows and Linux offer SeedVR2; macOS offers LTX (``ltx``), for clips on the LTX grid while an LTX-2.3 model is
    configured. The size is the recorded one, else the displayed size ffprobe reported. The option is never disabled,
    only warned. ``None`` where the platform has no video upscale, the size is unknown or the video is an HDR copy.
    """
    method = video_file_upscale_method()
    if asset.width is None or asset.height is None or _is_hdr_copy(asset):
        return None
    if method == UPSCALE_METHOD_SEEDVR2 and web_config.seedvr2 is not None:
        option = seedvr2_video_option(asset.width, asset.height, web_config.seedvr2.tier, budget_bytes=web_config.seedvr2.budget_bytes)
        return {"factors": [], "seedvr2": _seedvr2_upscale_json([option], web_config.seedvr2)}
    if method == UPSCALE_METHOD_LTX:
        ltx = _ltx_upscale_json(asset, web_config, recorded_model)
        return None if ltx is None else {"factors": [], "seedvr2": None, "ltx": ltx}
    return None


def _ltx_upscale_json(asset: GalleryAsset, web_config: WebUiConfig, recorded_model: str | None) -> dict[str, Any] | None:
    """Return the LTX part of a video's upscale menu, or ``None`` for a clip off the LTX grid or without an LTX-2.3 model."""
    width, height = asset.width or 0, asset.height or 0
    frames = asset.frame_count
    if ltx_upscale_problem(width, height, frames if frames is not None else 9):
        return None
    try:
        model_name, _ = ltx_upscale_model(recorded_model, web_config)
    except ValueError:
        return None
    app_config = web_config.app_config
    model_ref = resolve_model_path(model_name, aliases=alias_map(app_config), platform_key=sys.platform)
    option = ltx_video_option(width, height, frames, model_ref=model_ref, model_name=model_name, budget=accelerator_memory_budget_or_none())
    downloaded = video_model_downloaded(model_ref, family="ltx", config=app_config, model_name=model_name, platform_key=sys.platform)
    return {
        "options": [asdict(option)],
        "model": model_display_name(model_name),
        "downloaded": downloaded,
        "download_size_label": None if downloaded else model_download_size_label(model_name, sys.platform),
    }


def _source_with_asset_id(root: Path, source: dict[str, Any] | None) -> dict[str, Any] | None:
    """Add the gallery ID of an upscale source that still exists under *root*, else ``id: None``."""
    if source is None:
        return None
    asset_id = None
    try:
        resolved_root = root.expanduser().resolve()
        candidate = Path(source["path"]).expanduser().resolve()
        if candidate.is_relative_to(resolved_root) and candidate.is_file():
            asset_id = candidate.relative_to(resolved_root).as_posix()
    except OSError, ValueError:
        asset_id = None
    return {**source, "id": asset_id}


# Changing what this reads requires bumping ``gallery_index.GALLERY_INDEX_VERSION``.
def _read_asset_facts(asset_path: Path, kind: str | None) -> FactsRead:
    """Read the raw facts of a media file: the embedded config, and the size (plus prompt text for an image); an audio file's facts come from :func:`_read_audio_facts`.

    The facts are incomplete when a reader failed, so the index does not store them.
    """
    if kind == "video":
        return _read_video_facts(asset_path)
    if kind == "audio":
        return _read_audio_facts(asset_path)
    complete = True
    config: dict[str, Any] | None = None
    try:
        if kind == "image" and asset_path.suffix.lower() == ".png":
            config = read_png_config(asset_path)
    except Exception:
        complete = False
    image: dict[str, Any] = {}
    if kind == "image":
        try:
            with Image.open(asset_path) as opened:
                image = {"width": opened.width, "height": opened.height, "prompt": image_prompt_text(opened)}
        except FileNotFoundError, OSError, UnidentifiedImageError, ValueError:
            complete = False
    return FactsRead({"config": config, "image": image}, complete)


def _read_video_facts(asset_path: Path) -> FactsRead:
    """Read a video's embedded config and displayed size with one ffprobe call.

    The config is only read from ``.mp4`` files. The size is what a player shows (rotation applied), and is left out
    when the file has no video stream.
    """
    try:
        data = ffprobe_json(asset_path, count_packets=False)
    except Exception:
        return FactsRead({"config": None, "image": {}}, False)
    complete = True
    config: dict[str, Any] | None = None
    try:
        config = config_from_probe(data) if asset_path.suffix.lower() == ".mp4" else None
    except ValueError:
        complete = False
    try:
        probe = parse_probe(data)
        video = {"width": probe.width, "height": probe.height, "fps": round(probe.fps, 3) or None}
    except ValueError:
        video = {}
    return FactsRead({"config": config, "image": {}, "video": video}, complete)


def _read_audio_facts(asset_path: Path) -> FactsRead:
    """Read an audio file's embedded config and its ``audio`` facts: ``duration`` (seconds), ``channels`` and ``sample_rate``.

    One ffprobe call gives all of it; the file is never decoded. The waveform ``peaks`` are not read here: :func:`audio_peaks`
    computes them on the first request for a file and stores them beside these facts. A reader that fails leaves its facts
    out and marks the read incomplete, so the index reads the file again later.
    """
    try:
        data = ffprobe_json(asset_path, count_packets=False)
    except Exception:
        return FactsRead({"config": None, "image": {}, "audio": {}}, False)
    complete = True
    config: dict[str, Any] | None = None
    try:
        config = config_from_probe(data)
    except ValueError:
        complete = False
    stream = next((item for item in data.get("streams") or [] if isinstance(item, dict) and item.get("codec_type") == "audio"), None)
    channels = optional_int(stream.get("channels")) if stream else None
    rate = optional_int(stream.get("sample_rate")) if stream else None
    audio: dict[str, Any] = {}
    if not channels or not rate:
        complete = False  # no audio stream, or one that ffprobe could not make sense of
    else:
        duration = optional_float(stream.get("duration")) or optional_float((data.get("format") or {}).get("duration"))
        audio = {key: value for key, value in {"duration": duration, "channels": channels, "sample_rate": rate}.items() if value is not None}
    return FactsRead({"config": config, "image": {}, "audio": audio}, complete)


def _read_scanned_facts(file: ScannedFile) -> FactsRead:
    """Read the facts of a scanned file; the reader the gallery index calls for new or changed files."""
    return _read_asset_facts(file.path, _asset_kind(file.path))


def _parse_generated_filename(asset_path: Path) -> dict[str, Any]:
    match = re.search(
        r"_(?P<width>\d+)x(?P<height>\d+)(?:_\d+f)?(?:_.*?)?_steps(?P<steps>\d+)(?:_cfg(?P<guidance>[-+]?\d+(?:\.\d+)?))?_seed(?P<seed>\d+)",
        asset_path.stem,
    )
    if match is None:
        return {}
    parsed = match.groupdict()
    return {
        "width": optional_int(parsed.get("width")),
        "height": optional_int(parsed.get("height")),
        "steps": optional_int(parsed.get("steps")),
        "guidance": optional_float(parsed.get("guidance")),
        "seed": optional_int(parsed.get("seed")),
    }


def _coerce_text(value: Any) -> str:
    return optional_text(value) or "Unavailable"


def _format_guidance(value: float | None) -> str:
    if value is None:
        return "Unavailable"
    return f"{value:g}"


def _paginate_assets(assets: list[GalleryAsset], *, page: int, page_size: int) -> tuple[list[GalleryAsset], int | None]:
    start = (page - 1) * page_size
    end = start + page_size
    next_page = page + 1 if end < len(assets) else None
    return assets[start:end], next_page


def _asset_kind(path: Path) -> str | None:
    suffix = path.suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in VIDEO_EXTENSIONS:
        return "video"
    if suffix in AUDIO_EXTENSIONS:
        return "audio"
    return None


def _is_hidden_from_inventory(root: Path, candidate: Path) -> bool:
    return any(_is_staging_part(part) for part in candidate.relative_to(root).parts)


def _is_staging_part(part: str) -> bool:
    """Return whether a path component names an upload or scratch directory that never holds gallery assets."""
    return part in _STAGING_DIR_NAMES or part.startswith(_STAGING_PREFIXES)


def _format_age(timestamp: float) -> str:
    seconds = max(0, int(time() - timestamp))
    if seconds < 60:
        return f"{seconds}s ago"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes}m ago"
    hours = minutes // 60
    if hours < 24:
        return f"{hours}h ago"
    days = hours // 24
    return f"{days}d ago"
