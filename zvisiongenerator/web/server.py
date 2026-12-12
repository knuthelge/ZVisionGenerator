"""Serve the maintained FastAPI backend, Svelte SPA shell, and JSON/SSE job endpoints for the Web UI."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import math
import os
import queue
import random
import re
import stat
import subprocess
import threading
import sys
import time
import warnings
from collections.abc import Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from PIL import Image, UnidentifiedImageError

from zvisiongenerator.backends import (
    accelerator_memory_budget_or_none as memory_budget,
    get_backend_name,
    get_prompt_enhancer_session,
    supports_video_audio,
    supports_video_extend,
    video_file_upscale_method,
)
from zvisiongenerator.backends.prompt_enhancer_session import runs_on_cpu, smart_budget_bytes
from zvisiongenerator.converters.convert_checkpoint import H3_MODEL_TYPE, LTX_MODEL_TYPES, MODEL_TYPES, VIDEO_MODEL_TYPES
from zvisiongenerator.converters.lora_import import import_lora_local
from zvisiongenerator.core.audio_types import AudioGenerationRequest, VoiceDesignRequest, VoiceRef
from zvisiongenerator.core.ideogram4 import compact_caption
from zvisiongenerator.core.image_types import ImageGenerationRequest
from zvisiongenerator.core.video_types import AudioTrack, ExtendSource, LtxVideoUpscaleRequest, VideoFileUpscaleRequest, VideoGenerationRequest
from zvisiongenerator.downloads.declaration import declared_repo_ids
from zvisiongenerator.downloads.flights import DownloadFlights
from zvisiongenerator.downloads.hub_access import save_token as save_hub_token
from zvisiongenerator.downloads.hub_access import token_source as hub_token_source
from zvisiongenerator.utils.model_metadata import alias_map, model_display_name
from zvisiongenerator.utils import app_db
from zvisiongenerator.utils.audio_preset import AudioPreset
from zvisiongenerator.utils.audio_request import check_seed
from zvisiongenerator.utils.audio_track import probe_track_seconds, require_readable_track
from zvisiongenerator.utils.atomic_write import write_bytes_atomic
from zvisiongenerator.utils.enhancer_models import ENHANCER_TIERS
from zvisiongenerator.utils.config import (
    configured_enhancer_models,
    load_config,
    resolve_defaults,
    resolve_enhancer_model,
    resolve_upscale_steps,
    validate_scheduler,
    validate_sharpen_amount,
    video_family,
)
from zvisiongenerator.utils.paths import join_huggingface_revision
from zvisiongenerator.utils.enhance_record import parse_enhance_record
from zvisiongenerator.utils.lora_trigger import clean_trigger
from zvisiongenerator.utils.curated_loras import curated_by_id
from zvisiongenerator.utils.ffmpeg import require_ffmpeg
from zvisiongenerator.utils.subprocess_env import utf8_child_env
from zvisiongenerator.utils.image_model_detect import declared_image_model, detect_image_model
from zvisiongenerator.utils.lora import resolve_lora_references
from zvisiongenerator.utils.licences import load_licences
from zvisiongenerator.utils.paths import get_ziv_data_dir, resolve_model_path
from zvisiongenerator.utils.prompt_compose import expand_random_choices
from zvisiongenerator.utils.prompt_enhance import (
    ENHANCE_FORMATS,
    EnhanceContext,
    EnhanceResult,
    EnhanceSettings,
    enhance_context,
    enhance_options,
    image_enhance_entries,
    enhance_prompt,
    resolve_parts,
    settings_from_mapping,
    validate_settings,
)
from zvisiongenerator.utils.image_notes import CANT_SEE_MESSAGE, ClipFrame, NoteSources, NotesOutcome, describe_sources, unseen_message
from zvisiongenerator.utils.prompt_enhance_caption import enhance_caption
from zvisiongenerator.utils.prompt_enhance_video import EnhancePairResult, enhance_video_prompt, split_scene_action
from zvisiongenerator.utils.prompts import enhance_by_set as group_enhance_by_set
from zvisiongenerator.utils.prompts import scene_by_set as group_scene_by_set
from zvisiongenerator.utils.provenance import UPSCALE_METHOD_LTX, UPSCALE_METHOD_SEEDVR2
from zvisiongenerator.processing.edit_region import edit_output_size
from zvisiongenerator.utils.edit_request import check_edit_inputs, parse_extend, read_edit_source
from zvisiongenerator.utils.video_cut import extend_cut_point
from zvisiongenerator.utils.input_images import IMAGE_EXTENSIONS
from zvisiongenerator.utils.lora_preview import LARGE_PREVIEW_EDGE, PREVIEW_EDGE
from zvisiongenerator.utils.references import check_reference_count, check_reference_files, missing_reference_files
from zvisiongenerator.utils.upscale import VIDEO_UPSCALE_FACTOR
from zvisiongenerator.utils.voice_candidates import candidate_file, candidates_dir, clear_candidates
from zvisiongenerator.utils.voice_library import delete_voice, list_voices, rename_voice, voice_by_slug
from zvisiongenerator.utils.seedvr2 import SeedVR2Setup, seedvr2_row_name, seedvr2_tier_label
from zvisiongenerator.cutout_runner import CutoutCheck, check_cutout_source
from zvisiongenerator.upscale_runner import read_upscale_source
from zvisiongenerator.video_file_upscale_runner import read_video_file_source, read_video_upscale_source
from zvisiongenerator.utils.auto_chain import auto_chain
from zvisiongenerator.utils.prompt_parts import PartsResult, enhance_parts
from zvisiongenerator.utils.video_parts import clean_part_lines, part_texts
from zvisiongenerator.utils.video_extend import apply_extend_args, extend_step, require_extend_family
from zvisiongenerator.utils.video_model_detect import VideoModelInfo
from zvisiongenerator.utils.video_support import unsupported_video_request
from zvisiongenerator.workflows import build_seedvr2_upscale_workflow, build_upscale_workflow, generation_prompt
from zvisiongenerator.utils.audio_writers import FillResult, NoChangeError
from zvisiongenerator.web.audio_enhance import AUDIO_MODE, audio_done_frame, audio_text_frame, run_audio_enhance, validate_audio_enhance_body
from zvisiongenerator.web.audio_models import find_audio_model, runnable_audio_models
from zvisiongenerator.web.audio_job import AudioFields, audio_request_from_fields
from zvisiongenerator.web.enhance_images import NoteCache, read_enhance_sources
from zvisiongenerator.web.job_inputs import job_input
from zvisiongenerator.web.edit_job import EDIT_MASK_FIELD, EDIT_SOURCE_FIELD, EDIT_WORKFLOW, read_job_paint
from zvisiongenerator.web.planned_upload import PlannedUpload, planned_form, planned_upload_path
from zvisiongenerator.web.config import WebUiConfig, load_web_config
from zvisiongenerator.web.config_api import build_api_config_response
from zvisiongenerator.web.config_contract import (
    discover_content_filter_setting,
    discover_huggingface_enabled,
    persist_discover_huggingface,
    persist_first_run_skipped,
    persist_writable_config_patch,
    resolve_output_dir as resolve_config_output_dir,
)
from zvisiongenerator.web.discover_api import build_curated, check_json, hf_source, installed_sizes, list_json, curated_repo_index, curated_source, repo_json
from zvisiongenerator.web.discover_hub import RepoDetail, check_family, list_adapters, read_repo
from zvisiongenerator.web.listing_filter import ListingFilter, content_filter_level, listing_filter_for, packaged_listing_filter
from zvisiongenerator.web.download_lane import DownloadLane
from zvisiongenerator.web.cutout_api import cutout_job_context, cutout_json_request
from zvisiongenerator.web.hdr_api import hdr_json_request, plan_video_hdr
from zvisiongenerator.web.extend_api import EXTEND_UNAVAILABLE_MESSAGE, extend_context_from_body, extend_source_response, load_source_video, requested_extend_frames
from zvisiongenerator.web.gallery import (
    audio_peaks,
    VIDEO_EXTENSIONS,
    build_gallery_page_json,
    delete_gallery_assets,
    filter_and_sort_assets,
    gallery_asset_for_output_path,
    gallery_asset_to_json,
    gallery_assets_for_ids,
    job_output_files,
    list_gallery_assets,
    move_gallery_assets,
    output_source_folder,
    resolve_media_asset,
    resolve_output_asset_path,
    set_asset_starred,
)
from zvisiongenerator.web.asset_records import AssetRecordsError
from zvisiongenerator.web.gallery_zip import zip_stream
from zvisiongenerator.web.job_log import JOB_LOG_PAGE_SIZE, JobLog, JobLogError
from zvisiongenerator.web.memory_readout import machine_probe
from zvisiongenerator.web.hub_client import CachedFetch, HubError, validated_file, validated_repo
from zvisiongenerator.web.json_fields import json_field
from zvisiongenerator.web.memory_api import memory_response
from zvisiongenerator.web.request_fields import (
    image_ratio,
    image_size_name,
    optional_text,
    settled_video_steps,
    text_or_default,
    video_model_name,
    video_ratio_and_size,
)
from zvisiongenerator.web.lora_details import describe_installed
from zvisiongenerator.web.lora_download import LoraInstaller, import_source
from zvisiongenerator.utils.lora_sources import SOURCES, LoraSourcesError
from zvisiongenerator.web.recent_prompts import RECENT_MODES, RecentPrompts, RecentPromptsError, recent_prompt_entry
from zvisiongenerator.web.job_downloads import JobDownloadPart, audio_design_part, audio_model_part, job_download_parts, job_model_part, matte_part, planned_targets
from zvisiongenerator.web.model_download_plan import parts_summary, row_plan
from zvisiongenerator.web.path_browser import (
    AUDIO_TRACK_EXTENSIONS,
    TRACK_MEDIA_EXTENSIONS,
    BrowsePlace,
    BrowsePurpose,
    DirectoryListing,
    browse_places,
    create_folder,
    default_place_dir,
    host_drives,
    list_directory,
    resolve_purpose,
)
from zvisiongenerator.web import browse_media
from zvisiongenerator.web.upload_folders import UPLOADS_FOLDER
from zvisiongenerator.web.video_frame_api import frame_response
from zvisiongenerator.web.request_guard import LocalRequestGuardMiddleware, is_cross_site_fetch
from zvisiongenerator.web.adjust_api import adjust_json_request, save_adjusted
from zvisiongenerator.web.trace_worker import TraceSuperseded, TraceWorker
from zvisiongenerator.web.vectorise_api import vectorise_json_request
from zvisiongenerator.web.upscale_api import plan_ltx_video_upscale, plan_seedvr2_upscale, plan_upscale, plan_video_upscale, upscale_json_request, upscale_size_label, video_upscale_size_label
from zvisiongenerator.web.video_clip import clip_defaults, require_upscale_factor, resolve_video_clip, resolve_video_model
from zvisiongenerator.web.prompt_builder import PromptFileChangedError, append_entry_payload, create_prompt_file, load_document_payload, preview_document_payload, save_document_payload
from zvisiongenerator.web.prompt_files import inspect_prompt_file, resolve_prompt_file_options, write_prompt_file
from zvisiongenerator.web.projects import PROJECT_FIELD, create_project, folder_project, list_projects, project_dir
from zvisiongenerator.web.voices import design_payload, parse_design_body, save_candidate_voice, save_recording_voice, staged_upload, voice_payload
from zvisiongenerator.web.presets import create_preset, delete_preset, list_presets, rename_preset, update_preset
from zvisiongenerator.web.model_delete import (
    DeleteTarget,
    audio_delete_target,
    delete_lora,
    delete_model,
    delete_scope,
    enhancer_delete_target,
    matte_delete_target,
    model_delete_target,
    seedvr2_delete_target,
)
from zvisiongenerator.review import image_review_enabled
from zvisiongenerator.web.job_contract import CUTOUT_SUPPORTED_CONTROLS, HDR_SUPPORTED_CONTROLS, UPSCALE_SUPPORTED_CONTROLS, generation_supported_controls
from zvisiongenerator.web.web_runner import JobConflictError, UnsupportedJobControlError, WebRunner, worker_runtime_context
from zvisiongenerator.web.workspace_api import build_models_response, build_workspace_bootstrap_view, build_workspace_response, find_other_downloads
from zvisiongenerator.utils.hf_cache import free_stranded_shared_files
from zvisiongenerator.utils.model_files import disk_size_label, huggingface_cache_dir
from zvisiongenerator.web.workspace_contract import (
    CANONICAL_WORKFLOW_VALUES,
    DEFAULT_PROMPT_SOURCE,
    IDEA_CONTROL,
    IDEA_SOURCE,
    PROMPT_FILE_CONTRACT,
    PROMPT_SOURCE_VALUES,
    REFERENCE_FIELD,
    WORKFLOW_DEFINITIONS,
    build_workflow_contract,
    canonicalize_workflow,
    workflow_mode,
)


_DOCS_ASSETS_DIR = Path(__file__).resolve().parents[2] / "docs" / "assets"

_WORKFLOW_DEFINITIONS = WORKFLOW_DEFINITIONS

_PROMPT_FILE_EXTENSIONS = tuple(PROMPT_FILE_CONTRACT["accepted_extensions"])

download_flights = DownloadFlights()
job_log = JobLog(app_db.app_db_path)
recent_prompts = RecentPrompts(app_db.app_db_path)
# The notes on images an enhancer has made, shared by the Enhance button and the prompts of a Generate job.
_enhance_note_cache = NoteCache()
web_runner = WebRunner(download_flights=download_flights, job_log=job_log, memory_probe=machine_probe(), note_memory=lambda repo, revision: _enhance_note_cache.view(repo, revision))
download_lane = DownloadLane(flights=download_flights)
trace_worker = TraceWorker()
lora_sources = SOURCES
lora_installer = LoraInstaller(download_lane, loras_dir=lambda: get_ziv_data_dir() / "loras", sources=lora_sources)
hub_fetch = CachedFetch()
logger = logging.getLogger(__name__)
_ENHANCE_TERMINAL_FRAMES = frozenset({"done", "error"})
# How long shutting down waits for a running Models-page download's child process to stop and clean up.
_LANE_SHUTDOWN_SECS = 10.0


@asynccontextmanager
async def _lifespan(_: FastAPI):
    """Own the background worker pool for the life of the FastAPI app."""
    try:
        await run_in_threadpool(lora_installer.sweep_staging)
        yield
    finally:
        download_lane.shutdown(join_timeout=_LANE_SHUTDOWN_SECS)
        web_runner.shutdown()
        trace_worker.shutdown()


# Blocking handler work (folder listings, conversion, imports) is offloaded with run_in_threadpool (AnyIO's worker
# pool), not asyncio.to_thread: the SSE streams wait on asyncio's default executor, so long listings or conversions
# must not occupy its threads and stall progress updates.
app = FastAPI(title="Z-Vision Generator Web UI", lifespan=_lifespan)
app.add_middleware(LocalRequestGuardMiddleware)
app.mount("/app-static", StaticFiles(directory=str(Path(__file__).with_name("static") / "app"), check_dir=False), name="app-static")


@app.get("/docs/assets/{asset_name}")
async def docs_asset(asset_name: str) -> FileResponse:
    """Serve preview branding assets referenced by the web docs and browser clients."""
    asset_path = _resolve_docs_asset_path(asset_name)
    if asset_path is None or not asset_path.is_file():
        raise HTTPException(status_code=404, detail=f"Unknown asset: {asset_name}")
    return FileResponse(asset_path)


@app.get("/media/{asset_path:path}")
def output_media(asset_path: str) -> FileResponse:
    """Serve generated media files by output-root-relative asset ID."""
    resolved = resolve_media_asset(_media_output_root(), asset_path)
    if resolved is None or not resolved[1].is_file():
        raise HTTPException(status_code=404, detail=f"Unknown media asset: {asset_path}")
    _rel_path, candidate, _kind = resolved
    return FileResponse(candidate)


_media_output_root_cache: tuple[tuple[object, ...], Path] | None = None


def _media_output_root() -> Path:
    """Resolve the output root without building the full Web UI config (model inventory) per media request.

    Cached on the user config file's identity, so a gallery page of thumbnails parses the config once; a save
    (atomic replace) changes the stat and refreshes it.
    """
    global _media_output_root_cache
    data_dir = get_ziv_data_dir()
    try:
        config_stat = (data_dir / "config.yaml").stat()
        cache_key: tuple[object, ...] = (str(data_dir), config_stat.st_ino, config_stat.st_mtime_ns, config_stat.st_size)
    except OSError:
        cache_key = (str(data_dir), None)
    cached = _media_output_root_cache
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    ui_config = load_config().get("ui") or {}
    output_dir = ui_config.get("output_dir") if isinstance(ui_config, dict) else None
    root = resolve_config_output_dir(output_dir).resolve()
    _media_output_root_cache = (cache_key, root)
    return root


@app.get("/")
async def root_redirect() -> RedirectResponse:
    """Redirect the root URL to the Svelte SPA."""
    return RedirectResponse(url="/app", status_code=302)


@app.get("/app")
async def spa_root() -> FileResponse:
    """Serve the Svelte SPA entry point, revalidated on every load so a rebuilt UI reaches installed apps."""
    spa_index = Path(__file__).with_name("static") / "app" / "index.html"
    if not spa_index.is_file():
        raise HTTPException(status_code=503, detail="Svelte SPA not built. Run: make frontend-build")
    return FileResponse(spa_index, headers={"Cache-Control": "no-cache"})


@app.get("/api/browse")
async def api_browse(purpose: str, path: str = "", hidden: bool = False, show_all: bool = Query(False, alias="all")) -> dict[str, Any]:
    """List one host-local folder for the in-app path browser, keeping what *purpose* can choose."""
    browse_purpose = _browse_purpose(purpose)
    try:
        listing = await run_in_threadpool(_list_browse_directory, browse_purpose, path, show_hidden=hidden, show_all=show_all)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Permission denied: {exc.filename or path}.") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return listing.to_payload()


@app.get("/api/browse/places")
async def api_browse_places(purpose: str) -> dict[str, Any]:
    """Return what *purpose* chooses and the path browser's sidebar shortcuts for it."""
    browse_purpose = _browse_purpose(purpose)
    places = await run_in_threadpool(_browse_places, browse_purpose)
    return {"purpose": browse_purpose.to_payload(), "places": [place.to_payload() for place in places]}


@app.post("/api/browse/folder")
async def api_browse_folder(request: Request) -> dict[str, str]:
    """Create a folder from the path browser for a folder purpose (New folder)."""
    payload = await request.json()
    browse_purpose = _browse_purpose(_required_json_string(payload, "purpose"))
    parent = _required_json_string(payload, "path")
    name = _required_json_string(payload, "name")
    try:
        created = await run_in_threadpool(create_folder, browse_purpose, parent, name)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=f"'{name}' already exists.") from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=f"Permission denied: {parent}.") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"path": str(created)}


def _refuse_cross_site_fetch(request: Request) -> None:
    """Refuse a request another site made, so a page elsewhere can't embed a local file's preview or player."""
    if is_cross_site_fetch(request.headers.get("sec-fetch-site")):
        raise HTTPException(status_code=403, detail="Cross-site requests are not allowed.")


async def _browse_media_file(purpose: str, path: str, kinds: tuple[str, ...]) -> browse_media.MediaFile:
    """Check that *path* is a file *purpose* may show through a route serving *kinds*."""
    browse_purpose = _browse_purpose(purpose)
    try:
        return await run_in_threadpool(browse_media.media_file, browse_purpose, path, kinds)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/browse/preview", dependencies=[Depends(_refuse_cross_site_fetch)])
async def api_browse_preview(request: Request, purpose: str, path: str, frame: Literal["tenth", "last"] = "tenth", size: Literal["small", "large"] = "small", at: float | None = None) -> Response:
    """Return a WebP picture (at most 384 px, or 768 px with ``size=large``) of an image, or of a video's frame 10% in, its last frame (``frame=last``) or the frame second ``at`` lies in."""
    media = await _browse_media_file(purpose, path, browse_media.PREVIEW_KINDS)
    if frame == "last" and media.kind != "video":
        raise HTTPException(status_code=422, detail="Only a video has a last frame.")
    if at is not None:
        if media.kind != "video":
            raise HTTPException(status_code=422, detail="Only a video has a frame at a time.")
        if frame == "last":
            raise HTTPException(status_code=422, detail="Name a time or the last frame, not both.")
        if not math.isfinite(at) or at < 0:
            raise HTTPException(status_code=422, detail="at must be a number of seconds, zero or more.")
    edge = LARGE_PREVIEW_EDGE if size == "large" else PREVIEW_EDGE
    return await browse_media.serve_preview(request, media, frame=frame, cache_dir=browse_media.cache_directory(get_ziv_data_dir()), edge=edge, at=at)


@app.get("/api/browse/info", dependencies=[Depends(_refuse_cross_site_fetch)])
async def api_browse_info(request: Request, purpose: str, path: str) -> Response:
    """Return the facts of an image, audio or video file as JSON."""
    media = await _browse_media_file(purpose, path, browse_media.INFO_KINDS)
    return await browse_media.serve_info(request, media)


@app.get("/api/browse/sprite", dependencies=[Depends(_refuse_cross_site_fetch)])
async def api_browse_sprite(request: Request, purpose: str, path: str) -> Response:
    """Return a JPEG contact sheet of a video: at most 121 evenly spaced frames in an 11 x 11 grid, 160 px on the long side."""
    media = await _browse_media_file(purpose, path, browse_media.SPRITE_KINDS)
    return await browse_media.serve_sprite(request, media, browse_media.cache_directory(get_ziv_data_dir()))


@app.get("/api/browse/media", dependencies=[Depends(_refuse_cross_site_fetch)])
async def api_browse_media(purpose: str, path: str) -> FileResponse:
    """Return an audio, video or image file itself, with range requests: for the browser's players, and the painter's full-size picture."""
    media = await _browse_media_file(purpose, path, browse_media.MEDIA_KINDS)
    return browse_media.serve_media(media)


@app.get("/thumbs/{asset_path:path}")
async def output_thumbnail(request: Request, asset_path: str) -> Response:
    """Serve the large WebP thumbnail of a generated image, or of a video's frame 10% in, by output-root-relative asset ID."""
    candidate = resolve_output_asset_path(_media_output_root(), asset_path)
    suffix = candidate.suffix.lower() if candidate is not None else ""
    kind = "image" if suffix in IMAGE_EXTENSIONS else "video" if suffix in VIDEO_EXTENSIONS else None
    if candidate is None or kind is None:
        raise HTTPException(status_code=404, detail=f"Unknown media asset: {asset_path}")
    try:
        media = await run_in_threadpool(browse_media.confined_media_file, candidate, kind)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return await browse_media.serve_preview(request, media, frame="tenth", cache_dir=browse_media.cache_directory(get_ziv_data_dir()), edge=LARGE_PREVIEW_EDGE)


def _browse_purpose(name: str) -> BrowsePurpose:
    try:
        return resolve_purpose(name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _browse_places(purpose: BrowsePurpose) -> tuple[BrowsePlace, ...]:
    return browse_places(purpose, home=Path.home(), output_root=_media_output_root(), data_dir=get_ziv_data_dir(), drives=host_drives())


def _list_browse_directory(purpose: BrowsePurpose, path: str, *, show_hidden: bool, show_all: bool) -> DirectoryListing:
    """List *path*, or the purpose's own place when it is empty; blocking, so it runs in the thread pool."""
    # Only an empty path opens at the purpose's place, which reads the config.
    default_dir = None if path.strip() else default_place_dir(purpose, home=Path.home(), output_root=_media_output_root(), data_dir=get_ziv_data_dir())
    return list_directory(purpose, path, default_dir=default_dir, show_hidden=show_hidden, show_all=show_all)


@app.post("/api/extend/source")
async def api_extend_source(request: Request) -> dict[str, Any]:
    """Inspect a host-local video that may be extended: its facts, recorded scene and prompt, and problems."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    try:
        return await run_in_threadpool(extend_source_response, payload, load_web_config())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/video/frame")
async def api_video_frame(request: Request) -> dict[str, Any]:
    """Save the frame of a host-local video that a time lies in as a PNG under the output folder's uploads, and return its path."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    try:
        return await run_in_threadpool(frame_response, payload, _media_output_root())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/references/check")
async def api_references_check(request: Request) -> dict[str, list[str]]:
    """Report which of the given host-local reference paths are no longer files, so the Workspace can flag those rows."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    paths = payload.get("paths") if isinstance(payload, dict) else None
    if not isinstance(paths, list) or not all(isinstance(path, str) for path in paths):
        raise HTTPException(status_code=422, detail="paths must be a list of strings.")
    return {"missing": await run_in_threadpool(missing_reference_files, paths)}


@app.post("/api/memory")
async def api_memory(request: Request) -> dict[str, Any] | None:
    """Judge whether a job fits this machine's memory, one row per choice of its quantize level or Low memory; starts no job.

    Answers ``null`` when this machine has no memory budget or the model's weights are unknown. See :func:`memory_response`.
    """
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    try:
        return await run_in_threadpool(memory_response, payload, load_web_config(), budget=memory_budget(), downloading_loras=lora_installer.pending_sizes())
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/audio-track/inspect")
async def api_audio_track_inspect(request: Request) -> dict[str, Any]:
    """Report the length of a host-local audio file and its display name, so the Workspace can show it next to the track's name."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    try:
        return await run_in_threadpool(_audio_track_inspection, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/prompt-files/inspect")
async def api_prompt_file_inspect(request: Request) -> dict[str, Any]:
    """Inspect a host-local prompt file and return active option metadata."""
    payload = await request.json()
    try:
        document = await run_in_threadpool(inspect_prompt_file, _required_json_string(payload, "path"), accepted_extensions=_PROMPT_FILE_EXTENSIONS)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"path": document.path, "options": document.options}


@app.put("/api/prompt-files/write")
async def api_prompt_file_write(request: Request) -> dict[str, Any]:
    """Validate and atomically replace a host-local prompt file."""
    payload = await request.json()
    try:
        document = await run_in_threadpool(
            write_prompt_file,
            _required_json_string(payload, "path"),
            _required_json_string(payload, "raw_text"),
            accepted_extensions=_PROMPT_FILE_EXTENSIONS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"path": document.path, "options": document.options}


@app.post("/api/prompt-files/document")
async def api_prompt_file_document(request: Request) -> dict[str, Any]:
    """Load a prompt file as a builder document (or its raw text and problem, for repair)."""
    payload = await request.json()
    try:
        return await run_in_threadpool(load_document_payload, _required_json_string(payload, "path"), accepted_extensions=_PROMPT_FILE_EXTENSIONS)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.put("/api/prompt-files/document")
async def api_prompt_file_document_save(request: Request) -> dict[str, Any]:
    """Save a builder document onto its prompt file; 409 when the file changed on disk since it was loaded."""
    payload = await request.json()
    base_text = payload.get("base_text")
    try:
        return await run_in_threadpool(
            save_document_payload,
            _required_json_string(payload, "path"),
            _required_json_string(payload, "revision"),
            payload.get("document"),
            base_text=base_text if isinstance(base_text, str) else None,
            force=payload.get("force") is True,
            accepted_extensions=_PROMPT_FILE_EXTENSIONS,
        )
    except PromptFileChangedError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/prompt-files/preview")
async def api_prompt_file_preview(request: Request) -> dict[str, Any]:
    """Preview a builder document: resolved prompts, problems, snippet use counts, and an optional roll."""
    payload = await request.json()
    roll_entry_id = payload.get("roll_entry_id")
    try:
        return await run_in_threadpool(preview_document_payload, payload.get("document"), roll_entry_id=roll_entry_id if isinstance(roll_entry_id, str) else None)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/prompt-files/create")
async def api_prompt_file_create(request: Request) -> dict[str, Any]:
    """Create a new, empty prompt file in an existing folder."""
    payload = await request.json()
    try:
        return await run_in_threadpool(
            create_prompt_file,
            _required_json_string(payload, "directory"),
            _required_json_string(payload, "name"),
            accepted_extensions=_PROMPT_FILE_EXTENSIONS,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/prompt-files/append")
async def api_prompt_file_append(request: Request) -> dict[str, Any]:
    """Append a prompt to the ``prompts`` set of a prompt file (the set is added at the end when missing)."""
    payload = await request.json()
    path = _required_json_string(payload, "path")
    try:
        prompt = json_field(payload, "prompt", str, "a string") or ""
        scene = json_field(payload, "scene", str, "a string")
        negative = json_field(payload, "negative", str, "a string")
        return await run_in_threadpool(append_entry_payload, path, prompt, scene=scene, negative=negative, accepted_extensions=_PROMPT_FILE_EXTENSIONS)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/prompt/enhance")
async def enhance_prompt_endpoint(request: Request) -> StreamingResponse:
    """Stream an on-demand prompt enhancement as NDJSON frames: ``status`` → ``text``* → ``done`` | ``error``.

    Image frames carry ``text`` / ``prompt``. Video frames also carry the split ``scene`` and ``prompt`` parts: ``text`` frames
    ``{text, scene, prompt}`` and the ``done`` frame ``{scene, prompt, clamped, warning?}``. Audio (``mode: "audio"`` with a ``task``) frames
    carry the written texts in ``fields``: ``text`` frames ``{task, text, fields}`` and the ``done`` frame ``{task, fields, clamped, model, warning?}``.

    The body is JSON, or a form (``multipart/form-data``) when the draft has images: a ``request`` field with that JSON plus the image fields
    Generate takes (``image_file`` / ``image_path``, ``end_image_file`` / ``end_image_path`` and a repeated ``reference``). The
    enhancer looks at those images first (status ``describing``) and the ``done`` frame's ``warning`` says when it could not.
    For an extension the server also reads the frame it continues from (``context.extend_from``, else the clip's end) out of the source clip.
    """
    form = None
    if request.headers.get("content-type", "").startswith(("multipart/form-data", "application/x-www-form-urlencoded")):
        form = await request.form()
        text = form.get("request")
        if not isinstance(text, str):
            raise HTTPException(status_code=422, detail="A multipart request needs a 'request' field with the JSON body.")
    try:
        body = json.loads(text) if form is not None else await request.json()
    except ValueError as exc:  # json.JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    try:
        job = await run_in_threadpool(_validate_enhance_body, body)
        job["sources"], job["unread"] = await run_in_threadpool(_enhance_sources, form, job)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session = get_prompt_enhancer_session()
    reservation: list[object] = []

    busy_message = "Prompt enhancement is available when all jobs have finished."

    def _reserve() -> None:
        if _quantize_slot["busy"]:
            raise JobConflictError(_QUANTIZING_MESSAGE)
        token = session.reserve()
        if token is None:
            raise JobConflictError("Another prompt enhancement is in progress.")
        reservation.append(token)

    try:
        # Atomic with job admission: no job can start between this check and the enhancer claiming the slot.
        web_runner.admit_exclusive(_reserve, busy_message=busy_message)
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    frames: queue.Queue[dict[str, Any]] = queue.Queue()
    cancelled = threading.Event()
    # One dedicated thread owns the whole enhancement (load + generate): MLX streams are thread-local.
    threading.Thread(target=_run_enhancement, args=(job, frames, cancelled, reservation[0]), name="ziv-prompt-enhance", daemon=True).start()

    async def _stream():
        try:
            while True:
                frame = await asyncio.to_thread(frames.get)
                yield json.dumps(frame) + "\n"
                if frame["type"] in _ENHANCE_TERMINAL_FRAMES:
                    return
        finally:
            cancelled.set()

    return StreamingResponse(_stream(), media_type="application/x-ndjson", headers={"Cache-Control": "no-store"})


_ENHANCING_MESSAGE = "Prompt enhancement in progress. Wait for it to finish before starting a job."
_QUANTIZING_MESSAGE = "A model is being quantized on the Models page. Wait for it to finish before starting a job."


def _reject_while_busy() -> None:
    """Job admission check: refuse a job while an on-demand enhancement or a model quantization holds memory.

    Both can only start while no job is active, so with jobs active a busy enhancer belongs to a job's own
    preflight and the new job simply queues behind it.
    """
    if web_runner.has_active_jobs():
        return
    if get_prompt_enhancer_session().busy():
        raise JobConflictError(_ENHANCING_MESSAGE)
    if _quantize_slot["busy"]:
        raise JobConflictError(_QUANTIZING_MESSAGE)


# A converter run that saves a quantized copy loads a full model, so it excludes generation jobs (and vice versa).
# Claimed and checked under the web runner's job lock (``admit_exclusive`` / ``admission_check``).
_quantize_slot = {"busy": False}


@contextmanager
def _claim_quantize_slot() -> Iterator[None]:
    """Hold the quantize slot for one converter run; raise JobConflictError while a job runs or another holds it."""

    def _claim() -> None:
        if _quantize_slot["busy"]:
            raise JobConflictError("Another model is being quantized. Wait for it to finish.")
        session = get_prompt_enhancer_session()
        if session.busy():
            raise JobConflictError(_ENHANCING_MESSAGE)
        # The converter loads a full model: free an enhancer an on-demand Enhance left resident.
        session.release()
        _quantize_slot["busy"] = True

    web_runner.admit_exclusive(_claim, busy_message="Wait for all jobs to finish before saving a quantized copy; both would need a full model in memory.")
    try:
        yield
    finally:
        _quantize_slot["busy"] = False


def _enhance_sources(form: Any, job: dict[str, Any]) -> tuple[NoteSources, tuple[str, ...]]:
    """Return the images the enhancer looks at and the roles of those it could not read.

    The images are those a multipart request carries for the job's context, so JSON and audio requests have none. An
    extension also has the frame it continues from, which the server reads out of the source clip (``job["clip_end"]``).
    """
    context = job.get("context")
    clip_end = job.get("clip_end")
    if form is None or context is None:
        return NoteSources(clip_end=clip_end), ()
    output_dir = _resolve_output_dir(load_web_config().output_dir)
    sources, unread = read_enhance_sources(
        form,
        output_dir=output_dir,
        mode=job["mode"],
        context=context,
        resolve_image=_resolve_reference_image,
        reference_rows=_form_values(form, REFERENCE_FIELD),
        resolve_reference=_resolve_reference_row,
    )
    return replace(sources, clip_end=clip_end), unread


def _validate_enhance_body(body: Any) -> dict[str, Any]:
    """Validate an enhance request body into the job parameters for :func:`_run_enhancement`."""
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    mode = body.get("mode", "image")
    if mode not in ("image", "video", AUDIO_MODE):
        raise ValueError("mode must be 'image', 'video' or 'audio'.")
    if mode == AUDIO_MODE:
        return _validate_audio_enhance_body(body)
    prompt = body.get("prompt")
    scene = ""
    if mode == "video":
        scene = body.get("scene", "")
        if not isinstance(scene, str):
            raise ValueError("scene must be a string.")
        if prompt is None:
            prompt = ""
        if not isinstance(prompt, str):
            raise ValueError("Enter a scene or a prompt to enhance.")
    elif not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Enter a prompt to enhance.")
    context, clip_end = _enhance_context_from_body(body.get("context"), mode=mode, prompt=prompt)
    part_seconds = _part_seconds_from_body(body.get("context"), mode=mode)
    next_parts = _next_parts_from_body(body.get("next_parts"), part_seconds)
    # Extending a clip may start from nothing: the enhancer then continues the scene naturally.
    if mode == "video" and not context.extends and not (prompt.strip() or scene.strip()):
        raise ValueError("Enter a scene or a prompt to enhance.")
    settings = settings_from_mapping(body.get("settings") or {}, mode=mode, motion_in_image="warn")
    tier = _body_choice(body, "enhance_model", ENHANCER_TIERS)
    caption = mode == "image" and _body_choice(body, "format", ENHANCE_FORMATS) == "json"
    validate_settings(settings, mode=mode)
    app_config = load_config()
    options = enhance_options(app_config)
    max_words = body.get("max_words")
    if max_words is None:
        max_words = int(options["length"]["max_words"])
    if isinstance(max_words, bool) or not isinstance(max_words, int) or not 1 <= max_words <= 1000:
        raise ValueError("max_words must be an integer between 1 and 1000.")
    repo, revision = resolve_enhancer_model(app_config, platform_key=sys.platform, cli_model=tier, budget_bytes=smart_budget_bytes(tier))
    return {
        "prompt": prompt,
        "scene": scene,
        "mode": mode,
        "caption": caption,
        "settings": settings,
        "context": context,
        "clip_end": clip_end,
        "part_seconds": part_seconds,
        "next_parts": next_parts,
        "ceiling": max_words,
        "repo": repo,
        "revision": revision,
        "options": options,
        "idle_seconds": options["idle_release_seconds"],
    }


def _part_seconds_from_body(raw: Any, *, mode: str) -> tuple[float, ...]:
    """Return the length in seconds of each part of a video made in parts, from ``context.part_seconds``; empty when the request has none.

    It is read apart from :func:`_enhance_context_from_body`, whose extension branch returns early, so an Extend in parts gets its part lengths too.

    Raises:
        ValueError: If ``part_seconds`` is sent for an image, or is not a list of two or more positive numbers.
    """
    value = raw.get("part_seconds") if isinstance(raw, dict) else None
    if value is None:
        return ()
    if mode != "video":
        raise ValueError("context.part_seconds applies to video only.")
    if not isinstance(value, list) or len(value) < 2 or any(isinstance(item, bool) or not isinstance(item, (int, float)) or not item > 0 for item in value):
        raise ValueError("context.part_seconds must be a list of two or more positive numbers.")
    return tuple(float(item) for item in value)


def _next_parts_from_body(raw: Any, part_seconds: tuple[float, ...]) -> tuple[str, ...]:
    """Return the texts of parts 2..N fitted to the plan, from the request's ``next_parts`` (blank where a box is empty); empty without ``part_seconds``.

    A count that differs from the plan is not an error: extra texts join the last part and missing ones are blank (see :func:`~zvisiongenerator.utils.video_parts.part_texts`).

    Raises:
        ValueError: If ``next_parts`` is not a list of strings, or holds text without ``context.part_seconds``.
    """
    if raw is None:
        return ()
    if not isinstance(raw, list) or any(not isinstance(item, str) for item in raw):
        raise ValueError("next_parts must be a list of strings.")
    if not part_seconds:
        if any(item.strip() for item in raw):
            raise ValueError("next_parts needs context.part_seconds.")
        return ()
    return part_texts(tuple(raw), len(part_seconds) - 1)


def _validate_audio_enhance_body(body: dict[str, Any]) -> dict[str, Any]:
    """Validate an audio enhance body (see :func:`~zvisiongenerator.web.audio_enhance.validate_audio_enhance_body`) and add the enhancer it runs on."""
    tier = _body_choice(body, "enhance_model", ENHANCER_TIERS)
    app_config = load_config()
    job = validate_audio_enhance_body(body, app_config=app_config)
    options = enhance_options(app_config)
    repo, revision = resolve_enhancer_model(app_config, platform_key=sys.platform, cli_model=tier, budget_bytes=smart_budget_bytes(tier))
    return {**job, "repo": repo, "revision": revision, "options": options, "idle_seconds": options["idle_release_seconds"]}


def _body_choice(body: dict[str, Any], key: str, allowed: tuple[str, ...]) -> str | None:
    """Return the request body's *key* when it is one of *allowed*, ``None`` when absent."""
    value = body.get(key)
    if value is not None and value not in allowed:
        raise ValueError(f"{key} must be one of: {', '.join(allowed)}.")
    return value


def _enhance_context_from_body(raw: Any, *, mode: str, prompt: str = "") -> tuple[EnhanceContext, ClipFrame | None]:
    """Validate the enhance request's job facts (frame size or ratio, frames, fps, audio, audio track, start image, references) and return them with the frame an extension continues from.

    A video request with ``context.source_video`` extends that clip: the server reads the clip's size, frame rate and
    recorded prompt itself; the scene is the request's. The source, the new length and the audio setting come from the client.
    The frame is the clip's end (see :func:`~zvisiongenerator.web.extend_api.extend_context_from_body`); any other request has ``None``.

    Args:
        prompt: The user's prompt template, compared with a legacy source's recorded prompt.
    """
    if raw is None:
        return EnhanceContext(), None
    if not isinstance(raw, dict):
        raise ValueError("context must be a JSON object.")
    if mode == "video" and raw.get("source_video") is not None:
        return extend_context_from_body(raw, prompt)

    def _positive(key: str) -> int | float | None:
        value = raw.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
            raise ValueError(f"context.{key} must be a positive number.")
        return value

    ratio = raw.get("ratio")
    if ratio is not None and not isinstance(ratio, str):
        raise ValueError("context.ratio must be a string such as '16:9'.")
    references = raw.get("references", 0)
    if isinstance(references, bool) or not isinstance(references, int) or references < 0:
        raise ValueError("context.references must be a non-negative whole number.")
    context = enhance_context(
        mode=mode,
        width=_positive("width"),
        height=_positive("height"),
        ratio=ratio,
        frames=_positive("frames"),
        fps=_positive("fps"),
        # An audio track is the clip's sound, so the model generates none for the rewrite to describe.
        audio=raw.get("audio") is True and raw.get("audio_track") is not True and supports_video_audio(),
        reference_image=raw.get("reference_image") is True,
        references=references,
        end_image=raw.get("end_image") is True,
    )
    return context, None


def _run_enhancement(job: dict[str, Any], frames: queue.Queue[dict[str, Any]], cancelled: threading.Event, reservation: object | None = None) -> None:
    """Load (if needed) and run the enhancer on this thread, pushing NDJSON frames to *frames*."""
    try:
        with worker_runtime_context():
            session = get_prompt_enhancer_session()
            with session.acquire(job["repo"], job["revision"], idle_seconds=job["idle_seconds"], on_phase=lambda phase: frames.put({"type": "status", "phase": phase})) as enhancer:
                job, unseen = _with_image_notes(job, enhancer, frames, cancelled)
                frames.put({"type": "status", "phase": "generating_cpu" if runs_on_cpu(enhancer) else "generating"})
                result = _enhance_for_job(job, enhancer, frames, cancelled)
        frames.put(_enhance_done_frame(job["mode"], result, model=join_huggingface_revision(job["repo"], job["revision"]), task=job.get("task"), unseen=unseen))
    except NoChangeError as exc:
        # A writer that left the text as it was: the Web UI shows it as a note, not an error.
        frames.put({"type": "error", "detail": str(exc), "no_change": True})
    except (RuntimeError, ValueError) as exc:
        frames.put({"type": "error", "detail": str(exc)})
    except Exception as exc:  # noqa: BLE001 - any loader/runtime failure must still end the stream
        logger.exception("Prompt enhancement failed")
        frames.put({"type": "error", "detail": f"Prompt enhancement failed: {exc}"})
    finally:
        if reservation is not None:
            get_prompt_enhancer_session().cancel_reservation(reservation)


def _with_image_notes(job: dict[str, Any], enhancer: Any, frames: queue.Queue[dict[str, Any]], cancelled: threading.Event) -> tuple[dict[str, Any], str | None]:
    """Describe the job's images once and return the job with the notes in its context, plus the sentence for images not looked at (None when all were).

    A job without images is returned as it is. A model that can't see images writes without them; a ``describing`` status
    is pushed only when the model will look. An image that could not be read (``job["unread"]``) is named in the sentence.
    """
    sources: NoteSources = job.get("sources") or NoteSources()
    unread: tuple[str, ...] = job.get("unread", ())
    if sources.empty and not unread:
        return job, None
    if not enhancer.sees_images:
        return job, CANT_SEE_MESSAGE
    outcome = NotesOutcome(notes=job["context"].notes)
    if not sources.empty:
        frames.put({"type": "status", "phase": "describing"})
        outcome = describe_sources(enhancer, sources, mode=job["mode"], cancelled=cancelled.is_set, memory=_enhance_note_cache.view(job["repo"], job["revision"]))
    outcome = replace(outcome, failures=(*unread, *outcome.failures))
    return {**job, "context": replace(job["context"], notes=outcome.notes)}, unseen_message(outcome)


def _enhance_for_job(job: dict[str, Any], enhancer: Any, frames: queue.Queue[dict[str, Any]], cancelled: threading.Event) -> EnhanceResult | EnhancePairResult | FillResult | PartsResult:
    """Run the enhancement for *job*, pushing ``text`` frames (video frames carry the split ``scene`` and ``prompt``, audio frames their ``fields``).

    A video made in parts (``part_seconds``) is written whole, so it pushes no ``text`` frames.
    """
    options = job["options"]
    if job["mode"] == AUDIO_MODE:
        return run_audio_enhance(
            job,
            enhancer,
            seed=random.randint(0, 2**31 - 1),
            temperature=options["temperature"],
            on_text=lambda text: frames.put(audio_text_frame(job["task"], text)),
            cancelled=cancelled.is_set,
        )
    common = {
        "seed": random.randint(0, 2**31 - 1),
        "ceiling": job["ceiling"],
        "context": job.get("context"),
        "length_cfg": options["length"],
        "temperature": options["temperature"],
        "max_tokens": options["max_new_tokens"],
        "cancelled": cancelled.is_set,
    }
    if job["mode"] != "video":
        rewrite = enhance_caption if job.get("caption") else partial(enhance_prompt, mode="image")
        return rewrite(enhancer, expand_random_choices(job["prompt"]), job["settings"], on_text=lambda text: frames.put({"type": "text", "text": text}), **common)
    scene = expand_random_choices(job.get("scene", ""))
    context = job.get("context")
    if job.get("part_seconds"):
        actions = (expand_random_choices(job["prompt"]), *(expand_random_choices(text) for text in job["next_parts"]))
        return enhance_parts(enhancer, scene, actions, job["settings"], part_seconds=job["part_seconds"], **common)
    # Only the action is written when the settings ask for it and there is a scene to keep: no scene text streams.
    action_only = resolve_parts(job["settings"], scene=scene, extends=bool(context is not None and context.extends), reference_image=bool(context is not None and context.reference_image)) == "action"

    def _on_text(text: str) -> None:
        part_scene, part_prompt = split_scene_action(text, action_only=action_only)
        frames.put({"type": "text", "text": text, "scene": part_scene, "prompt": part_prompt})

    return enhance_video_prompt(enhancer, scene, expand_random_choices(job["prompt"]), job["settings"], on_text=_on_text, **common)


def _enhance_done_frame(mode: str, result: EnhanceResult | EnhancePairResult | FillResult | PartsResult, *, model: str, task: str | None = None, unseen: str | None = None) -> dict[str, Any]:
    """Return the terminal ``done`` frame: ``{prompt, clamped, model, warning?}`` for images, plus ``scene`` for video, ``{task, fields, ...}`` for audio.

    ``model`` is the enhancer that wrote it (``REPO[@REVISION]``), which the client sends back with Generate so the asset
    records it. A video frame's ``scene`` is ``""`` when the scene was not rewritten (action only), so the client keeps the user's scene.
    A video made in parts has ``{scene, prompt, next_parts, clamped, model, warning?}``: ``prompt`` is part 1's text and ``next_parts`` parts 2..N, a part the
    user left empty coming back ``""``.
    ``unseen`` is the sentence for images the enhancer did not look at; it leads the frame's ``warning``.
    """
    if mode == AUDIO_MODE and task is not None:
        return audio_done_frame(task, result, model=model)
    if isinstance(result, PartsResult):
        frame = {"type": "done", "scene": result.scene, "prompt": result.actions[0], "next_parts": list(result.actions[1:]), "clamped": result.clamped, "model": model}
        warning = " ".join(part for part in (unseen, result.warning) if part)
        return {**frame, "warning": warning} if warning else frame
    frame: dict[str, Any] = {"type": "done", "prompt": result.prompt, "clamped": result.clamped, "model": model}
    if isinstance(result, EnhancePairResult):
        frame = {"type": "done", "scene": result.scene, **{key: frame[key] for key in ("prompt", "clamped", "model")}}
    warning = " ".join(part for part in (unseen, result.warning) if part)
    if warning:
        frame["warning"] = warning
    return frame


@app.post("/api/generate")
async def generate(request: Request) -> JSONResponse:
    """Accept multipart form submissions and queue image or video generation jobs."""
    form = await request.form()
    return await run_in_threadpool(_generate_from_form, form)


@app.post("/api/generate/plan")
async def generate_plan(request: Request) -> dict[str, Any]:
    """Return what the generate form would download before it runs: the missing parts, their sizes and the free space."""
    form = await request.form()
    return await run_in_threadpool(_generate_plan_from_form, form)


@dataclass(frozen=True)
class ParsedJob:
    """A generate form that passed validation: the job it asks for, ready to queue or to plan the downloads of."""

    request: ImageGenerationRequest | VideoGenerationRequest
    prompts_data: dict[str, list[tuple[str, str | None]]]
    config: dict[str, Any]
    args: argparse.Namespace
    model_ref: str
    enhance_by_set: dict[str, list[EnhanceSettings | None]] | None
    scene_by_set: dict[str, list[str | None]] | None
    context: dict[str, Any]
    supported_controls: tuple[str, ...]


@dataclass(frozen=True)
class ParsedAudioJob:
    """An audio generate form that passed validation: the job it asks for, ready to queue or to plan the downloads of."""

    request: AudioGenerationRequest
    preset: AudioPreset
    config: dict[str, Any]
    runs: int
    seed: int | None
    output_dir: str
    context: dict[str, Any]
    supported_controls: tuple[str, ...]


_GENERATE_MODES = ("image", "video", "audio")
"""The modes of ``/api/generate`` and ``/api/generate/plan``."""


def _generate_mode(form: Any) -> str:
    """Return the mode a generate form asks for (``image`` when it names none).

    Raises:
        ValueError: If the mode is not one of ``_GENERATE_MODES``.
    """
    mode = str(form.get("mode", "image")).strip().lower() or "image"
    if mode not in _GENERATE_MODES:
        raise ValueError(f"Unknown mode '{mode}'. Use one of: {', '.join(_GENERATE_MODES)}.")
    return mode


def _generate_plan_from_form(form: Any) -> dict[str, Any]:
    """Parse a generate form like a submit does and summarise the downloads its job would start; runs off the event loop.

    The uploads are never read or saved: each file stands for itself by name (see :mod:`zvisiongenerator.web.planned_upload`),
    so only the checks on the fields apply. What the files' contents decide (a readable image, a decodable recording, the voice's
    length and consent) is checked when the form is submitted.
    """
    web_config = load_web_config()
    form = planned_form(form)
    try:
        mode = _generate_mode(form)
        if mode == "audio":
            audio = _parse_audio_job(form, web_config, planning=True)
            parts = (audio_model_part(audio.preset, voice=audio.request.voice is not None),)
        else:
            parsed = _parse_video_job(form, web_config) if mode == "video" else _parse_image_job(form, web_config)
            parts = job_download_parts(parsed.request, parsed.config, platform_key=sys.platform, model_ref=parsed.model_ref, args=parsed.args, enhance_by_set=parsed.enhance_by_set)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _summarize_job_parts(parts)


def _summarize_job_parts(parts: tuple[JobDownloadPart, ...]) -> dict[str, Any]:
    """Return the download dialog's plan for a job's *parts* with their licences, leaving out the parts already on their way.

    A part is on its way when a running download, a queued or running job or a queued or running Models-page download
    fetches any of its targets; the user was asked about it already.
    """
    committed = (*download_flights.active(), *web_runner.committed_targets(), *download_lane.committed_targets())
    try:
        return parts_summary(parts, committed=committed, licences=load_licences())
    except RuntimeError as exc:
        raise HTTPException(status_code=424, detail=str(exc)) from exc


def _job_parts(
    request: Any,
    config: dict[str, Any],
    *,
    model_ref: str | None,
    args: argparse.Namespace | None = None,
    enhance_by_set: dict[str, list[EnhanceSettings | None]] | None = None,
) -> tuple[JobDownloadPart, ...]:
    """Return the download parts of the job for *request*, planned once at submit: the runner keeps their targets while the job is queued or running and downloads the model's part as planned.

    A plan that cannot be made leaves the job with none: the job plans again and reports the problem itself when it runs.
    """
    try:
        return job_download_parts(request, config, platform_key=sys.platform, model_ref=model_ref, args=args, enhance_by_set=enhance_by_set)
    except ValueError, RuntimeError:
        return ()


def _generate_from_form(form: Any) -> JSONResponse:
    """Validate a parsed generate form and queue the job; runs off the event loop."""
    web_config = load_web_config()

    try:
        mode = _generate_mode(form)
        if mode == "video":
            job_context = _submit_video_job(form, web_config)
        elif mode == "audio":
            job_context = _submit_audio_job(form, web_config)
        else:
            job_context = _submit_image_job(form, web_config)
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    _remember_prompt(form, str(job_context["context"]["workflow"]) if mode == "audio" else mode)
    return _job_response(str(job_context["job_id"]), job_context["context"], job_context.get("supported_controls", ()))


def _remember_prompt(form: Any, mode: str) -> None:
    """Store the inline prompt of an accepted submit in the recent prompts of *mode* (an audio kind for audio); a failure only warns."""
    try:
        entry = recent_prompt_entry(
            prompt_source=optional_text(form, "prompt_source"),
            prompt=optional_text(form, "prompt"),
            json_prompt=optional_text(form, "json_prompt"),
            scene=optional_text(form, "scene"),
            negative_prompt=optional_text(form, "negative_prompt"),
            mode=mode,
            used_at=time.time(),
            lyrics=optional_text(form, "lyrics"),
        )
        if entry is not None:
            recent_prompts.record(entry)
    except Exception as exc:  # noqa: BLE001 - remembering a prompt must never fail the submit
        warnings.warn(f"Could not remember the prompt: {exc}", stacklevel=2)


def _job_response(job_id: str, context: dict[str, Any], supported_controls: tuple[str, ...]) -> JSONResponse:
    """Return the response to a job submission: its public context, event URLs and place in the queue."""
    try:
        queue_position = web_runner.get_job_snapshot(job_id)["queue_position"]
    except KeyError:
        queue_position = None
    return JSONResponse(
        {
            "job_id": job_id,
            "workflow": context["workflow"],
            "job_type": context["job_type"],
            "prompt": context["prompt"],
            "model": context["model"],
            "model_label": context.get("model_label") or context["model"],
            "runs": context["runs"],
            "created_at": context["created_at"],
            "events_url": f"/jobs/{job_id}/events",
            "status_url": f"/jobs/{job_id}",
            "supported_controls": list(supported_controls),
            "meta": context["meta"],
            "width": context.get("width"),
            "height": context.get("height"),
            "notices": list(context.get("notices", ())),
            "queue_position": queue_position,
            "save_project": context.get("save_project"),
            "inputs": [dict(entry) for entry in context.get("inputs", ())],
            **({"media_type": context["media_type"]} if "media_type" in context else {}),
            **({"upscale_method": context["upscale_method"]} if "upscale_method" in context else {}),
        }
    )


def _public_job_context(
    form: Any,
    *,
    job_type: str,
    workflow: str,
    model: str,
    model_label: str,
    prompt: str,
    runs: int,
    meta: str,
    width: int | None,
    height: int | None,
    output_dir: str,
    save_dir: str,
    uploads: dict[str, str | list[str] | None],
    inputs: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Build the public context a job carries from submission on (shown in snapshots and the queue).

    ``workflow`` is the one the job runs, decided from the inputs it received rather than from what the form posted.
    ``width`` and ``height`` are the size the job renders at, which gives its preview the output's shape.
    ``output_dir`` is the output root and ``save_dir`` the folder the job really saves into; the project it names (or
    ``None``) is carried as ``save_project``, apart from the recorded settings, because an Extend saves beside its source.
    ``uploads`` maps each path setting (``image_path``, ``end_image_path``) to the file the job uses for it, and
    ``reference_path`` to the list of every reference file in order.
    ``inputs`` are the records (see ``job_inputs.job_input``) of the files the job starts from, shown by name.
    """
    return {
        "workflow": workflow,
        "job_type": job_type,
        "prompt": prompt,
        "model": model,
        "model_label": model_label,
        "runs": runs,
        "meta": meta,
        "width": width,
        "height": height,
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "output_dir": output_dir,
        "save_project": folder_project(Path(output_dir), save_dir),
        "settings": _submitted_settings(form, uploads=uploads),
        "inputs": list(inputs or ()),
    }


def _sent_file_name(form: Any, path_key: str) -> str | None:
    """Return the file name a sender gave the upload of *path_key*, or None when the form carries no upload for it."""
    upload = form.get(_upload_field(path_key))
    return str(upload.filename) if _is_uploaded_file(upload) else None


def _path_inputs(form: Any, role: str, path_key: str, path: str | None) -> list[dict[str, str]]:
    """Return the input record of the file a path field names (``[]`` when the job has none), under the name its upload had."""
    if not path:
        return []
    return [job_input(role, path, "image", name=_sent_file_name(form, path_key))]


def _reference_inputs(form: Any, paths: list[str]) -> list[dict[str, str]]:
    """Return one input record per reference file, in order; an uploaded one keeps the name its sender gave it.

    The names are read like ``_resolve_reference_images`` reads the values: an upload names its file, a typed path is
    named by the file itself, and a blank value is skipped.
    """
    names = [str(value.filename) if _is_uploaded_file(value) else None for value in _form_values(form, REFERENCE_FIELD) if _is_uploaded_file(value) or (isinstance(value, str) and value.strip())]
    return [job_input("reference", path, "image", name=names[index] if index < len(names) else None) for index, path in enumerate(paths)]


def _submitted_settings(form: Any, *, uploads: dict[str, str | list[str] | None]) -> dict[str, str | list[str]]:
    """Return the submitted text fields verbatim (repeated fields as lists); an upload becomes its saved path.

    The repeated ``reference`` field is replaced by ``reference_path``, the resolved reference files in order, so Load
    settings and Retry restore every row, uploads included.

    Args:
        form: The submitted form.
        uploads: Each path setting (such as ``image_path``) mapped to the file the job uses for it. An entry is recorded
            only when the form carries the matching upload field (``image_file`` for ``image_path``). A list value
            (``reference_path``) is recorded whole when it is not empty.
    """
    settings: dict[str, str | list[str]] = {}
    # Starlette's FormData repeats a key per value; plain mappings (tests, internal callers) have one item per key.
    items = form.multi_items() if hasattr(form, "multi_items") else form.items()
    for key, value in items:
        if key in (REFERENCE_FIELD, PROJECT_FIELD):
            continue
        if isinstance(value, list):
            settings[key] = [str(item) for item in value]
            continue
        if not isinstance(value, str):
            continue
        if key not in settings:
            settings[key] = value
            continue
        existing = settings[key]
        settings[key] = [*existing, value] if isinstance(existing, list) else [existing, value]
    for path_key, saved_path in uploads.items():
        if isinstance(saved_path, list):
            if saved_path:
                settings[path_key] = list(saved_path)
        elif saved_path and _is_uploaded_file(form.get(_upload_field(path_key))):
            settings[path_key] = saved_path
    return settings


@app.post("/api/upscale")
async def upscale(request: Request) -> JSONResponse:
    """Queue a job that upscales an existing gallery image 2× or 4×, refined with its recorded settings."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_upscale_from_body, body)


@app.post("/api/hdr")
async def hdr(request: Request) -> JSONResponse:
    """Queue a job that makes an HDR copy of an existing gallery video in the look the body names, saved beside it."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_hdr_from_body, body)


def _hdr_from_body(body: Any) -> JSONResponse:
    """Validate an HDR copy request, check the video and submit the job; runs off the event loop."""
    try:
        asset_id, look = hdr_json_request(body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    source_path = resolve_output_asset_path(_media_output_root(), asset_id)
    if source_path is None:
        raise HTTPException(status_code=422, detail="The file must be inside the output folder.")
    if source_path.suffix.lower() not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=422, detail=f"{source_path.name} isn't a video; HDR copies are made from videos.")
    try:
        require_ffmpeg()
        source, recorded_config = read_video_file_source(source_path, refusal="can't be made HDR: ")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    hdr_request, context = plan_video_hdr(source, recorded_config, load_web_config(), look)
    try:
        job_id = web_runner.submit_video_hdr_job(request=hdr_request, admission_check=_reject_while_busy, context=context)
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _job_response(job_id, context, HDR_SUPPORTED_CONTROLS)


@app.post("/api/cutout/plan")
async def cutout_plan(request: Request) -> dict[str, Any]:
    """Return what removing the background of a gallery image would download before it runs: the missing models, their sizes and the free space."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_cutout_plan_from_body, body)


@app.post("/api/cutout")
async def cutout(request: Request) -> JSONResponse:
    """Queue a job that saves a copy of an existing gallery image with its background removed, beside it."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_cutout_from_body, body)


def _cutout_plan_from_body(body: Any) -> dict[str, Any]:
    """Check the image like a submit does and summarise the downloads its cut-out would start; runs off the event loop."""
    _parse_cutout_body(body)
    return _summarize_job_parts((matte_part(),))


def _cutout_from_body(body: Any) -> JSONResponse:
    """Validate a Remove background request, check the image and submit the job; runs off the event loop."""
    check = _parse_cutout_body(body)
    context = cutout_job_context(check, load_web_config())
    try:
        job_id = web_runner.submit_cutout_job(
            source=check.path,
            planned_targets=planned_targets((matte_part(),)),
            admission_check=_reject_while_busy,
            context=context,
        )
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _job_response(job_id, context, CUTOUT_SUPPORTED_CONTROLS)


def _parse_cutout_body(body: Any) -> CutoutCheck:
    """Validate a Remove background body and check the image from its header, without decoding its pixels.

    Raises:
        HTTPException: With the status that tells why the request was refused.
    """
    try:
        asset_id = cutout_json_request(body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    source_path = resolve_output_asset_path(_media_output_root(), asset_id)
    if source_path is None:
        raise HTTPException(status_code=422, detail="The file must be inside the output folder.")
    unknown = HTTPException(status_code=404, detail=f"Unknown image: {asset_id}")
    if source_path.suffix.lower() not in IMAGE_EXTENSIONS or not source_path.is_file():
        raise unknown
    try:
        return check_cutout_source(source_path)
    except FileNotFoundError as exc:
        raise unknown from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/adjust")
async def api_adjust(request: Request) -> dict[str, Any]:
    """Save a gallery image rotated, flipped, cropped and colour-adjusted, as a copy or over a PNG original; answers with the saved asset."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_adjust_from_body, body)


def _adjust_from_body(body: Any) -> dict[str, Any]:
    """Validate an Adjust body, save the picture and describe the saved asset; blocking, so it runs in the thread pool."""
    try:
        adjust = adjust_json_request(body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    root = _media_output_root()
    path = resolve_output_asset_path(root, adjust.asset_id)
    if path is None:
        raise HTTPException(status_code=422, detail="The file must be inside the output folder.")
    unknown = HTTPException(status_code=404, detail=f"Unknown image: {adjust.asset_id}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise unknown
    try:
        saved = save_adjusted(path, adjust)
    except FileNotFoundError as exc:
        raise unknown from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save {path.name}: {exc.strerror or type(exc).__name__}") from exc
    asset = gallery_asset_for_output_path(str(root), str(saved))
    if asset is None:
        raise HTTPException(status_code=500, detail=f"Could not save {path.name}: the saved file is not listed.")
    return {"asset": gallery_asset_to_json(asset, load_web_config())}


@app.post("/api/vectorise")
async def api_vectorise(request: Request) -> Response:
    """Trace a gallery image to SVG and answer with the SVG text; nothing is saved."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_vectorise_from_body, body)


def _vectorise_from_body(body: Any) -> Response:
    """Validate a Vectorise body and trace the picture in the worker process; blocking, so it runs in the thread pool."""
    try:
        vectorise = vectorise_json_request(body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    path = resolve_output_asset_path(_media_output_root(), vectorise.asset_id)
    if path is None:
        raise HTTPException(status_code=422, detail="The file must be inside the output folder.")
    unknown = HTTPException(status_code=404, detail=f"Unknown image: {vectorise.asset_id}")
    if path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
        raise unknown
    try:
        traced = trace_worker.run(path, vectorise.settings)
    except TraceSuperseded as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise unknown from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=f"Could not make an SVG of {path.name}: {exc}") from exc
    return Response(
        traced.svg,
        media_type="image/svg+xml",
        headers={"X-Content-Type-Options": "nosniff", "X-Shape-Count": str(traced.shapes), "Cache-Control": "no-store"},
    )


@app.post("/api/upscale/plan")
async def upscale_plan(request: Request) -> dict[str, Any]:
    """Return what an upscale of a gallery file would download before it runs: the missing parts, their sizes and the free space."""
    try:
        body = await request.json()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    return await run_in_threadpool(_upscale_plan_from_body, body)


@dataclass(frozen=True)
class ParsedUpscale:
    """An upscale request that passed validation: the job it asks for, ready to queue or to plan the downloads of."""

    request: ImageGenerationRequest | VideoFileUpscaleRequest | LtxVideoUpscaleRequest
    model_ref: str | None
    config: dict[str, Any]
    context: dict[str, Any]
    workflow: Any  # the workflow an image upscale shows; None for a video file


def _upscale_plan_from_body(body: Any) -> dict[str, Any]:
    """Parse an upscale body like a submit does and summarise the downloads its job would start; runs off the event loop."""
    parsed = _parse_upscale_body(body)
    try:
        parts = job_download_parts(parsed.request, parsed.config, platform_key=sys.platform, model_ref=parsed.model_ref)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return _summarize_job_parts(parts)


def _upscale_from_body(body: Any) -> JSONResponse:
    """Validate an upscale request, plan the job and submit it; runs off the event loop."""
    parsed = _parse_upscale_body(body)
    parts = _job_parts(parsed.request, parsed.config, model_ref=parsed.model_ref)
    targets, model_part = planned_targets(parts), job_model_part(parts)
    try:
        if isinstance(parsed.request, VideoFileUpscaleRequest):
            job_id = web_runner.submit_video_file_upscale_job(request=parsed.request, planned_targets=targets, admission_check=_reject_while_busy, context=parsed.context)
        elif isinstance(parsed.request, LtxVideoUpscaleRequest):
            job_id = web_runner.submit_ltx_video_upscale_job(
                request=parsed.request,
                config=parsed.config,
                planned_targets=targets,
                model_part=model_part,
                admission_check=_reject_while_busy,
                context=parsed.context,
            )
        else:
            job_id = web_runner.submit_upscale_job(
                request=parsed.request,
                workflow=parsed.workflow,
                model_ref=parsed.model_ref,
                config=parsed.config,
                planned_targets=targets,
                model_part=model_part,
                admission_check=_reject_while_busy,
                context=parsed.context,
            )
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _job_response(job_id, parsed.context, UPSCALE_SUPPORTED_CONTROLS)


def _parse_upscale_body(body: Any) -> ParsedUpscale:
    """Validate an upscale request and describe the job it asks for, without queueing it.

    Raises:
        HTTPException: With the status that tells why the request was refused.
    """
    try:
        asset_id, factor, method = upscale_json_request(body)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    source_path = resolve_output_asset_path(_media_output_root(), asset_id)
    if source_path is None:
        raise HTTPException(status_code=422, detail="The file must be inside the output folder.")
    if source_path.suffix.lower() in VIDEO_EXTENSIONS:
        return _parse_video_upscale(source_path, factor, method)
    if source_path.suffix.lower() not in IMAGE_EXTENSIONS or not source_path.is_file():
        raise HTTPException(status_code=404, detail=f"Unknown image: {asset_id}")

    if method == UPSCALE_METHOD_LTX:
        raise HTTPException(status_code=422, detail="Images are upscaled with SeedVR2 or the creative refine; LTX upscales videos.")
    web_config = load_web_config()
    setup = web_config.seedvr2
    use_seedvr2 = method == UPSCALE_METHOD_SEEDVR2
    if use_seedvr2 and setup is None:
        raise HTTPException(status_code=422, detail="SeedVR2 upscaling is not available on this machine.")
    try:
        source = read_upscale_source(source_path)
        if use_seedvr2:
            plan = plan_seedvr2_upscale(source, factor, setup=setup, platform_key=sys.platform)
        else:
            plan = plan_upscale(source, factor, web_config, backend_name=get_backend_name())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    # An upscale has no Workspace form, so it carries no settings to load back from the queue.
    upscale_model = seedvr2_tier_label(setup.tier.model, setup.weights) if use_seedvr2 else plan.request.model_name or ""
    context = {
        "workflow": "upscale",
        "job_type": "Upscale",
        "prompt": generation_prompt(plan.request.prompt, plan.request.resolved_prompt),
        "model": upscale_model,
        "model_label": model_display_name(upscale_model),
        "runs": 1,
        "meta": upscale_size_label(plan),
        "width": plan.option.width,
        "height": plan.option.height,
        "notices": list(plan.notices),
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "output_dir": web_config.output_dir,
        # The upscale saves beside its source, so it lands in the source's project.
        "save_project": folder_project(Path(web_config.output_dir), Path(source.path).parent),
        "settings": {},
        "inputs": [job_input("source", source.path, "image")],
    }
    workflow = build_seedvr2_upscale_workflow(transparent=plan.request.transparent) if use_seedvr2 else build_upscale_workflow(sharpen=plan.request.sharpen, transparent=plan.request.transparent)
    return ParsedUpscale(request=plan.request, model_ref=plan.model_ref, config=web_config.app_config, context=context, workflow=workflow)


def _parse_video_upscale(source_path: Path, factor: int, method: str) -> ParsedUpscale:
    """Validate an upscale request for a gallery video and describe the job it asks for, without queueing it.

    The method must be this platform's: ``seedvr2`` on Windows and Linux, ``ltx`` on macOS.
    """
    if method not in (UPSCALE_METHOD_SEEDVR2, UPSCALE_METHOD_LTX):
        raise HTTPException(status_code=422, detail="Videos are upscaled with SeedVR2 or LTX only.")
    if factor != VIDEO_UPSCALE_FACTOR:
        raise HTTPException(status_code=422, detail=f"Videos are upscaled {VIDEO_UPSCALE_FACTOR}× only.")
    web_config = load_web_config()
    platform_method = video_file_upscale_method()
    if platform_method != method or (method == UPSCALE_METHOD_SEEDVR2 and web_config.seedvr2 is None):
        raise HTTPException(status_code=422, detail="Video upscaling is not available on this machine.")
    try:
        require_ffmpeg()
        source, recorded_config = read_video_upscale_source(source_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if method == UPSCALE_METHOD_LTX:
        return _parse_ltx_video_upscale(source, recorded_config, web_config)
    setup = web_config.seedvr2
    plan = plan_video_upscale(source, recorded_config, setup=setup)
    upscale_model = seedvr2_tier_label(setup.tier.model, setup.weights)
    context = {
        "workflow": "upscale",
        "job_type": "Upscale",
        "media_type": "video",
        "upscale_method": UPSCALE_METHOD_SEEDVR2,
        "prompt": source.prompt or "",
        "model": upscale_model,
        "model_label": model_display_name(upscale_model),
        "runs": 1,
        "meta": video_upscale_size_label(plan),
        "width": plan.request.width,
        "height": plan.request.height,
        "notices": list(plan.notices),
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "output_dir": web_config.output_dir,
        # The upscale saves beside its source, so it lands in the source's project.
        "save_project": folder_project(Path(web_config.output_dir), Path(source.path).parent),
        "settings": {},
        "inputs": [job_input("source", source.path, "video")],
    }
    return ParsedUpscale(request=plan.request, model_ref=None, config=web_config.app_config, context=context, workflow=None)


def _parse_ltx_video_upscale(source: ExtendSource, recorded_config: dict[str, Any] | None, web_config: WebUiConfig) -> ParsedUpscale:
    """Plan the LTX upscale of a checked gallery video and describe the job it asks for, without queueing it (macOS)."""
    try:
        plan = plan_ltx_video_upscale(source, recorded_config, web_config)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    request = plan.request
    context = {
        "workflow": "upscale",
        "job_type": "Upscale",
        "media_type": "video",
        "upscale_method": UPSCALE_METHOD_LTX,
        "prompt": request.prompt,
        "model": request.model_name,
        "model_label": model_display_name(request.model_name),
        "runs": 1,
        "meta": video_upscale_size_label(plan),
        "width": request.width,
        "height": request.height,
        "notices": list(plan.notices),
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "output_dir": web_config.output_dir,
        # The upscale saves beside its source, so it lands in the source's project.
        "save_project": folder_project(Path(web_config.output_dir), Path(source.path).parent),
        "settings": {},
        "inputs": [job_input("source", source.path, "video")],
    }
    return ParsedUpscale(request=request, model_ref=None, config=web_config.app_config, context=context, workflow=None)


@app.post("/jobs/{job_id}/controls/{action}")
async def control_job(job_id: str, action: str, request: Request) -> dict[str, Any]:
    """Queue a supported control action for an active Web job.

    The optional JSON body carries the texts that come with a decision of a video review: ``{"prompt": "..."}`` the edited prompt of
    a retake, ``{"next_prompt": "..."}`` the text the next part is sent when approving a part that has one (blank allowed), and
    ``{"scene": "..."}`` the scene for that part (a retake) or the next part (an approve) and every later one (blank allowed); a plain
    control sends none.
    """
    texts = await _control_texts(request)
    try:
        return web_runner.queue_job_control(job_id, action, **texts)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc
    except UnsupportedJobControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _control_texts(request: Request) -> dict[str, str]:
    """Return the ``prompt``, ``next_prompt`` and ``scene`` a control request's JSON body has, by key; nothing for a key it lacks or without a body.

    Raises:
        HTTPException: With status 422 when the body is not a JSON object or a key it has is not a string.
    """
    if not await request.body():
        return {}
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Request body must be a JSON object.")
    texts: dict[str, str] = {}
    for key in ("prompt", "next_prompt", "scene"):
        value = payload.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            raise HTTPException(status_code=422, detail=f"{key} must be text.")
        texts[key] = value
    return texts


@app.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, object]:
    """Return a snapshot of a background job tracked by the web runner."""
    try:
        return web_runner.get_job_snapshot(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc


@app.get("/jobs/{job_id}/preview")
async def get_job_preview(job_id: str) -> Response:
    """Return the latest in-memory live preview of a running generation as a JPEG."""
    try:
        preview = web_runner.get_job_preview(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc
    if preview is None:
        raise HTTPException(status_code=404, detail="No live preview is available for this job.")
    return Response(content=preview, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


def _job_video_response(path: str | None, *, missing: str) -> FileResponse:
    """Serve the temporary mp4 at *path* the way the gallery serves its files, or answer 404 with *missing* when it is gone.

    The file stays cacheable by the player, which phones need to seek in it; the URL's ``v`` makes each render its own resource.
    """
    try:
        file_stat = os.stat(path) if path is not None else None
    except FileNotFoundError, NotADirectoryError:  # the job resumed or ended and removed its temporary files
        file_stat = None
    if path is None or file_stat is None or not stat.S_ISREG(file_stat.st_mode):
        raise HTTPException(status_code=404, detail=missing)
    return browse_media.serve_media(browse_media.MediaFile(path=Path(path), kind="video", stat=file_stat))


@app.get("/jobs/{job_id}/review")
async def get_job_review(job_id: str) -> Response:
    """Serve the clip or part of a video that waits for review as an mp4; ``v`` only busts the browser cache."""
    try:
        path = web_runner.get_job_review_path(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc
    return _job_video_response(path, missing="No render is waiting for review.")


@app.get("/jobs/{job_id}/part")
async def get_job_part(job_id: str, v: int) -> Response:
    """Serve the finished part of a video made in parts that came with ``part_version`` ``v`` as an mp4, so a player still on an older part keeps its own file."""
    try:
        path = web_runner.get_job_part_path(job_id, v)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc
    return _job_video_response(path, missing="No part is available.")


@app.get("/jobs/{job_id}/events")
async def stream_job_events(job_id: str, request: Request, after: int | None = Query(None, ge=0)) -> StreamingResponse:
    """Stream job progress as SSE frames for browser and programmatic consumers."""
    try:
        web_runner.get_job_snapshot(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc

    last_event_id = request.headers.get("last-event-id")
    header_event_id = int(last_event_id) if last_event_id and last_event_id.isascii() and last_event_id.isdecimal() else None
    after_event_id = header_event_id if header_event_id is not None else after

    return StreamingResponse(
        web_runner.stream_job_events(job_id, after_event_id=after_event_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _build_workspace_bootstrap_view(web_config: WebUiConfig) -> dict[str, Any]:
    """Resolve per-model bootstrap defaults using the same config layering as the CLI."""
    return build_workspace_bootstrap_view(web_config)


def _build_workspace_response(web_config: WebUiConfig, history_assets: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the workspace payload from backend-owned contract helpers."""
    jobs = web_runner.list_jobs()
    return build_workspace_response(
        web_config,
        history_assets,
        active_job=jobs["active_job"],
        queued_jobs=jobs["queued_jobs"],
        prompt_sources=list(PROMPT_SOURCE_VALUES),
        default_prompt_source=DEFAULT_PROMPT_SOURCE,
        prompt_file_contract=dict(PROMPT_FILE_CONTRACT),
        workflow_contract=_build_workflow_contract(web_config.app_config),
        build_bootstrap_view=_build_workspace_bootstrap_view,
    )


def _build_models_response(web_config: WebUiConfig, *, token_source: str | None) -> dict[str, Any]:
    """Build the models payload from shared backend inventory helpers."""
    return build_models_response(web_config, token_source=token_source)


def _resolve_docs_asset_path(asset_name: str) -> Path | None:
    candidate = (_DOCS_ASSETS_DIR / asset_name).resolve()
    try:
        candidate.relative_to(_DOCS_ASSETS_DIR)
    except ValueError:
        return None
    return candidate


def _canonicalize_workflow(value: Any, *, fallback: str | None = None) -> str | None:
    """Return a canonical workflow value, or fallback when value is absent or unsupported."""
    return canonicalize_workflow(value, fallback=fallback)


def _workflow_from_form(value: str | None, *, fallback: str) -> str:
    """Resolve a submitted workflow, rejecting non-canonical values."""
    if value is None:
        return fallback
    workflow = _canonicalize_workflow(value)
    if workflow is None:
        valid = ", ".join(name for name in CANONICAL_WORKFLOW_VALUES if workflow_mode(name) != "audio")
        raise ValueError(f"Unknown workflow '{value}'. Valid workflows: {valid}.")
    if workflow_mode(workflow) == "audio":
        raise ValueError(f"Workflow '{workflow}' makes audio: send mode=audio.")
    return workflow


def _build_workflow_contract(app_config: dict[str, Any]) -> dict[str, Any]:
    """Build the workflow contract; the audio workflows are listed for the kinds of the models in *app_config* that run on this machine."""
    audio_models = runnable_audio_models(app_config)
    return build_workflow_contract(
        video_audio=supports_video_audio(),
        video_extend=supports_video_extend(),
        audio_kinds={kind for preset in audio_models for kind in preset.kinds},
    )


def _submit_image_job(form: Any, web_config: WebUiConfig) -> dict[str, Any]:
    """Parse an image generate form and queue its job."""
    parsed = _parse_image_job(form, web_config)
    parts = _job_parts(parsed.request, parsed.config, model_ref=parsed.model_ref, args=parsed.args, enhance_by_set=parsed.enhance_by_set)
    job_id = web_runner.submit_image_request_job(
        request=parsed.request,
        prompts_data=parsed.prompts_data,
        config=parsed.config,
        args=parsed.args,
        model_ref=parsed.model_ref,
        quantize=parsed.args.quantize,
        enhance_by_set=parsed.enhance_by_set,
        planned_targets=planned_targets(parts),
        model_part=job_model_part(parts),
        admission_check=_reject_while_busy,
        context=parsed.context,
        supported_controls=parsed.supported_controls,
    )
    return {"job_id": job_id, "context": parsed.context, "supported_controls": parsed.supported_controls}


def _parse_image_job(form: Any, web_config: WebUiConfig) -> ParsedJob:
    """Validate an image generate form and describe the job it asks for, without queueing it.

    Raises:
        ValueError: If the form is invalid.
    """
    app_config = web_config.app_config
    workflow = _workflow_from_form(optional_text(form, "workflow"), fallback="txt2img")
    _refuse_idea_conflicts(form, workflow=workflow)
    if workflow == EDIT_WORKFLOW:
        return _parse_edit_job(form, web_config)
    model_name = text_or_default(form, "model", web_config.default_models.image)
    if not model_name:
        raise ValueError("An image model is required.")

    # The configured output directory is backend-owned. Accepting a copy from the
    # Workspace form lets a stale browser tab write to one root while Gallery and
    # /media serve another, which breaks previews and makes new assets disappear.
    output_dir = _resolve_output_dir(web_config.output_dir)
    save_dir = _project_save_dir(form, output_dir)
    upscale = _optional_int(form, "upscale")
    args = argparse.Namespace(
        ratio=image_ratio(form, web_config),
        size=None,
        width=_optional_int(form, "width"),
        height=_optional_int(form, "height"),
        runs=_optional_int(form, "runs") or 1,
        seed=_optional_int(form, "seed"),
        steps=_optional_int(form, "steps"),
        guidance=_optional_float(form, "guidance"),
        scheduler=optional_text(form, "scheduler"),
        upscale=upscale,
        upscale_denoise=_optional_float(form, "upscale_denoise"),
        upscale_steps=_optional_int(form, "upscale_steps"),
        upscale_guidance=_optional_float(form, "upscale_guidance"),
        # Left unset when the form omits it, so the model's default applies.
        upscale_sharpen=_checkbox(form, "upscale_sharpen") if "upscale_sharpen" in form else None,
        upscale_save_pre=_checkbox(form, "upscale_save_pre"),
        review=bool(upscale) and _checkbox(form, "review"),
        image_path=_resolve_reference_image(form, output_dir),
        reference_paths=_resolve_reference_images(form, output_dir),
        image_strength=_optional_float(form, "image_strength"),
        output=save_dir,
        model=model_name,
        quantize=_optional_int(form, "quantize"),
        sharpen=_resolve_numeric_toggle(form, "sharpen_enabled", "sharpen_amount", default_enabled=True),
        contrast=_resolve_numeric_toggle(form, "contrast_enabled", "contrast_amount", default_enabled=False),
        saturation=_resolve_numeric_toggle(form, "saturation_enabled", "saturation_amount", default_enabled=False),
        transparent=_checkbox(form, "transparent"),
        lora_paths=None,
        lora_weights=None,
        first_sigma=None,
        json_prompt_enabled=False,
    )
    args.size = image_size_name(form, web_config, args.ratio)
    if args.image_strength is None:
        args.image_strength = 0.5
    if _WORKFLOW_DEFINITIONS[workflow]["requires_reference_image"] and args.image_path is None:
        raise ValueError("Image to image requires a start image.")
    _validate_image_args(args, quantize_options=web_config.quantize_options)

    resolved_model = resolve_model_path(args.model, aliases=alias_map(app_config), platform_key=sys.platform)
    model_info = detect_image_model(resolved_model)
    defaults = resolve_defaults(
        model_info,
        app_config,
        {key: value for key, value in {"steps": args.steps, "guidance": args.guidance, "scheduler": args.scheduler}.items() if value is not None},
        get_backend_name(),
    )
    json_prompt_text = optional_text(form, "json_prompt")
    if json_prompt_text is not None:
        # JSON caption mode: bypass _resolve_prompt_submission so a JSON-only submission
        # is not rejected by the required-prompt check.
        if optional_text(form, "prompt") is not None:
            raise ValueError("Provide either a prompt or a structured JSON caption, not both.")
        prompt_source = optional_text(form, "prompt_source") or DEFAULT_PROMPT_SOURCE
        if prompt_source == "file":
            raise ValueError("A structured JSON caption cannot be combined with prompt-file mode.")
        try:
            parsed = json.loads(json_prompt_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f'json_prompt must be a JSON object, e.g. \'{{"high_level_description": "..."}}\': {exc}') from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"json_prompt must be a JSON object, got {type(parsed).__name__}.")
        # The Web UI shows captions pretty-printed; Ideogram 4 reads the single-line form.
        prompt = compact_caption(parsed)
        negative_prompt = None
        prompts_data = {"prompt": [(prompt, None)]}
        args.json_prompt_enabled = True
        enhance_by_set = None
    else:
        _prompt_source, prompt, negative_prompt, prompts_data, enhance_by_set, _scene_by_set = _resolve_prompt_submission_with_enhance(form)
        enhance_by_set = image_enhance_entries(enhance_by_set, caption=optional_text(form, "enhance_format") == "json")
    if _is_idea_submit(form):
        _apply_idea_submission(args, form, mode="image")
    else:
        _apply_enhance_submission(args, form, mode="image", json_caption=args.json_prompt_enabled)
    args.prompt_input = optional_text(form, "prompt_input")
    args.enhance_record = _enhance_record_from_form(form, mode="image", app_config=app_config)
    first_sigma = _optional_float(form, "first_sigma")
    if first_sigma is not None and not (0.0 < first_sigma <= 2.0):
        raise ValueError(f"first_sigma must be in (0.0, 2.0], got {first_sigma}.")
    args.first_sigma = first_sigma
    if (args.json_prompt_enabled or args.enhance_format == "json") and not defaults.get("supports_json_prompt", False):
        raise ValueError("This model does not support structured JSON captions.")
    if args.first_sigma is not None and not defaults.get("supports_first_sigma", False):
        raise ValueError("This model does not support the first-step sigma control.")
    # Capture explicit-intent flags on args BEFORE the resolved defaults overwrite
    # args.steps/args.guidance, so run_batch's authoritative request rebuild sees them
    # via getattr(args, ...) (mirrors image_cli.py's args.steps_explicit assignment).
    # The form always sends both, so only a value that differs from the model's default counts as chosen.
    model_defaults = resolve_defaults(model_info, app_config, {}, get_backend_name())
    args.steps_explicit = args.steps is not None and args.steps != model_defaults["steps"]
    args.guidance_explicit = args.guidance is not None and args.guidance != model_defaults["guidance"]
    args.steps = defaults["steps"]
    args.guidance = defaults["guidance"]
    # A model with its own sampler ignores a scheduler carried over from another model, as with negative prompts.
    args.scheduler = defaults["scheduler"] if defaults.get("supports_scheduler", True) else None
    validate_scheduler(args.scheduler)
    if args.upscale and args.upscale_steps is None:
        args.upscale_steps = resolve_upscale_steps(defaults, args.steps)
    if args.upscale_sharpen is None:
        args.upscale_sharpen = defaults.get("upscale_sharpen", True)

    if not defaults.get("supports_negative_prompt", False):
        negative_prompt = None
        prompts_data = _replace_prompt_negatives(prompts_data, negative_prompt=None)

    args.lora_paths, args.lora_weights = _resolve_loras(form, require_file=True)
    dims = app_config["sizes"][args.ratio][args.size]
    eff_width = args.width or dims["width"]
    eff_height = args.height or dims["height"]
    _validate_model_capabilities(args, defaults, eff_width, eff_height)

    request = ImageGenerationRequest(
        backend=None,
        model=None,
        prompt=prompt,
        model_name=model_name,
        model_family=model_info.family,
        supports_negative_prompt=defaults.get("supports_negative_prompt", False),
        lora_paths=args.lora_paths,
        lora_weights=args.lora_weights,
        negative_prompt=negative_prompt,
        ratio=args.ratio,
        size=args.size,
        width=eff_width,
        height=eff_height,
        seed=args.seed or 0,
        steps=args.steps,
        guidance=args.guidance,
        scheduler=args.scheduler,
        steps_explicit=args.steps_explicit,
        guidance_explicit=args.guidance_explicit,
        first_sigma=args.first_sigma,
        json_prompt=args.json_prompt_enabled,
        upscale_factor=args.upscale,
        upscale_denoise=args.upscale_denoise,
        upscale_steps=args.upscale_steps,
        upscale_guidance=args.upscale_guidance,
        upscale_sharpen=args.upscale_sharpen,
        upscale_save_pre=args.upscale_save_pre,
        image_path=args.image_path,
        reference_paths=tuple(args.reference_paths),
        max_reference_images=int(defaults.get("max_reference_images", 0)),
        image_strength=args.image_strength,
        sharpen=args.sharpen is not False,
        sharpen_amount_override=args.sharpen if isinstance(args.sharpen, float) else None,
        contrast=args.contrast is not False,
        contrast_amount=args.contrast if isinstance(args.contrast, float) else app_config.get("contrast", {}).get("default_amount", 1.0),
        saturation=args.saturation is not False,
        saturation_amount=args.saturation if isinstance(args.saturation, float) else app_config.get("saturation", {}).get("default_amount", 1.0),
        transparent=args.transparent,
        output_dir=args.output,
    )
    context = _public_job_context(
        form,
        job_type="Image to Image" if args.image_path else "Text to Image",
        workflow="img2img" if args.image_path else "txt2img",
        model=model_name,
        model_label=model_display_name(model_name),
        prompt=prompt,
        runs=args.runs,
        # A custom size has no ratio or size preset of its own; the ratio fields hold the form's defaults.
        meta=f"{eff_width}x{eff_height} · {args.steps} steps" if args.width else f"{args.ratio} · {args.size} · {args.steps} steps",
        width=eff_width,
        height=eff_height,
        output_dir=output_dir,
        save_dir=save_dir,
        uploads={"image_path": args.image_path, "reference_path": args.reference_paths},
        inputs=[*_path_inputs(form, "source", "image_path", args.image_path), *_reference_inputs(form, args.reference_paths)],
    )
    return ParsedJob(
        request=request,
        prompts_data=prompts_data,
        config=app_config,
        args=args,
        model_ref=resolved_model,
        enhance_by_set=enhance_by_set,
        scene_by_set=None,
        context=context,
        supported_controls=generation_supported_controls(review=image_review_enabled(args)),
    )


def _parse_edit_job(form: Any, web_config: WebUiConfig) -> ParsedJob:
    """Validate an Edit form (``workflow=edit``) and describe the job it asks for, without queueing it.

    The job works on the picture it is given, so the size, ratio, start image, references, upscale, post-processing,
    cut-out and enhancement fields do not apply and are ignored. In a download plan the uploads are stand-ins: the
    picture is not read, so the checks that need its content wait for the submit, and the mask is not decoded.

    Raises:
        ValueError: If the form is invalid or the edit cannot run (the refusals of ``check_edit_inputs``).
    """
    app_config = web_config.app_config
    model_name = text_or_default(form, "model", web_config.default_models.image)
    if not model_name:
        raise ValueError("An image model is required.")
    output_dir = _resolve_output_dir(web_config.output_dir)
    project_save_dir = _project_save_dir(form, output_dir)
    source_path = _resolve_reference_image(form, output_dir, path_key=EDIT_SOURCE_FIELD, keep_name=True)
    if source_path is None:
        raise ValueError("Pick the picture to edit.")
    planned_source = isinstance(form.get(_upload_field(EDIT_SOURCE_FIELD)), PlannedUpload)
    size, cutout = (None, False) if planned_source else read_edit_source(source_path)
    extend_side, extend_amount = optional_text(form, "edit_extend_side"), optional_text(form, "edit_extend_amount")
    extend = None if extend_side is None and extend_amount is None else parse_extend((extend_side or "", extend_amount or ""))
    mask_upload = form.get(EDIT_MASK_FIELD)
    has_mask = _is_uploaded_file(mask_upload)
    # An edit lands beside its source when that is an asset in the output folder; a staged or outside source uses the picked project.
    save_dir = output_source_folder(output_dir, source_path) or project_save_dir
    runs, seed, quantize, steps = _optional_int(form, "runs") or 1, _optional_int(form, "seed"), _optional_int(form, "quantize"), _optional_int(form, "steps")
    if runs < 1:
        raise ValueError("Runs must be at least 1.")
    if quantize is not None and quantize not in web_config.quantize_options:
        raise ValueError(f"Quantize must be one of {list(web_config.quantize_options)}.")
    if steps is not None and steps < 1:
        raise ValueError("Steps must be at least 1.")

    resolved_model = resolve_model_path(model_name, aliases=alias_map(app_config), platform_key=sys.platform)
    model_info = declared_image_model(model_name) or detect_image_model(resolved_model)
    defaults = resolve_defaults(model_info, app_config, {}, get_backend_name())
    steps_explicit = steps is not None and steps != defaults["steps"]
    if steps is not None:
        defaults["steps"] = steps
    check_edit_inputs(has_mask, extend, cutout, bool(defaults.get("supports_mask_edit", False)))
    if quantize is not None and not defaults.get("supports_quantize", True):
        raise ValueError("This model does not support quantization.")

    prompt = _required_text(form, "prompt")
    scheduler = defaults["scheduler"] if defaults.get("supports_scheduler", True) else None
    validate_scheduler(scheduler)
    lora_paths, lora_weights = _resolve_loras(form, require_file=True)

    width, height = size or (None, None)
    # What the job saves: Extend adds its side, and a whole-picture edit is the model's own size.
    out_width, out_height = edit_output_size(width, height, extend=extend) if width is not None else (None, None)
    request = ImageGenerationRequest(
        backend=None,
        model=None,
        prompt=prompt,
        model_name=model_name,
        model_family=model_info.family,
        supports_negative_prompt=False,
        lora_paths=lora_paths,
        lora_weights=lora_weights,
        seed=seed or 0,
        steps=defaults["steps"],
        guidance=defaults["guidance"],
        scheduler=scheduler,
        steps_explicit=steps_explicit,
        sharpen=False,
        contrast=False,
        saturation=False,
        output_dir=save_dir,
        **({"width": width, "height": height} if width is not None and height is not None else {}),
    )
    context = _public_job_context(
        form,
        job_type="Edit",
        workflow=EDIT_WORKFLOW,
        model=model_name,
        model_label=model_display_name(model_name),
        prompt=prompt,
        runs=runs,
        meta=f"{out_width}x{out_height} · {defaults['steps']} steps" if out_width is not None else f"{defaults['steps']} steps",
        width=out_width,
        height=out_height,
        output_dir=output_dir,
        save_dir=save_dir,
        uploads={EDIT_SOURCE_FIELD: source_path},
        inputs=_path_inputs(form, "source", EDIT_SOURCE_FIELD, source_path),
    )
    # The runner reads these fields of an edit's arguments; enhancement stays off, since the prompt the backend encoded before the run must be the prompt the edit sends.
    args = argparse.Namespace(
        runs=runs,
        seed=seed,
        output=save_dir,
        model=model_name,
        quantize=quantize,
        steps=defaults["steps"],
        guidance=defaults["guidance"],
        scheduler=scheduler,
        steps_explicit=steps_explicit,
        lora_paths=lora_paths,
        lora_weights=lora_weights,
        no_enhance=True,
        upscale=None,
        upscale_guidance=None,
        upscale_sharpen=False,
        image_path=None,
        image_strength=0.5,
        sharpen=False,
        contrast=False,
        saturation=False,
        edit_source=source_path,
        edit_size=size,
        edit_paint=read_job_paint(mask_upload, size) if has_mask else None,
        edit_extend=extend,
    )
    return ParsedJob(
        request=request,
        prompts_data={"web": [(prompt, None)]},
        config=app_config,
        args=args,
        model_ref=resolved_model,
        enhance_by_set=None,
        scene_by_set=None,
        context=context,
        supported_controls=generation_supported_controls(review=False),
    )


def _submit_video_job(form: Any, web_config: WebUiConfig) -> dict[str, Any]:
    """Parse a video generate form (Extend included) and queue its job."""
    parsed = _parse_video_job(form, web_config)
    parts = _job_parts(parsed.request, parsed.config, model_ref=parsed.model_ref, args=parsed.args, enhance_by_set=parsed.enhance_by_set)
    job_id = web_runner.submit_video_request_job(
        request=parsed.request,
        prompts_data=parsed.prompts_data,
        config=parsed.config,
        args=parsed.args,
        model_ref=parsed.model_ref,
        enhance_by_set=parsed.enhance_by_set,
        scene_by_set=parsed.scene_by_set,
        planned_targets=planned_targets(parts),
        model_part=job_model_part(parts),
        admission_check=_reject_while_busy,
        context=parsed.context,
        supported_controls=parsed.supported_controls,
    )
    return {"job_id": job_id, "context": parsed.context, "supported_controls": parsed.supported_controls}


def _parse_video_job(form: Any, web_config: WebUiConfig) -> ParsedJob:
    """Validate a video generate form (Extend included) and describe the job it asks for, without queueing it.

    In a download plan an uploaded audio track is a stand-in and is not read; a typed path is.

    Raises:
        ValueError: If the form is invalid.
        HTTPException: With status 400 when the prompts come from a file and next parts are also given.
    """
    app_config = web_config.app_config
    workflow = _workflow_from_form(optional_text(form, "workflow"), fallback="txt2vid")
    _refuse_idea_conflicts(form, workflow=workflow)
    extend = workflow == "extend"
    if extend and not supports_video_extend():
        raise ValueError(EXTEND_UNAVAILABLE_MESSAGE)
    model_name = video_model_name(form, web_config)

    # An extension takes its size, frame rate and length from the source clip, so the size and start-image fields are ignored; its references are not.
    ratio, size = (None, None) if extend else video_ratio_and_size(form, web_config)
    output_dir = _resolve_output_dir(web_config.output_dir)
    save_dir = _project_save_dir(form, output_dir)
    image_path = None if extend else _resolve_reference_image(form, output_dir)
    end_image_path = None if extend else _resolve_reference_image(form, output_dir, path_key="end_image_path")
    reference_paths = _resolve_reference_images(form, output_dir)
    # The source is checked again here: the file may have changed since the Workspace inspected it.
    source = load_source_video(optional_text(form, "source_video"), key="source_video") if extend else None
    if source is not None:
        # An extension lands beside its source when that is an asset in the output folder; a staged or outside source uses the picked project.
        save_dir = output_source_folder(output_dir, str(source.path)) or save_dir
    # Only checked here; the cut itself is made when the job runs, so the plan route stays free of files.
    extend_from = _optional_float(form, "extend_from") if source is not None else None
    extend_cut = extend_cut_point(source, extend_from) if source is not None and extend_from is not None else None
    audio_track_path = _resolve_audio_track_file(form, output_dir)
    audio_track = _audio_track_from_form(form, audio_track_path)
    # A track is the clip's sound, so it overrides the Audio switch.
    audio_enabled = (_checkbox(form, "audio", default=True) and supports_video_audio()) or audio_track is not None
    scene = optional_text(form, "scene")
    if source is not None and "scene" not in form:
        scene = source.scene
    prompt_source, prompt, _negative_prompt, prompts_data, enhance_by_set, scene_by_set = _resolve_prompt_submission_with_enhance(form, allow_empty_prompt=scene is not None or extend)
    if prompt_source == "file" and clean_part_lines(str(value) for value in _form_values(form, "next_part")):
        raise HTTPException(status_code=400, detail=_PROMPT_FILE_NEXT_PART_MESSAGE)
    upscale = _optional_int(form, "upscale")
    args = argparse.Namespace(
        model=model_name,
        prompt=prompt,
        scene=scene,
        scene_input=optional_text(form, "scene_input"),
        prompt_input=optional_text(form, "prompt_input"),
        prompts_file=None,
        image_path=image_path,
        end_image_path=end_image_path,
        reference_paths=reference_paths,
        ratio=ratio,
        size=size,
        width=None if extend else _optional_int(form, "width"),
        height=None if extend else _optional_int(form, "height"),
        frames=None if extend else _optional_int(form, "frames"),
        num_frames=None,
        steps=_optional_int(form, "steps"),
        seed=_optional_int(form, "seed"),
        runs=_optional_int(form, "runs") or 1,
        low_memory=_checkbox(form, "low_memory", default=True),
        output=save_dir,
        format="mp4",
        lora=None,
        lora_paths=[],
        lora_weights=[],
        upscale=upscale,
        upscale_steps=None,
        no_audio=not audio_enabled,
        audio=audio_enabled,
        review=_checkbox(form, "review"),
        next_parts=clean_part_lines(str(value) for value in _form_values(form, "next_part")),
        next_parts_input=clean_part_lines(str(value) for value in _form_values(form, "next_part_input")),
        longest_part=_optional_float(form, "longest_part"),
    )
    if _is_idea_submit(form):
        _apply_idea_submission(args, form, mode="video")
    else:
        _apply_enhance_submission(args, form, mode="video", json_caption=False)
    args.enhance_record = _enhance_record_from_form(form, mode="video", app_config=app_config)
    if _WORKFLOW_DEFINITIONS[workflow]["requires_reference_image"] and image_path is None:
        raise ValueError("Image to video requires a first frame.")
    if end_image_path is not None and image_path is None:
        raise ValueError("A last frame needs a first frame.")
    _validate_video_args(args)

    resolved_model, model_info = resolve_video_model(app_config, model_name)
    if image_path and not model_info.supports_i2v:
        raise ValueError(f"Model '{model_name}' does not support image-to-video.")
    refusal = unsupported_video_request(
        app_config,
        model_info.family,
        image=image_path is not None,
        extend=extend,
        end_image=end_image_path is not None,
        upscale=bool(args.upscale),
        audio_track=audio_track is not None,
        references=len(reference_paths),
    )
    if refusal is not None:
        raise ValueError(refusal)
    if audio_track is not None and not isinstance(form.get(_upload_field("audio_track_path")), PlannedUpload):
        # An unreadable track is refused here, before the model loads; a short track, or a Start at past its end, is allowed (silence fills the rest).
        require_readable_track(audio_track)
    args.audio_track = audio_track
    args.extend_cut = extend_cut

    args.lora_paths, args.lora_weights = _resolve_loras(form, require_file=False)
    if source is not None:
        # The window keeps the source's size and frame rate; no resolution or frame alignment applies.
        args.steps = clip_defaults(app_config, model_info, steps=args.steps)["steps"]
        family = video_family(app_config, model_info.family)
        require_extend_family(source, family, upscale=bool(args.upscale))
        extend_frames = requested_extend_frames(_optional_int(form, "extend_frames"), _optional_float(form, "extend_seconds"), source.fps, step=extend_step(family))
        apply_extend_args(args, source, extend_frames, family)
    else:
        clip = resolve_video_clip(app_config, model_info, ratio=args.ratio, size=args.size, steps=args.steps, width=args.width, height=args.height, frames=args.frames, upscale=bool(args.upscale))
        args.steps, args.width, args.height, args.num_frames = clip.steps, clip.width, clip.height, clip.num_frames
        args.fps = model_info.default_fps
    _normalize_video_steps(args, app_config, model_info)
    if _checkbox(form, "auto_chain"):
        auto_chain(args, app_config, model_info.family, model_name, resolved_model, memory_budget())

    request = VideoGenerationRequest(
        backend=None,
        model=None,
        prompt=prompt,
        model_name=model_name,
        model_family=model_info.family,
        lora_paths=args.lora_paths,
        lora_weights=args.lora_weights,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        seed=args.seed or 0,
        steps=args.steps,
        image_path=image_path,
        end_image_path=end_image_path,
        reference_paths=tuple(reference_paths),
        upscale=args.upscale,
        upscale_steps=args.upscale_steps,
        no_audio=args.no_audio,
        audio_track=audio_track,
        output_dir=args.output,
        output_format=args.format,
    )
    try:
        require_ffmpeg()
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc

    chained = bool(getattr(args, "video_parts", None))
    if source is not None:
        job_type, meta = "Extend video", f"{args.width}x{args.height} · +{args.extend_frames} frames · {args.steps} steps"
    else:
        # A chain's whole length is the job's; num_frames is only part 1's.
        total_frames = sum(part.frames for part in args.video_parts) if chained else args.num_frames
        job_type, meta = "Image to Video" if image_path else "Text to Video", f"{args.width}x{args.height} · {total_frames} frames · {args.steps} steps"
    if chained:
        meta = f"{meta} · {len(args.video_parts)} parts"
    context = _public_job_context(
        form,
        job_type=job_type,
        workflow="extend" if source is not None else ("img2vid" if image_path else "txt2vid"),
        model=model_name,
        model_label=model_display_name(model_name),
        prompt=prompt or scene or "",
        runs=args.runs,
        meta=meta,
        width=args.width,
        height=args.height,
        output_dir=output_dir,
        save_dir=save_dir,
        uploads={"image_path": image_path, "end_image_path": end_image_path, "reference_path": reference_paths, "audio_track_path": audio_track.path if audio_track is not None else None},
        inputs=[
            *_path_inputs(form, "start", "image_path", image_path),
            *_path_inputs(form, "end", "end_image_path", end_image_path),
            *_reference_inputs(form, reference_paths),
            # The next clip continues from the source's last frame.
            *([job_input("source", source.path, "video")] if source is not None else []),
        ],
    )
    return ParsedJob(
        request=request,
        prompts_data=prompts_data,
        config=app_config,
        args=args,
        model_ref=resolved_model,
        enhance_by_set=enhance_by_set,
        scene_by_set=scene_by_set,
        context=context,
        supported_controls=generation_supported_controls(review=bool(args.review)),
    )


def _submit_audio_job(form: Any, web_config: WebUiConfig) -> dict[str, Any]:
    """Parse an audio generate form and queue its job."""
    parsed = _parse_audio_job(form, web_config)
    job_id = web_runner.submit_audio_request_job(
        request=parsed.request,
        preset=parsed.preset,
        config=parsed.config,
        runs=parsed.runs,
        seed=parsed.seed,
        output_dir=parsed.output_dir,
        planned_targets=planned_targets((audio_model_part(parsed.preset, voice=parsed.request.voice is not None),)),
        admission_check=_reject_while_busy,
        context=parsed.context,
        supported_controls=parsed.supported_controls,
    )
    return {"job_id": job_id, "context": parsed.context, "supported_controls": parsed.supported_controls}


def _parse_audio_job(form: Any, web_config: WebUiConfig, *, planning: bool = False) -> ParsedAudioJob:
    """Validate an audio generate form (music, speech or sound) and describe the job it asks for, without queueing it.

    With *planning* (the download plan) the voice recording is never read: not for the speaker's consent, not for its length.
    The submit checks both.

    The fields are the ones Copy CLI reads (``workflow``, ``model``, ``prompt``, ``lyrics``, ``seconds``, ``tempo``, ``key``, ``voice_path`` or the
    ``voice_file`` upload, ``voice_text``, ``voice_consent``, ``saved_voice`` (the slug of a saved voice, which replaces the recording fields, the speaker and the delivery), ``speaker``, the delivery fields ``emotion``, ``manner``, ``pace``, ``pitch`` and
    ``expressiveness``, ``sound_type``, ``seed`` and ``runs``) and the request is the one ``ziv audio`` builds.

    The job's workflow is the form's ``workflow`` (the kind of the take; the model's first kind when the form names none).

    Raises:
        ValueError: If the form is invalid: no runnable model, a seed no model takes, a blank prompt, a length or tempo out of range,
            an unknown key, delivery value or sound type, a voice without its transcript or consent, a built-in voice the model lacks, or speech over the model's limits.
    """
    # Before anything reads a recording: a missing ffmpeg must not surface as a failed probe or a false consent refusal.
    try:
        require_ffmpeg()
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    app_config = web_config.app_config
    preset = find_audio_model(app_config, optional_text(form, "model"))
    workflow = optional_text(form, "workflow") or preset.default_kind
    runs = _optional_int(form, "runs") or 1
    if runs < 1:
        raise ValueError("Runs must be at least 1.")
    seed = _optional_int(form, "seed")
    check_seed(seed)
    output_dir = _resolve_output_dir(web_config.output_dir)
    save_dir = _project_save_dir(form, output_dir)
    follows_voice = preset.follows_voice(workflow)
    saved_voice = _resolve_saved_voice(form) if follows_voice else None
    fields = AudioFields(
        prompt=_untrimmed_text(form, "prompt"),
        lyrics=_untrimmed_text(form, "lyrics"),
        seconds=_optional_float(form, "seconds"),
        voice_path=None if saved_voice is not None or not follows_voice else _resolve_voice_file(form, output_dir),
        saved_voice=saved_voice,
        voice_text=optional_text(form, "voice_text"),
        voice_consent=_checkbox(form, "voice_consent"),
        speaker=optional_text(form, "speaker"),
        tempo=optional_text(form, "tempo"),
        key=optional_text(form, "key"),
        emotion=optional_text(form, "emotion"),
        manner=optional_text(form, "manner"),
        pace=optional_text(form, "pace"),
        pitch=optional_text(form, "pitch"),
        expressiveness=optional_text(form, "expressiveness"),
        sound_type=optional_text(form, "sound_type"),
        prompt_input=_untrimmed_text(form, "prompt_input"),
        enhance_record=_enhance_record_from_form(form, mode="audio", app_config=app_config),
        voice_unread=planning,
    )
    request = audio_request_from_fields(preset, workflow, fields)
    context = _public_job_context(
        form,
        job_type=workflow.capitalize(),
        workflow=workflow,
        model=preset.id,
        model_label=preset.label,
        prompt=request.prompt,
        runs=runs,
        meta=_audio_job_meta(request),
        width=None,
        height=None,
        output_dir=output_dir,
        save_dir=save_dir,
        uploads={"voice_path": request.voice.path if request.voice is not None else None},
    )
    context["media_type"] = "audio"
    # The tick is never saved: the job's recorded settings (job log, Load settings, Retry) come back with it off.
    context["settings"].pop("voice_consent", None)
    return ParsedAudioJob(
        request=request,
        preset=preset,
        config=app_config,
        runs=runs,
        seed=seed,
        output_dir=save_dir,
        context=context,
        supported_controls=generation_supported_controls(review=False),
    )


def _audio_job_meta(request: AudioGenerationRequest) -> str:
    """Return the one-line summary a queued audio job shows beside its model: the length of a sound, or the size of the text and whether it follows a voice."""
    parts = []
    if request.seconds is not None:
        parts.append(f"{request.seconds:g} s")
    if request.kind == "speech":
        parts.append(f"{len(request.prompt)} characters")
        if request.voice is not None:
            parts.append("voice")
    return " · ".join(parts)


def _untrimmed_text(form: Any, key: str) -> str:
    """Return a text field exactly as submitted (the text of a take keeps its spaces), or an empty string when it is missing."""
    value = form.get(key)
    return "" if value is None else str(value)


def _resolve_saved_voice(form: Any) -> VoiceRef | None:
    """Return the reference of the saved voice an audio form names (``saved_voice``, a slug), or ``None`` when it names none.

    Raises:
        ValueError: When no saved voice has that slug.
    """
    slug = optional_text(form, "saved_voice")
    if slug is None:
        return None
    try:
        return voice_by_slug(slug).voice_ref()
    except FileNotFoundError as exc:
        raise ValueError(f'No saved voice "{slug}". Choose another voice.') from exc


def _resolve_voice_file(form: Any, output_dir: str) -> str | None:
    """Return the voice recording an audio form carries: an upload (saved under the output folder) wins over a typed path, ``None`` for neither.

    Raises:
        ValueError: When an upload is not a WAV, MP3, M4A, FLAC or OGG file, or a typed path is a URL or not an existing file.
    """
    uploaded_file = form.get(_upload_field("voice_path"))
    if _is_uploaded_file(uploaded_file):
        return _save_upload(uploaded_file, output_dir, audio=True, label="Voice recording")
    path = optional_text(form, "voice_path")
    return None if path is None else _host_local_file(path, "voice_path", resolve=False)


def _resolve_prompt_submission_with_enhance(
    form: Any,
    *,
    allow_empty_prompt: bool = False,
) -> tuple[
    str,
    str,
    str | None,
    dict[str, list[tuple[str, str | None]]],
    dict[str, list[EnhanceSettings | None]] | None,
    dict[str, list[str | None]] | None,
]:
    """Resolve a prompt submission plus prompt-file ``enhance:`` settings and ``scene:`` texts (``None`` for inline prompts).

    Args:
        form: The submitted form.
        allow_empty_prompt: Accept a blank inline prompt (a video job whose scene carries the text).
    """
    prompt_source = text_or_default(form, "prompt_source", DEFAULT_PROMPT_SOURCE)
    if prompt_source not in PROMPT_SOURCE_VALUES:
        raise ValueError(f"Unknown prompt source '{prompt_source}'.")
    if prompt_source == "file":
        option_ids = _form_values(form, "prompt_option_id")
        _normalized_path, options = resolve_prompt_file_options(
            _required_text(form, "prompts_file"),
            [str(option_id).strip() for option_id in option_ids if option_id and str(option_id).strip()],
            accepted_extensions=_PROMPT_FILE_EXTENSIONS,
        )
        prompts_data: dict[str, list[tuple[str, str | None]]] = {}
        for option in options:
            prompts_data.setdefault(option.set_name, []).append((option.prompt, option.negative_prompt))
        first = options[0]
        return prompt_source, first.prompt, first.negative_prompt, prompts_data, group_enhance_by_set(options), group_scene_by_set(options)

    prompt = (optional_text(form, "prompt") or "") if allow_empty_prompt else _required_text(form, "prompt")
    negative_prompt = optional_text(form, "negative_prompt")
    return prompt_source, prompt, negative_prompt, {"web": [(prompt, negative_prompt)]}, None, None


def _apply_enhance_submission(args: argparse.Namespace, form: Any, *, mode: str, json_caption: bool) -> None:
    """Set ``args.enhance`` from the auto-enhance toggle (job-wide settings) or ``None``, plus the job's enhancer
    (``enhance_model``: fast or smart) and, for images, what it writes (``enhance_format``: text or json); never for JSON captions.
    """
    args.no_enhance = False
    args.enhance = None
    args.enhance_model = None if json_caption else _form_choice(form, "enhance_model", ENHANCER_TIERS)
    args.enhance_format = None if json_caption or mode != "image" else _form_choice(form, "enhance_format", ENHANCE_FORMATS)
    if json_caption or not _checkbox(form, "enhance_auto"):
        return
    data = _enhance_settings_data(form)
    settings = settings_from_mapping(data, mode=mode, motion_in_image="warn")
    validate_settings(settings, mode=mode)
    args.enhance = settings


def _enhance_settings_data(form: Any) -> Any:
    """Return the decoded ``enhance_settings`` field (an empty mapping when absent)."""
    raw = optional_text(form, "enhance_settings")
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        raise ValueError(f"enhance_settings must be a JSON object: {exc}") from exc


def _is_idea_submit(form: Any) -> bool:
    """Return whether the form asks for a prompt written from an idea."""
    return optional_text(form, "prompt_source") == IDEA_SOURCE


_PROMPT_FILE_NEXT_PART_MESSAGE = "Later parts can't be typed with a prompt file; Enhance writes the later parts of each prompt."


def _refuse_idea_conflicts(form: Any, *, workflow: str) -> None:
    """Refuse an Idea submit (``prompt_source=idea``) that cannot be written from an idea; any other submit passes.

    Raises:
        ValueError: For a workflow without the Idea control, a blank idea, a scene, a later part, a JSON caption, auto-enhance or a JSON caption format.
    """
    if not _is_idea_submit(form):
        return
    if IDEA_CONTROL not in _WORKFLOW_DEFINITIONS[workflow]["visible_controls"]:
        raise ValueError(f"Idea isn't available for {workflow}.")
    if not (optional_text(form, "prompt") or "").strip():
        raise ValueError("Write an idea first.")
    for field, given in (
        ("scene", optional_text(form, "scene") is not None),
        ("next_part", bool(clean_part_lines(str(value) for value in _form_values(form, "next_part")))),
        ("json_prompt", optional_text(form, "json_prompt") is not None),
        ("enhance_auto", _checkbox(form, "enhance_auto")),
        ("enhance_format=json", optional_text(form, "enhance_format") == "json"),
    ):
        if given:
            raise ValueError(f"{field} can't be combined with an idea.")


def _apply_idea_submission(args: argparse.Namespace, form: Any, *, mode: str) -> None:
    """Set ``args.idea`` and the enhance settings (and the enhancer tier) an Idea submit is written with; the prompt is the idea.

    Raises:
        ValueError: For ``parts`` in the settings or invalid ``enhance_settings``.
    """
    data = _enhance_settings_data(form)
    if isinstance(data, dict) and data.get("parts") is not None:
        raise ValueError("Rewrite doesn't apply to an idea.")
    settings = settings_from_mapping(data, mode=mode, motion_in_image="warn")
    validate_settings(settings, mode=mode)
    args.idea = True
    args.no_enhance = False
    args.enhance = settings
    args.enhance_model = _form_choice(form, "enhance_model", ENHANCER_TIERS)
    args.enhance_format = None


def _enhance_record_from_form(form: Any, *, mode: str, app_config: dict[str, Any]) -> dict[str, Any] | None:
    """Return the ``enhance_record`` sent with Enhanced text (how the Web UI rewrite was made), validated; None when absent.

    The tier is worked out from the model, not taken from the browser. The record only describes how the text was made,
    so an invalid one (e.g. naming an option that has since been removed) is dropped with a warning instead of failing the job.
    """
    raw = optional_text(form, "enhance_record")
    if raw is None:
        return None
    try:
        return parse_enhance_record(json.loads(raw), mode=mode, config=app_config, platform_key=sys.platform)
    except ValueError as exc:  # json.JSONDecodeError is a ValueError
        warnings.warn(f"Ignoring the enhance record sent with the prompt: {exc}", stacklevel=2)
        return None


def _form_choice(form: Any, key: str, allowed: tuple[str, ...]) -> str | None:
    """Return the form's *key* when it is one of *allowed*, ``None`` when absent."""
    value = optional_text(form, key)
    if value is not None and value not in allowed:
        raise ValueError(f"{key} must be one of: {', '.join(allowed)}.")
    return value


def _replace_prompt_negatives(
    prompts_data: dict[str, list[tuple[str, str | None]]],
    *,
    negative_prompt: str | None,
) -> dict[str, list[tuple[str, str | None]]]:
    return {set_name: [(prompt, negative_prompt) for prompt, _existing_negative in entries] for set_name, entries in prompts_data.items()}


def _required_text(form: Any, key: str) -> str:
    value = optional_text(form, key)
    if not value:
        raise ValueError(f"Field '{key}' is required.")
    return value


def _optional_int(form: Any, key: str) -> int | None:
    value = optional_text(form, key)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as exc:
        raise ValueError(f"Field '{key}' must be an integer.") from exc


def _resolve_audio_track_file(form: Any, output_dir: str) -> str | None:
    """Return the audio file a video form carries: an upload (saved under the output folder) wins over a typed path, ``None`` for neither.

    Raises:
        ValueError: When an upload is not an audio file (WAV, MP3, M4A, FLAC or OGG) or a video file (MP4, MOV, M4V, MKV or WebM).
    """
    uploaded_file = form.get(_upload_field("audio_track_path"))
    if _is_uploaded_file(uploaded_file):
        return _save_upload(uploaded_file, output_dir, audio=True, audio_extensions=TRACK_MEDIA_EXTENSIONS)
    return optional_text(form, "audio_track_path")


def _audio_track_inspection(payload: Any) -> dict[str, Any]:
    """Build the ``POST /api/audio-track/inspect`` response ``{"seconds", "name"}`` for the host-local file ``payload["path"]`` names.

    The path is read as a typed ``audio_track_path`` is (a URL is refused, ``~`` is expanded), and the file must decode.

    Raises:
        ValueError: If ``path`` is not text, is a URL, or the file cannot be read as audio.
    """
    path = payload.get("path") if isinstance(payload, dict) else None
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be the path of an audio file.")
    track = _audio_track_from_form({}, path.strip())
    assert track is not None
    return {"seconds": probe_track_seconds(track.path), "name": Path(track.path).name}


def _audio_track_from_form(form: Any, path: str | None) -> AudioTrack | None:
    """Return the audio track a video form carries: the file *path* names and the form's ``audio_track_start``, or ``None`` without a path.

    The file is not checked here: submit refuses a track that cannot be read with "Can't read the audio track" before the model loads.

    Args:
        form: The submitted form.
        path: The track file from :func:`_resolve_audio_track_file`.

    Raises:
        ValueError: When the path is a URL, or the start is not a number of seconds that is 0 or more.
    """
    start = _optional_float(form, "audio_track_start")
    if path is None:
        return None
    if "://" in path:
        raise ValueError("Field 'audio_track_path' must be a host-local file path on the machine running the Web UI host.")
    if start is not None and (not math.isfinite(start) or start < 0):
        raise ValueError("Field 'audio_track_start' must be 0 or more seconds.")
    return AudioTrack(str(Path(path).expanduser()), start or 0.0)


def _optional_float(form: Any, key: str) -> float | None:
    value = optional_text(form, key)
    if value is None:
        return None
    try:
        return float(value)
    except ValueError as exc:
        raise ValueError(f"Field '{key}' must be a number.") from exc


def _checkbox(form: Any, key: str, *, default: bool = False) -> bool:
    if key not in form:
        return default
    normalized = [str(value).strip().lower() for value in _form_values(form, key)]
    return any(value not in {"", "0", "false", "off", "no"} for value in normalized)


def _optional_path(form: Any, key: str) -> str | None:
    value = optional_text(form, key)
    return None if value is None else _host_local_file(value, key)


def _host_local_file(value: str, key: str, *, resolve: bool = True) -> str:
    """Return the path of the existing file on the Web UI host that *value* names, resolved unless *resolve* is false (``~`` is expanded either way).

    Raises:
        ValueError: When *value* is a URL or not an existing file; *key* names the field in the message.
    """
    if "://" in value:
        raise ValueError(f"Field '{key}' must be a host-local file path on the machine running the Web UI host.")
    path = Path(value).expanduser()
    if not path.is_file():
        raise ValueError(f"Path '{path}' for '{key}' must be an existing host-local file.")
    return str(path.resolve() if resolve else path)


def _required_path(form: Any, key: str) -> str:
    """Return a validated path field or raise a field-specific error."""
    value = _optional_path(form, key)
    if value is None:
        raise ValueError(f"Field '{key}' is required.")
    return value


def _checkpoint_path(form: Any, key: str) -> str:
    """Return the checkpoint file the field *key* names, absolute but with symlinks kept (a Hugging Face cache file links to a blob named by its hash, and a sharded checkpoint is found through the links beside it).

    Raises:
        ValueError: As :func:`_required_path`.
    """
    _required_path(form, key)
    return str(Path(str(optional_text(form, key))).expanduser().absolute())


def _upload_field(path_key: str) -> str:
    """Return the form field that uploads the file a path field names (``image_path`` -> ``image_file``)."""
    return f"{path_key.removesuffix('_path')}_file"


def _resolve_reference_image(form: Any, output_dir: str, *, path_key: str = "image_path", keep_name: bool = False) -> str | None:
    """Return the reference image a form carries: an upload (saved under the output folder) wins over a typed path.

    Args:
        form: The submitted form.
        output_dir: The output folder uploads are saved under.
        path_key: The path field to read; its upload field is derived from it (``end_image_path`` -> ``end_image_file``).
        keep_name: Whether an upload keeps its own name when saved (see :func:`_save_upload`).
    """
    uploaded_file = form.get(_upload_field(path_key))
    if _is_uploaded_file(uploaded_file):
        return _save_upload(uploaded_file, output_dir, keep_name=keep_name)
    return _optional_path(form, path_key)


def _resolve_reference_images(form: Any, output_dir: str) -> list[str]:
    """Return the references a form carries, in the order the repeated ``reference`` field lists them.

    Each ``reference`` value is either an uploaded file (saved under the output folder) or the text path of an image on
    the Web UI host, so one field keeps the Workspace's row order. Blank text values are skipped.

    Args:
        form: The submitted form.
        output_dir: The output folder uploads are saved under.

    Raises:
        ValueError: When a path is not an existing PNG, JPEG or WebP file on the host, or an upload is not a readable image.
    """
    paths = (_resolve_reference_row(value, output_dir) for value in _form_values(form, REFERENCE_FIELD))
    return [path for path in paths if path is not None]


def _resolve_reference_row(value: Any, output_dir: str) -> str | None:
    """Return the path of one ``reference`` value (an upload saved under the output folder, or a host path), or None for a blank text value.

    Raises:
        ValueError: As :func:`_resolve_reference_images`.
    """
    if _is_uploaded_file(value):
        return _save_upload(value, output_dir)
    if isinstance(value, str) and value.strip():
        path = _host_local_file(value.strip(), REFERENCE_FIELD)
        check_reference_files([path])
        return path
    return None


def _form_values(form: Any, key: str) -> list[Any]:
    """Return every value a form carries under *key*, in order; ``[]`` when it carries none.

    A multi-valued form (``getlist``) lists each repeat; a plain mapping yields its one value, or its items if that is a list.
    """
    if hasattr(form, "getlist"):
        return list(form.getlist(key))
    value = form.get(key)
    if value is None:
        return []
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _is_uploaded_file(value: Any) -> bool:
    """Return whether *value* is a file part with a name: an upload, or the stand-in a download plan has for one."""
    return bool(getattr(value, "filename", None))


def _save_upload(
    uploaded_file: Any,
    output_dir: str,
    *,
    audio: bool = False,
    label: str = "Audio track",
    keep_name: bool = False,
    audio_extensions: tuple[str, ...] = AUDIO_TRACK_EXTENSIONS,
) -> str:
    """Save an uploaded image (or, with *audio*, an audio file) under ``.web_uploads``, keyed by the hash of its content so the same file is saved once.

    An image is saved as ``<hash>.<ext>``. An audio track, and an image with *keep_name* (the picture to edit, whose result is
    named after it), keeps its own name: ``<hash>/<name>``, with the name cleaned of anything but letters, digits, spaces and ``._-()``.

    An image is opened with PIL to check it; an audio file (or a video whose sound is the track) is only checked by its
    extension, since a track that cannot be read fails the job that uses it.

    Args:
        uploaded_file: The uploaded file.
        output_dir: The output folder uploads are saved under.
        audio: Whether the file is an audio file (a video's track or a speech voice) rather than an image.
        label: What an audio file is called in the error message.
        audio_extensions: The extensions an audio file may have; a video's track also takes a video file.
        keep_name: Whether an image keeps its own name; an audio file always does.

    Returns:
        The path of the saved file; a file already there (same content, same name) is left as it is.

    Raises:
        ValueError: When the extension is not one of the kind's, or an image's bytes are not readable.
    """
    suffix = Path(Path(str(uploaded_file.filename)).name).suffix.lower() or ("" if audio else ".png")
    if audio:
        if suffix not in audio_extensions:
            kinds = "a WAV, MP3, M4A, FLAC, or OGG file" if audio_extensions == AUDIO_TRACK_EXTENSIONS else "an audio file (WAV, MP3, M4A, FLAC, or OGG) or a video file (MP4, MOV, M4V, MKV, or WebM)"
            raise ValueError(f"{label} must be {kinds}.")
    elif suffix not in IMAGE_EXTENSIONS:
        raise ValueError("Image must be a PNG, JPEG, or WebP file.")
    if isinstance(uploaded_file, PlannedUpload):  # a plan reads nothing; the submit checks the content
        return planned_upload_path(uploaded_file, output_dir)
    uploaded_file.file.seek(0)
    data = uploaded_file.file.read()
    if not audio:
        try:
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise ValueError("Uploaded image is invalid or unreadable.") from exc
    digest = hashlib.sha256(data).hexdigest()
    path = Path(output_dir) / UPLOADS_FOLDER / (f"{digest}/{_upload_name(uploaded_file.filename, suffix, 'audio' if audio else 'image')}" if audio or keep_name else f"{digest}{suffix}")
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_bytes_atomic(path, data)
    return str(path)


def _upload_name(filename: Any, suffix: str, fallback: str) -> str:
    """Return the saved name of an upload: its own name with unsafe characters replaced and the extension in lower case; *fallback* when nothing is left."""
    stem = re.sub(r"[^\w ()\-.]", "_", Path(Path(str(filename)).name).stem).strip(" .")[:100]
    return f"{stem or fallback}{suffix}"


def _project_save_dir(form: Any, root: str) -> str:
    """Return the folder a job saves into: the form's ``project`` under *root*, or *root* itself when the field is blank or absent.

    Raises:
        ValueError: If the project is not one plain folder name.
    """
    return str(project_dir(Path(root), optional_text(form, PROJECT_FIELD)))


def _resolve_output_dir(value: str | None) -> str:
    if value is None:
        raise ValueError("An output directory is required.")
    return str(resolve_config_output_dir(value))


def _resolve_numeric_toggle(form: Any, enabled_key: str, amount_key: str, *, default_enabled: bool) -> bool | float:
    enabled = _checkbox(form, enabled_key, default=default_enabled)
    amount = _optional_float(form, amount_key)
    if not enabled:
        return False
    if amount is None:
        return True
    if amount < 0:
        raise ValueError(f"Field '{amount_key}' must be non-negative.")
    return amount


def _resolve_loras(form: Any, *, require_file: bool) -> tuple[list[str] | None, list[float] | None]:
    lora_value = optional_text(form, "lora")
    if lora_value is None:
        return None, None
    return resolve_lora_references(lora_value, require_file=require_file)


def _validate_model_capabilities(args: argparse.Namespace, defaults: dict[str, Any], eff_width: int, eff_height: int) -> None:
    """Reject requests that violate the resolved model's capability flags.

    Args:
        args: The resolved image-generation args Namespace.
        defaults: The per-model effective defaults from ``resolve_defaults``.
        eff_width: The effective width (custom or size-preset) to validate.
        eff_height: The effective height (custom or size-preset) to validate.

    Raises:
        ValueError: When the model does not support a requested start image,
            reference images beyond its cap, upscale or quantization, or when effective dimensions fall
            outside the model's ``dimension_min``/``dimension_max``/``dimension_step``.
    """
    if args.image_path is not None and not defaults.get("supports_img2img", True):
        raise ValueError("This model does not support start-image (img2img) steering.")
    check_reference_count(args.model, len(getattr(args, "reference_paths", None) or ()), int(defaults.get("max_reference_images", 0)))
    if args.upscale is not None and not defaults.get("supports_upscale", True):
        raise ValueError("This model does not support upscaling.")
    if getattr(args, "quantize", None) is not None and not defaults.get("supports_quantize", True):
        raise ValueError("This model does not support quantization.")
    dmin = int(defaults.get("dimension_min", 16))
    dmax = defaults.get("dimension_max", None)
    dstep = int(defaults.get("dimension_step", 16))
    for label, value in (("Width", eff_width), ("Height", eff_height)):
        if value < dmin or (dmax is not None and value > dmax) or value % dstep != 0:
            upper = dmax if dmax is not None else "∞"
            raise ValueError(f"{label} {value} must be between {dmin} and {upper} and a multiple of {dstep} for this model.")


def _validate_image_args(args: argparse.Namespace, *, quantize_options: tuple[int, ...] = (4, 8)) -> None:
    if args.runs < 1:
        raise ValueError("Runs must be at least 1.")
    if args.quantize is not None and args.quantize not in quantize_options:
        raise ValueError(f"Quantize must be one of {list(quantize_options)}.")
    if args.width is not None and args.width <= 0:
        raise ValueError("Width must be positive.")
    if args.height is not None and args.height <= 0:
        raise ValueError("Height must be positive.")
    if args.width is not None and args.width % 16 != 0:
        raise ValueError("Width must be a multiple of 16.")
    if args.height is not None and args.height % 16 != 0:
        raise ValueError("Height must be a multiple of 16.")
    if args.upscale is not None and args.upscale not in (2, 4):
        raise ValueError("Upscale must be 2 or 4.")
    if args.upscale_denoise is not None and not (0.0 <= args.upscale_denoise <= 1.0):
        raise ValueError("Upscale denoise must be between 0.0 and 1.0.")
    if args.steps is not None and args.steps < 1:
        raise ValueError("Steps must be at least 1.")
    if args.upscale_steps is not None and args.upscale_steps < 1:
        raise ValueError("Upscale steps must be at least 1.")
    if args.guidance is not None and args.guidance < 0:
        raise ValueError("Guidance must be non-negative.")
    if args.upscale_guidance is not None and args.upscale_guidance < 0:
        raise ValueError("Upscale guidance must be non-negative.")
    if isinstance(args.sharpen, float):
        validate_sharpen_amount(args.sharpen)
    if isinstance(args.contrast, float) and args.contrast < 0:
        raise ValueError("Contrast amount must be non-negative.")
    if isinstance(args.saturation, float) and args.saturation < 0:
        raise ValueError("Saturation amount must be non-negative.")
    if args.upscale is not None:

        def _round16(value: int) -> int:
            return ((value + 15) // 16) * 16

        for dim_name, dim_val in (("Width", args.width), ("Height", args.height)):
            if dim_val is None:
                continue
            base = dim_val // args.upscale
            final = _round16(base) * args.upscale
            if final != dim_val:
                raise ValueError(f"{dim_name} {dim_val} is not compatible with upscale {args.upscale}: base size {base} rounds to {_round16(base)}, giving final size {final} instead of {dim_val}.")
    if not (0.0 <= args.image_strength <= 1.0):
        raise ValueError("Image strength must be between 0.0 and 1.0.")


def _validate_video_args(args: argparse.Namespace) -> None:
    if args.runs < 1:
        raise ValueError("Runs must be at least 1.")
    if args.steps is not None and args.steps < 1:
        raise ValueError("Steps must be at least 1.")
    require_upscale_factor(args.upscale)
    if args.longest_part is not None and (not math.isfinite(args.longest_part) or args.longest_part <= 0):
        raise ValueError("Longest part must be a number of seconds greater than 0.")


def _normalize_video_steps(args: argparse.Namespace, config: dict[str, Any], model_info: VideoModelInfo) -> None:
    """Settle the step counts of a video job: upscale steps and the model family's step rules (silently)."""
    if args.steps is not None and args.steps < 1:
        raise ValueError("Steps must be at least 1.")
    settled = settled_video_steps(args.steps, bool(args.upscale), config, model_info)
    args.steps = settled.steps
    args.upscale_steps = settled.upscale_steps


def _persist_web_config(form: Any) -> None:
    """Persist the backend-owned writable config patch."""
    persist_writable_config_patch(form, load_web_config())


def _convert_model_from_form(form: Any) -> dict[str, str]:
    """Validate and run checkpoint conversion from the Web models page.

    Raises:
        HTTPException: 409 when a quantized copy is requested while a generation job runs or another model is
            being quantized (each holds a full model in memory). Jobs are refused while it runs.
    """
    input_path = _checkpoint_path(form, "input_path")
    model_type = optional_text(form, "model_type") or "zimage"
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Model type must be one of {', '.join(MODEL_TYPES)}.")

    args = ["model", "--input", input_path, "--model-type", model_type]
    model_name = optional_text(form, "name")
    if model_name:
        args.extend(["--name", model_name])
    if model_type in VIDEO_MODEL_TYPES:
        return _start_video_conversion(form, args, model_type, model_name or Path(input_path).stem)
    if model_type == "zimage":
        args.extend(["--base-model", optional_text(form, "base_model") or "Tongyi-MAI/Z-Image-Turbo"])
    if _checkbox(form, "copy"):
        args.append("--copy")
    quantize = _optional_int(form, "quantize")
    if quantize is not None:
        if quantize not in (4, 8):
            raise ValueError("Quantize must be 4 or 8.")
        args.extend(["--quantize", str(quantize)])
        try:
            with _claim_quantize_slot():
                detail = _run_model_management_command(args)
        except JobConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    else:
        detail = _run_model_management_command(args)
    return {
        "tone": "success",
        "message": "Converted the checkpoint into an installed model directory." if quantize is None else f"Converted the checkpoint and saved a q{quantize} copy.",
        "detail": detail,
    }


def _start_video_conversion(form: Any, args: list[str], model_type: str, name: str) -> dict[str, str]:
    """Start a video conversion as a background job (see :mod:`zvisiongenerator.web.video_conversion`); it holds the quantize slot until it ends.

    An LTX conversion takes the quantize level and Distill; an H3 conversion takes "already step-distilled" (``turbo``) and "fine-tune of the reference model" (``reference``, passed as ``--reference-model``).

    Raises:
        ValueError: Without a quantize level of 4 or 8 for LTX (the only level it stores).
        HTTPException: 409 while a generation job runs or another conversion holds the slot.
    """
    from zvisiongenerator.web.video_conversion import start_conversion

    quantize = _optional_int(form, "quantize")
    if model_type in LTX_MODEL_TYPES:
        if quantize not in (4, 8):
            raise ValueError(f"Converting an {model_type.upper()} checkpoint needs a quantize level of 4 or 8: that level is the only one stored.")
        args.extend(["--quantize", str(quantize)])
        if _checkbox(form, "distill"):
            args.append("--distill")
    elif model_type == H3_MODEL_TYPE:
        if _checkbox(form, "turbo"):
            args.append("--turbo")
        if _checkbox(form, "reference"):
            args.append("--reference-model")
    slot = ExitStack()
    try:
        slot.enter_context(_claim_quantize_slot())
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    start_conversion(args, name, slot)
    level = f" at q{quantize}" if model_type in LTX_MODEL_TYPES else ""
    return {"tone": "success", "message": f"Converting the checkpoint into '{name}'{level}. This takes several minutes.", "detail": "", "background": "1"}


def _import_local_lora_from_form(form: Any) -> dict[str, str]:
    """Validate and import a LoRA from a local safetensors file."""
    source_path = Path(_required_path(form, "source_path"))
    imported = import_lora_local(source_path, get_ziv_data_dir() / "loras", name=optional_text(form, "name"))
    return {
        "tone": "success",
        "message": f"Imported local LoRA '{imported.stem}'.",
        "detail": str(imported),
    }


def _import_hf_lora_from_form(form: Any) -> dict[str, Any]:
    """Queue the import of a LoRA from Hugging Face on the download lane and return at once.

    The name defaults to the file's stem and gets ``-2``, ``-3`` and so on when taken; a name the user typed that is
    taken is refused.
    """
    source = import_source(_required_text(form, "repo_id"), optional_text(form, "filename"))
    typed = optional_text(form, "name")
    result = lora_installer.start(source, name=typed, suffix_on_clash=typed is None, default_name=Path(source.file).stem)
    if result.status == "installed":
        message = f"Hugging Face LoRA '{result.name}' is already installed."
    else:
        message = f"Downloading Hugging Face LoRA '{result.name}'."
    return {"tone": "success", "message": message, "name": result.name, "outcome": result.status, "download": result.item}


def _run_model_management_command(args: list[str]) -> str:
    """Run the existing model-management CLI and return a concise status summary."""
    result = subprocess.run(
        [sys.executable, "-m", "zvisiongenerator.converters.convert_checkpoint", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=utf8_child_env(),
        check=False,
    )
    output = (result.stdout or "").strip()
    error_output = (result.stderr or "").strip()
    if result.returncode != 0:
        message = error_output or output or "Model-management command failed."
        raise RuntimeError(message)

    for line in output.splitlines():
        if line.startswith("Conversion complete!") or line.startswith("LoRA imported:"):
            return line
    return output.splitlines()[-1] if output else "Operation completed successfully."


def _coerce_optional_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _required_json_string(payload: dict[str, Any], key: str) -> str:
    value = _coerce_optional_string(payload.get(key))
    if value is None:
        raise HTTPException(status_code=422, detail=f"Field '{key}' is required.")
    return value


# ─── JSON API endpoints (Svelte SPA) ─────────────────────────────────────────


@app.get("/api/workspace")
def api_workspace(include_history: bool = Query(True)) -> dict[str, Any]:
    """Return WorkspaceContext JSON for the Svelte SPA."""
    web_config = load_web_config()
    history_assets: list[dict[str, Any]] = []
    if include_history:
        all_assets = list_gallery_assets(web_config.output_dir)
        history_assets = [gallery_asset_to_json(asset, web_config) for asset in all_assets[:20]]
    return _build_workspace_response(web_config, history_assets)


@app.get("/api/projects")
async def api_list_projects() -> dict[str, Any]:
    """Return the project folders under the output folder."""
    projects = await run_in_threadpool(list_projects, _media_output_root())
    return {"projects": [{"name": project.name, "path": project.path} for project in projects]}


@app.post("/api/projects")
async def api_create_project(request: Request) -> dict[str, str]:
    """Create a project folder under the output folder."""
    payload = await request.json()
    name = _required_json_string(payload, "name")
    try:
        project = await run_in_threadpool(create_project, _media_output_root(), name)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"name": project.name, "path": project.path}


@app.get("/api/gallery")
def api_gallery_json(
    page: int = Query(1, ge=1),
    filter: str = Query("all"),
    sort_order: str = Query("newest"),
    project: str = Query(""),
    starred: bool = Query(False),
    q: str = Query(""),
) -> dict[str, Any]:
    """Return paginated gallery assets as JSON for the Svelte SPA gallery view, limited to one project when *project* is set, to starred files when *starred* is set and to files whose prompt or name contains *q*."""
    web_config = load_web_config()
    all_assets = filter_and_sort_assets(
        list_gallery_assets(web_config.output_dir),
        media_filter=filter,
        sort_order=sort_order,
        project=project or None,
        starred=starred,
        query=q,
    )
    return build_gallery_page_json(all_assets, web_config, page=page, page_size=web_config.gallery_page_size)


@app.get("/api/gallery/ids")
def api_gallery_ids(filter: str = Query("all"), project: str = Query(""), starred: bool = Query(False), q: str = Query("")) -> dict[str, list[str]]:
    """Return the IDs of every asset the media filter, project, starred toggle and search *q* match, newest first, for Select all."""
    assets = filter_and_sort_assets(
        list_gallery_assets(load_web_config().output_dir),
        media_filter=filter,
        sort_order="newest",
        project=project or None,
        starred=starred,
        query=q,
    )
    return {"ids": [asset.id for asset in assets]}


@app.get("/api/config")
def api_get_config() -> dict[str, Any]:
    """Return current Web UI config as JSON for the Svelte SPA."""
    web_config = load_web_config()
    return build_api_config_response(web_config)


@app.post("/api/config")
async def api_save_config(request: Request) -> dict[str, Any]:
    """Update Web UI config from a JSON body and return the updated config."""
    payload = await request.json()
    try:
        await run_in_threadpool(_persist_web_config, payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    web_config = await run_in_threadpool(load_web_config)
    return build_api_config_response(web_config)


@app.post("/api/huggingface/token")
async def api_save_huggingface_token(request: Request) -> dict[str, str | None]:
    """Check a pasted Hugging Face token and save it where every download reads it; never echo the token."""
    payload = await request.json()
    token = payload.get("token") if isinstance(payload, dict) else None
    try:
        await run_in_threadpool(save_hub_token, token if isinstance(token, str) else "")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from None
    return {"huggingface_token_source": hub_token_source()}


@app.post("/api/first-run/skip")
async def api_first_run_skip() -> dict[str, bool]:
    """Remember that the first-run dialog was skipped, so the Workspace stops offering it."""
    try:
        await run_in_threadpool(persist_first_run_skipped)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"skipped": True}


@contextmanager
def _store_http_errors(noun: str) -> Iterator[None]:
    """Map a store's errors to HTTP statuses: 409 taken, 404 missing, 422 invalid, 500 unwritable (the message names the *noun* stored)."""
    try:
        yield
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not access the {noun}: {exc}") from exc


@app.get("/api/presets")
def api_presets_list() -> dict[str, Any]:
    """Return the saved settings presets of both modes, sorted by name."""
    return {"presets": [preset.to_dict() for preset in list_presets()]}


@app.post("/api/presets")
def api_presets_create(body: dict[str, Any]) -> dict[str, Any]:
    """Create a preset from a JSON body ``{name, mode, model, settings}``; the slug follows the name."""
    with _store_http_errors("presets"):
        return create_preset(body).to_dict()


@app.put("/api/presets/{mode}/{slug}")
def api_presets_update(mode: str, slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """Overwrite the preset *slug* of *mode* from a JSON body ``{name, model, settings}`` whose name keeps the slug."""
    with _store_http_errors("presets"):
        return update_preset(mode, slug, body).to_dict()


@app.post("/api/presets/{mode}/{slug}/rename")
def api_presets_rename(mode: str, slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """Rename the preset *slug* of *mode* from a JSON body ``{name}``; its slug follows the new name."""
    with _store_http_errors("presets"):
        return rename_preset(mode, slug, body.get("name")).to_dict()


@app.delete("/api/presets/{mode}/{slug}")
def api_presets_delete(mode: str, slug: str) -> dict[str, str]:
    """Delete the preset *slug* of *mode*."""
    with _store_http_errors("presets"):
        delete_preset(mode, slug)
    return {"status": "ok"}


@app.get("/api/voices")
def api_voices_list() -> dict[str, Any]:
    """Return the saved voices sorted by name."""
    return {"voices": [voice_payload(voice) for voice in list_voices()]}


@app.get("/api/voices/{slug}/audio")
def api_voices_audio(slug: str) -> FileResponse:
    """Serve the reference recording of the saved voice *slug*; only library files are served, found by their slug."""
    with _store_http_errors("saved voices"):
        voice = voice_by_slug(slug)
    return FileResponse(voice.path, media_type="audio/wav")


@app.post("/api/voices")
async def api_voices_save(request: Request) -> dict[str, Any]:
    """Save a recording as a voice from a multipart form: ``model``, ``name``, ``voice_file`` (an upload) or ``voice_path``, ``voice_text`` and ``voice_consent``."""
    form = await request.form()
    with _store_http_errors("saved voices"):
        return await run_in_threadpool(_save_voice_from_form, form, load_web_config())


def _save_voice_from_form(form: Any, web_config: WebUiConfig) -> dict[str, Any]:
    """Save the recording a voice form carries and return the voice; an upload wins over a typed path and its temporary copy is always removed.

    Raises:
        ValueError: If ffmpeg is missing, the model is unknown or cannot follow a voice, there is no recording, or the voice is invalid (see ``save_recording_voice``).
        FileExistsError: When a voice already has that name.
    """
    try:
        require_ffmpeg()
    except RuntimeError as exc:
        raise ValueError(str(exc)) from exc
    preset = find_audio_model(web_config.app_config, optional_text(form, "model"))
    fields = {"name": optional_text(form, "name") or "", "text": _untrimmed_text(form, "voice_text"), "ticked": _checkbox(form, "voice_consent")}
    uploaded_file = form.get(_upload_field("voice_path"))
    if _is_uploaded_file(uploaded_file):
        with staged_upload(uploaded_file) as path:
            return voice_payload(save_recording_voice(preset, path=path, **fields))
    typed_path = optional_text(form, "voice_path")
    if typed_path is None:
        raise ValueError("Choose or record the voice first.")
    return voice_payload(save_recording_voice(preset, path=_host_local_file(typed_path, "voice_path"), **fields))


@app.post("/api/voices/{slug}/rename")
def api_voices_rename(slug: str, body: dict[str, Any]) -> dict[str, Any]:
    """Rename the saved voice *slug* from a JSON body ``{name}``; its slug and files stay."""
    with _store_http_errors("saved voices"):
        return voice_payload(rename_voice(slug, body.get("name")))


@app.delete("/api/voices/{slug}")
def api_voices_delete(slug: str) -> dict[str, str]:
    """Delete the saved voice *slug*, refused while a job runs because the job may be reading it."""
    _ensure_no_active_job("Delete is off while a job runs: the job may be reading this voice. Wait for all jobs to finish, then try again.")
    with _store_http_errors("saved voices"):
        delete_voice(slug)
    return {"status": "ok"}


@app.post("/api/voices/design/plan")
def api_voices_design_plan(body: dict[str, Any]) -> dict[str, Any]:
    """Return the download plan of the design job a JSON body ``{model, description, text}`` asks for: the VoiceDesign checkpoint, with its licence and size."""
    with _store_http_errors("saved voices"):
        _request, preset = parse_design_body(body, load_web_config().app_config)
    return _summarize_job_parts((audio_design_part(preset),))


@app.post("/api/voices/design")
def api_voices_design_submit(body: dict[str, Any]) -> JSONResponse:
    """Queue the job that designs 3 candidate voices from a JSON body ``{model, description, text}`` and return its flat job context; the job has no recorded settings and is not logged."""
    web_config = load_web_config()
    with _store_http_errors("saved voices"):
        request, preset = parse_design_body(body, web_config.app_config)
    context = _voice_design_context(request, preset)
    try:
        job_id = web_runner.submit_voice_design_job(
            request=request,
            preset=preset,
            config=web_config.app_config,
            out_dir=candidates_dir(),
            planned_targets=planned_targets((audio_design_part(preset),)),
            admission_check=_reject_while_busy,
            context=context,
        )
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return _job_response(job_id, context, UPSCALE_SUPPORTED_CONTROLS)


def _voice_design_context(request: VoiceDesignRequest, preset: AudioPreset) -> dict[str, Any]:
    """Build the public context of a design job: what the queue shows, with no ``settings`` because there is no take to load settings from or retry."""
    return {
        "workflow": "voice_design",
        "job_type": "Voice design",
        "media_type": "audio",
        "model": preset.id,
        "model_label": f"{preset.label} VoiceDesign",
        "prompt": request.description,
        "runs": request.count,
        "meta": f"{request.count} voices",
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
    }


@app.get("/api/voices/design")
def api_voices_design_latest() -> dict[str, Any]:
    """Return every voice design candidate: ``batches`` (newest first, each with its description, preview line and time) and the ``unpicked`` count (see ``design_payload``)."""
    return design_payload(load_web_config().app_config)


@app.delete("/api/voices/design/candidates")
def api_voices_design_clear() -> dict[str, str]:
    """Delete every candidate, refused while a design job is queued or running because it adds to them."""
    jobs = web_runner.list_jobs()
    if any(job.get("workflow") == "voice_design" for job in (jobs["active_job"], *jobs["queued_jobs"]) if job is not None):
        raise HTTPException(status_code=409, detail="Clear is off while voices are being made. Stop the job or wait for it to finish, then try again.")
    with _store_http_errors("saved voices"):
        clear_candidates(candidates_dir())
    return {"status": "ok"}


@app.get("/api/voices/design/{candidate_id}/audio")
def api_voices_design_audio(candidate_id: str) -> FileResponse:
    """Serve candidate *candidate_id*; the id never names another recording, so a cleared or unknown one is a 404 and the answer may be cached."""
    with _store_http_errors("saved voices"):
        path = candidate_file(candidates_dir(), candidate_id)
    return FileResponse(path, media_type="audio/wav", headers={"Cache-Control": "private, max-age=86400, immutable"})


@app.post("/api/voices/design/{candidate_id}/save")
def api_voices_design_save(candidate_id: str, body: dict[str, Any]) -> dict[str, Any]:
    """Save candidate *candidate_id* as a designed voice from a JSON body ``{name}``; the voice's transcript is the line of the candidate's batch and the other candidates stay."""
    with _store_http_errors("saved voices"):
        return voice_payload(save_candidate_voice(candidate_id, body.get("name"), load_web_config().app_config))


@app.get("/api/models")
def api_models() -> dict[str, Any]:
    """Return installed model inventory as JSON for the Svelte SPA."""
    web_config = load_web_config()
    return _build_models_response(web_config, token_source=hub_token_source())


@app.post("/api/models/convert")
async def api_models_convert(request: Request) -> dict[str, Any]:
    """Convert a local checkpoint into an installed model directory (JSON API)."""
    payload = await request.json()
    try:
        notice = await run_in_threadpool(_convert_model_from_form, payload)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "tone": notice["tone"], "message": notice["message"], "background": bool(notice.get("background"))}


@app.post("/api/models/convert/inspect")
async def api_models_convert_inspect(request: Request) -> dict[str, Any]:
    """Inspect a video checkpoint before converting it as the model type given: a summary, advice, and what to preselect."""
    from zvisiongenerator.web.video_conversion import inspect_checkpoint_for_form

    payload = await request.json()
    try:
        path = Path(_checkpoint_path(payload, "input_path"))
        model_type = optional_text(payload, "model_type") or LTX_MODEL_TYPES[0]
        return await run_in_threadpool(inspect_checkpoint_for_form, path, load_web_config().app_config, model_type)
    except (ValueError, FileNotFoundError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/models/convert/status")
def api_models_convert_status() -> dict[str, Any]:
    """Return the state and progress of the current or last video conversion."""
    from zvisiongenerator.web.video_conversion import conversion_status

    return conversion_status()


@app.post("/api/models/import-lora/local")
async def api_models_import_lora_local(request: Request) -> dict[str, Any]:
    """Import a local LoRA file into the configured data directory (JSON API)."""
    payload = await request.json()
    try:
        notice = await run_in_threadpool(_import_local_lora_from_form, payload)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", "tone": notice["tone"], "message": notice["message"]}


@app.post("/api/models/import-lora/hf")
async def api_models_import_lora_hf(request: Request) -> dict[str, Any]:
    """Start the download of a LoRA from Hugging Face on the download lane (JSON API); progress shows in ``GET /api/models/downloads``."""
    payload = await request.json()
    try:
        notice = await run_in_threadpool(_import_hf_lora_from_form, payload)
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"status": "ok", **notice}


# The download routes are declared before DELETE /api/models/{name} so that path pattern cannot shadow them.
@app.get("/api/models/downloads")
def api_models_downloads() -> dict[str, Any]:
    """Return the download lane: running, queued and recently finished Models-page downloads."""
    return download_lane.snapshot()


@app.get("/api/models/download/plan")
async def api_models_download_plan(kind: str, name: str) -> dict[str, Any]:
    """Return what downloading a Models-page row would fetch: parts, sizes and the free space on the download drive."""
    web_config = await run_in_threadpool(load_web_config)
    try:
        part = await run_in_threadpool(row_plan, kind, name, web_config)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=424, detail=str(exc)) from exc
    try:
        summary = await run_in_threadpool(partial(parts_summary, (part,), licences=load_licences()))
    except RuntimeError as exc:
        raise HTTPException(status_code=424, detail=str(exc)) from exc
    if summary["unchecked"]:
        raise HTTPException(status_code=503, detail=f"Could not reach Hugging Face to check the download of {part.label}.")
    return {"label": part.label, **summary}


@app.post("/api/models/download")
async def api_models_download(request: Request) -> dict[str, Any]:
    """Queue the download of a Models-page row; an already queued or running one for the same row is returned."""
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object.")
    kind = _required_json_string(payload, "kind")
    name = _required_json_string(payload, "name")
    try:
        plan = await run_in_threadpool(lambda: row_plan(kind, name, load_web_config()))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=424, detail=str(exc)) from exc
    try:
        return download_lane.submit(kind=kind, name=name, label=plan.label, plan=lambda: row_plan(kind, name, load_web_config()).targets, targets=plan.targets or ())
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/models/downloads/{item_id}/cancel")
def api_models_download_cancel(item_id: str) -> dict[str, Any]:
    """Cancel a queued download, or stop the running one (finished files are kept)."""
    try:
        return download_lane.cancel(item_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown download: {item_id}") from exc


def _seedvr2_copy_target(name: str, setup: SeedVR2Setup, models_dir: Path) -> DeleteTarget | None:
    """Return the delete target when *name* is the Models-page row of the SeedVR2 tier in use and its weights are on disk."""
    if name != seedvr2_row_name(setup.tier.model, setup.weights):
        return None
    return seedvr2_delete_target(setup.tier.model, models_dir, setup.weights)


@app.delete("/api/models/{name}")
def api_delete_model(name: str) -> dict[str, Any]:
    """Delete an installed model folder, or an alias model's HuggingFace download (the alias itself stays)."""
    _ensure_no_active_job()
    web_config = load_web_config()
    entry = next((entry for entry in (*web_config.image_inventory, *web_config.video_inventory) if entry.name == name), None)
    inventory = (*web_config.image_inventory, *web_config.video_inventory)
    models_dir = Path(web_config.data_dir) / "models"
    target = model_delete_target(entry, models_dir, **delete_scope(entry, inventory, models_dir=models_dir, platform_key=sys.platform)) if entry is not None else None
    if entry is None and web_config.seedvr2 is not None:
        target = _seedvr2_copy_target(name, web_config.seedvr2, Path(web_config.models_dir))
    if target is None:
        raise HTTPException(status_code=404, detail=f"No deletable model named '{name}'.")
    _ensure_not_downloading(repo_ids=target.repo_ids, paths=(target.path, *target.build_downloads))
    try:
        delete_model(target)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Model '{name}' has nothing on disk to delete.") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete model '{name}': {exc}") from exc
    messages = {"installed": f"Deleted model '{name}'.", "copy": f"Deleted the prepared copy of '{name}'."}
    message = messages.get(target.kind, f"Deleted the HuggingFace download of '{target.repo_id}'.")
    return {"status": "ok", "tone": "success", "message": message}


@app.delete("/api/audio-models/{name}")
def api_delete_audio_model(name: str) -> dict[str, Any]:
    """Delete the downloads of the audio model *name*; its preset stays."""
    _ensure_no_active_job()
    web_config = load_web_config()
    not_downloaded = HTTPException(status_code=404, detail=f"No downloaded audio model named '{name}'.")
    try:
        preset = find_audio_model(web_config.app_config, name)
    except ValueError as exc:
        raise not_downloaded from exc
    target = audio_delete_target(preset, platform_key=sys.platform)
    if target is None or not target.on_disk:
        raise not_downloaded
    # Every repository of the plan counts, also one the running download has not created in the cache yet.
    _ensure_not_downloading(repo_ids=declared_repo_ids(preset.id, sys.platform), paths=(target.path,))
    try:
        delete_model(target)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"Audio model '{name}' has nothing on disk to delete.") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete audio model '{name}': {exc}") from exc
    return {"status": "ok", "tone": "success", "message": f"Deleted the downloads of {preset.label}."}


@app.delete("/api/enhancer-models/{tier}")
def api_delete_enhancer_model(tier: str) -> dict[str, Any]:
    """Delete the HuggingFace download of the prompt-enhancer model configured for *tier* (``fast``, ``smart``, ``custom``)."""
    model = configured_enhancer_models(load_web_config().app_config, platform_key=sys.platform).get(tier)
    target = enhancer_delete_target(model[0]) if model is not None else None
    if target is None:
        raise HTTPException(status_code=404, detail=f"No downloaded enhancer model for '{tier}'.")
    session = get_prompt_enhancer_session()
    reservation: list[object] = []

    def _reserve() -> None:
        token = session.reserve()
        if token is None:
            raise JobConflictError("Wait for the prompt enhancement to finish before deleting its model.")
        reservation.append(token)

    try:
        # Holding the reservation keeps enhancements and jobs from starting while the files go.
        web_runner.admit_exclusive(_reserve, busy_message="Wait for all jobs to finish before deleting models or LoRAs.")
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    try:
        _ensure_not_downloading(repo_ids=(target.repo_id,))
        session.release()
        delete_model(target)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No downloaded enhancer model for '{tier}'.") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete enhancer model '{target.repo_id}': {exc}") from exc
    finally:
        session.cancel_reservation(reservation[0])
    return {"status": "ok", "tone": "success", "message": f"Deleted the HuggingFace download of '{target.repo_id}'."}


@app.delete("/api/background-removal")
def api_delete_background_removal() -> dict[str, Any]:
    """Delete the HuggingFace downloads of the background removal models (BiRefNet and ViTMatte)."""
    _ensure_no_active_job()
    target = matte_delete_target()
    if target is None:
        raise HTTPException(status_code=404, detail="No downloaded background removal models.")
    _ensure_not_downloading(repo_ids=target.repo_ids)
    try:
        delete_model(target)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="No downloaded background removal models.") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete the background removal models: {exc}") from exc
    return {"status": "ok", "tone": "success", "message": "Deleted the background removal models."}


# Declared before /api/hf-cache/{repo_id:path}, which would otherwise match it.
@app.delete("/api/hf-cache/stranded")
def api_free_stranded_shared_files() -> dict[str, Any]:
    """Delete the files in the HuggingFace cache's shared store that no downloaded repo links to."""
    _ensure_no_active_job()
    _ensure_not_downloading(any_cache=True)
    try:
        freed = free_stranded_shared_files(huggingface_cache_dir())
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete unused cache files: {exc}") from exc
    return {"status": "ok", "tone": "success", "message": f"Freed {disk_size_label(freed)} of unused cache files."}


@app.delete("/api/hf-cache/{repo_id:path}")
def api_delete_other_download(repo_id: str) -> dict[str, Any]:
    """Delete a HuggingFace download nothing on the Models page uses; downloads in use have their own delete."""
    _ensure_no_active_job()
    repo = next((repo for repo in find_other_downloads(load_web_config()) if repo.repo_id == repo_id), None)
    if repo is None:
        raise HTTPException(status_code=404, detail=f"No unused HuggingFace download named '{repo_id}'.")
    _ensure_not_downloading(repo_ids=(repo.repo_id,))
    try:
        delete_model(DeleteTarget("huggingface", repo.path, repo_id=repo.repo_id))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=f"No unused HuggingFace download named '{repo_id}'.") from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete '{repo_id}': {exc}") from exc
    return {"status": "ok", "tone": "success", "message": f"Deleted the HuggingFace download of '{repo_id}'."}


_LORA_DELETE_BLOCKED = "Delete is off while a job runs: the job may be loading this file. Wait for all jobs to finish, then try again."


@app.delete("/api/loras/{name}")
def api_delete_lora(name: str) -> dict[str, Any]:
    """Delete a LoRA file from the data directory, and the record of where it came from."""
    _ensure_no_active_job(_LORA_DELETE_BLOCKED)
    try:
        delete_lora(Path(load_web_config().data_dir) / "loras", name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not delete LoRA '{name}': {exc}") from exc
    download_lane.forget("lora", name)
    try:
        lora_sources.forget(name)
    except LoraSourcesError as exc:
        warnings.warn(f"Could not forget where LoRA '{name}' came from ({exc}).", stacklevel=2)
    return {"status": "ok", "tone": "success", "message": f"Deleted LoRA '{name}'."}


@app.put("/api/loras/{name}/trigger")
async def api_set_lora_trigger(name: str, request: Request) -> dict[str, Any]:
    """Set the trigger the user typed for an installed LoRA from ``{"trigger": text | null}``; null or blank clears it.

    It is used only when no better source names a trigger, so the answer carries the trigger the LoRA now has and where it comes from.
    """
    payload = await request.json()
    if not isinstance(payload, dict) or "trigger" not in payload or not isinstance(payload["trigger"], str | None):
        raise HTTPException(status_code=422, detail="Expected a JSON object with a 'trigger' text, or null to clear it.")
    path = _loras_dir() / f"{name}.safetensors"
    if "/" in name or "\\" in name or not path.is_file():
        raise HTTPException(status_code=404, detail=f"LoRA not found: {name}")
    try:
        await run_in_threadpool(lora_sources.set_user_trigger, name, path.stat().st_size, clean_trigger(payload["trigger"]))
        rows = await run_in_threadpool(lora_sources.rows, [name])
    except LoraSourcesError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save the trigger: {exc}") from exc
    details = describe_installed(_loras_dir(), [name], rows)[name]
    return {"name": name, "trigger": details["trigger"], "trigger_source": details["trigger_source"], "user_trigger": rows[name].user_trigger if name in rows else None}


def _loras_dir() -> Path:
    """Return the folder installed LoRAs live in."""
    return get_ziv_data_dir() / "loras"


def _hf_unavailable(exc: HubError) -> HTTPException:
    """Return the HTTP error for a Hugging Face read that failed: 404 for a missing repository, else 502 (503 when it could not be reached)."""
    if exc.status == 404:
        return HTTPException(status_code=404, detail=str(exc))
    return HTTPException(status_code=503 if exc.status is None else 502, detail=f"{exc} Hugging Face is needed to browse LoRAs there; curated LoRAs still work from the bundled list.")


def _listing_rules() -> ListingFilter:
    """Return the content filter at the level ``ui.discover_content_filter`` sets."""
    return listing_filter_for(content_filter_level(discover_content_filter_setting()), packaged_listing_filter())


def _read_listed_repo(repo: str) -> RepoDetail:
    """Return a repository's detail from the Hub, refused when the content filter's current level hides it."""
    return read_repo(hub_fetch, repo, rules=_listing_rules())


def _require_hf_enabled() -> None:
    """Refuse Hugging Face browsing until the user has chosen to show Hugging Face LoRAs."""
    if not discover_huggingface_enabled():
        raise HTTPException(status_code=403, detail="Hugging Face LoRAs are not shown yet. Choose Show Hugging Face results in Discover LoRAs first.")


def _repo_arg(repo: str) -> str:
    """Return *repo* when it is a repository ID, else raise the 422."""
    try:
        return validated_repo(repo)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _file_arg(file: str) -> str:
    """Return *file* when it is a ``.safetensors`` path inside a repository, else raise the 422."""
    try:
        return validated_file(file)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/discover/settings")
async def api_discover_settings_set(request: Request) -> dict[str, Any]:
    """Set whether Hugging Face LoRAs are shown, from ``{"hf_enabled": bool}``; the server keeps it, so it also applies when the app is opened from another device."""
    payload = await request.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("hf_enabled"), bool):
        raise HTTPException(status_code=422, detail="Expected a JSON object with a boolean 'hf_enabled'.")
    await run_in_threadpool(persist_discover_huggingface, payload["hf_enabled"])
    return {"hf_enabled": payload["hf_enabled"]}


@app.get("/api/discover/curated")
def api_discover_curated(family: str, size: str | None = None, version: str | None = None) -> dict[str, Any]:
    """Return the curated LoRAs made for a model (family, and size or version where it has them), each with its state on this machine."""
    entries = build_curated(family, size, version, sizes=installed_sizes(_loras_dir()), active=download_lane.active_items("lora"))
    return {"family": family, "size": size, "version": version, "hf_enabled": discover_huggingface_enabled(), "entries": entries}


@app.get("/api/discover/installed-thumbnails/{name}")
def api_discover_installed_thumbnail(name: str) -> Response:
    """Serve the preview picture kept when the Hugging Face LoRA *name* was downloaded, so the Installed tab shows it offline."""
    try:
        image = None if "/" in name or "\\" in name else lora_sources.image(name)
    except LoraSourcesError as exc:
        raise HTTPException(status_code=500, detail=f"Could not read the LoRA sources: {exc}") from exc
    if image is None:
        raise HTTPException(status_code=404, detail=f"No preview for: {name}")
    # The address carries the download time, so a new download of the name is a new address.
    return Response(content=image[1], media_type=image[0], headers={"Cache-Control": "private, max-age=31536000, immutable"})


@app.get("/api/discover/hf")
async def api_discover_hf(family: str, size: str | None = None, version: str | None = None, q: str = "", sort: str = "downloads", cursor: str | None = None) -> dict[str, Any]:
    """Return a page of the Hugging Face LoRAs made for a model's official base model (by size or LTX version), via the server so the browser never calls the Hub."""
    _require_hf_enabled()
    try:
        page = await run_in_threadpool(lambda: list_adapters(hub_fetch, family=family, size=size, version=version, query=q, sort=sort, cursor=cursor, rules=_listing_rules()))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HubError as exc:
        raise _hf_unavailable(exc) from exc
    return list_json(page, curated=curated_repo_index())


@app.get("/api/discover/hf/repo")
async def api_discover_hf_repo(repo: str) -> dict[str, Any]:
    """Return one Hugging Face repository's files, card facts and preview URLs; repositories Discover does not list are refused."""
    _require_hf_enabled()
    _repo_arg(repo)
    try:
        detail = await run_in_threadpool(_read_listed_repo, repo)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except HubError as exc:
        raise _hf_unavailable(exc) from exc
    return await run_in_threadpool(repo_json, detail, installer=lora_installer, curated=curated_repo_index())


@app.get("/api/discover/hf/check")
async def api_discover_hf_check(repo: str, file: str, family: str, size: str | None = None) -> dict[str, Any]:
    """Say which model a repository file was made for by reading its safetensors header with a range request (at most 2 MB)."""
    _require_hf_enabled()
    _repo_arg(repo)
    _file_arg(file)
    try:
        detail = await run_in_threadpool(_read_listed_repo, repo)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except HubError as exc:
        raise _hf_unavailable(exc) from exc
    if file not in {entry.file for entry in detail.files}:
        raise HTTPException(status_code=404, detail=f"'{file}' is not in {repo}.")
    try:
        result = await run_in_threadpool(check_family, hub_fetch, repo=repo, revision=detail.revision, file=file, family=family, size=size)
    except HubError as exc:
        raise _hf_unavailable(exc) from exc
    return check_json(result, family=family, size=size)


@app.post("/api/discover/download")
async def api_discover_download(request: Request) -> dict[str, Any]:
    """Start the download of a LoRA on the download lane, from ``{"curated_id"}`` or ``{"repo", "file", "name"?}``.

    The name is decided before any bytes download. Pressing Use twice, or Use on a file that is already downloading,
    returns the running item; a file that is already installed returns no item. A curated entry whose name belongs to
    another file, and an open file whose name is taken, are answered as described by ``name`` and ``renamed``.
    """
    payload = await request.json()
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object.")
    try:
        if payload.get("curated_id") is not None:
            entry = curated_by_id(str(payload["curated_id"]))
            if entry is None:
                raise HTTPException(status_code=404, detail=f"Unknown curated LoRA: {payload['curated_id']}")
            source, name = curated_source(entry), entry.name
        else:
            _require_hf_enabled()
            repo, file = _repo_arg(_required_json_string(payload, "repo")), _file_arg(_required_json_string(payload, "file"))
            detail = await run_in_threadpool(_read_listed_repo, repo)
            chosen = next((entry for entry in detail.files if entry.file == file), None)
            if chosen is None:
                raise HTTPException(status_code=404, detail=f"'{file}' is not in {repo}.")
            source, name = hf_source(detail, chosen), _coerce_optional_string(payload.get("name"))
        result = await run_in_threadpool(lora_installer.start, source, name=name)
    except HubError as exc:
        raise _hf_unavailable(exc) from exc
    except FileExistsError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"name": result.name, "status": result.status, "renamed": result.renamed, "item": result.item, "trigger": source.trigger, "trigger_source": source.trigger_source}


def _ensure_no_active_job(message: str = "Wait for all jobs to finish before deleting models or LoRAs.") -> None:
    """Refuse model and LoRA deletes while a generation job may be reading their files; *message* says why."""
    if web_runner.get_active_exclusive_job_snapshot() is not None:
        raise HTTPException(status_code=409, detail=message)


def _ensure_not_downloading(*, repo_ids: tuple[str, ...] = (), paths: tuple[Path, ...] = (), any_cache: bool = False) -> None:
    """Refuse a delete while a Models-page download is writing to the repos, folders or cache it would remove."""
    repo = download_flights.conflict(repo_ids=repo_ids, paths=paths, any_cache=any_cache)
    if repo is not None:
        raise HTTPException(status_code=409, detail=f"Wait for the download of {repo} to finish, or cancel it, before deleting it.")


def _job_log_unavailable(exc: JobLogError) -> HTTPException:
    """Return the 500 for a job log that could not be read or written."""
    return HTTPException(status_code=500, detail=f"Could not read or write the job log: {exc}")


def _recent_prompts_unavailable(exc: RecentPromptsError) -> HTTPException:
    """Return the 500 for recent prompts that could not be read or written."""
    return HTTPException(status_code=500, detail=f"Could not read or write the recent prompts: {exc}")


# Declared before the parameterised /api/jobs/{job_id} routes.
@app.get("/api/jobs")
def api_list_jobs() -> dict[str, Any]:
    """Return the active generation job and the queued ones, oldest first."""
    return web_runner.list_jobs()


@app.get("/api/jobs/log")
def api_job_log(offset: int = Query(0, ge=0), status: Literal["all", "failed", "completed", "cancelled", "with_files", "without_files"] = "all") -> dict[str, Any]:
    """Return the next newest-first entries of the finished-job log from *offset*, filtered by outcome or by whether their files are still there."""
    root = _media_output_root()
    try:
        result = job_log.page(status, offset, JOB_LOG_PAGE_SIZE, has_files=lambda entry: bool(job_output_files(root, entry.get("outputs") or [])))
    except JobLogError as exc:
        raise _job_log_unavailable(exc) from exc
    for entry in result["entries"]:
        entry["output_assets"] = job_output_files(root, entry.pop("outputs"))
    return result


@app.delete("/api/jobs/log/{job_id}")
def api_delete_job_log_entry(job_id: str) -> dict[str, str]:
    """Remove one entry from the job log; 404 when it is not there."""
    try:
        deleted = job_log.delete(job_id)
    except JobLogError as exc:
        raise _job_log_unavailable(exc) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Unknown log entry: {job_id}")
    return {"deleted": job_id}


@app.delete("/api/jobs/log")
def api_clear_job_log() -> dict[str, int]:
    """Remove every entry from the job log and return how many there were."""
    try:
        return {"deleted_count": job_log.clear()}
    except JobLogError as exc:
        raise _job_log_unavailable(exc) from exc


RecentMode = Literal[RECENT_MODES]


@app.get("/api/recent-prompts")
def api_recent_prompts(mode: RecentMode, q: str = "") -> dict[str, Any]:
    """Return the newest recent prompts of *mode* (an audio kind for the Audio tab) whose prompt or scene contains *q*, newest first."""
    try:
        return {"entries": recent_prompts.search(q, mode)}
    except RecentPromptsError as exc:
        raise _recent_prompts_unavailable(exc) from exc


@app.delete("/api/recent-prompts")
def api_clear_recent_prompts(mode: RecentMode) -> dict[str, int]:
    """Remove every recent prompt of *mode* (an audio kind for the Audio tab) and return how many there were."""
    try:
        return {"deleted_count": recent_prompts.clear(mode)}
    except RecentPromptsError as exc:
        raise _recent_prompts_unavailable(exc) from exc


@app.delete("/api/jobs/queue")
def api_clear_queue() -> dict[str, list[str]]:
    """Remove every queued job; the active job keeps running."""
    return {"cancelled": web_runner.clear_queue()}


@app.post("/api/jobs/{job_id}/cancel")
async def api_cancel_job(job_id: str) -> dict[str, Any]:
    """Cancel a running job. Returns cancelled status or 404 if the job is unknown."""
    try:
        snapshot = web_runner.get_job_snapshot(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"Unknown job: {job_id}") from exc
    if snapshot["status"] in {"completed", "failed", "cancelled"}:
        return {"job_id": job_id, "status": snapshot["status"]}
    # A job that has not started is removed from the queue, whatever controls it supports once running.
    if web_runner.cancel_queued(job_id):
        return {"job_id": job_id, "status": "cancelled"}
    supported_controls = set(snapshot.get("supported_controls") or [])
    if "quit" not in supported_controls and "cancel" not in supported_controls:
        raise HTTPException(status_code=409, detail="This job does not support cancellation.")
    try:
        return web_runner.queue_job_control(job_id, "quit")
    except UnsupportedJobControlError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/gallery-peaks")
def api_gallery_audio_peaks(asset_id: str = Query(..., alias="id", min_length=1)) -> dict[str, Any]:
    """Return the waveform peaks of an audio asset by output-root-relative asset ID, decoding the file on the first request only."""
    web_config = load_web_config()
    peaks = audio_peaks(web_config.output_dir, asset_id)
    if peaks is None:
        raise HTTPException(status_code=404, detail=f"Audio asset not found: {asset_id}")
    return {"id": asset_id, "peaks": peaks}


async def _json_object(request: Request) -> dict[str, Any]:
    """Read the request body as a JSON object, or raise a 422 saying what is wrong."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail="Request body must be JSON.") from exc
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="Expected a JSON object.")
    return payload


async def _asset_ids_payload(request: Request) -> tuple[dict[str, Any], list[str]]:
    """Read a bulk request's JSON object and its ``asset_ids`` list of strings; return both, or raise a 422."""
    payload = await _json_object(request)
    asset_ids = payload.get("asset_ids")
    if not isinstance(asset_ids, list) or not all(isinstance(asset_id, str) for asset_id in asset_ids):
        raise HTTPException(status_code=422, detail="Field 'asset_ids' must be a list of strings.")
    return payload, asset_ids


@app.post("/api/gallery/assets")
async def api_gallery_assets(request: Request) -> dict[str, Any]:
    """Return the full gallery assets of the given IDs that still exist, in the order asked."""
    _, asset_ids = await _asset_ids_payload(request)
    return await run_in_threadpool(_gallery_assets_response, asset_ids)


def _gallery_assets_response(asset_ids: list[str]) -> dict[str, Any]:
    """Build the assets of *asset_ids*; runs off the event loop because the config load reads the model inventory."""
    web_config = load_web_config()
    return {"assets": [gallery_asset_to_json(asset, web_config) for asset in gallery_assets_for_ids(web_config.output_dir, asset_ids)]}


@app.post("/api/gallery/move")
async def api_move_gallery_assets(request: Request) -> dict[str, Any]:
    """Move gallery assets into a project (``null`` for the top of the output folder), reporting each file on its own."""
    payload, asset_ids = await _asset_ids_payload(request)
    project = payload.get("project")
    if project is not None and not isinstance(project, str):
        raise HTTPException(status_code=422, detail="Field 'project' must be a string or null.")
    try:
        return await run_in_threadpool(_move_assets_response, asset_ids, project)
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _move_assets_response(asset_ids: list[str], project: str | None) -> dict[str, Any]:
    """Move the assets and describe the outcome; runs off the event loop because building the assets reads the model inventory.

    Each moved entry carries ``from_path``, the path the listing reported for the file before the move.
    """
    result = move_gallery_assets(str(_media_output_root()), asset_ids, project)
    moved: list[dict[str, Any]] = []
    if result.moved:
        web_config = load_web_config()
        moved = [
            {
                "from": item.from_id,
                "from_path": str(Path(web_config.output_dir) / item.from_id),
                "asset": gallery_asset_to_json(item.asset, web_config),
            }
            for item in result.moved
        ]
    return {
        "moved": moved,
        "failed": [{"id": failure.id, "detail": failure.detail} for failure in result.failed],
    }


@app.post("/api/gallery/delete")
async def api_delete_gallery_assets(request: Request) -> dict[str, Any]:
    """Delete gallery assets in one request, reporting each file on its own; a file that is already gone counts as deleted."""
    _, asset_ids = await _asset_ids_payload(request)
    return await run_in_threadpool(_delete_assets_response, asset_ids)


def _delete_assets_response(asset_ids: list[str]) -> dict[str, Any]:
    """Delete the assets and describe the outcome: each removed file's facts for the client's lists, and each failure."""
    result = delete_gallery_assets(load_web_config().output_dir, asset_ids)
    return {
        "deleted": [{"id": item.id, "media_type": item.kind, "project": item.project, "starred": item.starred, "file_path": item.file_path} for item in result.deleted],
        "failed": [{"id": failure.id, "detail": failure.detail} for failure in result.failed],
    }


_DOWNLOAD_FIELD_LIMIT = 16 * 1024 * 1024


@app.post("/api/gallery/download")
async def api_download_gallery_assets(request: Request) -> StreamingResponse:
    """Stream the files named by the form's ``asset_ids`` (IDs joined by newlines) as one uncompressed zip.

    Invalid IDs and missing files are skipped, so nothing valid gives an empty zip. Each entry is named by its asset ID.
    """
    form = await request.form(max_part_size=_DOWNLOAD_FIELD_LIMIT)
    field = form.get("asset_ids")
    asset_ids = field.split("\n") if isinstance(field, str) else []
    entries = await run_in_threadpool(_download_entries, _media_output_root(), asset_ids)
    filename = f"ziv-gallery-{datetime.now().strftime('%Y%m%d-%H%M%S')}.zip"
    return StreamingResponse(
        zip_stream(entries),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"},
    )


def _download_entries(root: Path, asset_ids: list[str]) -> list[tuple[Path, str]]:
    """Return ``(path, asset ID)`` for each distinct ID that names an existing media file under *root*, in request order."""
    entries: dict[str, Path] = {}
    for asset_id in asset_ids:
        resolved = resolve_media_asset(root, asset_id)
        if resolved is None:
            continue
        rel_path, candidate, _kind = resolved
        if rel_path not in entries and candidate.is_file():
            entries[rel_path] = candidate
    return [(path, rel_path) for rel_path, path in entries.items()]


@app.post("/api/gallery/star")
async def api_star_gallery_asset(request: Request) -> dict[str, Any]:
    """Star or unstar one gallery asset from ``{"asset_id", "starred"}`` and return its ID and state."""
    payload = await _json_object(request)
    asset_id, starred = payload.get("asset_id"), payload.get("starred")
    if not isinstance(asset_id, str) or not isinstance(starred, bool):
        raise HTTPException(status_code=422, detail="Expected a string 'asset_id' and a boolean 'starred'.")
    try:
        rel_path = await run_in_threadpool(set_asset_starred, asset_id, starred)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AssetRecordsError as exc:
        raise HTTPException(status_code=500, detail="Could not save the star.") from exc
    return {"id": rel_path, "starred": starred}
