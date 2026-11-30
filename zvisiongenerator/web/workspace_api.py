"""Build shared SPA payloads for workspace and models routes."""

from __future__ import annotations

import functools
import sys
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends import accelerator_memory_budget_or_none as memory_budget, get_backend_name, supports_stored_quants, supports_video_audio, video_capabilities
from zvisiongenerator.backends.prompt_enhancer_session import is_model_downloaded as enhancer_weights_present
from zvisiongenerator.converters.list_assets import list_loras
from zvisiongenerator.downloads.presence import target_present_offline
from zvisiongenerator.utils.prompt_idea import idea_contract
from zvisiongenerator.utils.model_metadata import alias_map, model_display_name, model_download_size_label
from zvisiongenerator.utils.enhancer_models import ENHANCER_TIERS, enhancer_model_id, enhancer_tier_models, smart_unavailable
from zvisiongenerator.utils.config import configured_enhancer_models, resolve_defaults, resolve_enhancer_model, resolve_video_defaults, video_family
from zvisiongenerator.utils.audio_settings import audio_settings_contract
from zvisiongenerator.utils.alignment import align_frames
from zvisiongenerator.utils.image_model_detect import declared_image_model, detect_image_model
from zvisiongenerator.utils.h3_converted import CONVERTED_H3_STORAGES, read_converted_h3
from zvisiongenerator.utils.licences import MATTE_LICENCE_MODEL, licence_payload, load_licences
from zvisiongenerator.utils.ltx_converted import read_converted_ltx
from zvisiongenerator.utils.ltx_version import ltx_model_version
from zvisiongenerator.utils.hf_cache import CachedRepo, cached_model_repos, repo_disk_bytes, stranded_shared_files
from zvisiongenerator.utils.model_memory import MemoryBudget
from zvisiongenerator.utils.model_files import (
    directory_bytes,
    disk_size_label,
    find_local_model_dir,
    huggingface_cache_dir,
    huggingface_cache_repo_dir,
)
from zvisiongenerator.utils.paths import parse_huggingface_repo_reference, resolve_model_path
from zvisiongenerator.utils.prompt_enhance import matrix_contract, resolve_enhance_ceiling
from zvisiongenerator.utils.prompt_enhance_audio import audio_matrix_contract
from zvisiongenerator.utils.stored_quant import stored_quant_dirs_for
from zvisiongenerator.utils.seedvr2 import SeedVR2Setup, seedvr2_row_name, seedvr2_tier_label
from zvisiongenerator.utils.video_extend import extend_step
from zvisiongenerator.utils.video_model_detect import detect_video_model
from zvisiongenerator.web.audio_inventory import audio_inventory_rows
from zvisiongenerator.web.audio_models import audio_model_rows
from zvisiongenerator.web.config import WebUiConfig, preferred_option
from zvisiongenerator.web.model_download_plan import KIND_MODEL, MATTE_ROW_NAME, enhancer_download_needed, matte_download_needed, row_download_needed
from zvisiongenerator.web.first_run import first_run_payload
from zvisiongenerator.web.lora_details import installed_details
from zvisiongenerator.utils.lora_index import lookup as lookup_lora_families
from zvisiongenerator.web.defaults import resolve_image_ratio_size_defaults, resolve_video_ratio_size_defaults
from zvisiongenerator.web.model_delete import (
    built_downloads_freed_with,
    cache_repos_linked_from,
    delete_scope,
    enhancer_delete_target,
    freed_repo_ids,
    installed_models_linking_to,
    matte_delete_target,
    model_delete_target,
    seedvr2_delete_target,
    used_repo_ids,
)
from zvisiongenerator.web.model_inventory import ImageInventoryEntry, VideoInventoryEntry, stored_quant_of
from zvisiongenerator.web.memory_api import reference_image_memory, reference_video_memory
from zvisiongenerator.web.model_status import model_downloaded, nothing_to_download
from zvisiongenerator.web.workspace_contract import AUDIO_TRACK_CONTROLS, END_FRAME_CONTROLS, hidden_video_controls

if TYPE_CHECKING:
    from zvisiongenerator.downloads.target import DownloadTarget

_UNKNOWN_STATUS: dict[str, Any] = {"downloaded": None, "memory": None}
_IMAGE_BOOTSTRAP_STRENGTH = 0.5
_IMAGE_BOOTSTRAP_POSTPROCESS = {
    # On with no amount: the backend uses the config's sharpening amounts unless the user sets one.
    "sharpen": True,
    "contrast": False,
    "saturation": False,
}
_IMAGE_BOOTSTRAP_UPSCALE = {
    "enabled": False,
    "factor": None,
    "denoise": None,
    "steps": None,
    "guidance": None,
    "save_pre": False,
}
_VIDEO_BOOTSTRAP_UPSCALE = {
    "enabled": False,
    "factor": 2,
    "steps": None,
}


def build_workspace_bootstrap_view(web_config: WebUiConfig) -> dict[str, Any]:
    """Resolve per-model bootstrap defaults using shared backend config authority."""
    image_default_model = preferred_option(web_config.default_models.image, web_config.image_model_options)
    video_default_model = preferred_option(web_config.default_models.video, web_config.video_model_options)
    image_defaults = {model_name: _build_image_bootstrap_defaults(model_name, web_config) for model_name in web_config.image_model_options}
    video_defaults = {model_name: _build_video_bootstrap_defaults(model_name, web_config) for model_name in web_config.video_model_options}
    return {
        "image_default_model": image_default_model,
        "video_default_model": video_default_model,
        "image_model_defaults": image_defaults,
        "video_model_defaults": video_defaults,
    }


def build_workspace_response(
    web_config: WebUiConfig,
    history_assets: list[dict[str, Any]],
    *,
    active_job: dict[str, Any] | None,
    queued_jobs: list[dict[str, Any]] | None = None,
    prompt_sources: list[str],
    default_prompt_source: str,
    prompt_file_contract: dict[str, Any],
    workflow_contract: dict[str, Any],
    build_bootstrap_view: Any = build_workspace_bootstrap_view,
) -> dict[str, Any]:
    """Build the workspace bootstrap payload consumed by the SPA."""
    form_view = build_bootstrap_view(web_config)
    image_default_model = form_view["image_default_model"]
    video_default_model = form_view["video_default_model"]
    image_model_defaults_map = form_view["image_model_defaults"]
    video_model_defaults_map = form_view["video_model_defaults"]

    status = _status_resolver(web_config, image_model_defaults_map, instant_sources_count=True)
    image_entries = {entry.name: entry for entry in web_config.image_inventory}
    video_entries = {entry.name: entry for entry in web_config.video_inventory}
    licences = load_licences()
    image_models = [
        {
            "id": name,
            "label": model_display_name(name),
            "type": "image",
            "download_size_label": model_download_size_label(name, sys.platform),
            "licences": licence_payload(licences, name),
            **status(image_entries.get(name), "image"),
        }
        for name in web_config.image_model_options
    ]
    video_models = [
        {
            "id": name,
            "label": model_display_name(name),
            "type": "video",
            "version": _video_row_version(video_entries.get(name)),
            "licences": licence_payload(licences, name),
            **status(video_entries.get(name), "video"),
        }
        for name in web_config.video_model_options
    ]
    audio_models = audio_model_rows(web_config.app_config, memory_budget())
    loras = _lora_rows(web_config)
    image_defaults = image_model_defaults_map.get(image_default_model) or _build_image_bootstrap_defaults(image_default_model or "", web_config)
    video_defaults = video_model_defaults_map.get(video_default_model) or _build_video_bootstrap_defaults(video_default_model or "", web_config)

    return {
        "image_models": image_models,
        "video_models": video_models,
        "audio_models": audio_models,
        "audio_settings": audio_settings_contract(),
        "loras": loras,
        "history_assets": history_assets,
        "active_job": active_job,
        "queued_jobs": queued_jobs or [],
        "defaults": image_defaults,
        "video_defaults": video_defaults,
        "image_model_defaults": image_model_defaults_map,
        "video_model_defaults": video_model_defaults_map,
        "current_image_model": image_default_model,
        "current_video_model": video_default_model,
        "output_dir": web_config.output_dir,
        "quantize_options": list(web_config.quantize_options),
        "image_ratios": list(web_config.image_ratios),
        "video_ratios": list(web_config.video_ratios),
        "image_size_options": {ratio: list(options) for ratio, options in web_config.image_size_options.items()},
        "video_size_options": {ratio: list(options) for ratio, options in web_config.video_size_options.items()},
        "image_size_dimensions": {ratio: {size: list(wh) for size, wh in sizes.items()} for ratio, sizes in web_config.image_size_dimensions.items()},
        "video_size_dimensions": {ratio: {size: list(wh) for size, wh in sizes.items()} for ratio, sizes in web_config.video_size_dimensions.items()},
        "scheduler_options": list(web_config.scheduler_options),
        "prompt_sources": prompt_sources,
        "default_prompt_source": default_prompt_source,
        "prompt_file": prompt_file_contract,
        "workflow_contract": workflow_contract,
        "prompt_enhancer": build_prompt_enhancer_contract(web_config),
        "first_run": first_run_payload(web_config.app_config, memory_budget(), web_config.image_model_options),
        "matte_licences": licence_payload(load_licences(), MATTE_LICENCE_MODEL),
        "config": {
            "gallery_page_size": web_config.gallery_page_size,
            "startup_view": web_config.startup_view,
            "output_dir": web_config.output_dir,
            "default_models": {
                "image": web_config.default_models.image,
                "video": web_config.default_models.video,
            },
        },
    }


def _enhancer_downloaded(repo: str, revision: str | None) -> bool:
    """Return whether the whole download plan of the enhancer model is on disk: the weights and, for Fast on Windows and Linux, its image-processor files."""
    return not enhancer_download_needed(repo, revision, unavailable=None)


def _enhancer_size_label(tier: str, repo: str, revision: str | None, weights_present: Callable[[str, str | None], bool]) -> str | None:
    """Return the first-download size of an enhancer tier, or ``None`` once its main weights are on disk (a few small files may still be missing)."""
    if weights_present(repo, revision):
        return None
    return model_download_size_label(enhancer_model_id(tier), sys.platform)


def build_prompt_enhancer_contract(
    web_config: WebUiConfig,
    *,
    downloaded: Callable[[str, str | None], bool] = _enhancer_downloaded,
    weights_present: Callable[[str, str | None], bool] = enhancer_weights_present,
    budget_bytes: Callable[[], int | None] | None = None,
) -> dict[str, Any]:
    """Describe the prompt enhancer for the SPA: option matrix, the audio option matrix (``audio_matrix``), effective (Fast or custom) model, download state, and Smart.

    ``smart`` is ``None`` when a custom model is configured (no Fast/Smart choice); otherwise it holds whether the Smart
    model is ``downloaded``, its first-download size label (``None`` once downloaded) and ``unavailable``, the reason it cannot run here, or ``None``.

    The size labels are ``None`` once a model's main weights are on disk, even while ``downloaded`` is still False
    because small files of its download plan are missing.

    Args:
        downloaded: Tells whether a model's whole download plan is on disk.
        weights_present: Tells whether a model's main weights are on disk.
        budget_bytes: Returns the machine's accelerator memory, or ``None`` when unknown.
    """
    app_config = web_config.app_config
    section = app_config.get("prompt_enhancer") or {}
    contract: dict[str, Any] = {
        "matrix": matrix_contract(),
        "audio_matrix": audio_matrix_contract(),
        "model": None,
        "revision": None,
        "downloaded": False,
        "download_size_label": None,
        "default_max_words": resolve_enhance_ceiling(app_config, family=None, mode="image"),
        "idea": idea_contract(app_config),
        "video_audio": supports_video_audio(),
        "smart": None,
        "error": None,
    }
    try:
        repo, revision = resolve_enhancer_model(app_config, platform_key=sys.platform)
    except ValueError as exc:
        contract["error"] = str(exc)
        return contract
    contract["model"], contract["revision"] = repo, revision
    contract["downloaded"] = downloaded(repo, revision)
    # The size label describes the built-in default; a custom model's size is unknown.
    contract["download_size_label"] = None if section.get("user_model") else _enhancer_size_label("fast", repo, revision, weights_present)
    if not section.get("user_model"):
        smart_repo, smart_revision = enhancer_tier_models(platform_key=sys.platform)["smart"]
        smart_downloaded = downloaded(smart_repo, smart_revision)
        budget = (budget_bytes or _gpu_budget_bytes)()
        contract["smart"] = {
            "downloaded": smart_downloaded,
            "download_size_label": _enhancer_size_label("smart", smart_repo, smart_revision, weights_present),
            "unavailable": smart_unavailable(platform_key=sys.platform, budget_bytes=budget),
        }
    return contract


def _gpu_budget_bytes() -> int | None:
    """Return this machine's accelerator memory in bytes (a card's whole memory), or ``None`` when unknown."""
    budget = memory_budget()
    return budget.full_gpu_bytes if budget is not None else None


def build_models_response(
    web_config: WebUiConfig,
    *,
    token_source: str | None,
    image_defaults_for: Callable[[str, WebUiConfig], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build the models inventory payload from the inventory discovered with the Web UI config.

    Args:
        web_config: The Web UI config, including its discovered model inventory.
        token_source: Where the Hugging Face token comes from (an environment variable name or ``"saved"``), if any.
        image_defaults_for: Resolves one image model's bootstrap defaults; only its ``supports_quantize`` is used.
    """
    data_dir = Path(web_config.data_dir)
    image_defaults_for = image_defaults_for or _build_image_bootstrap_defaults
    # Quantize levels only shape memory estimates, so skip resolving them where there is no budget (no GPU found).
    image_defaults = {entry.name: image_defaults_for(entry.name, web_config) for entry in web_config.image_inventory} if memory_budget() else {}
    find_local_dir = functools.cache(find_local_model_dir)
    status = _status_resolver(web_config, image_defaults, find_local_dir)
    inventory = (*web_config.image_inventory, *web_config.video_inventory)
    delete_info = _delete_info_resolver(data_dir / "models", find_local_dir, inventory=inventory)
    disk_size = _disk_size_resolver(data_dir / "models", listed={entry.name for entry in inventory}, inventory=inventory)
    download_needed = _download_needed_resolver(web_config)
    lora_entries = list_loras(data_dir)
    lora_details = installed_details(Path(web_config.loras_dir), [lora.name for lora in lora_entries])
    loras = [{"name": lora.name, "file_size_mb": lora.file_size_mb, "size_label": f"{lora.file_size_mb} MB", **lora_details[lora.name]} for lora in lora_entries]
    image_rows = [
        {
            "name": entry.name,
            "label": model_display_name(entry.name),
            "family": entry.family,
            "size_label": entry.size or "Unknown",
            "source": entry.source,
            "stored_quant": _stored_quant_payload(entry),
            **status(entry, "image"),
            "delete": delete_info(entry),
            "disk_size_label": disk_size(entry),
        }
        for entry in web_config.image_inventory
    ] + _seedvr2_model_rows(web_config.seedvr2, Path(web_config.models_dir))
    video_rows = [
        {
            "name": entry.name,
            "label": model_display_name(entry.name),
            "family": entry.family,
            "supports_i2v": entry.supports_i2v,
            "source": entry.source,
            "converted_bits": _converted_bits(entry),
            **status(entry, "video"),
            "delete": delete_info(entry),
            "disk_size_label": disk_size(entry),
        }
        for entry in web_config.video_inventory
    ]
    licences = load_licences()
    seedvr2_model = web_config.seedvr2.tier.model if web_config.seedvr2 is not None else None
    for row in (*image_rows, *video_rows):
        row["download_needed"] = download_needed(KIND_MODEL, row["name"], row["downloaded"])
        # The SeedVR2 row is named by tier and weights format ("seedvr2-7b@q8"); its licence is looked up by the tier.
        row["licences"] = licence_payload(licences, seedvr2_model if row["family"] == "seedvr2" and seedvr2_model else row["name"])
    return {
        "models_dir": web_config.models_dir,
        "loras_dir": web_config.loras_dir,
        "image_models": image_rows,
        "video_models": video_rows,
        "audio_models": audio_inventory_rows(web_config.app_config, memory_budget()),
        "enhancer_models": _enhancer_model_rows(web_config.app_config),
        "background_removal": _background_removal_row(),
        "other_downloads": _other_downloads_payload(web_config),
        "loras": loras,
        "stored_quants_supported": supports_stored_quants(),
        "huggingface_token_source": token_source,
    }


def _download_needed_resolver(web_config: WebUiConfig) -> Callable[[str, str, bool | None], bool]:
    """Return a resolver for each model row's ``download_needed``: whether anything is still to be downloaded.

    The answer comes from what is on disk only (no network, no backend import). One row that cannot be planned
    warns and reads as not needing a download, like an unreadable status.
    """

    def _needed(kind: str, name: str, downloaded: bool | None) -> bool:
        try:
            return row_download_needed(kind, name, web_config, downloaded=downloaded)
        except Exception as exc:  # noqa: BLE001 - one unreadable row must not break the whole listing
            warnings.warn(f"Could not determine whether '{name}' needs a download: {exc}", stacklevel=2)
            return False

    return _needed


def _seedvr2_model_rows(setup: SeedVR2Setup | None, models_dir: Path) -> list[dict[str, Any]]:
    """Return the Models-page row for the SeedVR2 tier this machine uses, or no rows where SeedVR2 is off.

    The row has the shape of an image model's, plus its weights folder's disk use and the size of the first-use
    download, which the page shows in the not-downloaded tooltip and the delete confirmation.
    """
    if setup is None:
        return []
    model = setup.tier.model
    target = seedvr2_delete_target(model, models_dir, setup.weights)
    return [
        {
            "name": seedvr2_row_name(model, setup.weights),
            "label": seedvr2_tier_label(model, setup.weights),
            "family": "seedvr2",
            "size_label": model.removeprefix("seedvr2-"),
            "source": "seedvr2",
            "stored_quant": None,
            "downloaded": setup.downloaded,
            "memory": None,
            "delete": {"kind": target.kind, "repo_id": target.repo_id, "linked_by": [], "stored_quants": []} if target is not None else None,
            "disk_size_label": disk_size_label(directory_bytes(target.path)) if target is not None else None,
            "download_size_label": model_download_size_label(model, sys.platform),
        }
    ]


def _enhancer_model_rows(
    app_config: dict[str, Any],
    *,
    weights_present: Callable[[str, str | None], bool] = enhancer_weights_present,
    budget_bytes: Callable[[], int | None] | None = None,
    present: Callable[[DownloadTarget], bool] = target_present_offline,
) -> list[dict[str, Any]]:
    """Return one Models-page row per configured enhancer tier, with its disk use, whether it can be deleted and whether it needs a download.

    Args:
        weights_present: Tells whether a model's main weights are on disk, which hides the download size.
        budget_bytes: Returns the machine's accelerator memory, for Smart's ``unavailable`` reason.
        present: Tells whether a download target is fully on disk without using the network; a row is downloaded when its whole plan is.
    """
    rows = []
    licences = load_licences()
    for tier, (repo, revision) in configured_enhancer_models(app_config, platform_key=sys.platform).items():
        target = enhancer_delete_target(repo)
        disk_bytes = repo_disk_bytes(target.path) if target is not None else 0
        unavailable = smart_unavailable(platform_key=sys.platform, budget_bytes=(budget_bytes or _gpu_budget_bytes)()) if tier == "smart" else None
        missing = _enhancer_plan_missing(tier, repo, revision, present)
        rows.append(
            {
                "tier": tier,
                "repo": repo,
                "revision": revision,
                "downloaded": missing is False,
                "disk_size_label": disk_size_label(disk_bytes) if disk_bytes else None,
                "download_size_label": _enhancer_size_label(tier, repo, revision, weights_present) if tier in ENHANCER_TIERS else None,
                "unavailable": unavailable,
                "deletable": target is not None,
                "download_needed": bool(missing) and not unavailable,
                "licences": licence_payload(licences, enhancer_model_id(tier)),
            }
        )
    return rows


def _enhancer_plan_missing(tier: str, repo: str, revision: str | None, present: Callable[[DownloadTarget], bool]) -> bool | None:
    """Return whether the enhancer model still has files to download, or ``None`` (with a warning) when its plan cannot be made."""
    try:
        return enhancer_download_needed(repo, revision, unavailable=None, present=present)
    except Exception as exc:  # noqa: BLE001 - one unreadable row must not break the whole listing
        warnings.warn(f"Could not determine whether the '{tier}' enhancer model needs a download: {exc}", stacklevel=2)
        return None


def _background_removal_row(*, present: Callable[[DownloadTarget], bool] = target_present_offline) -> dict[str, Any]:
    """Return the Models-page row of the background removal models (BiRefNet and ViTMatte), which are downloaded, listed and deleted together.

    Args:
        present: Tells whether a download target is fully on disk without using the network.
    """
    target = matte_delete_target()
    disk_bytes = sum(repo_disk_bytes(huggingface_cache_repo_dir(repo_id)) for repo_id in target.repo_ids) if target is not None else 0
    needed = matte_download_needed(present=present)
    return {
        "name": MATTE_ROW_NAME,
        "label": model_display_name(MATTE_LICENCE_MODEL),
        "downloaded": not needed,
        "disk_size_label": disk_size_label(disk_bytes) if disk_bytes else None,
        "download_size_label": model_download_size_label(MATTE_LICENCE_MODEL, sys.platform),
        "deletable": target is not None,
        "download_needed": needed,
        "licences": licence_payload(load_licences(), MATTE_LICENCE_MODEL),
    }


def find_other_downloads(web_config: WebUiConfig, *, cache_dir: Path | None = None) -> tuple[CachedRepo, ...]:
    """Return the model repos in the HuggingFace cache that nothing on the Models page uses.

    Used means a model of this platform declares it or an alias or the custom enhancer model loads it (see
    :func:`used_repo_ids`), or an installed model links into it.
    """
    cache_dir = cache_dir or huggingface_cache_dir()
    used = used_repo_ids((*web_config.image_inventory, *web_config.video_inventory), web_config.app_config, platform_key=sys.platform)
    linked = cache_repos_linked_from(Path(web_config.models_dir), cache_dir)
    return tuple(repo for repo in cached_model_repos(cache_dir) if repo.repo_id.casefold() not in used and repo.path.name not in linked)


def _other_downloads_payload(web_config: WebUiConfig) -> dict[str, Any]:
    """Describe the unused HuggingFace downloads and the shared files nothing links to, for the Models page."""
    cache_dir = huggingface_cache_dir()
    stranded = stranded_shared_files(cache_dir)
    return {
        "cache_dir": str(cache_dir),
        "repos": [{"repo_id": repo.repo_id, "size_label": disk_size_label(repo.freed_bytes)} for repo in find_other_downloads(web_config, cache_dir=cache_dir)],
        "stranded": {"count": len(stranded), "size_label": disk_size_label(sum(stranded.values()))} if stranded else None,
    }


def _stored_quant_payload(entry: ImageInventoryEntry) -> dict[str, Any] | None:
    """Describe an installed stored quant (its base model and bits), or ``None`` for other models."""
    stored = stored_quant_of(entry)
    return None if stored is None else {"base_model": stored[0], "bits": stored[1]}


def _video_row_version(entry: VideoInventoryEntry | None) -> str | None:
    """Return the LTX version (``"2.3"`` or ``"2.5"``) of an LTX video model, or ``None`` for other video models."""
    if entry is None or entry.family != "ltx":
        return None
    return ltx_model_version(entry.name, entry.resolved_path)


def _converted_bits(entry: VideoInventoryEntry) -> int | None:
    """Return the quantize level a converted LTX or H3 checkpoint was stored at, or ``None`` for other video models."""
    if entry.source != "installed":
        return None
    folder = Path(entry.resolved_path)
    manifest = read_converted_ltx(folder)
    if manifest is not None:
        return manifest["bits"]
    h3 = read_converted_h3(folder)
    return None if h3 is None else CONVERTED_H3_STORAGES[h3["storage"]]


def _status_resolver(
    web_config: WebUiConfig,
    image_model_defaults: dict[str, dict[str, Any]],
    find_local_dir: Callable[[str], Path | None] | None = None,
    *,
    instant_sources_count: bool = False,
) -> Callable[[ImageInventoryEntry | VideoInventoryEntry | None, str], dict[str, Any]]:
    """Return a per-request resolver for each model's ``downloaded``/``memory`` fields.

    Image quantize levels come from the same bootstrap defaults that drive the workspace quantize picker, and
    download lookups are memoised for the request (LTX MLX models share one Gemma text-encoder lookup).

    With *instant_sources_count*, a model built on first use (Ideogram 4 Instant, MOSS-Image) that is not built yet reads as downloaded once all
    its sources are on disk (the first job builds the folder from them).
    The Models page leaves it off so a row shows it still has to be built. Its memory answer counts the sources either way
    (:func:`~zvisiongenerator.web.model_status.nothing_to_download`), so it never says a download is needed that is not.
    """
    budget = memory_budget()
    find_local_dir = find_local_dir or functools.cache(find_local_model_dir)

    def _status(entry: ImageInventoryEntry | VideoInventoryEntry | None, kind: str) -> dict[str, Any]:
        if entry is None:
            return dict(_UNKNOWN_STATUS)
        quantize_options = _image_quantize_levels(web_config, image_model_defaults.get(entry.name, {})) if kind == "image" else ()
        try:
            downloaded = model_downloaded(
                entry.resolved_path,
                kind=kind,
                family=entry.family if kind == "video" else None,
                model_name=entry.name,
                app_config=web_config.app_config,
                find_local_dir=find_local_dir,
            )
            nothing_left = nothing_to_download(entry.resolved_path, downloaded=downloaded)
            return {
                "downloaded": nothing_left if instant_sources_count else downloaded,
                "memory": _reference_memory(entry, kind, quantize_options, budget, nothing_left, find_local_dir),
            }
        except Exception as exc:  # noqa: BLE001 - one unreadable model must not break the whole listing
            warnings.warn(f"Could not determine status for model '{entry.name}': {exc}", stacklevel=2)
            return dict(_UNKNOWN_STATUS)

    return _status


def _reference_memory(
    entry: ImageInventoryEntry | VideoInventoryEntry,
    kind: str,
    quantize_options: tuple[int, ...],
    budget: MemoryBudget | None,
    downloaded: bool | None,
    find_local_dir: Callable[[str], Path | None],
) -> dict[str, Any] | None:
    """Return a listed model's memory answer for its reference job, or ``None`` when it has none.

    The reference job is a 1024x1024 image with no references and no LoRAs, or a 5 s clip at 768x448 (text to video, Low memory
    on). An image answer carries a row per quantize level and is judged at the default level (unquantized, or the one a stored
    quant is saved at), so the picker reads the row of the level it selected and the Models page the answer itself. The weights
    come from the files or the shipped table, never the Hub, so the listing stays fast and offline.

    One model that cannot be judged warns and reads as unknown instead of breaking the listing.
    """
    try:
        if kind == "image":
            return reference_image_memory(entry.name, entry.resolved_path, levels=quantize_options, budget=budget, downloaded=downloaded, find_local_dir=find_local_dir)
        return reference_video_memory(entry.name, entry.resolved_path, entry.family, budget=budget, downloaded=downloaded, find_local_dir=find_local_dir)
    except Exception as exc:  # noqa: BLE001 - one unreadable model must not break the whole listing
        warnings.warn(f"Could not judge the memory of model '{entry.name}': {exc}", stacklevel=2)
        return None


def _delete_info_resolver(
    models_dir: Path,
    find_local_dir: Callable[[str], Path | None] = find_local_model_dir,
    *,
    inventory: tuple[ImageInventoryEntry | VideoInventoryEntry, ...] = (),
) -> Callable[[ImageInventoryEntry | VideoInventoryEntry], dict[str, Any] | None]:
    """Return a resolver for each model's ``delete`` field: what deleting it removes, or ``None`` when it cannot be deleted.

    HuggingFace downloads list the installed models linking into them (``linked_by``), since deleting the download
    breaks those models.
    """

    def _delete_info(entry: ImageInventoryEntry | VideoInventoryEntry) -> dict[str, Any] | None:
        target = model_delete_target(entry, models_dir, find_local_dir=find_local_dir, **delete_scope(entry, inventory, models_dir=models_dir, platform_key=sys.platform))
        if target is None or not target.on_disk:
            return None
        linked_by = list(installed_models_linking_to(target.path, models_dir)) if target.kind == "huggingface" else []
        stored_quants = [path.name for path in ((target.path, *target.stored_quants) if target.kind == "copy" else target.stored_quants)]
        # Only a model built on first use has companion repos on an installed row: the sources it is built from.
        source_repos = list(target.companion_repos) if target.kind == "installed" else []
        info = {"kind": target.kind, "repo_id": target.repo_id, "linked_by": linked_by, "stored_quants": stored_quants, "source_repos": source_repos}
        return {**info, "shared_with": list(target.shared_with)} if target.kind == "copy" else info

    return _delete_info


def _disk_size_resolver(
    models_dir: Path, *, listed: set[str], inventory: tuple[ImageInventoryEntry | VideoInventoryEntry, ...] = ()
) -> Callable[[ImageInventoryEntry | VideoInventoryEntry], str | None]:
    """Return a resolver for each model's ``disk_size_label``: the disk its files use, or ``None`` when nothing is on disk.

    An installed model counts its folder (not the HuggingFace files it links to), an alias its HuggingFace download
    with the companion repos deleting it frees. A model built on first use that is not built yet counts the source repos that
    deleting it frees, and the hidden folder its build downloads into (see :func:`built_downloads_freed_with`). Either way
    the repos are the ones of :func:`freed_repo_ids`, so the size shown is what a delete frees. Stored quants count with
    their model unless they are rows of their own (in *listed*).
    """

    def _disk_size(entry: ImageInventoryEntry | VideoInventoryEntry) -> str | None:
        stored_quants = [path for path in stored_quant_dirs_for(models_dir, entry.name) if path.name not in listed]
        local = [*stored_quants, *built_downloads_freed_with(entry, models_dir=models_dir)]
        hub: list[Path] = []
        if entry.source == "installed":
            local.append(models_dir / entry.name)
        else:
            repo = parse_huggingface_repo_reference(entry.resolved_path)
            repo_ids = (*((repo.repo_id,) if repo is not None else ()), *freed_repo_ids(entry, inventory, models_dir=models_dir, platform_key=sys.platform))
            hub = [huggingface_cache_repo_dir(repo_id) for repo_id in repo_ids]
        total = sum(directory_bytes(path) for path in local) + sum(repo_disk_bytes(path) for path in hub)
        return disk_size_label(total) if total else None

    return _disk_size


def _image_quantize_levels(web_config: WebUiConfig, capabilities: dict[str, Any]) -> tuple[int, ...]:
    """Return the quantize levels offered for an image model: one rule for the picker and the memory estimates."""
    return tuple(web_config.quantize_options) if capabilities.get("supports_quantize", True) else ()


def _resolve_image_bootstrap_dimensions(app_config: dict[str, Any], ratio: str, size: str) -> dict[str, int]:
    dims = app_config.get("sizes", {}).get(ratio, {}).get(size, {})
    return {
        "width": dims.get("width", 1024),
        "height": dims.get("height", 1024),
    }


def _dimension_is_supported(value: int, *, minimum: int, maximum: int | None, step: int) -> bool:
    return value >= minimum and (maximum is None or value <= maximum) and value % step == 0


def _is_supported_image_preset(app_config: dict[str, Any], ratio: str, size: str, defaults: dict[str, Any]) -> bool:
    dims = _resolve_image_bootstrap_dimensions(app_config, ratio, size)
    minimum = int(defaults.get("dimension_min", 16))
    maximum = defaults.get("dimension_max", None)
    step = int(defaults.get("dimension_step", 16))
    return _dimension_is_supported(dims["width"], minimum=minimum, maximum=maximum, step=step) and _dimension_is_supported(dims["height"], minimum=minimum, maximum=maximum, step=step)


def _pick_supported_image_bootstrap_preset(web_config: WebUiConfig, defaults: dict[str, Any], preferred_ratio: str, preferred_size: str) -> tuple[str, str]:
    app_config = web_config.app_config
    ratios = list(getattr(web_config, "image_ratios", ()))
    if preferred_ratio in ratios:
        ratio_candidates = [preferred_ratio, *[ratio for ratio in ratios if ratio != preferred_ratio]]
    else:
        ratio_candidates = ratios

    for ratio in ratio_candidates:
        size_options = list(getattr(web_config, "image_size_options", {}).get(ratio, ()))
        if not size_options:
            continue
        if ratio == preferred_ratio and preferred_size in size_options:
            preferred_index = size_options.index(preferred_size)
            candidate_indices = [preferred_index]
            for offset in range(1, len(size_options)):
                lower = preferred_index - offset
                upper = preferred_index + offset
                if lower >= 0:
                    candidate_indices.append(lower)
                if upper < len(size_options):
                    candidate_indices.append(upper)
            ordered_sizes = [size_options[index] for index in candidate_indices]
        else:
            ordered_sizes = size_options

        for size in ordered_sizes:
            if _is_supported_image_preset(app_config, ratio, size, defaults):
                return ratio, size

    return preferred_ratio, preferred_size


def _known_family(family: object) -> str | None:
    """Return a detected model family, or None when detection could not name one."""
    return family if isinstance(family, str) and family and family != "unknown" else None


def _resolve_video_bootstrap_family(app_config: dict[str, Any], family: str | None) -> str:
    if family and family != "unknown":
        return family
    video_presets = app_config.get("video_model_presets", {})
    if "ltx" in video_presets:
        return "ltx"
    return next(iter(video_presets), "ltx")


def _default_video_max_steps(app_config: dict[str, Any], family: str) -> int | None:
    value = app_config.get("video_model_presets", {}).get(family, {}).get("default_steps")
    return value if isinstance(value, int) else None


def _image_bootstrap_postprocess() -> dict[str, Any]:
    return dict(_IMAGE_BOOTSTRAP_POSTPROCESS)


def _image_bootstrap_upscale(sharpen: bool) -> dict[str, Any]:
    """Return the image upscale bootstrap with the model's default pre-sharpen."""
    return {**_IMAGE_BOOTSTRAP_UPSCALE, "sharpen": sharpen}


def _video_bootstrap_upscale() -> dict[str, Any]:
    return dict(_VIDEO_BOOTSTRAP_UPSCALE)


def _lora_rows(web_config: WebUiConfig) -> list[dict[str, Any]]:
    """Return one ``{name, path, family, size_variant, curated_id, title, trigger, trigger_source, source, hub, size_bytes, size_label}`` row per LoRA."""
    families = lookup_lora_families(web_config.loras_dir, web_config.lora_options)
    details = installed_details(Path(web_config.loras_dir), web_config.lora_options)
    return [
        {
            "name": name,
            "path": str(Path(web_config.loras_dir) / f"{name}.safetensors"),
            "family": families[name].family,
            "size_variant": families[name].size_variant,
            **details[name],
        }
        for name in web_config.lora_options
    ]


def _build_image_bootstrap_defaults(model_name: str, web_config: WebUiConfig) -> dict[str, Any]:
    app_config = web_config.app_config
    preferred_ratio, preferred_size = resolve_image_ratio_size_defaults(web_config)
    family: str | None = None
    size_variant: str | None = None
    try:
        model_info = declared_image_model(model_name) or detect_image_model(resolve_model_path(model_name, aliases=alias_map(app_config), platform_key=sys.platform))
        defaults = resolve_defaults(model_info, app_config, {}, get_backend_name())
        family = _known_family(model_info.family)
        size_variant = model_info.size
        enhance_max_words = resolve_enhance_ceiling(app_config, family=model_info.family, mode="image")
    except Exception:
        enhance_max_words = resolve_enhance_ceiling(app_config, family=None, mode="image")
        defaults = {
            "steps": app_config.get("generation", {}).get("default_steps", 10),
            "guidance": app_config.get("generation", {}).get("default_guidance", 3.5),
            "scheduler": None,
            "supports_negative_prompt": False,
            "supports_img2img": True,
            "supports_upscale": True,
            "supports_json_prompt": False,
            "supports_first_sigma": False,
            "supports_scheduler": True,
            "max_reference_images": 0,
            "supports_mask_edit": False,
            "dimension_min": 16,
            "dimension_max": None,
            "dimension_step": 16,
        }
    ratio, size = _pick_supported_image_bootstrap_preset(web_config, defaults, preferred_ratio, preferred_size)
    dims = _resolve_image_bootstrap_dimensions(app_config, ratio, size)
    return {
        "ratio": ratio,
        "size": size,
        "width": dims["width"],
        "height": dims["height"],
        "steps": defaults["steps"],
        "guidance": defaults["guidance"],
        "scheduler": defaults.get("scheduler"),
        "supports_negative_prompt": bool(defaults.get("supports_negative_prompt", False)),
        "supports_quantize": bool(_image_quantize_levels(web_config, defaults)),
        "quantize": None,
        "image_strength": _IMAGE_BOOTSTRAP_STRENGTH,
        "postprocess": _image_bootstrap_postprocess(),
        "upscale": _image_bootstrap_upscale(defaults.get("upscale_sharpen", True)),
        "supports_img2img": bool(defaults.get("supports_img2img", True)),
        "supports_upscale": bool(defaults.get("supports_upscale", True)),
        "supports_json_prompt": bool(defaults.get("supports_json_prompt", False)),
        "supports_first_sigma": bool(defaults.get("supports_first_sigma", False)),
        "supports_scheduler": bool(defaults.get("supports_scheduler", True)),
        "max_reference_images": int(defaults.get("max_reference_images", 0)),
        "supports_mask_edit": bool(defaults.get("supports_mask_edit", False)),
        "dimension_min": int(defaults.get("dimension_min", 16)),
        "dimension_max": defaults.get("dimension_max", None),
        "dimension_step": int(defaults.get("dimension_step", 16)),
        "enhance_max_words": enhance_max_words,
        "family": family,
        "size_variant": size_variant,
    }


def _build_video_bootstrap_defaults(model_name: str, web_config: WebUiConfig) -> dict[str, Any]:
    app_config = web_config.app_config
    ratio, size = resolve_video_ratio_size_defaults(web_config)
    supports_i2v = False
    fps = 24
    frame_alignment = 1
    detected_family: str | None = None
    try:
        resolved_model = resolve_model_path(model_name, aliases=alias_map(app_config), platform_key=sys.platform)
        model_info = detect_video_model(resolved_model)
        detected_family = _known_family(getattr(model_info, "family", None))
        family = _resolve_video_bootstrap_family(app_config, detected_family)
        supports_i2v = bool(getattr(model_info, "supports_i2v", False))
        fps_value = getattr(model_info, "default_fps", 24)
        fps = fps_value if isinstance(fps_value, int) else 24
        alignment_value = getattr(model_info, "frame_alignment", 1)
        frame_alignment = alignment_value if isinstance(alignment_value, int) and alignment_value > 0 else 1
    except Exception:
        family = _resolve_video_bootstrap_family(app_config, None)
    defaults = resolve_video_defaults(family, app_config, {"ratio": ratio, "size": size})
    described = video_family(app_config, detected_family) if detected_family else None
    capabilities = video_capabilities(app_config, detected_family) if detected_family else None
    frame_count = defaults["num_frames"]
    if described is not None:
        frame_count = align_frames(frame_count, described.frame_rule)
    frame_rule = described.frame_rule.to_json() if described is not None else {"alignment": frame_alignment, "offset": 1, "round": "nearest"}
    return {
        "ratio": defaults.get("ratio", ratio),
        "size": defaults.get("size", size),
        "steps": defaults["steps"],
        "width": defaults["width"],
        "height": defaults["height"],
        "frame_count": frame_count,
        "audio": True,
        "low_memory": True,
        "supports_i2v": supports_i2v,
        "max_reference_images": described.max_reference_images if described is not None else 0,
        "supports_quantize": False,
        "quantize": None,
        "max_steps": described.max_steps if described is not None else _default_video_max_steps(app_config, family),
        "fps": fps,
        "frame_rule": frame_rule,
        # A family the config does not describe keeps every capability but the opt-in last frame and audio track.
        "hidden_controls": hidden_video_controls(capabilities) if capabilities is not None else sorted((*END_FRAME_CONTROLS, *AUDIO_TRACK_CONTROLS)),
        "supports_extend": capabilities.extend if capabilities is not None else True,
        "supports_audio_track_upscale": capabilities.audio_track_upscale if capabilities is not None else True,
        "step_options": list(described.step_options) if described is not None and described.step_options else None,
        "extend_frame_step": extend_step(described),
        "upscale": _video_bootstrap_upscale(),
        "enhance_max_words": resolve_enhance_ceiling(app_config, family=family, mode="video"),
        "family": detected_family,
    }
