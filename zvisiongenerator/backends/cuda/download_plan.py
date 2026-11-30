"""Plan the Hugging Face downloads of the Windows and Linux (diffusers, transformers) image, video and enhancer backends without loading them.

Nothing heavy is imported at module level: no torch, diffusers or transformers.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.downloads.hub_access import describe_refusal
from zvisiongenerator.downloads.target import DownloadTarget
from zvisiongenerator.utils.paths import parse_huggingface_repo_reference, split_huggingface_revision

if TYPE_CHECKING:
    from zvisiongenerator.downloads.target import HubFiles
    from zvisiongenerator.utils.h3_preset import H3Preset

__all__ = [
    "DIFFUSERS_IGNORE",
    "DIFFUSERS_ROOT_FILES",
    "TRANSFORMERS_ALLOW_PATTERNS",
    "enhancer_download_plan",
    "h3_download_plan",
    "image_download_plan",
    "video_download_plan",
]

# Root files ``DiffusionPipeline.download`` keeps (diffusers 0.42 ``pipeline_utils.py``: the scheduler, config and model
# index names plus ``TRANSFORMERS_COMPONENT_AUX_FILES``).
DIFFUSERS_ROOT_FILES: tuple[str, ...] = (
    "config.json",
    "scheduler_config.json",
    "chat_template.jinja",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)

_PRECISION_VARIANTS = ("fp16", "bf16", "fp32", "fp8")
# Weight formats and precision variants the diffusers loaders do not use (they load plain safetensors).
DIFFUSERS_IGNORE: tuple[str, ...] = (
    "*.bin",
    "*.pth",
    "*.ckpt",
    "*.onnx",
    "*.msgpack",
    "*.h5",
    *(pattern for variant in _PRECISION_VARIANTS for pattern in (f"*.{variant}.safetensors", f"*.{variant}-*.safetensors", f"*.{variant}.safetensors.index.json")),
)

# Files ``AutoTokenizer`` and ``AutoModelForCausalLM`` read from a prompt-enhancer repo.
TRANSFORMERS_ALLOW_PATTERNS: tuple[str, ...] = ("*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "tokenizer*")


def _read_hub_model_index(repo_id: str, revision: str | None) -> dict[str, Any]:
    """Return the parsed ``model_index.json`` of a Hub repo, from the local cache when present, else from the network."""
    from huggingface_hub import hf_hub_download

    from zvisiongenerator.utils.image_model_detect import _hf_hub_file

    path = _hf_hub_file(hf_hub_download, repo_id, "model_index.json", revision)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _component_folders(index: dict[str, Any]) -> list[str]:
    """Return the component folders of a diffusers ``model_index.json`` (entries naming a library and a class)."""
    return [name for name, value in index.items() if not name.startswith("_") and isinstance(value, list | tuple) and value and isinstance(value[0], str)]


def image_download_plan(
    model_ref: str,
    *,
    family: str,
    read_index: Callable[[str, str | None], dict[str, Any]] | None = None,
) -> tuple[DownloadTarget, ...]:
    """Return the download of the diffusers image model *model_ref*: the component folders its ``model_index.json`` names.

    The patterns follow what ``DiffusionPipeline.download`` fetches, so single-file checkpoints at the repo root
    (Klein's ``flux-2-klein-9b.safetensors``, Krea's ``turbo.safetensors``) and precision variants are left out.
    A local folder, a reference that is not a repo id, and an Ideogram 4 or MOSS-Image repo (both refused when loaded raw; their folders are built from pinned sources) need no download.

    Args:
        model_ref: A local path or a Hugging Face ``owner/repo[@revision]`` reference.
        family: The detected model family.
        read_index: Reads a repo's ``model_index.json`` as ``(repo_id, revision) -> dict``; defaults to the Hub (local cache first).

    Raises:
        RuntimeError: If the Hub refuses the repo (gated, no access or not found); the message says what to do.
        LookupError: If the repo's ``model_index.json`` cannot be read for any other reason.
    """
    reference = parse_huggingface_repo_reference(model_ref)
    if reference is None or Path(model_ref).expanduser().is_dir() or family in ("ideogram4", "moss"):
        return ()
    try:
        index = (read_index or _read_hub_model_index)(reference.repo_id, reference.revision)
    except Exception as exc:
        refusal = describe_refusal(exc, reference.repo_id)
        if refusal is not None:
            raise RuntimeError(refusal) from exc
        raise LookupError(f"Could not read model_index.json of '{reference.repo_id}': {exc}") from exc
    allow = ("model_index.json", *DIFFUSERS_ROOT_FILES, *(f"{folder}/*" for folder in _component_folders(index)))
    return (DownloadTarget(reference.repo_id, reference.revision, allow, DIFFUSERS_IGNORE),)


def video_download_plan(
    model_ref: str,
    *,
    family: str,
    transformer_source: tuple[str, str] | None = None,
    latent_upsampler: tuple[str, str] | None = None,
    upscale: bool = False,
    repo_ignore: Sequence[str] = (),
    text_encoder_bundled: bool = False,
    mlx_packs: Mapping[str, HubFiles] | None = None,
    mlx_text_encoder: str | None = None,
) -> tuple[DownloadTarget, ...]:
    """Return the downloads of the LTX diffusers model *model_ref*: the repo, the single-file transformer and the latent upsampler.

    The repo keeps the revision of *model_ref* and is downloaded without the *repo_ignore* patterns, the finished list the
    backend downloads with. The latent
    upsampler is part of the plan only for the two-stage *upscale*, and not when it lives in the model's own repo
    at the same revision. A local folder needs nothing.

    Args:
        model_ref: A local path or a Hugging Face ``owner/repo[@revision]`` reference.
        family: The model family (``ltx``).
        transformer_source: ``(repo_id[@revision], filename)`` of the single-file transformer, or ``None``.
        latent_upsampler: ``(repo_id[@revision], filename)`` of the latent upsampler weights, or ``None``.
        upscale: Whether the run uses the two-stage upscale.
        repo_ignore: The patterns the repo download skips (``ltx_load_options`` gives the finished list); none downloads the whole repo.
        text_encoder_bundled: Ignored (the macOS planner uses it to leave Gemma 3 out).
        mlx_packs: Ignored (macOS only).
        mlx_text_encoder: Ignored (macOS only).
    """
    del family, text_encoder_bundled, mlx_packs, mlx_text_encoder
    if Path(model_ref).expanduser().is_dir():
        return ()
    reference = parse_huggingface_repo_reference(model_ref)
    if reference is None:
        return ()
    repo_target = DownloadTarget(reference.repo_id, reference.revision, ignore_patterns=tuple(repo_ignore) or None)
    targets = [repo_target]
    if transformer_source:
        repo_id, revision = split_huggingface_revision(transformer_source[0])
        targets.append(DownloadTarget(repo_id, revision, allow_patterns=(transformer_source[1],)))
    if upscale and latent_upsampler:
        repo_id, revision = split_huggingface_revision(latent_upsampler[0])
        if (repo_id, revision) != (repo_target.repo_id, repo_target.revision):
            targets.append(DownloadTarget(repo_id, revision, allow_patterns=(latent_upsampler[1],)))
    return tuple(targets)


def h3_download_plan(
    model_ref: str,
    preset: H3Preset,
    *,
    upscale: bool = False,
    references: bool = False,
) -> tuple[DownloadTarget, ...]:
    """Return the downloads of the MiniMax H3 model *model_ref*: the repository, the text encoder and the turbo LoRA, plus the latent upscaler with *upscale*; with *references*, the Ref2VA files instead of the model's own.

    Each target is the ``(repo_id, revision, allow, ignore)`` the backend's own file resolution downloads with, so a
    target reads as present exactly when the backend finds its files without the network. A reference without a
    revision to the preset's repository takes the preset's revision; a local folder needs no repository download, except a
    converted one, which takes the stock repository's components (without its transformer) and no turbo LoRA. A run with
    *references* loads only the Ref2VA copy, a converted folder whatever the model picked, so its plan is the converted
    folder's plus the two Ref2VA files, and *model_ref* adds nothing.

    Args:
        model_ref: A local H3 folder or a Hugging Face ``owner/repo[@revision]`` reference.
        preset: The CUDA H3 preset.
        upscale: Whether the run upscales, which adds the latent upscaler's file.
        references: Whether the run has reference images, which replaces the model's own files with the converted folder's plan and adds the Ref2VA transformer and its turbo LoRA.
    """
    from zvisiongenerator.backends.cuda.video.h3.sources import base_repo_allow
    from zvisiongenerator.utils.h3_converted import read_converted_h3

    targets: list[DownloadTarget] = []
    local = Path(model_ref).expanduser()
    if not references and not local.is_dir() and parse_huggingface_repo_reference(model_ref) is not None:
        repo_id, revision = split_huggingface_revision(model_ref)
        if revision is None and repo_id == preset.repo:
            revision = preset.revision
        targets.append(DownloadTarget(repo_id, revision, preset.repo_allow, preset.repo_ignore))
    converted = references or (local.is_dir() and read_converted_h3(local) is not None)
    if converted:
        targets.append(DownloadTarget(preset.repo, preset.revision, base_repo_allow(preset), preset.repo_ignore))
    # A converted folder holds its turbo merge (or needs none), so it never needs the LoRA.
    targets.extend(DownloadTarget(files.repo_id, files.revision, files.files) for files in (preset.text_encoder, *(() if converted else (preset.lora,))))
    if upscale:
        upsampler = preset.latent_upsampler
        targets.append(DownloadTarget(upsampler.repo_id, upsampler.revision, upsampler.files))
    if references:
        targets.extend(DownloadTarget(files.repo_id, files.revision, files.files) for files in (preset.reference_transformer, preset.reference_lora))
    return tuple(targets)


def enhancer_download_plan(repo: str, revision: str | None, *, processor: DownloadTarget | None = None) -> tuple[DownloadTarget, ...]:
    """Return the download of the transformers prompt-enhancer model *repo*, then its declared *processor* target (a local folder needs none).

    Args:
        repo: A local folder or a Hugging Face repo id.
        revision: The revision of *repo*, or ``None``.
        processor: The declared image-processor target of a built-in model that ships none itself
            (``enhancer_processor_target`` gives it).
    """
    if Path(repo).expanduser().is_dir():
        return ()
    model = DownloadTarget(repo, revision, TRANSFORMERS_ALLOW_PATTERNS)
    return (model,) if processor is None else (model, processor)
