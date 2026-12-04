"""Converted MiniMax H3 folders on Windows/Linux: write one from a fine-tune.

A converted folder is a folded 4-bit copy of the fine-tune's transformer, in the layout of stock's ``h3@q4``, plus the
folder manifest (:mod:`zvisiongenerator.utils.h3_converted`), written last. Every other component (text encoder,
VAEs, schedulers, the latent upscaler) comes from the stock repository at load time, without stock's transformer.
The turbo LoRA is merged into the copy unless the checkpoint is already step-distilled, so a converted model never
gets it at run time.

A fine-tune of the reference (Ref2VA) transformer converts with ``reference=True``: it is built exactly like the Ref2VA
copy (:func:`ensure_ref2va_copy`), with the reference turbo LoRA at the reference strength and fold keys for the
reference schedules, and its manifest records the ``reference`` partition. The Ref2VA copy is stock's Ref2VA transformer
built that way, kept as ``h3@ref2va-q4`` and used by stock H3 for a job with reference images.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from zvisiongenerator.backends.cuda.video.h3 import lora as h3_lora
from zvisiongenerator.backends.cuda.video.h3 import stored_copy
from zvisiongenerator.backends.cuda.video.h3.sources import resolve_base_files
from zvisiongenerator.backends.cuda.video.runtime import configure_torch_runtime
from zvisiongenerator.converters.convert_target import Progress
from zvisiongenerator.converters.h3_checkpoint import diffusers_tensors, inspect_h3, stock_time_embedder
from zvisiongenerator.utils.h3_converted import PARTITION_NORMAL, PARTITION_REFERENCE, write_converted_h3
from zvisiongenerator.utils.h3_preset import h3_preset, reference_preset
from zvisiongenerator.utils.hf_snapshot import snapshot_download as hub_snapshot_download
from zvisiongenerator.utils.hf_snapshot import snapshot_file
from zvisiongenerator.utils.stored_quant import ensure_stored_copy, file_identities, reference_copy_name

if TYPE_CHECKING:
    from zvisiongenerator.converters.h3_checkpoint import H3Checkpoint
    from zvisiongenerator.downloads.target import HubFiles
    from zvisiongenerator.utils.h3_preset import H3Preset

__all__ = ["STORAGE", "convert", "ensure_ref2va_copy", "write_converted"]

STORAGE = "nf4-folded"

Report = Callable[[str, int, int], None]


def convert(checkpoint: H3Checkpoint, target: Path, *, turbo: bool, config: dict[str, Any], report: Report, reference: bool) -> None:
    """Write the converted folder of *checkpoint* into *target* on this machine's GPU.

    With *reference* the checkpoint is a fine-tune of the reference (Ref2VA) transformer: it is built with the reference
    preset (its turbo LoRA and strength, its schedules) and recorded as the ``reference`` partition.

    Raises:
        RuntimeError: When there is no usable NVIDIA GPU, or a base file can't be downloaded.
    """
    import torch

    from zvisiongenerator.backends.cuda.driver import require_cuda

    require_cuda(torch, "Converting a MiniMax H3 checkpoint on Windows and Linux")
    configure_torch_runtime(torch)  # as the backend runs stock's copy build, so the tables match
    preset = h3_preset(config, sys.platform)
    if reference:
        preset = reference_preset(preset)
    report("download", 0, 1)
    files = resolve_base_files(preset, lora=not turbo)  # fetches and checks the turbo LoRA before the write starts
    time_embedder = stock_time_embedder(preset.repo, preset.revision) if checkpoint.curve_rank is not None else None
    write_converted(
        checkpoint,
        target,
        preset=preset,
        repo_dir=files.repo_dir,
        lora=None if turbo else preset.lora,
        time_embedder=time_embedder,
        device=torch.device("cuda"),
        report=report,
        partition=PARTITION_REFERENCE if reference else PARTITION_NORMAL,
    )
    print("Note: keep the checkpoint; the folder holds a 4-bit copy tied to this version's H3 settings, and a change to them asks for converting again.")


def write_converted(
    checkpoint: H3Checkpoint,
    target: Path,
    *,
    preset: H3Preset,
    repo_dir: Path,
    lora: HubFiles | None,
    time_embedder: dict[str, Any] | None,
    device: Any,
    report: Report,
    partition: str,
) -> None:
    """Write the converted folder of *checkpoint* into the new folder *target*.

    Args:
        checkpoint: The checked checkpoint.
        target: The folder to write (a partial folder; the caller moves it into place).
        preset: The H3 preset, already the reference preset for the reference partition: its schedules decide the fold keys, its turbo scale the merge.
        repo_dir: The stock repository (its transformer config and schedulers are read).
        lora: The turbo LoRA to merge, which the manifest names (``preset.lora`` for a normal fine-tune, ``preset.reference_lora`` for the reference partition), or ``None`` for an already step-distilled checkpoint.
        time_embedder: Stock's time embedder, which un-prunes a pruned checkpoint.
        device: The CUDA device weights are decoded and packed on.
        report: Called with ``(stage, done, total)`` as the conversion advances.
        partition: The partition the manifest records (``normal`` or ``reference``).
    """
    from zvisiongenerator.backends.cuda.video.h3 import adaln

    config = json.loads((repo_dir / "transformer" / "config.json").read_text(encoding="utf-8"))
    keys = adaln.fold_keys(preset.schedules, repo_dir)
    turbo = (h3_lora.load_pairs(snapshot_file(lora, hub_snapshot_download)), preset.lora_scale) if lora is not None else None

    def tensors(wanted: Callable[[str], bool] | None) -> Any:
        progress = (lambda done, total: report("transformer", done, total)) if wanted is None else None
        return diffusers_tensors(checkpoint, wanted, device=device, progress=progress, time_embedder=time_embedder)

    stored_copy.write_folded(tensors, config, turbo, keys, target, device, label=checkpoint.path.name)
    write_converted_h3(
        target,
        {
            "storage": STORAGE,
            "partition": partition,
            "turbo": "merged" if turbo is not None else "distilled",
            "turbo_lora": f"{lora.repo_id}@{lora.revision}/{lora.files[0]}" if turbo is not None else None,
            "copy": stored_copy.copy_settings(preset.lora_scale if turbo is not None else None, keys),
            "pruned_rank": checkpoint.curve_rank,
            "source": checkpoint.path.name,
            "source_bytes": sum(path.stat().st_size for path in checkpoint.files),
        },
    )


def ensure_ref2va_copy(models_dir: Path, preset: H3Preset, device: Any) -> Path:
    """Return the Ref2VA copy ``<models_dir>/h3@ref2va-q4``, writing it first when it is missing or not current.

    The copy is stock's Ref2VA transformer with its turbo LoRA merged, folded for every schedule of *preset*, in the layout of
    a converted folder, so the backend loads it as one. It is written once and flushed to disk; a changed checkpoint, LoRA,
    schedule, turbo strength or NF4 serialization writes it again.

    Args:
        models_dir: The models folder.
        preset: The H3 preset as a reference job runs it (:func:`~zvisiongenerator.utils.h3_preset.reference_preset`); its ``reference_transformer`` and ``reference_lora`` are the sources.
        device: The CUDA device weights are decoded and packed on.

    Raises:
        RuntimeError: If a source file can't be downloaded, or the write fails.
    """
    transformer_file = snapshot_file(preset.reference_transformer, hub_snapshot_download)
    lora_file = snapshot_file(preset.reference_lora, hub_snapshot_download)
    repo_dir = resolve_base_files(preset).repo_dir
    from zvisiongenerator.backends.cuda.video.h3 import adaln

    manifest = {
        "source": file_identities([transformer_file]),
        "lora": file_identities([lora_file]),
        "copy": stored_copy.copy_settings(preset.lora_scale, adaln.fold_keys(preset.schedules, repo_dir)),
    }

    def write(target: Path) -> None:
        print("Preparing the MiniMax H3 reference model, once (a few minutes).", flush=True)
        write_converted(
            inspect_h3(transformer_file),
            target,
            preset=preset,
            repo_dir=repo_dir,
            lora=preset.reference_lora,
            time_embedder=stock_time_embedder(preset.repo, preset.revision),
            device=device,
            report=Progress(),
            partition=PARTITION_REFERENCE,
        )
        print("The MiniMax H3 reference model is ready.", flush=True)

    return ensure_stored_copy(models_dir / reference_copy_name("h3", 4), manifest, write, flush=True)
