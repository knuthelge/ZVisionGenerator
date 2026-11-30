"""Read the facts about the built-in prompt-enhancer models (Fast and Smart) from the packaged model metadata."""

from __future__ import annotations

from typing import TYPE_CHECKING

from zvisiongenerator.downloads.declaration import model_targets, role_targets
from zvisiongenerator.utils.model_metadata import for_platform, model_entry

if TYPE_CHECKING:
    from zvisiongenerator.downloads.target import DownloadTarget

__all__ = ["ENHANCER_TIERS", "enhancer_model_id", "enhancer_processor_target", "enhancer_tier_models", "smart_unavailable"]

ENHANCER_TIERS = ("fast", "smart")
_GIB = 2**30


def enhancer_model_id(tier: str) -> str:
    """Return the id of the ``models`` entry of the prompt enhancer *tier*, which is also the model id of its licence records (``enhancer-fast``, ``enhancer-smart``)."""
    return f"enhancer-{tier}"


def enhancer_tier_models(*, platform_key: str) -> dict[str, tuple[str, str | None]]:
    """Return the built-in enhancer ``(repo, revision)`` per tier, ``fast`` and ``smart``, as the metadata declares them for *platform_key*."""
    models = {}
    for tier in ENHANCER_TIERS:
        target = model_targets(enhancer_model_id(tier), platform_key)[0][1]
        models[tier] = (target.repo_id, target.revision)
    return models


def enhancer_processor_target(repo: str, revision: str | None, *, platform_key: str) -> DownloadTarget | None:
    """Return the declared image-processor target of the enhancer model ``(repo, revision)``, or ``None`` when it has none.

    Only a built-in tier's own model carries one (Fast on Windows and Linux, whose repo ships no processor files); a custom
    repo, a local folder and a model that brings its own processor files never do.
    """
    for tier in ENHANCER_TIERS:
        pairs = model_targets(enhancer_model_id(tier), platform_key) or ()
        model = role_targets(pairs, "model")
        if model and (model[0].repo_id, model[0].revision) == (repo, revision):
            return next(iter(role_targets(pairs, "processor")), None)
    return None


def smart_unavailable(*, platform_key: str, budget_bytes: int | None) -> str | None:
    """Return why the Smart enhancer cannot run on this machine, or None when it can.

    Args:
        platform_key: Platform key such as ``darwin`` or ``win32``.
        budget_bytes: The accelerator memory (VRAM, or the GPU working set on Apple Silicon); ``None`` when unknown,
            which counts as unavailable.
    """
    if budget_bytes is None:
        return "Smart is not available on this machine."
    need = for_platform(model_entry(enhancer_model_id("smart"))["memory_gb"], platform_key)
    if budget_bytes < need * _GIB:
        return f"Needs about {need:g} GB of memory; this machine has {budget_bytes / _GIB:.0f} GB."
    return None
