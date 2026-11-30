"""Describe installed LoRA files: where each came from and which trigger text goes with it.

The trigger is read through ``utils/lora_triggers`` (the Triggers menu and the prompts written from an idea share it).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import quote

from zvisiongenerator.utils.curated_loras import LICENCES
from zvisiongenerator.utils.lora_sources import SOURCES, LoraSourceRow, LoraSources
from zvisiongenerator.utils.lora_triggers import installed_rows, lora_facts, lora_triggers
from zvisiongenerator.utils.model_files import disk_size_label
from zvisiongenerator.web.discover_hub import clean_repo_name
from zvisiongenerator.web.hub_client import HUB_ROOT

__all__ = ["INSTALLED_THUMBNAIL_ROUTE", "describe_installed", "installed_details"]

INSTALLED_THUMBNAIL_ROUTE = "/api/discover/installed-thumbnails"


def _hub_facts(name: str, row: LoraSourceRow) -> dict[str, Any]:
    """Return what the Installed tab shows of a Hugging Face download without a connection: the repository's name, author, download count, licence, link and preview picture."""
    return {
        "name": clean_repo_name(row.repo or name),
        "author": row.author,
        "downloads": row.downloads,
        "licence": row.licence,
        "licence_label": None if row.licence is None else LICENCES.get(row.licence, row.licence),
        "model_card_url": f"{HUB_ROOT}/{row.repo}",
        "thumbnail_url": f"{INSTALLED_THUMBNAIL_ROUTE}/{quote(name, safe='')}?v={int(row.downloaded_at)}" if row.has_image else None,
    }


def describe_installed(loras_dir: Path, names: Sequence[str], rows: Mapping[str, LoraSourceRow]) -> dict[str, dict[str, Any]]:
    """Return, for each LoRA in *names*, ``{"curated_id", "title", "trigger", "trigger_source", "source", "hub", "size_bytes", "size_label"}``.

    ``title`` is the name to show: the curated entry's, or the repository's name for a Hugging Face download, else None.

    ``source`` is None for a file the app did not download; otherwise ``{"repo", "revision", "file", "sha256",
    "curated_id"}`` as recorded when it was downloaded. ``hub`` holds the facts kept from a Hugging Face download that is
    not a curated entry (see :func:`_hub_facts`), else None. A stored row only counts while the file still has the size it
    was stored with.
    """
    facts = lora_facts(loras_dir, names, rows)
    triggers = lora_triggers(loras_dir, facts)
    described: dict[str, dict[str, Any]] = {}
    for name, fact in facts.items():
        size, row, curated = fact.size, fact.row, fact.curated
        trigger, origin = triggers[name]
        hub = _hub_facts(name, row) if row is not None and row.repo is not None and curated is None else None
        described[name] = {
            "curated_id": curated.id if curated is not None else None,
            "title": curated.display_name if curated is not None else None if hub is None else hub["name"],
            "trigger": trigger,
            "trigger_source": origin,
            "source": None if row is None or row.repo is None else {"repo": row.repo, "revision": row.revision, "file": row.file, "sha256": row.sha256, "curated_id": row.curated_id},
            "hub": hub,
            "size_bytes": size,
            "size_label": None if size is None else disk_size_label(size),
        }
    return described


def installed_details(loras_dir: Path, names: Sequence[str], *, sources: LoraSources = SOURCES) -> dict[str, dict[str, Any]]:
    """Return :func:`describe_installed` for *names*, reading their stored rows from *sources*.

    The stored rows only add to what a listing shows: when they cannot be read, every LoRA is described without them.
    """
    return describe_installed(loras_dir, names, installed_rows(names, sources=sources))
