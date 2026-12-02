"""Build the Web UI's Remove background request: validate the body and describe the job a gallery image's cut-out runs."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from zvisiongenerator.cutout_runner import CutoutCheck
from zvisiongenerator.web.config import WebUiConfig
from zvisiongenerator.web.job_inputs import job_input
from zvisiongenerator.web.projects import folder_project

__all__ = ["cutout_job_context", "cutout_json_request"]


def cutout_json_request(body: Any) -> str:
    """Validate a ``POST /api/cutout`` or ``/api/cutout/plan`` body and return its asset ID.

    Raises:
        ValueError: If the body is not an object or the asset ID is missing or blank.
    """
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    asset_id = body.get("asset_id")
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise ValueError("asset_id is required.")
    return asset_id


def cutout_job_context(check: CutoutCheck, web_config: WebUiConfig) -> dict[str, Any]:
    """Return the public context of the job that removes the background of the checked image *check*.

    The copy is saved beside its source, so it lands in the source's project.
    """
    return {
        "workflow": "cutout",
        "job_type": "Remove background",
        "prompt": check.prompt or "",
        "model": "",
        "model_label": "",
        "runs": 1,
        "meta": "",
        "width": check.width,
        "height": check.height,
        "notices": [],
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "output_dir": web_config.output_dir,
        "save_project": folder_project(Path(web_config.output_dir), check.path.parent),
        "settings": {},
        "inputs": [job_input("source", check.path, "image")],
    }
