"""Build the Web UI's HDR copy request: validate the body and describe the job a gallery video's HDR copy runs."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from zvisiongenerator.core.video_types import ExtendSource, VideoHdrRequest
from zvisiongenerator.utils.provenance import HDR_LOOKS
from zvisiongenerator.web.config import WebUiConfig
from zvisiongenerator.web.job_inputs import job_input
from zvisiongenerator.web.projects import folder_project

__all__ = ["HDR_LOOK_LABELS", "hdr_json_request", "plan_video_hdr"]

# What the job card and queue show for each look.
HDR_LOOK_LABELS = {"natural": "Natural", "vivid": "Vivid"}


def hdr_json_request(body: Any) -> tuple[str, str]:
    """Validate a ``POST /api/hdr`` body and return ``(asset_id, look)``.

    Raises:
        ValueError: If the body is not an object, the asset ID is missing, or the look is not one of ``HDR_LOOKS``.
    """
    if not isinstance(body, dict):
        raise ValueError("Request body must be a JSON object.")
    asset_id = body.get("asset_id")
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise ValueError("asset_id is required.")
    look = body.get("look")
    if look not in HDR_LOOKS:
        raise ValueError(f"look must be one of {list(HDR_LOOKS)}.")
    return asset_id, look


def plan_video_hdr(source: ExtendSource, recorded_config: Mapping[str, Any] | None, web_config: WebUiConfig, look: str) -> tuple[VideoHdrRequest, dict[str, Any]]:
    """Build the HDR copy request for the checked video *source* and the public context of the job, without queueing it.

    The copy is saved beside its source, so it lands in the source's project. *recorded_config* is the settings embedded in the clip, carried on to the copy.
    """
    request = VideoHdrRequest(source=source, recorded_config=recorded_config, output_dir=str(source.path.parent), look=look)
    context = {
        "workflow": "hdr",
        "job_type": "HDR",
        "media_type": "video",
        "prompt": source.prompt or "",
        "model": "",
        "model_label": "",
        "runs": 1,
        "meta": HDR_LOOK_LABELS[look],
        "width": source.width,
        "height": source.height,
        "notices": [],
        "created_at": datetime.now(tz=timezone.utc).isoformat(),
        "output_dir": web_config.output_dir,
        "save_project": folder_project(Path(web_config.output_dir), source.path.parent),
        "settings": {},
        "inputs": [job_input("source", source.path, "video")],
    }
    return request, context
