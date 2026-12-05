"""Define Web UI job lifecycle constants and snapshot helpers."""

from __future__ import annotations

from typing import Any


SUCCESS_TERMINAL_EVENT = "job_completed"
FAILED_TERMINAL_EVENT = "job_failed"
CANCELLED_TERMINAL_EVENT = "job_cancelled"

TERMINAL_EVENT_TYPES = frozenset({SUCCESS_TERMINAL_EVENT, FAILED_TERMINAL_EVENT, CANCELLED_TERMINAL_EVENT})
TERMINAL_STATUSES = frozenset({"completed", "cancelled", "failed"})
QUEUED_STATUS = "queued"
ACTIVE_STATUSES = frozenset({QUEUED_STATUS, "running", "paused"})
STARTED_EVENT = "job_started"
# Progress of a model download a job waits on; only the latest one is kept in a job's event history.
DOWNLOADING_EVENT = "model_downloading"
# Live memory reading of an exclusive job; a side channel: it is never a job's last event and only the latest is kept in its history.
MEMORY_EVENT = "memory_usage"
# ``reason`` of a ``job_cancelled`` event for a job removed from the queue before it started.
REMOVED_REASON = "removed"
GENERATION_CONTROLS = ("next", "pause", "resume", "repeat", "quit")
REVIEW_DECISION_CONTROLS = ("approve", "retake", "discard")
UPSCALE_SUPPORTED_CONTROLS = ("quit",)
HDR_SUPPORTED_CONTROLS = ("quit",)
CUTOUT_SUPPORTED_CONTROLS = ("quit",)


def _with_review_decisions(controls: tuple[str, ...], *, review: bool) -> tuple[str, ...]:
    """Return *controls*; with *review* on, approve, retake and discard are inserted before the final quit."""
    if not review:
        return controls
    return (*controls[:-1], *REVIEW_DECISION_CONTROLS, controls[-1])


def generation_supported_controls(*, review: bool) -> tuple[str, ...]:
    """Return the controls of an image or video job; with *review* on, they include approve, retake and discard before quit."""
    return _with_review_decisions(GENERATION_CONTROLS, review=review)


def terminal_event_for_status(status: str) -> str | None:
    """Return the frontend-visible terminal event for a terminal status."""
    if status == "completed":
        return SUCCESS_TERMINAL_EVENT
    if status == "failed":
        return FAILED_TERMINAL_EVENT
    if status == "cancelled":
        return CANCELLED_TERMINAL_EVENT
    return None


def public_job_snapshot(
    *,
    job_id: str,
    status: str,
    workflow: str,
    supported_controls: tuple[str, ...],
    context: dict[str, Any],
    created_at: float,
    completed_at: float | None,
    event_count: int,
    last_event: dict[str, Any] | None,
    paused: bool,
    result_path: str | None,
    outputs: list[dict[str, Any]] | None = None,
    preview_version: int = 0,
    part_version: int = 0,
    started_at: float | None = None,
    queue_position: int | None = None,
    review: dict[str, Any] | None = None,
    memory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the public snake_case job snapshot payload."""
    snapshot = {
        "id": job_id,
        "job_id": job_id,
        "workflow": workflow,
        "job_type": context.get("job_type", workflow),
        "status": status,
        "created_at": context.get("created_at", created_at),
        "started_at": started_at,
        "completed_at": completed_at,
        "queue_position": queue_position,
        "event_count": event_count,
        "last_event": last_event,
        "supported_controls": list(supported_controls),
        "supports_controls": list(supported_controls),
        "paused": paused,
        # ``{"iteration": n, "attempt": k}`` while a render waits for approve, retake or discard, else None; never a filesystem path.
        # A video's review also holds ``"version"``, which counts the job's paused reviews so each one has its own preview URL.
        "review": dict(review) if review is not None else None,
        "result_path": result_path,
        # The latest ``memory_usage`` reading of an exclusive job; None otherwise.
        "memory": dict(memory) if memory is not None else None,
        "outputs": outputs or [],
        "preview_version": preview_version,
        # Counts the finished parts of a video made in parts while its newest part is the live preview; 0 otherwise.
        "part_version": part_version,
        "prompt": context.get("prompt", ""),
        "model": context.get("model", ""),
        "model_label": context.get("model_label") or context.get("model", ""),
        "runs": context.get("runs", 1),
        "meta": context.get("meta", ""),
        "width": context.get("width"),
        "height": context.get("height"),
        "settings": context.get("settings", {}),
        "notices": list(context.get("notices", ())),
        # What the job starts from, by name: ``[{role, name, kind}]``; never a filesystem path.
        "inputs": [dict(entry) for entry in context.get("inputs", ())],
        # The project the job saves into, or None.
        "save_project": context.get("save_project"),
    }
    if "media_type" in context:
        snapshot["media_type"] = context["media_type"]
    if "upscale_method" in context:
        snapshot["upscale_method"] = context["upscale_method"]
    terminal_event = terminal_event_for_status(status)
    if terminal_event is not None:
        snapshot["terminal_event"] = terminal_event
    return snapshot
