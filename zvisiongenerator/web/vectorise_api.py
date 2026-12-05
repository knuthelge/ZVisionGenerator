"""Validate a Vectorise request from the viewer."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from zvisiongenerator.processing.vectorise import (
    COLOURS_MAX,
    COLOURS_MIN,
    DETAIL_MAX,
    DETAIL_MIN,
    SMOOTHNESS_MAX,
    SMOOTHNESS_MIN,
    VECTORISE_KINDS,
    VectoriseSettings,
)

__all__ = ["VectoriseRequest", "vectorise_json_request"]


@dataclass(frozen=True)
class VectoriseRequest:
    """A validated Vectorise request: which picture and how to trace it."""

    asset_id: str
    settings: VectoriseSettings


def vectorise_json_request(body: object) -> VectoriseRequest:
    """Validate the JSON *body* of a Vectorise request; every field is required.

    Raises:
        ValueError: If the body is not an object or a field is missing, of the wrong type or out of range.
    """
    if not isinstance(body, Mapping):
        raise ValueError("Request body must be a JSON object.")
    asset_id = body.get("asset_id")
    if not isinstance(asset_id, str) or not asset_id.strip():
        raise ValueError("Field 'asset_id' must be a non-empty string.")
    kind = body.get("kind")
    if not isinstance(kind, str) or kind not in VECTORISE_KINDS:
        raise ValueError(f"Field 'kind' must be one of {', '.join(VECTORISE_KINDS[:-1])} or {VECTORISE_KINDS[-1]}.")
    settings = VectoriseSettings(
        kind=kind,
        colours=_int_field(body, "colours", COLOURS_MIN, COLOURS_MAX),
        detail=_int_field(body, "detail", DETAIL_MIN, DETAIL_MAX),
        smoothness=_int_field(body, "smoothness", SMOOTHNESS_MIN, SMOOTHNESS_MAX),
    )
    return VectoriseRequest(asset_id=asset_id, settings=settings)


def _int_field(body: Mapping[str, object], name: str, low: int, high: int) -> int:
    value = body.get(name)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"Field '{name}' must be an integer from {low} to {high}.")
    return value
