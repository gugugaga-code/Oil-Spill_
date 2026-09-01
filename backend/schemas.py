"""Pydantic models for the shared Team 1 detection response contract."""

from datetime import datetime
import math
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class SpillGeometry(BaseModel):
    """GeoJSON Polygon or MultiPolygon geometry for detected spill regions."""

    type: Literal["Polygon", "MultiPolygon"]
    coordinates: list[Any]


class SpillFeature(BaseModel):
    """GeoJSON Feature containing the detected spill polygon."""

    type: Literal["Feature"]
    geometry: SpillGeometry
    properties: dict[str, Any]


class DetectResponse(BaseModel):
    """Shared response returned by the future ``/detect`` endpoint."""

    incident_id: str
    detection_time: datetime
    spill_area_km2: float = Field(ge=0)
    centroid: tuple[float, float]
    confidence: float = Field(ge=0, le=1)
    spill_geojson: SpillFeature

    @field_validator("incident_id")
    @classmethod
    def validate_incident_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("incident_id must be a non-empty string")
        return value

    @field_validator("detection_time")
    @classmethod
    def validate_detection_time(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("detection_time must be timezone-aware")
        return value

    @field_validator("centroid")
    @classmethod
    def validate_centroid(cls, value: tuple[float, float]) -> tuple[float, float]:
        longitude, latitude = value
        if not math.isfinite(longitude) or not math.isfinite(latitude):
            raise ValueError("centroid coordinates must be finite")
        if not -180 <= longitude <= 180:
            raise ValueError("longitude must be between -180 and 180")
        if not -90 <= latitude <= 90:
            raise ValueError("latitude must be between -90 and 90")
        return value
