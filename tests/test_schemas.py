"""Validation tests for the shared detection response schema."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from backend.schemas import DetectResponse


@pytest.fixture
def valid_payload() -> dict:
    return {
        "incident_id": "INC001",
        "detection_time": "2026-08-30T12:00:00Z",
        "spill_area_km2": 2.5,
        "centroid": [74.81, 12.51],
        "confidence": 0.91,
        "spill_geojson": {
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": []},
            "properties": {},
        },
    }


def assert_invalid(payload: dict) -> None:
    with pytest.raises(ValidationError):
        DetectResponse.model_validate(payload)


def test_valid_detect_response(valid_payload: dict) -> None:
    response = DetectResponse.model_validate(valid_payload)

    assert response.model_dump(mode="json") == valid_payload


def test_invalid_centroid_length(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["centroid"] = [74.81]
    assert_invalid(payload)


def test_longitude_outside_allowed_range(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["centroid"] = [180.01, 12.51]
    assert_invalid(payload)


def test_latitude_outside_allowed_range(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["centroid"] = [74.81, -90.01]
    assert_invalid(payload)


@pytest.mark.parametrize("confidence", [-0.01, 1.01])
def test_confidence_outside_allowed_range(valid_payload: dict, confidence: float) -> None:
    payload = deepcopy(valid_payload)
    payload["confidence"] = confidence
    assert_invalid(payload)


def test_negative_spill_area(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["spill_area_km2"] = -0.01
    assert_invalid(payload)


def test_timezone_naive_detection_time_rejected(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["detection_time"] = "2026-08-30T12:00:00"
    assert_invalid(payload)


def test_non_polygon_geometry_rejected(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["spill_geojson"]["geometry"]["type"] = "Point"
    payload["spill_geojson"]["geometry"]["coordinates"] = [74.81, 12.51]
    assert_invalid(payload)


def test_multipolygon_geometry_accepted(valid_payload: dict) -> None:
    payload = deepcopy(valid_payload)
    payload["spill_geojson"]["geometry"] = {
        "type": "MultiPolygon",
        "coordinates": [],
    }

    response = DetectResponse.model_validate(payload)

    assert response.spill_geojson.geometry.type == "MultiPolygon"
