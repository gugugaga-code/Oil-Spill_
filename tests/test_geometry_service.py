from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from pyproj import Geod, Transformer
import pytest
import rasterio
from rasterio.transform import array_bounds, from_origin
from shapely.geometry import MultiPolygon, shape

from backend.schemas import DetectResponse
from team1_detection.geometry import NoSpillDetected, mask_to_geometry
from team1_detection.service import build_detection_response


def test_simple_geographic_pixel_has_geodesic_area_and_lon_lat_centroid() -> None:
    mask = np.ones((1, 1), dtype=np.uint8)
    transform = from_origin(0.0, 1.0, 0.1, 0.1)

    result = mask_to_geometry(mask, transform=transform, source_crs="EPSG:4326")

    expected_area, _ = Geod(ellps="WGS84").polygon_area_perimeter(
        [0.0, 0.1, 0.1, 0.0], [1.0, 1.0, 0.9, 0.9]
    )
    assert result.area_km2 == pytest.approx(abs(expected_area) / 1_000_000, rel=1e-9)
    assert result.centroid_lon_lat[0] == pytest.approx(0.05, abs=1e-6)
    assert result.centroid_lon_lat[1] == pytest.approx(0.95, abs=1e-6)
    assert result.component_count == 1


def test_projected_source_is_transformed_before_geodesic_area() -> None:
    mask = np.ones((1, 1), dtype=np.uint8)
    transform = from_origin(0.0, 1000.0, 1000.0, 1000.0)

    result = mask_to_geometry(mask, transform=transform, source_crs="EPSG:3857")

    transformer = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    corners = [transformer.transform(x, y) for x, y in ((0, 1000), (1000, 1000), (1000, 0), (0, 0))]
    expected_area, _ = Geod(ellps="WGS84").polygon_area_perimeter(
        [point[0] for point in corners], [point[1] for point in corners]
    )
    assert result.area_km2 == pytest.approx(abs(expected_area) / 1_000_000, rel=1e-9)
    assert 0.0 < result.area_km2 < 1.01


def test_disconnected_components_produce_multipolygon() -> None:
    mask = np.zeros((3, 3), dtype=np.uint8)
    mask[0, 0] = 1
    mask[2, 2] = 1

    result = mask_to_geometry(
        mask,
        transform=from_origin(74.0, 13.0, 0.01, 0.01),
        source_crs="EPSG:4326",
    )

    assert isinstance(result.geometry, MultiPolygon)
    assert result.component_count == 2


def test_empty_mask_raises_controlled_no_spill() -> None:
    with pytest.raises(NoSpillDetected, match="no predicted spill"):
        mask_to_geometry(
            np.zeros((2, 2), dtype=np.uint8),
            transform=from_origin(74.0, 13.0, 0.01, 0.01),
            source_crs="EPSG:4326",
        )


def test_service_confidence_and_detect_response_serialization() -> None:
    binary = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    probability = np.array([[0.7, 0.9], [0.99, 0.01]], dtype=np.float32)

    response = build_detection_response(
        incident_id="INC001",
        detection_time=datetime(2026, 9, 2, tzinfo=timezone.utc),
        probability=probability,
        binary=binary,
        transform=from_origin(74.0, 13.0, 0.01, 0.01),
        source_crs="EPSG:4326",
    )
    serialized = response.model_dump(mode="json")

    assert isinstance(response, DetectResponse)
    assert response.confidence == pytest.approx(0.8)
    assert serialized["incident_id"] == "INC001"
    assert serialized["centroid"][0] == pytest.approx(74.01, abs=1e-6)
    assert serialized["centroid"][1] == pytest.approx(12.995, abs=1e-6)
    assert serialized["spill_geojson"]["geometry"]["type"] == "Polygon"


def test_service_rejects_shape_mismatch_and_nonfinite_probability() -> None:
    arguments = {
        "incident_id": "INC001",
        "detection_time": datetime(2026, 9, 2, tzinfo=timezone.utc),
        "binary": np.ones((2, 2), dtype=np.uint8),
        "transform": from_origin(74.0, 13.0, 0.01, 0.01),
        "source_crs": "EPSG:4326",
    }
    with pytest.raises(ValueError, match="shapes differ"):
        build_detection_response(probability=np.ones((1, 2), dtype=np.float32), **arguments)
    probability = np.ones((2, 2), dtype=np.float32)
    probability[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        build_detection_response(probability=probability, **arguments)


def test_real_oil_00109_artifacts_build_valid_response() -> None:
    repository = Path(__file__).resolve().parents[1]
    binary_path = repository / "models/full-training/demo-artifacts/Oil/00109/binary_mask.tif"
    probability_path = repository / "models/full-training/demo-artifacts/Oil/00109/probability.npy"
    if not binary_path.is_file() or not probability_path.is_file():
        pytest.skip("Oil/00109 demo artifacts are not available")

    with rasterio.open(binary_path) as source:
        binary = source.read(1)
        transform = source.transform
        crs = source.crs
        bounds = array_bounds(source.height, source.width, transform)
    probability = np.load(probability_path)
    response = build_detection_response(
        incident_id="INC001",
        detection_time=datetime(2026, 9, 2, tzinfo=timezone.utc),
        probability=probability,
        binary=binary,
        transform=transform,
        source_crs=crs,
    )
    geometry = shape(response.spill_geojson.geometry.model_dump())
    west, south, east, north = bounds
    longitude, latitude = response.centroid

    assert geometry.is_valid
    assert not geometry.is_empty
    assert west <= longitude <= east
    assert south <= latitude <= north
    assert response.spill_area_km2 > 0
    assert 0 <= response.confidence <= 1
