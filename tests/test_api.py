import io

from fastapi.testclient import TestClient
import numpy as np
import pytest
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin

import backend.main as main
from backend.schemas import DetectResponse


client = TestClient(main.app)


def make_tiff(
    *,
    count: int = 2,
    crs: str | None = "EPSG:4326",
    transform: Affine | None = None,
) -> bytes:
    actual_transform = transform or from_origin(74.0, 13.0, 0.001, 0.001)
    image = np.full((count, 256, 256), -20.0, dtype=np.float32)
    with MemoryFile() as memory_file:
        with memory_file.open(
            driver="GTiff",
            width=256,
            height=256,
            count=count,
            dtype="float32",
            crs=crs,
            transform=actual_transform,
        ) as destination:
            destination.write(image)
        return memory_file.read()


def positive_prediction(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    probability = np.zeros(raw.shape[1:], dtype=np.float32)
    binary = np.zeros(raw.shape[1:], dtype=np.uint8)
    probability[50:100, 60:120] = 0.8
    binary[50:100, 60:120] = 1
    return probability, binary


def post_tiff(content: bytes, incident_id: str | None = None):
    data = {} if incident_id is None else {"incident_id": incident_id}
    return client.post(
        "/detect",
        files={"file": ("scene.tif", io.BytesIO(content), "image/tiff")},
        data=data,
    )


def test_health_remains_available() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "component": "team1-scaffold"}


def test_detect_success_with_supplied_incident_id(monkeypatch) -> None:
    monkeypatch.setattr(main, "predict_full_raster", positive_prediction)

    response = post_tiff(make_tiff(), incident_id="INC001")

    assert response.status_code == 200
    payload = response.json()
    validated = DetectResponse.model_validate(payload)
    assert validated.incident_id == "INC001"
    assert validated.detection_time.tzinfo is not None
    assert validated.confidence == pytest.approx(0.8)
    assert validated.spill_geojson.geometry.type == "Polygon"


def test_detect_generates_stateless_incident_id(monkeypatch) -> None:
    monkeypatch.setattr(main, "predict_full_raster", positive_prediction)

    response = post_tiff(make_tiff())

    assert response.status_code == 200
    assert response.json()["incident_id"].startswith("INC-")


def test_detect_rejects_invalid_band_count() -> None:
    response = post_tiff(make_tiff(count=1))

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_band_count"


def test_detect_rejects_missing_crs() -> None:
    response = post_tiff(make_tiff(crs=None))

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "missing_crs"


def test_detect_rejects_identity_georeferencing() -> None:
    response = post_tiff(make_tiff(transform=Affine.identity()))

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "missing_georeferencing"


def test_detect_returns_controlled_no_spill(monkeypatch) -> None:
    def no_spill(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (
            np.zeros(raw.shape[1:], dtype=np.float32),
            np.zeros(raw.shape[1:], dtype=np.uint8),
        )

    monkeypatch.setattr(main, "predict_full_raster", no_spill)

    response = post_tiff(make_tiff())

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "no_spill_detected"


def test_detect_rejects_malformed_upload() -> None:
    response = post_tiff(b"not a geotiff")

    assert response.status_code == 400
    assert response.json()["detail"]["code"] == "malformed_raster"
