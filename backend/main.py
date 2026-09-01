"""FastAPI application exposing health and Team 1 spill detection."""

from datetime import datetime, timezone
import uuid

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
import numpy as np
import rasterio
from rasterio.errors import RasterioError
from rasterio.io import MemoryFile
from rasterio.transform import Affine
import torch

from backend.schemas import DetectResponse
from team1_detection.geometry import NoSpillDetected
from team1_detection.inference import DEFAULT_THRESHOLD, load_model, predict_spill
from team1_detection.service import build_detection_response


app = FastAPI(title="Oil Spill Forensics API")
INFERENCE_TILE_SIZE = 256
INFERENCE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@app.get("/health")
def health() -> dict[str, str]:
    """Report availability of the Team 1 repository scaffold."""

    return {"status": "ok", "component": "team1-scaffold"}


def predict_full_raster(raw_image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Run existing final inference over aligned tiles without resampling."""

    _, height, width = raw_image.shape
    probability = np.zeros((height, width), dtype=np.float32)
    binary = np.zeros((height, width), dtype=np.uint8)
    model = load_model(device=INFERENCE_DEVICE)
    for row_off in range(0, height, INFERENCE_TILE_SIZE):
        for col_off in range(0, width, INFERENCE_TILE_SIZE):
            tile = raw_image[
                :,
                row_off : row_off + INFERENCE_TILE_SIZE,
                col_off : col_off + INFERENCE_TILE_SIZE,
            ]
            tile_probability, tile_binary = predict_spill(
                tile,
                model=model,
                threshold=DEFAULT_THRESHOLD,
                device=INFERENCE_DEVICE,
            )
            probability[
                row_off : row_off + INFERENCE_TILE_SIZE,
                col_off : col_off + INFERENCE_TILE_SIZE,
            ] = tile_probability
            binary[
                row_off : row_off + INFERENCE_TILE_SIZE,
                col_off : col_off + INFERENCE_TILE_SIZE,
            ] = tile_binary
    return probability, binary


def _unprocessable(code: str, message: str) -> HTTPException:
    return HTTPException(status_code=422, detail={"code": code, "message": message})


@app.post("/detect", response_model=DetectResponse)
async def detect(
    file: UploadFile = File(...),
    incident_id: str | None = Form(default=None),
) -> DetectResponse:
    """Detect oil in an uploaded georeferenced two-band SAR GeoTIFF."""

    if incident_id is not None and not incident_id.strip():
        raise _unprocessable("invalid_incident_id", "incident_id must be non-empty")
    active_incident_id = incident_id or f"INC-{uuid.uuid4().hex[:12].upper()}"
    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=400,
            detail={"code": "malformed_raster", "message": "Uploaded file is empty"},
        )

    try:
        with MemoryFile(content) as memory_file:
            with memory_file.open() as source:
                if source.count != 2:
                    raise _unprocessable(
                        "invalid_band_count",
                        f"Expected exactly 2 raster bands, found {source.count}",
                    )
                if source.width <= 0 or source.height <= 0:
                    raise _unprocessable(
                        "invalid_dimensions", "Raster dimensions must be positive"
                    )
                if (
                    source.width % INFERENCE_TILE_SIZE
                    or source.height % INFERENCE_TILE_SIZE
                ):
                    raise _unprocessable(
                        "invalid_dimensions",
                        "Raster width and height must be divisible by 256; "
                        "the endpoint does not crop or pad inputs",
                    )
                if source.crs is None:
                    raise _unprocessable("missing_crs", "Raster CRS is required")
                if source.transform == Affine.identity():
                    raise _unprocessable(
                        "missing_georeferencing",
                        "A non-identity affine geotransform is required",
                    )
                raw_image = source.read((1, 2), out_dtype="float32")
                transform = source.transform
                source_crs = source.crs
    except HTTPException:
        raise
    except (RasterioError, ValueError, OSError) as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "malformed_raster",
                "message": "Upload is not a readable GeoTIFF raster",
            },
        ) from exc

    if not np.isfinite(raw_image).all():
        raise _unprocessable(
            "nonfinite_raster", "Raster contains NaN or infinite values"
        )

    probability, binary = predict_full_raster(raw_image)
    try:
        return build_detection_response(
            incident_id=active_incident_id,
            detection_time=datetime.now(timezone.utc),
            probability=probability,
            binary=binary,
            transform=transform,
            source_crs=source_crs,
        )
    except NoSpillDetected as exc:
        raise _unprocessable("no_spill_detected", str(exc)) from exc
