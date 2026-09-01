"""Build the shared detection response from aligned ML raster outputs."""

from __future__ import annotations

from datetime import datetime

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine
from shapely.geometry import mapping

from backend.schemas import DetectResponse
from team1_detection.geometry import mask_to_geometry


def build_detection_response(
    *,
    incident_id: str,
    detection_time: datetime,
    probability: np.ndarray,
    binary: np.ndarray,
    transform: Affine,
    source_crs: CRS | str,
) -> DetectResponse:
    """Convert aligned probability/binary masks into the shared response schema."""

    if not isinstance(probability, np.ndarray) or probability.ndim != 2:
        raise ValueError("probability must be a 2D NumPy array")
    if not isinstance(binary, np.ndarray) or binary.ndim != 2:
        raise ValueError("binary must be a 2D NumPy array")
    if probability.shape != binary.shape:
        raise ValueError(
            f"probability and binary shapes differ: {probability.shape} vs {binary.shape}"
        )
    if not np.issubdtype(probability.dtype, np.number):
        raise TypeError("probability must use a numeric dtype")
    if not np.isfinite(probability).all():
        raise ValueError("probability contains NaN or infinite values")
    if np.any((probability < 0) | (probability > 1)):
        raise ValueError("probability values must be between 0 and 1")

    geometry_result = mask_to_geometry(
        binary,
        transform=transform,
        source_crs=source_crs,
    )
    positive = binary == 1
    confidence = float(np.mean(probability[positive], dtype=np.float64))
    geometry_mapping = mapping(geometry_result.geometry)
    return DetectResponse.model_validate(
        {
            "incident_id": incident_id,
            "detection_time": detection_time,
            "spill_area_km2": geometry_result.area_km2,
            "centroid": geometry_result.centroid_lon_lat,
            "confidence": confidence,
            "spill_geojson": {
                "type": "Feature",
                "geometry": geometry_mapping,
                "properties": {
                    "component_count": geometry_result.component_count,
                },
            },
        }
    )
