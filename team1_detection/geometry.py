"""Raster-mask to WGS84 spill geometry processing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
from pyproj import CRS as PyprojCRS, Geod, Transformer
from rasterio.crs import CRS
from rasterio.features import shapes
from rasterio.transform import Affine
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon, shape
from shapely.geometry.base import BaseGeometry
from shapely.geometry.polygon import orient
from shapely.ops import transform as transform_geometry
from shapely.ops import unary_union


WGS84 = PyprojCRS.from_epsg(4326)
GEOD = Geod(ellps="WGS84")


class NoSpillDetected(ValueError):
    """Raised when a binary mask contains no positive spill pixels."""


@dataclass(frozen=True)
class GeometryResult:
    """WGS84 geometry and measurements derived from one binary raster mask."""

    geometry: Polygon | MultiPolygon
    area_km2: float
    centroid_lon_lat: tuple[float, float]
    component_count: int


def _polygon_parts(geometry: BaseGeometry) -> Iterator[Polygon]:
    if isinstance(geometry, Polygon):
        if not geometry.is_empty:
            yield geometry
    elif isinstance(geometry, MultiPolygon | GeometryCollection):
        for part in geometry.geoms:
            yield from _polygon_parts(part)


def _validated_binary_mask(binary_mask: np.ndarray) -> np.ndarray:
    if not isinstance(binary_mask, np.ndarray):
        raise TypeError("binary_mask must be a NumPy array")
    if binary_mask.ndim != 2:
        raise ValueError(f"binary_mask must have shape (H, W), got {binary_mask.shape}")
    if not (
        np.issubdtype(binary_mask.dtype, np.integer)
        or np.issubdtype(binary_mask.dtype, np.bool_)
    ):
        raise TypeError("binary_mask must use an integer or boolean dtype")
    unique = np.unique(binary_mask)
    if not np.isin(unique, (0, 1)).all():
        raise ValueError(f"binary_mask values must be 0/1, found {unique.tolist()}")
    mask = binary_mask.astype(np.uint8, copy=False)
    if not np.any(mask):
        raise NoSpillDetected("Binary mask contains no predicted spill pixels")
    return mask


def _repair_and_merge(polygons: list[Polygon]) -> Polygon | MultiPolygon:
    repaired_parts: list[Polygon] = []
    for polygon in polygons:
        repaired_parts.extend(_polygon_parts(make_valid(polygon)))
    merged = make_valid(unary_union(repaired_parts))
    final_parts = list(_polygon_parts(merged))
    if not final_parts:
        raise NoSpillDetected("No valid spill polygons remain after geometry repair")
    final = unary_union(final_parts)
    if isinstance(final, Polygon | MultiPolygon) and final.is_valid:
        return final
    repaired = make_valid(final)
    repaired_parts = list(_polygon_parts(repaired))
    if not repaired_parts:
        raise ValueError("Spill geometry could not be repaired safely")
    result = unary_union(repaired_parts)
    if not isinstance(result, Polygon | MultiPolygon) or not result.is_valid:
        raise ValueError("Spill geometry could not be repaired safely")
    return result


def _geodesic_area_km2(geometry: Polygon | MultiPolygon) -> float:
    area_m2 = 0.0
    for polygon in _polygon_parts(geometry):
        signed_area, _ = GEOD.geometry_area_perimeter(orient(polygon, sign=1.0))
        area_m2 += abs(signed_area)
    return area_m2 / 1_000_000.0


def _projected_centroid_lon_lat(
    geometry: Polygon | MultiPolygon,
) -> tuple[float, float]:
    center = geometry.representative_point()
    local_equal_area = PyprojCRS.from_proj4(
        f"+proj=laea +lat_0={center.y} +lon_0={center.x} "
        "+datum=WGS84 +units=m +no_defs"
    )
    forward = Transformer.from_crs(WGS84, local_equal_area, always_xy=True)
    inverse = Transformer.from_crs(local_equal_area, WGS84, always_xy=True)
    projected = transform_geometry(forward.transform, geometry)
    centroid = projected.centroid
    longitude, latitude = inverse.transform(centroid.x, centroid.y)
    return float(longitude), float(latitude)


def mask_to_geometry(
    binary_mask: np.ndarray,
    *,
    transform: Affine,
    source_crs: CRS | str,
) -> GeometryResult:
    """Polygonize positive pixels and return correctly measured WGS84 geometry."""

    mask = _validated_binary_mask(binary_mask)
    if not isinstance(transform, Affine):
        raise TypeError("transform must be a rasterio Affine")
    try:
        source_projection = PyprojCRS.from_user_input(source_crs)
    except Exception as exc:
        raise ValueError(f"Invalid source CRS: {source_crs!r}") from exc

    source_polygons = [
        shape(mapping)
        for mapping, value in shapes(mask, mask=mask == 1, transform=transform)
        if value == 1
    ]
    source_geometry = _repair_and_merge(source_polygons)
    if source_projection == WGS84:
        wgs84_geometry = source_geometry
    else:
        transformer = Transformer.from_crs(
            source_projection, WGS84, always_xy=True
        )
        wgs84_geometry = transform_geometry(transformer.transform, source_geometry)
    wgs84_geometry = _repair_and_merge(list(_polygon_parts(wgs84_geometry)))
    component_count = (
        1 if isinstance(wgs84_geometry, Polygon) else len(wgs84_geometry.geoms)
    )
    return GeometryResult(
        geometry=wgs84_geometry,
        area_km2=_geodesic_area_km2(wgs84_geometry),
        centroid_lon_lat=_projected_centroid_lon_lat(wgs84_geometry),
        component_count=component_count,
    )
