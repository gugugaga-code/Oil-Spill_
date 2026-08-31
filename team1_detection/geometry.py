import numpy as np
import rasterio
from rasterio.features import shapes
import geopandas as gpd
from shapely.geometry import shape

def mask_to_geojson(
    mask: np.ndarray,
    transform_affine: rasterio.Affine,
    crs="EPSG:4326",
    min_area_pixels: int = 10
):
    """
    Converts a binary numpy mask into a cleaned GeoJSON polygon feature,
    calculates exact area in km^2, and computes the EPSG:4326 centroid.
    """
    mask = (mask > 0).astype(np.uint8)
    geoms = []
    for geom, val in shapes(mask, mask=(mask == 1), transform=transform_affine):
        s = shape(geom)
        if s.is_valid and not s.is_empty:
            geoms.append(s)
            
    if not geoms:
        return {
            "spill_area_km2": 0.0,
            "centroid": [0.0, 0.0],
            "spill_geojson": {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": []},
                "properties": {}
            }
        }

    gdf_4326 = gpd.GeoDataFrame(geometry=geoms, crs=crs)

    # Filter out tiny noise artifacts by pixel count using shapely area in degrees
    pixel_area_deg = abs(transform_affine.a * transform_affine.e)
    min_area_deg = min_area_pixels * pixel_area_deg
    gdf_4326 = gdf_4326[gdf_4326.geometry.apply(lambda g: g.area) >= min_area_deg]

    if gdf_4326.empty:
        return {
            "spill_area_km2": 0.0,
            "centroid": [0.0, 0.0],
            "spill_geojson": {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": []},
                "properties": {}
            }
        }

    unified_geom = gdf_4326.unary_union
    single_gdf = gpd.GeoDataFrame(geometry=[unified_geom], crs=crs)

    # Reproject to World Equal Area (ESRI:54034) for precise area and centroid
    gdf_projected = single_gdf.to_crs("ESRI:54034")
    area_km2 = float(gdf_projected.geometry.area.iloc[0] / 1_000_000.0)

    # Calculate centroid in projected CRS and reproject back to EPSG:4326
    centroid_proj = gdf_projected.geometry.centroid.iloc[0]
    centroid_gdf = gpd.GeoDataFrame(geometry=[centroid_proj], crs="ESRI:54034").to_crs(crs)
    centroid_point = centroid_gdf.geometry.iloc[0]
    centroid = [round(float(centroid_point.x), 5), round(float(centroid_point.y), 5)]

    geojson_feature = {
        "type": "Feature",
        "geometry": unified_geom.__geo_interface__,
        "properties": {
            "spill_area_km2": round(area_km2, 4)
        }
    }

    return {
        "spill_area_km2": round(area_km2, 4),
        "centroid": centroid,
        "spill_geojson": geojson_feature
    }

