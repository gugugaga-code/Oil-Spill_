import numpy as np
from rasterio.transform import from_origin
from team1_detection.geometry import mask_to_geojson

mask = np.zeros((100, 100), dtype=np.uint8)
mask[30:60, 40:70] = 1

affine_transform = from_origin(74.81, 12.51, 0.001, 0.001)

res = mask_to_geojson(mask, affine_transform)
print("Spill Area (km2):", res["spill_area_km2"])
print("Centroid [lon, lat]:", res["centroid"])
print("GeoJSON Geometry Type:", res["spill_geojson"]["geometry"]["type"])

