import json
import os
from datetime import datetime, timezone
from team1_detection.geometry import mask_to_geojson

FALLBACK_PATH = os.path.join("outputs", "sample_spill.geojson")

def get_detection_result(mask=None, transform=None, confidence: float = 0.91, incident_id: str = "INC001"):
    """
    Returns contract-compliant /detect JSON payload using live geometry processing,
    or falls back to sample_spill.geojson if inputs are unavailable.
    """
    if mask is not None and transform is not None:
        geom_result = mask_to_geojson(mask, transform)
        return {
            "incident_id": incident_id,
            "detection_time": datetime.now(timezone.utc).isoformat(),
            "spill_area_km2": geom_result["spill_area_km2"],
            "centroid": geom_result["centroid"],
            "confidence": confidence,
            "spill_geojson": geom_result["spill_geojson"]
        }
    
    # Fallback mode
    if os.path.exists(FALLBACK_PATH):
        with open(FALLBACK_PATH, "r") as f:
            return json.load(f)
            
    raise FileNotFoundError("Neither live detection data nor fallback output is available.")

