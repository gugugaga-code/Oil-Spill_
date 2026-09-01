from fastapi import FastAPI
from backend.schemas import DetectResponse
from team1_detection.service import get_detection_result

app = FastAPI(title="Team 1 AI Spill Detection API")

@app.get("/")
def health_check():
    return {"status": "ok", "team": "Team 1"}

@app.get("/detect", response_model=DetectResponse)
def detect_spill():
    """
    Returns contract-compliant spill detection output.
    Uses live model outputs if available; otherwise serves the fallback result.
    """
    return get_detection_result()

