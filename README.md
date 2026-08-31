# AI-Powered Oil Spill Forensics

This hackathon MVP aims to turn Sentinel-1 SAR imagery into an oil-spill
investigation and environmental-response workflow: detect a possible spill,
estimate its likely source corridor, identify relevant candidate vessels, assess
potential environmental exposure, and present decision-support results.

This repository currently contains only the initial Team 1 scaffold. Team 1 owns
SAR preparation for inference, segmentation, mask cleanup, spill geometry, and
the shared detection response. This scaffold defines that response schema and a
health endpoint; detection, model inference, preprocessing, and geometry
processing are not implemented yet.

## Setup

Install Python 3.11, then create and activate a virtual environment.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set paths for the external dataset and model
weights. The default output directory is `outputs`.

Run the schema tests from the repository root:

```powershell
python -m pytest tests/test_schemas.py
```

Datasets, GeoTIFFs, archives, generated outputs, and model weights must not be
committed. Store datasets outside the repository and reference all external
artifacts through environment variables.
