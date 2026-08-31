# TEAM1_CONTEXT.md
# Team 1 — AI Spill Detection

> Read MASTER_CONTEXT.md first.
> This file contains Team 1-specific implementation context.

## Mission

Convert a pre-downloaded Sentinel-1 SAR scene into a contract-compliant oil-spill detection result.

```text
SAR
→ minimal preprocessing
→ pretrained U-Net++ inference
→ binary mask
→ noise/look-alike filtering
→ polygon
→ centroid + area + confidence
→ GeoJSON/API response
```

## Team Composition — 2 People

### Person A — ML / Inference Owner

#### Learn in first ~3–4 focused hours
Only:
- image segmentation concept;
- U-Net/U-Net++ input/output;
- PyTorch inference mode;
- loading weights;
- preprocessing expected by model;
- thresholding a predicted mask.

Do NOT learn:
- model training from scratch;
- optimizer theory;
- architecture research;
- advanced SAR physics.

#### Build by end of Day 1
- `team1_detection/inference.py`
- load pretrained U-Net++ weights;
- accept one prepared raster/tile;
- output binary mask;
- save sample output;
- deterministic demo command.

#### Day 2
- integrate preprocessing with Person B;
- expose `detect_spill()` function;
- test against one known scene;
- add fallback mask/result.

### Person B — Geospatial / API Adapter Owner

#### Learn in first ~3–4 focused hours
Only:
- Rasterio read + CRS + transform;
- GeoPandas/Shapely polygon basics;
- raster mask → vector polygon;
- area calculation in projected CRS;
- centroid;
- GeoJSON;
- Pydantic output schema basics.

#### Build by end of Day 1
- `team1_detection/preprocess.py`
- `team1_detection/geometry.py`
- turn dummy binary mask into:
  - cleaned polygon,
  - area_km2,
  - centroid,
  - GeoJSON.

#### Day 2
- connect Person A mask;
- verify EPSG:4326 API output;
- implement Team 1 endpoint adapter/tests;
- create `outputs/sample_spill.geojson`.

---

## Input

Preferred MVP input:
- pre-downloaded scene or preprocessed GeoTIFF;
- fixed sample known to work.

Do not block on live Copernicus ingestion.

## Required Output Contract

```json
{
  "incident_id": "INC001",
  "detection_time": "ISO-8601 UTC",
  "spill_area_km2": 2.5,
  "centroid": [74.81, 12.51],
  "confidence": 0.91,
  "spill_geojson": {
    "type": "Feature",
    "geometry": {"type": "Polygon", "coordinates": []},
    "properties": {}
  }
}
```

Coordinate order is `[longitude, latitude]`.

## Definition of Done

- one command/function performs inference;
- mask is produced;
- polygon is valid;
- area is in km²;
- centroid is EPSG:4326;
- GeoJSON validates;
- output matches Master contract;
- fallback output exists;
- Team 2 can consume output without custom conversion;
- Team 3 can render polygon directly.

---

## Team 1 AI Onboarding Prompt

```text
Read MASTER_CONTEXT.md and TEAM1_CONTEXT.md.

Before coding ask me:
1. Am I Team 1 Person A (ML) or Person B (geospatial/API)?
2. Which AI coding assistant am I using?
3. Are you able to directly edit repo files?
4. Can you run Python/shell commands?
5. Can you run Git?
6. Can you commit/push or do I need to?
7. Are we using October?
8. Which branch/worktree are we on?

Then inspect existing Team 1 files before proposing code.

Never implement OpenDrift, AIS, environmental risk, or frontend here.
Do not alter shared schemas without flagging CONTRACT IMPACT.
```

---

## Person A Sectionized AI Prompts

### T1-A1 — Understand model package
```text
Inspect the existing repository and pretrained model files.
Determine:
- exact U-Net++ implementation expected;
- input channel count;
- input size;
- normalization;
- weight loading method;
- output activation/shape.

Do not train anything.
Return a minimal inference plan and list uncertainties.
```

### T1-A2 — Implement minimal inference
```text
Implement the smallest reusable detect-mask inference function in team1_detection/inference.py.

Requirements:
- load model/weights once where practical;
- accept one raster/array;
- perform inference mode/no_grad;
- return probability mask + binary mask;
- configurable threshold;
- no training code;
- clear error if model/weights missing;
- add a tiny smoke test or CLI call.
```

### T1-A3 — Integrate
```text
Connect the inference function to Team 1's preprocessing/geometry functions without changing the shared /detect contract.
Run the available smoke test.
Report exact shape/CRS assumptions.
```

---

## Person B Sectionized AI Prompts

### T1-B1 — Dummy mask geometry first
```text
Before waiting for ML, create a small synthetic binary mask plus affine transform and implement:
mask → polygon → remove tiny components → valid geometry → centroid → area_km2 → EPSG:4326 GeoJSON.

Use Rasterio + GeoPandas/Shapely.
Write functions, not notebook-only code.
```

### T1-B2 — Contract adapter
```text
Implement a function that takes Team 1 geometry results and returns exactly the shared /detect response schema from MASTER_CONTEXT.md.
Do not rename keys.
Add schema validation/test.
```

### T1-B3 — Fallback
```text
Create a deterministic sample_spill GeoJSON/output matching the live contract so Teams 2 and 3 can work before model inference is ready.
Document how to switch between live and fallback data without changing downstream code.
```

---

## Internal Team 1 Sync

Person A and B exchange only:
```text
preprocessed raster/array contract
probability mask
binary mask
raster transform + CRS
```

By mid-Day 1 agree:
- image array shape;
- dtype/range;
- mask shape;
- threshold;
- georeferencing source.

Do not let inference resize/crop without preserving enough metadata to restore geospatial alignment.

---

## When to Update TEAM1_CONTEXT.md

Update this file when:
- model/weight path changes;
- preprocessing assumptions change;
- threshold changes;
- mask postprocessing changes;
- Team 1 files/functions change;
- new Team 1 bug/fallback/test is added;
- Team 1 status changes.

Also update MASTER_CONTEXT.md if:
- `/detect` schema changes;
- CRS/coordinate conventions change;
- another team must adapt.

## Status Board

- [ ] model/weights located
- [ ] inference runs
- [ ] preprocessing fixed
- [ ] binary mask produced
- [x] polygon extraction works
- [x] area correct
- [x] centroid correct
- [x] GeoJSON valid
- [x] `/detect` contract passes
- [x] fallback output committed
- [ ] Team 2 consumption tested
- [ ] Team 3 rendering tested

## Change Log
Append changes; do not erase history.

### 2026-08-31 — Initial Team 1 repository scaffold
- Changed by: Team 1 / Person A
- Files changed:
  - backend/__init__.py
  - backend/main.py
  - backend/schemas.py
  - team1_detection/__init__.py
  - team1_detection/dataset.py
  - team1_detection/preprocess.py
  - team1_detection/inference.py
  - team1_detection/geometry.py
  - team1_detection/service.py
  - tests/__init__.py
  - tests/test_schemas.py
  - data/README.md
  - models/README.md
  - outputs/.gitkeep
  - .env.example
  - .gitignore
  - requirements.txt
  - README.md
- What changed: Added the scaffold, shared detection-response validation, schema tests, and a health-only FastAPI application. Detection modules remain documented placeholders.
- Why: Establish the initial Team 1 repository structure without implementing preprocessing, inference, or geometry.
- Contract impact: NONE
- Other teams affected: None; the existing shared `/detect` response keys and GeoJSON conventions are preserved.
- Action required: Person A and Person B must agree on model artifacts and raster/mask interfaces before implementation.
- Tested: `python -m pytest tests/test_schemas.py` could not run because only Python 3.14.3 is installed and that interpreter has no pytest; Python syntax compilation passed.
- Commit: Not committed.


