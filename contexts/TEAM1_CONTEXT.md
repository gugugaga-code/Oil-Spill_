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
- [ ] polygon extraction works
- [ ] area correct
- [ ] centroid correct
- [ ] GeoJSON valid
- [ ] `/detect` contract passes
- [ ] fallback output committed
- [ ] Team 2 consumption tested
- [ ] Team 3 rendering tested

## Change Log
Append changes; do not erase history.

### 2026-09-02 — MVP georeferenced GeoTIFF `/detect` endpoint
- Changed by: Team 1 / Persons A+B integration
- Files changed:
  - backend/main.py
  - requirements.txt
  - tests/test_api.py
  - MASTER_CONTEXT.md
  - contexts/TEAM1_CONTEXT.md
- What changed: Added multipart `POST /detect` as a thin orchestrator over existing inference and service functions, including raster validation, aligned tiled inference, caller/stateless incident IDs, current UTC timestamps, and machine-readable malformed/no-spill errors. Added `python-multipart` for FastAPI uploads.
- Why: Provide Team 2 the finalized DetectResponse from an uploaded two-band georeferenced SAR GeoTIFF.
- Contract impact: NONE
- Other teams affected: Team 2 request format is multipart fields `file` and optional `incident_id`; response remains DetectResponse.
- Action required: Handle HTTP 422 `no_spill_detected` as a valid no-detection outcome.
- Tested under Python 3.11.9: all 71 repository tests passed. A real localhost Uvicorn POST of Part III Oil/00109 returned HTTP 200 in 7.125 seconds with 3.4369146862 km² area, centroid `[54.4887751046, 25.3221348580]`, confidence 0.7736008009, and a 3-component MultiPolygon.
- Commit: Not committed.

### 2026-09-02 — Mask-to-geometry and detection-response service
- Changed by: Team 1 / Persons A+B integration
- Files changed:
  - team1_detection/geometry.py
  - team1_detection/service.py
  - backend/schemas.py
  - tests/test_geometry_service.py
  - tests/test_schemas.py
  - MASTER_CONTEXT.md
  - contexts/TEAM1_CONTEXT.md
- What changed: Added binary raster polygonization, safe geometry repair/merge, Polygon/MultiPolygon preservation, WGS84 geodesic area, locally equal-area centroiding, explicit `NoSpillDetected`, defined positive-pixel confidence aggregation, and independent DetectResponse construction. Broadened the existing GeoJSON geometry schema to Polygon or MultiPolygon.
- Why: Integrate finalized ML raster outputs with the shared Team 2 response contract before adding an HTTP endpoint.
- Contract impact: LOW
- Other teams affected: Teams 2 and 3 must accept either Polygon or MultiPolygon inside the otherwise unchanged `spill_geojson` Feature. Their context files are not present in this worktree, so the approved decision is recorded in MASTER_CONTEXT.md.
- Action required: Implement `/detect` separately after consumers confirm MultiPolygon handling.
- Tested under Python 3.11.9: all 63 repository tests passed. Oil/00109 produced a valid 3-component MultiPolygon, 3.4369146862 km² area, centroid `[54.4887751046, 25.3221348580]`, and confidence 0.7736008009.
- Commit: Not committed.

### 2026-09-02 — Selected Part III inspection/demo artifacts
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/demo_artifacts.py
  - tests/test_demo_artifacts.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added frozen-checkpoint full-scene tiled inference and generated lossless probability arrays, aligned uint8 binary GeoTIFFs, comparison PNGs, and a manifest for Oil/00109, Oil/00118, Lookalike/00035, and No oil/00143.
- Why: Provide objective inspection/demo examples from the already-completed held-out evaluation without retraining or retuning.
- Contract impact: NONE
- Other teams affected: Oil/00109 is confirmed EPSG:4326 with a valid affine transform copied exactly into its prediction TIFF, making it suitable for later Person B geometry work.
- Action required: Geometry/API integration remains separate; do not use these artifacts to retune the model.
- Tested under Python 3.11.9: 32 focused tests passed. All generated probability arrays and binary TIFFs are 2048x2048; TIFF CRS/transforms match their source rasters exactly and binary values are uint8 0/1.
- Commit: Not committed.

### 2026-09-02 — Final held-out Part III evaluation
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/part3_evaluation.py
  - tests/test_part3_evaluation.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added a fixed-threshold, validation-independent CUDA evaluator with overall/category/scene valid-pixel metrics, negative-scene false-positive summaries, and objective best/worst rankings. Saved the complete machine-readable result to `models/full-training/part3-test-report.json`.
- Why: Perform the single final evaluation on untouched Part III after model and threshold selection were frozen.
- Contract impact: NONE
- Other teams affected: None; geometry/API code is unchanged.
- Action required: Treat these as final held-out results; do not tune the checkpoint or threshold using Part III.
- Tested under Python 3.11.9: 32 focused tests passed. All 450 Part III scenes (150/category) and 28,800 tiles were evaluated on CUDA with threshold 0.55; none were excluded. Overall Dice=0.3334512050, IoU=0.2000848736, precision=0.9197687196, recall=0.2036390619.
- Commit: Not committed.

### 2026-09-02 — Final trained-checkpoint inference integration
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/inference.py
  - team1_detection/preprocess.py
  - team1_detection/train.py
  - team1_detection/threshold_tuning.py
  - tests/test_inference.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Final inference now accepts raw two-band SAR, calls the shared versioned preprocessing contract, strictly validates and loads the epoch-1 U-Net++ checkpoint, defaults to threshold 0.55, preserves HxW exactly, and deterministically sets invalid-pixel probability and binary output to zero.
- Why: Align deployed inference exactly with the trained model and tuned validation threshold without duplicating preprocessing.
- Contract impact: NONE
- Other teams affected: Team 1 geometry may consume the returned aligned uint8 HxW mask; shared API response schema is unchanged.
- Action required: Geometry/polygon integration remains separate. Part III must remain untouched until final test evaluation.
- Tested under Python 3.11.9: all 51 repository tests passed. Strict CUDA loading of `models/full-training/best.pt` succeeded, and a real Parts I/II aligned 256x256 Oil window produced same-size float32 probability and uint8 binary masks.
- Commit: Not committed.

### 2026-09-02 — Epoch-1 validation threshold tuning
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/threshold_tuning.py
  - tests/test_threshold_tuning.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added a validation-only streaming threshold sweep that performs one model forward per batch, evaluates all configured thresholds from shared probabilities, verifies checkpoint preprocessing metadata, and selects by Dice then IoU.
- Why: Tune the initial reporting threshold without touching Part III or retraining the model.
- Contract impact: NONE
- Other teams affected: Future inference should use threshold 0.55 for this checkpoint unless a later approved evaluation changes it.
- Action required: Update inference configuration in a separate task; inference.py was intentionally not modified here.
- Tested under Python 3.11.9: 35 relevant tests passed. Full CUDA evaluation processed all 32,832 fixed validation tiles; threshold 0.50 exactly reproduced stored epoch-1 metrics, and threshold 0.55 achieved the best Dice (0.5288949593) and IoU (0.3595222262).
- Commit: Not committed.

### 2026-09-01 — Bounded CUDA throughput benchmark
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/train.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added optional train/validation batch caps plus CUDA-synchronized phase timing, throughput, peak-memory, and full-epoch duration estimates. Existing smoke limits remain unchanged.
- Why: Measure steady-state RTX 4050 throughput before authorizing a full training epoch.
- Contract impact: NONE
- Other teams affected: None.
- Action required: Review the projected approximately 3h22m full train-plus-validation epoch duration before starting full training.
- Tested under Python 3.11.9: `tests/test_train.py` 6 passed. CUDA benchmark processed 100 training and 50 validation batches at batch size 4 without OOM; peak allocated GPU memory was 1215.85 MiB.
- Commit: Not committed.

### 2026-09-01 — Initial source-split segmentation training pipeline
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/train.py
  - tests/test_train.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added deterministic category-stratified source-image splitting, explicit mask-tile classification, a reproducible three-group balanced sampler, shared preprocessing integration, masked focal loss, valid-pixel Dice/IoU/precision/recall, AdamW training/validation loops, best-Dice checkpoint metadata, and a bounded real-data smoke mode.
- Why: Prove the complete Parts I/II training path before committing resources to a full run while preserving Part III exclusively for final testing.
- Contract impact: NONE
- Other teams affected: None; the shared `/detect` response and inference implementation are unchanged.
- Action required: Review smoke results before choosing full-run epochs/batch size or tuning the initial focal parameters and reporting threshold. Future inference work must construct the recorded two-channel model configuration and use the checkpoint's shared preprocessing metadata.
- Tested under Python 3.11.9: all 46 Team 1 tests passed. The real Parts I/II smoke run completed two training and two validation batches on CPU, saved `models/smoke-training/best.pt`, and explicitly excluded Lookalike IDs 00140, 00166, 00288, and 00390.
- Commit: Not committed.

### 2026-09-01 — Initial shared SAR preprocessing contract
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/preprocess.py
  - team1_detection/dataset.py
  - tests/test_preprocess.py
  - tests/test_dataset.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added one reusable NumPy/PyTorch preprocessing function with locked per-band clipping and standardization, explicit both-band-zero validity masking, and exact zero output for invalid pixels. Added an explicit metadata-only filter that reports non-tileable pairs while leaving `SarTileDataset` strict.
- Why: Keep future training and inference preprocessing identical and explicitly exclude the four irregular Lookalike scenes without silent cropping or padding.
- Contract impact: NONE
- Other teams affected: None; raw dataset tiles and the shared `/detect` response remain unchanged.
- Action required: Future training and inference must call `preprocess_sar()` rather than duplicate normalization. Training must log `filter_tileable_pairs().excluded` before constructing `SarTileDataset` from `.included`.
- Tested under Python 3.11.9: `tests/test_preprocess.py` 9 passed; `tests/test_dataset.py` 15 passed; `tests/test_inference.py` 3 passed; `tests/test_schemas.py` 9 passed (36 total).
- Commit: Not committed.

### 2026-09-01 — Streaming Parts I/II data statistics utility
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/data_stats.py
  - tests/test_data_stats.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added exact streaming per-band counts/moments/min/max plus reproducible sampled percentiles, optional category summaries, Parts I/II discovery specs, and human-readable/JSON CLI output.
- Why: Measure the training/validation data empirically before choosing clipping, scaling, or normalization.
- Contract impact: NONE
- Other teams affected: None; this utility observes external training rasters and does not change inference or shared API behavior.
- Action required: Review the measured distributions before approving any normalization strategy.
- Tested: `tests/test_data_stats.py` 4 passed; `tests/test_dataset.py` 14 passed; `tests/test_inference.py` 3 passed; `tests/test_schemas.py` 9 passed. Real Parts I/II scan completed for 2,570 images in 845.233 seconds with no NaN or infinite values; four Lookalike images have non-2048 dimensions and require a tiling decision.
- Commit: Not committed.

### 2026-09-01 — Configurable Parts I/II and Part III pair discovery
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/dataset.py
  - tests/test_dataset.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added an explicit logical-category discovery specification supporting separate image/mask directories and configurable mask suffixes while preserving default Part III discovery. Discovery now rejects missing masks, orphan masks, and duplicate `(category, sample_id)` identities.
- Why: Parts I/II use six archive-specific directories and same-name masks, while Part III uses category trees and `_segmentation` mask suffixes.
- Contract impact: NONE
- Other teams affected: None; `SarTileDataset` continues to consume unchanged `RasterPair` objects.
- Action required: Call discovery with explicit Parts I/II specifications; keep default discovery for Part III.
- Tested: `tests/test_dataset.py` 14 passed; `tests/test_inference.py` 3 passed; `tests/test_schemas.py` 9 passed under Python 3.11.9.
- Commit: Not committed.

### 2026-09-01 — Lazy aligned SAR tile dataset
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/dataset.py
  - tests/test_dataset.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added category-aware image/mask discovery and a lazy Rasterio-backed PyTorch dataset that returns aligned 256x256 two-band float32 image tiles, one-band float32 binary masks, and source/tile geospatial metadata.
- Why: Prepare Parts I and II for a future training pipeline while keeping Part III available as the final test set and avoiding full-raster memory loading.
- Contract impact: NONE
- Other teams affected: None; this is an internal Team 1 dataset contract and does not alter the shared `/detect` response.
- Action required: Obtain Parts I and II, confirm band identity/order and normalization from evidence, then implement source-level splitting and balanced sampling separately.
- Tested: `tests/test_dataset.py` 10 passed; `tests/test_inference.py` 3 passed; `tests/test_schemas.py` 9 passed under Python 3.11.9.
- Commit: Not committed.

### 2026-08-31 — Minimal prepared-raster inference pipeline
- Changed by: Team 1 / Person A
- Files changed:
  - team1_detection/inference.py
  - tests/test_inference.py
  - contexts/TEAM1_CONTEXT.md
- What changed: Added configurable `segmentation_models_pytorch.UnetPlusPlus` construction, strict checkpoint loading, cached model loading, eval/no-grad prediction, probability and uint8 binary mask outputs, input/output validation, and a deterministic CLI smoke test.
- Why: Provide the smallest reusable ML inference interface while the external trained checkpoint and its training-time preprocessing contract are still unavailable.
- Contract impact: NONE
- Other teams affected: Person B receives same-size HxW probability and binary masks; preprocessing must supply a finite float array matching the configured channel count and preserve georeferencing separately.
- Action required: Obtain the checkpoint and record its encoder, input channels, training normalization, and supported tile size before real-scene inference. Set `OIL_SPILL_MODEL_PATH` locally; do not commit weights.
- Tested: AST syntax parsing passed. Runtime smoke/pytest are blocked locally: system Python 3.14 lacks NumPy/PyTorch/pytest, and the repository `.venv` points to a missing Python 3.11 executable.
- Commit: Not committed.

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
