# MASTER_CONTEXT.md
# AI-Powered Oil Spill Forensics & Environmental Impact Intelligence

> SINGLE SOURCE OF TRUTH (SSOT)
> Every human and every AI agent must read this file before changing architecture, APIs, shared schemas, repo structure, or integration behavior.

---

## 0. What We Are Building

We are building a 5-day hackathon MVP that turns Sentinel-1 SAR imagery into an oil-spill investigation and environmental-response workflow.

Core flow:

```text
Sentinel-1 SAR
    ↓
TEAM 1 — AI Spill Detection
    ↓
spill polygon + centroid + area + confidence
    ↓
TEAM 2 — Spill Forensics
    ↓
reverse hindcast + source corridor + candidate vessels
    ↓
TEAM 3 — Environmental Intelligence + Product
    ↓
environmental risk + map + report
```

The final product should answer:

1. Where is the spill?
2. Where may it have come from?
3. Which vessels were relevant to the source corridor/time window?
4. Which sensitive ecosystems could be exposed?
5. What should responders prioritize?

The project must NOT claim:
- a candidate vessel definitely caused the spill;
- specific animals were harmed unless actual observational evidence exists;
- the hindcast is proof rather than an estimate;
- the environmental score is a validated mortality prediction.

Preferred language:
- candidate vessel
- relevance score
- probable/source corridor
- potential exposure
- environmental vulnerability/risk
- decision-support tool

---

## 1. Hackathon Constraints

- Build window: 5 days.
- Team structure: 3 teams × 2 people = 6 people.
- Each two-person team must be able to learn and build its owned core in about 2 days.
- Days 3–5 are primarily for integration, environmental layer, polish, testing, fallbacks, and presentation.
- AI coding assistants are allowed/expected.
- Pretrained models and sample/precomputed data are preferred over training large models from scratch.
- A working, integrated demo is more valuable than sophisticated isolated modules.

MVP-first rules:
- no microservices;
- no Redis/Celery unless absolutely required;
- no production database unless required;
- no auth;
- no large-scale live AIS ingestion;
- no model training from scratch;
- no unnecessary state-management framework;
- no architecture rewrite during final 48 hours.

---

## 2. Technology Baseline

### Shared
- Git + GitHub
- JSON + GeoJSON
- Python 3.11 recommended
- WGS84 / EPSG:4326 for API-facing GeoJSON
- coordinate order: `[longitude, latitude]`
- one `incident_id` shared across all results

### Team 1
- Python
- PyTorch
- segmentation_models_pytorch / U-Net++
- Rasterio
- GeoPandas
- Shapely
- optional SNAP/GDAL only when preprocessing requires it

### Team 2
- Python
- OpenDrift/OpenOil
- Pandas
- GeoPandas
- Shapely
- sample ERA5/current inputs
- synthetic/sample AIS

### Team 3
- Python
- scikit-learn lightweight environmental risk model
- GeoPandas/Shapely
- React
- Leaflet
- FastAPI integration
- ReportLab or simple HTML → PDF

### Backend
One shared FastAPI application. Do not create three separate deployed backends for the MVP.

---

## 3. Repository Layout

```text
project/
├── MASTER_CONTEXT.md
├── contexts/
│   ├── TEAM1_CONTEXT.md
│   ├── TEAM2_CONTEXT.md
│   └── TEAM3_CONTEXT.md
├── backend/
│   ├── main.py
│   ├── schemas.py
│   └── routes/
├── team1_detection/
│   ├── inference.py
│   ├── preprocess.py
│   └── geometry.py
├── team2_forensics/
│   ├── hindcast.py
│   ├── ais.py
│   └── scoring.py
├── team3_environment/
│   ├── impact.py
│   ├── risk_model.py
│   └── report.py
├── frontend/
├── data/
├── outputs/
│   ├── sample_spill.geojson
│   ├── sample_hindcast.geojson
│   ├── sample_vessels.geojson
│   └── sample_environment.geojson
└── docs/
```

---

## 4. Team Ownership

### TEAM 1 — AI Spill Detection
Owns:
- Sentinel-1 input/preprocessing needed for inference;
- pretrained U-Net++ inference;
- segmentation mask;
- basic look-alike/noise filtering;
- spill polygon;
- centroid;
- area;
- confidence;
- `/detect` processing function.

Does NOT own:
- OpenDrift;
- AIS;
- environmental model;
- frontend.

### TEAM 2 — Spill Forensics & Vessel Attribution
Owns:
- reverse hindcast;
- source corridor;
- environmental forcing data used by hindcast;
- AIS/sample AIS;
- vessel spatial/temporal matching;
- candidate relevance score;
- `/hindcast`;
- `/attribute`.

Does NOT own:
- segmentation model;
- environmental risk model;
- main frontend.

### TEAM 3 — Environmental Intelligence + Integration/Product
Owns:
- environmental GIS layers;
- exposure/overlap calculations;
- lightweight environmental risk model;
- `/impact`;
- React + Leaflet frontend;
- final API orchestration;
- report generation;
- end-to-end integration testing.

Team 3 is the integration owner, but may not silently change another team's contract.

---

## 5. Shared Contracts

### `/detect` response

`spill_geojson.geometry.type` may be `Polygon` or `MultiPolygon` so disconnected
spill regions are preserved without changing the surrounding response structure.

```json
{
  "incident_id": "INC001",
  "detection_time": "2026-08-30T12:00:00Z",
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

### `/hindcast` request

```json
{
  "incident_id": "INC001",
  "centroid": [74.81, 12.51],
  "detection_time": "2026-08-30T12:00:00Z",
  "hours_back": 24
}
```

### `/hindcast` response

```json
{
  "incident_id": "INC001",
  "trajectory": {
    "type": "Feature",
    "geometry": {"type": "LineString", "coordinates": []},
    "properties": {}
  },
  "source_corridor": {
    "type": "Feature",
    "geometry": {"type": "Polygon", "coordinates": []},
    "properties": {}
  }
}
```

### `/attribute` response

```json
{
  "incident_id": "INC001",
  "candidate_vessels": [
    {
      "vessel_id": "VESSEL_A",
      "relevance_score": 87,
      "distance_km": 2.3,
      "time_gap_minutes": 18,
      "reason": "Close spatial and temporal match to source corridor"
    }
  ]
}
```

### `/impact` response

```json
{
  "incident_id": "INC001",
  "risk_score": 82,
  "overall_risk": "HIGH",
  "affected_features": {
    "coral_reef": "HIGH",
    "mangrove": "MEDIUM",
    "protected_area": "LOW"
  },
  "impact_geojson": {
    "type": "FeatureCollection",
    "features": []
  }
}
```

Schema changes require the Change Protocol below.

---

## 6. How the Teams Link Together

```text
TEAM 1
SAR → spill
        │
        ├────────────→ TEAM 3 displays spill immediately
        │
        ▼
TEAM 2
spill → hindcast → source corridor → vessels
        │
        ├────────────→ TEAM 3 displays trajectory/vessels
        ▼
TEAM 3
spill + trajectory + environmental data
        ↓
impact/risk
        ↓
frontend + PDF
```

All geographic payloads crossing team boundaries use GeoJSON.
All API calls use the same `incident_id`.
Team-internal implementation can change without affecting other teams if contracts remain unchanged.

---

## 7. Two-Day Parallel Development Strategy

All teams start on Day 1 with fake/dummy contract-compliant inputs so nobody waits for another team.

### Day 1
- Person A on each team: learn only the core technical concept, then implement core engine.
- Person B on each team: learn the surrounding data/API/tooling, then implement adapter/tests/fallback.
- End of Day 1: each team must produce contract-compliant dummy or partial outputs.

### Day 2
- Complete team-owned MVP.
- Add tests.
- Freeze first version of team contract.
- Team 3 must already be able to visualize dummy outputs.
- End of Day 2: every team must be callable independently.

### Day 3
- Real integration.
- Replace dummy inputs with upstream outputs.
- Fix contract mismatches.

### Day 4
- Environmental polish, ranking explanations, map UI, report.
- Add optional features only if core works.

### Day 5
- No architecture changes.
- Test demo.
- Test fallback.
- Prepare presentation and backup outputs.

---

## 8. AI Agent Onboarding — MUST ASK BEFORE CODING

Whenever this project/context is given to a new AI, the AI must first ask the human operator these questions if not already answered in the current session:

1. Which team are you on: Team 1, Team 2, or Team 3?
2. Which person are you: Person A or Person B?
3. Which AI coding tool are you using?
   - Claude Code
   - Codex CLI
   - Cursor
   - Cline
   - GitHub Copilot
   - Gemini CLI
   - Aider
   - another tool
4. Is the AI running as a CLI/agent with permission to read and edit repository files automatically?
5. Can it run shell commands/tests?
6. Can it run Git commands?
7. Can it create commits?
8. Can it push to the remote repository, or must a human push?
9. Is it running inside October, or directly on the machine/IDE?
10. Which branch/worktree/repository is it currently allowed to modify?
11. Has the latest `MASTER_CONTEXT.md` and team context been pulled?
12. What is the task being attempted right now?

If the AI can edit files automatically:
- it should inspect existing files before writing;
- patch existing code instead of replacing blindly;
- run tests;
- show changed files;
- update context/status when required.

If the AI cannot edit files:
- it must output exact file paths;
- provide full copy/paste-ready code or minimal diffs;
- give commands the human should run;
- provide a verification checklist;
- never pretend changes were applied.

If Git write/push permissions are unavailable:
- explicitly say so;
- provide commit message and commands;
- do not claim a push occurred.

---

## 9. Context Synchronization Rules

There are four context files:
- `MASTER_CONTEXT.md`
- `contexts/TEAM1_CONTEXT.md`
- `contexts/TEAM2_CONTEXT.md`
- `contexts/TEAM3_CONTEXT.md`

### Update ONLY the team context when:
- internal implementation changes;
- internal library/function/file changes;
- team-specific bug found/fixed;
- experiment result;
- team-specific fallback;
- team task status changes;
- no cross-team API/schema behavior changes.

### Update BOTH team context + MASTER_CONTEXT when:
- shared API changes;
- JSON/GeoJSON schema changes;
- endpoint renamed/added/removed;
- repo directory used by other teams changes;
- technology used by more than one team changes;
- shared coordinate/CRS convention changes;
- shared data source changes;
- integration sequence changes;
- a major feature enters/leaves MVP scope;
- a team dependency changes.

### Update ALL affected team contexts + MASTER_CONTEXT when:
Example:
Team 1 changes centroid from `[lon, lat]` array to GeoJSON Point.
This affects Teams 1, 2, 3 → update Master + all three contexts BEFORE merge.

### Never:
- change a shared contract only in code;
- update Master without updating an affected team context;
- let an AI "clean up" unrelated context sections;
- overwrite another team's status;
- delete decision history during the hackathon.

---

## 10. Context Update Template

Every meaningful update appended to the relevant context:

```markdown
## CHANGE LOG

### 2026-08-30 — <short title>
- Changed by: Team X / Person A
- Files changed:
  - path/file.py
- What changed:
- Why:
- Contract impact: NONE / LOW / MEDIUM / HIGH
- Other teams affected:
- Action required:
- Tested:
- Commit:
```

Shared decisions also go to Master:

```markdown
## DECISION LOG

### D-00X — <decision>
- Status: APPROVED
- Date:
- Reason:
- Affected teams:
- Contract/API impact:
```

---

## 11. Git & Repo Workflow

Recommended:
- one shared GitHub repository for the hackathon;
- team branches or worktrees;
- short-lived task branches.

Suggested branches:
```text
main
team1/detection
team2/forensics
team3/environment-product
```

Safer alternative:
```text
feature/t1-unet-inference
feature/t2-hindcast
feature/t3-leaflet-map
```

### Before starting work
1. `git pull`
2. read latest Master context
3. read team context
4. inspect current branch
5. check open integration changes
6. run existing smoke test if available

### Before committing
1. run relevant tests;
2. confirm contract compatibility;
3. update team context if status/implementation changed;
4. update Master if shared behavior changed;
5. inspect `git diff`;
6. commit code + appropriate context update together.

### Before merging
1. integration owner or other-team reviewer checks contract;
2. frontend/dummy consumer test passes;
3. fallback still works;
4. no unexplained schema change.

### When to push
Push after:
- a small working milestone;
- a contract-compatible endpoint works;
- a bug fix is tested;
- end of each work block/day.

Do NOT wait until the end of the day with large unpushed changes.

### Never push directly to `main` if multiple people are editing simultaneously.
Use PR/merge review or at least peer review.

---

## 12. Integration Freeze

End of Day 2:
- v1 shared schemas freeze.

End of Day 3:
- architecture freeze.

Final 48 hours:
- only bug fixes, polish, data tuning, tests, demo fallbacks.
- shared contract changes require explicit approval from integration owner + affected teams.

---

## 13. Fallback Contract

Fallback outputs MUST use exactly the same schemas as live outputs.

```text
outputs/sample_spill.geojson
outputs/sample_hindcast.geojson
outputs/sample_vessels.geojson
outputs/sample_environment.geojson
```

Frontend cannot know whether data came from live processing or fallback.
This makes the demo resilient.

---

## 14. October Integration (Optional)

If October is used:
- each team/person/AI agent should have a clearly named worker;
- connect only agents that need to communicate;
- preserve separate team context while sharing Master context;
- use explicit task ownership and dependencies;
- use Git worktrees/branches so two agents do not edit the same files blindly;
- one integration agent can watch shared schemas/tests;
- human operator keeps final merge authority.

Suggested worker names:
```text
T1-A-Detection
T1-B-GeometryAPI
T2-A-Hindcast
T2-B-AISScoring
T3-A-Environmental
T3-B-FrontendIntegration
Integration-Guardian
```

Suggested cross-agent messages:
```text
CONTRACT_CHANGE_PROPOSED
BLOCKER
READY_FOR_INTEGRATION
TEST_FAILURE
MERGE_REQUIRED
```

October is optional. The repo + context rules remain the source of truth even if October is used.

---

## 15. AI Master Prompt

Paste this into any AI working on the project:

```text
Read MASTER_CONTEXT.md and the context file for my team completely before changing anything.

First determine:
1. my team;
2. whether I am Person A or Person B;
3. what AI/tool environment I am using;
4. whether you can directly edit files/run commands/use Git;
5. my current branch/worktree;
6. whether my task changes a shared contract.

If any of 1–5 is unknown, ask me before coding.

Then:
- inspect the repo;
- reuse existing code;
- do not duplicate another team's responsibility;
- use the established stack;
- keep all API/GeoJSON schemas compatible;
- implement the smallest working hackathon solution;
- create/run a minimal test;
- state what files changed;
- update the team context when implementation/status changes;
- update MASTER_CONTEXT.md only if a shared contract/architecture/decision changes;
- do not claim files were edited, tests run, commits made, or pushes completed unless you actually performed them.

At completion return:
DONE:
FILES:
TESTS:
CONTRACT IMPACT:
CONTEXT UPDATED:
COMMIT/PUSH STATUS:
NEXT DEPENDENCY:
```

---

## 16. Current MVP Completion Definition

The MVP is done when:

```text
sample or real SAR
→ /detect
→ spill on map
→ /hindcast
→ trajectory on map
→ /attribute
→ candidate vessels on map
→ /impact
→ environmental risk/layers
→ report
```

AND:
- one precomputed end-to-end incident works offline;
- a clean-machine run procedure exists;
- no team must manually transform another team's output during demo;
- all displayed claims use careful forensic/risk language.

---

## DECISION LOG

### D-001 — Preserve disconnected detections as Polygon or MultiPolygon
- Status: APPROVED
- Date: 2026-09-02
- Reason: A binary spill mask may contain multiple disconnected valid regions, which cannot be represented correctly by a single GeoJSON Polygon.
- Affected teams: Teams 1, 2, and 3
- Contract/API impact: LOW — `spill_geojson` remains a GeoJSON Feature in the existing `/detect` response; only `geometry.type` is broadened from `Polygon` to `Polygon` or `MultiPolygon`.

---

## CHANGE LOG

### 2026-09-02 — MVP `/detect` upload endpoint implemented
- Changed by: Team 1
- Files changed:
  - backend/main.py
  - requirements.txt
  - tests/test_api.py
- What changed: Added multipart `POST /detect` for georeferenced two-band SAR GeoTIFF uploads, optional caller incident IDs, stateless UUID-based fallback IDs, current UTC detection time, final Team 1 inference orchestration, and controlled validation/no-spill errors.
- Why: Expose the completed Team 1 pipeline through the existing shared DetectResponse contract for Team 2 consumption.
- Contract impact: NONE — response keys and GeoJSON conventions are unchanged.
- Other teams affected: Team 2 may POST `multipart/form-data` with `file` and optional `incident_id`; Team 3 may consume the same response.
- Action required: Consumers should handle HTTP 422 `no_spill_detected` without expecting fabricated geometry.
- Tested: Full repository suite passed; real Oil/00109 upload returned HTTP 200 and the previously verified 3-component MultiPolygon response.
- Commit: Not committed.
