# CropSense AI — Backend

FastAPI service: a drawn polygon in, a crop prediction with uncertainty out.

Full design and phasing: [`docs/EXECUTION_PLAN.md`](../docs/EXECUTION_PLAN.md).

---

## Run it

```bash
cd backend
pip install -r requirements.txt

# A structurally valid placeholder model so the API can start.
# Replace with the real bundle — see "Model bundles" below.
python tools/make_placeholder_bundle.py

uvicorn app.main:app --reload      # → http://localhost:8000/docs
```

No `.env` is required. Without one the service runs in **offline mode**:
synthetic embeddings and a fixed land-cover verdict. Both are labelled as
placeholders in every response, so nothing can be mistaken for a real result.

For live data, copy `.env.example` to `.env` and fill in the Earth Engine
section — that is the only credential the pipeline needs.

```bash
python tools/check_earth_engine.py   # verify the credential before trusting it
```

### Earth Engine service accounts need TWO roles

The one thing that reliably goes wrong. A service account must have both:

| Role | Why |
|---|---|
| `roles/earthengine.viewer` (Earth Engine Resource Viewer) | read Earth Engine data |
| `roles/serviceusage.serviceUsageConsumer` (Service Usage Consumer) | call the API on the project at all |

With only the first, authentication succeeds and then every call fails with
*"Caller does not have required permission to use project ..."*. The preflight
tool detects that case specifically and prints the fix.

Keep the JSON key out of git. `backend/secrets/` is gitignored; a relative
`EE_SERVICE_ACCOUNT_KEY` is resolved against `backend/`, so the same `.env`
works whatever directory the process starts from.

## Layout

```
app/
├── main.py            app factory, middleware, exception handlers
├── settings.py        typed config, validated at boot
├── schemas.py         request/response models
├── errors.py          typed exceptions → HTTP status codes
├── routers/
│   ├── predict.py     POST /api/v1/predict
│   ├── meta.py        /regions /classes /models /season /limits /history /services
│   └── health.py      /health (liveness), /ready (readiness)
└── services/
    ├── spatial.py      validation, area, subdivision
    ├── registry.py     which models are deployed, and which one answers where
    ├── landcover.py    Dynamic World screening
    ├── embedding.py    AlphaEarth via Earth Engine, with an LRU cache
    ├── classifier.py   prediction and uncertainty (pure inference)
    ├── similarity.py   Qdrant nearest labelled fields  (optional)
    ├── persistence.py  PostGIS storage                 (optional)
    └── pipeline.py     orchestration — the only module that knows the order
```

## The request path

```
validate → route to a model → land-cover gate → embed → classify
         → subdivide → similarity → persist
```

Ordered so the cheapest rejection happens first, and no Earth Engine call is
ever spent on a request that was always going to be refused. Similarity and
persistence come last and are non-fatal: a Qdrant or PostGIS outage degrades the
response, it never costs the user their prediction.

A request ends in one of three ways, and only the third is an error:

| Outcome | Status | Meaning |
|---|---|---|
| prediction | 200, `early_stopped=false` | classes, probabilities, uncertainty, per-cell grid |
| refusal | 200, `early_stopped=true` | outside the region, not cropland, or no satellite data. `stop_reason` says which |
| bad input | 422 | polygon too large, too small, malformed. `error.message` is written for the user |

Upstream problems (Earth Engine down or over quota) are **503** with
`Retry-After`, never 500, and never leak a credential path.

## Model bundles

A bundle is a directory, not a bare pickle:

```
models/rabi_gse_v1/
├── head.joblib      fitted classifier with predict_proba
├── scaler.joblib    the StandardScaler its inputs were standardised with
├── classes.json     ordered class names + training counts
├── ood_stats.npz    training mean + inverse covariance, for the novelty score
└── manifest.json    dims, CV scores, region bbox, provenance
```

The scaler ships **with** the head on purpose. Serving unscaled embeddings to a
head trained on scaled ones does not raise — it returns plausible wrong answers
indefinitely. `classifier.py` refuses to load a bundle without one.

Class names come from `classes.json`, never from a list in the backend.

Produce a real bundle on amgpus:

```bash
cd /home/priyanka/weak_super
ACTIVE_DATASET=rabi python 25_export_serving_bundle.py --model gse
```

It cross-validates under the spatial GroupKFold protocol, refits on all rows for
serving, and writes the measured region bbox into the manifest so the region
guard can be set from data rather than guessed.

## Tests

```bash
python -m pytest tests/ -q      # 73 tests
```

- `test_spatial.py` — every validation rule and the subdivision behaviour.
- `test_api.py` — the contract the frontend depends on: which failures are 4xx,
  which are a 200 with `early_stopped`, region routing, and that both optional
  services degrade without costing a prediction.
- `test_settings.py` — config parsing and the boot-time coherence checks.
- `conftest.py` pins the offline configuration **before** any app import, so the
  suite never depends on whichever `.env` happens to be on the machine. Without
  it, a developer with `EE_ENABLED=true` gets a suite that hangs on the network.

## Notes worth knowing

- **AlphaEarth is annual.** One vector per location per year, so a prediction is
  never "today". Every response carries a `season` block and the UI shows it as
  a banner. This is also why the embedding cache is correct rather than merely
  convenient: re-querying the same field in the same season is genuinely the
  same number.
- **Coverage is data, not code.** Each bundle declares its own `region_bbox`,
  and `registry.py` routes a request to the bundle covering it. AlphaEarth is
  already worldwide, so widening coverage means training another head and
  dropping it into `models/` — no code change. Nothing covers the point →
  `out_of_region`, because a confident softmax over Indian crops for a field in
  Brazil is worse than an error.
- **One model per region, not an ensemble per request.** The project's own
  two-dataset study found every fusion strategy lost to the best single model on
  DACIA, and on Rabi the apparent accuracy gain came with a kappa drop. Benefit
  tracks the competence handicap, not representational diversity.
- **No GPU, no CDSE.** The v1 serving path is AlphaEarth via Earth Engine.
  `torch` and `rasterio` are not dependencies; they return only if the
  Prithvi/CROMA route is added later.
