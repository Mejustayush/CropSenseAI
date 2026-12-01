# CropSense AI — Full-Stack Execution Plan

**Goal:** a working web app where a user draws a polygon and gets back a crop
prediction, a confidence/uncertainty map, similar fields, and a report — with
every step backed by real data rather than a mock.

**Guiding rule for v1:** whatever accuracy the classification head gives is
accepted. The objective is a complete, honest pipeline. Accuracy work (AGROVOC,
better heads, ensembles) comes after, and slots in without touching the UI.

Written 2026-08-07. Supersedes the pipeline sketch in `docs/ARCHITECTURE.md`,
which describes the CDSE + Prithvi route we are not taking for v1 (see §1).

---

## 0. Where the project actually stands

Measured, not assumed:

| Component | State |
|---|---|
| `backend/main.py` | FastAPI, 2 endpoints, works |
| `backend/pipeline.py` | orchestration correct, **but every ML step is a mock** |
| `_dummy_embedding()` | patch statistics + seeded noise, `pipeline.py:186` |
| `_classify()` | **fixed random matrix**, `pipeline.py:239` |
| `_mock_similarity()` | synthetic perturbed vectors, `pipeline.py:255` |
| `dynamic_world.py` | real Earth Engine code written, gated behind `EE_ENABLED=false` |
| `satellite_fetcher.py` | real CDSE code written, falls back to synthetic |
| `frontend/` | React 18 + Vite + Leaflet + leaflet-draw + Turf + Recharts, works |
| trained heads | **DACIA only** (Romania, 8 classes). Nothing for UP Rabi. |
| UI crop labels | 7 classes — **wrong**, Rabi has 10 |

So the skeleton is sound and the flesh is missing. Nothing needs to be thrown
away; the mocks need to be replaced one at a time behind the same interfaces.

---

## 0b. Status

| Phase | State |
|---|---|
| 0 — backend restructure | **done**, 65 tests |
| 1 — Earth Engine live | **blocked** on a service account |
| 2 — trained head | export script written; needs an amgpus run |
| 3 — uncertainty + subdivision | **done** |
| 4 — MapLibre frontend | **done**, builds clean |
| 5 — PostGIS + Qdrant | **done** (code + docker-compose); needs populating |
| 6 — deploy | not started |

---

## 0c. Going global: coverage is a deployment step, not a code change

The single most useful fact in this design:

> **AlphaEarth is already worldwide.** Google publishes annual embeddings for the
> whole planet.

So the *embedding* half of the pipeline needs nothing at all to cover the Earth.
What is regional is the **head** — trained on UP Rabi labels, knows ten Indian
crops. Widening coverage therefore means **adding trained heads**.

`services/registry.py` implements this. Every directory under `backend/models/`
is a bundle; each manifest declares:

```jsonc
{
  "model_id":    "rabi_gse_v1",
  "region_name": "Uttar Pradesh, India",
  "region_bbox": [77.0, 23.8, 84.7, 30.5],
  "priority":    10,          // higher wins where regions overlap
  "embed_dim":   64,
  "cv_scores":   { ... }      // the honest spatial-CV numbers
}
```

A request routes to the bundle covering its centroid. Nothing covers it →
`out_of_region`, listing what *is* supported. `GET /api/v1/regions` returns every
covered area as GeoJSON, and the map shades exactly those.

**Adding Punjab** is then: run `25_export_serving_bundle.py` against Punjab
labels, drop `punjab_gse_v1/` into `models/`, restart. No code change.

A genuinely global head can declare no bbox at all and act as the fallback for
anywhere no regional head reaches, with a low priority so regional heads win.

### Why not ensemble several models per prediction

Because this project's own two-dataset study says it does not work:

- **DACIA**: every fusion strategy lost to the best single model in all five
  folds — Top-K −5.21, stacking −2.69, SVD fusion −15.82 points.
- **Rabi**: Top-K gained +0.67% accuracy while **kappa fell 0.301 → 0.262** and
  macro-F1 26.4% → 22.9%. The gain came from shifting predictions toward Wheat
  and vanishes on any metric majority-guessing cannot fake.
- The conclusion drawn was that ensemble benefit tracks the **competence
  handicap**, not representational diversity.

So: many models, **one per region, chosen by geography**. The manifests carry the
CV scores needed to compute the handicap, so if several comparably-strong heads
ever cover one region the decision can be revisited on evidence rather than
assumption.

---

## 1. The decision that shapes everything: AlphaEarth over Prithvi

The original architecture assumed: fetch a Sentinel-2 patch from CDSE, push it
through Prithvi/CROMA on the A40, classify the 768-dim embedding.

**We are serving AlphaEarth/GSE instead.** The reasons are specific to this
project, not general preference:

1. **It is the best model on the data the UI actually targets.** On UP Rabi,
   AlphaEarth leads at 62.01%; CROMA is 7th of 8 (56.28%) and Prithvi 6th
   (57.32%). CROMA's dominance is a DACIA (Romania) result and does not transfer
   — your own two-dataset analysis says exactly this.
2. **It removes an entire credential and an entire failure mode.** AlphaEarth is
   `route: "rs_embed_cloud"` (`config_v4.py:242-253`) — lat/lon + year in,
   64-dim vector out, fetched from Earth Engine. The *same* Earth Engine
   credential Dynamic World already requires. No CDSE account, no Sentinel-2
   download, no cloud-cover filtering, no mosaicking.
3. **It removes the GPU from the serving path.** The backend becomes a CPU
   service that can run anywhere, which matters because it makes local
   development identical to production.

What we give up, stated plainly:

- **Annual embeddings only.** AlphaEarth gives one vector per location per year.
  We cannot offer "predict for 12 March". Every prediction must be labelled
  *Rabi season, year N* in the UI. This is a real limitation, not a detail.
- **64 dimensions.** Macro-F1 is 26.4% — the head leans heavily on Wheat.
  Accuracy per class for minority crops will be poor and the UI must not hide it.
- **No patch imagery to show the user.** There is no 64×64 array to render as an
  RGB thumbnail. If we want a preview chip, it needs a separate lightweight
  Sentinel-2 fetch (deferred; see §8).

`model_id` stays in the request, so Prithvi/CROMA can be added later as a second
route without an API change.

---

## 2. Target architecture

```
┌──────────────────────────────────────────────────────────────────┐
│ FRONTEND — React 18 + Vite + MapLibre GL JS                      │
│  • basemap: ESRI World Imagery (raster source — no API key)      │
│  • draw: terra-draw (polygon + rectangle)                        │
│  • client guards: area, vertex count, self-intersection          │
│  • results: prediction, probabilities, uncertainty map, similars │
└───────────────────────────┬──────────────────────────────────────┘
                            │ POST /api/v1/predict
┌───────────────────────────▼──────────────────────────────────────┐
│ BACKEND — FastAPI (CPU only)                                     │
│                                                                  │
│  1. validate     shapely repair · EPSG:6933 area · CRS · bounds  │
│  2. region gate  centroid inside supported region?               │
│  3. land cover   GEE Dynamic World → crop / non-crop  ─┐         │
│  4. embed        GEE AlphaEarth → 64-dim              │ early    │
│  5. classify     scaler + head → 10 classes           │ stop     │
│  6. uncertainty  entropy · margin · OOD distance      │          │
│  7. subdivide    per-cell predictions for mixed fields│          │
│  8. similarity   Qdrant top-K                         │          │
│  9. persist      PostGIS                              │          │
└───────────────────────────┬──────────────────────────┴──────────┘
                            │
     ┌──────────────────────┼──────────────────────┐
     ▼                      ▼                      ▼
 Earth Engine           PostGIS                 Qdrant
 (DW + AlphaEarth)   (polygons, runs)      (embedding KB)
```

**One credential for v1: a Google Earth Engine service account.** Everything
else is self-hosted or keyless.

---

## 3. Phases

Ordered so each phase ends with something demonstrable, and so the phases that
need no credentials come first.

### Phase 0 — Backend restructure *(no credentials needed)*

The flat backend is fine at 1,081 lines but will not survive PostGIS + Qdrant +
uncertainty + subdivision. Restructure now, while it is cheap.

```
backend/
├── app/
│   ├── main.py                 FastAPI app factory, middleware, routers
│   ├── settings.py             pydantic-settings, typed, validated at boot
│   ├── schemas.py              all request/response models
│   ├── errors.py               typed exceptions → HTTP codes
│   ├── routers/
│   │   ├── predict.py          POST /api/v1/predict
│   │   ├── health.py           /health (liveness), /ready (deps reachable)
│   │   └── meta.py             /api/v1/models, /api/v1/classes, /api/v1/region
│   └── services/
│       ├── spatial.py          validation, area, centroid, grid subdivision
│       ├── landcover.py        Dynamic World
│       ├── embedding.py        AlphaEarth (+ future Prithvi route)
│       ├── classifier.py       bundle loading, predict, uncertainty
│       ├── similarity.py       Qdrant
│       └── persistence.py      PostGIS
└── tests/
```

Deliverable: identical behaviour to today, restructured, with tests.

### Phase 1 — Earth Engine live *(needs the GEE service account)*

- Real Dynamic World, replacing the mock.
- Real AlphaEarth embedding fetch.
- Response caching keyed on rounded centroid + year (AlphaEarth is annual, so
  the same field re-queried is genuinely the same vector — cache aggressively).
- Retry with backoff; GEE quota errors surfaced as `503` not `500`.

Deliverable: real 64-dim embeddings from a drawn polygon.

### Phase 2 — A real classification head

Nothing here can be faked; this is the actual model.

1. On amgpus, train on the Rabi GSE embeddings under the **spatial** protocol
   (`GroupKFold` on KMeans blocks — `scripts/rabi_data.py` already does the
   blocking, and this is the protocol that avoids the leakage flagged in the
   register).
2. Export a **versioned bundle**, not a bare pickle:
   ```
   models/rabi_gse_v1/
   ├── head.joblib          fitted classifier
   ├── scaler.joblib        the StandardScaler — refusing to ship this is how
   │                        embeddings silently get fed at the wrong scale
   ├── classes.json         10 ordered class names + train counts per class
   └── manifest.json        model_id, embed_dim=64, train date, CV scores,
                            source script + git SHA, region bbox
   ```
3. Backend loads the bundle at startup, asserts `embed_dim` matches what the
   embedding service returns, and fails fast on mismatch.

Deliverable: real predictions over the 10 real Rabi classes.

### Phase 3 — Uncertainty and heterogeneous fields

- **Uncertainty**: predictive entropy (normalised 0-1), top-1 margin, and an
  abstain threshold. Below it the UI says *"uncertain — not confident enough to
  name a crop"* rather than showing a wrong label confidently.
- **OOD distance**: Mahalanobis distance of the query embedding to the training
  set. Flags "this field does not look like anything the model was trained on".
- **Subdivision** (your Problem 1): tile the polygon into a grid of cells sized
  to the AlphaEarth resolution, fetch one embedding per cell, classify each,
  then merge adjacent same-class cells. Returns per-cell predictions the frontend
  renders as a choropleth + an entropy heat layer. Falls back to a single
  centroid prediction when the polygon is too small to tile.

Deliverable: uncertainty map and mixed-field handling.

### Phase 4 — MapLibre frontend

- Replace Leaflet with MapLibre GL JS; `terra-draw` for the draw controls.
- ESRI World Imagery as a raster source (no key), labels overlay on top.
- Render: drawn polygon, per-cell prediction fill, uncertainty heat layer,
  early-stop state, similar-field markers.
- Keep the existing Recharts dashboard; add an uncertainty panel and an explicit
  **season banner** (*"Rabi 2024 — Nov 2023 to Mar 2024"*) so nobody reads the
  prediction as live.

Deliverable: the UI in its target form.

### Phase 5 — PostGIS + Qdrant *(you asked for these explicitly)*

**PostGIS** (`postgis/postgis` in Docker):
```sql
aoi          id, geom(Polygon,4326), area_m2, centroid(Point,4326),
             created_at, session_id, GIST index on geom
prediction   id, aoi_id FK, model_version, predicted_class, confidence,
             entropy, probabilities JSONB, land_cover JSONB,
             embedding_ref, created_at
cell         id, prediction_id FK, geom, class, confidence, entropy
```
Every drawn polygon and every prediction is persisted. Gives history, an audit
trail, and the data for a "my past queries" panel.

**Qdrant** (`qdrant/qdrant` in Docker):
- Collection `rabi_gse_v1`, 64-dim, cosine.
- Populated offline from the existing Rabi embeddings + labels + coordinates,
  payload `{class, lon, lat, year, source}`.
- Live query returns top-K similar fields with their ground-truth labels — this
  is the "similar fields" panel, and it also gives a second, retrieval-based
  opinion to compare against the head.

Deliverable: persistence + real similarity search.

### Phase 6 — Deployment

nginx on amgpus: `/` → React build, `/api/` → uvicorn on :8000. Docker for
PostGIS + Qdrant. Conda env for Python. Systemd units so it survives reboot.

### Phase 7+ — Accuracy work (explicitly out of v1 scope)

AGROVOC semantic prior, better heads, ensemble fusion, OpenMatch/ZeroMatch
adaptation, LLM report agent. All of these change `services/classifier.py` and
nothing else.

---

## 4. The small things that are easy to miss

These are the details that decide whether the app feels finished. Each is a
concrete check with a defined behaviour.

### 4.1 Polygon validation

| Check | Rule | Response |
|---|---|---|
| Geometry type | `Polygon` only | 422 — MultiPolygon/Point rejected with a clear message |
| CRS | must be EPSG:4326 | 422 — GeoJSON is lon/lat by spec; reject anything with a `crs` member saying otherwise |
| **Max area** | ≤ 1 km² | 422, and blocked client-side first so it never reaches the network |
| **Min area** | ≥ 0.05 ha (500 m²) | 422 — smaller than ~2×2 AlphaEarth pixels; the embedding would be dominated by neighbours |
| Vertex count | ≤ 1000 | 422 — guards against a pasted coastline |
| Self-intersection | repair via `make_valid` | proceed; if repair yields a non-Polygon, 422 |
| Ring winding | normalise to RFC 7946 (exterior CCW) | silent fix |
| Holes | allowed; area computed net of holes | silent |
| Antimeridian | reject if bounds cross ±180 | 422 |
| Coordinate sanity | lon ∈ [-180,180], lat ∈ [-90,90] | 422 |
| NaN / Inf | reject | 422 |

Both client and server enforce area. Client-side for instant feedback, server-side
because the client cannot be trusted.

### 4.2 Non-crop screening — beyond argmax

Current code takes the single highest-probability Dynamic World class. That is
not enough:

- **Report the full class mixture**, not just the winner. A polygon that is 55%
  crops / 40% built is a very different thing from 95% crops, and the user should
  see that.
- **Coverage gate**: proceed only if `crops + grass ≥ 60%` of the polygon area.
  Between 40-60%, proceed but flag *"mixed land cover — prediction may be
  unreliable"*.
- **No DW data** (rare, high latitude / no recent cloud-free pass): proceed with
  a warning rather than blocking, and say so.
- **Date window**: query DW over the Rabi window, not all time, so a field that
  is built-up *now* but was cropland in the season is judged on the season.
- Return `dw_class`, `dw_label`, `dw_confidence`, `class_fractions`, `color`,
  `message` — the frontend already renders an `EarlyStopCard` from this shape.

### 4.3 Out-of-region guard — the one most likely to be forgotten

The head is trained on Uttar Pradesh Rabi crops. A polygon drawn in Brazil will
still produce a confident-looking softmax over Indian crops. That is worse than
an error.

- Hard bbox check on the centroid against the training region (UP, from
  `Rabi_gt_2024`). Outside it → `early_stopped` with reason
  `out_of_supported_region`, and the map shows the supported area.
- Inside the bbox but far from training data in embedding space (Mahalanobis) →
  prediction returned but flagged low-trust.
- `GET /api/v1/region` returns the supported bounds as GeoJSON so the frontend
  can draw it as an overlay before the user wastes a click.

### 4.4 Season and staleness

AlphaEarth is annual. The map basemap is current. A user will draw on a field
that looks bare today and get "Wheat".

- Every response carries `season: {label: "Rabi 2023-24", start, end, year}`.
- The UI shows it as a persistent banner on the result, not fine print.
- `GET /api/v1/models` reports which years the deployed bundle supports.

### 4.5 Caching, quotas, cost

Earth Engine has per-project quotas and every call costs latency (~1-3 s).

- Cache key: `round(lon,4), round(lat,4), year, layer`. 4 dp ≈ 11 m, which is
  the AlphaEarth pixel — so this is lossless in practice.
- In-process LRU for v1; Redis when there is more than one worker.
- Per-IP rate limit on `/predict`.
- Single-flight: identical concurrent requests share one GEE call.

### 4.6 Failure behaviour

| Failure | Code | UI |
|---|---|---|
| Polygon invalid / too large / too small | 422 | inline form error, no map reset |
| Outside supported region | 200, `early_stopped` | region card + supported-area overlay |
| Not cropland | 200, `early_stopped` | existing `EarlyStopCard` |
| GEE unauthenticated | 503 | "service misconfigured" — never leak the key path |
| GEE quota / timeout | 503 + `Retry-After` | "busy, retry shortly", retry button |
| Model bundle missing | fail at **startup**, not per-request | `/ready` returns unhealthy |
| Qdrant/PostGIS down | 200, degraded | prediction still returned, similarity panel shows "unavailable" |

Similarity and persistence are **non-critical**: their failure must never cost
the user a prediction.

### 4.7 Numerical correctness

- Assert `len(embedding) == manifest.embed_dim` before the head sees it.
- **Always apply the exported scaler.** The single most likely silent bug in this
  system is serving unscaled embeddings to a head trained on scaled ones —
  it produces plausible, wrong answers.
- Class order comes from `classes.json`, never from a hardcoded list in the
  backend. The current 7-label list in `pipeline.py:33` is exactly this bug
  waiting to happen and gets deleted.

---

## 5. API surface (v1)

```
GET  /health                    liveness — no dependency checks
GET  /ready                     GEE reachable, bundle loaded, DB/Qdrant status
GET  /api/v1/models             deployed bundles, dims, supported years
GET  /api/v1/classes            ordered class names + train counts
GET  /api/v1/region             supported region as GeoJSON
POST /api/v1/predict            the main call
GET  /api/v1/predictions/{id}   retrieve a stored prediction (Phase 5)
```

`POST /api/v1/predict` response:
```jsonc
{
  "request_id": "uuid",
  "centroid": {"lon": 80.946, "lat": 26.846},
  "area_m2": 84213.5,
  "season": {"label": "Rabi 2023-24", "year": 2024, "start": "...", "end": "..."},
  "early_stopped": false,
  "stop_reason": null,              // non_cropland | out_of_region | null
  "land_cover": {"dw_class": "crops", "dw_confidence": 0.87,
                 "class_fractions": {"crops": 0.87, "grass": 0.08, "...": 0.05}},
  "model": {"id": "rabi_gse_v1", "backbone": "alphaearth", "embed_dim": 64},
  "prediction": {"class": "Wheat", "confidence": 0.71, "abstained": false},
  "probabilities": {"Wheat": 0.71, "Mustard": 0.12, "...": 0.0},
  "uncertainty": {"entropy": 0.34, "margin": 0.59, "ood_distance": 2.1,
                  "trust": "high"},        // high | medium | low
  "cells": [ {"geometry": {...}, "class": "Wheat",
              "confidence": 0.8, "entropy": 0.2} ],
  "similarity": [ {"class": "Wheat", "score": 0.94,
                   "lon": 80.9, "lat": 26.8} ],
  "processing_ms": 1840
}
```

---

## 6. Credentials and services

| What | Needed | When | How |
|---|---|---|---|
| **Google Earth Engine service account** | **yes — blocking** | Phase 1 | GCP project → enable Earth Engine API → register at `earthengine.google.com` → create service account → download JSON key → set `EE_SERVICE_ACCOUNT_EMAIL`, `EE_SERVICE_ACCOUNT_KEY`, `EE_PROJECT_ID`, `EE_ENABLED=true`. Serves **both** Dynamic World and AlphaEarth. |
| MapLibre basemap | no | — | ESRI World Imagery raster tiles, keyless |
| CDSE | no for v1 | Phase 7 | only if the Prithvi/CROMA route is added |
| PostGIS | no key | Phase 5 | `docker run postgis/postgis` |
| Qdrant | no key | Phase 5 | `docker run qdrant/qdrant` |
| LLM API | no | Phase 7 | only for the report/chat agent |

**The GEE service account is the only thing that blocks progress.** Everything up
to and including Phase 0 proceeds without it, and Phases 3-5 can be built against
a recorded-fixture mode.

One caveat worth checking early: AlphaEarth (`GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL`)
must be readable by the service account. It is a public dataset, but access is
worth verifying with a one-line probe before building on it.

---

## 7. Execution order

| # | Phase | Blocked by | Demonstrable outcome |
|---|---|---|---|
| 1 | Phase 0 restructure | — | same behaviour, testable structure |
| 2 | Phase 3a validation + region guard | — | every rule in §4.1/4.3 enforced |
| 3 | Phase 4 MapLibre migration | — | new map, same features |
| 4 | Phase 1 GEE live | **GEE key** | real land cover + real embeddings |
| 5 | Phase 2 trained head | amgpus run | real predictions, 10 classes |
| 6 | Phase 3b uncertainty + subdivision | 4, 5 | uncertainty map |
| 7 | Phase 5 PostGIS + Qdrant | 5 | persistence + similarity |
| 8 | Phase 6 deploy | all | live on amgpus |

Steps 1-3 need nothing from you and start immediately.

---

## 8. Deferred, with reasons

- **Celery + Redis.** The GEE round-trip is 1-3 s; a synchronous request is
  fine. Add the queue when subdivision over large polygons makes a request
  exceed ~10 s, not before.
- **Deck.gl.** Justified when rendering UP-wide prediction layers. MapLibre
  alone covers everything in v1, and Deck.gl layers onto MapLibre later without
  a rewrite.
- **Sentinel-2 preview thumbnail.** Nice for the UI, needs CDSE, not needed for
  a prediction.
- **Auth.** Prototype is open, per the existing security note.
- **Prithvi/CROMA route.** `model_id` already carries it; add when comparison
  becomes the point.
