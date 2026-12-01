# CropSense AI — API Reference

## Base URL

```
http://localhost:8000
```

---

## Endpoints

### `GET /health`

Health check — verifies the server is alive and reports the active model.

**Response:**
```json
{
  "status": "ok",
  "model": "dummy"
}
```

---

### `POST /predict`

Main endpoint. Accepts a GeoJSON Polygon, runs the full ML pipeline, and returns a crop prediction with metadata. **If the area is not cropland, returns early with Dynamic World classification.**

**Request Body:**
```json
{
  "geometry": {
    "type": "Polygon",
    "coordinates": [
      [
        [80.94, 26.84],
        [80.95, 26.84],
        [80.95, 26.85],
        [80.94, 26.85],
        [80.94, 26.84]
      ]
    ]
  },
  "model_id": "dummy"
}
```

| Field      | Type   | Required | Description                          |
|-----------|--------|----------|--------------------------------------|
| geometry  | object | ✅       | GeoJSON geometry (type=Polygon)      |
| model_id  | string | No       | `"dummy"` (default) or `"prithvi"`   |

**Response — Normal Prediction (200):**
```json
{
  "centroid": { "lon": 80.945, "lat": 26.845 },
  "area_m2": 12345.67,
  "early_stopped": false,
  "land_cover": {
    "dw_class": "crops",
    "dw_label": "Cropland",
    "dw_confidence": 0.82,
    "dw_color": "#34d399",
    "should_proceed": true,
    "is_warning": false,
    "message": "Area classified as Cropland. Proceeding with crop classification.",
    "source": "mock"
  },
  "patch_shape": [6, 64, 64],
  "bands": ["B02", "B03", "B04", "B8A", "B11", "B12"],
  "embedding_dim": 768,
  "prediction": {
    "class": "Wheat",
    "confidence": 0.8234
  },
  "probabilities": {
    "Wheat": 0.8234,
    "Mustard": 0.0912,
    "Sugarcane": 0.0421,
    "Potato": 0.0198,
    "Pea": 0.0112,
    "Pigeon Pea": 0.0089,
    "Chickpea/Lentil": 0.0034
  },
  "similarity": [
    { "label": "Wheat", "score": 0.9123 },
    { "label": "Mustard", "score": 0.7845 }
  ],
  "ndvi": 0.6892,
  "processing_ms": 42
}
```

**Response — Early Stopped (200):**

When Dynamic World detects the area is NOT cropland (water, trees, buildings, etc.):

```json
{
  "centroid": { "lon": 72.85, "lat": 18.95 },
  "area_m2": 54321.00,
  "early_stopped": true,
  "land_cover": {
    "dw_class": "water",
    "dw_label": "Water (Ocean / River / Lake)",
    "dw_confidence": 0.91,
    "dw_color": "#3b82f6",
    "should_proceed": false,
    "is_warning": false,
    "message": "Prediction Halted: The selected area is classified as \"Water (Ocean / River / Lake)\" by Dynamic World (confidence: 91%). Please select an agricultural crop field.",
    "source": "earth_engine"
  },
  "patch_shape": null,
  "bands": null,
  "embedding_dim": null,
  "prediction": null,
  "probabilities": null,
  "similarity": null,
  "ndvi": null,
  "processing_ms": 85
}
```

> **Note:** `early_stopped: true` returns HTTP 200 (not 4xx). The fields `patch_shape`, `bands`, `embedding_dim`, `prediction`, `probabilities`, `similarity`, and `ndvi` are all `null` because the ML pipeline was skipped entirely.

**Dynamic World Classes:**

| Code | Class | Pipeline Action |
|------|-------|-----------------|
| 0 | Water | ⛔ HALT |
| 1 | Trees (Forest/Jungle) | ⛔ HALT |
| 2 | Grass | ⚠️ WARN (proceed with caution) |
| 3 | Flooded Vegetation | ⛔ HALT |
| 4 | Crops | ✅ PROCEED |
| 5 | Shrub & Scrub | ⛔ HALT |
| 6 | Built-Up Area | ⛔ HALT |
| 7 | Bare Ground | ⛔ HALT |
| 8 | Snow & Ice | ⛔ HALT |

**Error Responses:**

| Status | When                                        | Detail                                |
|--------|---------------------------------------------|---------------------------------------|
| 422    | Polygon too large (> 1 km²), invalid geometry | Human-readable error message          |
| 503    | CDSE API failure, no satellite data          | Service unavailable message           |
| 500    | Unexpected server error                      | "Internal server error — check logs"  |

---

## Validation Rules

1. **geometry.type** must be `"Polygon"` (not Point, LineString, etc.)
2. **geometry.coordinates** must not be empty
3. **Polygon area** must be ≤ 1,000,000 m² (1 km²)
4. **model_id** must be `"dummy"` or `"prithvi"`

---

## Example cURL

```bash
# Normal crop area (UP, India)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "geometry": {
      "type": "Polygon",
      "coordinates": [[[80.94,26.84],[80.95,26.84],[80.95,26.85],[80.94,26.85],[80.94,26.84]]]
    },
    "model_id": "dummy"
  }'

# Ocean area (should trigger early stop)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "geometry": {
      "type": "Polygon",
      "coordinates": [[[-40.0,15.0],[-39.9,15.0],[-39.9,15.1],[-40.0,15.1],[-40.0,15.0]]]
    },
    "model_id": "dummy"
  }'
```

---

## Interactive Docs

FastAPI auto-generates Swagger UI at:
- **Swagger:** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`
