"""
main.py
───────
FastAPI backend for the crop classification prototype.
Single endpoint: POST /predict

Run:
    uvicorn main:app --host 0.0.0.0 --port 8000 --reload
or:
    python main.py
"""
from __future__ import annotations
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, field_validator
import uvicorn
import traceback

import config
from pipeline import run_pipeline

app = FastAPI(
    title       = "Crop Classifier API",
    description = "Prototype: polygon → Sentinel patch → embedding → crop prediction",
    version     = "0.1.0",
)

# ── CORS — allow React dev server + your IIT domain ──────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins     = config.ALLOWED_ORIGINS,
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """
    GeoJSON geometry sent by the React frontend after the user draws a polygon.
    The frontend sends only the geometry object (not a full GeoJSON Feature).
    """
    geometry: dict       # GeoJSON geometry: {"type": "Polygon", "coordinates": [...]}
    model_id: str = "dummy"   # "dummy" | "prithvi" — model selector from UI dropdown

    @field_validator("geometry")
    @classmethod
    def must_be_polygon(cls, v):
        if v.get("type") != "Polygon":
            raise ValueError("geometry.type must be 'Polygon'")
        if not v.get("coordinates"):
            raise ValueError("geometry.coordinates must not be empty")
        return v


class PredictResponse(BaseModel):
    centroid:      dict
    area_m2:       float
    early_stopped: bool = False
    land_cover:    dict | None = None        # Dynamic World result (always present)
    patch_shape:   list | None = None        # None when early_stopped
    bands:         list | None = None
    embedding_dim: int  | None = None
    prediction:    dict | None = None
    probabilities: dict | None = None
    similarity:    list | None = None
    ndvi:          float | None = None
    processing_ms: int


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    """Quick check that the server is alive."""
    return {"status": "ok", "model": config.EMBEDDING_MODEL}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """
    Main endpoint.
    Accepts a GeoJSON Polygon geometry, runs the full pipeline,
    returns prediction results as JSON.

    The frontend sends:
        {
          "geometry": { "type": "Polygon", "coordinates": [[[lon,lat], ...]] },
          "model_id": "dummy"
        }
    """
    # Temporarily override model from request (prototype only — later from DB/session)
    config.EMBEDDING_MODEL = req.model_id

    try:
        result = run_pipeline(req.geometry)
    except ValueError as e:
        # AOI too large, invalid polygon, etc. — client error
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        # CDSE API failure, no data, etc.
        raise HTTPException(status_code=503, detail=str(e))
    except Exception:
        # Catch-all — log full trace on the server
        traceback.print_exc()
        raise HTTPException(status_code=500, detail="Internal server error — check server logs.")

    return result


# ── Run directly with `python main.py` ───────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host    = config.API_HOST,
        port    = config.API_PORT,
        reload  = True,   # auto-reload on file change during development
        workers = 1,
    )