"""
settings.py
───────────
Single source of truth for configuration. Typed, validated at import time, and
loaded from backend/.env.

Everything else imports `settings` from here. Nothing else reads os.environ.

Replaces the old flat backend/config.py. The one behavioural change is that
invalid values now fail at startup rather than at the first request that
happens to touch them.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────────────
    app_name: str = "CropSense AI API"
    api_version: str = "v1"
    debug: bool = False

    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # CORS. Comma-separated in .env; split by the validator below.
    #
    # `NoDecode` is load-bearing. pydantic-settings JSON-decodes any complex
    # type (list, dict) inside the settings *source*, before field validators
    # run - so a plain `list[str]` turns `http://a,http://b` into a
    # JSONDecodeError at import time and the app never starts. NoDecode hands
    # the raw string to the validator instead.
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: [
            "http://localhost:5173",  # Vite dev server
            "http://localhost:4173",  # Vite preview
        ]
    )

    # ── Area of interest limits (see EXECUTION_PLAN §4.1) ────────────────────
    # Upper bound guards the GEE quota and keeps subdivision tractable.
    max_aoi_area_m2: float = 1_000_000.0  # 1 km²
    # Lower bound: AlphaEarth is a 10 m product, so a polygon smaller than a
    # couple of pixels is dominated by whatever is next to it. 500 m² ≈ 5 px.
    min_aoi_area_m2: float = 500.0
    max_polygon_vertices: int = 1000

    # ── Supported region (see EXECUTION_PLAN §4.3) ───────────────────────────
    # The deployed head is trained on Uttar Pradesh Rabi crops. A polygon drawn
    # outside this box produces confident nonsense, so it is refused up front.
    # Bounds are UP with a small margin, as (min_lon, min_lat, max_lon, max_lat).
    region_enabled: bool = True
    region_name: str = "Uttar Pradesh, India"
    region_min_lon: float = 77.0
    region_min_lat: float = 23.8
    region_max_lon: float = 84.7
    region_max_lat: float = 30.5

    # ── Season (see EXECUTION_PLAN §4.4) ─────────────────────────────────────
    # AlphaEarth embeddings are annual. Every response states which season it
    # describes so the prediction is never read as "today".
    season_label: str = "Rabi 2023-24"
    season_year: int = 2024
    season_start: str = "2023-11-01"
    season_end: str = "2024-03-31"

    # ── Google Earth Engine (Dynamic World + AlphaEarth) ─────────────────────
    ee_enabled: bool = False
    ee_project_id: str = ""
    ee_service_account_email: str = ""
    ee_service_account_key: str = ""  # path to the .json key file
    # The same key as inline JSON, for platforms with no writable filesystem
    # and no way to ship a secret file - Vercel, Cloud Run, Lambda. A serverless
    # deploy cannot use a path, and committing the key to get one into the
    # bundle is exactly the mistake this repo already guards against. The file
    # path wins when both are set, so local development is unaffected.
    ee_service_account_key_json: str = ""

    # Dynamic World gate thresholds.
    dw_proceed_fraction: float = 0.60  # ≥ this share crop/grass → proceed
    dw_warn_fraction: float = 0.40  # between warn and proceed → proceed, flagged

    # Offline stand-in for Dynamic World, used when ee_enabled is false.
    # Deterministic on purpose: an earlier coordinate-hash version refused
    # perfectly good fields at random, which made local development pointless.
    # Set to any Dynamic World class ("water", "built", "trees", "mixed", ...)
    # to exercise the early-stop UI without Earth Engine.
    mock_landcover_class: str = "crops"

    # ── Model bundle (see EXECUTION_PLAN §2 Phase 2) ─────────────────────────
    model_dir: Path = BACKEND_DIR / "models"
    active_model_id: str = "rabi_gse_v1"
    # When no bundle is present the API still serves land cover and validation,
    # and /ready reports degraded. Set false to make a missing bundle fatal.
    allow_missing_model: bool = True

    # ── Caching ──────────────────────────────────────────────────────────────
    # AlphaEarth is annual, so the same field re-queried is genuinely the same
    # vector. 4 decimal places ≈ 11 m ≈ one AlphaEarth pixel.
    cache_enabled: bool = True
    cache_coord_precision: int = 4
    cache_max_entries: int = 4096

    # ── Subdivision (see EXECUTION_PLAN §4 Phase 3) ──────────────────────────
    subdivision_enabled: bool = True
    subdivision_cell_m: float = 100.0  # cell edge length in metres
    subdivision_max_cells: int = 64  # hard cap on GEE calls per request

    # ── Optional services. Absence degrades, never fails a prediction. ───────
    qdrant_url: str = ""
    # Embedded Qdrant: a local on-disk store needing no server, for development
    # without Docker. Same reasoning as the offline Earth Engine path - the
    # feature should be exercisable on a laptop, or it only ever gets tested in
    # production. `qdrant_url` wins when both are set.
    qdrant_path: str = ""
    qdrant_collection: str = "rabi_gse_v1"
    postgis_dsn: str = ""

    # ─────────────────────────────────────────────────────────────────────────

    @field_validator("allowed_origins", mode="before")
    @classmethod
    def _split_origins(cls, v):
        """Accept a comma-separated string from .env as well as a real list."""
        if isinstance(v, str):
            return [o.strip() for o in v.split(",") if o.strip()]
        return v

    @field_validator("qdrant_path", mode="before")
    @classmethod
    def _resolve_qdrant_path(cls, v):
        """Anchor a relative store path on backend/, not the working directory."""
        if not v:
            return v
        p = Path(str(v))
        return str(p if p.is_absolute() else (BACKEND_DIR / p))

    @field_validator("model_dir", mode="before")
    @classmethod
    def _resolve_model_dir(cls, v):
        p = Path(v)
        return p if p.is_absolute() else (BACKEND_DIR / p)

    @field_validator("ee_service_account_key", mode="before")
    @classmethod
    def _resolve_key_path(cls, v):
        """Anchor a relative key path on backend/, not the working directory.

        Left as-is, `secrets/key.json` resolves against wherever the process was
        started - so the same .env works under `cd backend && uvicorn ...` and
        breaks under a systemd unit or a supervisor that starts from /.
        """
        if not v:
            return v
        p = Path(str(v))
        return str(p if p.is_absolute() else (BACKEND_DIR / p))

    @model_validator(mode="after")
    def _check_coherent(self):
        if self.min_aoi_area_m2 >= self.max_aoi_area_m2:
            raise ValueError("min_aoi_area_m2 must be smaller than max_aoi_area_m2")
        if self.region_min_lon >= self.region_max_lon:
            raise ValueError("region_min_lon must be smaller than region_max_lon")
        if self.region_min_lat >= self.region_max_lat:
            raise ValueError("region_min_lat must be smaller than region_max_lat")
        if not 0.0 <= self.dw_warn_fraction <= self.dw_proceed_fraction <= 1.0:
            raise ValueError(
                "expected 0 <= dw_warn_fraction <= dw_proceed_fraction <= 1"
            )
        # Earth Engine is either fully configured or fully off. A half-configured
        # state fails deep inside a request instead of at boot, which is worse.
        if self.ee_enabled and not self.ee_project_id:
            raise ValueError("ee_enabled is true but ee_project_id is empty")
        return self

    # ── Derived helpers ──────────────────────────────────────────────────────

    @property
    def region_bbox(self) -> tuple[float, float, float, float]:
        return (
            self.region_min_lon,
            self.region_min_lat,
            self.region_max_lon,
            self.region_max_lat,
        )

    @property
    def active_model_path(self) -> Path:
        return self.model_dir / self.active_model_id

    def season_dict(self) -> dict:
        return {
            "label": self.season_label,
            "year": self.season_year,
            "start": self.season_start,
            "end": self.season_end,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached accessor. Import this, not the class."""
    return Settings()


settings = get_settings()
