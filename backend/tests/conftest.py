"""
Test environment pinning.

Tests must not depend on whoever's `.env` happens to be on the machine. Before
this file existed, creating a real `backend/.env` with `EE_ENABLED=true` made the
whole suite hang: every request tried to reach Earth Engine over the network and
blocked until the runner gave up.

pytest imports conftest.py before any test module, and pydantic-settings ranks
environment variables above dotenv values — so setting them here, ahead of the
first `app.settings` import, deterministically wins over any `.env` on disk.

The pinned values describe the offline configuration the tests are written
against: synthetic embeddings, a fixed land-cover verdict, and no external
services.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent

# ── An isolated model directory ──────────────────────────────────────────────
# The suite used to read backend/models/, i.e. whatever bundles happened to be
# deployed on the machine. Every assertion naming a bundle then broke the moment
# a new one was trained - three times so far - while the endpoints were behaving
# correctly. Those failures said nothing about the code.
#
# Tests now get their own directory containing exactly one generated placeholder
# bundle, so routing, warnings and the /models contract are asserted against a
# fixed deployment. Real bundles are exercised by the tools that build them, not
# by fixing a bundle id into an API test.
_MODEL_DIR = Path(tempfile.mkdtemp(prefix="cropsense-test-models-"))
subprocess.run(
    [sys.executable, str(BACKEND_DIR / "tools" / "make_placeholder_bundle.py"),
     "--out", str(_MODEL_DIR / "rabi_gse_v1")],
    check=True,
    capture_output=True,
)

# Must happen before `app.settings` is imported anywhere.
os.environ.update(
    {
        # No network. Land cover and embeddings come from the local stand-ins.
        "EE_ENABLED": "false",
        "EE_PROJECT_ID": "",
        "EE_SERVICE_ACCOUNT_EMAIL": "",
        "EE_SERVICE_ACCOUNT_KEY": "",
        # Tests assert on the "crops" verdict; a developer exercising the
        # early-stop screens locally must not change what the suite sees.
        "MOCK_LANDCOVER_CLASS": "crops",
        # Optional services stay off, so their degradation paths are what runs.
        "POSTGIS_DSN": "",
        "QDRANT_URL": "",
        # Also pin the embedded store. A developer with QDRANT_PATH set in .env
        # would otherwise get a suite that reports Qdrant as available and fails
        # the "optional services are absent" assertions - the same class of
        # leak this file exists to stop.
        "QDRANT_PATH": "",
        # Pinned to the generated directory above, never backend/models/.
        "MODEL_DIR": str(_MODEL_DIR),
        # The limits and season the assertions are written against.
        "MAX_AOI_AREA_M2": "1000000",
        "MIN_AOI_AREA_M2": "500",
        "MAX_POLYGON_VERTICES": "1000",
        "SEASON_LABEL": "Rabi 2023-24",
        "SEASON_YEAR": "2024",
        "ALLOWED_ORIGINS": "http://localhost:5173",
        "ACTIVE_MODEL_ID": "rabi_gse_v1",
    }
)
