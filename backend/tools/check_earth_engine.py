"""
check_earth_engine.py
─────────────────────
Verifies the Earth Engine credential before anything is built on top of it.

Run this the moment the service account exists. It checks the four things that
can independently be wrong, and reports which one failed rather than a single
opaque "authentication error":

  1. the earthengine-api package is installed
  2. the credential authenticates and the project is registered
  3. Dynamic World is readable          → the crop / non-crop gate
  4. AlphaEarth is readable and 64-dim  → the embedding the classifier consumes

Point 4 is the one worth checking early. AlphaEarth is a public dataset, but
"public" and "readable by this service account in this project" are different
claims, and the whole serving path depends on the second one.

Usage:
    cd backend
    python tools/check_earth_engine.py
"""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from app.settings import settings  # noqa: E402

# A field in Uttar Pradesh, inside the supported region.
TEST_LON, TEST_LAT = 80.946, 26.846

OK, FAIL, WARN = "  [ok]  ", "  [FAIL]", "  [warn]"


def main() -> int:
    print("Earth Engine preflight\n" + "-" * 60)

    # ── 1. package ───────────────────────────────────────────────────────────
    try:
        import ee
    except ImportError:
        print(FAIL, "earthengine-api is not installed")
        print("         pip install earthengine-api")
        return 1
    print(OK, f"earthengine-api {getattr(ee, '__version__', 'installed')}")

    if not settings.ee_enabled:
        print(WARN, "EE_ENABLED is false — set it to true in backend/.env")
    if not settings.ee_project_id:
        print(FAIL, "EE_PROJECT_ID is empty")
        print("         Set it to the GCP project registered with Earth Engine.")
        return 1
    print(OK, f"project: {settings.ee_project_id}")

    # ── 2. authentication ────────────────────────────────────────────────────
    try:
        if settings.ee_service_account_key:
            key_path = Path(settings.ee_service_account_key)
            if not key_path.exists():
                print(FAIL, f"key file not found: {key_path}")
                return 1
            creds = ee.ServiceAccountCredentials(
                settings.ee_service_account_email, key_file=str(key_path)
            )
            ee.Initialize(credentials=creds, project=settings.ee_project_id)
            print(OK, f"authenticated as {settings.ee_service_account_email}")
        else:
            ee.Initialize(project=settings.ee_project_id)
            print(OK, "authenticated with application-default credentials")
    except Exception as exc:
        text = str(exc)
        print(FAIL, f"initialisation failed: {text}")

        # The most common service-account failure, and the least obvious: an
        # Earth Engine service account needs TWO roles, not one. Resource Viewer
        # lets it read EE data; Service Usage Consumer lets it call the API on
        # the project at all. Granting only the first lands you here.
        low = text.lower()
        if "serviceusage" in low or "serviceusageconsumer" in low:
            print()
            print("         FIX: the service account is missing the")
            print("         'Service Usage Consumer' role")
            print("         (roles/serviceusage.serviceUsageConsumer).")
            print()
            print("         An Earth Engine service account needs BOTH:")
            print("           1. Earth Engine Resource Viewer - read EE data")
            print("           2. Service Usage Consumer       - call the API on this project")
            print()
            print("         https://console.cloud.google.com/iam-admin/iam"
                  f"?project={settings.ee_project_id}")
            print(f"         Find {settings.ee_service_account_email or 'the service account'},")
            print("         Edit, Add another role, pick 'Service Usage Consumer', Save.")
            print("         Propagation takes a minute or two.")
        elif "not registered" in low:
            print()
            print("         FIX: register the project (free, non-commercial)")
            print("         https://code.earthengine.google.com/register")
        else:
            print()
            print("         Common causes:")
            print("           - the project is not registered at")
            print("             https://code.earthengine.google.com/register")
            print("           - the Earth Engine API is not enabled on the project")
            print("           - the service account lacks EITHER the Earth Engine")
            print("             Resource Viewer OR the Service Usage Consumer role")
        return 1

    point = ee.Geometry.Point([TEST_LON, TEST_LAT])
    failures = 0

    # ── 3. Dynamic World ─────────────────────────────────────────────────────
    try:
        dw = (
            ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
            .filterBounds(point)
            .filterDate(settings.season_start, settings.season_end)
        )
        n = dw.size().getInfo()
        if n == 0:
            print(WARN, f"Dynamic World readable but no scenes in {settings.season_label}")
        else:
            stats = (
                dw.select("crops").mean().reduceRegion(
                    reducer=ee.Reducer.mean(), geometry=point.buffer(150), scale=10
                ).getInfo()
            )
            crops = stats.get("crops")
            print(OK, f"Dynamic World: {n} scenes, crop probability {crops:.2f} at test point")
    except Exception as exc:
        print(FAIL, f"Dynamic World unreadable: {exc}")
        failures += 1

    # ── 4. AlphaEarth — the one the classifier depends on ────────────────────
    try:
        image = (
            ee.ImageCollection("GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
            .filterBounds(point)
            .filterDate(f"{settings.season_year}-01-01", f"{settings.season_year}-12-31")
            .mosaic()
        )
        sample = image.sampleRegions(
            collection=ee.FeatureCollection([ee.Feature(point, {"idx": 0})]),
            scale=10,
            geometries=False,
        ).getInfo()

        rows = sample.get("features", [])
        if not rows:
            print(FAIL, f"AlphaEarth returned no data for {settings.season_year} at the test point")
            failures += 1
        else:
            bands = sorted(b for b in rows[0]["properties"] if b.startswith("A"))
            if len(bands) != 64:
                print(FAIL, f"AlphaEarth returned {len(bands)} bands, expected 64")
                print("         The classifier bundle asserts 64 dimensions and will refuse this.")
                failures += 1
            else:
                first = rows[0]["properties"][bands[0]]
                print(OK, f"AlphaEarth: {len(bands)} bands, {bands[0]}={first:.4f} at test point")
    except Exception as exc:
        print(FAIL, f"AlphaEarth unreadable: {exc}")
        print("         Collection: GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL")
        failures += 1

    print("-" * 60)
    if failures:
        print(f"{failures} check(s) failed — the pipeline is not ready for live data.")
        return 1
    print("All checks passed. Set EE_ENABLED=true and restart the API.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
