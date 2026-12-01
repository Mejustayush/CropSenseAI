#!/usr/bin/env bash
# Start CropSense AI locally: FastAPI backend + Vite frontend.
# Both shut down together on Ctrl+C. Nothing is deployed.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo
echo "CropSense AI - local development"
echo "------------------------------------------------------------"

if [ ! -f "$root/backend/models/rabi_gse_v1/manifest.json" ]; then
  echo "No model bundle found. Building the placeholder..."
  (cd "$root/backend" && python tools/make_placeholder_bundle.py)
fi

if [ ! -f "$root/backend/.env" ]; then
  echo "No backend/.env - copying from .env.example (offline mode)."
  cp "$root/backend/.env.example" "$root/backend/.env"
fi

if [ ! -d "$root/frontend/node_modules" ]; then
  echo "Installing frontend dependencies..."
  (cd "$root/frontend" && npm install --no-audit --no-fund)
fi

echo
echo "  backend   http://localhost:8000/docs"
echo "  frontend  http://localhost:5173"
echo
echo "  Ctrl+C stops both."
echo "------------------------------------------------------------"
echo

(cd "$root/backend" && python -m uvicorn app.main:app --reload --port 8000) &
backend_pid=$!
# Kill the backend whatever way this script exits, so a stale uvicorn never
# holds port 8000 against the next run.
trap 'kill "$backend_pid" 2>/dev/null || true' EXIT INT TERM

cd "$root/frontend" && npm run dev
