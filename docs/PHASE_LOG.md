# CropSense AI — Phase Progress Log

## Phase 1: FastAPI Skeleton + Backend Pipeline ✅

**Status:** Complete  
**Date:** 2026-06-13

### What was built
- FastAPI app with `POST /predict` and `GET /health` endpoints
- Configuration module (`config.py`) reading from `.env`
- Spatial utilities: polygon validation, area check (EPSG:6933), centroid, bbox
- Satellite fetcher: CDSE API integration + synthetic patch fallback
- ML pipeline: embedding generation (dummy + Prithvi), classification head, similarity search
- CLI test script (`run_phase1.py`) for local verification

### Key decisions
- **Dual data source**: CDSE for global coverage, synthetic fallback for zero-config dev
- **AOI limit**: 1 km² hard limit enforced on both frontend and backend
- **Embedding model toggle**: `EMBEDDING_MODEL=dummy|prithvi` via env var
- **768-dim embeddings**: Matches Prithvi-100M output dimension

---

## Phase 2: React + MapLibre Frontend ✅

**Status:** Complete  
**Date:** 2026-06-13

### What was built
- React 18 + Vite project with hot reload
- Interactive satellite map (Leaflet + ESRI World Imagery)
- Polygon draw controls with Turf.js area validation
- Premium dark theme with glassmorphism design system
- API client with Axios (120s timeout for satellite fetches)

### Key decisions
- **Leaflet instead of MapLibre**: Leaflet-draw has better polygon editing support for the prototype
- **Inline styles + CSS variables**: No CSS framework dependency, consistent theming
- **Staggered animations**: Cards animate in sequentially for premium feel

---

## Phase 3: Dashboard & Visualization ✅

**Status:** Complete  
**Date:** 2026-06-13

### What was built
- Prediction card: crop badge, confidence bar, NDVI indicator
- Probability bar chart (Recharts)
- Similarity radar chart + bar breakdown (Recharts)
- Pipeline metadata table
- Polygon color-coding based on confidence (green/amber/red)
- Popup on polygon click showing prediction summary

### Key decisions
- **Radar chart for similarity**: More visually engaging than a plain table
- **Confidence-based polygon coloring**: Immediate visual feedback on the map
- **ConfidenceBadge component**: "High/Moderate/Low" text label + color

---

## Phase 4: Documentation & Project Structure ✅

**Status:** Complete  
**Date:** 2026-06-13

### What was built
- `docs/PROJECT_OVERVIEW.md` — what the project does
- `docs/ARCHITECTURE.md` — system architecture, data flow, file structure
- `docs/PHASE_LOG.md` — this file (phase-wise progress tracking)
- `docs/API_REFERENCE.md` — endpoint documentation

---

## Phase 5: Dynamic World Early Stopping ✅

**Status:** Complete  
**Date:** 2026-06-13

### What was built
- `dynamic_world.py` — Google Earth Engine integration for AI-based land cover classification
- 9 Dynamic World classes mapped: water, trees, grass, flooded vegetation, crops, shrub & scrub, built-up, bare, snow & ice
- Pipeline early exit: if area is NOT crops → skip satellite fetch, embedding, classification entirely
- Mock fallback for local development (coordinate-based heuristic simulates DW behavior)
- `EarlyStopCard.jsx` — Premium UI card showing rejection reason, land type, confidence, resources saved
- Updated `App.jsx` and `MapView.jsx` for conditional rendering and land-type polygon coloring

### Key decisions
- **Dynamic World instead of NDVI**: NDVI only measures "greenness" — forests and crops both score high. Dynamic World uses AI to explicitly classify each 10m pixel into 9 land types, giving definitive answers.
- **Forests pass NDVI but are caught by DW**: DW classifies forests as "Trees" — no ambiguity.
- **Grass class → warning**: Grassland could be young crop or pasture, so it proceeds with a warning flag.
- **Mock mode**: Uses coordinate heuristic (UP region → crops, ocean → water) so local development works without EE credentials.
- **Earth Engine via service account**: GCP service account key file, configured via `EE_*` env vars.

---

## Future Phases (Planned)

### Phase 6: Qdrant Vector Database
- [ ] Set up Qdrant (Docker on amgpus server)
- [ ] Replace `_mock_similarity()` with real Qdrant search
- [ ] Build seed pipeline: shapefile → Prithvi embeddings → Qdrant
- [ ] Add collection management endpoints

### Phase 7: Real Prithvi Integration
- [ ] Test Prithvi-100M on GPU server (A40)
- [ ] Fine-tune classification head on ground truth data
- [ ] Compare dummy vs. real embeddings
- [ ] Benchmark inference time

### Phase 8: deck.gl + MapLibre Frontend
- [ ] Replace Leaflet with MapLibre GL JS + deck.gl
- [ ] GPU-accelerated rendering of classified polygons
- [ ] Handle millions of polygons for UP-wide visualization

### Phase 9: PostGIS Integration
- [ ] Set up PostgreSQL + PostGIS (Docker)
- [ ] Store drawn polygons with predictions
- [ ] History view: show past predictions on the map
- [ ] Spatial queries: find nearby classified fields

### Phase 10: Production Hardening
- [ ] Add Redis/Celery for async task queue
- [ ] Rate limiting
- [ ] Docker Compose for full stack
- [ ] CI/CD pipeline
- [ ] Nginx reverse proxy configuration
