# CropSense AI — Master Documentation Index

> **Last Updated**: 2026-07-07
> **Author**: Krishnakant Sahu (PhD Intern, IIT Kharagpur)
> **Supervisor**: Prof. Adway Mitra, IIT KGP & Prof. Priyanka (Mam)
> **Repository**: [github.com/kksahu444/sric](https://github.com/kksahu444/sric)

---

## What Is This Folder?

This `master_docs/` folder is the **single source of truth** for understanding the entire CropSense AI project — from its research motivation to every file, every experiment, every problem faced, and every decision made. It is designed so that:

1. **Any AI agent** (Claude, Gemini, GPT, Cursor, etc.) can read these docs and immediately understand the full project context from scratch.
2. **Any human developer** (collaborator, reviewer, successor) can understand what has been built, why, and what remains.
3. **The project owner** (Krishnakant) can quickly recall context after breaks.

> **Also see**: `crop_ml_experiments/docs/whatwearedoing.txt` — a quick-start context file with environment details, current focus, and key discoveries.

---

## Document Map

| # | Document | What It Contains |
|---|----------|-----------------|
| **00** | [00_INDEX.md](./00_INDEX.md) | **This file** — master index and navigation |
| **01** | [01_PROJECT_OVERVIEW.md](./01_PROJECT_OVERVIEW.md) | Project goal, research context, supervisor instructions, technology stack, and design philosophy |
| **02** | [02_ARCHITECTURE.md](./02_ARCHITECTURE.md) | System architecture, data flow diagrams, deployment topology, CRS handling |
| **03** | [03_FILE_REFERENCE.md](./03_FILE_REFERENCE.md) | **Every single file** in the repo — its purpose, role, inputs, outputs, and relationships |
| **04** | [04_ML_EXPERIMENTS.md](./04_ML_EXPERIMENTS.md) | Complete ML research pipeline — all methods from baselines through DISC, LoRA, DoRA, EviPU, and beyond |
| **05** | [05_DATASETS.md](./05_DATASETS.md) | All datasets used — DACIA5, UP Rabi Crop, AgriFieldNet; shapefiles, patches, embeddings |
| **06** | [06_RESULTS_AND_FINDINGS.md](./06_RESULTS_AND_FINDINGS.md) | Experiment results, accuracy tables, classification reports, what worked, what failed, and why |
| **07** | [07_PROBLEMS_AND_DECISIONS.md](./07_PROBLEMS_AND_DECISIONS.md) | Every problem encountered, how it was solved, key design decisions, pivots, and supervisor feedback |
| **08** | [08_TIMELINE_AND_CHANGELOG.md](./08_TIMELINE_AND_CHANGELOG.md) | Day-by-day chronological progress log |
| **09** | [09_NEXT_STEPS.md](./09_NEXT_STEPS.md) | What needs to be done next — immediate tasks, future phases, and open research questions |

---

## Quick Context for AI Agents

```
PROJECT: CropSense AI
TYPE: Full-Stack Geospatial AI Web Application + ML Research Pipeline
GOAL: Classify crops from satellite imagery using Foundation Models
PUBLICATION TARGET: Remote Sensing Letter (peer-reviewed)
INSTITUTION: IIT Kharagpur, India
SUPERVISOR: Prof. Adway Mitra & Prof. Priyanka
STUDENT: Krishnakant Sahu (PhD Intern)

TWO MAIN COMPONENTS:
1. Web UI (frontend/ + backend/) — React + FastAPI prototype for interactive crop prediction
2. ML Experiments (crop_ml_experiments/) — Research pipeline for the paper

CURRENT FOCUS: Solving temporal distribution shift UNSUPERVISED 
STATUS: Supervised PEFT (DoRA/LoRA) solves it with 20-shot. Now testing
        unsupervised methods (EviPU, Optimal Transport, OpenMatch, ZeroMatch)

KEY DATASETS:
- AI4AGRI DACIA5 (primary) — Sentinel-2 patches, Brasov Romania, 2020-2024
- UP Rabi Crop 2024 — Shapefile (Uttar Pradesh, India) — planned next
- AgriFieldNet — Earlier shapefile (superseded by DACIA5)

KEY FOUNDATION MODELS (11 total):
- Prithvi-100M (IBM-NASA), DOFA, CROMA (core 3)
- AgriFM, SatMAE, ScaleMAE, TerraFM, TerraMind
- GSE/AlphaEarth (Google), Tessera, UniverSat

ENVIRONMENT:
- Local Windows: code editing only
- Server: /home/priyanka/crop_ml_experiments/ (all runs)
- NAS: /home/priyanka/nas/crop_ml_experiments_extension/ (embeddings storage)

OPEN TO: Any approach/tool/model that helps build the backend core for crop prediction
```
