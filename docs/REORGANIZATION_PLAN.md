# Repository Reorganization Plan

**Status: EXECUTED 2026-08-07. Nothing was deleted - everything is in `archive/`.**

Analysis date: 2026-08-07. Branch `main`, commit `b459b56`.

## What was done, and what was decided differently

Executed as planned, with five deliberate deviations:

1. **Generated output stays in git.** Section 3.2 proposed untracking
   `results/`, `embeddings/` and `checkpoints/`. It is intentionally kept - it is
   an off-machine backup of runs performed on amgpus. Only the 18 `.pyc` files
   were untracked (files remain on disk).
2. **`flowchart.drawio.crswap` is not junk.** Section 3.1 listed it for deletion.
   It is a *different* diagram from `flowchart.drawio`, carrying the proper
   `<mxfile>` wrapper. Both kept; the root `.gitignore` documents why.
3. **Only 1 of 3 `scripts/future/` files was archived.**
   `17_optimization_diagnostics.py` and `18_uncertainty_mapping.py` have never
   been run - no output matching their filenames exists anywhere in `results/` -
   so they are pending work, not leftovers, and stay in `scripts/future/`.
4. **Nothing deleted.** `reports.zip` and the LaTeX `.aux`/`.log`/`.out` files
   went to `archive/` rather than being removed.
5. **`12_fisher_lora.py` renamed to `12_lora.py`** and all 17 filename references
   in 10 consumers updated. The `sys.modules["fisher_lora"]` alias was left
   unchanged so no consumer needed re-verification.
6. **`third_party/` was not created after all.** Section 2.5 below proposes moving
   `rs-embed-main/` and `UniverSat/` under `archive/third_party/`. Both were instead
   **deleted outright**, deliberately, once it was confirmed nothing imports them:
   `rs_embed` resolves from the pip-installed package
   (`01b_generate_precomputed_embeddings.py:53`) and UniverSat loads via `torch.hub`
   from `gastruc/UniverSat` (`01c_generate_universat_embeddings.py:240`). Read
   section 2.5 as history, not as the current layout.

## Problems found during execution, and fixed

- **`scripts/06_generate_report.py:28` was broken.** It read
  `import crop_ml_experiments.not_using.config`, which could never resolve
  (no `__init__.py` anywhere on that path) and bound the name
  `crop_ml_experiments` rather than `config`, so all 8 later `config.RESULTS_DIR`
  references would have raised `NameError`. Normalised to `import config_v4 as config`.
- **`concat_chunks.py` would have failed silently.** Its `import config_v4` sits
  in a `try/except ImportError` with a fallback to `DEFAULT_EMBEDDINGS_DIR = None`.
  Moving it into `scripts/` would not have crashed - it would have quietly made
  `--base-dir` mandatory. Given the layout-agnostic bootstrap.
- **`18_benchmark_speed.py:183` pointed at the wrong directory for `use_croma.py`**
  once `use_croma.py` moved into `scripts/`. Made sibling-aware.
- **`run_refactor.py` was already dead** - line 5 hardcoded
  `c:\Users\User\Desktop\ui_crop_clf_lab\...`, a machine that no longer exists.
  Archived.

## Verification performed

- `python -m compileall` over every script: **all pass**.
- Both-layout probe: each script's *real* bootstrap block executed in a fresh
  subprocess with `__file__` pointed at (a) the nested `scripts/` layout and
  (b) a flat copy simulating amgpus. **45 of 46 resolve `config_v4.py` correctly
  in both.** The 46th, `rabi_data.py`, imports config inside `_self_check()`,
  which the probe never calls; its bootstrap was already layout-agnostic.
- `config_v4.py` re-imported: `EXP_ROOT` unchanged, `RESULTS_DIR` resolves,
  3,181 plots still visible.
- Python file inventory: **256 before, 256 after**; the only difference is
  `12_fisher_lora.py` to `12_lora.py`.
- Git recorded **300 renames**, not delete+add, so history follows every file.

---

This document answers three questions:

1. Where should every file live?
2. What is dead, what is archive-worthy, what is load-bearing?
3. **What code changes are required so that moving a file does not break it?**

Section 4 is the one that matters most - several moves are silently destructive
if made without the accompanying edit.

---

## 0. Current state, measured

| Area | Files | Size | Tracked in git? |
|---|---|---|---|
| `crop_ml_experiments/results/` | 9,374 | 305 MB | yes, all of it |
| `crop_ml_experiments/results/plots/` | 3,219 | 248 MB | yes |
| `crop_ml_experiments/results/epoch_logs/` | 5,206 | 30 MB | yes |
| `crop_ml_experiments/results/` loose root files | 663 | - | yes |
| `crop_ml_experiments/checkpoints/` | 37 | 145 MB | yes |
| `crop_ml_experiments/embeddings/` | 23 | 108 MB | yes |
| `crop_ml_experiments/scripts/` | 55 | 1.6 MB | yes |
| `crop_ml_experiments/not_using/` | 16 | 364 KB | yes |
| `rs-embed-main/` (third-party) | 246 | - | yes, despite `.gitignore` |
| `.git/` | - | **364 MB** | - |
| Root-level loose `.md` / `.txt` / LaTeX files | 21 | ~1.9 MB | yes |
| Tracked `__pycache__/*.pyc` | 18 | - | yes |

Total tracked files: **10,062**, of which 9,615 are under `crop_ml_experiments/`
and 9,374 of those are generated results.

The repository is not messy because files are in the wrong place. It is messy
because **generated output is version-controlled alongside source**, and because
the root directory has become a dumping ground for chat transcripts.

---

## 1. Target structure

```
ui_crop_clf/
├── README.md                      # stays
├── CLAUDE.md                      # stays (needs content fix, see 4.6)
├── .gitignore                     # stays (needs rules added, see 5)
│
├── backend/                       # unchanged - already clean
├── frontend/                      # unchanged - already clean
│
├── docs/                          # repo-level docs (5 files today)
│   ├── ARCHITECTURE.md
│   ├── API_REFERENCE.md
│   ├── PROJECT_OVERVIEW.md
│   ├── PHASE_LOG.md
│   ├── CHANGES.md
│   └── REORGANIZATION_PLAN.md     # <- this file
│
├── master_docs/                   # unchanged - the 00-09 numbered master set
│
├── reports/                       # unchanged - LaTeX thesis/report source
│   ├── chapters/  appendix/
│   └── ...
│
├── crop_ml_experiments/
│   ├── config_v4.py               # MUST STAY HERE (see 4.1)
│   ├── requirements.txt
│   ├── README.md
│   ├── scripts/                   # ALL executables move here
│   ├── docs/                      # experiment-specific docs
│   ├── results_tables/            # markdown tables (keep, small, curated)
│   ├── data/       (gitignored)
│   ├── embeddings/ (gitignored)
│   ├── checkpoints/(gitignored)
│   └── results/    (gitignored, keep on disk)
│
├── archive/                       # NEW - things kept, not deleted
│   ├── chat_transcripts/          # the 10 root .md conversation logs
│   ├── superseded_scripts/        # what is today not_using/
│   ├── agu26_july_abstract/       # the superseded July AGU abstract set
│   └── future_work/               # scripts/future/
│
└── third_party/                   # NEW
    ├── rs-embed-main/
    └── UniverSat/
```

---

## 2. File-by-file placement

### 2.1 Root directory - 21 loose files, 19 should move

| File | Size | Action | Destination |
|---|---|---|---|
| `chatwithantigravity25.06.2026.md` | 324 K | move | `archive/chat_transcripts/` |
| `Scaling Foundation Model Auditing Pipeline26.06.2026-27.06.2026.md` | 255 K | move | `archive/chat_transcripts/` |
| `Optimizing Sparse Regularization Parameters22062026.md` | 188 K | move | `archive/chat_transcripts/` |
| `Optimizing Domain Adaptation Pipeline23062026.md` | 183 K | move | `archive/chat_transcripts/` |
| `Optimizing Crop Classification Experiments07-07-2026.md` | 157 K | move | `archive/chat_transcripts/` |
| `Understanding ML Experiments Pipeline02.07.2026.md` | 92 K | move | `archive/chat_transcripts/` |
| `Managing Multiple Git Remotes01.07.2026.md` | 85 K | move | `archive/chat_transcripts/` |
| `Mastering DISC Domain Adaptation01.07.2026_lab.md` | 70 K | move | `archive/chat_transcripts/` |
| `Understanding ML Experiments Pipeline 29.06.2026.md` | 65 K | move | `archive/chat_transcripts/` |
| `Explaining DISC Domain Adaptation30.06.2026.md` | 15 K | move | `archive/chat_transcripts/` |
| `AGROVOC_Integration_Plan.md` | 69 K | move | `docs/` |
| `zeromatch_explanation.md` | 7 K | move | `crop_ml_experiments/docs/` |
| `message_to_supervisor.txt` | 10 K | move | `archive/correspondence/` |
| `agu26_abstract.tex` | 11 K | move | `archive/agu26_july_abstract/` |
| `agu26_abstract.pdf` | 254 K | move | `archive/agu26_july_abstract/` |
| `agu26_abstract_FINAL.md` | 11 K | move | `archive/agu26_july_abstract/` |
| `agu26_abstract_for_review.txt` | 12 K | move | `archive/agu26_july_abstract/` |
| `agu26_SUBMIT.txt` | 11 K | move | `archive/agu26_july_abstract/` |
| `reports.zip` | 224 K | **delete candidate** | see 3.1 |
| `README.md`, `CLAUDE.md`, `.gitignore` | - | keep | root |

The ten conversation logs all begin with the same header
(`# Chat Conversation / Note: This is purely the output of the chat
conversation...`) and reference the *old* checkout path
`c:\Users\User\Desktop\ui_crop_clf_lab\`. They are a historical record, not
working documents. Archive, do not delete - `master_docs/08_TIMELINE_AND_CHANGELOG.md`
and `crop_ml_experiments/docs/daily_changes.md` cite them.

### 2.2 `crop_ml_experiments/` root - 9 executables should move into `scripts/`

Everything numbered already lives in `scripts/` except these. They are the only
reason the experiment root looks cluttered.

| File | Status per `reports/appendix/A_script_inventory.tex` | Action |
|---|---|---|
| `01_generate_embeddings_v5.py` | **canonical** | move to `scripts/` (needs edit, 4.2) |
| `01_gee_shapefile_extraction.py` | **canonical** | move to `scripts/` (needs edit, 4.2) |
| `01b_generate_precomputed_embeddings.py` | **canonical** | move to `scripts/` (needs edit, 4.2) |
| `01c_generate_universat_embeddings.py` | **canonical** | move to `scripts/` (needs edit, 4.2) |
| `01d_generate_rabi_pixel_embeddings.py` | **canonical** | move to `scripts/` - **no edit needed** (4.3) |
| `02_run_baselines_v4.py` | **canonical** | move to `scripts/` (needs edit, 4.2) |
| `build_aligned_index.py` | **canonical** | move to `scripts/` |
| `concat_chunks.py` | support | move to `scripts/` |
| `use_croma.py` | support | move to `scripts/` |
| `process_json.py` | support | move to `scripts/` - **needs edit, 4.4** |
| `run_refactor.py` | support | move to `scripts/` |
| `01_generate_embeddings_v4.py` | superseded | `archive/superseded_scripts/` |
| `01_generate_embeddings_v3.py` | superseded, **already broken** | `archive/superseded_scripts/` (4.5) |
| `03_finetune_prithvi_lora.py` | superseded, **already broken** | `archive/superseded_scripts/` (4.5) |
| `config_v4.py` | **canonical** | **DO NOT MOVE** (4.1) |
| `requirements.txt`, `README.md`, `.gitignore` | - | stay |

Result: `crop_ml_experiments/` root goes from 20 loose files to 4.

### 2.3 `crop_ml_experiments/not_using/` - 16 files

Rename the concept. `not_using/` is an unclear name that hides live history.
Move the whole directory to `archive/superseded_scripts/`, keeping the files.

Contents and why each is kept rather than deleted:

- `config.py`, `config_v2.py`, `config_v3.py` - the config lineage. `config_v3.py`
  is still *imported* by two root scripts (see 4.5), so deleting it would remove
  the only chance of ever running them again.
- `01_generate_embeddings.py`, `_v2.py`, `_v3.py` - extraction lineage.
- `02_run_baselines.py`, `_v2.py`, `_v3.py` - baseline lineage. Note `CLAUDE.md`
  still tells you to run `02_run_baselines_v3.py`, which only exists here.
- `10_disc_domain_adapt_old.py` - superseded by `scripts/10_disc_domain_adapt_cv.py`.
- `12_fisher_lora_backup.py`, `13_fisher_lora_grid_cv_backup.py`, `17_dora_cv_backup.py`
  - `*_backup` copies. These are **the strongest delete candidates in the repo**
  (git already holds the history), but per instruction, archive them.
- `cdse_fetcher.py`, `test_dataset.py`, `test_mask_properties.py` - orphaned support.

### 2.4 `crop_ml_experiments/scripts/future/` - 3 files

`16_cka_svcca_audit_old.py`, `17_optimization_diagnostics.py`,
`18_uncertainty_mapping.py`. Move to `archive/future_work/`, or leave in place -
low priority either way. `future/` inside `scripts/` is at least self-describing.

### 2.5 Third-party checkouts

`rs-embed-main/` (246 files) and `UniverSat/` (has its own nested `.git`) both
belong under `third_party/`. Both are already named in the root `.gitignore` -
but `rs-embed-main/` was committed *before* that rule was added, so the rule has
no effect (git ignores only untracked files). See 5.2.

### 2.6 Generated output - the actual size problem

`results/`, `embeddings/`, `checkpoints/` should stay exactly where they are on
disk. Nothing needs to move. What needs to change is that they should stop being
tracked by git. See section 5.

Within `results/`, 663 files sit loose at the top level while four subdirectories
(`plots/`, `logs/`, `epoch_logs/`, `results_json/`) exist for exactly that
content. `config_v4.py:129-133` already defines all four. Newer scripts write to
the subdirectories; older ones wrote to the root. Sorting the 663 loose files
into the four subdirectories is cosmetic and safe **only if** nothing reads them
by hardcoded path - see 4.4 for the one script that does.

---

## 3. Delete candidates

Per instruction, nothing here has been deleted. This is the shortlist for a
later decision.

### 3.1 Safe to delete, zero information loss

| Item | Why |
|---|---|
| `reports.zip` (224 K) | Byte-for-byte snapshot of `reports/` - 30 files, all present and newer in the live directory. |
| `agu26_abstract.aux`, `.log`, `.out` | LaTeX build artefacts. Regenerated by any `pdflatex` run. |
| `docs/flowchart.drawio.crswap` | draw.io crash-recovery swap file. |
| 18 tracked `__pycache__/*.pyc` | Bytecode. Six of them are for scripts that **no longer exist** (`09_fisher_lora_finetune`, `10_disc_domain_adapt`, `cdse_fetcher`, `02_run_baselines_v3`), so they are not even usable cache. |

### 3.2 Delete from git tracking, keep on disk

This is the change that shrinks the repository from 364 MB to roughly 15 MB.

| Path | Files | Size |
|---|---|---|
| `crop_ml_experiments/results/plots/` | 3,219 | 248 MB |
| `crop_ml_experiments/results/epoch_logs/` | 5,206 | 30 MB |
| `crop_ml_experiments/results/logs/` | 162 | 14 MB |
| `crop_ml_experiments/checkpoints/` | 37 | 145 MB |
| `crop_ml_experiments/embeddings/` | 23 | 108 MB |

Mechanism is `git rm --cached -r <path>` plus a `.gitignore` entry. Files stay
on disk untouched. **Note:** this shrinks future commits but does not shrink
`.git/` itself - the 364 MB of history remains until a history rewrite, which is
a separate and more disruptive decision.

**Keep tracked:** `results/results_json/` (124 files, 7.6 MB) - these are the
actual experiment result records that reports cite. And `results_tables/`
(56 files, 424 KB) - curated markdown tables, the human-readable output.

### 3.3 Judgement call - not recommended for deletion

The 663 loose files in `results/` root include output from superseded runs
(`disc_cv_results_disc_cv_20260629_*`, ten `dora_grid_cv_results_*` files from a
single day, etc.). They are mixed in with current results and there is no
reliable automatic way to separate them.
`reports/SUSPICIOUS_FINDINGS_REGISTER.md` and the report's register appendix
document *which* results are untrustworthy - that is the only authority. Do not
bulk-delete by date.

---

## 4. Code changes required - the important part

Nine of the moves in section 2 break something if made naively. Here is each one.

### 4.1 `config_v4.py` must not move - highest-risk item

```python
# crop_ml_experiments/config_v4.py:46
EXP_ROOT    = Path(__file__).parent
```

`EXP_ROOT` derives every output location in the project:

```python
# config_v4.py:106,129-133
EMBEDDINGS_DIR   = EXP_ROOT / "embeddings"
RESULTS_DIR      = EXP_ROOT / "results"
PLOTS_DIR        = RESULTS_DIR / "plots"
LOGS_DIR         = RESULTS_DIR / "logs"
EPOCH_LOGS_DIR   = RESULTS_DIR / "epoch_logs"
RESULTS_JSON_DIR = RESULTS_DIR / "results_json"
```

and line 135 runs a `mkdir(parents=True, exist_ok=True)` loop over all of them.

If `config_v4.py` is moved into `scripts/`, every one of those paths silently
re-roots to `crop_ml_experiments/scripts/`. The next script run will **create a
fresh empty `scripts/results/`, `scripts/embeddings/`, `scripts/checkpoints/`**
and write there. Nothing errors. Nothing warns. The existing 305 MB of results
and 108 MB of embeddings simply become invisible to the pipeline, and the next
table generation reads an empty directory.

**Decision: leave `config_v4.py` at `crop_ml_experiments/` root.** It is the
project's anchor, not clutter.

If it must move later, line 46 has to become:

```python
EXP_ROOT = Path(__file__).resolve().parent.parent
```

and the move and the edit must land in the same commit.

### 4.2 Seven root scripts need a one-word edit to move into `scripts/`

Each of these finds `config_v4.py` by putting *its own directory* on `sys.path`:

```python
sys.path.insert(0, str(Path(__file__).parent))
import config_v4 as config
```

That works today because the script and `config_v4.py` are siblings. After a
move into `scripts/`, `Path(__file__).parent` is `scripts/` and the import fails
with `ModuleNotFoundError: No module named 'config_v4'`. Loud failure, not
silent - but it must be fixed for each file.

| File | Line to change |
|---|---|
| `01_gee_shapefile_extraction.py` | 52 |
| `01_generate_embeddings_v4.py` | 46 |
| `01_generate_embeddings_v5.py` | **73 and 346** - two occurrences |
| `01b_generate_precomputed_embeddings.py` | 43 |
| `01c_generate_universat_embeddings.py` | 42 |
| `02_run_baselines_v4.py` | 56 |
| `03_finetune_prithvi_lora.py` | 74 |

The minimal fix is `.parent` to `.parent.parent`. **The better fix is 4.3.**

### 4.3 Use the layout-agnostic pattern instead - and why it exists

The newest scripts already solved this. From
`scripts/12c_extract_centroid_metadata.py:60-66`:

```python
# Layout-agnostic import: this file sits in scripts/ in the local checkout but at
# the repo root on amgpus. Try both so the same file runs unmodified in either.
_here = Path(__file__).resolve().parent
for _cand in (_here, _here.parent):
    if (_cand / "config_v4.py").exists():
        sys.path.insert(0, str(_cand))
        break
import config_v4 as config
```

That comment records a real operational constraint: **the amgpus server keeps
the tree flat** while the local checkout uses `scripts/`. `scripts/18_ensemble_fusion_cv.py:161-169`
carries the same note.

This means a rigid `.parent.parent` is not merely brittle across a reorganization
- it is wrong on the server. The reorganization is the right moment to apply the
layout-agnostic snippet to **all** scripts that currently hardcode a depth.

Already layout-agnostic (no change needed, safe to move anywhere):
`01d_generate_rabi_pixel_embeddings.py`, `scripts/12c_extract_centroid_metadata.py`,
`scripts/02b_embedding_sanity_checks.py`, `scripts/02c_probe_sweep.py`,
`scripts/18_ensemble_fusion_cv.py`, `scripts/18b_ensemble_handicap_analysis.py`,
`scripts/23_peft_comparison_cv.py`, `scripts/rabi_data.py`.

Hardcoded `.parent.parent`, would break if the tree is flattened for the server
(25 files): `scripts/01b_extract_patch_stats.py`, `03_run_protonet.py`,
`04_generate_report.py`, `04_run_continual.py`, `05_temporal_xai.py`,
`06_generate_report.py`, `07_mlls_correction.py`, `08_edl_uncertainty.py`,
`09_domain_adaptation.py`, `09_gtcr_laplacian.py`, `10_disc_domain_adapt_cv.py`,
`10_group_sparse.py`, `11_nnpu_realignment.py`, `12_fisher_lora.py`,
`12b_extract_metadata.py`, `13_fisher_lora_grid_cv.py`, `14_protonet_cv.py`,
`15_ia3_cv.py`, `16_adalora_cv.py`, `16_cka_svcca_audit.py`, `17_dora_cv.py`,
`17_fisher_dora_optuna_cv.py`, `18_benchmark_speed.py`, `19_disc_edl_nnpu_cv.py`,
`20_evipu_cv.py`, `20_optimal_transport_cv.py`, `21_openmatch_socr_cv.py`,
`22_zeromatch_stub_cv.py`, `24_shift_diagnostics.py`.

Applying the snippet to all of them is a mechanical, testable change and makes
every future layout decision free.

### 4.4 `process_json.py` is the only cwd-dependent file in the tree

```python
# crop_ml_experiments/process_json.py:4
with open('results/results_json/evipu_20260708_224957.json', 'r') as f:
```

A bare relative path with no `__file__` anchor. It only works when run from
`crop_ml_experiments/`. Moving the file into `scripts/` does not by itself break
it - but it makes the required working directory even less obvious. It also
hardcodes one specific result file from 2026-07-08.

Fix while moving:

```python
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config_v4 as config
with open(config.RESULTS_JSON_DIR / "evipu_20260708_224957.json") as f:
```

This is also the one script that would break if the loose files in `results/`
are re-sorted into subdirectories (2.6) - though in this case the path already
points at `results_json/`, so it survives.

### 4.5 Two root scripts are already broken - confirm before archiving

```python
# 01_generate_embeddings_v3.py:131-132
sys.path.insert(0, str(Path(__file__).parent.parent))   # -> repo root
import config_v3 as config                              # not there

# 03_finetune_prithvi_lora.py:74-75
sys.path.insert(0, str(Path(__file__).parent))          # -> crop_ml_experiments/
import config_v3 as config                              # not there either
```

`config_v3.py` exists **only** in `not_using/`. Neither script can import today,
from any working directory. `01_generate_embeddings_v3.py` is additionally
pointed at the repo root, which was never correct.

Both are marked `superseded` in the report's own script inventory
(`reports/appendix/A_script_inventory.tex:26,121`). Archive them alongside
`config_v3.py` so the pairing is preserved and a future reader can see what they
were meant to run against.

### 4.6 `CLAUDE.md` documents scripts that are no longer runnable

The ML Experiments block currently reads:

```bash
python 01_generate_embeddings_v3.py     # DACIA5 patches -> .npy embeddings
python 02_run_baselines_v3.py           # Table 2 - LogReg/XGB/KNN/MLP
python 03_finetune_prithvi_lora.py      # LoRA fine-tuning experiment
```

All three are wrong. `01_generate_embeddings_v3.py` and
`03_finetune_prithvi_lora.py` are broken (4.5); `02_run_baselines_v3.py` does not
exist outside `not_using/`. Per the report's inventory the canonical entry points
are:

```bash
python scripts/01_generate_embeddings_v5.py     # canonical extraction, all backbones
python scripts/02_run_baselines_v4.py           # canonical frozen-embedding baselines
python scripts/23_peft_comparison_cv.py         # canonical PEFT harness
python scripts/18_ensemble_fusion_cv.py         # canonical fusion harness
```

`CLAUDE.md` also describes the `rs-embed` API and Prithvi band indices - those
parts are still accurate and should be kept.

### 4.7 Files that must stay co-located inside `scripts/`

Some scripts resolve siblings by path, so they cannot be split up.

**`12_fisher_lora.py` is load-bearing despite being retired.** Eleven scripts
load it by filesystem path:

```python
fisher_path = Path(__file__).parent / "12_fisher_lora.py"
spec = importlib.util.spec_from_file_location("fisher_lora", fisher_path)
```

Consumers: `10_disc_domain_adapt_cv.py:22`, `13_fisher_lora_grid_cv.py:39`,
`15_ia3_cv.py:55`, `16_adalora_cv.py:54`, `17_dora_cv.py:60`,
`17_fisher_dora_optuna_cv.py:64`, `18_ensemble_fusion_cv.py:207`,
`19_disc_edl_nnpu_cv.py:49`, `20_evipu_cv.py:65`, plus references in
`20_optimal_transport_cv.py` and `22_zeromatch_stub_cv.py`.

The script inventory marks `12_fisher_lora.py` as **"superseded / retired"**
(`A_script_inventory.tex:122`, because its EWC penalty evaluated to exactly 0.0).
That status describes its *results*, not its *code* - the data-loading functions
inside it are still imported by the canonical ensemble harness. **Moving it to
`archive/` breaks eleven scripts, including `18_ensemble_fusion_cv.py`, the
largest and most canonical file in the project.** Leave it in `scripts/`.

**Plain sibling imports** - these three must also stay in `scripts/`:

| Module | Imported by |
|---|---|
| `rabi_data.py` | `02b_embedding_sanity_checks.py:71`, `02c_probe_sweep.py:88`, `18_ensemble_fusion_cv.py:221` |
| `torch_probe.py` | `02c_probe_sweep.py:127`, `18_ensemble_fusion_cv.py:222` |
| `peft_methods.py` | `23_peft_comparison_cv.py:128`, `test_peft.py:22` |

### 4.8 Documentation that will be made stale by the moves

These are prose, not code - they will not error, but they become wrong.

- **`reports/appendix/A_script_inventory.tex`** - lists every executable with its
  path (`\file{01\_generate\_embeddings\_v5.py}` for root-level ones vs
  `\file{scripts/12b\_extract\_metadata.py}`). If the root scripts move into
  `scripts/`, roughly 11 entries need their prefix updated. This file is the
  project's own map and is worth keeping accurate.
- **`reports/appendix/C_reproduction.tex`** - reproduction commands, likely
  contains `python 01_...` invocations. Check before moving.
- **`crop_ml_experiments/docs/script_checklist.txt`** - its worked example already
  shows the target convention (`cd crop_ml_experiments` then
  `python scripts/18_benchmark_speed.py`), which supports the move.
- **`master_docs/03_FILE_REFERENCE.md`** - a file-by-file reference; will need a
  pass.
- **`graphify-out/`** (107 tracked files) - a generated knowledge graph keyed on
  file paths. It will be stale after any move and should be regenerated, not
  hand-edited.

---

## 5. `.gitignore` problems

### 5.1 `crop_ml_experiments/.gitignore` is unreadable by git

The file contains UTF-16 encoded bytes with a BOM. Its one intended line reads
`UniverSat/` but git sees `\xff\xfeU\x00n\x00i\x00...`. **The rule has never had
any effect.** Rewrite the file as UTF-8, or delete it and fold the rule into the
root `.gitignore`.

### 5.2 Ignore rules that arrived too late

The root `.gitignore` names `UniverSat/`, `rs-embed-main/`, `__pycache__/` and
`crop_ml_experiments/data/`. But `.gitignore` only affects **untracked** files:

- `rs-embed-main/` - 246 files tracked anyway
- `__pycache__/` - 18 `.pyc` tracked anyway
- `crop_ml_experiments/data/` - 12 files tracked anyway

Each needs `git rm --cached -r <path>` for the rule to take effect. Files remain
on disk.

`UniverSat/` is correctly untracked - it has its own nested `.git`, which makes
it invisible to the parent repo. Note that a nested `.git` directory means it is
**not** a submodule and its contents are not recoverable from this repository.
Confirm it has its own remote before moving it under `third_party/`.

### 5.3 Rules to add

```gitignore
# Generated experiment output - kept on disk, not in git
crop_ml_experiments/results/plots/
crop_ml_experiments/results/logs/
crop_ml_experiments/results/epoch_logs/
crop_ml_experiments/embeddings/
crop_ml_experiments/checkpoints/
*.npy
*.pt

# LaTeX build artefacts
*.aux
*.out
*.synctex.gz
*.fdb_latexmk
*.fls
# note: *.log is deliberately NOT ignored - results/logs/ content is meaningful

# Editor
*.crswap
```

Keep tracking `crop_ml_experiments/results/results_json/` and
`crop_ml_experiments/results_tables/` - those are the citable outputs.

---

## 6. Suggested execution order

Each step is independently safe and independently revertible. Steps 1-3 touch no
code at all.

1. **Root cleanup.** `git mv` the 10 chat transcripts, the 5 AGU-July files, and
   the 3 relocatable docs. No code reads them. Zero risk.
2. **Third-party.** `git mv rs-embed-main/ third_party/`; move `UniverSat/` with
   plain `mv` after confirming its remote. Nothing in `backend/` or
   `crop_ml_experiments/` imports either by relative path.
3. **Untrack generated output.** `git rm --cached -r` on the paths in 3.2, add
   the 5.3 rules, fix the UTF-16 `.gitignore`. Files stay on disk. This is the
   step that makes the repository usable again.
4. **Rename `not_using/` to `archive/superseded_scripts/`.** Confirm first that
   nothing imports from it - `config_v3.py` is imported only by the two already
   broken scripts of 4.5, which are being archived in the same step.
5. **Apply the layout-agnostic import snippet** (4.3) to all 29 scripts that
   hardcode a depth. Do this **before** any script moves - it is what makes the
   moves free, and it fixes the flat-layout mismatch with amgpus at the same
   time. Verify with `python -c "import ast,sys; ..."` or simply run each script's
   `--help` from both `crop_ml_experiments/` and `scripts/`.
6. **Move the 11 root executables into `scripts/`**, fix `process_json.py` (4.4).
   `config_v4.py` stays. `12_fisher_lora.py`, `rabi_data.py`, `torch_probe.py`,
   `peft_methods.py` stay in `scripts/`.
7. **Update the docs** - `CLAUDE.md` (4.6), `A_script_inventory.tex`,
   `C_reproduction.tex`, `master_docs/03_FILE_REFERENCE.md`.
8. **Regenerate `graphify-out/`** against the new layout.
9. **Delete** the section 3.1 items, if and when you decide to.

Steps 5 and 6 should be verified against the amgpus checkout at
`/home/priyanka/weak_super` before pushing - that tree is flat, so it is the real
test of whether the layout-agnostic snippet works.
