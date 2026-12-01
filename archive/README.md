# archive/

Nothing in this directory is on any execution path. Nothing here was deleted -
it is kept because it is either historical record, a superseded version worth
comparing against, or third-party code that is now installed from its own remote.

Created 2026-08-07 during the repository reorganization. See
[`docs/REORGANIZATION_PLAN.md`](../docs/REORGANIZATION_PLAN.md) for the full
analysis.

---

## `chat_transcripts/` - 10 files

Exported assistant conversation logs from 2026-06-22 to 2026-07-07. They open
with `# Chat Conversation` and reference the earlier checkout path
`c:\Users\User\Desktop\ui_crop_clf_lab\`.

They are cited by `master_docs/08_TIMELINE_AND_CHANGELOG.md` and
`crop_ml_experiments/docs/daily_changes.md`, so they are a source, not clutter -
but they are not working documents.

## `superseded_scripts/`

Subdivided by where each file came from, so the provenance stays readable and no
filenames collide.

### `from_not_using/` - 16 files

Formerly `crop_ml_experiments/not_using/`. Renamed because "not using" hid live
history behind an unclear label.

- `config.py`, `config_v2.py`, `config_v3.py` - the config lineage that
  `config_v4.py` replaced. `config_v3.py` is kept specifically because
  `from_experiment_root/01_generate_embeddings_v3.py` and
  `from_experiment_root/03_finetune_prithvi_lora.py` import it; they cannot run
  without it.
- `01_generate_embeddings.py`, `_v2.py`, `_v3.py` - extraction lineage.
- `02_run_baselines.py`, `_v2.py`, `_v3.py` - baseline lineage. Note the old
  `CLAUDE.md` told you to run `02_run_baselines_v3.py`; the canonical script is
  now `scripts/02_run_baselines_v4.py`.
- `10_disc_domain_adapt_old.py` - superseded by `scripts/10_disc_domain_adapt_cv.py`.
- `12_fisher_lora_backup.py`, `13_fisher_lora_grid_cv_backup.py`,
  `17_dora_cv_backup.py` - manual `*_backup` copies. Git already holds this
  history; these are the most redundant files in the repository and the first
  candidates if you ever do decide to delete something.
- `cdse_fetcher.py`, `test_dataset.py`, `test_mask_properties.py` - orphaned support.

### `from_experiment_root/` - 4 files

Formerly loose in `crop_ml_experiments/`.

- `01_generate_embeddings_v3.py` - superseded by v5. **Was already broken**: it
  imports `config_v3`, which has not been at the experiment root for a long time,
  and its `sys.path` bootstrap pointed at the repository root, which was never
  correct. A near-duplicate of `from_not_using/01_generate_embeddings_v3.py`
  (the two differ by one character in a docstring: `32x32` vs `32x32`).
- `01_generate_embeddings_v4.py` - superseded by v5.
- `03_finetune_prithvi_lora.py` - the first LoRA experiment. **Also already
  broken**, same `config_v3` cause.
- `run_refactor.py` - a one-shot migration tool. Line 5 hardcodes
  `c:\Users\User\Desktop\ui_crop_clf_lab\crop_ml_experiments\scripts`, a machine
  that no longer exists. It has already done its job.

### `from_scripts_future/` - 1 file

- `16_cka_svcca_audit_old.py` (212 lines) - superseded by
  `scripts/16_cka_svcca_audit.py` (587 lines).

Note that the other two files in `crop_ml_experiments/scripts/future/` were
**not** archived. `17_optimization_diagnostics.py` and `18_uncertainty_mapping.py`
are not old versions of anything - they have never been run. Searching all of
`results/` for their output names (`param_vs_accuracy_*`, `reliability_mc_dropout_*`,
`reliability_ensembles_*`, `uncertainty_comparison_*`) returns nothing. They are
pending work and stay in `scripts/future/`.

## `agu26_july_abstract/` - 8 files

The July 2026 AGU abstract, superseded by the PEFT-focused version in
`reports/agu26_abstract_peft.md` and `reports/AGU26_PEFT_abstract_for_supervisor_review.pdf`.
Includes the `.aux` / `.log` / `.out` LaTeX build artefacts, kept only so the
set is complete.

## `correspondence/` - 1 file

`message_to_supervisor.txt`.

## `third_party/` - removed on purpose, not archived

`rs-embed-main/` and `UniverSat/` were vendored earlier only to confirm the
embedding extraction was using the right code. Both were deleted deliberately on
2026-08-07 once that was settled, and `archive/third_party/` no longer exists.

Nothing depends on either local copy, which is why removing them is safe:

- **rs-embed** is imported as an installed package -
  `scripts/01b_generate_precomputed_embeddings.py:53` does
  `from rs_embed.core.registry import get_embedder_cls`, resolved from
  `pip install git+https://github.com/cybergis/rs-embed.git`
  (see `crop_ml_experiments/requirements.txt`), never from a directory in this repo.
- **UniverSat** is loaded at runtime through `torch.hub` from `gastruc/UniverSat`
  and cached under `~/.cache/torch/hub`
  (`scripts/01c_generate_universat_embeddings.py:240`).

No code anywhere in `crop_ml_experiments/` or `backend/` puts either directory on
`sys.path`.

If you ever need them back:

```bash
git clone https://github.com/gastruc/UniverSat.git
pip install git+https://github.com/cybergis/rs-embed.git
```

The rs-embed source is also reachable in git history at commit `bf17c15`.

One thing the vendored copies did provide was a version pin, and that has
mattered once: `config_v4.py:278` records `"hub_name": "from_pretrained"` with the
note *"repo changed from universat_b to from_pretrained"* - the UniverSat upstream
API changed underneath this project. Worth remembering if a `torch.hub` load
starts failing for no local reason.

### Related: a gitignore trap that was found here

While these directories were briefly under `archive/third_party/`, the
`.gitignore` rules `UniverSat/` and `rs-embed-main/` were found to be unanchored,
so they matched at **any** depth and silently ignored the new location. An ignored
directory is one `git clean -fdx` away from erasure. Both rules are now anchored
(`/UniverSat/`, `/rs-embed-main/`) so they only apply to a checkout sitting at the
repository root. Unrelated to the deletion above, but worth keeping fixed.

## `reports.zip`

A snapshot of `reports/`, byte-identical to the 30 files that are still live and
newer in that directory.
