# Final Repository Release Audit — Team 07

**Project:** Explainable Turkish Implicit Toxicity Detection  
**Expected GitHub Remote (`origin`):** `https://github.com/Haruncakir/toxicity-turkish.git`  
**Local Branch & Upstream:** `main` tracking `origin/main`  
**Audit Date:** 2026-12-23

---

## 1. Repository & History Integrity

- **Existing Repository Verified:** `git rev-parse --is-shallow-repository` returned `false` (full Git history present locally without truncation).
- **Pre-Release History Preserved:**
  - `1907b05` — `chore: initialize reproducible development environment using uv`
  - `73b0399` — `feat: complete mid-project research deliverables and documentation` (`origin/main` baseline before release)
- **Remote Fetch & Divergence Check:** `git fetch origin` completed cleanly; local `main` and `origin/main` had `0` divergence (`0  0`) prior to adding release commits, confirming clean fast-forward ancestry with zero rewritten commits or force operations.

---

## 2. Release Commits Created (`main`, Fast-Forward Ahead of `origin/main`)

| Order | Commit Hash | Message | Files Changed | Contents Summary |
|---:|---|---|---:|---|
| 1 | `93c9d1d` | `feat: complete Turkish toxicity, XAI, ablation, and gold-eval pipeline` | 24 | `.gitignore`, `pyproject.toml`, `src/toxicity_detection/{config.py,data/,evaluation/,explainability/,models/ablations.py}`, and `scripts/*.py` / `*.sh` |
| 2 | `4e39292` | `test: add Tier 2, XAI alignment, annotation, ablation, and human-gold tests` | 5 | `tests/test_ablation_pipeline.py`, `test_tier2_pipeline.py`, `test_xai_pipeline.py`, `test_human_annotation_package.py`, `test_phase4_human_gold.py` |
| 3 | `ed4b535` | `docs: add verified experimental results, audit trail, and reproduction guide` | 31 | Updated `README.md`, 14 scientific audit/guideline docs (`docs/*.md`), 16 aggregate verified JSON summaries (`reports/`) |
| 4 | *(final commit on `main`)* | `docs: add final repository release audit` | 1 | This release audit report (`docs/final_repository_release_audit.md`) |

*(Note: 60 research/code/test/doc/JSON files were committed across commits `93c9d1d`, `4e39292`, and `ed4b535`, plus this release audit report.)*

---

## 3. Intentional Exclusions & `.gitignore` Protection

Verified via `.gitignore`, `git check-ignore -v`, and staged extension filtering (`0` forbidden `.csv`, `.parquet`, `.jsonl`, `.safetensors`, `.joblib`, `.xlsx`, `.pt`, or `.bin` files staged):

- **Excluded Raw & Processed Datasets:** `data/raw/`, `data/interim/`, `data/downloads/`, `data/processed/*.parquet`, `*.parquet`, `*.xlsx`
- **Excluded Tier 2 & Human Annotation Data:** `data/tier2/` (locked/raw Tier 2 text datasets and teammate host manifest), `data/annotation_review/` (blind worksheets, completed annotator CSVs, `adjudication/`, `adjudication_v2/`, `tier2_human_adjudicated.csv`, `error_review_40.csv`)
- **Excluded Model Checkpoints & Caches:** `.venv/`, `__pycache__/`, `.pytest_cache/`, `.ruff_cache/`, `checkpoints/`, `models/checkpoints/`, `models/ablations/`, `*.safetensors`, `*.joblib`, `*.pt`, `*.bin`, `logs/`, `*.tar.gz`, `.env*`
- **Excluded Prediction Dumps & Text-Bearing XAI Outputs:** `reports/ablations/*_predictions.csv`, `reports/tier2/*_predictions.csv`, `reports/tier2/berturk_tier2_errors_40.csv`, `reports/tier2/tier2_data_audit.json`, `reports/tier2/xai/*.jsonl`, `reports/tier2/xai/smoke_test/`
- **Excluded External Mirror & Non-Release Root Drafts (Left Locally Untracked/Unstaged):** `external/`, `ieee_template.tex`, `Team07_Final.pdf`, `Team07_Final.pptx`
- **Personal Path & Credential Scan:** Personal host paths (`/home/harun`, `/home/burak`) in new/updated docs were sanitized to relative GitHub links or `<repository-root>` / `<teammate-host-path>`; zero secrets or API tokens appear in tracked files.

---

## 4. Verification Summary

- **Lint (`uv run ruff check scripts/run_phase4_human_gold_eval.py tests/test_phase4_human_gold.py`):** `All checks passed!` *(Repo-wide `uv run ruff check` reports only 5 pre-existing style warnings in untouched `scripts/generate_presentation.py`.)*
- **Test Suite (`uv run pytest -v`):** **`63 passed, 5 warnings in 18.44s`** (verified before committing; zero skipped or failing tests).
- **Trailing Whitespace (`git diff --check`):** Clean across all release code, test, and `README.md` edits.

---

## 5. Reproduction Overview

1. Install `uv` and sync pinned Python 3.11 + CUDA dependencies: `uv sync --all-groups`.
2. Download public Tier 1 sources (`Overfit-GM/turkish-toxic-language` [Apache 2.0] and Kaggle 6-class Turkish tweets [ODbL]): `uv run python scripts/download_raw_data.py` and `uv run python scripts/run_prepare_data.py`.
3. Stage locally or generate Tier 1/Tier 2 models, predictions, SHAP attributions, and human-adjudicated labels under their documented local paths (`data/processed/`, `data/tier2/`, `reports/tier2/`, `reports/ablations/`, `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`).
4. Run `uv run python scripts/run_phase4_human_gold_eval.py` to reproduce the human-gold model evaluation, slice metrics, paired bootstraps (`seed=42`, `B=10,000`), SHAP human-rationale plausibility (`1,000` random trials/example), and error comparison under `reports/human_gold/`.

---

## 6. Push Status & Safe Next Action

- **Push Result:** **NOT PUSHED YET (interactive credentials required).** Running `git push -u origin main` paused at `Username for 'https://github.com': ` because no GitHub credential helper or `gh` CLI session is authenticated in this non-interactive environment.
- **Branch State:** Local `main` is cleanly **ahead of `origin/main` as a normal fast-forward** with all release commits preserved locally and zero divergence.
- **Safe Next Action:** Push manually from an authenticated shell using:
  ```bash
  git push -u origin main
  ```
