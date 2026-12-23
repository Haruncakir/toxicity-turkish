# Phase 3.3 — Adjudication Worksheet Completeness & Human Gold Assembly Audit

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Date:** 2026-12-23  
**Updated Pipeline & Documentation:**
- [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py)
- [test_human_annotation_package.py](../tests/test_human_annotation_package.py)
- [phase3_annotation_instructions.md](../docs/phase3_annotation_instructions.md)

## Adjudication Readiness Verdict: **READY FOR HUMAN USE**

Both completed human annotation files (`data/annotation_review/annotator_1_completed.csv` and `data/annotation_review/annotator_2_completed.csv`) were independently audited across all 300 records, the missing-field/missing-row export defects were repaired, complete outputs were written to `data/annotation_review/adjudication_v2/` (preserving historical `data/annotation_review/adjudication/` untouched), and the deterministic 300-record gold assembly pipeline is implemented and verified.

---

## 1. Audit of Completed Annotator Inputs (`N = 300`)

- **Record & ID parity:** Both files contain exactly `300` rows covering the identical set of `300` unique `record_id` values matching `data/tier2/tier2_locked.parquet`, with `0` duplicate IDs and exact UTF-8 `text` equality across all `300` rows.
- **Validation pass:** All `300` rows pass strict completeness, enum membership, JSON character-span bounds, and all 7 cross-field consistency rules (`load_and_validate_pair` exited cleanly with zero errors).
- **Byte-for-byte preservation:**
  - `annotator_1_completed.csv` SHA-256: `10dd21a9ddd47d068710e55a2399d63fe52269c7f592ad93039b1621068b772f`
  - `annotator_2_completed.csv` SHA-256: `2a8d2aeb9e6e85beea533cdbf4acc8fe36fc1f2bcbf07fa7e729a4cbfac23a18`

---

## 2. Discrepancy Reconciliation & Per-Field Disagreement Counts

| Field | Field Type | Recomputed Disagreements | Previous `agreement_summary.json` | Old 45-Row Worksheet | Corrected 50-Row Worksheet (`adjudication_v2`) |
|---|---|---:|---:|---:|---:|
| `label_binary` | Binary | `12` | `12` | `12` | **`12`** |
| `targeted_hostility` | Nominal | `14` | `14` | `14` | **`14`** |
| `target_type` | Nominal | `14` | `14` | `14` | **`14`** |
| `interpretation_category` | Nominal | `45` | `45` | `45` | **`45`** |
| `is_implicit` | Binary | `12` | `12` | `12` | **`12`** |
| `is_sarcastic` | Binary | `27` | `27` | `27` | **`27`** |
| `is_hard_negative` | Binary | `13` | `13` | `13` | **`13`** |
| `has_profanity` | Binary | `0` | `0` | *Source cols omitted* | **`0`** (`_a1`/`_a2` + `adjudicated_` present) |
| `has_insult` | Binary | `12` | `12` | `12` *(source/adj cols omitted)* | **`12`** |
| `has_racist_hate` | Binary | `0` | `0` | *Source cols omitted* | **`0`** (`_a1`/`_a2` + `adjudicated_` present) |
| `has_sexist_hate` | Binary | `0` | `0` | *Source cols omitted* | **`0`** (`_a1`/`_a2` + `adjudicated_` present) |
| `has_adult_harassment` | Binary | `0` | `0` | *Source cols omitted* | **`0`** (`_a1`/`_a2` + `adjudicated_` present) |
| `rationale_spans_json` | Span list | `12` | `12` (`0.96` exact match) | `12` | **`12`** |
| `annotator_confidence` | Ordinal | `47` | `47` | `42` (**5 missing**) | **`47`** |
| `notes` *(metadata only)* | Free text | `45` differing strings | *(Excluded by design)* | *Columns omitted* | Preserved in `notes_a1`/`notes_a2`; never triggers rows |

### Root Causes Fixed
1. **Five missing confidence-only rows (`45` $\to$ `50`):** `export_disagreements()` previously checked `BINARY_FIELDS + BOOLEAN_FIELDS + NOMINAL_FIELDS + rationale_spans_json`, omitting `ORDINAL_FIELDS` (`annotator_confidence`). Consequently, `5` confidence-only disagreement records (`syn2_1031b37583cead02`, `syn2_890c60ed6f1c5632`, `syn2_c2f1a51b4a3e55ec`, `syn2_d773dced19229b87`, `syn2_f41c74216c6a1dfd`, all `high` vs. `medium`) were excluded from the original 45-row worksheet. Including all `14` fields produces the exact union of **`50` rows** (`50` unique `record_id`s).
2. **Missing source & adjudicated columns (`31` $\to$ `48` columns):** Added `<field>_a1`, `<field>_a2`, and `adjudicated_<field>` for all 5 `has_*` flags (`has_profanity`, `has_insult`, `has_racist_hate`, `has_sexist_hate`, `has_adult_harassment`), added `notes_a1` and `notes_a2`, and standardized `adjudicated_confidence` $\to$ `adjudicated_annotator_confidence`.

---

## 3. Complete Schema & Final Gold Assembly Verification

- **Worksheet schema (`data/annotation_review/adjudication_v2/adjudication_worksheet.csv`):** `50` rows $\times$ `48` columns (`record_id`, `text`, `disagreed_fields`, `28` A1/A2 columns, `notes_a1`, `notes_a2`, `14` `adjudicated_<field>` columns, `adjudicator_notes`).
- **Deterministic Gold Assembly (`assemble_human_gold()`):** Implemented in [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py) to read completed `a1`, `a2`, and completed `adjudication_worksheet.csv`, outputting `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv` (`300` unique records sorted by `record_id`) with:
  - Automatic carry-forward of agreed values across all `14` fields.
  - Mandatory non-empty, validated `adjudicated_<field>` resolution for every disagreed field (refuses silent A1/A2 fallback, missing rows, blank resolved fields, invalid enums/spans, or cross-field violations).
  - Full retention of `<field>_a1`, `<field>_a2`, `notes_a1`, `notes_a2`, `was_adjudicated`, `disagreed_fields`, and `adjudicator_notes`.
- **Blinding & Evidence Preservation:** Zero TF-IDF/BERTurk predictions, probabilities, SHAP values, AI-drafted labels, or model error categories appear in the worksheet; `data/tier2/tier2_locked.parquet`, `data/processed/test.parquet`, `models/*`, `reports/*`, and historical `data/annotation_review/adjudication/` remain completely untouched.

---

## 4. Lint & Regression Test Verification

All 15 regression cases required by Part E plus completed-export parity checks were added to [test_human_annotation_package.py](../tests/test_human_annotation_package.py) and executed cleanly after final edits (`ruff check` passed; full `pytest` suite passed; `data/annotation_review/` remains Git-ignored).
