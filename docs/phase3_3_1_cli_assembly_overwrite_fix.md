# Phase 3.3.1 — CLI Assembly Overwrite Bug Fix Report

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Date:** 2026-12-23  
**Fixed Script:** [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py)  
**Regression Tests:** [test_human_annotation_package.py](../tests/test_human_annotation_package.py)

---

## 1. Confirmed Root Cause

In `main()` of [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py), `export_disagreements(merged, args.out_dir / "adjudication_worksheet.csv")` and `(args.out_dir / "agreement_summary.json").write_text(...)` executed unconditionally **before** `if args.assemble_from is not None: assemble_human_gold(...)`.

When invoked with both `--out-dir data/annotation_review/adjudication_v2` and `--assemble-from data/annotation_review/adjudication_v2/adjudication_worksheet.csv`, the script overwrote the user's manually completed worksheet with a newly exported blank worksheet before `assemble_human_gold()` read it, causing the failure:

```text
Unresolved disagreement for [syn2_0235748350db1b3e] in field 'label_binary': adjudicated_label_binary must be non-empty.
```

---

## 2. Implementation Changes

1. **Mode Separation in `main(argv)`:**
   - **Evaluation/export mode (`--assemble-from` absent):** Loads and validates both annotator CSVs, computes agreement statistics, exports `adjudication_worksheet.csv`, and writes `agreement_summary.json` (or `--summary-out`).
   - **Assembly mode (`--assemble-from` supplied):** Loads and validates both annotator CSVs, computes agreement statistics **in memory** only, **never calls `export_disagreements()`**, leaves `adjudication_worksheet.csv` and existing `agreement_summary.json` untouched (writing a summary only if a separate `--summary-out` path is explicitly provided), and executes `assemble_human_gold()`.
2. **Defensive Path-Collision Validation:**
   - In `main()`: resolves `args.assemble_from`, `args.out_dir / "adjudication_worksheet.csv"`, `gold_out`, `args.a1`, `args.a2`, and optional `--summary-out` / `human_gold_model_eval.json`. Even when `args.assemble_from.resolve() == (args.out_dir / "adjudication_worksheet.csv").resolve()` (normal assembly usage against `--out-dir`), export is skipped cleanly; any output path (`--gold-out`, `--summary-out`, eval JSON) colliding with `args.assemble_from`, `adjudication_worksheet.csv`, `--a1`, `--a2`, or an existing `agreement_summary.json` raises a descriptive `ValueError`.
   - In `assemble_human_gold()`: resolves `out_path` and refuses execution if it collides with `a1_path`, `a2_path`, or `adjudication_path`.

---

## 3. Regression Tests Added

Added `test_cli_assembly_preserves_worksheet_and_separates_modes` in [test_human_annotation_package.py](../tests/test_human_annotation_package.py), exercising `main(argv)` end-to-end on temporary synthetic fixtures (never modifying real annotations):
1. Ordinary evaluation mode (`--assemble-from` absent) writes a fresh blank `adjudication_worksheet.csv` and `agreement_summary.json`.
2. Calling CLI assembly mode on an unresolved worksheet raises `ValueError` while preserving the worksheet's exact SHA-256.
3. Calling CLI assembly mode with `--gold-out` colliding with `--assemble-from` raises `ValueError` without overwriting input.
4. Calling CLI assembly mode with a populated `adjudication_worksheet.csv` (including synthetic `syn2_0235748350db1b3e` resolution) produces `tier2_human_adjudicated.csv`, uses the exact provided `adjudicated_*` values, and leaves both `adjudication_worksheet.csv` and existing `agreement_summary.json` **byte-for-byte identical** (verified by SHA-256).

---

## 4. Verification & Evidence Preservation

All completed human annotation files (`annotator_1_completed.csv`, `annotator_2_completed.csv`), the manually completed `data/annotation_review/adjudication_v2/adjudication_worksheet.csv` (`sha256: c02853aa93588661a781f498f5cb047bb1652e8a2df1699653d4e76ab23158c9`), `agreement_summary.json`, historical `adjudication/`, locked datasets, models, and reports were verified untouched by SHA-256 after running `ruff check` and `pytest -v`.
