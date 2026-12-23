# Phase 3.2 — Annotation Cross-Field Consistency Audit

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Date:** 2026-12-23  
**Updated Deliverables:**
- [tier2_human_annotation_guidelines.md](../docs/tier2_human_annotation_guidelines.md)
- [phase3_annotation_instructions.md](../docs/phase3_annotation_instructions.md)
- [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py)
- [test_human_annotation_package.py](../tests/test_human_annotation_package.py)

## Distribution Verdict: **READY FOR DISTRIBUTION**

All cross-field inconsistencies among `label_binary`, `targeted_hostility`, `target_type`, and `interpretation_category` are resolved both in documentation and in strict deterministic code validation. Invalid cross-field combinations fail immediately with descriptive errors and never mutate annotator answers.

---

## 1. Cross-Field Semantics Enforced

Implemented in `validate_record_consistency()` inside [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py) and called for both annotators on every row in `load_and_validate_pair()`:

1. `targeted_hostility = 0` $\implies$ `target_type = none`
2. `targeted_hostility = 1` $\implies$ `target_type` $\in$ `{individual, social_group, institution, other, unclear}` (never `none`)
3. `targeted_hostility = unclear` $\implies$ `target_type = unclear`
4. `label_binary = 0` must never coexist with `targeted_hostility = 1`
5. Clearly non-toxic items (`label_binary = 0`, `interpretation_category != ambiguous`) must have `targeted_hostility = 0` and `target_type = none`
6. Ambiguous items (`interpretation_category = ambiguous`) keep a best-effort `label_binary` (`0` or `1`) and `annotator_confidence = low`; when `label_binary = 0`, target fields may be `0`/`none` or `unclear`/`unclear`; when `label_binary = 1`, target fields may be `unclear`/`unclear` (or `1`/non-`none`), never `0`/`none`
7. `label_binary = 1` must never coexist with `targeted_hostility = 0`

### Truth Table Summary

| `label_binary` | `interpretation_category` | Allowed `(targeted_hostility, target_type)` |
|---|---|---|
| `1` | `explicit_attack`, `implicit_attack`, `sarcastic_attack` | `("1", individual/social_group/institution/other/unclear)` or `("unclear", "unclear")` |
| `0` | `easy_clean`, `hard_negative_clean`, `harmless_sarcasm` | `("0", "none")` only |
| `0` | `ambiguous` | `("0", "none")` or `("unclear", "unclear")` |
| `1` | `ambiguous` | `("unclear", "unclear")` or `("1", non-"none")` |

Invalid combinations raise a descriptive `ValueError` identifying `[record_id_annotator]` and offending values without altering input CSVs.

---

## 2. Documentation & Illustrative Examples Check

- Section 3.3, Section 4 item 7, and Illustrative Example 6 (`Sonunda sen de bir konuda haklı çıktın.`) in [tier2_human_annotation_guidelines.md](../docs/tier2_human_annotation_guidelines.md) align cleanly with all 7 rules above.
- Step 2 and Step 3 of [phase3_annotation_instructions.md](../docs/phase3_annotation_instructions.md) explicitly reflect all 7 invariants.
- No benchmark record IDs, texts, or answers from `data/tier2/tier2_locked.parquet` appear anywhere in guidelines or instructions.

---

## 3. Preserved Artifacts & Verification

- Blind worksheets (`data/annotation_review/annotator_1_blind.csv` and `data/annotation_review/annotator_2_blind.csv`) remain unchanged (`300` rows, `17` columns, blank human fields, exact texts, distinct randomized orders) and Git-ignored via [.gitignore](../.gitignore).
- Frozen datasets (`data/tier2/tier2_locked.parquet`, `data/processed/test.parquet`), predictions, checkpoints, XAI artifacts, and historical bootstrap reports remain untouched.
- Verification suite (`uv run ruff check scripts/evaluate_human_annotations.py tests/test_human_annotation_package.py`, `uv run pytest -v` including `test_cross_field_valid_and_invalid_combinations` and `test_illustrative_ambiguous_example_valid_and_absent_from_benchmark`, leakage checks, template parity checks, and `git status --short`) passes cleanly.
