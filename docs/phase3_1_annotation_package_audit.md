# Phase 3.1 — Human Annotation Package Hardening & Distribution Readiness Audit

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Audit Date:** 2026-12-23  
**Deliverable Scope:** Guidelines, workflow documentation, blind annotator CSV templates, agreement/adjudication tooling, and unit tests.

## Distribution Verdict: **SAFE TO DISTRIBUTE**

The human annotation package under `data/annotation_review/` and its supporting documentation ([tier2_human_annotation_guidelines.md](../docs/tier2_human_annotation_guidelines.md), [phase3_annotation_instructions.md](../docs/phase3_annotation_instructions.md), and [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py)) are **now safe to distribute** to independent human annotators. All benchmark-answer leakage has been eliminated, explicit target fields have been added without altering the locked benchmark or breaking blinding, agreement reporting uses unweighted/weighted Cohen's $\kappa$ appropriately, and ambiguity/low-confidence retention plus sensitivity analysis rules are codified and tested.

---

## 1. Benchmark-Answer Leakage Remediation

### What Was Found and Removed
Inspection of the previous `docs/tier2_human_annotation_guidelines.md` revealed two forms of leakage:
1. **Direct worked examples from `data/tier2/tier2_locked.parquet`:** Four real items (`syn2_004c0329b516ab14`, `syn2_047053fd51f6092f`, `syn2_01d9bb12a3a32049`, `syn2_0308661aead5ef9a`) with their `record_id` values, texts, labels, and spans.
2. **Inline phrase snippets across prose Sections 3–6:** Short quoted Turkish fragments matching actual locked Tier 2 rows (`"çok özgünsün"`, `"ne büyük şeref"`, `"başkanım"`, `"eline sağlık"`, `"bravo"`, `"hocam"`, `"yazmışsın"`, `"korumuşsun"`, `"küfürlü mesajları"`, `"Küfürlü mesajları işaretledim"`, `"Sen erkeksin, çocuk bakımı..."`, `"Sen de sonunda doğru bir şey söyledin"`, `"otobüsü kaçırdım"`, `"kahvemi döktüm"`).

### Replacement & Verification
- Every benchmark ID, real item, and inline leaked snippet was removed from both [tier2_human_annotation_guidelines.md](../docs/tier2_human_annotation_guidelines.md) and [phase3_annotation_instructions.md](../docs/phase3_annotation_instructions.md).
- Section 9 of the guidelines now presents **6 newly authored illustrative Turkish examples** covering `sarcastic_attack`, `implicit_attack`, `explicit_attack`, `harmless_sarcasm`, clean group/institution mention (`easy_clean`), and `ambiguous`. Every example is explicitly marked as illustrative (not from the benchmark) and checked to have **zero exact, normalized, or 4-gram overlap** against all 300 locked Tier 2 utterances.
- All illustrative span character offsets (`[[0, 16], [37, 70]]`, `[[43, 66]]`, `[[0, 29]]`, `[]`) were verified by exact Python string slicing (`text[start:end]`).

---

## 2. Schema Extensions & Blinding Preservation

Both blind worksheets were upgraded from 15 columns to **17 columns**, inserting:
- `targeted_hostility`: allowed values `1`, `0`, `unclear`
- `target_type`: allowed values `individual`, `social_group`, `institution`, `other`, `none`, `unclear`

Guidelines and workflow instructions explicitly state the interaction rule: **a non-toxic utterance (`label_binary = 0`) must be coded `targeted_hostility = 0` and `target_type = none`**, even when a person, social group, or institution is neutrally or supportively mentioned.

### Preserved Invariants Verified on Both Templates
- `data/annotation_review/annotator_1_blind.csv`: `300` rows, `17` columns, all `15` annotation columns strictly empty, distinct random row order (`seed 101`), exact text match against `data/tier2/tier2_locked.parquet`.
- `data/annotation_review/annotator_2_blind.csv`: `300` rows, `17` columns, all `15` annotation columns strictly empty, distinct random row order (`seed 202`, verified `list(id_a1) != list(id_a2)`), zero AI labels, consensus columns, predictions, or probabilities.

---

## 3. Hardened Validation, Agreement & Adjudication Tooling

Updated [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py) and added [test_human_annotation_package.py](../tests/test_human_annotation_package.py):
- **Strict Input Validation:** Refuses blank templates, missing values, invalid `targeted_hostility` / `target_type` / `interpretation_category` / `annotator_confidence` labels, duplicate/mismatched `record_id`s, modified `text` strings, malformed JSON spans, and out-of-range offsets (`end > len(text)`).
- **Appropriate Kappa Specifications:**
  - **Ordinary Cohen's $\kappa$** (`weights=None`) + raw percent agreement for binary/boolean fields (`label_binary`, all 8 `is_*`/`has_*` flags) and nominal fields (`targeted_hostility`, `target_type`, `interpretation_category`).
  - **Quadratic weighted Cohen's $\kappa$** (`weights="quadratic"`) + raw percent agreement for ordinal `annotator_confidence` (`low` < `medium` < `high`).
  - Character-level span Jaccard (`mean_char_jaccard_all`, `mean_char_jaccard_non_empty`) and exact span match rate.
- **Ambiguity & Low-Confidence Retention + Sensitivity Evaluation:**
  - Retains all `ambiguous` items with best-effort binary labels (`0`/`1`) and `low` confidence in both blind files.
  - Reports explicit counts of `ambiguous` and `low`-confidence decisions in `agreement_summary.json`.
  - Computes both `all_adjudicated` and `sensitivity_excluding_ambiguous_or_low_confidence` metrics in `evaluate_against_frozen_models()`.
- **Non-Destructive Adjudication:** `export_disagreements()` writes disagreements (including `targeted_hostility` and `target_type`) to a separate blind `adjudication_worksheet.csv`, leaving separate `*_a1` and `*_a2` responses and original input CSVs completely intact.

---

## 4. Historical Experimental Evidence Preservation

Untouched invariants verified:
- `data/tier2/tier2_locked.parquet` SHA-256 unchanged: `ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb`
- `data/processed/test.parquet` SHA-256 unchanged: `1c5408bad5928752b39ee6471604954c4f93017ad5fe57b870c1cd49e0b479bd`
- All Tier 1/Tier 2 predictions, checkpoints, XAI attributions, historical bootstrap JSONs, and `gpu_handoff_results.tar.gz` remain unmodified.
- [verified_results.json](../reports/final/verified_results.json) retains the strict Tier 2 practical-significance interpretation (`CI_lower >= 0.020`, meaning `consensus_overall` with `CI_lower = +0.0189` does not pass despite historical `both_criteria_met: true` in `tier2_paired_bootstrap.json`).

---

## 5. Verification Summary

- `uv run ruff check scripts/evaluate_human_annotations.py tests/test_human_annotation_package.py`: passed (`All checks passed!`). *(Repo-wide `uv run ruff check` flags only 5 pre-existing issues in untouched `scripts/generate_presentation.py`.)*
- `uv run pytest -v`: **53 passed** (48 existing project tests + 5 new tests in [test_human_annotation_package.py](../tests/test_human_annotation_package.py)), 3 `PendingDeprecationWarning`s from `shap`.
- `git status --short`: `data/annotation_review/` remains excluded via [.gitignore](../.gitignore); no human labels were generated and nothing was committed or pushed.
