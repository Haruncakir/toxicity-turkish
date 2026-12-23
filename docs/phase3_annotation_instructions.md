# Phase 3 Practical Workflow: Human Annotation, Adjudication & Error Review

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Companion Guidelines:** [tier2_human_annotation_guidelines.md](../docs/tier2_human_annotation_guidelines.md)  
**Agreement & Adjudication Script:** [evaluate_human_annotations.py](../scripts/evaluate_human_annotations.py)

---

## 1. Prepared Annotation Files (Git-Excluded)

All blank annotation worksheets live under `data/annotation_review/` (excluded from Git via [.gitignore](../.gitignore)):

| File | Rows | Purpose | Contents / Blinding |
|---|---:|---|---|
| `data/annotation_review/annotator_1_blind.csv` | 300 | Independent Annotator 1 labeling + target + rationale spans | `record_id`, verbatim `text`, 15 blank human fields; randomized row order (seed `101`) |
| `data/annotation_review/annotator_2_blind.csv` | 300 | Independent Annotator 2 labeling + target + rationale spans | Same 300 texts in a **different** randomized row order (seed `202`); zero AI labels or model outputs |
| `data/annotation_review/error_review_40.csv` | 40 | Post-annotation model error review | Deterministic 40-error sample from `reports/tier2/berturk_tier2_errors_40.csv` plus blank human review columns |

### Blind Worksheet Schema (17 Columns)
`record_id`, `text`, `label_binary`, `targeted_hostility`, `target_type`, `interpretation_category`, `is_implicit`, `is_sarcastic`, `is_hard_negative`, `has_profanity`, `has_insult`, `has_racist_hate`, `has_sexist_hate`, `has_adult_harassment`, `rationale_spans_json`, `annotator_confidence`, `notes`

Allowed values summary:
- `label_binary`: `0`, `1`
- `targeted_hostility`: `1`, `0`, `unclear`
- `target_type`: `individual`, `social_group`, `institution`, `other`, `none`, `unclear`
- `interpretation_category`: `explicit_attack`, `implicit_attack`, `sarcastic_attack`, `harmless_sarcasm`, `hard_negative_clean`, `easy_clean`, `ambiguous`
- Boolean flags (`is_*`, `has_*`): `0`, `1`
- `rationale_spans_json`: JSON array of zero-based end-exclusive `[start, end]` offsets (`[]` when clean or non-localizable)
- `annotator_confidence`: `high`, `medium`, `low`

### Error-Review Worksheet Schema (`error_review_40.csv`)
Reference columns (`record_id`, `text`, `label_consensus`, `primary_slice`, `slice_sarcasm_toxic`, `berturk_pred`, `berturk_prob_toxic`, `tfidf_pred`, `tfidf_prob_toxic`, `berturk_error_type`, `model_interaction`, `auto_error_category`) plus 8 blank human review columns (`label_binary_defensible`, `hostility_mode`, `targeted_hostility`, `auto_category_appropriate`, `alternative_category`, `explanation`, `reviewer_confidence`, `reviewer_notes`).

---

## 2. Step-by-Step Execution Order

### Step 1 — Strict Blinding Before Annotation
- Assign **Annotator 1** exclusively to `data/annotation_review/annotator_1_blind.csv` and **Annotator 2** exclusively to `data/annotation_review/annotator_2_blind.csv`.
- **Do NOT inspect** `data/annotation_review/error_review_40.csv`, `data/tier2/tier2_locked.parquet`, or `reports/tier2/*` until **both** 300-row blind worksheets are finalized and saved (e.g., as `annotator_1_completed.csv` and `annotator_2_completed.csv`).
- Read [tier2_human_annotation_guidelines.md](../docs/tier2_human_annotation_guidelines.md) before labeling item 1.

### Step 2 — Labeling & Cross-Field Consistency Rules
- Preserve UTF-8 CSV encoding; never edit `record_id` or `text`.
- Enforce all 7 mandatory cross-field consistency invariants (validation rejects violations without altering responses):
  - `targeted_hostility = 0` $\implies$ `target_type = none`; `targeted_hostility = 1` $\implies$ `target_type` $\in$ `{individual, social_group, institution, other, unclear}` (never `none`); `targeted_hostility = unclear` $\implies$ `target_type = unclear`.
  - Clearly non-toxic items (`label_binary = 0`, `interpretation_category != ambiguous`) must have `targeted_hostility = 0` and `target_type = none`—never mark targeted hostility merely because a person or group is mentioned neutrally.
  - `label_binary = 0` must never coexist with `targeted_hostility = 1`.
  - `label_binary = 1` must never coexist with `targeted_hostility = 0` (use `unclear` / `unclear` when hostility is judged present but the target relation cannot be determined).
  - `ambiguous` items retain a best-effort `label_binary` (`0` or `1`) with `annotator_confidence = low`, plus `unclear` / `unclear` (when target relation is indeterminate) or `0` / `none` (when `label_binary = 0` and no hostile target is inferred).
- Enter `[]` (never blank) in `rationale_spans_json` when no hostile span applies.

### Step 3 — Run Agreement & Export Complete 14-Field Blind Adjudication
Once both completed CSVs exist (`annotator_1_completed.csv` and `annotator_2_completed.csv` are never modified), run:

```bash
uv run python scripts/evaluate_human_annotations.py \
    --a1 data/annotation_review/annotator_1_completed.csv \
    --a2 data/annotation_review/annotator_2_completed.csv \
    --out-dir data/annotation_review/adjudication_v2
```

*(Note: `data/annotation_review/adjudication/` is preserved untouched as a historical Phase 3 artifact; active complete adjudication outputs live under `data/annotation_review/adjudication_v2/`.)*

Validation & output guarantees:
- **Strict failure on incomplete/invalid inputs:** Missing values, blank worksheets, invalid categories, **cross-field consistency violations** (e.g., `label_binary = 1` with `targeted_hostility = 0`, `label_binary = 0` with `targeted_hostility = 1`, `targeted_hostility = unclear` with non-`unclear` `target_type`), mismatched IDs/texts, or out-of-range JSON spans fail immediately with explicit `ValueError`/`TypeError` without mutating responses.
- **Complete 14-field disagreement union (`adjudication_worksheet.csv`):** Exports every record exhibiting a disagreement in **any** of the 14 annotation fields (`label_binary`, `targeted_hostility`, `target_type`, `interpretation_category`, `is_implicit`, `is_sarcastic`, `is_hard_negative`, `has_profanity`, `has_insult`, `has_racist_hate`, `has_sexist_hate`, `has_adult_harassment`, `rationale_spans_json`, `annotator_confidence`).
  - Free-text `notes_a1` and `notes_a2` are preserved as metadata and never trigger an adjudication row on their own.
  - **Confidence-only disagreements are included** so low-confidence/ambiguous sensitivity analyses reflect adjudicated confidence decisions.
- **Complete audit-trail schema (48 columns):** `record_id`, `text`, `disagreed_fields`, `<field>_a1` and `<field>_a2` for all 14 annotation fields, `notes_a1`, `notes_a2`, `adjudicated_<field>` for all 14 annotation fields (including `adjudicated_has_profanity`, `adjudicated_has_insult`, `adjudicated_has_racist_hate`, `adjudicated_has_sexist_hate`, `adjudicated_has_adult_harassment`, and `adjudicated_annotator_confidence`), and `adjudicator_notes`. Zero AI labels, model predictions, probabilities, XAI values, or model error categories appear.
- **Agreement breakdown (`agreement_summary.json`):** Ordinary Cohen's $\kappa$ for binary/boolean and nominal fields, quadratic weighted Cohen's $\kappa$ for `annotator_confidence`, span Jaccard/exact match rates, and `ambiguous` / `low`-confidence counts.

### Step 4 — Blind Adjudication & Deterministic Human Gold Assembly
1. **Resolve every disagreed field blindly:** Inside `data/annotation_review/adjudication_v2/adjudication_worksheet.csv`, enter a resolved value in `adjudicated_<field>` for **every field listed in `disagreed_fields`** (including `adjudicated_has_insult`, `adjudicated_rationale_spans_json`, and `adjudicated_annotator_confidence`), plus optional `adjudicator_notes`.
   - For fields where Annotator 1 and Annotator 2 already agree on a disputed row, `adjudicated_<field>` may be left blank and will automatically carry forward the validated shared value.
   - Never modify `annotator_1_completed.csv` or `annotator_2_completed.csv`.
2. **Assemble the frozen 300-record human gold file (`tier2_human_adjudicated.csv`):**
   ```bash
   uv run python scripts/evaluate_human_annotations.py \
       --a1 data/annotation_review/annotator_1_completed.csv \
       --a2 data/annotation_review/annotator_2_completed.csv \
       --out-dir data/annotation_review/adjudication_v2 \
       --assemble-from data/annotation_review/adjudication_v2/adjudication_worksheet.csv \
       --gold-out data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv
   ```
   - **Assembly mode safety:** Supplying `--assemble-from` skips `export_disagreements()`, computes agreement statistics in memory without overwriting `adjudication_worksheet.csv` or existing `agreement_summary.json` (pass `--summary-out` to write a separate summary file), and enforces path-collision checks rejecting any output target colliding with `--assemble-from`, `--a1`, `--a2`, or `adjudication_worksheet.csv`.
   - **Assembly behavior & failure conditions:** Produces **300 unique records** sorted deterministically by `record_id`, carrying forward agreed A1/A2 values, requiring non-empty valid `adjudicated_<field>` values wherever A1 and A2 disagree (never silently choosing A1 or A2), validating all 7 cross-field consistency invariants and zero-based `[start, end]` spans against exact original text, and preserving all 14 `<field>_a1`/`<field>_a2` and `notes_a1`/`notes_a2` columns alongside final gold columns (`was_adjudicated`, `disagreed_fields`, `adjudicator_notes`). Any missing disputed row, unresolved empty adjudicated field, invalid enum/span, or cross-field violation halts assembly with a descriptive `ValueError`.

### Step 5 — Complete Error Review (`error_review_40.csv`)
Only after both 300-row human annotations and adjudication are complete and `tier2_human_adjudicated.csv` is frozen, inspect `data/annotation_review/error_review_40.csv` to audit BERTurk and TF-IDF error categories (`fn_missed_implicit_nonsarcastic`, `fn_missed_sarcastic_toxicity`, `fn_missed_explicit_toxicity`, `fn_missed_mixed_implicit`, `fp_hard_negative_lexical_or_topic_trigger`).

### Step 6 — Post-Adjudication Model & Sensitivity Evaluation
Score frozen Tier 2 predictions against the assembled 300-record human gold labels—both overall and in a **sensitivity analysis excluding adjudicated `ambiguous` or `low`-confidence items** (use a separate `--out-dir` such as `adjudication_v2/eval` or combine with `--assemble-from` so `adjudication_worksheet.csv` is not overwritten):

```bash
uv run python scripts/evaluate_human_annotations.py \
    --a1 data/annotation_review/annotator_1_completed.csv \
    --a2 data/annotation_review/annotator_2_completed.csv \
    --out-dir data/annotation_review/adjudication_v2/eval \
    --adjudicated-csv data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv
```

When `human_gold_model_eval.json` is produced, both full-dataset metrics and `sensitivity_excluding_ambiguous_or_low_confidence` metrics are reported, and `rationale_spans_json` in `tier2_human_adjudicated.csv` can be projected onto `character_offset_v1` surface words (`src/toxicity_detection/explainability/alignment.py`) to test token-level SHAP plausibility against human attack rationales.
