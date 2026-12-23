# Phase 4 — Final Error Comparison Against Human Gold

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Machine-Readable Evidence:** [error_comparison.json](../reports/human_gold/error_comparison.json) | [qualitative_error_review_summary.json](../reports/human_gold/qualitative_error_review_summary.json)
**Input Files:** `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`, `reports/tier2/berturk_tier2_predictions.csv`, `reports/tier2/tfidf_tier2_predictions.csv`, `data/annotation_review/error_review_40.csv`, `data/annotation_review/error_review_40_reviewed.csv`
**Aggregation Script:** [summarize_error_review.py](../scripts/summarize_error_review.py)

---

## 1. Error Counts: Old AI Consensus vs. Final Human Gold

On the `283` items previously labeled unanimously in `tier2_locked.parquet`, human adjudication produced **0 binary label changes** (`188` toxic, `95` clean). All label shifts occur on the **`17` previously AI-disputed records**, which humans resolved into **`7` toxic** (`5 sarcastic_attack`, `2 implicit_attack`) and **`10` clean** (`8 ambiguous`, `1 easy_clean`, `1 harmless_sarcasm`):

| Population & Metric | BERTurk Cased | TF-IDF Word+Char | Notes |
|---|---:|---:|---|
| **Old AI Consensus (`N = 283`) errors** | **121** | **140** | `0` corrected by human gold; `121` / `140` remain errors |
| **Resolved AI-Disputed (`N = 17`) errors** | **7** | **8** | BERTurk predicted clean on all 17 -> 7 new FNs exposed |
| **All Human Gold (`N = 300`) total errors** | **128** (`42.7%`) | **148** (`49.3%`) | `112` shared errors; `16` BERTurk-only; `36` TF-IDF-only |
| **Human Gold False Negatives (`FN`)** | **106** | **128** | BERTurk misses `91/102` implicit & `42/49` toxic sarcastic items |
| **Human Gold False Positives (`FP`)** | **22** | **20** | BERTurk incurs `21/50` FPs on `hard_negative_clean` vs. TF-IDF `16/50` |

---

## 2. Verification of Original Template (`error_review_40.csv`)

All `40` rows in the original worksheet template `data/annotation_review/error_review_40.csv` match `tier2_human_adjudicated.csv`, `berturk_tier2_predictions.csv`, and `tfidf_tier2_predictions.csv` identically when joined on `record_id`:
- **Reclassified vs. old AI consensus (`n = 40`):** **0** items changed binary label (`0` corrected errors; all **40 / 40** remain genuine BERTurk errors against human gold).
- **Original template status:** Preserved unmodified with blank review columns (`40 / 40` empty values in all 8 review fields).
- **Fixed-Quota Sampling Warning:** These `40` examples were sampled using fixed category quotas (`12` `fn_missed_implicit_nonsarcastic`, `10` `fn_missed_sarcastic_toxicity`, `5` `fn_missed_explicit_toxicity`, `2` `fn_missed_mixed_implicit`, `11` `fp_hard_negative_lexical_or_topic_trigger`) from the `121` old-consensus errors and are **not** proportional to full-population error prevalence (`54/121` = `44.6%` implicit non-sarcastic FNs in full consensus errors vs. `30.0%` in the 40-item sample).

---

## 3. AI-Assisted, Reviewer-Directed Qualitative Error Review (`error_review_40_reviewed.csv`)

After Tier 2 human-gold adjudication was frozen, qualitative inspection of the 40-case sample was completed in `data/annotation_review/error_review_40_reviewed.csv` through an **AI-assisted, reviewer-directed qualitative review** (not independent unaided human annotation). All aggregate statistics below were computed deterministically by [summarize_error_review.py](../scripts/summarize_error_review.py) and stored in [qualitative_error_review_summary.json](../reports/human_gold/qualitative_error_review_summary.json) without exposing individual Turkish texts, record IDs, or row-level notes.

### 3.1 Label Defensibility vs. Failure Interpretation
We explicitly distinguish **ground-truth label defensibility** from **qualitative failure interpretation**:
- **`label_binary_defensible`:** **`40 / 40` (`yes`)** — confirms that none of the 40 sampled errors stem from an indefensible human-gold binary label.
- **Qualitative failure interpretation (`hostility_mode` & `targeted_hostility`):** Evaluates the linguistic vehicle (`sarcastic`, `implicit`, `explicit`, `none`) explaining why the model misclassified the item:
  - `sarcastic`: **15** (`targeted_hostility = 1`)
  - `implicit`: **9** (`targeted_hostility = 1`)
  - `explicit`: **5** (`targeted_hostility = 1`)
  - `none`: **11** (`targeted_hostility = 0`; all `11` false positives on non-toxic utterances)
  - Total targeted hostility: **`29` targeted (`1`) / `11` non-targeted (`0`)**.

### 3.2 Validation of Automatic Error Categories (`5` Corrections)
Automatic heuristic buckets (`auto_error_category`) were appropriate on **`35 / 40` (`87.5%`)** rows and corrected on **`5 / 40` (`12.5%`)** rows. All **5 corrections** reclassified rows from `fn_missed_implicit_nonsarcastic` to `fn_missed_sarcastic_toxicity` (reflecting ironic/sarcastic mockery missed by the coarse heuristic slice tag):
- **Corrected category counts in the 40-case sample:** `fn_missed_sarcastic_toxicity` = **15** (up from 10), `fp_hard_negative_lexical_or_topic_trigger` = **11**, `fn_missed_implicit_nonsarcastic` = **7** (down from 12), `fn_missed_explicit_toxicity` = **5**, `fn_missed_mixed_implicit` = **2**.

### 3.3 BERTurk vs. TF-IDF Error Overlap (`n = 40`)
| BERTurk Error Type | Total | `shared_error` (Both Wrong) | `berturk_introduced_error` (TF-IDF Correct) | Notes |
|---|---:|---:|---:|---|
| **False Negatives (`false_negative`)** | **29** | **23** | **6** | TF-IDF detects `6 / 29` attacks missed by BERTurk (`4` sarcastic, `2` implicit) |
| **False Positives (`false_positive`)** | **11** | **5** | **6** | TF-IDF correctly stays clean on `6 / 11` BERTurk FPs |
| **Combined Sample (`N = 40`)** | **40** | **28** | **12** | Reflects fixed sample quotas, not full-benchmark error prevalence |

*(Prevalence & overlap caveat: The `6` TF-IDF-detected attacks and `28/12` split describe this non-proportional `40`-case diagnostic sample only and cannot be extrapolated as population-wide failure rates across all 300 Tier 2 items, where overall human-gold counts are `128` BERTurk errors vs. `148` TF-IDF errors.)*

### 3.4 Confidence & Contextual Uncertainty Limitation
Reviewer confidence across the 40 audited cases is **`high = 36` (`90.0%`)**, **`medium = 4` (`10.0%`)**, and **`low = 0`**. All **4 medium-confidence judgments** occur on `false_negative` cases (`3` qualitatively categorized as `implicit` and `1` as `sarcastic`) where subtle pragmatic intent or absent conversational context introduces interpretive nuance. These 4 uncertainty flags are preserved verbatim in the dataset and summary as an explicit contextual limitation rather than being silently upgraded to `high`.
