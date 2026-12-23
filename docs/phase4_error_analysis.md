# Phase 4 — Final Error Comparison Against Human Gold

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Machine-Readable Evidence:** [error_comparison.json](../reports/human_gold/error_comparison.json)  
**Input Files:** `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`, `reports/tier2/berturk_tier2_predictions.csv`, `reports/tier2/tfidf_tier2_predictions.csv`, `data/annotation_review/error_review_40.csv`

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

## 2. Verification of `error_review_40.csv`

All `40` rows in `data/annotation_review/error_review_40.csv` match `tier2_human_adjudicated.csv`, `berturk_tier2_predictions.csv`, and `tfidf_tier2_predictions.csv` identically when joined on `record_id`:
- **Reclassified vs. old AI consensus (`n = 40`):** **0** items changed binary label (`0` corrected errors; all **40 / 40** remain genuine BERTurk errors against human gold).
- **Human Review Status:** **Pending across all 40 rows** (`40 / 40` empty values in `label_binary_defensible`, `hostility_mode`, `targeted_hostility`, `auto_category_appropriate`, `alternative_category`, `explanation`, `reviewer_confidence`, `reviewer_notes`).
- **Fixed-Quota Sampling Warning:** These `40` examples were sampled using fixed category quotas (`12` `fn_missed_implicit_nonsarcastic`, `10` `fn_missed_sarcastic_toxicity`, `5` `fn_missed_explicit_toxicity`, `2` `fn_missed_mixed_implicit`, `11` `fp_hard_negative_lexical_or_topic_trigger`) from the `121` old-consensus errors and are **not** proportional to full-population error prevalence (`54/121` = `44.6%` implicit non-sarcastic FNs in full consensus errors vs. `30.0%` in the 40-item sample). Because the human qualitative review columns are still blank, no human-reviewed error conclusions are claimed here.
