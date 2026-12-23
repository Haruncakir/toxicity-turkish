# Phase 4 — Human Gold Dataset Integrity Audit

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Audited Dataset:** `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`  
**Machine-Readable Report:** [human_gold_integrity.json](../reports/human_gold/human_gold_integrity.json)  
**Audit Verdict:** **VERIFIED — ZERO INTEGRITY OR PROVENANCE DEFECTS**

> **Provenance & Scope Notice:** The underlying 300 Turkish utterances originate from `data/tier2/tier2_locked.parquet` (`construction_type: llm_drafted_synthetic_diagnostic_stress_test`). Independent dual human annotation (`annotator_1_completed.csv`, `annotator_2_completed.csv`) and 50-row adjudication validate the labels and supply missing human rationale spans, but do not transform the corpus into naturally sampled social-media text.

---

## 1. Record & Schema Integrity (Part A1)

| Check | Result | Verification |
|---|---|---|
| Row count | **300** | Matches locked benchmark (`300 / 300`) |
| Unique `record_id` values | **300** | `0` duplicates; exact set parity with `tier2_locked.parquet` |
| Columns present | **49** | `14` final fields + provenance flags + `14` A1/A2 pairs + `notes_a1`/`notes_a2` + `adjudicator_notes` |
| UTF-8 `text` equality | **300 / 300** | Exact character-for-character match with `tier2_locked.parquet`, `a1`, and `a2` |
| Missing annotation values | **0** | Zero blanks across all 14 final, `_a1`, and `_a2` fields |
| SHA-256 (`tier2_human_adjudicated.csv`) | `f8ebafe8...17a427` | Audited read-only without modification |
| SHA-256 (`tier2_locked.parquet`) | `ad8af14a...a681fb` | Locked Tier 2 benchmark unchanged |

---

## 2. Label Distributions & Cross-Field Consistency (Part A2)

All **7 cross-field consistency invariants** (`targeted_hostility=0 => none`, `1 => non-none`, `unclear => unclear`, `label_binary=0 => != 1`, clearly clean => `0/none`, `ambiguous => {0/none, unclear/unclear}` or `{1/unclear}`, `label_binary=1 => != 0`) passed across **300 / 300** rows:

- **`label_binary`:** `1` (toxic) = **195** (`65.00%`); `0` (clean) = **105** (`35.00%`).
- **`interpretation_category`:** `explicit_attack` = **93**, `implicit_attack` = **55**, `sarcastic_attack` = **47**, `easy_clean` = **47**, `hard_negative_clean` = **45**, `ambiguous` = **8**, `harmless_sarcasm` = **5**.
- **`targeted_hostility`:** `1` = **195**, `0` = **97**, `unclear` = **8**.
- **`target_type`:** `individual` = **168**, `none` = **97**, `social_group` = **27**, `unclear` = **8**.
- **Secondary Flags (`1` / `0`):** `is_implicit` = **102 / 198**; `is_sarcastic` = **55 / 245** (`47` `sarcastic_attack` + `2` `explicit_attack` toxic = `49`, plus `5` `harmless_sarcasm` + `1` `ambiguous` clean = `6`); `is_hard_negative` = **50 / 250**.
- **`annotator_confidence`:** `high` = **283**, `medium` = **9**, `low` = **8**.
- **Sensitivity Exclusion Population (`ambiguous` OR `low`):** Both sets coincide exactly on **8** records (retained $N = 292$: `195` toxic, `97` clean).

---

## 3. Rationale Span Integrity (Part A3)

- **Toxic items (`N = 195`):** **195 / 195** carry valid non-empty JSON character spans; **0** toxic items have empty rationales.
- **Clean items (`N = 105`):** **105 / 105** carry empty spans (`[]`); **0** clean items carry rationale spans.
- **Substring verification:** **247 / 247** total spans across the 195 toxic items satisfy $0 \le \text{start} < \text{end} \le \text{len}(\text{text})$ with verified non-empty Turkish substrings `text[start:end]`.

---

## 4. Adjudication Provenance Verification (Part A4)

Independent join against `data/annotation_review/annotator_1_completed.csv`, `data/annotation_review/annotator_2_completed.csv`, and `data/annotation_review/adjudication_v2/adjudication_worksheet.csv` verified:
- **Adjudicated records:** **50 / 300** (`was_adjudicated = True` matches recomputed disagreements 100%).
- **Disputed field decisions:** **208 / 208** resolved with valid non-empty `adjudicated_<field>` entries matching final gold values (`0` unresolved disagreements).
- **Agreed fields (`300 × 14 − 208 = 3,992`):** Carried forward from matching A1/A2 values with `0` provenance mismatches.
- **Shift vs. Previous AI Labels:** All `283` previously AI-consensus binary labels matched human consensus (`0` changes); all `17` previously AI-disputed items were resolved by humans (`7` toxic: `5 sarcastic_attack, 2 implicit_attack`; `10` clean: `8 ambiguous, 1 easy_clean, 1 harmless_sarcasm`), yielding `195` toxic / `105` clean overall.
