# Phase 0 — Final Research Paper Evidence Audit

**Project:** Explainable Turkish Implicit Toxicity Detection  
**Team:** Team 07 – TOXICITY (Ahmet Furkan Hazar [Research Lead], Ahmet Harun Çakır, Orhun Gökdemir, Burak Kurtaran)  
**Repository:** `<repository-root>`  
**Audit Date:** December 23, 2026  
**Audit Scope:** Strictly read-only evidence verification across root repository artifacts, Tier 1 experimental outputs, and external handoff materials under `external/`.  
**Status Legend:** `VERIFIED` · `PARTIALLY VERIFIED` · `NOT FOUND` · `INCONSISTENT` · `NOT APPLICABLE`

---

## 1. Executive Summary

This Phase 0 evidence audit evaluates what experimental evidence actually exists in `<repository-root>` (including `external/`) before drafting the 6–8 page IEEE Access final research paper.

### Headline Audit Verdict

1. **Tier 1 (Broad Binary Toxicity, $N = 84,866$) is `VERIFIED` and complete** for the classical TF-IDF + Logistic Regression baseline (`Macro-F1 = 0.9393`) and fine-tuned cased BERTurk (`Macro-F1 = 0.9654`, $\Delta = +0.0261$, 95% CI $[+0.0207, +0.0317]$).
2. **Tier 2 Data Preparation & CPU TF-IDF Baseline Evaluation are `VERIFIED` inside `external/gpu_handoff_upload/`:** A 300-item benchmark (`tier2_locked.parquet`) has been locked with SHA-256 checksums, and the frozen TF-IDF baseline has been evaluated on it (`consensus_overall` Macro-F1 = **0.5046**; `implicit_vs_hard_negative` Macro-F1 = **0.2903**, capturing only 9/93 = 9.68% of implicit toxic posts).
3. **CRITICAL FINDING — GPU Handoff Results Were NOT Returned (`NOT FOUND`):** Although `external/` was expected to contain extracted outputs from `gpu_handoff_results.tar.gz`, inspection shows `external/gpu_handoff_upload/` is the **outbound upload bundle** (code + Tier 2 data + CPU TF-IDF Tier 2 results), **not** the executed GPU result archive. There are **zero** BERTurk Tier 2 predictions, **zero** XAI attribution/faithfulness outputs (Partition SHAP, Integrated Gradients, Input × Gradient), and **zero** architecture ablation results (`bert-base-turkish-uncased`, `distilbert-base-turkish-cased`) anywhere in the workspace.
4. **CRITICAL PROVENANCE & DESIGN FINDING ON TIER 2:** According to `external/gpu_handoff_upload/data/tier2/tier2_manifest.json`, the 300 Tier 2 items and dual-perspective annotations are an **AI-assisted synthetic diagnostic stress-test** (`"construction_type": "llm_drafted_synthetic_diagnostic_stress_test"`), **not** double-blind human annotations of real social media posts. Moreover, **`"human_rationale_spans_available": false`**: there are **no** token-level or character-level human rationale span offsets in the Tier 2 dataset. Consequently, the original research question's **plausibility gate** (SHAP token overlap against human-annotated attack spans) cannot be answered with the current Tier 2 artifact unless human span annotations are added.
5. **CRITICAL CODE BUG FOUND IN XAI PIPELINE (BEFORE GPU RUN):** Read-only testing of `external/gpu_handoff_upload/src/toxicity_detection/explainability/shap_explainer.py` against the local BERTurk tokenizer reveals that `shap.maskers.Text` strips WordPiece `##` prefixes prior to `merge_wordpiece_attributions()`. As a result, Partition SHAP computes attributions over **unmerged subword fragments** (e.g., 16 tokens instead of 10 words), whereas `gradient_explainer.py` (IG and Input × Gradient) merges `##` tokens into **whole Turkish words**. Passing SHAP's fragmented `words` into `faithfulness.py` injects artificial spaces inside Turkish words and creates a token-granularity confound between SHAP and IG/IxG.

**Bottom Line:** The final paper **cannot** be written yet. Both the GPU execution stage (`run_tier2_berturk.py`, `run_tier2_xai.py` after fixing the subword-merge bug, and `run_ablations.py`) and explicit team decisions on Tier 2 synthetic provenance and missing human rationale spans are required before drafting.

---

## 2. Repository and Artifact Inventory

### 2.1 Root Workspace Artifacts (Committed at `73b0399`, branch `main`)

| Artifact / Directory | Purpose | Status | Notes |
| :--- | :--- | :---: | :--- |
| `README.md`, `pyproject.toml`, `uv.lock` | Project metadata, locked Python 3.11 + CUDA 12.4 env | `VERIFIED` | `uv.lock` pins newer `transformers==5.22.2` / `sklearn==1.9.1` than cited in mid-project docs (`4.49.0` / `1.6.1`). |
| `Team07_Proposal.pdf`, `docs/mid_project_report.md`, `Team07_MidProject.{pdf,pptx}` | Proposal & mid-project deliverables | `VERIFIED` | Minor internal inconsistencies identified in Section 11. |
| `data/processed/{train,val,test,all}.parquet`, `manifest.json`, `*.sha256` | Frozen Tier 1 partitions ($N=84,866$) | `VERIFIED` | Physical and semantic SHA-256 hashes match disk files. |
| `data/interim/quarantine_conflicts.parquet` | Quarantined label conflicts | `VERIFIED` | 4 physical rows across 2 unique canonical keys. |
| `models/baselines/selected_baseline/pipeline.joblib` | Frozen TF-IDF Word+Char LogReg ($C=10.0$) | `VERIFIED` | Refit on 76,381 train+val samples (`class_weight=None`). |
| `models/berturk/selected_model/model.safetensors` | Frozen `dbmdz/bert-base-turkish-cased` | `VERIFIED` | Revision `b6e1de16c983e0f2c70664591ea3f22810072608`, 442.5 MB, Epoch 4 refit. |
| `reports/baseline/*`, `reports/berturk/*` | Tier 1 metrics, bootstrap, validation error CSVs | `VERIFIED` | Discrepancy in `berturk_report.md` example text noted in Section 8. |
| `tests/` (5 files, 34 tests) | Automated Tier 1 & env test suite | `VERIFIED` | All 34 existing root tests pass (`uv run pytest -v`). |
| `.agents/skills/karpathy-guidelines/SKILL.md` | Requested agent skill | `NOT FOUND` | Directory `.agents/` does not exist in workspace. |

### 2.2 External Handoff Directory (`external/`)

| Path under `external/` | Purpose | Status | Notes |
| :--- | :--- | :---: | :--- |
| `external/GPU_HANDOFF_INSTRUCTIONS.md` | Turkish RTX 4070 execution guide | `VERIFIED` | Identical to `external/gpu_handoff_upload/docs/GPU_HANDOFF_INSTRUCTIONS.md`. |
| `external/Spotlight_Team07_Gökdemir.pdf` | Team spotlight on HateBRXplain (COLING 2025) | `VERIFIED` | Establishes faithfulness, length-matching, and span-agreement criteria. |
| `external/gpu_handoff_upload/data/tier2/*` | Tier 2 raw CSV, locked CSV/Parquet, manifest, hashes | `VERIFIED` | Generated `2026-12-23T09:11:21Z` on teammate machine (`<teammate-host-path>`). Source `shap.numbers` absent. |
| `external/gpu_handoff_upload/reports/tier2/tier2_data_audit.json` | Tier 2 audit JSON | `VERIFIED` | Matches `tier2_manifest.json`. |
| `external/gpu_handoff_upload/reports/tier2/tfidf_tier2_{metrics.json,predictions.csv}` | CPU evaluation of frozen TF-IDF on Tier 2 | `VERIFIED` | Evaluated `2026-12-23T09:17:24Z`; all 300 rows and metrics verified. |
| `external/gpu_handoff_upload/{scripts,src,tests}/*` | Unmerged Tier 2, XAI, ablation code & scripts | `PARTIALLY VERIFIED` | Code exists in `external/gpu_handoff_upload/` only (not merged into root); XAI has a subword-merge bug (Section 6.2). |
| `gpu_handoff_results.tar.gz` & `reports/gpu_handoff_manifest.json` | Returned GPU archive & manifest | `NOT FOUND` | Not present in `external/`, repo root, or `~/Downloads`. |
| `reports/tier2/berturk_tier2_*`, `tier2_paired_bootstrap.json` | Tier 2 BERTurk evaluation & bootstrap | `NOT FOUND` | `run_tier2_berturk.py` was not executed or not returned. |
| `reports/tier2/xai/*` | Partition SHAP, IG, IxG, faithfulness outputs | `NOT FOUND` | `run_tier2_xai.py` was not executed or not returned. |
| `reports/ablations/*` | `berturk_uncased` & `distilberturk_cased` outputs | `NOT FOUND` | `run_ablations.py` was not executed or not returned. |

---

## 3. Tier 1 Evidence

### 3.1 Corpus Accounting & Cryptographic Verification (`VERIFIED`)

Verified directly against `data/processed/manifest.json`, `data/processed/*.parquet`, `data/interim/quarantine_conflicts.parquet`, and SHA-256 lockfiles:

- **Raw Sources:** `Overfit-GM/turkish-toxic-language` (77,800 rows; SHA-256 `436aa925...`; Apache-2.0) + Kaggle `smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi` (9,999 rows; SHA-256 `b713c8ef...`; ODbL) = **87,799 raw rows**.
- **Filtering & Deduplication (Policy 4/5: NFC + collapsed whitespace + Turkish lowercasing `İ`→`i`, `I`→`ı`):**
  - `-501` pure scam/fraud records (`Dolandırıcılık = 1.0`, zero overlap, zero other flags).
  - `-111` Overfit-GM internal duplicates; `-71` Kaggle non-scam internal duplicates.
  - `-2,248` cross-dataset overlaps dropped from Kaggle (retained with Overfit-GM provenance).
  - `-2` conflicting canonical keys quarantined (**4 physical rows** in `quarantine_conflicts.parquet`: 2 Kaggle internal tie rows + 2 cross-dataset `fırlama` rows). Note: `docs/data/research_design_decisions.md` line 22 erroneously says "3 physical rows" while line 213 and `manifest.json` accurately record **4 physical rows**.
- **Retained Tier 1 Corpus:** **84,866** unique records (**41,376 clean / 48.75%**, **43,490 toxic / 51.25%**).
  - `native_twitter` (`told` 39,461 + `kaggle_tweets` 7,178 + `bully` 2,524): **49,163** (57.93%)
  - `jigsaw` (machine-translated Jigsaw English Wikipedia comments): **35,603** (41.95% of Tier 1; 45.79% of raw Overfit-GM)
  - `other_sources` (`troff` 94 + `offenseval` 6): **100** (0.12%)
- **Stratified Split (Seed 42):**
  - Train: **63,650** (31,032 clean / 32,618 toxic)
  - Validation: **12,731** (6,207 clean / 6,524 toxic)
  - Frozen Test: **8,485** (4,137 clean / 4,348 toxic) — Physical SHA-256 `1c5408bad5928752b39ee6471604954c4f93017ad5fe57b870c1cd49e0b479bd` (`VERIFIED`), Semantic Membership SHA-256 `7bd973c2e3bc33d5cc5f3010e631ea57fd62969e6a253c31d23a1d43de880174` (`VERIFIED`).

### 3.2 Tier 1 Model Results (`VERIFIED` for TF-IDF & Cased BERTurk; `NOT FOUND` for Ablations)

Recomputed directly from `reports/berturk/test_predictions.csv` ($N=8,485$) and checked against `reports/baseline/test_results.json`, `reports/berturk/test_results.json`, `reports/berturk/source_slice_metrics.json`, and `reports/berturk/paired_bootstrap.json`:

| Model | Val Macro-F1 | Test Macro-F1 | Test Acc | Toxic Recall | AP (`pr_auc`)* | ROC-AUC | Test CM `[[TN,FP],[FN,TP]]` | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF Word+Char + LogReg ($C=10.0$)** | 0.9387 | 0.9393 | 0.9393 | 0.9271 | 0.9862 | 0.9851 | `[[3939, 198], [317, 4031]]` | `VERIFIED` |
| **BERTurk Cased (`dbmdz/bert-base-turkish-cased`)** | 0.9660 | **0.9654** | **0.9655** | **0.9809** | 0.9854 | **0.9906** | `[[3927, 210], [83, 4265]]` | `VERIFIED` |
| **BERTurk Uncased (`dbmdz/bert-base-turkish-uncased`)** | — | — | — | — | — | — | — | `NOT FOUND` |
| **DistilBERTurk Cased (`dbmdz/distilbert-base-turkish-cased`)** | — | — | — | — | — | — | — | `NOT FOUND` |

\*Note: `metrics.py` computes `sklearn.metrics.average_precision_score`, which is **Average Precision (AP)**, even though the JSON key is named `"pr_auc"`. Recomputing AP/ROC-AUC from `test_predictions.csv` yields `0.9856`/`0.9850` for TF-IDF because saved CSV probabilities were rounded to 4 decimal places.

- **Tier 1 Source Slices:**
  - `native_twitter` ($N=4,916$): TF-IDF **0.9373** $\to$ BERTurk **0.9620** ($\Delta = +0.0247$, 95% CI $[+0.0175, +0.0320]$).
  - `jigsaw` ($N=3,560$): TF-IDF **0.9397** $\to$ BERTurk **0.9688** ($\Delta = +0.0291$, 95% CI $[+0.0206, +0.0380]$).
  - `other_sources` ($N=9$): Both **1.0000** (statistically meaningless due to $N=9$).
- **Overall Tier 1 Paired Bootstrap ($B=10,000$, seed 42):** $\Delta = +0.0261$, 95% CI $[+0.0207, +0.0317]$; zero replicates $\le 0$; one-sided Laplace-corrected $p = 1/10,001 \approx 0.00010$. (Report `berturk_report.md` overstates this as `p < 0.000001`; `paired_bootstrap.json` records `0.0`).
- **Scope Boundary:** Tier 1 evaluates in-domain broad toxicity interpolation, not cross-domain generalization or implicit/sarcastic attacks.

---

## 4. Tier 2 Dataset and Annotation Audit

All checks below were independently verified on `external/gpu_handoff_upload/data/tier2/tier2_locked.parquet` and `tier2_manifest.json` (`VERIFIED`).

### 4.1 Schema, Size, Checksums & Overlap Check

- **Record Count & Length:** **300** unique texts (`unique_texts = 300`, `record_id` prefix `syn2_*`), word counts min **5**, median **8.0**, mean **7.7**, max **14**. Zero truncation risk at BERTurk `max_length = 128`.
- **Checksums (`VERIFIED`):**
  - Physical `tier2_locked.parquet` SHA-256: `ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb`
  - Semantic membership SHA-256 (`record_id`, `label_consensus`, `text`): `d8c082c6cbaafa872210cf562e732338046c6acd863ed5490d88dab8665a63a0`
- **Leakage Check vs. Tier 1 (`VERIFIED`):** Exact canonical text overlap (`canonicalize_text`) and `record_id` overlap between the 300 Tier 2 texts and all 84,866 Tier 1 records (`data/processed/all.parquet`) is **0**.
- **Partitioning (`PARTIALLY VERIFIED`):** Tier 2 is locked as a single 300-item held-out evaluation benchmark (`tier2_locked.parquet`). There is no separate Tier 2 train/dev/test split (appropriate since Tier 2 is zero-shot diagnostic evaluation of Tier 1-trained models, though 17 items have binary disagreement and are excluded from `consensus_overall`).

### 4.2 Critical Provenance & Rationale Span Audit

Two major disclosures in `tier2_manifest.json` (`provenance` block, lines 4–9) fundamentally constrain what the paper can claim:

1. **AI-Drafted Synthetic Stress-Test Provenance:**  
   `construction_type: "llm_drafted_synthetic_diagnostic_stress_test"` — *"The 300 Tier 2 diagnostic items and dual-perspective annotations were drafted with AI assistance under course time constraints as a controlled synthetic stress-test for implicit attacks, sarcasm, and hard negatives."*  
   - **Audit Implication:** These are **not** natural Turkish tweets sampled from social media, and `annotator_01_*` / `annotator_02_*` cannot be described in the paper as "independent double-blind human annotators" without explicit qualification/re-annotation by humans.
2. **Absence of Token/Character Human Rationale Spans:**  
   `human_rationale_spans_available: false` — *"Token-level human rationale span offsets are not included in shap.numbers."*  
   - While 75 records carry a binary `span_disagreement == 1` flag (39 `explicit_toxic`, 35 `implicit_toxic`, 1 `mixed_implicit_toxic`) and 36 `is_ambiguous == 1` rows contain free-text interpretation strings (`annotator_01_interpretation`, `annotator_02_interpretation`), **zero character or token rationale span indices exist anywhere in `tier2_annotations_raw.csv` or `tier2_locked.parquet`**.

### 4.3 Category Breakdown & Inter-Perspective Agreement (`VERIFIED`)

| Slice / Stratum | Count | Definition in `tier2.py` |
| :--- | :---: | :--- |
| **Total Records** | **300** | All unique `syn2_*` records |
| `unanimous_consensus` | **283** | `annotator_01_label_binary == annotator_02_label_binary` (188 toxic, 95 clean) |
| `ambiguous_disagreement` | **17** | Binary label disagreement (`label_consensus = -1`) |
| `implicit_toxic` (primary slice) | **93** | Consensus toxic & both `implicit == 1` |
| `explicit_toxic` (primary slice) | **93** | Consensus toxic & both `implicit == 0` |
| `mixed_implicit_toxic` (primary slice) | **2** | Consensus toxic & `implicit` disagrees (0 vs 1) |
| `hard_negative_clean` (primary slice) | **55** | Consensus clean & both `hard_negative == 1` |
| `easy_clean` (primary slice) | **40** | Consensus clean & both `hard_negative == 0` |
| `slice_sarcasm_toxic` *(non-exclusive)* | **36** | Consensus toxic & both `sarcasm == 1` (**33** in `implicit_toxic`, **3** in `explicit_toxic`) |
| Clean Sarcasm *(inside `hard_negative_clean`)* | **4** | Consensus clean & both `sarcasm == 1` (e.g., self-deprecating weather/coffee irony) |
| `contrast_implicit_vs_hard_negative` | **148** | 93 `implicit_toxic` + 55 `hard_negative_clean` |
| `contrast_sarcasm_vs_hard_negative` | **91** | 36 `sarcasm_toxic` + 55 `hard_negative_clean` |
| `contrast_explicit_vs_easy_clean` | **133** | 93 `explicit_toxic` + 40 `easy_clean` |

Independently recomputed Cohen's $\kappa$ across all $N=300$ records (`tier2_manifest.json` matches to 4 decimal places):
- `label_binary`: **94.33%** agreement, $\kappa = \mathbf{0.8747}$ (`a1=200, a2=193, both=188`)
- `implicit`: **93.67%** agreement, $\kappa = \mathbf{0.8594}$
- `sarcasm`: **97.00%** agreement, $\kappa = \mathbf{0.8963}$
- `hard_negative`: **94.33%** agreement, $\kappa = \mathbf{0.8303}$
- Fine-grained flags: `profanity` $\kappa=0.9090$, `insult` $\kappa=1.0000$, `racist` $\kappa=0.9778$, `sexist` $\kappa=0.8929$, `adult_harassment` $\kappa=0.9464$.

*(Methodological note: Cohen's $\kappa$ on AI-drafted dual perspectives reflects synthetic drafting consistency, not human inter-annotator reliability. Moreover, 19 items with `is_ambiguous=1` disagree on subtype/secondary flags while agreeing on `label_binary`.)*

---

## 5. Tier 2 Model Evaluation

### 5.1 TF-IDF + Logistic Regression Baseline (`VERIFIED`)

Independently recomputed from `external/gpu_handoff_upload/reports/tier2/tfidf_tier2_predictions.csv` and matched to `tfidf_tier2_metrics.json`:

| Contrast / Slice | Support ($N$) | Macro-F1 [95% CI] | Accuracy | Clean Recall | Toxic Recall | AP (`pr_auc`) | ROC-AUC | CM `[[TN,FP],[FN,TP]]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`consensus_overall`** | 283 | **0.5046** `[0.4468, 0.5640]` | 0.5053 | 0.8105 | 0.3511 | 0.7961 | 0.6889 | `[[77, 18], [122, 66]]` |
| **`implicit_vs_hard_negative`** | 148 | **0.2903** `[0.2237, 0.3586]` | 0.3176 | 0.6909 | **0.0968** | 0.5426 | 0.4063 | `[[38, 17], [84, 9]]` |
| **`sarcasm_vs_hard_negative`** | 91 | **0.4106** `[0.3167, 0.5075]` | 0.4835 | 0.6909 | **0.1667** | 0.3756 | 0.4485 | `[[38, 17], [30, 6]]` |
| **`explicit_vs_easy_clean`** | 133 | **0.7166** `[0.6369, 0.7912]` | 0.7218 | 0.9750 | 0.6129 | 0.9722 | 0.9403 | `[[39, 1], [36, 57]]` |

Single-class diagnostic slices (`tfidf_tier2_metrics.json`):
- `implicit_toxic` ($N=93$): **9/93** detected (**9.68%** recall; mean $P(\text{toxic}) = 0.1957$).
- `sarcasm_toxic` ($N=36$): **6/36** detected (**16.67%** recall; mean $P(\text{toxic}) = 0.2636$).
- `explicit_toxic` ($N=93$): **57/93** detected (**61.29%** recall; mean $P(\text{toxic}) = 0.6327$).
- `hard_negative_clean` ($N=55$): **38/55** correct (**69.09%** specificity; **17/55 = 30.91% false positive rate**).
- `easy_clean` ($N=40$): **39/40** correct (**97.50%** specificity; 1 FP).
- `ambiguous_slice` ($N=17$): 3/17 (17.65%) predicted toxic.

**Verified Insight:** The Tier 1 TF-IDF baseline collapses from **0.9393** Macro-F1 on Tier 1 to **0.5046** overall and **0.2903** on `implicit_vs_hard_negative`, demonstrating empirically that high Tier 1 scores reflect overt lexical cues rather than implicit attack comprehension.

### 5.2 BERTurk Cased on Tier 2 & Paired Bootstrap (`NOT FOUND`)

- Files `berturk_tier2_predictions.csv`, `berturk_tier2_metrics.json`, and `tier2_paired_bootstrap.json` do **not** exist in `external/` or `reports/`.
- **Implication:** The primary performance comparison ($\Delta = F1_{\text{BERTurk}} - F1_{\text{TF-IDF}}$ on Tier 2) cannot yet be reported.

---

## 6. Explainability and Faithfulness Evaluation

### 6.1 Execution Status (`NOT FOUND`)

- `partition_shap_attributions.jsonl`, `input_x_gradient_attributions.jsonl`, `integrated_gradients_attributions.jsonl`, `faithfulness_summary.json`, and `xai_runtime_metadata.json` are all **`NOT FOUND`**.
- Neither SHAP plausibility nor SHAP faithfulness has been measured on Tier 2 yet.

### 6.2 Methodological & Implementation Audit of XAI Code (`external/gpu_handoff_upload/src/toxicity_detection/explainability/`)

1. **Plausibility vs. Faithfulness Distinction (`INCONSISTENT` with Proposal Gate):**
   - The original research question asks whether *"token-level SHAP explanations identify human-annotated attack cues"* (plausibility against human spans).
   - Because `human_rationale_spans_available` is `False`, `run_tier2_xai.py` **only** implements ERASER-style **faithfulness** (`Comprehensiveness` and `Sufficiency` vs. a 20-trial random baseline). It contains **no** plausibility computation (Token-F1, IoU F1, or Token-AUPRC against human spans).
   - **Important:** Following HateBRXplain (Salles et al., COLING 2025) and Team 07's spotlight (`Spotlight_Team07_Gökdemir.pdf`), faithfulness and plausibility measure distinct properties; high faithfulness cannot substitute for missing human-rationale plausibility.
2. **CRITICAL BUG — Subword vs. Word Granularity Confound in `shap_explainer.py` (`INCONSISTENT`):**
   - Verified directly on Tier 2 records using the repo's BERTurk tokenizer: `shap.maskers.Text(tokenizer, ...)` outputs WordPiece tokens with `##` **stripped** (e.g., `['', 'Çok ', 'özgün', 'sün', ', ', ...]`).
   - Consequently, `merge_wordpiece_attributions()` in `shap_explainer.py` fails to merge subwords, returning **16 subword fragments** for `syn2_004c0329b516ab14`, whereas `gradient_explainer.py` (IG & Input × Gradient) receives raw `##`-prefixed tokens from `tokenizer.convert_ids_to_tokens()` and merges them into **10 whole words**.
   - Impact on `faithfulness.py`:
     - `base_texts = [" ".join(item["words"]) ...]` inserts spaces inside Turkish agglutinative words for SHAP (e.g., `"özgün sün"`, `"kopya ladığı n"`), distorting `orig_toxic_probs`.
     - Fixed `k in (1, 2, 3)` and fractional `k in (0.1, 0.2, 0.3)` mask **subwords** for SHAP (and for `random_baseline`, which uses `reference_attributions=shap_attrs`) versus **whole words** for IG and Input × Gradient! That directly violates the equal-length comparison lesson from `Spotlight_Team07_Gökdemir.pdf`.
3. **Baseline Reference Difference:** IG uses `[PAD]` token embeddings as its counterfactual baseline (`gradient_explainer.py`), while Partition SHAP and ERASER perturbation masking use `[MASK]` (`shap_explainer.py`, `faithfulness.py`). This is valid if explicitly documented.
4. **Directional Polarity:** `faithfulness.py` (`_select_top_k_indices`) selects top positive scores when `pred_label == 1` and most negative scores when `pred_label == 0`, which aligns cleanly with signed attributions for $P(\text{toxic}|x)$ across SHAP, IG, and IxG.

---

## 7. Architecture Ablations (`NOT FOUND`)

- Planned in `external/gpu_handoff_upload/src/toxicity_detection/models/ablations.py` and `scripts/run_ablations.py`:
  1. `berturk_uncased` (`dbmdz/bert-base-turkish-uncased`, `do_lower_case=True`) — isolates Turkish casing (`İ/i`, `I/ı`, ALL-CAPS).
  2. `distilberturk_cased` (`dbmdz/distilbert-base-turkish-cased`, `do_lower_case=False`) — isolates encoder depth (6 vs. 12 layers).
- **Execution Status:** **Zero** ablation models, logs, Tier 1 predictions, or Tier 2 predictions exist (`NOT FOUND`).
- **Code Audit Note:** `train_and_refit_ablation()` in `ablations.py` faithfully mirrors the primary BERTurk protocol (`max_length=128`, `batch_size=32`, `lr=2e-5`, `max_epochs=4`, `patience=2`, `seed=42`, Stage 1 validation selection + Stage 2 train+val refit), and excludes `layer_norm.weight` for DistilBERT. However, `bert_uncased` relies on Hugging Face `AutoTokenizer(..., do_lower_case=True)`, whose exact `İ`→`i`/`I`→`ı` mapping vs. standard Unicode lowercasing + accent stripping should be verified when loaded.

---

## 8. Final-System Error Analysis

- **What Currently Exists (`PARTIALLY VERIFIED` for Tier 1; `NOT FOUND` for Tier 2 Final System):**
  - `reports/baseline/validation_errors_30.csv`: 30 Tier 1 baseline validation errors (15 FP, 15 FN); CSV `review_category` is `pending_review`, though grouped analytically into 10 categories in `docs/mid_project_report.md` (Field 9).
  - `reports/berturk/validation_errors.csv`: 30 Tier 1 validation comparison rows (10 `berturk_corrected_tfidf`, 10 `berturk_introduced_error`, 10 `shared_error`); CSV `review_category` is `pending_review`.
  - **INCONSISTENCY FOUND:** `reports/berturk/berturk_report.md` (lines 202–204) quotes `"Sonra niye cinnet geçirdin diyorlar"` (`p = 0.8814`) as an example from `reports/berturk/validation_errors.csv`, **but that text does not exist anywhere in `reports/berturk/validation_errors.csv`**.
  - **Final-System Tier 2 Error Analysis (`NOT FOUND`):** `tfidf_tier2_predictions.csv` has 140 consensus errors on Tier 2 (122 FN, 18 FP), but BERTurk Tier 2 predictions (`berturk_tier2_predictions.csv`, which automatically labels `berturk_error_type` and `model_interaction`) have not been generated yet.
- **Assignment Readiness:** Cannot satisfy the final-paper requirement of $\ge 30$ categorized errors from the **final system** compared against baseline failure modes until `run_tier2_berturk.py` runs and the resulting errors are audited/categorized.

---

## 9. Statistical Validity and Reproducibility

| Check | Status | Audit Findings |
| :--- | :---: | :--- |
| **Pinned Seeds & Protocols** | `VERIFIED` | `RANDOM_SEED = 42`, `MEANINGFUL_DIFFERENCE_DELTA = 0.020`, `n_bootstraps = 10,000` consistently coded in `config.py`, `bootstrap.py`, and `tier2_eval.py`. |
| **Bootstrap p-value Formula** | `INCONSISTENT` | `bootstrap.py` outputs unadjusted two-sided `"p_value": 0.0`; `berturk_report.md` claims `< 0.000001`; `mid_project_report.md` and `tier2_eval.py` correctly use Laplace add-one `(k+1)/(B+1)` (`0.00010` for $B=10,000$). Use Laplace add-one consistently. |
| **Dependency Lockfile vs. Docs** | `INCONSISTENT` | Installed `.venv` / `uv.lock` has `torch 2.6.0+cu124`, `transformers 5.22.2`, `scikit-learn 1.9.1`, `shap 0.51.0`, `pandas 3.1.1`, `numpy 2.4.6`; docs cite `transformers 4.49.0`, `scikit-learn 1.6.1`. Also `numbers-parser` is not in `pyproject.toml` / `.venv`. |
| **Code Integration Status** | `INCONSISTENT` | All Tier 2 / XAI / Ablation modules reside inside `external/gpu_handoff_upload/` and have **not** been integrated into root `src/`, `scripts/`, or `tests/`. `ruff check` on `external/gpu_handoff_upload/` reports 13 `I001` unsorted-import issues. |
| **Automated Test Suite** | `PARTIALLY VERIFIED` | Root `tests/` passes 34/34 tests (`ruff check` clean on core modules); 3 new test files in `external/gpu_handoff_upload/tests/` are not yet integrated or run. |
| **Local GPU Readiness** | `VERIFIED` | Host machine has `NVIDIA GeForce RTX 4070 Laptop GPU` (`7.62 GB` VRAM, CUDA available) plus both `data/processed/*.parquet` and `models/berturk/selected_model/model.safetensors` on disk. |
| **Dataset Release Hygiene** | `VERIFIED` | `.gitignore` excludes `data/raw/`, `data/interim/`, `*.parquet`, `*.safetensors`, `*.joblib`. `download_raw_data.py` exists in `external/` for raw Tier 1 acquisition. |

---

## 10. Literature and Citation Audit

| Citation in Repository / Proposal | Where Cited | Completeness & Verification Status | Notes for IEEE Access Paper |
| :--- | :--- | :---: | :--- |
| **Salles, Vargas & Benevenuto (2025)** — *HateBRXplain: A Benchmark Dataset with Human-Annotated Rationales for Explainable Hate Speech Detection in Brazilian Portuguese* (COLING 2025, `aclanthology.org/2025.coling-main.446`) | `external/Spotlight_Team07_Gökdemir.pdf` | `PARTIALLY VERIFIED` | Authors, title, venue, and ACL Anthology URL verified in Spotlight PDF; retrieve exact COLING 2025 page numbers/BibTeX before submission. |
| **Schweter (2020)** — *BERTurk - BERT models for Turkish* (Zenodo, `DOI: 10.5281/zenodo.3770924`) | `docs/mid_project_report.md` | `VERIFIED` | Exact Zenodo DOI verified. |
| **Çöltekin (2020)** — *A Corpus of Turkish Offensive Language on Social Media* (LREC 2020) | `docs/mid_project_report.md` | `PARTIALLY VERIFIED` | Verify exact LREC 2020 proceedings pages / URL (`aclanthology.org/2020.lrec-1.758` etc. — do not assume without checking). |
| **Lundberg & Lee (2017)** — *A Unified Approach to Interpreting Model Predictions* (NeurIPS 2017) | `docs/mid_project_report.md` | `PARTIALLY VERIFIED` | Add full NeurIPS 2017 proceedings bibliographic details. |
| **Sundararajan, Taly & Yan (2017)** — *Axiomatic Attribution for Deep Networks* (ICML 2017) | `gradient_explainer.py` (code comment) | `PARTIALLY VERIFIED` | Cited only as `(Sundararajan et al., 2017)` in code; add full ICML 2017 citation. |
| **DeYoung et al. (2020)** — *ERASER: A Benchmark to Evaluate Rationalized NLP Models* (ACL 2020) | Implicit (`faithfulness.py`: "ERASER-style") | `NOT FOUND` | Method used in code (`Comprehensiveness`, `Sufficiency`), missing from bibliography; verify & cite. |
| **Mahmud, Ptaszynski & Masui (2024)** — *Leveraging Explainable AI and Sarcasm Features for Improved Cyberbullying Detection in Multilingual Settings* (`DOI: 10.1109/DPSH60098.2024.10774626`) | `Team07_Proposal.pdf`, `mid_project_report.md` | `PARTIALLY VERIFIED` | `mid_project_report.md` writes `IEEE Access / DPSH` ambiguously despite conference-style DOI (`DPSH60098.2024`); verify exact venue via DOI. |
| **Bilgin & Bekar (2025)** — *Turkish Cyberbullying Detection with Fine-Tuned Pre-Trained Language Models* | `Team07_Proposal.pdf`, `mid_project_report.md` | `PARTIALLY VERIFIED` | Missing venue, volume/pages, DOI/URL, and dataset verification (`3,388 tweets`). |
| **Gökdeniz & Canbay (2025)** — *Detection of Cyberbullying from Turkish Texts with Artificial Intelligence and Natural Language Processing* | `Team07_Proposal.pdf`, `mid_project_report.md` | `PARTIALLY VERIFIED` | Missing venue, volume/pages, and DOI/URL. |
| **Dataset Citations:** `Overfit-GM/turkish-toxic-language` (Apache-2.0) & `smailsariteke` Kaggle 6-Class Tweets (ODbL) | `dataset_inventory.md`, `overfit_gm/README.md` | `VERIFIED` / `INCONSISTENT` | `mid_project_report.md` wrongly wrote "MIT equivalent" and "CC0 Public Domain"; correct to **Apache-2.0** and **ODbL** per `dataset_inventory.json`. |

---

## 11. Missing Information and Unresolved Problems

### Blocking Missing Experiments (All Scripts Prepared in `external/gpu_handoff_upload/`, Zero Outputs Returned)
1. **Tier 2 BERTurk Cased Evaluation & Paired Bootstrap** (`run_tier2_berturk.py` $\to$ `berturk_tier2_*`, `tier2_paired_bootstrap.json`).
2. **Tier 2 XAI & Faithfulness Evaluation** (`run_tier2_xai.py` $\to$ Partition SHAP, IG, Input × Gradient JSONLs + `faithfulness_summary.json`).
3. **Architecture Ablations** (`run_ablations.py` $\to$ `berturk_uncased` and `distilberturk_cased` on both Tier 1 and Tier 2).
4. **Tier 2 Final-System Categorized Error Analysis** ($\ge 30$ errors comparing BERTurk vs. TF-IDF on Tier 2).

### Critical Methodological & Data Gaps Requiring Human Decisions
5. **XAI Subword-Merge Bug (`shap_explainer.py`):** Must fix `compute_partition_shap()` (or wrap word-level masking / offset-based subword-to-word aggregation) so Partition SHAP, IG, Input × Gradient, and Random Baseline all perturb and evaluate **identical surface-word units** before running `run_tier2_xai.py`.
6. **Missing Human Rationale Spans (`human_rationale_spans_available: false`):** Either:
   - *(Option A)* Perform lightweight double-blind human span annotation (and label verification) on a Tier 2 subset (e.g., the 129 implicit/sarcasm toxic or 148 implicit-vs-hard-negative subset) so the proposal's **plausibility gate** can be tested directly alongside faithfulness; **or**
   - *(Option B)* Formally record a negative/inconclusive explainability-plausibility gap in the paper and explicitly scope XAI evaluation to model-intrinsic faithfulness (recognizing this leaves the second half of the original research question unanswered).
7. **Tier 2 Synthetic Provenance Disclosure:** `tier2_manifest.json` explicitly marks Tier 2 as AI-drafted (`llm_drafted_synthetic_diagnostic_stress_test`). Team must decide whether to validate/adjudicate labels with human team members or frame Tier 2 strictly as an AI-drafted diagnostic stress-test (noting external-validity limits).
8. **Code Integration & Cleanups:** Merge `external/gpu_handoff_upload/` into root, fix `docs/mid_project_report.md` factual discrepancies (`balanced class weights` $\to$ `None`; `16` quarantined keys $\to$ `2` keys / `4` rows; `CC0`/`MIT` $\to$ `ODbL`/`Apache-2.0`; `49,158`/`35,608` $\to$ `49,163`/`35,603`), remove unverified `"cinnet"` example from `berturk_report.md`, and verify incomplete bibliographic entries.

---

## 12. Evidence-Backed Results Table

*Only numbers directly verified from machine-readable files on disk are populated below.*

| Tier & Split | Model | Macro-F1 (95% CI) | Acc | Toxic Recall | AP (`pr_auc`) | ROC-AUC | Source Artifact | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :---: |
| **Tier 1** Test ($N=8,485$) | TF-IDF + LogReg ($C=10$) | 0.9393 | 0.9393 | 0.9271 | 0.9862 | 0.9851 | `reports/baseline/test_results.json` | `VERIFIED` |
| **Tier 1** Test ($N=8,485$) | **BERTurk Cased** | **0.9654** | **0.9655** | **0.9809** | 0.9854 | **0.9906** | `reports/berturk/test_results.json` | `VERIFIED` |
| **Tier 1** Test ($N=8,485$) | $\Delta$ (BERTurk $-$ TF-IDF) | **+0.0261** `[+0.0207, +0.0317]` | +0.0262 | +0.0538 | -0.0008 | +0.0055 | `reports/berturk/paired_bootstrap.json` | `VERIFIED` |
| **Tier 1** Twitter ($N=4,916$) | TF-IDF / BERTurk Cased | 0.9373 / **0.9620** ($\Delta=+0.0247$) | 0.9382 / 0.9628 | 0.9391 / 0.9826 | 0.9867 / 0.9856 | 0.9828 / 0.9887 | `reports/berturk/source_slice_metrics.json` | `VERIFIED` |
| **Tier 1** Jigsaw ($N=3,560$) | TF-IDF / BERTurk Cased | 0.9397 / **0.9688** ($\Delta=+0.0291$) | 0.9407 / 0.9691 | 0.9062 / 0.9780 | 0.9865 / 0.9853 | 0.9881 / 0.9926 | `reports/berturk/source_slice_metrics.json` | `VERIFIED` |
| **Tier 1** Test ($N=8,485$) | BERTurk Uncased | — | — | — | — | — | `reports/ablations/berturk_uncased_report.json` | `NOT FOUND` |
| **Tier 1** Test ($N=8,485$) | DistilBERTurk Cased | — | — | — | — | — | `reports/ablations/distilberturk_cased_report.json` | `NOT FOUND` |
| **Tier 2** Consensus ($N=283$) | TF-IDF + LogReg ($C=10$) | 0.5046 `[0.4468, 0.5640]` | 0.5053 | 0.3511 | 0.7961 | 0.6889 | `external/.../tfidf_tier2_metrics.json` | `VERIFIED` |
| **Tier 2** Implicit vs HN ($N=148$) | TF-IDF + LogReg ($C=10$) | 0.2903 `[0.2237, 0.3586]` | 0.3176 | 0.0968 | 0.5426 | 0.4063 | `external/.../tfidf_tier2_metrics.json` | `VERIFIED` |
| **Tier 2** Sarcasm vs HN ($N=91$) | TF-IDF + LogReg ($C=10$) | 0.4106 `[0.3167, 0.5075]` | 0.4835 | 0.1667 | 0.3756 | 0.4485 | `external/.../tfidf_tier2_metrics.json` | `VERIFIED` |
| **Tier 2** Explicit vs Easy ($N=133$) | TF-IDF + LogReg ($C=10$) | 0.7166 `[0.6369, 0.7912]` | 0.7218 | 0.6129 | 0.9722 | 0.9403 | `external/.../tfidf_tier2_metrics.json` | `VERIFIED` |
| **Tier 2** All contrasts | BERTurk Cased & Ablations | — | — | — | — | — | `reports/tier2/berturk_tier2_metrics.json`, `ablations/` | `NOT FOUND` |
| **Tier 2** XAI Faithfulness | SHAP / IG / IxG / Random | — | — | — | — | — | `reports/tier2/xai/faithfulness_summary.json` | `NOT FOUND` |
| **Tier 2** XAI Plausibility | SHAP / IG / IxG vs. Humans | — | — | — | — | — | *(Requires human rationale spans)* | `NOT FOUND` / `NOT APPLICABLE` |

---

## 13. Recommended IEEE Access Paper Structure and Figure/Table Plan

Target length: **6–8 pages (two-column IEEE Access format, including references)**.

1. **Title & Abstract (~150 words):** Concise problem framing, two-tier evaluation, Tier 1 + Tier 2 model comparison, and honest XAI findings (explicitly separating Tier 1 broad toxicity from Tier 2 implicit/sarcastic stress-test).
2. **I. Introduction:** Primary research question (unchanged), falsifiable negative-result gates, two-tier research design rationale.
3. **II. Related Work:** Turkish toxicity/cyberbullying (`Schweter`, `Çöltekin`, verified entries of `Bilgin & Bekar`, `Gökdeniz & Canbay`), sarcasm + XAI (`Mahmud et al.`), and rationale faithfulness vs. plausibility (`Lundberg & Lee`, `Sundararajan et al.`, `DeYoung et al.`, `Salles et al.` HateBRXplain COLING 2025).
4. **III. Data Architecture & Benchmarks:**
   - **Table 1:** Tier 1 corpus accounting (`87,799` $\to$ `84,866`), domain split (`native_twitter` 57.93%, `jigsaw` 41.95%, `other_sources` 0.12%), and Tier 2 diagnostic composition (`300` total; `283` consensus across 4 diagnostic contrasts; $\kappa$ agreement; honest synthetic/human provenance disclosure).
5. **IV. Models, Ablations & Experimental Setup:**
   - Controlled Tier 1 training (TF-IDF Word+Char vs. BERTurk Cased, Uncased, DistilBERTurk Cased), seed `42`, `max_length=128`, dynamic padding, paired bootstrap ($B=10,000$, $\Delta_{\min}=0.020$).
   - XAI methodology: Partition SHAP, Integrated Gradients, Input × Gradient, matched surface-word granularity, ERASER Comprehensiveness & Sufficiency vs. random-token baseline (plus plausibility if human spans are annotated).
6. **V. Results & Analysis:**
   - **Table 2:** Tier 1 & Tier 2 classification comparison across TF-IDF, BERTurk Cased, BERTurk Uncased, and DistilBERTurk (including `implicit_vs_hard_negative`, `sarcasm_vs_hard_negative`, `explicit_vs_easy_clean`, and paired bootstrap CIs).
   - **Figure 1:** Tier 1 vs. Tier 2 Macro-F1 breakdown across explicit vs. implicit/sarcasm contrasts (illustrating lexical baseline collapse).
   - **Table 3 & Figure 2:** Tier 2 XAI faithfulness (`AOPC Comprehensiveness` and `Sufficiency` at matched word lengths vs. 20-trial random baseline across slices) + plausibility table if spans are annotated.
   - **Table 4:** Categorized error analysis ($\ge 30$ Tier 2 errors comparing BERTurk vs. TF-IDF failure modes, plus token-level attribution case studies).
7. **VI. Discussion, Limitations & Threats to Validity:** Tier 1 translationese (41.95% Jigsaw), `Tespit` inferred semantics, Tier 2 synthetic stress-test constraints, and plausibility vs. faithfulness distinction.
8. **VII. Conclusion & Reproducibility Statement:** Direct Yes/No answer to both gates of the research question, ethical/AI disclosure, and anonymized/GitHub code reproduction guide.

---

## 14. Explicit Classification of Claims

### A. Claims Currently `SUPPORTED` (`VERIFIED`)
- On Tier 1 broad toxicity ($N=8,485$), fine-tuned cased BERTurk achieves `0.9654` Macro-F1 vs. `0.9393` for tuned Word+Char TF-IDF + LogReg ($\Delta = +0.0261$, 95% CI $[+0.0207, +0.0317]$, $p_{\text{Laplace}} \approx 0.00010$), exceeding $\Delta_{\min}=0.020$ and cutting false negatives by 73.8% (317 $\to$ 83).
- Gains hold across both `native_twitter` (`0.9373` $\to$ `0.9620`) and translated `jigsaw` (`0.9397` $\to$ `0.9688`).
- The public Tier 1 corpus is domain-hybrid (41.95% translated Wikipedia comments) and contains zero implicit-attack or rationale-span labels.
- On the locked 300-item Tier 2 diagnostic stress-test (0 overlap with Tier 1), the frozen TF-IDF baseline collapses from `0.9393` (Tier 1) to `0.5046` overall (`N=283`) and `0.2903` on `implicit_vs_hard_negative` (`N=148`), missing 90.32% of implicit toxic items (`9/93`) and misflagging 30.91% (`17/55`) of hard negatives.

### B. Claims Currently `UNSUPPORTED` (`NOT FOUND` / Missing Evidence)
- Any claim that **BERTurk outperforms TF-IDF on Tier 2** implicit/sarcastic attacks (no BERTurk Tier 2 predictions exist).
- Any claim regarding **cased vs. uncased BERTurk** or **BERTurk vs. DistilBERTurk** ablations (neither model has been trained or evaluated).
- Any claim that **SHAP explanations are faithful** (higher Comprehensiveness / lower Sufficiency than IG, IxG, or random tokens) — no XAI results exist yet, and current `shap_explainer.py` has a subword-fragmentation bug.
- Any claim that **SHAP identifies human-annotated attack cues** (no human rationale span offsets exist in Tier 2).
- Any claim that Tier 2 labels were produced by **independent double-blind human annotators on real Turkish tweets** (`tier2_manifest.json` discloses AI-drafted synthetic stress-test construction).

### C. Claims Directly `CONTRADICTED` by Repository Evidence (`INCONSISTENT`)
- *"Tier 2 evaluation, SHAP/IG/IxG faithfulness, and ablations are completed in `external/`"* — **Contradicted:** `external/gpu_handoff_upload/` contains only the upload package, Tier 2 data, and CPU TF-IDF Tier 2 results; all GPU outputs are absent.
- *"SHAP and Gradient explainers are compared at matched word granularity"* — **Contradicted:** `shap.maskers.Text` strips `##` before `merge_wordpiece_attributions()`, causing SHAP and the random baseline to perturb subword fragments while IG/IxG perturb merged whole words.
- *"Mid-project report details match underlying configs/manifests"* — **Contradicted in 4 places:** `docs/mid_project_report.md` erroneously states TF-IDF uses `balanced class weights` (actual: `None`), `16` quarantined pairs (`32` rows) (actual: `2` keys, `4` physical rows), `MIT equivalent` / `CC0` licenses (actual: `Apache-2.0` / `ODbL`), and `49,158` / `35,608` domain counts (actual: `49,163` / `35,603`).
- *"All examples in `berturk_report.md` Section 9 come from `reports/berturk/validation_errors.csv`"* — **Contradicted:** `"Sonra niye cinnet geçirdin diyorlar"` does not appear in `reports/berturk/validation_errors.csv`.

---

## 15. Re-investigation of the Extracted Teammate GPU Archive

Following confirmation that `<project root>/external/gpu_handoff_upload/` is the extracted content of the `.tar.gz` archive received from the teammate, a complete forensic re-investigation was conducted across all files, timestamps, byte sizes, SHA-256 hashes, and manifests without relying on directory names or standard filenames.

### 15.1 Exact Recursive Structure & File Inventory (`32` Original Files, `362,195` Bytes)

Inspection of `external/gpu_handoff_upload/` found **zero hidden files**, **zero nested archives** (`.tar.gz`, `.zip`), and **zero `.jsonl`, `.npz`, `.npy`, or `.log` files**. *(Note: one local `__pycache__/shap_explainer.cpython-311.pyc` file was generated inside `src/toxicity_detection/explainability/` during our read-only tokenizer parity check at `2026-12-23 15:18:05`.)*

```text
external/gpu_handoff_upload/                                      (32 files, 362,195 bytes total)
├── data/tier2/                                                   [INPUT / LOCKED BENCHMARK]
│   ├── tier2_annotations_raw.csv          (43,474 B | 12:11:21 | sha256:f317cea10734)
│   ├── tier2_checksum.sha256              (    65 B | 12:11:21 | sha256:05edda603e4a)
│   ├── tier2_locked.csv                   (61,645 B | 12:11:21 | sha256:6bc3074d27d9)
│   ├── tier2_locked.parquet               (48,530 B | 12:11:21 | sha256:ad8af14aaf92)
│   ├── tier2_manifest.json                ( 4,283 B | 12:11:21 | sha256:7e7018ffbbcd)
│   └── tier2_membership.sha256            (    65 B | 12:11:21 | sha256:0bc44373c290)
├── docs/
│   └── GPU_HANDOFF_INSTRUCTIONS.md        ( 2,839 B | 12:12:54 | sha256:204f84ac7801) [DOC]
├── reports/tier2/                                                [GENERATED CPU OUTPUTS]
│   ├── tier2_data_audit.json              ( 4,283 B | 12:11:21 | sha256:7e7018ffbbcd)
│   ├── tfidf_tier2_metrics.json           ( 5,303 B | 12:17:24 | sha256:8db90aa2f72b)
│   └── tfidf_tier2_predictions.csv        (45,465 B | 12:17:24 | sha256:5618aa2f82e3)
├── scripts/                                                      [SOURCE CODE / RUNNERS]
│   ├── download_raw_data.py               ( 4,147 B | 12:18:25 | sha256:30c244570241)
│   ├── package_gpu_results.sh             ( 2,242 B | 12:12:53 | sha256:e267d370a82f)
│   ├── run_ablations.py                   (12,951 B | 12:18:25 | sha256:63626f953957)
│   ├── run_gpu_handoff.sh                 ( 5,257 B | 12:12:53 | sha256:08beecb647f6)
│   ├── run_prepare_tier2.py               ( 2,700 B | 12:08:21 | sha256:04a4e30348c3)
│   ├── run_tier2_baseline.py              ( 4,449 B | 12:08:21 | sha256:393f07626e0d)
│   ├── run_tier2_berturk.py               ( 9,677 B | 12:11:27 | sha256:05655b0332b3)
│   ├── run_tier2_xai.py                   (15,722 B | 12:18:25 | sha256:56105eab733a)
│   └── verify_gpu_results.py              ( 4,105 B | 12:13:17 | sha256:ec2c99d465a4)
├── src/toxicity_detection/                                       [SOURCE CODE / MODULES]
│   ├── config.py                          ( 3,835 B | 12:07:13 | sha256:892e0f35ae29)
│   ├── data/__init__.py                   ( 1,442 B | 12:13:17 | sha256:0484bc363ae7)
│   ├── data/tier2.py                      (13,576 B | 12:08:21 | sha256:562847d33a5c)
│   ├── evaluation/__init__.py             ( 1,370 B | 12:13:17 | sha256:dce80a6ae5f8)
│   ├── evaluation/tier2_eval.py           ( 7,150 B | 12:08:21 | sha256:9176d93c7465)
│   ├── explainability/__init__.py         (   860 B | 12:10:01 | sha256:7882e54a6dbc)
│   ├── explainability/faithfulness.py     (13,863 B | 12:18:25 | sha256:b76857d395cc)
│   ├── explainability/gradient_explainer.py (7,389 B| 12:18:25 | sha256:8c1feccef116)
│   ├── explainability/shap_explainer.py   ( 5,652 B | 12:10:01 | sha256:74fa6be866e5)
│   └── models/ablations.py                (12,239 B | 12:10:01 | sha256:306762336f98)
└── tests/                                                        [TEST SUITE]
    ├── test_ablation_pipeline.py          ( 4,301 B | 12:18:25 | sha256:b7de7b626f6b)
    ├── test_tier2_pipeline.py             ( 9,331 B | 12:12:53 | sha256:b4a4efe82455)
    └── test_xai_pipeline.py               ( 3,985 B | 12:12:53 | sha256:4493512d78cf)
```

*(All timestamps above are `2026-12-23` in `+0300` local time.)*

### 15.2 Classification: Input vs. Source Code vs. Generated Outputs

| Role | Count | Files & Evidence |
| :--- | :---: | :--- |
| **Input / Locked Data** | 6 | `data/tier2/*` — Generated at `2026-12-23T09:11:21Z` (`12:11:21 +0300`) by `run_prepare_tier2.py` on `<teammate-host-path>/`. Both SHA-256 lockfiles match `tier2_locked.parquet` identically. |
| **Source Code, Scripts, Docs, Tests** | 23 | `docs/GPU_HANDOFF_INSTRUCTIONS.md` (`12:12:54`, byte-identical to `external/GPU_HANDOFF_INSTRUCTIONS.md`), 9 `scripts/*`, 10 `src/*`, 3 `tests/*` (`12:07:13`–`12:18:25`). |
| **Generated Experimental Outputs** | 3 | `reports/tier2/tier2_data_audit.json` (`12:11:21`, byte-identical to `tier2_manifest.json`), `reports/tier2/tfidf_tier2_metrics.json` (`12:17:24`), and `reports/tier2/tfidf_tier2_predictions.csv` (`12:17:24`). All three are **CPU** outputs (`run_prepare_tier2.py` and `run_tier2_baseline.py`). |

### 15.3 Completed Experiments vs. Genuinely Missing GPU Outputs

- **Completed and Verified inside the Archive (`VERIFIED`):**
  1. **Tier 2 Benchmark Ingestion & Locking:** 300 records, 283 consensus / 17 ambiguous, SHA-256 checksums intact.
  2. **Tier 2 Classical TF-IDF Baseline Evaluation (CPU):** `tfidf_tier2_metrics.json` & `tfidf_tier2_predictions.csv` (`evaluation_timestamp: 2026-12-23T09:17:24.040331+00:00`, `seed: 42`). Independently recomputed metrics match to 4 decimal places (`consensus_overall` Macro-F1 = **0.5046**, `implicit_vs_hard_negative` Macro-F1 = **0.2903**, `sarcasm_vs_hard_negative` Macro-F1 = **0.4106**, `explicit_vs_easy_clean` Macro-F1 = **0.7166**).
- **Genuinely Missing GPU Outputs (`NOT FOUND` regardless of filename):**
  - `reports/gpu_handoff_manifest.json` (required output of `package_gpu_results.sh`).
  - **Tier 2 BERTurk Evaluation & Paired Bootstrap:** No `berturk_tier2_predictions.csv`, `berturk_tier2_metrics.json`, `tier2_paired_bootstrap.json`, or any file mentioning `berturk_prob_toxic` or `berturk_cased`.
  - **Tier 2 XAI & Faithfulness:** No `partition_shap_attributions.jsonl`, `input_x_gradient_attributions.jsonl`, `integrated_gradients_attributions.jsonl`, `faithfulness_summary.json`, `xai_runtime_metadata.json`, or any `aopc_comp_frac` / `aopc_suff_frac` output.
  - **Architecture Ablations (`berturk_uncased`, `distilberturk_cased`):** No `berturk_uncased_report.json`, `distilberturk_cased_report.json`, `ablation_summary.json`, or `*_tier1_predictions.csv` / `*_tier2_predictions.csv`.
  - **GPU Logs:** No `logs/gpu_handoff_*.log` anywhere in the archive.

### 15.4 Reconciliation with `GPU_HANDOFF_INSTRUCTIONS.md` & Forensic Verdict

1. `GPU_HANDOFF_INSTRUCTIONS.md` explicitly distinguishes between two separate `.tar.gz` bundles:
   - **`gpu_handoff_upload.tar.gz`**: The **outbound input package** prepared by Burak (source code, `data/tier2/`, and pre-computed CPU `tfidf_tier2_*` results) to be unpacked onto the GPU teammate's machine before running `bash scripts/run_gpu_handoff.sh`.
   - **`gpu_handoff_results.tar.gz`**: The **return output package** created at Step 6 by `scripts/package_gpu_results.sh` (~15–30 MB), containing `reports/gpu_handoff_manifest.json`, `reports/tier2/`, `reports/ablations/`, `reports/berturk/`, and `reports/baseline/`.
2. The file timestamps (`12:07:13`–`12:18:25 +0300` on Dec 23), the `<teammate-host-path>/` host path in `tier2_manifest.json`, the total size (`362 KB`), and the absence of `reports/gpu_handoff_manifest.json`, `reports/berturk/`, `reports/baseline/`, `reports/ablations/`, `reports/tier2/xai/`, and `berturk_tier2_*` prove unambiguously that **`external/gpu_handoff_upload/` is the original input/upload bundle (`gpu_handoff_upload.tar.gz`), NOT a completed output bundle (`gpu_handoff_results.tar.gz`) and NOT a partial GPU execution package.**
3. **Definitive Conclusion on Re-running GPU Experiments:** **YES — a GPU run is strictly necessary** (unless the teammate ran `run_gpu_handoff.sh` separately on their RTX 4070 and mistakenly sent back the upload `.tar.gz` instead of `gpu_handoff_results.tar.gz`). However, **before** running `run_tier2_xai.py` on GPU (either by the teammate or locally on this host's RTX 4070), the subword-merge bug in `shap_explainer.py` (Section 6.2) must be fixed so Partition SHAP evaluates the same whole-word units as Integrated Gradients and Input × Gradient.

---

## 16. Phase 1 Integration & XAI Alignment Repair Update (December 23, 2026)

*(Historical findings in Sections 1–15 above are preserved verbatim for provenance. This section records completed Phase 1 remediation documented in full in `docs/xai_alignment_fix_report.md`.)*

### 16.1 Completed Integration & Bug Repairs (`VERIFIED`)
- **Safe Integration Completed:** Merged Tier 2 data (`data/tier2/`), Tier 2 CPU TF-IDF reports (`reports/tier2/`), `config.py` constants, `data/tier2.py`, `evaluation/tier2_eval.py`, `models/ablations.py`, `scripts/*`, and `tests/test_{tier2,ablation,xai}_pipeline.py` into the repository root without overwriting Tier 1 models, datasets, reports, or `external/gpu_handoff_upload/`.
- **XAI Surface-Word Alignment Repaired:** Added `src/toxicity_detection/explainability/alignment.py` and updated `shap_explainer.py` (`OffsetPreservingTextMasker`), `gradient_explainer.py`, `faithfulness.py`, and `scripts/run_tier2_xai.py`. Partition SHAP, Integrated Gradients, Input × Gradient, and the random baseline now all map onto identical character-offset `SurfaceUnit`s and evaluate whole-word `[MASK]` perturbations on verbatim source text without artificial spaces.
- **Validation & Lockfile Integrity (`VERIFIED`):**
  - `uv run pytest -v`: **48 passed** (34 existing root tests + 4 Tier 2 tests + 2 ablation tests + 8 XAI regression tests).
  - `uv run ruff check` on `src/`, `tests/`, and integrated `scripts/`: **All checks passed!**
  - `data/processed/test.parquet` SHA-256 unchanged (`1c5408bad5928752b39ee6471604954c4f93017ad5fe57b870c1cd49e0b479bd`).
  - `data/tier2/tier2_locked.parquet` SHA-256 unchanged (`ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb`).

### 16.2 Remaining Open Items Entering Phase 2 (GPU Execution)
- GPU experiment outputs (`berturk_tier2_*`, `reports/tier2/xai/*`, `reports/ablations/*`) remain **`NOT FOUND`** because Phase 1 strictly excluded GPU execution. All prerequisites for Phase 2 (`bash scripts/run_gpu_handoff.sh`) are now satisfied.
- Tier 2 human rationale span absence (`human_rationale_spans_available: false`) and synthetic stress-test provenance (`llm_drafted_synthetic_diagnostic_stress_test`) remain unchanged methodological constraints.
