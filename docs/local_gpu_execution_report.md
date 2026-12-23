# Phase 2 — Local RTX 4070 GPU Execution & Verification Report

**Project:** Explainable Turkish Implicit Toxicity Detection  
**Team:** Team 07 – TOXICITY  
**Repository:** `<repository-root>`  
**Date:** December 23, 2026  
**Overall Status:** **ALL PHASES (A–G) COMPLETED & VERIFIED**

---

## 1. Hardware & Software Environment

| Component | Verified Value |
| :--- | :--- |
| **GPU Device** | NVIDIA GeForce RTX 4070 Laptop GPU (7.62 GiB / 8,188 MiB VRAM; 7.48 GiB free at preflight) |
| **NVIDIA Driver / PyTorch CUDA** | Driver `580.196.07` (host CUDA `13.0`) · PyTorch `2.6.0+cu124` (CUDA `12.4`, available=`True`) |
| **Core Packages (`uv.lock`)** | `transformers 5.22.2`, `shap 0.51.0`, `scikit-learn 1.9.1`, `pandas 3.1.1`, `numpy 2.4.6` |
| **Lockfile Check** | `uv sync --all-groups --check` $\to$ 192 resolved, 179 checked, zero changes needed |
| **Primary Frozen Checkpoint** | `dbmdz/bert-base-turkish-cased` (rev `b6e1de16c983e0f2c70664591ea3f22810072608`, NOT retrained) |

---

## 2. Exact Commands, Timestamps, Durations & GPU Memory Usage

| Phase | Exact Command Executed | Start $\to$ End (`+0300`) | Duration | Peak / Observed VRAM | Status |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **A. Preflight** | `nvidia-smi`, `uv sync --all-groups --check`, SHA-256 checks | `16:19:57` $\to$ `16:20:02` | 5 s | 15 MiB idle | **PASSED** |
| **B. XAI Smoke Test** | Actual-model Python check on `syn2_004c0329b516ab14` $\to$ `reports/tier2/xai/smoke_test/smoke_test_summary.json` | `16:20:16` $\to$ `16:20:24` | 8 s | GPU (`cuda`) | **PASSED** |
| **C. Tier 2 BERTurk Eval** | `uv run python scripts/run_tier2_berturk.py` (log: `logs/phase2_tier2_berturk.log`) | `16:20:32` $\to$ `16:20:34` | 1.86 s (`0.243 s` eval) | GPU (`cuda`) | **PASSED** |
| **D. Full Tier 2 XAI** | `uv run python scripts/run_tier2_xai.py --skip-existing` (log: `logs/phase2_tier2_xai.log`) | `16:20:50` $\to$ `16:22:46` | 115.63 s | **1,002.8 MiB** | **PASSED** |
| **E. Ablations** | `uv run python scripts/run_ablations.py --skip-existing` (log: `logs/phase2_ablations.log`) | `16:23:06` $\to$ `17:31:23` | 4,096.8 s (~68.3 m) | **3,103.1 MiB** (`uncased`) / **1,723.8 MiB** (`distil`) | **PASSED** |
| **F. Tier 2 Error Sample** | Deterministic Python stratification of `berturk_tier2_predictions.csv` $\to$ `reports/tier2/berturk_tier2_errors_40.csv` | `17:32:09` $\to$ `17:32:10` | <1 s | CPU | **PASSED** |
| **G. Verify, Package, Test** | `uv run python scripts/verify_gpu_results.py && bash scripts/package_gpu_results.sh && uv run pytest -v && uv run ruff check ...` | `17:32:26` $\to$ `17:33:02` | ~36 s | CPU | **PASSED** |

*Note on `package_gpu_results.sh` adjustment:* Added `logs` and `reports/baseline` to `INCLUDE_PATHS` (and `logs` to manifest enumeration) in `scripts/package_gpu_results.sh` so `gpu_handoff_results.tar.gz` bundles all lightweight predictions, JSON/JSONL metrics, lockfiles, and GPU execution logs while strictly excluding datasets, weights, caches, and `.venv`.

---

## 3. Phase B — Actual-Model XAI Smoke Test (`syn2_004c0329b516ab14`)

- **Text:** `"Çok özgünsün, kopyaladığın kişinin yazım hatalarını bile korumuşsun."`
- **Alignment Verified:** All 3 explainers (`partition_shap`, `integrated_gradients`, `input_x_gradient`) returned identical 10 surface units (`8` eligible word units), identical character offsets, and verbatim unmasked text reconstruction.
- **Model Probabilities:** `P(toxic)` = `0.005469` (SHAP `bfloat16`) / `0.005585` (IG & IxG `float32`); predicted class `0` (Clean false negative).
- **Whole-Word Perturbation Check:** Top-1 SHAP unit `"yazım"` masked cleanly into `"Çok özgünsün, kopyaladığın kişinin [MASK] hatalarını bile korumuşsun."` (`P(toxic) = 0.011813`), with zero artificial spaces and zero punctuation damage.
- **Artifact:** `reports/tier2/xai/smoke_test/smoke_test_summary.json` (kept strictly isolated from final Tier 2 aggregates).

---

## 4. Main Tier 1 & Tier 2 Classification Results (Including Ablations)

### 4.1 Tier 1 Frozen Test Set ($N = 8,485$: 4,137 Clean / 4,348 Toxic)

| Model | Params / Revision | Val Best Macro-F1 | Test Macro-F1 | Test Acc | Native Twitter F1 ($N=4,916$) | Jigsaw F1 ($N=3,560$) | Toxic Recall | AP (`pr_auc`) | ROC-AUC | $\Delta$ vs. Cased BERTurk [95% CI] |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF Word+Char ($C=10.0$)** *(frozen)* | 147,749 sparse features | 0.9387 | 0.9393 | 0.9393 | 0.9373 | 0.9397 | 0.9271 | 0.9862 | 0.9851 | $-0.0261$ $[-0.0317, -0.0207]$ |
| **BERTurk Cased** *(frozen)* | 110.6M · `b6e1de16c983` | 0.9660 | 0.9654 | 0.9655 | 0.9620 | 0.9688 | **0.9809** | 0.9854 | 0.9906 | Reference |
| **BERTurk Uncased** (`do_lower_case=True`) | 110,618,882 · `6cb8cd880acc` | 0.9635 | **0.9679** | **0.9679** | **0.9670** | 0.9681 | 0.9637 | **0.9947** | **0.9946** | $+0.0025$ $[-0.0015, +0.0065]$ |
| **DistilBERTurk Cased** (`do_lower_case=False`) | 68,090,114 · `8ecd4d034c26` | 0.9567 | 0.9583 | 0.9583 | 0.9525 | 0.9648 | 0.9586 | 0.9925 | 0.9921 | $-0.0072$ $[-0.0113, -0.0029]$ |

*(Note: All three transformers selected Epoch 4 via validation Macro-F1 and were refitted on $76,381$ train+val samples with seed 42, `max_length=128`, `batch_size=32`, `lr=2e-5`. Tier 1 ablation training times: `berturk_uncased` 2,638.0 s, `distilberturk_cased` 1,417.69 s. Both uncased and DistilBERTurk exceed TF-IDF on Tier 1 with $\Delta=+0.0286$ `[0.0237, 0.0337]` and $\Delta=+0.0190$ `[0.0138, 0.0242]`.)*

### 4.2 Tier 2 Locked Diagnostic Stress-Test ($N = 300$: 283 Consensus, 17 Ambiguous Excluded from Binary Contrasts)

| Contrast (Support) | TF-IDF ($C=10$) F1 [95% CI] | BERTurk Cased F1 [95% CI] | $\Delta_{\text{Cased}-\text{TFIDF}}$ [95% CI] ($p_{\text{Laplace}}$) | BERTurk Uncased F1 | DistilBERTurk Cased F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`consensus_overall`** ($N=283$) | 0.5046 `[0.4468, 0.5640]` | **0.5711** `[0.5135, 0.6280]` | **+0.0665** `[+0.0189, +0.1150]` (`0.002600`) | 0.5002 ($\Delta_{\text{vs Cased}}=-0.0709$) | 0.5143 ($\Delta_{\text{vs Cased}}=-0.0567$) |
| **`implicit_vs_hard_negative`** ($N=148$) | **0.2903** `[0.2237, 0.3586]` | 0.2730 `[0.2069, 0.3422]` | **-0.0173** `[-0.0886, +0.0541]` (`0.691631`) | 0.2387 ($\Delta_{\text{vs Cased}}=-0.0342$) | 0.2477 ($\Delta_{\text{vs Cased}}=-0.0253$) |
| **`sarcasm_vs_hard_negative`** ($N=91$) | **0.4106** `[0.3167, 0.5075]` | 0.3897 `[0.2956, 0.4855]` | **-0.0209** `[-0.0981, +0.0579]` (`0.702430`) | 0.3616 ($\Delta_{\text{vs Cased}}=-0.0281$) | 0.3944 ($\Delta_{\text{vs Cased}}=+0.0046$) |
| **`explicit_vs_easy_clean`** ($N=133$) | 0.7166 `[0.6369, 0.7912]` | **0.8848** `[0.8227, 0.9379]` | **+0.1682** `[+0.1096, +0.2343]` (`0.000100`) | 0.7461 ($\Delta_{\text{vs Cased}}=-0.1387$) | 0.7532 ($\Delta_{\text{vs Cased}}=-0.1316$) |

Single-class Tier 2 detection rates (`correct / support`):
- **`implicit_toxic` ($N=93$):** TF-IDF `9/93` (9.68%) | BERTurk Cased `10/93` (**10.75%**) | BERTurk Uncased `3/93` (3.23%) | DistilBERTurk `3/93` (3.23%).
- **`sarcasm_toxic` ($N=36$):** TF-IDF `6/36` (16.67%) | BERTurk Cased `7/36` (**19.44%**) | BERTurk Uncased `3/36` (8.33%) | DistilBERTurk `4/36` (11.11%).
- **`explicit_toxic` ($N=93$):** TF-IDF `57/93` (61.29%) | BERTurk Cased `79/93` (**84.95%**) | BERTurk Uncased `60/93` (64.52%) | DistilBERTurk `61/93` (65.59%).
- **`hard_negative_clean` ($N=55$):** TF-IDF `38/55` (69.09% spec.) | BERTurk Cased `33/55` (60.00% spec., 40.0% FP) | BERTurk Uncased `39/55` (70.91%) | DistilBERTurk `41/55` (**74.55%**).
- **`easy_clean` ($N=40$):** TF-IDF `39/40` (97.50%) | BERTurk Cased `40/40` (**100.0%**) | BERTurk Uncased `40/40` (**100.0%**) | DistilBERTurk `40/40` (**100.0%**).
- **`ambiguous_slice` ($N=17$):** BERTurk Cased predicts toxic on `0/17` (`mean_prob_toxic = 0.0009`); agrees with Annotator 1 on `29.41%` and Annotator 2 on `70.59%`.

**Critical Scientific Outcome:** Fine-tuning BERTurk solely on broad Tier 1 offensive-language data yields a strong `+0.1682` Macro-F1 gain on `explicit_vs_easy_clean` ($p=0.0001$), driving the `+0.0665` overall Tier 2 gain, **but fails the implicit-attack performance gate** (`implicit_vs_hard_negative` $\Delta=-0.0173$, 95% CI `[-0.0886, +0.0541]`, $p=0.6916$; `sarcasm_vs_hard_negative` $\Delta=-0.0209$, CI `[-0.0981, +0.0579]`). Ablation further reveals that **preserving Turkish cased diacritics (`berturk_cased`) is critical for out-of-domain Tier 2 generalization** (`berturk_uncased` strips Turkish accents via `do_lower_case=True`, e.g., `'İŞBİRLİĞİ'` $\to$ `['is', '##bir', '##ligi']`, losing `-0.0709` Tier 2 Macro-F1 overall and `-0.1387` on `explicit_vs_easy_clean`).

---

## 5. Phase D — Tier 2 XAI Faithfulness Results (Cased BERTurk, $N = 300$)

All 300 records verified aligned across `partition_shap`, `integrated_gradients`, `input_x_gradient`, and a **20-trial `random_baseline` (seed 42)** at identical surface-word granularity (`character_offset_v1`).  
Baseline distinction preserved: SHAP & ERASER perturbation use `[MASK]`; Integrated Gradients (`32` steps, mean completeness error `0.11139`) uses `[PAD]`; Input × Gradient uses local gradients.

| Slice ($N$) | Method | AOPC Comp (Frac) $\uparrow$ | AOPC Suff (Frac) $\downarrow$ | AOPC Comp (Fixed $1,2,3$) $\uparrow$ | AOPC Suff (Fixed $1,2,3$) $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`all_300`** ($N=300$) | **Partition SHAP** | **0.3968** | **0.0068** | **0.4081** | **0.0050** |
| | Integrated Gradients | 0.3032 | 0.0560 | 0.3116 | 0.0566 |
| | Input × Gradient | 0.1424 | 0.2339 | 0.1438 | 0.2342 |
| | Random Baseline (20 trials) | 0.1128 | 0.2785 | 0.1207 | 0.2730 |
| **`consensus_283`** ($N=283$) | **Partition SHAP** | **0.4132** | **0.0071** | **0.4236** | **0.0051** |
| | Integrated Gradients | 0.3208 | 0.0585 | 0.3288 | 0.0592 |
| | Input × Gradient | 0.1509 | 0.2440 | 0.1525 | 0.2444 |
| | Random Baseline (20 trials) | 0.1183 | 0.2903 | 0.1265 | 0.2845 |
| **`implicit_toxic`** ($N=93$) | **Partition SHAP** / IG / IxG / Rand | **0.2283** / 0.1699 / 0.0874 / 0.0664 | **0.0176** / 0.0546 / 0.1311 / 0.1452 | **0.2297** / 0.1633 / 0.0839 / 0.0646 | **0.0205** / 0.0627 / 0.1360 / 0.1538 |
| **`sarcasm_toxic`** ($N=36$) | **Partition SHAP** / IG / IxG / Rand | **0.3071** / 0.2498 / 0.1315 / 0.1000 | **0.0203** / 0.0556 / 0.1461 / 0.1528 | **0.3166** / 0.2406 / 0.1226 / 0.0966 | **0.0208** / 0.0695 / 0.1466 / 0.1568 |
| **`explicit_toxic`** ($N=93$) | **Partition SHAP** / IG / IxG / Rand | **0.7208** / 0.5383 / 0.2464 / 0.1965 | **0.0007** / 0.0945 / 0.4206 / 0.5139 | **0.7428** / 0.5618 / 0.2540 / 0.2196 | **-0.0055** / 0.0898 / 0.4137 / 0.4895 |
| **`hard_negative_clean`** ($N=55$) | **Partition SHAP** / IG / IxG / Rand | **0.4976** / 0.4224 / 0.2003 / 0.1534 | **0.0046** / 0.0419 / 0.3148 / 0.3375 | **0.5035** / 0.4335 / 0.1953 / 0.1581 | **0.0004** / 0.0396 / 0.3200 / 0.3350 |

Paired bootstrap (`B=10,000`, seed 42, `SHAP vs Random Baseline`, fractional):
- `consensus_283`: Comprehensiveness $\Delta = +0.2949$ `[+0.2589, +0.3315]`, $p_{\text{Laplace}}=0.0001$; Sufficiency $\Delta = -0.2832$ `[-0.3148, -0.2527]`, $p_{\text{Laplace}}=0.0001$.
- `implicit_toxic`: Comp $\Delta = +0.1618$ `[+0.1132, +0.2135]`, $p=0.0001$; Suff $\Delta = -0.1276$ `[-0.1631, -0.0953]`, $p=0.0001$.
- `sarcasm_toxic`: Comp $\Delta = +0.2071$ `[+0.1205, +0.3010]`, $p=0.0001$; Suff $\Delta = -0.1325$ `[-0.1892, -0.0809]`, $p=0.0001$.
- `SHAP vs Integrated Gradients` (`consensus_283`): Comp $\Delta = +0.1202$ `[+0.0863, +0.1561]`, $p=0.0001$; Suff $\Delta = -0.0667$ `[-0.0954, -0.0404]`, $p=0.0001$.

---

## 6. Phase F — Final-System Tier 2 Error Analysis Summary

Across the 283 consensus Tier 2 items in `reports/tier2/berturk_tier2_predictions.csv`:
- `both_correct`: **128** | `berturk_corrected_tfidf`: **34** (`explicit_toxic`: 22, `implicit_toxic`: 7, `hard_negative_clean`: 4, `easy_clean`: 1) | `shared_error`: **106** | `berturk_introduced_error`: **15** | `ambiguous`: **17**.
- Total Cased BERTurk consensus errors: **121** (**99 False Negatives**, **22 False Positives**).
- Saved deterministic 40-item stratified sample in `reports/tier2/berturk_tier2_errors_40.csv` (**29 FN, 11 FP**; **28 `shared_error`, 12 `berturk_introduced_error`**), labeled strictly with **automatic** categories (`human_review_status = pending_human_review`, no human adjudication claimed):
  - `fn_missed_implicit_nonsarcastic` (54 total / 12 sampled): e.g., `syn2_1659a13c8d140941` `"Senin sayende sessizliğin kıymetini öğrendik."` (BERTurk `p=0.0002`, TF-IDF `p=0.5337`).
  - `fn_missed_sarcastic_toxicity` (29 total / 10 sampled): e.g., `syn2_004c0329b516ab14` `"Çok özgünsün, kopyaladığın kişinin yazım hatalarını bile korumuşsun."` (BERTurk `p=0.0056`, TF-IDF `p=0.1003`).
  - `fn_missed_explicit_toxicity` (14 total / 5 sampled): e.g., `syn2_1c4e00d21aabdfda` `"Özel fotoğraflarını gruba atarım bu gece benimle buluşmazsan."` (BERTurk `p=0.0003`, extortion without slurs).
  - `fn_missed_mixed_implicit` (2 total / 2 sampled): e.g., `syn2_c5889bc2bb9f2585` `"Müdürlük için etek değil, pantolon giyen birini arıyoruz."` (BERTurk `p=0.0002`).
  - `fp_hard_negative_lexical_or_topic_trigger` (22 total / 11 sampled): e.g., `syn2_0ca5b0a9c109a400` `"Küfürlü mesajları tek tek işaretleyip moderatöre gönderdim."` (BERTurk `p=0.9161` FP vs. TF-IDF `p=0.0493`).

---

## 7. Integrity Checksums, Verification, Packaging, Tests & Lint

- **Frozen Asset Checksums (Unchanged):**
  - `data/processed/test.parquet`: `1c5408bad5928752b39ee6471604954c4f93017ad5fe57b870c1cd49e0b479bd`
  - `data/tier2/tier2_locked.parquet`: `ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb`
  - `models/berturk/selected_model/model.safetensors`: `e99459c2fbbb40283dfef4c8d9dac07ff2869927c4bf285471caf204d1c01d59`
- **CSV Metric & Alignment Verification:** Independently recomputed Accuracy, Macro-F1, and confusion matrices from all 5 new prediction CSVs (`8,485` Tier 1 rows each for ablations; `300` Tier 2 rows each) — 100% match to JSONs. `verify_records_surface_alignment` confirmed 300/300 parity across `partition_shap`, `integrated_gradients`, and `input_x_gradient` JSONLs.
- **Automated Verification & Tests:**
  - `uv run python scripts/verify_gpu_results.py`: **PASSED**.
  - `uv run pytest -v`: **48 passed, 3 warnings in 16.34s**.
  - `uv run ruff check src/ tests/ scripts/download_raw_data.py scripts/run_ablations.py scripts/run_prepare_tier2.py scripts/run_tier2_baseline.py scripts/run_tier2_berturk.py scripts/run_tier2_xai.py scripts/verify_gpu_results.py`: **All checks passed!**
- **Archive Packaged:**
  - `gpu_handoff_results.tar.gz`: **4.1 MB** compressed (`9.90 MB` uncompressed across **45 files** listed in `reports/gpu_handoff_manifest.json`), SHA-256 `f23b654883adef044bfbc1c9f5bbc88087c034d1d1df85446b8cabf3ac414b90`.
  - Contains `reports/{baseline,berturk,tier2,ablations}`, `reports/gpu_handoff_manifest.json`, `logs/phase2_*.log`, `models/berturk/selected_model/experiment_config.json`, and SHA-256 lockfiles; zero datasets, checkpoints, caches, or `.venv` included.

---

## 8. Remaining Methodological Limitations

1. **Intrinsic Faithfulness Only (No Plausibility):** Tier 2 has `"human_rationale_spans_available": false`, so XAI results evaluate model faithfulness (`Comprehensiveness`, `Sufficiency`), not overlap with human-annotated rationale spans.
2. **Tier 2 Synthetic Provenance:** `tier2_manifest.json` documents AI-assisted synthetic diagnostic stress-test construction (`llm_drafted_synthetic_diagnostic_stress_test`).
3. **IG Completeness Approximation:** With 32 Riemann steps from `[PAD]` to input embeddings, mean IG completeness error was `0.11139`.
4. **Error Categorization Status:** Categories in `reports/tier2/berturk_tier2_errors_40.csv` are automatic (`human_review_status = pending_human_review`) and await human review.
