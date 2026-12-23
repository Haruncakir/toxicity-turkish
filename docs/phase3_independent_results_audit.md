# Team 07 Phase 3 — Independent Post-Experiment Results & Integrity Audit

**Project:** Explainable Turkish Implicit Toxicity Detection  
**Machine-Readable Evidence:** [verified_results.json](../reports/final/verified_results.json)  
**Environment Guard:** `.agents/skills/karpathy-guidelines/SKILL.md` was checked and confirmed absent (`NOT FOUND`); repository conventions were followed without creating a replacement skill.  
**Scope:** Independent numerical, statistical, XAI, ablation, error-analysis, archive, and bibliography audit conducted directly against frozen predictions, manifests, JSON outputs, and `gpu_handoff_results.tar.gz`. No models were retrained, no GPU experiments were executed, and no frozen datasets (`test.parquet`, `tier2_locked.parquet`) were altered.

---

## Executive Summary & Key Audit Findings

| Domain | Audit Verdict | Critical Findings & Guardrails |
|---|---|---|
| **Tier 1 Classification** (`N=8,485`) | **VERIFIED** (minor 4-dp CSV rounding note on continuous scores) | Cased BERTurk improves Macro-F1 from `0.9393` (TF-IDF) to `0.9654` ($\Delta=+0.0261$, 95% CI `[+0.0207, +0.0317]`, $p=0.0001$). All JSON `pr_auc` entries are **Average Precision (AP)** (`average_precision_score`), not trapezoidal PR-AUC. |
| **Tier 2 Classification** (`N=300`; `283` consensus, `17` disputed) | **VERIFIED WITH FLAG DISCREPANCY** | On `consensus_overall` ($n=283$), Cased BERTurk (`0.5711`) exceeds TF-IDF (`0.5046`) by `+0.0665` ($p=0.0026$), **but 95% CI `[+0.0189, +0.1150]` has lower bound `< +0.020`**, so the strict CI practical-significance gate does **not** pass (despite `both_criteria_met: true` in [tier2_paired_bootstrap.json](../reports/tier2/tier2_paired_bootstrap.json) caused by [bootstrap.py](../src/toxicity_detection/evaluation/bootstrap.py) checking `observed_delta >= 0.020`). On `implicit_vs_hard_negative` ($n=148$), $\Delta=-0.0173$ (CI `[-0.0886, +0.0541]`, $p=0.6916$) is **inconclusive** — establishing neither superiority nor inferiority. |
| **Tier 2 Explainability** (`N=300` & `283`) | **VERIFIED** (intrinsic faithfulness only) | Character-offset alignment (`character_offset_v1`) matches 300/300 records across Partition SHAP, IG, Input × Gradient, and matched 20-trial random baseline. Partition SHAP achieves highest comprehensiveness (`0.3968` all / `0.4132` consensus) and lowest sufficiency (`0.0068` / `0.0071`). **Cannot claim human-rationale plausibility** because `human_rationale_spans_available: false`. |
| **Architecture Ablations** (`N=8,485` & `283`) | **VERIFIED WITH CONFOUNDER NOTE** | Uncased BERTurk (`0.9679` vs `0.9654` on Tier 1) drops sharply to `0.5002` on Tier 2 (`-0.0709` vs Cased BERTurk, $p=0.0004$), and DistilBERTurk Cased scores `0.9583` on Tier 1 / `0.5143` on Tier 2 (`-0.0567`). Uncased vs Cased is confounded by distinct pretraining weights **and** accent/diacritic stripping (`ç/ğ/ö/ş/ü` stripped). |
| **Tier 2 Error Sample** (`n=40` of `121`) | **VERIFIED** | 40 sampled errors match `reports/tier2/berturk_tier2_predictions.csv` 40/40 (`29 FN, 11 FP`), using disproportionate category quotas (`12, 10, 5, 2, 11`) rather than raw prevalence sampling. |
| **Archive & Manifest** | **VERIFIED** | All 45 SHA-256 checksums in [gpu_handoff_manifest.json](../reports/gpu_handoff_manifest.json) and all 46 members of `gpu_handoff_results.tar.gz` verified with zero weights, datasets, or `.venv` artifacts packaged. |

---

## PART A — Independent Numerical & Statistical Audit

### A1. Tier 1 Classification (`N = 8,485`: 4,137 Clean / 4,348 Toxic)

Metrics were independently recomputed directly from frozen CSV prediction files ([test_predictions.csv](../reports/berturk/test_predictions.csv), `reports/ablations/berturk_uncased_tier1_predictions.csv`, `reports/ablations/distilberturk_cased_tier1_predictions.csv`) against `data/processed/test.parquet`.

| Model | Acc | Macro-F1 | Clean P / R / F1 | Toxic P / R / F1 | AP (CSV 4dp / JSON raw) | ROC-AUC (CSV / JSON) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---|---|---:|---:|---|
| **TF-IDF Word+Char (C=10)** | 0.9393 | 0.9393 | `0.9255 / 0.9521 / 0.9386` | `0.9532 / 0.9271 / 0.9400` | `0.9856 / 0.9862` | `0.9850 / 0.9851` | `[[3939, 198], [317, 4031]]` |
| **BERTurk Cased** | 0.9655 | 0.9654 | `0.9793 / 0.9492 / 0.9640` | `0.9531 / 0.9809 / 0.9668` | `0.9854 / 0.9854` | `0.9906 / 0.9906` | `[[3927, 210], [83, 4265]]` |
| **BERTurk Uncased** | 0.9679 | 0.9679 | `0.9622 / 0.9724 / 0.9673` | `0.9735 / 0.9637 / 0.9686` | `0.9938 / 0.9947` | `0.9943 / 0.9946` | `[[4023, 114], [158, 4190]]` |
| **DistilBERTurk Cased** | 0.9583 | 0.9583 | `0.9566 / 0.9579 / 0.9572` | `0.9599 / 0.9586 / 0.9593` | `0.9921 / 0.9925` | `0.9921 / 0.9921` | `[[3963, 174], [180, 4168]]` |

- **Terminology Correction (`AP` vs `PR-AUC`):** Saved JSON artifacts store `average_precision_score` under the key `"pr_auc"`. These values represent **Average Precision (AP)**, not trapezoidal PR-AUC, and are referred to strictly as AP throughout this audit.
- **CSV Rounding Discrepancy:** Recomputing continuous ranking scores (`average_precision_score`, `roc_auc_score`) from saved 4-decimal CSV probabilities produces `0.0001–0.0009` differences vs. JSON metrics computed on unrounded floats (e.g., TF-IDF AP `0.9856` vs `0.9862`; Uncased AP `0.9938` vs `0.9947`). All discrete counts and Macro-F1 values match 100%.
- **Source-Group Tier 1 Macro-F1:** On `native_twitter` (`n=4,916`), TF-IDF=`0.9373`, Cased BERTurk=`0.9620`, Uncased BERTurk=`0.9670`, DistilBERTurk=`0.9525`. On `jigsaw` (`n=3,560`), TF-IDF=`0.9397`, Cased BERTurk=`0.9688`, Uncased BERTurk=`0.9681`, DistilBERTurk=`0.9648`. On `other_sources` (`n=9`), all 4 models score `1.0000` (insufficient sample size for domain claims).

**Tier 1 Paired Bootstraps ($B = 10,000$, seed `42`):**
- `berturk_cased - tfidf`: $\Delta = +0.0261$, 95% CI `[+0.0207, +0.0317]`, SE `0.0028`, `k_nonpos = 0`, one-sided Laplace $p = 0.0001$ (passes both statistical significance and strict $\text{CI}_{\text{lower}} \ge 0.020$ practical significance).
- `berturk_uncased - berturk_cased`: $\Delta = +0.0025$, 95% CI `[-0.0015, +0.0065]`, SE `0.0020`, `k_nonpos = 1,069`, Laplace $p = 0.1070$ (not statistically significant).
- `distilberturk_cased - berturk_cased`: $\Delta = -0.0072$, 95% CI `[-0.0113, -0.0029]`, SE `0.0021`, `k_nonpos = 9,995`, Laplace $p = 0.9995$ (statistically lower than Cased BERTurk, magnitude $< 0.020$).

---

### A2. Tier 2 Classification (`N = 300`: `283` Consensus, `17` Disputed)

Recomputed directly from `data/tier2/tier2_locked.parquet` joined on `record_id` to `reports/tier2/tfidf_tier2_predictions.csv`, `reports/tier2/berturk_tier2_predictions.csv`, `reports/ablations/berturk_uncased_tier2_predictions.csv`, and `reports/ablations/distilberturk_cased_tier2_predictions.csv`:

#### Binary Diagnostic Contrasts
| Contrast (`n`, Clean / Toxic) | TF-IDF Macro-F1 (Acc) | BERTurk Cased Macro-F1 (Acc) | Uncased BERTurk Macro-F1 (Acc) | DistilBERTurk Cased Macro-F1 (Acc) |
|---|---:|---:|---:|---:|
| `consensus_overall` (`283`, `95 / 188`) | `0.5046` (`0.5053`) | **`0.5711`** (`0.5724`) | `0.5002` (`0.5018`) | `0.5143` (`0.5159`) |
| `implicit_vs_hard_negative` (`148`, `55 / 93`) | **`0.2903`** (`0.3176`) | `0.2730` (`0.2905`) | `0.2387` (`0.2838`) | `0.2477` (`0.2973`) |
| `sarcasm_vs_hard_negative` (`91`, `55 / 36`) | **`0.4106`** (`0.4835`) | `0.3897` (`0.4396`) | `0.3616` (`0.4615`) | `0.3944` (`0.4945`) |
| `explicit_vs_easy_clean` (`133`, `40 / 93`) | `0.7166` (`0.7218`) | **`0.8848`** (`0.8947`) | `0.7461` (`0.7519`) | `0.7532` (`0.7594`) |

- **Consensus Overall Details:** BERTurk Cased `P0=0.4244, R0=0.7684, F1_0=0.5468; P1=0.8018, R1=0.4734, F1_1=0.5953`, `CM=[[73, 22], [99, 89]]`, AP `0.8041 (CSV) / 0.8078 (JSON)`, ROC `0.7141 (CSV) / 0.7118 (JSON)`. TF-IDF `P0=0.3869, R0=0.8105, F1_0=0.5238; P1=0.7857, R1=0.3511, F1_1=0.4853`, `CM=[[77, 18], [122, 66]]`, AP `0.7960 (CSV) / 0.7961 (JSON)`, ROC `0.6888 / 0.6889`.
- **Single-Class & Ambiguous Slices (`N = 300` Population Check):**
  - `implicit_toxic` (`n=93`, gold `1`): TF-IDF `9/93` (`0.0968`), Cased BERTurk `10/93` (`0.1075`), Uncased `3/93` (`0.0323`), Distil `3/93` (`0.0323`).
  - `sarcasm_toxic` (`n=36`, gold `1`, subset intersecting `implicit_toxic` / `mixed_implicit_toxic`): TF-IDF `6/36` (`0.1667`), Cased BERTurk `7/36` (`0.1944`), Uncased `3/36` (`0.0833`), Distil `4/36` (`0.1111`).
  - `explicit_toxic` (`n=93`, gold `1`): TF-IDF `57/93` (`0.6129`), Cased BERTurk `79/93` (`0.8495`), Uncased `60/93` (`0.6452`), Distil `61/93` (`0.6559`).
  - `hard_negative_clean` (`n=55`, gold `0`): TF-IDF `38/55` (`0.6909`), Cased BERTurk `33/55` (`0.6000`), Uncased `39/55` (`0.7091`), Distil `41/55` (`0.7455`).
  - `easy_clean` (`n=40`, gold `0`): TF-IDF `39/40` (`0.9750`), all three BERT models `40/40` (`1.0000`).
  - `ambiguous_slice` (`n=17` disputed rows): TF-IDF predicts toxic `3/17` (mean prob `0.2836`); Cased BERTurk predicts toxic `0/17` (mean prob `0.0009`); Uncased predicts toxic `0/17` (mean prob `0.0002`); Distil predicts toxic `1/17` (mean prob `0.0595`). Notice that `2` consensus rows carry `primary_slice = mixed_implicit_toxic`, completing `93 + 93 + 55 + 40 + 2 = 283` consensus + `17` disputed = `300`.

---

### A3. Statistical Audit & Practical-Significance Gate

Audit of [bootstrap.py](../src/toxicity_detection/evaluation/bootstrap.py), [tier2_eval.py](../src/toxicity_detection/evaluation/tier2_eval.py), and [tier2_paired_bootstrap.json](../reports/tier2/tier2_paired_bootstrap.json):
- **Resampling design:** Paired nonparametric bootstrap at the utterance (`record_id`) level, $B = 10,000$ resamples, `seed = 42`, non-stratified sampling over identical paired prediction arrays filtered to each contrast subset, 95% percentile CIs (`[2.5%, 97.5%]`), and one-sided Laplace add-one $p = (k + 1) / (B + 1)$ where $k$ counts bootstrap replicates with $\Delta \le 0$. Zero non-positive replicates produce $p = 1/10001 \approx 0.0001$.

| Contrast (BERTurk Cased vs. TF-IDF) | $n$ | $\Delta$ Macro-F1 | 95% CI | SE | $k_{\le 0}$ | Laplace $p$ | Practical Gate ($\text{CI}_{\text{lower}} \ge 0.020$) |
|---|---:|---:|---|---:|---:|---:|---|
| `consensus_overall` | 283 | `+0.0665` | `[+0.0189, +0.1150]` | `0.0243` | 25 | `0.0026` | **FAILS strict CI gate** (`+0.0189 < +0.020`) |
| `implicit_vs_hard_negative` | 148 | `-0.0173` | `[-0.0886, +0.0541]` | `0.0364` | 6,916 | `0.691631` | **Inconclusive** |
| `sarcasm_vs_hard_negative` | 91 | `-0.0209` | `[-0.0981, +0.0579]` | `0.0398` | 7,024 | `0.702430` | **Inconclusive** |
| `explicit_vs_easy_clean` | 133 | `+0.1682` | `[+0.1096, +0.2343]` | `0.0320` | 0 | `0.0001` | **PASSES** |

**Required Scientific Interpretation:**
1. **`implicit_vs_hard_negative` ($\Delta = -0.0173$, 95% CI `[-0.0886, +0.0541]`, $p = 0.6916$):** Neither statistically significant superiority nor statistically significant inferiority is established. With only $n=148$ items (`SE = 0.0364`), confidence intervals span nearly 14.3 F1 points, and **both** models perform poorly (~10–11% toxic recall on implicit items vs. ~60–69% hard-negative specificity).
2. **`consensus_overall` (`both_criteria_met` bug):** While $p=0.0026$ confirms a statistically positive difference driven almost entirely by `explicit_vs_easy_clean` (`+0.1682`), [bootstrap.py](../src/toxicity_detection/evaluation/bootstrap.py) checks `exceeds_practical_threshold = obs_delta >= delta_min` rather than `ci_lower >= delta_min`, wrongly setting `"both_criteria_met": true`. Under the strict CI lower-bound rule (`+0.0189 < +0.020`), `consensus_overall` **does not pass** the practical-significance gate.

---

## PART B — Explainability Audit

Verified directly across `reports/tier2/xai/partition_shap_attributions.jsonl`, `reports/tier2/xai/integrated_gradients_attributions.jsonl`, `reports/tier2/xai/input_x_gradient_attributions.jsonl`, [faithfulness_summary.json](../reports/tier2/xai/faithfulness_summary.json), [xai_runtime_metadata.json](../reports/tier2/xai/xai_runtime_metadata.json), and [faithfulness.py](../src/toxicity_detection/explainability/faithfulness.py):

1. **Coverage (300/300):** All three attribution files contain exact 1-to-1 coverage of all `300` locked `record_id` values.
2. **Identical Surface Words & Offsets:** All three methods use `character_offset_v1` surface-word segmentation (`words`, `char_spans`, `eligible_indices`) with 0 discrepancies across all 300 items.
3. **Identical Random-Baseline Eligibility:** `evaluate_random_baseline_faithfulness()` selects $k$ words strictly without replacement from the exact `eligible_indices` (non-empty alphanumeric surface words) per example.
4. **Random Trials & Seed:** Fixed at **`n_random_trials = 20`** with deterministic `seed = 42`.
5. **Fractional & Fixed-$k$ Perturbations:** Computed across top-`{10%, 20%, 30%}` (fractional) and top-`{1, 2, 3}` (fixed-$k$) most positively attributed surface words toward the predicted/toxic probability target.
6. **Comprehensiveness & Sufficiency Definitions & Signs:** Masked perturbation replaces selected surface words in full (`[MASK]`) via exact character offsets (`Comprehensiveness = P(x) - P(x \setminus \text{top}_k)`, higher is better; `Sufficiency = P(x) - P(\text{top}_k)`, lower is better). Recomputed sums/means match `faithfulness_summary.json` identically.
7. **Aggregation Denominators:** Unweighted means across `n=300` (`all_300`), `n=283` (`consensus_283`), `n=93` (`implicit_toxic`, `explicit_toxic`), `n=36` (`sarcasm_toxic`), and `n=55` (`hard_negative_clean`).
8. **Masked/Unmasked Probability Consistency:** All faithfulness forward passes evaluate masked/kept inputs cleanly on the identical frozen `dbmdz/bert-base-turkish-cased` model (`baseline_references.faithfulness_perturbation = "[MASK]"`).
9. **BF16 vs. FP32 Numerical Precision:** Across all 300 records, `max |P_BF16(SHAP) - P_FP32(IG)| = 0.024461`, `mean = 0.000517`, **0 binary label flips** (`0/300`); `max |P_FP32(IG) - P_FP32(IxG)| = 0.000000`. Precision differences are negligible for discrete decisions and small relative to `0.09–0.28` AOPC gaps.
10. **IG Completeness Error (`mean = 0.11139`):** Recomputed across 300 items: `min = 0.00000`, `median = 0.04309`, `mean = 0.11139`, `p95 = 0.40841`, `max = 1.51722`. Note that 32-step `[PAD]`-baseline IG does not converge identically on sharp logit transitions (`p95 > 0.40`), explaining why Partition SHAP (`[MASK]`) outperforms IG in perturbation faithfulness.
11. **20-Trial Random Baseline + Bootstrap Uncertainty:** `evaluate_random_baseline_faithfulness()` averages the 20 random draws per utterance first, then `compare_xai_methods_bootstrap()` resamples the resulting $N$ per-item scores ($B=10,000$). Thus reported CIs reflect **item-level sampling variance** with reduced within-item Monte Carlo noise from 20 trials, rather than a nested two-stage hierarchical bootstrap over trial draws.

### Faithfulness Results (`all_300` vs. `consensus_283`)
| Method | `all_300` Comp (Frac / Fixed) | `all_300` Suff (Frac / Fixed) | `consensus_283` Comp (Frac / Fixed) | `consensus_283` Suff (Frac / Fixed) |
|---|---:|---:|---:|---:|
| **Partition SHAP** (`[MASK]`) | **`0.3968` / `0.4081`** | **`0.0068` / `0.0050`** | **`0.4132` / `0.4236`** | **`0.0071` / `0.0051`** |
| **Integrated Gradients** (`[PAD]`) | `0.3032` / `0.3116` | `0.0560` / `0.0566` | `0.3208` / `0.3288` | `0.0585` / `0.0592` |
| **Input × Gradient** (local) | `0.1424` / `0.1438` | `0.2339` / `0.2342` | `0.1509` / `0.1525` | `0.2440` / `0.2444` |
| **Random Baseline** (`20 trials, seed 42`) | `0.1128` / `0.1207` | `0.2785` / `0.2730` | `0.1183` / `0.1264` | `0.2903` / `0.2845` |

- On `all_300`, Partition SHAP beats Random Baseline by `+0.2840` Comp frac (`[+0.2490, +0.3185]`, $p=0.0001$) and `-0.2717` Suff frac (`[-0.3011, -0.2414]`, $p=0.0001$), and exceeds IG by `+0.0937` Comp frac (`[+0.0683, +0.1208]`, $p=0.0001$).
- **Interpretation Boundary (`human_rationale_spans_available: false`):** Because `tier2_manifest.json` marks the Tier 2 items as `llm_drafted_synthetic_diagnostic_stress_test` without human rationale spans, these results demonstrate **intrinsic model faithfulness only**. They do **not** evaluate plausibility or alignment with human attack rationales.

---

## PART C — Architecture Ablation Audit

Verified against `models/*/selected_model/{config,tokenizer_config}.json` and [ablation_summary.json](../reports/ablations/ablation_summary.json):

| Property | BERTurk Cased (Primary) | BERTurk Uncased | DistilBERTurk Cased |
|---|---|---|---|
| **Model ID** | `dbmdz/bert-base-turkish-cased` | `dbmdz/bert-base-turkish-uncased` | `dbmdz/distilbert-base-turkish-cased` |
| **Revision** | `b6e1de16c983e0f2c70664591ea3f22810072608` | `6cb8cd880acc872c83bc4c17a9c18373e29121a9` | `7428562b0b69593fd3b2e373a9e33d87a84b761f` |
| **Parameters** | `110,617,346` (12 layers) | `110,618,882` (12 layers) | `68,090,114` (6 layers; `seq_classif_dropout=0.2`) |
| **Tokenizer Behavior** | `do_lower_case=False` (preserves case & Turkish diacritics) | `do_lower_case=True, strip_accents=None` (**strips diacritics:** `İŞBİRLİĞİ Iğdır çğöşü` $\to$ `is bir ligi ig dır c gos u`) | `do_lower_case=False` |
| **Selected Epoch / Refit** | Epoch 4 (seed `42`, `lr=2e-5`, `max_len=128`, `bs=32`), refit on `76,381` | Epoch 4, identical hyperparameters, refit on `76,381` | Epoch 4, identical hyperparameters, refit on `76,381` |
| **Tier 1 Macro-F1 (`N=8,485`)** | `0.9654` | **`0.9679`** ($\Delta=+0.0025$, $p=0.1070$) | `0.9583` ($\Delta=-0.0072$, $p=0.9995$) |
| **Tier 2 `consensus_overall` (`n=283`)** | **`0.5711`** | `0.5002` ($\Delta=-0.0709$, `[-0.1109, -0.0323]`, $p=0.0004$) | `0.5143` ($\Delta=-0.0567$, `[-0.0981, -0.0157]`) |
| **Tier 2 `explicit_vs_easy_clean` (`n=133`)** | **`0.8848`** | `0.7461` ($\Delta=-0.1387$, `[-0.1989, -0.0861]`) | `0.7532` |
| **Tier 2 `implicit_vs_hard_negative` (`n=148`)** | `0.2730` | `0.2387` ($\Delta=-0.0342$, `[-0.0872, +0.0156]`) | `0.2477` |

- **Scientific Confounder Warning:** On Tier 1, `berturk_uncased` slightly outperforms `berturk_cased` (`+0.0025`, non-significant), whereas on Tier 2 it drops significantly (`-0.0709`, driven mainly by `explicit_vs_easy_clean` dropping `-0.1387` and `implicit_toxic` recall dropping from `10/93` to `3/93`). Because `berturk_uncased` uses **a separate pretrained checkpoint** and **strips Turkish diacritics (`ç, ğ, ö, ş, ü` and `İ/I`)**, this drop cannot be attributed solely to orthographic casing.

---

## PART D — Error Analysis Verification & Prevalence Warning

Verified `reports/tier2/berturk_tier2_errors_40.csv` against `reports/tier2/berturk_tier2_predictions.csv`:
- **Integrity:** All `40` records match `berturk_tier2_predictions.csv` 40/40 (`29 FN, 11 FP`; `28 shared_error, 12 berturk_introduced_error`), sampled deterministically from the `121` total consensus errors (`99 FN, 22 FP`; `106 shared, 15 introduced`).
- **Prevalence Warning (Sample vs. Full 121-Error Population):** The 40-error sample uses fixed category quotas rather than proportional prevalence weights:
  - `fn_missed_implicit_nonsarcastic`: `12` sampled (`30.0%`) vs **`54 / 121` (`44.6%`)** in full error population (`49` shared, `5` intro)
  - `fn_missed_sarcastic_toxicity`: `10` sampled (`25.0%`) vs **`29 / 121` (`24.0%`)** (`28` shared, `1` intro)
  - `fn_missed_explicit_toxicity`: `5` sampled (`12.5%`) vs **`14 / 121` (`11.6%`)** (`14` shared, `0` intro)
  - `fn_missed_mixed_implicit`: `2` sampled (`5.0%`) vs **`2 / 121` (`1.7%`)** (`2` shared, `0` intro)
  - `fp_hard_negative_lexical_or_topic_trigger`: `11` sampled (`27.5%`) vs **`22 / 121` (`18.2%`)** (`13` shared, `9` intro)
- **Qualitative Blind Review Worksheet Ready:** Prepared in `data/annotation_review/error_review_40.csv` with `human_review_status` initially `pending` and ready for independent human error inspection **after** completing the 300-row blind human annotations.

---

## PART F — Bibliography Verification, Archive Audit & Reproduction Checklist

### F1. Archive & Manifest Verification (`gpu_handoff_results.tar.gz`)
- **Archive SHA-256:** `f23b654883adef044bfbc1c9f5bbc88087c034d1d1df85446b8cabf3ac414b90` (`46` archive files including `reports/gpu_handoff_manifest.json`).
- **Manifest Verification:** All `45` files listed in [gpu_handoff_manifest.json](../reports/gpu_handoff_manifest.json) (`9.90 MB` uncompressed) passed independent SHA-256 verification. Zero `.parquet`, `.safetensors`, `.joblib`, or `.venv` directories were included.
- **Note on Path Strings:** `data/tier2/tier2_manifest.json` contains `<teammate-host-path>/...` metadata path strings from the teammate's preparation pass; actual runtime data in this workspace uses `data/tier2/tier2_locked.parquet` (SHA-256 `ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb`).

### F2. Reproducibility Verification Commands
```bash
uv run pytest -v
uv run ruff check scripts/evaluate_human_annotations.py
uv run python scripts/evaluate_human_annotations.py --a1 <a1.csv> --a2 <a2.csv>
```

### F3. Paper Bibliography Verification Checklist (From Phase 0 Audit Section 10)
Before drafting the final IEEE Access paper, every external citation must be verified directly against primary bibliographic metadata (DOI/arXiv/ACL Anthology). Status tracked from [final_evidence_audit.md](../docs/final_evidence_audit.md):

| Citation Tag | Proposed Work / Topic | Verification Status | Required Paper-Drafting Action |
|---|---|---|---|
| `Schweter 2020` | BERTurk (`dbmdz/bert-base-turkish-cased` / `uncased` / `distilberturk`) | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Confirm exact Zenodo/GitHub citation metadata (`10.5281/zenodo.3770924` or current release) before citing. |
| `Çöltekin 2020` | OffensEval-TR / Turkish offensive language corpus | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Confirm exact LREC/ACL Anthology citation & author list. |
| `Lundberg & Lee 2017` | SHAP (NeurIPS 2017) | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Confirm exact NeurIPS proceedings pages/title. |
| `Sundararajan et al. 2017` | Integrated Gradients (Axiomatic Attribution, ICML 2017) | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Confirm exact ICML proceedings metadata. |
| `DeYoung et al. 2020` | ERASER benchmark (Comprehensiveness & Sufficiency) | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Confirm exact ACL 2020 pages/authors. |
| `Salles et al. 2025` | Proposal/background reference | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Verify publication venue, DOI, and exact claims in primary PDF. |
| `Mahmud et al. 2024` | Proposal/background reference | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Verify publication venue, DOI, and exact claims in primary PDF. |
| `Bilgin & Bekar 2025` | Turkish offensive/toxicity related work | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Verify bibliographic record; remove if unverified or unavailable. |
| `Gökdeniz & Canbay 2025` | Turkish offensive/toxicity related work | **UNVERIFIED BIBLIOGRAPHIC ENTRY** | Verify bibliographic record; remove if unverified or unavailable. |

> **Strict Citation Policy:** No paper draft may cite any reference from memory without verified primary metadata.
