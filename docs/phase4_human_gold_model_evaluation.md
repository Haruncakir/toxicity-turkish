# Phase 4 — Frozen Model Evaluation Against Human-Adjudicated Gold

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Machine-Readable Outputs:** [model_metrics.json](../reports/human_gold/model_metrics.json) | [slice_metrics.json](../reports/human_gold/slice_metrics.json) | [paired_bootstrap.json](../reports/human_gold/paired_bootstrap.json)  
**Evaluation Script:** [run_phase4_human_gold_eval.py](../scripts/run_phase4_human_gold_eval.py)

> **Research Boundary:** All four frozen models were trained strictly on Tier 1 broad toxicity data and joined cleanly to `tier2_human_adjudicated.csv` by `record_id`. Thresholds and checkpoints were never tuned on human gold labels. Average Precision (`average_precision_score`) is reported strictly as **AP**, not trapezoidal PR-AUC.

---

## 1. Overall Performance (`all_300` vs. Sensitivity `N = 292`)

| Population | Model | Acc | Macro-F1 | Clean P / R / F1 | Toxic P / R / F1 | AP | ROC-AUC | `[[TN, FP], [FN, TP]]` |
|---|---|---:|---:|---|---|---:|---:|---|
| **All 300** (`105 / 195`) | **TF-IDF Word+Char** | 0.5067 | 0.5049 | `0.3991 / 0.8095 / 0.5346` | `0.7701 / 0.3436 / 0.4752` | 0.7768 | 0.6665 | `[[85, 20], [128, 67]]` |
| | **BERTurk Cased** | **0.5733** | **0.5732** | `0.4392 / 0.7905 / 0.5646` | `0.8018 / 0.4564 / 0.5817` | 0.7972 | 0.7153 | `[[83, 22], [106, 89]]` |
| | **BERTurk Uncased** | 0.5067 | 0.5029 | `0.4027 / 0.8476 / 0.5460` | `0.7975 / 0.3231 / 0.4599` | **0.7996** | **0.7242** | `[[89, 16], [132, 63]]` |
| | **DistilBERTurk Cased** | 0.5233 | 0.5200 | `0.4136 / 0.8667 / 0.5600` | `0.8250 / 0.3385 / 0.4800` | 0.7844 | 0.7095 | `[[91, 14], [129, 66]]` |
| **Sensitivity `N = 292`** (`97 / 195`) | **TF-IDF Word+Char** | 0.5000 | 0.4992 | `0.3816 / 0.8144 / 0.5197` | `0.7882 / 0.3436 / 0.4786` | 0.7927 | 0.6764 | `[[79, 18], [128, 67]]` |
| | **BERTurk Cased** | **0.5616** | **0.5606** | `0.4144 / 0.7732 / 0.5396` | `0.8018 / 0.4564 / 0.5817` | 0.8004 | 0.7012 | `[[75, 22], [106, 89]]` |
| | **BERTurk Uncased** | 0.4932 | 0.4912 | `0.3803 / 0.8351 / 0.5226` | `0.7975 / 0.3231 / 0.4599` | **0.8070** | **0.7199** | `[[81, 16], [132, 63]]` |
| | **DistilBERTurk Cased** | 0.5103 | 0.5086 | `0.3915 / 0.8557 / 0.5372` | `0.8250 / 0.3385 / 0.4800` | 0.7903 | 0.7030 | `[[83, 14], [129, 66]]` |

*Sensitivity excludes the 8 records where adjudicated `interpretation_category = ambiguous` OR `annotator_confidence = low` (all 8 had best-effort clean `label_binary = 0`).*

---

## 2. Human-Defined Single-Class Slices & Binary Contrasts (Part B2)

Single-class detection recall / false-positive rate (Macro-F1 is omitted for one-class subsets):

| Human Slice | $n$ | Metric Reported | TF-IDF | BERTurk Cased | Uncased BERTurk | DistilBERTurk |
|---|---:|---|---:|---:|---:|---:|
| `explicit_attacks` | 93 | Toxic detection recall | 0.5914 (`55/93`) | **0.8387** (`78/93`) | 0.6344 (`59/93`) | 0.6344 (`59/93`) |
| `toxic_implicit_attacks` (`lb=1 & imp=1`) | 102 | Toxic detection recall | **0.1176** (`12/102`) | 0.1078 (`11/102`) | 0.0392 (`4/102`) | 0.0686 (`7/102`) |
| `toxic_targeted_implicit` (`lb=1 & th=1 & imp=1`) | 102 | Toxic detection recall | **0.1176** (`12/102`) | 0.1078 (`11/102`) | 0.0392 (`4/102`) | 0.0686 (`7/102`) |
| `toxic_sarcastic` (`lb=1 & sar=1`) | 49 | Toxic detection recall | **0.2041** (`10/49`) | 0.1429 (`7/49`) | 0.0816 (`4/49`) | 0.1020 (`5/49`) |
| `hard_negative_clean` (`lb=0 & hn=1`) | 50 | False positive rate (`1 - Spec.`) | 0.3200 (`16/50`) | 0.4200 (`21/50`) | 0.3000 (`15/50`) | **0.2600** (`13/50`) |
| `harmless_sarcasm` *(small $n$)* | 5 | False positive rate | 0.0000 (`0/5`) | 0.0000 (`0/5`) | 0.0000 (`0/5`) | 0.0000 (`0/5`) |
| `easy_clean` | 47 | False positive rate | 0.0426 (`2/47`) | **0.0213** (`1/47`) | **0.0213** (`1/47`) | **0.0213** (`1/47`) |
| `ambiguous` *(best-effort clean `0`)* | 8 | False positive rate | 0.2500 (`2/8`) | **0.0000** (`0/8`) | **0.0000** (`0/8`) | **0.0000** (`0/8`) |

*(Note: `harmless_sarcasm` ($n=5$) and `ambiguous` ($n=8$) are too small for standalone statistical claims. Uncased vs. Cased BERTurk remains confounded by separate pretraining checkpoints and Turkish diacritic stripping.)*

Paired Binary Contrasts:

| Contrast ($n$, Clean / Toxic) | TF-IDF Macro-F1 (Acc) | BERTurk Cased Macro-F1 (Acc) | Uncased Macro-F1 | DistilBERTurk Macro-F1 |
|---|---:|---:|---:|---:|
| `human_implicit_vs_hard_negative` (`152`, `50 / 102`) | **0.2877** (`0.3026`) | 0.2527 (`0.2632`) | 0.2243 | 0.2607 |
| `human_sarcastic_attacks_vs_hard_negative` (`97`, `50 / 47`) | **0.3891** (`0.4330`) | 0.3082 (`0.3505`) | 0.3005 | 0.3301 |
| `human_explicit_vs_easy_clean` (`140`, `47 / 93`) | 0.7128 (`0.7143`) | **0.8794** (`0.8857`) | 0.7478 | 0.7478 |

---

## 3. Paired Bootstrap Statistical Comparisons (Part B3)

One-sided superiority hypothesis $H_1: \Delta \text{Macro-F1} = \text{Macro-F1}(\text{Model A}) - \text{Macro-F1}(\text{Model B}) > 0$, using $B = 10,000$ paired resamples (`seed = 42`), 95% percentile CI, Laplace $p = (k_{\le 0} + 1)/(B + 1)$, and strict practical threshold $\text{CI}_{\text{lower}} \ge 0.020$:

| Comparison & Population | $n$ | $\Delta$ Macro-F1 | 95% CI | SE | $k_{\le 0}$ | Laplace $p$ | Two-Sided Sig.? | Strict CI Practical Gate ($\ge 0.020$)? |
|---|---:|---:|---|---:|---:|---:|---|---|
| **BERTurk Cased vs. TF-IDF (`all_300`)** | 300 | **`+0.0683`** | `[+0.0225, +0.1144]` | 0.0235 | 26 | **0.0027** | **Yes** (`p=0.0052`) | **PASSES** (`+0.0225 >= 0.020`) |
| **BERTurk Cased vs. TF-IDF (Sensitivity `292`)** | 292 | `+0.0615` | `[+0.0148, +0.1085]` | 0.0237 | 39 | 0.0040 | **Yes** (`p=0.0078`) | **Fails** (`+0.0148 < 0.020`) |
| **BERTurk Cased vs. TF-IDF (`human_implicit_vs_hard_negative`)** | 152 | `-0.0350` | `[-0.0997, +0.0300]` | 0.0336 | 8,480 | 0.8480 | **No** (`p=0.3162`) | Fails (Inconclusive) |
| **BERTurk Cased vs. TF-IDF (`human_sarcastic_attacks_vs_hard_negative`)** | 97 | `-0.0809` | `[-0.1707, +0.0087]` | 0.0456 | 9,632 | 0.9632 | **No** (`p=0.0794`) | Fails (Inconclusive) |
| **BERTurk Cased vs. TF-IDF (`human_explicit_vs_easy_clean`)** | 140 | **`+0.1666`** | `[+0.1051, +0.2327]` | 0.0327 | 0 | **0.0001** | **Yes** (`p=0.0000`) | **PASSES** |
| **Uncased vs. Cased BERTurk (`all_300`)** | 300 | `-0.0702` | `[-0.1068, -0.0342]` | 0.0188 | 10,000 | 1.0000 | Yes (Cased > Uncased) | Fails |
| **DistilBERTurk vs. Cased BERTurk (`all_300`)** | 300 | `-0.0532` | `[-0.0934, -0.0143]` | 0.0205 | 9,957 | 0.9957 | Yes (Cased > Distil) | Fails |

### Scientific Conclusion on Model Performance
1. On overall human-gold classification (`all_300`), BERTurk Cased beats TF-IDF (`+0.0683`, $p = 0.0027$, passing strict CI practical gate `+0.0225 >= 0.020` on `all_300`, though dropping slightly below threshold to `+0.0148` under the `N=292` sensitivity filter).
2. However, **this overall gain comes entirely from explicit attacks vs. easy-clean items** (`+0.1666` Macro-F1; BERTurk recalls `83.9%` of explicit attacks vs. TF-IDF `59.1%`).
3. **On implicit attacks and sarcastic attacks vs. hard negatives — the core target of the original proposal research question — BERTurk does NOT improve over TF-IDF:** Macro-F1 is `0.2527` vs. `0.2877` ($\Delta = -0.0350$, CI `[-0.0997, +0.0300]`, $p = 0.8480$, detection recall only `10.78%` vs. `11.76%`) and `0.3082` vs. `0.3891` ($\Delta = -0.0809$, CI `[-0.1707, +0.0087]`, $p = 0.9632$). Neither superiority nor statistical inferiority is proven on implicit/sarcastic slices; instead, **both models trained only on broad Tier 1 toxicity fail severely on implicit and sarcastic attacks**.
