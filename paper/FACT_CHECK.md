# Evidence & Fact-Check Ledger (`paper/FACT_CHECK.md`)

**Project:** Explainable Turkish Implicit Toxicity Detection (Team 07 – TOXICITY)  
**Target Manuscript:** `paper/main.tex` (6–8 page IEEE conference format, Overleaf-ready, NOT locally compiled)  
**Verbatim Research Question:**  
> "Can a Turkish BERTurk classifier fine-tuned on offensive-language labels improve macro-F1 on a manually annotated, held-out set of implicitly targeted or sarcastic attacks over a TF-IDF + logistic-regression baseline, and do token-level SHAP explanations identify human-annotated attack cues?"

**Overall Research Answer:** **No** — under the pre-registered primary criteria ($\Delta\text{Macro-F1} \ge \Delta_{\min} = 0.020$ with paired bootstrap 95% $\text{CI}_{\text{lower}} \ge 0.020$ on implicit/sarcastic attacks, and token-level SHAP rationale overlap exceeding a matched random baseline across attack types), aggregate BERTurk improvements are concentrated on explicit attacks while failing to demonstrate any advantage over TF-IDF on implicit or sarcastic attacks, and SHAP rationale plausibility falls below the matched random baseline on implicit and sarcastic toxic subsets despite demonstrating strong intrinsic perturbation faithfulness.

---

## 1. Corpus Construction, Canonicalization, and Tier 1 Splits

| Claim / Fact | Verified Value | Exact Source File & Path | Verification Notes |
| :--- | :--- | :--- | :--- |
| Raw Overfit-GM Hugging Face corpus | 77,800 rows (`OVER=OTHER`: 37,663; `PROFANITY`: 18,252; `INSULT`: 10,777; `RACIST`: 10,163; `SEXIST`: 945; `is_toxic=1`: 40,137 / `0`: 37,663; sources: `told` 39,551, `jigsaw` 35,624, `bully` 2,525, `troff` 94, `offenseval` 6) | `data/metadata/dataset_inventory.json`, `docs/data/preprocessing_report.md` | Verified SHA-256 of raw CSV (`436aa925...`). |
| Raw Kaggle 6-class Turkish tweet corpus | 9,999 rows; ODbL license; `Tespit` column (`1` = clean, `0` = toxic, empirically inferred); raw combined = 87,799 | `data/metadata/dataset_inventory.json`, `docs/data/preprocessing_report.md` | Proposal originally cited 87,800 by rough addition without deduplication. |
| Canonicalization policy (Policy 4/5) | Unicode NFC -> collapse `\s+` to single ASCII space -> strip -> Turkish-aware lowercasing (`İ -> i`, `I -> ı`, `.lower()`); exact `text_raw` preserved | `docs/data/preprocessing_report.md`, `src/toxicity_detection/data/canonicalize.py` | Applied only for identity/deduplication key (`text_canonical`) & TF-IDF preprocessor; cased BERTurk consumes `text_raw`. |
| Deduplication, scam removal & quarantine | 87,799 raw -> 85,369 unique canonical union (111 HF internal + 71 Kaggle internal + 2,248 cross-dataset collisions removed) -> `-501` pure scam/fraud (`Dolandırıcılık`) Kaggle records -> `-2` cross-source conflicting canonical keys quarantined (4 physical rows: -1 HF, -1 Kaggle) -> **84,866** supervised records | `docs/data/preprocessing_report.md`, `reports/final/verified_results.json` | Quarantined keys excluded to prevent train/test label ambiguity. |
| Final Tier 1 class & source distribution | 41,376 clean (0) / 43,490 toxic (1) = **84,866** (`native_twitter`: 49,163 [21,584 clean / 27,579 toxic; `told` 39,461 + `kaggle_tweets` 7,178 + `bully` 2,524]; `jigsaw`: 35,603 [19,718 clean / 15,885 toxic]; `other_sources`: 100 [74 clean / 26 toxic; `troff` 94 + `offenseval` 6]) | `data/processed/*.parquet` crosstab, `docs/data/preprocessing_report.md` | Exact crosstab reproduced directly on processed parquet files. |
| Stratified Tier 1 partitions (75/15/10) | **Train:** 63,650 (31,032 clean / 32,618 toxic); **Val:** 12,731 (6,207 clean / 6,524 toxic); **Test:** 8,485 (4,137 clean / 4,348 toxic) | `data/processed/manifest.json` | Frozen test split (`native_twitter` 4,916 [2,158/2,758], `jigsaw` 3,560 [1,972/1,588], `other_sources` 9 [7/2]); physical SHA-256 `1c5408ba...`; membership SHA-256 `7bd973c2...`. |

---

## 2. Tier 1 Model Training, Classification Metrics, and Ablations (`N = 8,485` test split)

| Claim / Fact | Verified Value | Exact Source File & Path | Notes / Discrepancies |
| :--- | :--- | :--- | :--- |
| TF-IDF + Logistic Regression baseline config | Word `(1,2)` + `char_wb (3,5)` via `FeatureUnion`, `min_df=2`, `sublinear_tf=True`, L2 norm, Turkish lowercase preprocessor (`lowercase=False`), `LogisticRegression(C=10.0, solver="lbfgs", max_iter=1000, class_weight=None, random_state=42)`; refit on train+val? Validation search selected `Combined (C=10.0)` (`val_macro_f1 = 0.9387`, fit `28.56s`) | `src/toxicity_detection/models/tfidf_baseline.py`, `reports/baseline/validation_results.json` | Best word-only baseline was `Word (C=10.0)` (`0.9215` val Macro-F1). |
| TF-IDF Combined (`C=10.0`) Tier 1 test | Acc **0.9393**, Macro-F1 **0.9393**, Precision (clean/toxic) `0.9255`/`0.9532`, Recall `0.9521`/`0.9271`, CM `[[3939, 198], [317, 4031]]`, AP **0.9862** (`0.9856` from 4dp CSV), ROC-AUC **0.9851** (`0.9850` from 4dp CSV); `native_twitter` F1 `0.9373`, `jigsaw` F1 `0.9397` | `reports/baseline/test_results.json`, `reports/final/verified_results.json` | Reported strictly as Average Precision (`average_precision_score`), not trapezoidal PR-AUC; 4dp CSV rounding shifts AP by 0.0006. |
| BERTurk Cased (`dbmdz/bert-base-turkish-cased`) config & training | Rev `b6e1de16c983e0f2c70664591ea3f22810072608`, **110,618,882** parameters, 12 layers, `max_length=128`, `batch_size=32`, AdamW (`lr=2e-5`, `warmup_ratio=0.1`, `weight_decay=0.01`), `seed=42`; Stage 1 4 epochs (`val_macro_f1` ep1–4: `0.9485, 0.9572, 0.9625, 0.9660`; `~326 s/epoch`), Stage 2 full train+val refit (`76,381` samples, 4 epochs, `1515.07s`) | `src/toxicity_detection/models/berturk.py`, `models/berturk/selected_model/experiment_config.json`, `reports/berturk/training_history.json` | Parameter count measured directly from `model.safetensors`. |
| BERTurk Cased Tier 1 test | Acc **0.9655**, Macro-F1 **0.9654**, Precision `0.9793`/`0.9531`, Recall `0.9492`/`0.9809`, CM `[[3927, 210], [83, 4265]]`, AP **0.9854**, ROC-AUC **0.9906**; `native_twitter` F1 `0.9620`, `jigsaw` F1 `0.9688` | `reports/berturk/test_results.json`, `reports/berturk/source_slice_metrics.json`, `reports/final/verified_results.json` | Eval duration `10.46s`. |
| BERTurk Cased vs TF-IDF Tier 1 paired bootstrap (`B=10,000, seed=42`) | Overall $\Delta = \mathbf{+0.0261}$ `[+0.0207, +0.0317]` ($p < 10^{-4}$, passes strict gate $\text{CI}_{\text{lower}} \ge 0.020$); `jigsaw` $\Delta = +0.0291$ `[+0.0206, +0.0380]` (passes strict gate); `native_twitter` $\Delta = +0.0247$ `[+0.0175, +0.0320]` (statistically significant $>0$, but fails strict $\text{CI}_{\text{lower}} \ge 0.020$) | `reports/berturk/paired_bootstrap.json`, `reports/final/verified_results.json` | Note: `bootstrap.py` flagged `exceeds_practical_threshold=True` using `obs_delta >= 0.020` rather than strict `ci_lower >= 0.020`. Document explicitly! |
| BERTurk Uncased (`dbmdz/bert-base-turkish-uncased`) Tier 1 ablation | `110,618,882` params, `do_lower_case=True`, Stage 1 `1219.12s` (best val F1 `0.9635` at ep 4), refit `1418.88s` (`3103.1 MiB` peak VRAM); Test Acc **0.9679**, Macro-F1 **0.9679** `[0.9642, 0.9716]`, CM `[[4023, 114], [158, 4190]]`, AP **0.9938** (slice summary) / **0.9947** (overall report), ROC **0.9943**/**0.9946**; `native_twitter` F1 `0.9670`, `jigsaw` F1 `0.9681` | `reports/ablations/berturk_uncased_report.json`, `reports/ablations/ablation_summary.json`, `reports/final/verified_results.json` | Note confounders: Uncased differs in pretraining weights and diacritic normalization, not only orthographic casing. Also `overall` AP in `ablation_summary` (`0.9947`) vs 4dp CSV (`0.9938`) differs slightly (`<=0.0009`). |
| DistilBERTurk Cased (`dbmdz/distilbert-base-turkish-cased`) Tier 1 ablation | `68,090,114` params (6 layers), `do_lower_case=False`, Stage 1 `670.34s` (best val F1 `0.9567` at ep 4), refit `747.35s` (`1723.8 MiB` peak VRAM); Test Acc **0.9583**, Macro-F1 **0.9583** `[0.9539, 0.9625]`, CM `[[3963, 174], [180, 4168]]`, AP **0.9921**/**0.9925**, ROC **0.9921**; `native_twitter` F1 `0.9525`, `jigsaw` F1 `0.9648` | `reports/ablations/distilberturk_cased_report.json`, `reports/ablations/ablation_summary.json`, `reports/final/verified_results.json` | All `other_sources` (`n=9`) achieved `1.0` across all 4 models (`[[7,0],[0,2]]`). |

---

## 3. Tier 2 Benchmark Construction, Double Annotation, and Adjudication (`N = 300`)

| Claim / Fact | Verified Value | Exact Source File & Path | Verification Notes |
| :--- | :--- | :--- | :--- |
| Origin & disclosure | **300** locked Turkish sentences (`5–14` words, mean `7.90` words) originally drafted with AI assistance (ChatGPT) as a synthetic diagnostic stress test (`tier2_locked.parquet` SHA-256 `ad8af14a...`); AI-drafted dual perspectives had 283 binary consensus (`188` toxic / `95` clean) and 17 binary disagreements, with **no** human rationale spans prior to Phase 3/4 | `reports/final/verified_results.json`, `docs/phase4_human_gold_integrity_audit.md` | Must NOT be presented as naturally sampled Turkish tweets. |
| Independent blind double-annotation & schema hardening | Two annotators independently labeled all 300 blind randomized records across `label_binary`, `targeted_hostility`, `target_type`, `interpretation_category`, `is_implicit`, `is_sarcastic`, `is_hard_negative`, `has_*` flags, `rationale_spans_json` (char offsets `[start, end)`), and `annotator_confidence` (`low/medium/high`); 7 cross-field consistency invariants enforced; benchmark answer leakage removed from guidelines before annotation | `docs/phase3_1_annotation_package_audit.md`, `docs/phase3_2_annotation_consistency_audit.md`, `docs/phase4_human_gold_integrity_audit.md` | Exact SHA-256 integrity of `tier2_human_adjudicated.csv` = `f8ebafe8...17a427`. |
| Pre-adjudication inter-annotator agreement (`N=300`) | `label_binary`: **96.00%** ($\kappa = 0.9125$, 12 dis.); `targeted_hostility`: **95.33%** ($\kappa = 0.9006$, 14 dis.); `target_type`: **95.33%** ($\kappa = 0.9181$, 14 dis.); `is_implicit`: **96.00%** ($\kappa = 0.9104$, 12 dis.); `is_sarcastic`: **91.00%** ($\kappa = 0.6884$, 27 dis.); `is_hard_negative`: **95.67%** ($\kappa = 0.8427$, 13 dis.); `interpretation_category`: **85.00%** ($\kappa = 0.8117$, 45 dis.); `annotator_confidence`: **84.33%** (quadratic weighted $\kappa = 0.5662$, 47 dis.); `rationale_spans`: mean char Jaccard **0.96** (non-empty **0.94**), exact span match **0.96** (12 dis., 200 with any non-empty span) | `data/annotation_review/adjudication_v2/agreement_summary.json` | 50 unique records had at least one disagreement across the 14 fields (total 208 disputed field decisions resolved cleanly). |
| Final adjudicated Tier 2 human-gold distribution (`N=300`) | `label_binary`: **195** toxic (65.00%), **105** clean (35.00%). Exclusive `interpretation_category`: `explicit_attack` **93**, `implicit_attack` **55**, `sarcastic_attack` **47**, `easy_clean` **47**, `hard_negative_clean` **45**, `ambiguous` **8**, `harmless_sarcasm` **5**. Secondary flags: `is_implicit=1` **102** (all 55 `implicit_attack` + 47 `sarcastic_attack`), `is_sarcastic=1` **55** (47 `sarcastic_attack` + 2 `explicit_attack` + 5 `harmless_sarcasm` + 1 `ambiguous`), `is_hard_negative=1` **50** (45 `hard_negative_clean` + 5 `harmless_sarcasm`). `targeted_hostility`: `1=195` (`individual` 168, `social_group` 27), `0=97`, `unclear=8`. Confidence: `high=283, medium=9, low=8`. Sensitivity filter (`ambiguous OR low`) excludes **8** records -> **$N=292$** (195 toxic, 97 clean). **195/195** toxic records have valid non-empty human spans (247 spans total; 0/105 clean have spans). | `docs/phase4_human_gold_integrity_audit.md`, `reports/human_gold/human_gold_integrity.json` | Crucial distinction: `is_implicit=1` ($n=102$) includes both non-sarcastic implicit ($n=55$) and sarcastic attacks ($n=47$). `hard_negative_clean` ($n=50$) via `is_hard_negative=1 & label_binary=0` includes `5` `harmless_sarcasm` items. On 283 historical AI-consensus items, human adjudication changed 0 binary labels. |

---

## 4. Tier 2 Overall Classification Results (`N = 300` & Sensitivity `N = 292`)

| Model | Population | Acc | Macro-F1 | AP | ROC-AUC | CM `[[TN, FP], [FN, TP]]` | Source File |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| TF-IDF Combined (`C=10.0`) | All 300 (`105/195`) | 0.5067 | **0.5049** | 0.7768 | 0.6665 | `[[85, 20], [128, 67]]` | `reports/human_gold/model_metrics.json` |
| BERTurk Cased (primary) | All 300 (`105/195`) | 0.5733 | **0.5732** | 0.7972 | 0.7153 | `[[83, 22], [106, 89]]` | `reports/human_gold/model_metrics.json` |
| BERTurk Uncased (ablation) | All 300 (`105/195`) | 0.5067 | **0.5029** | 0.7996 | 0.7242 | `[[89, 16], [132, 63]]` | `reports/human_gold/model_metrics.json` |
| DistilBERTurk Cased (ablation) | All 300 (`105/195`) | 0.5233 | **0.5200** | 0.7844 | 0.7095 | `[[91, 14], [129, 66]]` | `reports/human_gold/model_metrics.json` |
| TF-IDF Combined (`C=10.0`) | Sensitivity 292 (`97/195`) | 0.5000 | **0.4992** | 0.7927 | 0.6764 | `[[79, 18], [128, 67]]` | `reports/human_gold/model_metrics.json` |
| BERTurk Cased (primary) | Sensitivity 292 (`97/195`) | 0.5616 | **0.5606** | 0.8004 | 0.7012 | `[[75, 22], [106, 89]]` | `reports/human_gold/model_metrics.json` |
| BERTurk Uncased (ablation) | Sensitivity 292 (`97/195`) | 0.4932 | **0.4912** | 0.8070 | 0.7199 | `[[81, 16], [132, 63]]` | `reports/human_gold/model_metrics.json` |
| DistilBERTurk Cased (ablation) | Sensitivity 292 (`97/195`) | 0.5103 | **0.5086** | 0.7903 | 0.7030 | `[[83, 14], [129, 66]]` | `reports/human_gold/model_metrics.json` |

---

## 5. Targeted Subgroup Comparisons & Single-Class Performance (Human Gold)

| Slice / Contrast | $N$ (Clean / Toxic) | TF-IDF Macro-F1 / Metric | BERTurk Cased | BERTurk Uncased | DistilBERTurk Cased | Source File |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `human_implicit_vs_hard_negative` (`is_implicit=1` vs `is_hard_negative=1 & lb=0`) | 152 (50 / 102) | F1 **0.2877** (Acc `0.3026`, AP `0.5797`, ROC `0.3867`) | F1 **0.2527** (Acc `0.2632`, AP `0.5528`, ROC `0.3222`) | F1 `0.2243` | F1 `0.2607` | `reports/human_gold/slice_metrics.json` |
| `human_sarcastic_attacks_vs_hard_negative` (`sarcastic_attack` vs `is_hard_negative=1 & lb=0`) | 97 (50 / 47) | F1 **0.3891** (Acc `0.4330`, AP `0.4108`, ROC `0.4002`) | F1 **0.3082** (Acc `0.3505`, AP `0.3944`, ROC `0.3760`) | F1 `0.3005` | F1 `0.3301` | `reports/human_gold/slice_metrics.json` |
| `human_explicit_vs_easy_clean` (`explicit_attack` vs `easy_clean`) | 140 (47 / 93) | F1 **0.7128** (Acc `0.7143`, AP `0.9576`, ROC `0.9214`) | F1 **0.8794** (Acc `0.8857`, AP `0.9849`, ROC `0.9796`) | F1 `0.7478` | F1 `0.7478` | `reports/human_gold/slice_metrics.json` |
| `explicit_attacks` Recall | 93 toxic | **0.5914** (`55/93`) | **0.8387** (`78/93`) | `0.6344` (`59/93`) | `0.6344` (`59/93`) | `reports/human_gold/slice_metrics.json` |
| `toxic_implicit_attacks` (`is_implicit=1`) Recall | 102 toxic | **0.1176** (`12/102`) | **0.1078** (`11/102`) | `0.0392` (`4/102`) | `0.0686` (`7/102`) | `reports/human_gold/slice_metrics.json` |
| `toxic_sarcastic` (`is_sarcastic=1 & lb=1`) Recall | 49 toxic | **0.2041** (`10/49`) | **0.1429** (`7/49`) | `0.0816` (`4/49`) | `0.1020` (`5/49`) | `reports/human_gold/slice_metrics.json` |
| `hard_negative_clean` FPR (Specificity) | 50 clean | **0.3200** (`16/50`, Spec `0.68`) | **0.4200** (`21/50`, Spec `0.58`) | `0.3000` (`15/50`) | `0.2600` (`13/50`) | `reports/human_gold/slice_metrics.json` |
| `easy_clean` FPR / `harmless_sarcasm` FPR / `ambiguous` Pred-Toxic Rate | 47 / 5 / 8 clean | `0.0426` (`2/47`) / `0.0` (`0/5`) / `0.2500` (`2/8`) | `0.0213` (`1/47`) / `0.0` (`0/5`) / `0.0` (`0/8`) | `0.0213` / `0.0` / `0.0` | `0.0213` / `0.0` / `0.0` | `docs/phase4_human_gold_model_evaluation.md` |

---

## 6. Paired Bootstrap Significance & Practical Threshold $\Delta_{\min} = 0.020$ (`B = 10,000, seed = 42`, Laplace $p = (k+1)/(B+1)$)

| Comparison | $N$ | $\Delta$ Macro-F1 | 95% CI | SE | $k_{\le 0}$ | One-sided $p$ | Two-sided $p$ | Strict CI Gate ($\text{CI}_{\text{low}} \ge 0.020$) | Source File |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| BERTurk Cased vs TF-IDF (`all_300`) | 300 | **+0.0683** | `[+0.0225, +0.1144]` | 0.0235 | 26 | 0.0027 | 0.0052 | **PASS** | `reports/human_gold/paired_bootstrap.json` |
| BERTurk Cased vs TF-IDF (`sensitivity_292`) | 292 | **+0.0615** | `[+0.0148, +0.1085]` | 0.0237 | 39 | 0.0040 | 0.0078 | **FAIL** ($\text{CI}_{\text{low}} < 0.020$) | `reports/human_gold/paired_bootstrap.json` |
| BERTurk Cased vs TF-IDF (`human_implicit_vs_hard_negative`) | 152 | **-0.0350** | `[-0.0997, +0.0300]` | 0.0336 | 8480 | 0.8480 | 0.3162 | **FAIL** (includes 0; no demonstrated advantage) | `reports/human_gold/paired_bootstrap.json` |
| BERTurk Cased vs TF-IDF (`human_sarcastic_attacks_vs_hard_negative`) | 97 | **-0.0809** | `[-0.1707, +0.0087]` | 0.0456 | 9632 | 0.9632 | 0.0794 | **FAIL** (includes 0; no demonstrated advantage) | `reports/human_gold/paired_bootstrap.json` |
| BERTurk Cased vs TF-IDF (`human_explicit_vs_easy_clean`) | 140 | **+0.1666** | `[+0.1051, +0.2327]` | 0.0327 | 0 | 0.0001 | 0.0000 | **PASS** | `reports/human_gold/paired_bootstrap.json` |
| BERTurk Uncased vs BERTurk Cased (`all_300`) | 300 | **-0.0702** | `[-0.1068, -0.0342]` | 0.0188 | 10000 | 1.0000 | 0.0000 | Negative (Uncased worse on explicit Tier 2) | `reports/human_gold/paired_bootstrap.json` |
| DistilBERTurk Cased vs BERTurk Cased (`all_300`) | 300 | **-0.0532** | `[-0.0934, -0.0143]` | 0.0205 | 9957 | 0.9957 | 0.0086 | Negative (Distil worse on Tier 2) | `reports/human_gold/paired_bootstrap.json` |

---

## 7. XAI Offset Alignment & Intrinsic Perturbation Faithfulness (`reports/tier2/xai/faithfulness_summary.json`)

**Important Structural Note:** Intrinsic faithfulness was computed during GPU Phase 2 (`B=10,000, seed=42`, `20` matched random trials per example, `[MASK]` whole-word replacement via `character_offset_v1`, `shap_max_evals=256`, `ig_steps=32`). `all_300` evaluates all 300 items; `consensus_283` and sub-slices (`explicit_toxic n=93`, `implicit_toxic n=93`, `sarcasm_toxic n=36`, `hard_negative_clean n=55`) correspond to the frozen Phase 2 AI-consensus stratification, NOT the subsequent Phase 4 human-gold category labels. Explicit baseline references: Partition SHAP (`[MASK]`), Integrated Gradients (`[PAD]`, mean completeness error `0.11139`), Input $\times$ Gradient (local gradient).

| Population / Slice ($N$) | Method | AOPC Comp (frac $\uparrow$) | AOPC Suff (frac $\downarrow$) | AOPC Comp (fixed $k \in \{1,2,3\}$ $\uparrow$) | AOPC Suff (fixed $k$ $\downarrow$) | SHAP vs Random Comp (frac $\Delta$, 95% CI, $p$) | Source File |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `all_300` ($N=300$) | Partition SHAP | **0.3968** | **0.0068** | **0.4081** | **0.0050** | `+0.2840` `[0.2490, 0.3185]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |
| `all_300` ($N=300$) | Integrated Gradients | 0.3032 | 0.0560 | 0.3116 | 0.0566 | IG vs Rand: `+0.1903` `[0.1565, 0.2241]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |
| `all_300` ($N=300$) | Input $\times$ Gradient | 0.1424 | 0.2339 | 0.1438 | 0.2342 | IxG vs Rand: `+0.0295` `[0.0008, 0.0580]`, $p=0.0211$ | `reports/tier2/xai/faithfulness_summary.json` |
| `all_300` ($N=300$) | Matched Random (20 trials) | 0.1128 | 0.2785 | 0.1207 | 0.2730 | Suff SHAP vs Rand: `-0.2717` `[-0.3011, -0.2414]` | `reports/tier2/xai/faithfulness_summary.json` |
| `consensus_283` ($N=283$) | SHAP / IG / IxG / Rand | **0.4132** / 0.3208 / 0.1509 / 0.1183 | **0.0071** / 0.0585 / 0.2440 / 0.2903 | **0.4236** / 0.3288 / 0.1525 / 0.1265 | **0.0051** / 0.0592 / 0.2444 / 0.2845 | `+0.2949` `[0.2589, 0.3315]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |
| `explicit_toxic` ($n=93$) | SHAP / IG / IxG / Rand | **0.7208** / 0.5383 / 0.2464 / 0.1965 | **0.0007** / 0.0945 / 0.4206 / 0.5139 | **0.7428** / 0.5618 / 0.2540 / 0.2196 | **-0.0055** / 0.0898 / 0.4137 / 0.4895 | `+0.5243` `[0.4715, 0.5752]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |
| `implicit_toxic` ($n=93$) | SHAP / IG / IxG / Rand | **0.2283** / 0.1699 / 0.0874 / 0.0664 | **0.0176** / 0.0546 / 0.1311 / 0.1452 | **0.2297** / 0.1633 / 0.0839 / 0.0646 | **0.0205** / 0.0627 / 0.1360 / 0.1538 | `+0.1618` `[0.1132, 0.2135]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |
| `sarcasm_toxic` ($n=36$) | SHAP / IG / IxG / Rand | **0.3071** / 0.2498 / 0.1315 / 0.1000 | **0.0203** / 0.0556 / 0.1461 / 0.1528 | **0.3166** / 0.2406 / 0.1226 / 0.0966 | **0.0208** / 0.0695 / 0.1466 / 0.1568 | `+0.2071` `[0.1205, 0.3010]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |
| `hard_negative_clean` ($n=55$) | SHAP / IG / IxG / Rand | **0.4976** / 0.4224 / 0.2003 / 0.1534 | **0.0046** / 0.0419 / 0.3148 / 0.3375 | **0.5035** / 0.4335 / 0.1953 / 0.1581 | **0.0004** / 0.0396 / 0.3200 / 0.3350 | `+0.3442` `[0.2589, 0.4268]`, $p=0.0001$ | `reports/tier2/xai/faithfulness_summary.json` |

---

## 8. Human-Gold SHAP Rationale Plausibility (`reports/human_gold/shap_plausibility.json`, $N=195$ toxic)

- **Protocol:** `character_offset_v1` surface words (`5–14` words/item, mean `7.90`); positive toxic-direction SHAP scores (`> 0`), sorted descending `(-score, idx)`, `k_eff = min(k, n_pos)` (17 rows have `< 3` positive words; sensitivity `unfiltered` rank agrees closely: overall `F1@3 = 0.5340` vs `0.4821`, $\Delta=+0.0519, p=0.0002$); `1,000` matched random trials/example (`seed=42`); `10,000` paired bootstraps. Human rationale word density: **68.85%** overall (`62.31%` explicit, `64.54%` implicit, `86.84%` sarcastic).

| Group ($n$) | Metric | SHAP Mean | Matched Random | $\Delta$ (95% CI) | One-Sided Laplace $p$ | Source File |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `overall_toxic` ($195$) | Token MAP | 0.8188 | 0.7672 | **+0.0517** `[+0.0268, +0.0767]` | 0.0001 | `reports/human_gold/shap_plausibility.json` |
| `overall_toxic` ($195$) | F1@1 / F1@2 / F1@3 | 0.2671 / 0.4350 / 0.5166 | 0.2145 / 0.3653 / 0.4676 | **+0.0526** / **+0.0697** / **+0.0490** | 0.0003 / 0.0001 / 0.0002 | `reports/human_gold/shap_plausibility.json` |
| `explicit_attack` ($93$) | Token MAP | 0.8705 | 0.7229 | **+0.1476** `[+0.1100, +0.1869]` | 0.0001 | `reports/human_gold/shap_plausibility.json` |
| `explicit_attack` ($93$) | F1@1 (Top-1 P) | 0.3987 (`0.9570`) | 0.2238 (`0.6190`) | **+0.1749** `[+0.1362, +0.2156]` | 0.0001 | `reports/human_gold/shap_plausibility.json` |
| `explicit_attack` ($93$) | F1@2 / F1@3 | 0.5599 / 0.6056 | 0.3761 / 0.4747 | **+0.1838** / **+0.1309** | 0.0001 / 0.0001 | `reports/human_gold/shap_plausibility.json` |
| `implicit_attack` ($55$) | Token MAP | 0.6786 | 0.7291 | **-0.0505** `[-0.0761, -0.0238]` | 0.9999 | `reports/human_gold/shap_plausibility.json` |
| `implicit_attack` ($55$) | F1@1 (Top-1 P) | 0.1167 (`0.4000`) | 0.1960 (`0.6419`) | **-0.0793** `[-0.1195, -0.0365]` | 0.9995 | `reports/human_gold/shap_plausibility.json` |
| `implicit_attack` ($55$) | F1@2 / F1@3 | 0.2881 / 0.3982 | 0.3374 / 0.4335 | **-0.0493** `[-0.0940, -0.0050]` / **-0.0354** `[-0.0731, +0.0036]` | 0.9848 / 0.9618 | `reports/human_gold/shap_plausibility.json` |
| `sarcastic_attack` ($47$) | Token MAP | 0.8808 | 0.8993 | **-0.0185** `[-0.0462, +0.0099]` | 0.9009 | `reports/human_gold/shap_plausibility.json` |
| `sarcastic_attack` ($47$) | F1@1 (Top-1 P) | 0.1826 (`0.7447`) | 0.2175 (`0.8695`) | **-0.0350** `[-0.0664, -0.0048]` | 0.9899 | `reports/human_gold/shap_plausibility.json` |
| `sarcastic_attack` ($47$) | F1@2 / F1@3 | 0.3598 / 0.4790 | 0.3765 / 0.4935 | **-0.0167** / **-0.0145** | 0.8375 / 0.8048 | `reports/human_gold/shap_plausibility.json` |

---

## 9. Error Analysis & Qualitative 40-Case Audit (`reports/human_gold/error_comparison.json` & `qualitative_error_review_summary.json`)

- **All-300 Human-Gold Error Overlap:** BERTurk Cased **128** errors (`42.7%`: 106 FN / 22 FP) vs TF-IDF **148** errors (`49.3%`: 128 FN / 20 FP); **112** shared errors, **16** BERTurk-only errors, **36** TF-IDF-only errors.
- **40-Case Reviewed Error Sample:** Fixed non-proportional quotas (`12 fn_missed_implicit_nonsarcastic`, `11 fp_hard_negative_lexical_or_topic_trigger`, `10 fn_missed_sarcastic_toxicity`, `5 fn_missed_explicit_toxicity`, `2 fn_missed_mixed_implicit`) drawn from the 121 AI-consensus BERTurk errors; conducted via AI-assisted, reviewer-directed protocol. Must NOT be reported as population prevalence.
  - `label_binary_defensible`: **40/40** yes.
  - Human-reviewed `hostility_mode`: `sarcastic` **15**, `none` **11** (`targeted_hostility=0`), `implicit` **9**, `explicit` **5**.
  - `auto_category_appropriate`: **35** yes, **5** no — all 5 corrected `fn_missed_implicit_nonsarcastic -> fn_missed_sarcastic_toxicity`.
  - `model_interaction`: **28** shared errors (`23 FN + 5 FP`), **12** BERTurk-introduced errors (`6 FN [4 sarcastic + 2 implicit caught by TF-IDF] + 6 FP`).
  - Confidence: **36** high, **4** medium (`3 implicit FN, 1 sarcastic FN`), **0** low.

---

## 10. Provenance, Licensing, Reproducibility & Software Environment

| Item | Verified Value | Source |
| :--- | :--- | :--- |
| Public Datasets | `Overfit-GM/turkish-toxic-language` (Apache-2.0) + `smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi` (ODbL v1.0) | `data/metadata/dataset_inventory.json` |
| GPU Hardware & Runtime | NVIDIA GeForce RTX 4070 Laptop GPU (7.62 GiB / 8,188 MiB VRAM), Driver 580.196.07, CUDA 12.4; Tier 2 eval `1.86s`, XAI `115.63s` (`1002.8 MiB` peak), Ablations `4096.8s` (`3103.1 MiB` Uncased / `1723.8 MiB` Distil) | `docs/local_gpu_execution_report.md`, `reports/tier2/xai/xai_runtime_metadata.json` |
| Software Environment | Python `3.11.18`, PyTorch `2.6.0+cu124`, `transformers 5.22.2`, `scikit-learn 1.9.1`, `shap 0.51.0`, `pandas 3.1.1`, `numpy 2.4.6`; `uv.lock` pinned | Runtime Python query & `pyproject.toml` |
| Code Repository | `https://github.com/Haruncakir/toxicity-turkish` | Prompt / Mid-Project Appendix |
| Non-Compilation Guarantee | No LaTeX build tools (`pdflatex`, `xelatex`, `lualatex`, `latexmk`, `bibtex`, `biber`) or `main.pdf` executed/generated locally | Mandatory prompt constraint |

---

## 11. Unresolved Author Decisions & `[AUTHOR: ...]` Placeholders

1. **Author Order, Institutional Emails & ORCIDs:** Team members and courses confirmed from `Team07_Proposal.pdf` (Gebze Technical University, Computer Engineering: Ahmet Furkan Hazar [CSE 654, Research Lead], Ahmet Harun Çakır [CSE 654], Orhun Gökdemir [CSE 654], Burak Kurtaran [CSE 484]), but author ordering for publication, `@gtu.edu.tr` emails, and ORCID identifiers require explicit confirmation (`[AUTHOR: confirm author order, emails, ORCIDs]`).
2. **Funding & Ethics Statement:** No grant/funding ID is recorded (`[AUTHOR: add grant/funding number or confirm unfunded coursework]`); Tier 2 data is synthetic and Tier 1 originates from public Hugging Face/Kaggle releases (`[AUTHOR: confirm IRB/ethics waiver text if required by venue]`).
3. **AI-Use Disclosure Scope:** Draft includes explicit transparency disclosure for ChatGPT (literature discovery, proposal critique, Tier 2 text drafting), Antigravity (pipeline/XAI bugfix engineering, test automation, manuscript drafting), and AI-assisted qualitative audit per `README.md` Section 8 (`[AUTHOR: review AI-assistance disclosure wording before submission]`).
