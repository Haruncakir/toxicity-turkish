# Team 07 – TOXICITY: Explainable Turkish Implicit Toxicity Detection

[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/release/python-3118/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

- **Course:** CSE 484 / CSE 654 Natural Language Processing — Fall 2026
- **Institution:** Gebze Technical University, Department of Computer Engineering
- **Repository:** `https://github.com/Haruncakir/toxicity-turkish`
- **Team Members:**
- **Ahmet Furkan Hazar** (26420101019) – CSE 654 (*Research Lead*)
- **Ahmet Harun Çakır** (26420101002) – CSE 654
- **Orhun Gökdemir** (254201008011) – CSE 654
- **Burak Kurtaran** (210104004240) – CSE 484

---

## 1. Research Objective & Two-Tier Architecture

### 1.1 Primary Research Question (Unchanged from Proposal)
> *"Can a Turkish BERTurk classifier fine-tuned on offensive-language labels improve macro-F1 on a manually annotated, held-out set of implicitly targeted or sarcastic attacks over a TF-IDF + logistic-regression baseline, and do token-level SHAP explanations identify human-annotated attack cues?"*

**Pre-Registered Negative Result ("No") Conditions:**
1. **Performance Gate:** Fine-tuned BERTurk fails to achieve a practically and statistically meaningful Macro-F1 improvement over TF-IDF on implicit/sarcastic attacks, evaluated under strict paired bootstrap practical significance (`CI_lower >= 0.020`, `Delta_min = 0.020`).
2. **Explainability Gate:** Token-level SHAP explanations fail to overlap human-annotated attack rationale spans better than an empirical matched random-word baseline.

### 1.2 Two-Tier Data Strategy & Provenance Notice
Public Turkish toxicity datasets capture mostly overt/explicit toxicity and contain machine-translation artifacts (~45.8% translated Jigsaw Wikipedia comments), with no labels for implicit attacks or human token-level rationales. Team 07 therefore implemented a **two-tier architecture**:

- **Tier 1 (Broad Toxicity Training & Evaluation, $N = 84,866$):** Deduplicated, source-stratified corpus combining `Overfit-GM/turkish-toxic-language` and Kaggle 6-class Turkish tweets (`train = 63,650`, `val = 12,731`, `test = 8,485`).
- **Tier 2 (Diagnostic Stress Test with Independent Human Gold Labels & Rationale Spans, $N = 300$):** 300 standalone Turkish utterances (`5–14` words each) originally drafted with AI assistance as a controlled synthetic diagnostic stress test (`construction_type: llm_drafted_synthetic_diagnostic_stress_test`), subsequently **independently dual-annotated and adjudicated by two human annotators** (`195` toxic, `105` clean; `247` human character-offset rationale spans across all `195` toxic records).

> [!IMPORTANT]
> **Scientific Scope & Provenance Boundary:**
> 1. Tier 2 consists of **AI-drafted synthetic diagnostic examples independently annotated and adjudicated by humans**. It is **not** a naturally sampled Turkish social-media corpus.
> 2. Fine-tuning on broad Tier 1 toxicity does **not** enable reliable implicit or sarcastic attack detection: BERTurk **does not** improve over TF-IDF on human-annotated implicit or sarcastic attacks.

---

## 2. Verified Experimental Results

*(All precision-recall curve summaries use scikit-learn `average_precision_score` and are reported strictly as **Average Precision (AP)**, never trapezoidal PR-AUC. Practical significance uses strict `CI_lower >= 0.020` across $B = 10,000$ paired bootstrap resamples with `seed = 42` and Laplace one-sided $p = (k_{\le 0} + 1)/(B + 1)$.)*

### 2.1 Tier 1 Broad Toxicity Test Set ($N = 8,485$)

| Model | Macro-F1 | Accuracy | Toxic Recall | AP | ROC-AUC | vs. Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **TF-IDF Word (1–2) + Char `char_wb` (3–5) + LogReg ($C=10$)** | 0.9393 | 0.9393 | 0.9271 | 0.9862 | 0.9851 | Reference baseline |
| **BERTurk Cased (`dbmdz/bert-base-turkish-cased`)** | 0.9654 | 0.9655 | **0.9809** | 0.9854 | 0.9906 | $\Delta = +0.0261$ vs. TF-IDF (`CI [+0.0207, +0.0317]`, $p = 0.0001$, passes `CI_lower >= 0.020`) |
| **BERTurk Uncased (`dbmdz/bert-base-turkish-uncased`)** | **0.9679** | **0.9679** | 0.9637 | **0.9947** | **0.9946** | $\Delta = +0.0025$ vs. Cased (`CI [-0.0015, +0.0065]`, $p = 0.1070$) |
| **DistilBERTurk Cased (`dbmdz/distilbert-base-turkish-cased`)** | 0.9583 | 0.9583 | 0.9586 | 0.9925 | 0.9921 | $\Delta = -0.0072$ vs. Cased (`CI [-0.0113, -0.0029]`, $p = 0.9995$) |

### 2.2 Tier 2 Human-Adjudicated Benchmark ($N = 300$; Sensitivity $N = 292$)

| Evaluation Population | TF-IDF Macro-F1 | BERTurk Cased Macro-F1 | Uncased BERTurk | DistilBERTurk Cased | BERTurk Cased vs. TF-IDF $\Delta$ (95% CI, Laplace $p$) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **All Human Gold ($N = 300$, `105/195`)** | 0.5049 | **0.5732** | 0.5029 | 0.5200 | `+0.0683` (`[+0.0225, +0.1144]`, $p = 0.0027$, passes `CI_lower >= 0.020`) |
| **Sensitivity ($N = 292$, excl. 8 `ambiguous`/`low`)** | 0.4992 | **0.5606** | 0.4912 | 0.5086 | `+0.0615` (`[+0.0148, +0.1085]`, $p = 0.0040$, `CI_lower < 0.020`) |
| **Human Explicit vs. Easy Clean ($n = 140$)** | 0.7128 | **0.8794** | 0.7478 | 0.7478 | **`+0.1666`** (`[+0.1051, +0.2327]`, $p = 0.0001$, passes) |
| **Human Implicit vs. Hard Negative ($n = 152$)** | **0.2877** | 0.2527 | 0.2243 | 0.2607 | **`-0.0350`** (`[-0.0997, +0.0300]`, $p = 0.8480$, inconclusive) |
| **Human Sarcastic Attacks vs. Hard Negative ($n = 97$)** | **0.3891** | 0.3082 | 0.3005 | 0.3301 | **`-0.0809`** (`[-0.1707, +0.0087]`, $p = 0.9632$, inconclusive) |

- **Human-Slice Detection Recall & Hard-Negative FPR:** BERTurk Cased recalls `83.87%` (`78/93`) of explicit attacks vs. TF-IDF `59.14%` (`55/93`), but only **`10.78%` (`11/102`)** of implicit toxic attacks (TF-IDF `11.76%`, `12/102`) and **`14.29%` (`7/49`)** of toxic sarcastic utterances (TF-IDF `20.41%`, `10/49`), while incurring a `42.0%` (`21/50`) false-positive rate on `hard_negative_clean` (TF-IDF `32.0%`, `16/50`).
- **Ablation Confounder Note:** On human gold (`all_300`), `berturk_uncased` (`0.5029`, $\Delta = -0.0702$, $p = 1.0$) and `distilberturk_cased` (`0.5200`, $\Delta = -0.0532$) score significantly lower than `berturk_cased`; however, `berturk_uncased` uses a separate pretrained checkpoint and strips Turkish diacritics (`ç, ğ, ö, ş, ü`, `İ/I`), confounding orthographic casing with diacritic loss and checkpoint differences.

### 2.3 SHAP Explainability: Faithfulness vs. Human-Rationale Plausibility

- **Intrinsic Faithfulness (Phase 2/3, $N = 300$, `character_offset_v1`):** Partition SHAP (`[MASK]`) achieves highest Comprehensiveness (`0.3968` frac / `0.4081` fixed) and lowest Sufficiency (`0.0068` / `0.0050`) vs. Integrated Gradients (`0.3032` / `0.0560`), Input $\times$ Gradient (`0.1424` / `0.2339`), and matched 20-trial random baseline (`0.1128` / `0.2785`).
- **Human-Rationale Plausibility (Phase 4, $N = 195$ toxic items, positive toxic SHAP scores `> 0` vs. `1,000`-trial matched random baseline, `seed = 42`):**

| Stratum ($n$) | Token MAP (SHAP vs. Random) | Fixed $k=1$ F1 ($\Delta$, 95% CI, Laplace $p$) | Fixed $k=2$ F1 ($\Delta$, 95% CI, Laplace $p$) | Summary |
| :--- | :---: | :---: | :---: | :--- |
| **All Toxic ($n = 195$)** | **0.8188 vs. 0.7672** (`+0.0517`, $p=0.0001$) | `+0.0526` (`[+0.0241, +0.0823]`, $p=0.0003$) | `+0.0697` (`[+0.0381, +0.1012]`, $p=0.0001$) | Driven by explicit attacks |
| **Explicit Attacks ($n = 93$)** | **0.8705 vs. 0.7229** (`+0.1476`, $p=0.0001$) | `+0.1749` (`[+0.1362, +0.2156]`, $p=0.0001$) | `+0.1838` (`[+0.1358, +0.2331]`, $p=0.0001$) | Strong positive alignment |
| **Implicit Attacks ($n = 55$)** | **0.6786 vs. 0.7291** (`-0.0505`, $p=0.9999$) | **`-0.0793`** (`[-0.1195, -0.0365]`, $p=0.9995$) | **`-0.0493`** (`[-0.0940, -0.0050]`, $p=0.9848$) | Worse than random baseline |
| **Sarcastic Attacks ($n = 47$)** | **0.8808 vs. 0.8993** (`-0.0185`, $p=0.9009$) | **`-0.0350`** (`[-0.0664, -0.0048]`, $p=0.9899$) | `-0.0167` (`[-0.0501, +0.0172]`, $p=0.8375$) | Fails to beat random baseline |

---

## 3. Source Datasets, Licenses & Local Paths

Raw datasets, processed `.parquet` files, Tier 2 locked text files, completed human annotation worksheets, model checkpoints (`.safetensors` / `.joblib`), and prediction CSVs containing raw text are intentionally excluded from Git via [`.gitignore`](.gitignore).

| Dataset | Source & URL | License | Expected Local Path | Raw Count |
| :--- | :--- | :--- | :--- | :---: |
| **Overfit-GM Turkish Toxic Language** | [`Overfit-GM/turkish-toxic-language`](https://huggingface.co/datasets/Overfit-GM/turkish-toxic-language) (Hugging Face) | **Apache 2.0** | `data/raw/overfit_gm/turkish_toxic_language.csv` | 77,800 |
| **Kaggle 6-Class Turkish Tweets** | [`smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi`](https://www.kaggle.com/datasets/smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi) | **ODbL** (Open Database License) | `data/raw/kaggle_tweets/Veri_Seti_10000.xlsx` | 9,999 |
| **Tier 1 Processed Splits** | Generated via `scripts/run_prepare_data.py` | Derived (`seed=42`) | `data/processed/{train,val,test}.parquet` | 84,866 |
| **Tier 2 Locked Diagnostic Benchmark** | AI-drafted stress test prepared via `scripts/run_prepare_tier2.py` | Project internal (excluded from Git) | `data/tier2/tier2_locked.parquet` | 300 |
| **Human-Adjudicated Tier 2 Gold** | Dual blind human annotations + 50-row adjudication via `scripts/evaluate_human_annotations.py` | Project internal (excluded from Git) | `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv` | 300 |

---

## 4. Models, Environment, Hardware & Random Seeds

- **Models & Pinned Checkpoints:**
  - `dbmdz/bert-base-turkish-cased` (`revision: b6e1de16c983e0f2c70664591ea3f22810072608`, `110,617,346` params, cased)
  - `dbmdz/bert-base-turkish-uncased` (`revision: 6cb8cd880acc872c83bc4c17a9c18373e29121a9`, `110,618,882` params, strips diacritics)
  - `dbmdz/distilbert-base-turkish-cased` (`revision: 7428562b0b69593fd3b2e373a9e33d87a84b761f`, `68,090,114` params, 6 layers)
- **Python & Locked Library Versions (`uv.lock`):** Python `3.11.18` (`>=3.11,<3.13`), PyTorch `2.6.0+cu124`, Transformers `5.22.2`, scikit-learn `1.9.1`, SHAP `0.51.0`, Datasets `5.2.0`, Pandas `3.1.1`, NumPy `2.4.6`.
- **Hardware Used:** Linux x86_64 with NVIDIA GeForce RTX 4070 Laptop GPU (8 GB VRAM, CUDA 12.4 PyTorch runtime).
- **Random Seeds:** Master `RANDOM_SEED = 42` across Tier 1 partitioning, TF-IDF baseline, BERTurk & ablation fine-tuning, paired bootstraps (`B = 10,000`), faithfulness random trials (`20`), and SHAP plausibility random trials (`1,000`); blind annotation worksheet permutation seeds `101` (Annotator 1) and `202` (Annotator 2).

---

## 5. Installation, Human Annotation Workflow & Reproduction

### 5.1 Environment Setup
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
uv sync --all-groups
```

### 5.2 Reproducing the Main Phase 4 Human-Gold & SHAP Plausibility Tables
Once the excluded datasets, trained model predictions (`reports/tier2/*_predictions.csv`, `reports/ablations/*_predictions.csv`), SHAP attributions (`reports/tier2/xai/partition_shap_attributions.jsonl`), and finalized human gold CSV (`data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`) are present in their expected local paths, the complete Phase 4 integrity audit, human-gold model/slice/bootstrap tables, SHAP plausibility vs. 1,000-trial random baseline, and error comparison reproduce via a single command:

```bash
uv run python scripts/run_phase4_human_gold_eval.py
```

*(Reproduction note: Because raw/processed datasets, checkpoints, raw prediction CSVs, XAI JSONL attributions, and human annotation files are excluded from GitHub, end-to-end training and Tier 2 inference require first downloading the raw public datasets and staging/running the upstream pipeline steps below.)*

### 5.3 Full Upstream Pipeline & Human Annotation Commands
```bash
# Tier 1 dataset acquisition & deterministic split (requires network access)
uv run python scripts/download_raw_data.py
uv run python scripts/run_prepare_data.py

# Tier 1 models (TF-IDF baseline + BERTurk Cased)
uv run python scripts/run_tfidf_baseline.py
uv run python scripts/run_berturk.py

# Tier 2 predictions, XAI faithfulness/attributions & architecture ablations (GPU)
uv run python scripts/run_tier2_baseline.py
uv run python scripts/run_tier2_berturk.py
uv run python scripts/run_tier2_xai.py
uv run python scripts/run_ablations.py

# Human annotation agreement, blind adjudication export & deterministic gold assembly
uv run python scripts/evaluate_human_annotations.py \
    --a1 data/annotation_review/annotator_1_completed.csv \
    --a2 data/annotation_review/annotator_2_completed.csv \
    --out-dir data/annotation_review/adjudication_v2

uv run python scripts/evaluate_human_annotations.py \
    --a1 data/annotation_review/annotator_1_completed.csv \
    --a2 data/annotation_review/annotator_2_completed.csv \
    --out-dir data/annotation_review/adjudication_v2 \
    --assemble-from data/annotation_review/adjudication_v2/adjudication_worksheet.csv \
    --gold-out data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv

# Automated tests & lint verification on current codebase
uv run pytest -v
uv run ruff check scripts/run_phase4_human_gold_eval.py tests/test_phase4_human_gold.py
```

---

## 6. Scientific Audit Reports & Documentation Index

- **Dataset & Mid-Project Audits:** [`docs/data/dataset_inventory.md`](docs/data/dataset_inventory.md), [`docs/data/label_consistency_audit.md`](docs/data/label_consistency_audit.md), [`docs/data/preprocessing_report.md`](docs/data/preprocessing_report.md), [`docs/data/research_design_decisions.md`](docs/data/research_design_decisions.md), [`docs/mid_project_report.md`](docs/mid_project_report.md)
- **GPU Handoff, XAI Repair & Phase 3 Audits:** [`docs/final_evidence_audit.md`](docs/final_evidence_audit.md), [`docs/xai_alignment_fix_report.md`](docs/xai_alignment_fix_report.md), [`docs/local_gpu_execution_report.md`](docs/local_gpu_execution_report.md), [`docs/phase3_independent_results_audit.md`](docs/phase3_independent_results_audit.md)
- **Human Annotation Guidelines & Hardening Audits:** [`docs/tier2_human_annotation_guidelines.md`](docs/tier2_human_annotation_guidelines.md), [`docs/phase3_annotation_instructions.md`](docs/phase3_annotation_instructions.md), [`docs/phase3_1_annotation_package_audit.md`](docs/phase3_1_annotation_package_audit.md), [`docs/phase3_2_annotation_consistency_audit.md`](docs/phase3_2_annotation_consistency_audit.md), [`docs/phase3_3_adjudication_pipeline_audit.md`](docs/phase3_3_adjudication_pipeline_audit.md), [`docs/phase3_3_1_cli_assembly_overwrite_fix.md`](docs/phase3_3_1_cli_assembly_overwrite_fix.md)
- **Phase 4 Human-Gold & SHAP Plausibility Reports:** [`docs/phase4_human_gold_integrity_audit.md`](docs/phase4_human_gold_integrity_audit.md), [`docs/phase4_human_gold_model_evaluation.md`](docs/phase4_human_gold_model_evaluation.md), [`docs/phase4_shap_plausibility_report.md`](docs/phase4_shap_plausibility_report.md), [`docs/phase4_error_analysis.md`](docs/phase4_error_analysis.md)
- **Machine-Readable Verified Results:** [`reports/final/verified_results.json`](reports/final/verified_results.json), [`reports/human_gold/`](reports/human_gold/)

---

## 7. Known Limitations

1. **Synthetic Tier 2 Origin:** Although independently labeled and adjudicated by humans with high inter-annotator agreement (`96%`, $\kappa = 0.9125$), the 300 Tier 2 texts are AI-drafted diagnostic items (`5–14` words, dense sarcasm spans covering `86.84%` of words) rather than naturally occurring Twitter threads.
2. **Modest Subgroup Sample Sizes:** Stratified human slices contain `93` explicit, `55` implicit, `47` sarcastic toxic, `50` hard negatives, `5` harmless sarcasm, and `8` ambiguous examples; negative or non-significant contrasts cannot prove true equivalence.
3. **Domain Mismatch in Tier 1 Training:** Roughly `45.8%` of Tier 1 originates from translated Jigsaw Wikipedia comments rather than native Turkish social media, and Kaggle `Tespit` semantics are empirically inferred (`1 = clean`, `0 = toxic`).
4. **Ablation Casing Confounders:** `berturk_uncased` differs from `berturk_cased` in pretrained weights and diacritic stripping, preventing pure causal attribution to orthographic casing alone.
5. **Unreviewed 40-Error Worksheet:** `error_review_40.csv` remains pending qualitative human review and uses non-proportional fixed category quotas.

---

## 8. Transparency & AI Assistance Disclosure

* **ChatGPT (OpenAI):** Literature discovery, proposal critical review, and diagnostic stress-test text drafting (subsequently independently annotated and adjudicated by humans).
* **Antigravity (Google DeepMind):** Interactive software engineering assistant for data pipelines, XAI offset-alignment repair, automated validation/unit tests, audit reporting, and documentation formatting.
* **Integrity Commitment:** All model training, GPU inference, human annotations, adjudications, bootstrap statistics, and SHAP plausibility evaluations were computed from real inputs and verified against machine-readable artifacts.
