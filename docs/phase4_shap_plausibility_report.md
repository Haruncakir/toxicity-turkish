# Phase 4 — SHAP Human-Rationale Plausibility Analysis

**Project:** Team 07 — Explainable Turkish Implicit Toxicity Detection  
**Machine-Readable Evidence:** [shap_plausibility.json](../reports/human_gold/shap_plausibility.json)  
**Inputs:** `data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`, `reports/tier2/xai/partition_shap_attributions.jsonl`, [alignment.py](../src/toxicity_detection/explainability/alignment.py)

> **Plausibility vs. Faithfulness Distinction:** Top-$k$ overlap against human `rationale_spans_json` measures **explanation plausibility** (agreement with human-annotated attack cues). It is distinct from **intrinsic model faithfulness** (Comprehensiveness & Sufficiency evaluated in Phase 2/3, which measure whether perturbations shift the model's own prediction). Neither substitutes for the other.

---

## 1. Eligible Evaluation Population & Alignment Integrity (Parts C1–C2)

- **Total human-adjudicated toxic records (`label_binary = 1`):** `195` (out of `300`)
- **Toxic records with non-empty human rationale spans:** **`195`** (`100%`; `0` toxic records had empty rationales)
- **Clean records (`label_binary = 0`) excluded:** `105` (all have `rationale_spans_json = []`, never treated as negative rationale items)
- **Surface-word alignment failures (`character_offset_v1`):** **`0`** (all `195` records match `segment_surface_units(text)` `words` and `word_offsets` verbatim, and every human rationale mask overlaps $\ge 1$ eligible surface word)
- **Eligible word length range:** `5–14` words (mean `7.90` words); mean human rationale spans cover **`68.85%`** of eligible words overall (`62.31%` explicit, `64.54%` implicit, **`86.84%`** sarcastic).

### Attribution Sign Convention, Ties & Edge Cases (Parts C2–C3)
- **Sign Convention:** Partition SHAP `word_scores[i]` in `partition_shap_attributions.jsonl` stores signed Shapley contributions toward **`P(toxic | x)`** relative to the `[MASK]` reference (`attribution_sum ≈ pred_prob_toxic - base_value`). Positive values (`> 0`) push toward toxicity; negative values (`< 0`) push toward clean.
- **Zero-Conversion Guarantee:** Negative SHAP attributions are **never** converted into positive evidence via `abs()` or `pred_label == 0` sign negation.
- **Primary Selection (`primary_positive_only`):** Filters eligible words strictly to `word_scores[i] > 0`, sorted deterministically by `(-word_scores[i], idx)` (breaking ties by earliest surface-word index; `0` ties occurred across the 195 records). Across the 195 toxic examples, minimum positive SHAP word count is `1` (`0` zero-positive records; `17` records have `< 3` positive words). When `n_positive < k_target`, selection stops at `k_eff = min(k_target, n_positive)` and the matched random baseline samples the **identical `k_eff`** eligible words without replacement (`1,000` trials/example, `seed = 42`, averaged per example before $B = 10,000$ paired bootstrap).
- **Sensitivity Check (`sensitivity_full_rank`):** Also evaluated unfiltered descending `(-word_scores[i], idx)` so all $k_{\text{eff}} = k_{\text{target}}$ slots match `195` full-$k$ selections without `abs()`. Results agree closely in all findings.

---

## 2. Overall SHAP Plausibility vs. Matched Random Baseline (`N = 195`, Part C3–C4)

| $k$ / Metric | SHAP Mean | Random Mean (`1,000` trials/ex) | Mean $\Delta$ | 95% Bootstrap CI | Laplace $p$ |
|---|---:|---:|---:|---|---:|
| **Token MAP** (rank-based) | **0.8188** | 0.7672 | **`+0.0517`** | `[+0.0268, +0.0767]` | `0.0001` |
| **Fixed $k = 1$ — Precision / Cov.** | **0.7487** | 0.6858 | `+0.0629` | `[-0.0009, +0.1260]` | `0.0267` |
| **Fixed $k = 1$ — Recall / IoU** | **0.1731** | 0.1316 | `+0.0415` | `[+0.0207, +0.0643]` *(IoU)* | `0.0002` *(IoU)* |
| **Fixed $k = 1$ — F1@1** | **0.2671** | 0.2145 | **`+0.0526`** | `[+0.0241, +0.0823]` | `0.0003` |
| **Fixed $k = 2$ — Precision / Cov.** | **0.7615** / **0.9385** | 0.6893 / 0.8694 | `+0.0723` / `+0.0690` | — | — |
| **Fixed $k = 2$ — F1@2** | **0.4350** | 0.3653 | **`+0.0697`** | `[+0.0381, +0.1012]` | `0.0001` |
| **Fixed $k = 2$ — IoU@2** | **0.3084** | 0.2401 | `+0.0683` | — | `0.0001` |
| **Fixed $k = 3$ — F1@3 / IoU@3** | **0.5166** / **0.3708** | 0.4676 / 0.3246 | **`+0.0490`** / `+0.0462` | `[+0.0224, +0.0756]` *(F1)* | `0.0002` |
| **Fractional 10% — F1 / IoU** | **0.2771** / **0.1803** | 0.2221 / 0.1366 | **`+0.0550`** / `+0.0437` | `[+0.0264, +0.0847]` *(F1)* | `0.0002` |
| **Fractional 20% — F1 / IoU** | **0.4257** / **0.2997** | 0.3597 / 0.2351 | **`+0.0660`** / `+0.0646` | `[+0.0342, +0.0978]` *(F1)* | `0.0001` |
| **Fractional 30% — F1 / IoU** | **0.5147** / **0.3725** | 0.4550 / 0.3134 | **`+0.0597`** / `+0.0591` | `[+0.0299, +0.0897]` *(F1)* | `0.0001` |

*(Unfiltered sensitivity ranking yields nearly identical overall results: e.g., `fixed_k=3` F1 `0.5340` vs `0.4821`, $\Delta=+0.0519$, $p=0.0002$.)*

---

## 3. Stratified Plausibility by Attack Type (Part C5)

Aggregate toxic plausibility masks a stark structural divide across explicit vs. implicit/sarcastic strata:

| Stratum ($n$) | Token MAP (SHAP vs. Rand) | $k=1$ F1 (SHAP vs. Rand, $\Delta$, 95% CI, $p$) | $k=2$ F1 ($\Delta$, 95% CI, $p$) | $k=3$ F1 ($\Delta$, 95% CI, $p$) | 20% Frac F1 ($\Delta$, $p$) |
|---|---|---|---|---|---|
| **`explicit_attack`** ($n=93$) | **0.8705 vs. 0.7229** (`+0.1476`, $p=0.0001$) | **0.3987 vs. 0.2238** (`+0.1749`, `[+0.1362, +0.2156]`, $p=0.0001$) | **0.5599 vs. 0.3761** (`+0.1838`, `[+0.1358, +0.2331]`, $p=0.0001$) | **0.6056 vs. 0.4747** (`+0.1309`, `[+0.0896, +0.1734]`, $p=0.0001$) | `+0.1793` ($p=0.0001$) |
| **`implicit_attack`** ($n=55$) | **0.6786 vs. 0.7291** (`-0.0505`, `[-0.0761, -0.0238]`, $p=0.9999$) | **0.1167 vs. 0.1960** (`-0.0793`, `[-0.1195, -0.0365]`, $p=0.9995$) | **0.2881 vs. 0.3374** (`-0.0493`, `[-0.0940, -0.0050]`, $p=0.9848$) | 0.3982 vs. 0.4335 (`-0.0354`, `[-0.0731, +0.0036]`, $p=0.9618$) | `-0.0516` ($p=0.9865$) |
| **`sarcastic_attack`** ($n=47$) | **0.8808 vs. 0.8993** (`-0.0185`, `[-0.0462, +0.0099]`, $p=0.9009$) | **0.1826 vs. 0.2175** (`-0.0350`, `[-0.0664, -0.0048]`, $p=0.9899$) | 0.3598 vs. 0.3765 (`-0.0167`, `[-0.0501, +0.0172]`, $p=0.8375$) | 0.4790 vs. 0.4935 (`-0.0145`, `[-0.0469, +0.0201]`, $p=0.8048$) | `-0.0207` ($p=0.8909$) |

### Interpretation & Limitations
1. **Overall Positive Overlap Is Driven Exclusively by Explicit Attacks:** On explicit attacks (`n=93`), Partition SHAP achieves `95.7%` top-1 precision (`0.9570` vs. random `0.6190`) and exceeds random baseline by `+0.1309` to `+0.1838` F1 ($p=0.0001$).
2. **Failure on Implicit & Sarcastic Attacks:** On **implicit attacks** (`n=55`), where BERTurk misses `89.2%` of toxic items, SHAP top-1 precision drops to **`40.0%` vs. `64.2%` random** (`-0.0793` F1, CI entirely negative at $k=1, 2$ and MAP `-0.0505`). On **sarcastic attacks** (`n=47`), where human spans cover `86.84%` of words in short sentences (setup + ironic punchline), SHAP never exceeds the high random baseline (`0.8808` vs `0.8993` MAP; $p \ge 0.80$).
3. **Boundary:** High overall aggregate plausibility (`+0.052`–`+0.070` F1 across `n=195`) would be deeply misleading without stratification: SHAP identifies explicit lexical slurs/insults reliably, **but does not identify human-annotated attack cues better than random selection on implicit or sarcastic attacks**.
