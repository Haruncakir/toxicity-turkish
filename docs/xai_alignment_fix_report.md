# Phase 1 Report — XAI Surface-Word Alignment Repair & Safe Integration

**Project:** Explainable Turkish Implicit Toxicity Detection  
**Team:** Team 07 – TOXICITY  
**Repository:** `<repository-root>`  
**Date:** December 23, 2026  
**Skill Note:** `.agents/skills/karpathy-guidelines/SKILL.md` was checked prior to editing and is **not present** in the repository; existing repository conventions and minimal, decoupled edits were followed without creating a replacement skill.

---

## 1. Original Bug and Root Cause

In the unmerged external handoff package (`external/gpu_handoff_upload/`), `shap_explainer.py`, `gradient_explainer.py`, and `faithfulness.py` had three interacting alignment and perturbation bugs on Turkish text:

1. **SHAP `##` Prefix Stripping (`shap.maskers.Text` vs. `merge_wordpiece_attributions`):**  
   In `shap 0.51.0`, `shap.maskers.Text(tokenizer, ...)` uses `tokenizer(s, return_offsets_mapping=True)` to slice raw character spans out of `s`, producing `explanation.data[0]` substrings **without WordPiece `##` prefixes** (e.g., `'özgün'`, `'sün'`). Passing those tokens to `merge_wordpiece_attributions()`, which checks `tok.startswith("##")`, failed to merge Turkish subwords. Meanwhile, `gradient_explainer.py` used `tokenizer.convert_ids_to_tokens(...)` (preserving `##`) and successfully merged whole words.
2. **ASCII-Only Clustering & Truncation Omission in `shap.maskers.Text`:**  
   `shap.maskers.Text.clustering()` matched continuation tokens with `^[A-Za-z]`, omitting Turkish characters (`ç, ğ, ı, İ, ö, ş, ü`), while `token_segments()` did not enforce `truncation=True, max_length=max_length` and `__call__()` normalized whitespace via `re.sub(r"[\s]+", " ", out).strip()`.
3. **Artificial Whitespace Injection in `faithfulness.py`:**  
   Evaluating unperturbed and masked queries via `" ".join(item["words"])` inserted artificial spaces inside SHAP's unmerged Turkish words (e.g., `"özgün sün"`) and before punctuation (`" , "`, `" . "`), while `top_k_fixed`/`top_k_fractions` masked subword fragments for SHAP + Random Baseline versus merged whole words for Integrated Gradients and Input × Gradient.

---

## 2. Integration Map & Files Changed

Initial Git state (`git status --short --branch`): `## main...origin/main` with untracked `docs/final_evidence_audit.md` and `external/`. The external reference copy under `external/gpu_handoff_upload/` remains untouched. Zero Tier 1 models, reports, datasets, or training configs were overwritten.

| Path | Action | Responsibility / Notes |
| :--- | :---: | :--- |
| `data/tier2/*` (6 files) | Copied | Locked Tier 2 benchmark (`tier2_locked.{parquet,csv}`, `tier2_annotations_raw.csv`, manifest, SHA-256 lockfiles). |
| `reports/tier2/*` (3 files) | Copied | Verified CPU TF-IDF Tier 2 evaluation (`tfidf_tier2_{metrics.json,predictions.csv}`, `tier2_data_audit.json`). |
| `pyproject.toml` | Modified | Added `[tool.pytest.ini_options] testpaths = ["tests"]` so pytest does not collide with `external/gpu_handoff_upload/tests/`. **No dependency versions or `uv.lock` modified.** |
| `src/toxicity_detection/config.py` | Modified | Additive Tier 2, ablation, final report, and `GITHUB_REPO_URL` constants; all Tier 1 paths/hashes preserved. |
| `src/toxicity_detection/data/tier2.py`, `data/__init__.py` | Integrated | Tier 2 ingestion, audit, and cryptographic lock verification + clean exports. |
| `src/toxicity_detection/evaluation/tier2_eval.py`, `evaluation/__init__.py` | Integrated | Tier 2 slice metrics and paired bootstrap comparisons + clean exports. |
| `src/toxicity_detection/models/ablations.py` | Integrated | `berturk_uncased` and `distilberturk_cased` ablation training/eval module. |
| `src/toxicity_detection/explainability/alignment.py` | **Created** | Canonical Unicode-aware `SurfaceUnit` segmentation, character-offset attribution mapping, verbatim masked-text reconstruction, and cross-method alignment assertion. |
| `src/toxicity_detection/explainability/shap_explainer.py` | **Repaired** | Added `OffsetPreservingTextMasker(shap.maskers.Text)` and offset-based surface-unit mapping (keeping `merge_wordpiece_attributions` only for legacy callers). |
| `src/toxicity_detection/explainability/gradient_explainer.py` | **Repaired** | Updated `compute_input_x_gradient` and `compute_integrated_gradients` to map via `return_offsets_mapping=True` onto identical `SurfaceUnit`s. |
| `src/toxicity_detection/explainability/faithfulness.py` | **Repaired** | Verbatim unperturbed text, character-offset whole-unit `[MASK]` splicing, and unified `eligible_indices` selection for methods and random baseline. |
| `src/toxicity_detection/explainability/__init__.py` | Integrated | Exports explainability and alignment helpers cleanly. |
| `scripts/*` (9 handoff files) | Integrated + Updated | Integrated `download_raw_data.py`, `run_prepare_tier2.py`, `run_tier2_{baseline,berturk,xai}.py`, `run_ablations.py`, `run_gpu_handoff.sh`, `package_gpu_results.sh`, `verify_gpu_results.py`. Updated `run_tier2_xai.py` to assert `verify_records_surface_alignment(...)` and log alignment/baseline metadata. |
| `tests/test_tier2_pipeline.py`, `tests/test_ablation_pipeline.py` | Integrated | Unit tests for Tier 2 schema/locks/eval and mock CPU BERT/DistilBERT ablations. |
| `tests/test_xai_pipeline.py` | **Expanded** | 8 comprehensive regression tests covering Turkish morphology, `İ/I`, NFD/NFC, punctuation, verbatim unmasked text, real Tier 2 record parity, whole-word masking, and empty/emoji/truncation edge cases. |

---

## 3. Chosen Surface-Word Alignment Representation

Implemented in `src/toxicity_detection/explainability/alignment.py`:

1. **`SurfaceUnit(index, text, start, end, is_word)` via `segment_surface_units(text)`:**  
   - **Word units (`is_word=True`):** Contiguous sequences of Unicode letters (`L`), digits (`N`), combining marks (`M`, preserving NFD sequences), or `_`, allowing internal apostrophes/hyphens (`'`, `’`, `-`) when flanked by word characters (keeping Turkish proper-noun suffixes like `"İstanbul'da"` or `"Iğdır'dan"` intact).
   - **Non-word units (`is_word=False`):** Standalone non-whitespace punctuation or symbols (e.g., `,`, `.`, `?`, `!`, `“`, `”`, `😊`), isolated from adjacent words so masking a word never erases adjacent punctuation.
2. **Tokenizer-to-Surface Mapping (`align_token_scores_to_units`):**  
   - Uses Hugging Face fast-tokenizer `return_offsets_mapping=True` and `return_special_tokens_mask=True` (`truncation=True, max_length=max_length`).
   - Maps every non-special token span `(t_start, t_end)` to overlapping `SurfaceUnit`s by character overlap length (proportional splitting if a token ever crosses a unit boundary), conserving total attribution sum across non-special tokens.
   - Records `covered_indices` (units overlapped by at least one non-special token within `max_length`) and `eligible_indices` (`is_word=True` covered units, falling back to `covered_indices` only when a text has zero covered word units such as `"😊"` or `"??!"`).
3. **Verbatim & Offset-Anchored Text Reconstruction (`reconstruct_masked_text`):**  
   - Returns `text` **verbatim** when `masked_indices` is empty.
   - Splices `[MASK]` into exact `(start, end)` character spans when masking selected indices, leaving unmasked punctuation, casing, and surrounding whitespace untouched.

---

## 4. Before-and-After Example (Locked Tier 2 Record `syn2_004c0329b516ab14`)

**Input Text:**  
`"Çok özgünsün, kopyaladığın kişinin yazım hatalarını bile korumuşsun."`

| Aspect | Before Fix (Original Handoff Code) | After Fix (Character-Offset Surface Alignment) |
| :--- | :--- | :--- |
| **Partition SHAP `words`** | 16 subword fragments: `['Çok', 'özgün', 'sün', ',', 'kopya', 'ladığı', 'n', 'kişinin', 'yazım', 'hataları', 'nı', 'bile', 'koru', 'muş', 'sun', '.']` | 10 units (`8` eligible words): `['Çok', 'özgünsün', ',', 'kopyaladığın', 'kişinin', 'yazım', 'hatalarını', 'bile', 'korumuşsun', '.']` |
| **IG / IxG `words`** | 10 merged items: `['Çok', 'özgünsün', ',', 'kopyaladığın', 'kişinin', 'yazım', 'hatalarını', 'bile', 'korumuşsun', '.']` | **Identical** 10 units (`8` eligible words) & identical `word_offsets` |
| **Unperturbed `faithfulness` Query** | `"Çok özgün sün , kopya ladığı n kişinin yazım hataları nı bile koru muş sun ."` (SHAP) vs. `"Çok özgünsün , ... ."` (IG/IxG) | `"Çok özgünsün, kopyaladığın kişinin yazım hatalarını bile korumuşsun."` (**exact verbatim** for all methods) |
| **Top-1 Masking Target (`"özgünsün"`)** | Masked `"özgün"` or `"sün"` alone in SHAP vs. whole `"özgünsün"` (with extra space before `,`) in IG/IxG | `"Çok [MASK], kopyaladığın kişinin yazım hatalarını bile korumuşsun."` (whole word masked, `,` preserved across all methods) |

---

## 5. Cross-Method Parity & Experimental Baseline Distinction

- **Shared Units & Selection Counts:** `run_tier2_xai.py` enforces `verify_records_surface_alignment({"partition_shap": shap_attrs, "input_x_gradient": ixg_attrs, "integrated_gradients": ig_attrs})`, guaranteeing identical `words`, `word_offsets`, and `eligible_indices` across all methods. `evaluate_random_baseline_faithfulness()` draws random scores exclusively on those identical `eligible_indices`, ensuring equal `k` counts for `top_k_fixed=(1,2,3)` and `top_k_fractions=(0.1,0.2,0.3)`.
- **Signed Polarity Preserved:** Positive scores indicate contribution toward `toxic (1)`; negative scores indicate contribution toward `clean (0)`. `_select_top_k_indices` ranks descending scores when `pred_label == 1` and ascending scores (`-scores`) when `pred_label == 0`.
- **Explicit Baseline References (Preserved Unchanged):**
  - `partition_shap`: `[MASK]` perturbation baseline (`baseline_reference: "[MASK]"`).
  - `integrated_gradients`: `[PAD]` embedding baseline preserving `[CLS]`/`[SEP]` (`baseline_reference: "[PAD]"`).
  - `input_x_gradient`: Local first-order input gradient (`baseline_reference: "none_local_gradient"`).
  - `faithfulness_perturbation`: ERASER-style `[MASK]` span replacement.

---

## 6. Tests Added and Exact Results

Expanded `tests/test_xai_pipeline.py` to 8 CPU tests covering WordPiece merging, Turkish morphology (`İstanbul'da`, `Iğdır'dan`, `İŞBİRLİĞİ`), NFD/NFC conservation, `OffsetPreservingTextMasker` verbatim reconstruction, real Tier 2 record (`syn2_004c0329b516ab14`) cross-method parity, whole-word faithfulness without artificial spaces, empty/whitespace/emoji/truncation edge cases, and alignment mismatch raising.

Command executed: `uv run pytest -v`

- **Result:** **`48 passed, 3 warnings in 15.43s`** (all 3 warnings are upstream `PendingDeprecationWarning` inside `shap/plots/colors/_colors.py`).
  - `tests/test_ablation_pipeline.py`: 2/2 passed
  - `tests/test_baseline_pipeline.py`: 8/8 passed
  - `tests/test_berturk_pipeline.py`: 6/6 passed
  - `tests/test_data_pipeline.py`: 7/7 passed
  - `tests/test_dataset_integrity.py`: 8/8 passed
  - `tests/test_environment.py`: 5/5 passed
  - `tests/test_tier2_pipeline.py`: 4/4 passed
  - `tests/test_xai_pipeline.py`: 8/8 passed

---

## 7. Ruff Results

Command executed:
`uv run ruff check src/ tests/ scripts/download_raw_data.py scripts/run_ablations.py scripts/run_prepare_tier2.py scripts/run_tier2_baseline.py scripts/run_tier2_berturk.py scripts/run_tier2_xai.py scripts/verify_gpu_results.py`

- **Result:** **`All checks passed!`** (0 errors).

---

## 8. Dataset & Model Integrity Verification

| Artifact | Verified Value / SHA-256 | Match? |
| :--- | :--- | :---: |
| `data/processed/test.parquet` (physical, $N=8,485$) | `1c5408bad5928752b39ee6471604954c4f93017ad5fe57b870c1cd49e0b479bd` | **YES** |
| `data/processed/test_membership.sha256` (semantic) | `7bd973c2e3bc33d5cc5f3010e631ea57fd62969e6a253c31d23a1d43de880174` | **YES** |
| `data/tier2/tier2_locked.parquet` (physical, $N=300$) | `ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb` | **YES** |
| `data/tier2/tier2_membership.sha256` (semantic) | `d8c082c6cbaafa872210cf562e732338046c6acd863ed5490d88dab8665a63a0` | **YES** |
| `external/gpu_handoff_upload/data/tier2/tier2_locked.parquet` | `ad8af14aaf92e88b8765cecc34bed047cbcdd72fa1cc01082527747f98a681fb` | **YES (untouched)** |
| `models/berturk/selected_model/model.safetensors` | `e99459c2fbbb40283dfef4c8d9dac07ff2869927c4bf285471caf204d1c01d59` | **YES** |

---

## 9. Remaining Methodological Limitations

1. **No Human Rationale Span Offsets in Tier 2 (`human_rationale_spans_available: false`):** This repair aligns faithfulness perturbations across SHAP, IG, IxG, and random baselines; it cannot create human rationale spans. Unless human spans are annotated, XAI results remain **model-intrinsic faithfulness** (Comprehensiveness/Sufficiency), not **human plausibility**.
2. **Tier 2 Synthetic Provenance:** `tier2_manifest.json` records `llm_drafted_synthetic_diagnostic_stress_test`.
3. **Different Attribution Baselines (`[MASK]` vs. `[PAD]`):** Partition SHAP and faithfulness perturbation replace words with `[MASK]`, whereas Integrated Gradients integrates from `[PAD]`.
4. **Fast Tokenizer Requirement:** Offset-based alignment requires `tokenizer.is_fast == True` (satisfied by all BERTurk / DistilBERTurk Hugging Face checkpoints).

---

## 10. Verdict: Safe for Full GPU Execution?

**YES — the implementation is now safe and ready for Phase 2 local RTX 4070 GPU execution** (`run_tier2_berturk.py`, repaired `run_tier2_xai.py`, `run_ablations.py`, and `package_gpu_results.sh`). No GPU training or full inference was executed in Phase 1.
