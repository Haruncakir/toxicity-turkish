"""Unit tests for Phase 4 human-gold evaluation, strict bootstrap gate, and SHAP plausibility."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_phase4_human_gold_eval.py"


def _load_phase4_module():
    spec = importlib.util.spec_from_file_location("run_phase4_human_gold_eval", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_strict_bootstrap_ci_gate_distinguishes_point_estimate_from_ci_lower() -> None:
    mod = _load_phase4_module()
    # Construct paired arrays where model A beats B by ~+0.06, yet CI lower is below +0.020
    y_true = np.array([0, 1] * 30)
    pred_a = y_true.copy()
    pred_a[0:8] = 1 - pred_a[0:8]
    pred_b = y_true.copy()
    pred_b[0:12] = 1 - pred_b[0:12]

    res = mod._paired_bootstrap_with_laplace(y_true, pred_a, pred_b, n_bootstraps=1000, seed=42)
    assert res["observed_delta"] > 0.020
    assert res["ci_lower"] < 0.020
    assert res["passes_strict_ci_practical_gate"] is False
    expected_p = round((res["n_nonpos_replicates"] + 1) / 1001, 6)
    assert res["laplace_p_value_one_sided"] == expected_p


def test_positive_shap_selection_never_flips_negative_scores() -> None:
    mod = _load_phase4_module()
    # Even if an example has negative scores on most tokens, positive_only keeps strictly score > 0
    eligible = [0, 1, 2, 3, 4]
    scores = [-0.45, 0.30, -0.10, 0.0, 0.12]
    sel_pos = mod._select_positive_toxic_words(eligible, scores, k_target=3, positive_only=True)
    assert sel_pos == [1, 4]

    # Unfiltered descending still ranks raw toxic score descending (never abs(score)!)
    sel_all = mod._select_positive_toxic_words(eligible, scores, k_target=3, positive_only=False)
    assert sel_all == [1, 4, 3]


def test_shap_plausibility_turkish_surface_mask_and_matched_random(tmp_path: Path) -> None:
    mod = _load_phase4_module()
    # Synthetic Turkish toxic texts with diacritics
    txt1 = "Çok teşekkürler, işini yine yarım bırakmışsın!"
    txt2 = "Senin gibi sorumsuz biriyle çalışma şansımız yok."
    # Verify exact spans
    s1_start = txt1.index("yarım bırakmışsın")
    s1_end = s1_start + len("yarım bırakmışsın")
    s2_start = txt2.index("sorumsuz")
    s2_end = s2_start + len("sorumsuz")

    gold_df = pd.DataFrame(
        [
            {
                "record_id": "t1",
                "text": txt1,
                "label_binary": "1",
                "interpretation_category": "sarcastic_attack",
                "rationale_spans_json": json.dumps([[s1_start, s1_end]]),
            },
            {
                "record_id": "t2",
                "text": txt2,
                "label_binary": "1",
                "interpretation_category": "explicit_attack",
                "rationale_spans_json": json.dumps([[s2_start, s2_end]]),
            },
            {
                "record_id": "c1",
                "text": "Bugün hava çok güzel görünüyor.",
                "label_binary": "0",
                "interpretation_category": "easy_clean",
                "rationale_spans_json": "[]",
            },
        ]
    )
    gold_path = tmp_path / "gold.csv"
    gold_df.to_csv(gold_path, index=False)

    # Construct matching SHAP JSONL aligned via segment_surface_units
    from toxicity_detection.explainability.alignment import segment_surface_units

    jsonl_path = tmp_path / "shap.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rid, txt, target_word in [("t1", txt1, "bırakmışsın"), ("t2", txt2, "sorumsuz")]:
            units = segment_surface_units(txt)
            elig = [u.index for u in units if u.is_word]
            scores = [0.85 if u.text == target_word else -0.05 for u in units]
            rec = {
                "record_id": rid,
                "text": txt,
                "words": [u.text for u in units],
                "word_offsets": [[u.start, u.end] for u in units],
                "word_scores": scores,
                "eligible_indices": elig,
            }
            f.write(json.dumps(rec) + "\n")

    res = mod.evaluate_shap_plausibility(
        gold_path, jsonl_path, n_random_trials=200, n_bootstraps=500, seed=42
    )
    assert res["population"]["total_human_toxic"] == 2
    assert res["population"]["evaluated_n"] == 2
    assert res["population"]["alignment_failures"] == []

    # At k=1, both examples selected exact human target words -> precision=1.0, coverage=1.0
    k1 = res["primary_positive_only"]["overall_toxic"]["by_k"]["fixed_k_1"]
    assert k1["precision"]["shap_mean"] == 1.0
    assert k1["coverage"]["shap_mean"] == 1.0
    assert k1["precision"]["random_mean"] < 1.0
    assert k1["f1"]["diff"] > 0.0


def test_real_phase4_reports_consistency_and_denominators() -> None:
    report_dir = ROOT / "reports" / "human_gold"
    if not (report_dir / "model_metrics.json").exists():
        return

    integrity = json.loads((report_dir / "human_gold_integrity.json").read_text(encoding="utf-8"))
    models = json.loads((report_dir / "model_metrics.json").read_text(encoding="utf-8"))
    slices = json.loads((report_dir / "slice_metrics.json").read_text(encoding="utf-8"))
    shap = json.loads((report_dir / "shap_plausibility.json").read_text(encoding="utf-8"))
    err = json.loads((report_dir / "error_comparison.json").read_text(encoding="utf-8"))

    assert integrity["record_integrity"]["n_rows"] == 300
    assert integrity["adjudication_provenance"]["unresolved_disagreements"] == 0
    assert models["n_total"] == 300
    assert models["sensitivity_n_excluded"] + models["sensitivity_n_retained"] == 300
    assert slices["single_class_subsets"]["toxic_implicit_attacks"]["n"] == 102
    assert slices["binary_contrasts"]["human_implicit_vs_hard_negative"]["n"] == 152
    assert shap["population"]["evaluated_n"] == 195
    assert err["error_review_40_audit"]["n_rows"] == 40
