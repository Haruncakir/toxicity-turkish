"""Unit tests for Phase 4 qualitative error-review validation and aggregate summarization."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "summarize_error_review.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("summarize_error_review", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_row(idx: int, **overrides: str) -> dict[str, str]:
    row = {
        "record_id": f"syn_err_{idx:02d}",
        "text": f"Sentetik test cümlesi numara {idx:02d}.",
        "label_consensus": "1",
        "primary_slice": "implicit_toxic",
        "slice_sarcasm_toxic": "False",
        "berturk_pred": "0",
        "berturk_prob_toxic": "0.12",
        "tfidf_pred": "0",
        "tfidf_prob_toxic": "0.21",
        "berturk_error_type": "false_negative",
        "model_interaction": "shared_error",
        "auto_error_category": "fn_missed_implicit_nonsarcastic",
        "label_binary_defensible": "yes",
        "hostility_mode": "implicit",
        "targeted_hostility": "1",
        "auto_category_appropriate": "yes",
        "alternative_category": "",
        "explanation": "Synthetic qualitative error rationale.",
        "reviewer_confidence": "high",
        "reviewer_notes": "Synthetic reviewer note.",
    }
    row.update(overrides)
    return row


def test_deterministic_aggregation_and_zero_text_or_id_leakage(tmp_path: Path) -> None:
    mod = _load_mod()
    rows = [
        # 2 FN shared (1 corrected implicit -> sarcastic)
        _sample_row(0),
        _sample_row(
            1,
            auto_category_appropriate="no",
            alternative_category="fn_missed_sarcastic_toxicity",
            hostility_mode="sarcastic",
            reviewer_confidence="medium",
        ),
        # 1 FN berturk_introduced_error (tfidf_pred=1)
        _sample_row(
            2,
            model_interaction="berturk_introduced_error",
            tfidf_pred="1",
            auto_error_category="fn_missed_sarcastic_toxicity",
            hostility_mode="sarcastic",
        ),
        # 1 FP shared
        _sample_row(
            3,
            label_consensus="0",
            primary_slice="hard_negative_clean",
            berturk_pred="1",
            tfidf_pred="1",
            berturk_error_type="false_positive",
            model_interaction="shared_error",
            auto_error_category="fp_hard_negative_lexical_or_topic_trigger",
            hostility_mode="none",
            targeted_hostility="0",
        ),
    ]
    csv_path = tmp_path / "reviewed.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    s1 = mod.summarize_reviewed_errors(csv_path, expected_n=4)
    s2 = mod.summarize_reviewed_errors(csv_path, expected_n=4)
    assert s1 == s2

    assert s1["review_methodology"]["n_reviewed"] == 4
    assert s1["quota_accounting"]["auto_error_category"] == {
        "fn_missed_implicit_nonsarcastic": 2,
        "fn_missed_sarcastic_toxicity": 1,
        "fp_hard_negative_lexical_or_topic_trigger": 1,
    }
    assert s1["qualitative_review_distributions"]["hostility_mode"] == {
        "sarcastic": 2,
        "implicit": 1,
        "none": 1,
    }
    assert s1["automatic_category_validation"]["inappropriate_count"] == 1
    assert s1["automatic_category_validation"]["corrections"] == [
        {
            "from_category": "fn_missed_implicit_nonsarcastic",
            "to_category": "fn_missed_sarcastic_toxicity",
            "count": 1,
        }
    ]
    assert s1["model_comparison_overlap"]["false_negatives"]["tfidf_detected_attacks"] == 1
    assert s1["model_comparison_overlap"]["overall_totals"] == {
        "shared_errors": 3,
        "berturk_introduced_errors": 1,
    }
    assert s1["confidence_uncertainty_audit"]["medium_confidence_count"] == 1

    # Ensure zero raw text, record_ids, or row explanations appear in JSON output
    dumped = json.dumps(s1)
    assert "syn_err_" not in dumped
    assert "Sentetik test cümlesi" not in dumped
    assert "Synthetic qualitative error rationale" not in dumped


@pytest.mark.parametrize(
    ("overrides", "err_match"),
    [
        ({"explanation": ""}, "missing required explanation"),
        ({"label_binary_defensible": ""}, "label_binary_defensible"),
        ({"hostility_mode": "unknown_mode"}, "hostility_mode"),
        ({"reviewer_confidence": "very_high"}, "reviewer_confidence"),
        ({"hostility_mode": "none", "targeted_hostility": "1"}, "requires targeted_hostility='0'"),
        ({"hostility_mode": "implicit", "targeted_hostility": "0"}, "requires targeted_hostility='1'"),
        (
            {"auto_category_appropriate": "no", "alternative_category": ""},
            "requires non-empty alternative_category",
        ),
        (
            {
                "auto_category_appropriate": "yes",
                "alternative_category": "fn_missed_sarcastic_toxicity",
            },
            "requires empty alternative_category",
        ),
    ],
)
def test_validation_rejects_missing_invalid_and_inconsistent_fields(
    tmp_path: Path, overrides: dict[str, str], err_match: str
) -> None:
    mod = _load_mod()
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame([_sample_row(0, **overrides)]).to_csv(csv_path, index=False)
    with pytest.raises(ValueError, match=err_match):
        mod.summarize_reviewed_errors(csv_path, expected_n=1)


def test_real_reviewed_csv_and_generated_summary_parity() -> None:
    mod = _load_mod()
    rev_path = ROOT / "data" / "annotation_review" / "error_review_40_reviewed.csv"
    tpl_path = ROOT / "data" / "annotation_review" / "error_review_40.csv"
    if not rev_path.exists():
        pytest.skip("error_review_40_reviewed.csv not present locally.")

    summary = mod.summarize_reviewed_errors(rev_path, template_path=tpl_path, expected_n=40)
    assert summary["review_methodology"]["n_reviewed"] == 40
    assert summary["qualitative_review_distributions"]["label_binary_defensible"] == {"yes": 40}
    assert summary["qualitative_review_distributions"]["hostility_mode"] == {
        "sarcastic": 15,
        "none": 11,
        "implicit": 9,
        "explicit": 5,
    }
    assert summary["qualitative_review_distributions"]["targeted_hostility"] == {"1": 29, "0": 11}
    assert summary["automatic_category_validation"]["appropriate_count"] == 35
    assert summary["automatic_category_validation"]["inappropriate_count"] == 5
    assert summary["confidence_uncertainty_audit"]["medium_confidence_count"] == 4
    dumped = json.dumps(summary)
    assert "syn2_" not in dumped
