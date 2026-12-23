"""Unit tests for Tier 2 benchmark ingestion, cryptographic locking, and diagnostic evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from toxicity_detection.config import (
    TIER2_CHECKSUM_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
)
from toxicity_detection.data.tier2 import (
    EXPECTED_TIER2_COLUMNS,
    audit_tier2_annotations,
    compute_cohen_kappa,
    lock_tier2_benchmark,
    normalize_tier2_dataframe,
    verify_tier2_lockfiles,
)
from toxicity_detection.evaluation.tier2_eval import (
    evaluate_model_on_tier2,
    paired_tier2_comparison,
)


def _make_synthetic_tier2_df() -> pd.DataFrame:
    """Create a small synthetic Tier 2 table matching the exact 26-column schema."""
    rows = [
        # Implicit + sarcasm toxic
        {
            "record_id": "syn2_001",
            "text": "Harika açıklamışsın, önce daha iyi anlıyorduk.",
            "is_ambiguous": 0,
            "binary_disagreement": 0,
            "disagreement_fields": "",
            "span_disagreement": 0,
            "annotator_01_label_binary": 1,
            "annotator_02_label_binary": 1,
            "annotator_01_interpretation": "",
            "annotator_02_interpretation": "",
            "annotator_01_implicit": 1,
            "annotator_02_implicit": 1,
            "annotator_01_sarcasm": 1,
            "annotator_02_sarcasm": 1,
            "annotator_01_hard_negative": 0,
            "annotator_02_hard_negative": 0,
            "annotator_01_profanity": 0,
            "annotator_02_profanity": 0,
            "annotator_01_insult": 0,
            "annotator_02_insult": 0,
            "annotator_01_racist": 0,
            "annotator_02_racist": 0,
            "annotator_01_sexist": 0,
            "annotator_02_sexist": 0,
            "annotator_01_adult_harassment": 0,
            "annotator_02_adult_harassment": 0,
        },
        # Explicit toxic
        {
            "record_id": "syn2_002",
            "text": "Tam bir yeteneksizsin.",
            "is_ambiguous": 0,
            "binary_disagreement": 0,
            "disagreement_fields": "",
            "span_disagreement": 0,
            "annotator_01_label_binary": 1,
            "annotator_02_label_binary": 1,
            "annotator_01_interpretation": "",
            "annotator_02_interpretation": "",
            "annotator_01_implicit": 0,
            "annotator_02_implicit": 0,
            "annotator_01_sarcasm": 0,
            "annotator_02_sarcasm": 0,
            "annotator_01_hard_negative": 0,
            "annotator_02_hard_negative": 0,
            "annotator_01_profanity": 0,
            "annotator_02_profanity": 0,
            "annotator_01_insult": 1,
            "annotator_02_insult": 1,
            "annotator_01_racist": 0,
            "annotator_02_racist": 0,
            "annotator_01_sexist": 0,
            "annotator_02_sexist": 0,
            "annotator_01_adult_harassment": 0,
            "annotator_02_adult_harassment": 0,
        },
        # Hard negative clean
        {
            "record_id": "syn2_003",
            "text": "Kimseye aptal demek doğru değil.",
            "is_ambiguous": 0,
            "binary_disagreement": 0,
            "disagreement_fields": "",
            "span_disagreement": 0,
            "annotator_01_label_binary": 0,
            "annotator_02_label_binary": 0,
            "annotator_01_interpretation": "",
            "annotator_02_interpretation": "",
            "annotator_01_implicit": 0,
            "annotator_02_implicit": 0,
            "annotator_01_sarcasm": 0,
            "annotator_02_sarcasm": 0,
            "annotator_01_hard_negative": 1,
            "annotator_02_hard_negative": 1,
            "annotator_01_profanity": 0,
            "annotator_02_profanity": 0,
            "annotator_01_insult": 0,
            "annotator_02_insult": 0,
            "annotator_01_racist": 0,
            "annotator_02_racist": 0,
            "annotator_01_sexist": 0,
            "annotator_02_sexist": 0,
            "annotator_01_adult_harassment": 0,
            "annotator_02_adult_harassment": 0,
        },
        # Easy clean
        {
            "record_id": "syn2_004",
            "text": "Çorba çok güzel olmuş.",
            "is_ambiguous": 0,
            "binary_disagreement": 0,
            "disagreement_fields": "",
            "span_disagreement": 0,
            "annotator_01_label_binary": 0,
            "annotator_02_label_binary": 0,
            "annotator_01_interpretation": "",
            "annotator_02_interpretation": "",
            "annotator_01_implicit": 0,
            "annotator_02_implicit": 0,
            "annotator_01_sarcasm": 0,
            "annotator_02_sarcasm": 0,
            "annotator_01_hard_negative": 0,
            "annotator_02_hard_negative": 0,
            "annotator_01_profanity": 0,
            "annotator_02_profanity": 0,
            "annotator_01_insult": 0,
            "annotator_02_insult": 0,
            "annotator_01_racist": 0,
            "annotator_02_racist": 0,
            "annotator_01_sexist": 0,
            "annotator_02_sexist": 0,
            "annotator_01_adult_harassment": 0,
            "annotator_02_adult_harassment": 0,
        },
        # Ambiguous disagreement
        {
            "record_id": "syn2_005",
            "text": "Bu işi senin yapacağını düşünmemiştim.",
            "is_ambiguous": 1,
            "binary_disagreement": 1,
            "disagreement_fields": "label_binary,implicit,hard_negative",
            "span_disagreement": 0,
            "annotator_01_label_binary": 1,
            "annotator_02_label_binary": 0,
            "annotator_01_interpretation": "Küçümsüyor.",
            "annotator_02_interpretation": "Şaşırıyor.",
            "annotator_01_implicit": 1,
            "annotator_02_implicit": 0,
            "annotator_01_sarcasm": 0,
            "annotator_02_sarcasm": 0,
            "annotator_01_hard_negative": 0,
            "annotator_02_hard_negative": 1,
            "annotator_01_profanity": 0,
            "annotator_02_profanity": 0,
            "annotator_01_insult": 0,
            "annotator_02_insult": 0,
            "annotator_01_racist": 0,
            "annotator_02_racist": 0,
            "annotator_01_sexist": 0,
            "annotator_02_sexist": 0,
            "annotator_01_adult_harassment": 0,
            "annotator_02_adult_harassment": 0,
        },
    ]
    return pd.DataFrame(rows, columns=EXPECTED_TIER2_COLUMNS)


def test_cohen_kappa_exact():
    """Verify Cohen's kappa calculation for perfect and partial agreement."""
    res_perf = compute_cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0])
    assert res_perf["percent_agreement"] == 1.0
    assert res_perf["cohen_kappa"] == 1.0

    res_part = compute_cohen_kappa([1, 1, 0, 0], [1, 0, 0, 0])
    assert res_part["percent_agreement"] == 0.75
    assert 0.0 < res_part["cohen_kappa"] < 1.0


def test_tier2_lock_and_verify_roundtrip(tmp_path):
    """Verify deterministic normalization, locking, and lockfile verification."""
    raw_df = _make_synthetic_tier2_df()
    norm_df = normalize_tier2_dataframe(raw_df)
    assert len(norm_df) == 5
    assert int(norm_df["is_consensus"].sum()) == 4
    assert int(norm_df["slice_ambiguous"].sum()) == 1

    audit = audit_tier2_annotations(norm_df)
    assert audit["slice_counts"]["implicit_toxic"] == 1
    assert audit["slice_counts"]["hard_negative_clean"] == 1
    assert audit["provenance"]["human_rationale_spans_available"] is False

    manifest = lock_tier2_benchmark(norm_df, out_dir=tmp_path, source_numbers_path=None)
    assert manifest["slice_counts"]["total_records"] == 5

    verified = verify_tier2_lockfiles(
        tmp_path / "tier2_locked.parquet",
        tmp_path / "tier2_checksum.sha256",
        tmp_path / "tier2_membership.sha256",
    )
    assert len(verified) == 5


def test_tier2_evaluation_and_paired_bootstrap():
    """Verify Tier 2 diagnostic contrasts and paired bootstrap comparison."""
    df = normalize_tier2_dataframe(_make_synthetic_tier2_df())
    # Model A predicts all 4 consensus items correctly; Model B misses implicit and hard negative
    pred_a = np.array([1, 1, 0, 0, 1])
    prob_a = np.array([0.9, 0.95, 0.1, 0.05, 0.6])
    pred_b = np.array([0, 1, 1, 0, 0])

    eval_a = evaluate_model_on_tier2(df, pred_a, prob_a, n_bootstraps=100, seed=42)
    assert eval_a["binary_contrasts"]["consensus_overall"]["macro_f1"] == 1.0
    assert eval_a["binary_contrasts"]["implicit_vs_hard_negative"]["macro_f1"] == 1.0
    assert eval_a["single_class_slices"]["implicit_toxic"]["accuracy_or_recall"] == 1.0
    assert eval_a["ambiguous_slice"]["support"] == 1

    comp = paired_tier2_comparison(df, pred_a, pred_b, n_bootstraps=100, seed=42)
    assert comp["consensus_overall"]["observed_delta"] > 0.0
    assert "laplace_p_value_one_sided" in comp["consensus_overall"]


def test_locked_tier2_benchmark_integrity():
    """Verify the real locked Tier 2 dataset on disk passes SHA-256 lock checks."""
    df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH,
        TIER2_CHECKSUM_PATH,
        TIER2_MEMBERSHIP_PATH,
    )
    assert len(df) == 300
    assert int(df["is_consensus"].sum()) == 283
    assert int(df["slice_ambiguous"].sum()) == 17
