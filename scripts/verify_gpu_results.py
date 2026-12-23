#!/usr/bin/env python3
"""Phase 9 Integrity Verifier: Validate returned GPU handoff archive and artifacts."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

from toxicity_detection.config import (
    ABLATIONS_REPORTS_DIR,
    TIER2_CHECKSUM_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_REPORTS_DIR,
    TIER2_XAI_REPORTS_DIR,
)
from toxicity_detection.data.tier2 import verify_tier2_lockfiles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("verify_gpu_results")


def main() -> int:
    """Validate completeness, lockfiles, row counts, and zero-NaN invariants on GPU outputs."""
    logger.info("=== Phase 9 — GPU Handoff Result Integrity Audit ===")

    tier2_df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH, TIER2_CHECKSUM_PATH, TIER2_MEMBERSHIP_PATH
    )
    logger.info("[OK] Tier 2 lockfiles intact (%d records).", len(tier2_df))

    required_tier2 = [
        TIER2_REPORTS_DIR / "berturk_tier2_predictions.csv",
        TIER2_REPORTS_DIR / "berturk_tier2_metrics.json",
        TIER2_REPORTS_DIR / "tier2_paired_bootstrap.json",
        TIER2_XAI_REPORTS_DIR / "partition_shap_attributions.jsonl",
        TIER2_XAI_REPORTS_DIR / "input_x_gradient_attributions.jsonl",
        TIER2_XAI_REPORTS_DIR / "integrated_gradients_attributions.jsonl",
        TIER2_XAI_REPORTS_DIR / "faithfulness_summary.json",
        TIER2_XAI_REPORTS_DIR / "xai_runtime_metadata.json",
    ]
    required_ablations = [
        ABLATIONS_REPORTS_DIR / "berturk_uncased_report.json",
        ABLATIONS_REPORTS_DIR / "distilberturk_cased_report.json",
        ABLATIONS_REPORTS_DIR / "ablation_summary.json",
    ]

    missing_t2 = [str(p) for p in required_tier2 if not p.exists()]
    missing_ab = [str(p) for p in required_ablations if not p.exists()]

    if missing_t2:
        logger.error("Missing Tier 2 / XAI files: %s", missing_t2)
        return 1
    logger.info("[OK] All %d Tier 2 & XAI files present.", len(required_tier2))

    # Verify Tier 2 BERTurk predictions
    pred_df = pd.read_csv(TIER2_REPORTS_DIR / "berturk_tier2_predictions.csv")
    assert len(pred_df) == 300, f"Expected 300 Tier 2 predictions, got {len(pred_df)}"
    assert pred_df["berturk_prob_toxic"].isna().sum() == 0, "NaN in berturk_prob_toxic!"
    assert pred_df["tfidf_prob_toxic"].isna().sum() == 0, "NaN in tfidf_prob_toxic!"
    logger.info("[OK] berturk_tier2_predictions.csv verified (300 rows, 0 NaNs).")

    # Verify XAI JSONL line counts
    for name in [
        "partition_shap_attributions.jsonl",
        "input_x_gradient_attributions.jsonl",
        "integrated_gradients_attributions.jsonl",
    ]:
        lines = [
            json.loads(line)
            for line in Path(TIER2_XAI_REPORTS_DIR / name).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) == 300, f"{name}: expected 300 records, got {len(lines)}"
        logger.info("[OK] %s verified (300 attribution records).", name)

    if missing_ab:
        logger.warning(
            "Ablation artifacts not yet present (%s). If you ran --only-tier2-xai, run --only-ablations next.",
            missing_ab,
        )
    else:
        for ab_key in ["berturk_uncased", "distilberturk_cased"]:
            t1_p = pd.read_csv(ABLATIONS_REPORTS_DIR / f"{ab_key}_tier1_predictions.csv")
            t2_p = pd.read_csv(ABLATIONS_REPORTS_DIR / f"{ab_key}_tier2_predictions.csv")
            assert len(t1_p) == 8485, f"{ab_key} Tier 1 rows != 8485"
            assert len(t2_p) == 300, f"{ab_key} Tier 2 rows != 300"
            assert t1_p["prob_toxic"].isna().sum() == 0
            assert t2_p["prob_toxic"].isna().sum() == 0
            logger.info("[OK] Ablation %s verified (Tier1=8485, Tier2=300, 0 NaNs).", ab_key)

    logger.info("=== GPU Handoff Verification PASSED ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
