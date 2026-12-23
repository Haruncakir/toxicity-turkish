#!/usr/bin/env python3
"""CLI runner for Phase 6: Evaluate locked TF-IDF baseline on locked Tier 2 benchmark (CPU)."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

import joblib
import numpy as np

from toxicity_detection.config import (
    BASELINES_DIR,
    RANDOM_SEED,
    TIER2_CHECKSUM_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_REPORTS_DIR,
)
from toxicity_detection.data.tier2 import verify_tier2_lockfiles
from toxicity_detection.evaluation.tier2_eval import evaluate_model_on_tier2

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("tier2_baseline")


def main() -> int:
    """Run locked TF-IDF + Logistic Regression baseline on locked Tier 2 dataset."""
    logger.info("=== Phase 6 — Tier 2 Classical TF-IDF Baseline Evaluation (CPU) ===")

    tier2_df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH,
        TIER2_CHECKSUM_PATH,
        TIER2_MEMBERSHIP_PATH,
    )
    logger.info("Tier 2 lockfiles verified (%d records).", len(tier2_df))

    pipe_path = BASELINES_DIR / "selected_baseline" / "pipeline.joblib"
    if not pipe_path.exists():
        raise FileNotFoundError(
            f"Selected TF-IDF baseline artifact not found: {pipe_path}. "
            "Run scripts/run_tfidf_baseline.py first."
        )

    tfidf_pipe = joblib.load(pipe_path)
    preds = tfidf_pipe.predict(tier2_df["text"]).astype(int)
    probs = tfidf_pipe.predict_proba(tier2_df["text"])[:, 1].astype(float)

    metrics = evaluate_model_on_tier2(
        tier2_df=tier2_df,
        y_pred=preds,
        y_prob=probs,
        n_bootstraps=10000,
        seed=RANDOM_SEED,
    )

    TIER2_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    pred_df = tier2_df[
        [
            "record_id",
            "text",
            "is_consensus",
            "label_consensus",
            "primary_slice",
            "slice_implicit_toxic",
            "slice_sarcasm_toxic",
            "slice_explicit_toxic",
            "slice_hard_negative",
            "slice_easy_clean",
            "slice_ambiguous",
        ]
    ].copy()
    pred_df["tfidf_pred"] = preds
    pred_df["tfidf_prob_toxic"] = np.round(probs, 4)

    pred_csv_path = TIER2_REPORTS_DIR / "tfidf_tier2_predictions.csv"
    pred_df.to_csv(pred_csv_path, index=False, encoding="utf-8")

    metrics_payload = {
        "model_id": "tfidf_combined_c10.0",
        "model_name": "TF-IDF Word+Char + LogReg (C=10.0)",
        "evaluation_timestamp": datetime.now(UTC).isoformat(),
        "seed": RANDOM_SEED,
        "metrics": metrics,
    }
    metrics_json_path = TIER2_REPORTS_DIR / "tfidf_tier2_metrics.json"
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    # Verify Tier 2 lockfiles remain unchanged post-evaluation
    verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH,
        TIER2_CHECKSUM_PATH,
        TIER2_MEMBERSHIP_PATH,
    )

    ov = metrics["binary_contrasts"]["consensus_overall"]
    imp_hn = metrics["binary_contrasts"]["implicit_vs_hard_negative"]
    logger.info(
        "TF-IDF Tier 2 Consensus (N=%d): Macro-F1=%.4f (95%% CI: [%.4f, %.4f]) | Acc=%.4f | Toxic Recall=%.4f | Clean Recall=%.4f",
        ov["support_total"],
        ov["macro_f1"],
        ov["macro_f1_bootstrap"]["ci_lower"],
        ov["macro_f1_bootstrap"]["ci_upper"],
        ov["accuracy"],
        ov["recall_toxic"],
        ov["recall_clean"],
    )
    logger.info(
        "TF-IDF Implicit vs Hard-Neg (N=%d): Macro-F1=%.4f (95%% CI: [%.4f, %.4f])",
        imp_hn["support_total"],
        imp_hn["macro_f1"],
        imp_hn["macro_f1_bootstrap"]["ci_lower"],
        imp_hn["macro_f1_bootstrap"]["ci_upper"],
    )
    for sl_name, sl_m in metrics["single_class_slices"].items():
        logger.info(
            "  Slice %-22s (N=%3d): Correct=%3d/%3d (%.2f%%) | Mean p(toxic)=%.4f",
            sl_name,
            sl_m["support"],
            sl_m["correct_count"],
            sl_m["support"],
            sl_m["accuracy_or_recall"] * 100.0,
            sl_m["mean_prob_toxic"],
        )
    logger.info("Saved Tier 2 TF-IDF baseline artifacts to %s", TIER2_REPORTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
