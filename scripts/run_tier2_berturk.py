#!/usr/bin/env python3
"""CLI runner for GPU Stage: Evaluate fine-tuned BERTurk on locked Tier 2 benchmark vs. TF-IDF."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import torch

from toxicity_detection.config import (
    BASELINES_DIR,
    BERTURK_SELECTED_MODEL_DIR,
    MEANINGFUL_DIFFERENCE_DELTA,
    RANDOM_SEED,
    TIER2_CHECKSUM_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_REPORTS_DIR,
)
from toxicity_detection.data.tier2 import verify_tier2_lockfiles
from toxicity_detection.evaluation.tier2_eval import (
    evaluate_model_on_tier2,
    paired_tier2_comparison,
)
from toxicity_detection.models.ablations import predict_texts
from toxicity_detection.models.berturk import DEFAULT_MAX_LENGTH, load_berturk_artifact

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("tier2_berturk")


def main() -> int:
    """Evaluate fine-tuned BERTurk on locked Tier 2 and compare against TF-IDF baseline."""
    parser = argparse.ArgumentParser(description="Tier 2 BERTurk Evaluation & Paired Bootstrap")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstraps", type=int, default=10000)
    args = parser.parse_args()

    logger.info("=== Tier 2 Fine-Tuned BERTurk Evaluation & Paired Comparison ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Execution device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))

    tier2_df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH,
        TIER2_CHECKSUM_PATH,
        TIER2_MEMBERSHIP_PATH,
    )
    logger.info("Tier 2 lockfiles verified (%d records).", len(tier2_df))

    # Load or compute TF-IDF Tier 2 baseline predictions
    TIER2_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    tfidf_csv_path = TIER2_REPORTS_DIR / "tfidf_tier2_predictions.csv"
    if tfidf_csv_path.exists():
        tfidf_df = pd.read_csv(tfidf_csv_path).sort_values(by="record_id").reset_index(drop=True)
        if not (tfidf_df["record_id"].values == tier2_df["record_id"].values).all():
            raise ValueError("TF-IDF Tier 2 predictions record_id alignment mismatch!")
        tfidf_preds = tfidf_df["tfidf_pred"].to_numpy(dtype=int)
        tfidf_probs = tfidf_df["tfidf_prob_toxic"].to_numpy(dtype=float)
        logger.info("Loaded existing TF-IDF Tier 2 predictions from %s", tfidf_csv_path)
    else:
        pipe_path = BASELINES_DIR / "selected_baseline" / "pipeline.joblib"
        if not pipe_path.exists():
            raise FileNotFoundError(
                f"Neither {tfidf_csv_path} nor {pipe_path} found. Run scripts/run_tfidf_baseline.py first."
            )
        logger.info("Computing TF-IDF Tier 2 predictions from %s...", pipe_path)
        tfidf_pipe = joblib.load(pipe_path)
        tfidf_preds = tfidf_pipe.predict(tier2_df["text"]).astype(int)
        tfidf_probs = tfidf_pipe.predict_proba(tier2_df["text"])[:, 1].astype(float)
        tfidf_metrics = evaluate_model_on_tier2(
            tier2_df=tier2_df,
            y_pred=tfidf_preds,
            y_prob=tfidf_probs,
            n_bootstraps=args.bootstraps,
            seed=RANDOM_SEED,
        )
        with open(TIER2_REPORTS_DIR / "tfidf_tier2_metrics.json", "w", encoding="utf-8") as f:
            json.dump(
                {
                    "model_id": "tfidf_combined_c10.0",
                    "model_name": "TF-IDF Word+Char + LogReg (C=10.0)",
                    "evaluation_timestamp": datetime.now(UTC).isoformat(),
                    "seed": RANDOM_SEED,
                    "metrics": tfidf_metrics,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    # Load fine-tuned BERTurk checkpoint
    if not (BERTURK_SELECTED_MODEL_DIR / "model.safetensors").exists():
        raise FileNotFoundError(
            f"Missing fine-tuned BERTurk weights at {BERTURK_SELECTED_MODEL_DIR / 'model.safetensors'}. "
            "Ensure your trained checkpoint is in models/berturk/selected_model/ or run scripts/run_berturk.py."
        )

    model, tokenizer, exp_config = load_berturk_artifact(BERTURK_SELECTED_MODEL_DIR, device=device)
    max_length = int(exp_config.get("max_length", DEFAULT_MAX_LENGTH))

    t0 = time.time()
    berturk_preds, berturk_probs = predict_texts(
        model=model,
        tokenizer=tokenizer,
        texts=tier2_df["text"].tolist(),
        device=device,
        max_length=max_length,
        batch_size=args.batch_size,
        num_workers=0,
    )
    eval_seconds = round(time.time() - t0, 3)

    berturk_metrics = evaluate_model_on_tier2(
        tier2_df=tier2_df,
        y_pred=berturk_preds,
        y_prob=berturk_probs,
        n_bootstraps=args.bootstraps,
        seed=RANDOM_SEED,
    )

    paired_boot = paired_tier2_comparison(
        tier2_df=tier2_df,
        pred_a=berturk_preds,
        pred_b=tfidf_preds,
        n_bootstraps=args.bootstraps,
        seed=RANDOM_SEED,
        delta_min=MEANINGFUL_DIFFERENCE_DELTA,
    )

    # Save aligned predictions CSV with interaction taxonomy
    aligned_df = tier2_df[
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
            "annotator_01_label_binary",
            "annotator_02_label_binary",
            "annotator_01_interpretation",
            "annotator_02_interpretation",
        ]
    ].copy()
    aligned_df["tfidf_pred"] = tfidf_preds
    aligned_df["tfidf_prob_toxic"] = np.round(tfidf_probs, 4)
    aligned_df["berturk_pred"] = berturk_preds
    aligned_df["berturk_prob_toxic"] = np.round(berturk_probs, 4)

    is_cons = aligned_df["is_consensus"]
    b_wrong = is_cons & (aligned_df["berturk_pred"] != aligned_df["label_consensus"])
    t_wrong = is_cons & (aligned_df["tfidf_pred"] != aligned_df["label_consensus"])

    aligned_df["berturk_error_type"] = "ambiguous"
    aligned_df.loc[is_cons & (~b_wrong), "berturk_error_type"] = "correct"
    aligned_df.loc[b_wrong & (aligned_df["berturk_pred"] == 1), "berturk_error_type"] = "false_positive"
    aligned_df.loc[b_wrong & (aligned_df["berturk_pred"] == 0), "berturk_error_type"] = "false_negative"

    aligned_df["model_interaction"] = "ambiguous"
    aligned_df.loc[is_cons & (~b_wrong) & (~t_wrong), "model_interaction"] = "both_correct"
    aligned_df.loc[is_cons & b_wrong & t_wrong, "model_interaction"] = "shared_error"
    aligned_df.loc[is_cons & (~b_wrong) & t_wrong, "model_interaction"] = "berturk_corrected_tfidf"
    aligned_df.loc[is_cons & b_wrong & (~t_wrong), "model_interaction"] = "berturk_introduced_error"

    pred_out = TIER2_REPORTS_DIR / "berturk_tier2_predictions.csv"
    aligned_df.to_csv(pred_out, index=False, encoding="utf-8")

    with open(TIER2_REPORTS_DIR / "berturk_tier2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_id": exp_config.get("model_id", "dbmdz/bert-base-turkish-cased"),
                "revision": exp_config.get("revision"),
                "evaluation_timestamp": datetime.now(UTC).isoformat(),
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "eval_duration_seconds": eval_seconds,
                "seed": RANDOM_SEED,
                "metrics": berturk_metrics,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(TIER2_REPORTS_DIR / "tier2_paired_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_a": "berturk_cased",
                "model_b": "tfidf_combined_c10.0",
                "n_bootstraps": args.bootstraps,
                "seed": RANDOM_SEED,
                "delta_min": MEANINGFUL_DIFFERENCE_DELTA,
                "contrasts": paired_boot,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Verify Tier 2 lockfiles post-evaluation
    verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH,
        TIER2_CHECKSUM_PATH,
        TIER2_MEMBERSHIP_PATH,
    )

    ov_b = paired_boot["consensus_overall"]
    imp_b = paired_boot["implicit_vs_hard_negative"]
    logger.info(
        "Tier 2 Consensus (N=%d): TF-IDF=%.4f -> BERTurk=%.4f | Delta=%+.4f (95%% CI: [%.4f, %.4f], p_laplace=%.6f)",
        ov_b["support"],
        ov_b["model_b_macro_f1"],
        ov_b["model_a_macro_f1"],
        ov_b["observed_delta"],
        ov_b["ci_lower"],
        ov_b["ci_upper"],
        ov_b["laplace_p_value_one_sided"],
    )
    logger.info(
        "Tier 2 Implicit vs Hard-Neg (N=%d): TF-IDF=%.4f -> BERTurk=%.4f | Delta=%+.4f (95%% CI: [%.4f, %.4f], p_laplace=%.6f)",
        imp_b["support"],
        imp_b["model_b_macro_f1"],
        imp_b["model_a_macro_f1"],
        imp_b["observed_delta"],
        imp_b["ci_lower"],
        imp_b["ci_upper"],
        imp_b["laplace_p_value_one_sided"],
    )
    logger.info("Saved all Tier 2 BERTurk artifacts to %s", TIER2_REPORTS_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
