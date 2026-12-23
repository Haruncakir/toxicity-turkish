#!/usr/bin/env python3
"""CLI runner for GPU Stage: Graduate Architecture Ablations (BERTurk Uncased & DistilBERTurk Cased)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
import torch

from toxicity_detection.config import (
    ABLATIONS_MODELS_DIR,
    ABLATIONS_REPORTS_DIR,
    BERTURK_REPORTS_DIR,
    MEANINGFUL_DIFFERENCE_DELTA,
    PROCESSED_TEST_PATH,
    PROCESSED_TRAIN_PATH,
    PROCESSED_VAL_PATH,
    RANDOM_SEED,
    TEST_CHECKSUM_PATH,
    TEST_MEMBERSHIP_PATH,
    TIER2_CHECKSUM_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_REPORTS_DIR,
)
from toxicity_detection.data import compute_file_sha256, compute_membership_hash
from toxicity_detection.data.tier2 import verify_tier2_lockfiles
from toxicity_detection.evaluation import (
    compute_classification_metrics,
    compute_source_sliced_metrics,
    paired_bootstrap_macro_f1,
)
from toxicity_detection.evaluation.tier2_eval import (
    bootstrap_single_model_macro_f1,
    evaluate_model_on_tier2,
    paired_tier2_comparison,
)
from toxicity_detection.models.ablations import (
    ABLATION_SPECS,
    load_ablation_model,
    load_ablation_tokenizer,
    predict_texts,
    train_and_refit_ablation,
)
from toxicity_detection.models.berturk import DEFAULT_MAX_LENGTH, load_berturk_artifact

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("run_ablations")


def _verify_tier1_lock() -> pd.DataFrame:
    """Verify Tier 1 test set SHA-256 physical and semantic checksums."""
    file_sha = compute_file_sha256(PROCESSED_TEST_PATH)
    rec_file_sha = TEST_CHECKSUM_PATH.read_text(encoding="utf-8").strip()
    if file_sha != rec_file_sha:
        raise ValueError(f"Tier 1 test physical SHA mismatch: expected {rec_file_sha}, got {file_sha}")
    test_df = pd.read_parquet(PROCESSED_TEST_PATH)
    mem_sha = compute_membership_hash(test_df)
    rec_mem_sha = TEST_MEMBERSHIP_PATH.read_text(encoding="utf-8").strip()
    if mem_sha != rec_mem_sha:
        raise ValueError(f"Tier 1 test semantic SHA mismatch: expected {rec_mem_sha}, got {mem_sha}")
    return test_df


def main() -> int:
    """Train, refit, and evaluate controlled architecture ablations on Tier 1 and Tier 2."""
    parser = argparse.ArgumentParser(description="Graduate Architecture Ablations Runner")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(ABLATION_SPECS.keys()),
        default=list(ABLATION_SPECS.keys()),
        help="Ablation models to run",
    )
    parser.add_argument("--skip-existing", action="store_true", help="Skip models with existing report JSON")
    parser.add_argument("--eval-only", action="store_true", help="Only evaluate saved ablation checkpoints")
    parser.add_argument("--max-epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--bootstraps", type=int, default=10000)
    args = parser.parse_args()

    logger.info("=== Graduate Architecture Ablations (%s) ===", ", ".join(args.models))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Execution device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))

    # Preflight lock checks
    test_df = _verify_tier1_lock()
    tier2_df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH, TIER2_CHECKSUM_PATH, TIER2_MEMBERSHIP_PATH
    )
    train_df = pd.read_parquet(PROCESSED_TRAIN_PATH)
    val_df = pd.read_parquet(PROCESSED_VAL_PATH)
    logger.info(
        "Locks verified: Tier 1 Train=%d Val=%d Test=%d | Tier 2=%d",
        len(train_df),
        len(val_df),
        len(test_df),
        len(tier2_df),
    )

    # Load reference predictions for paired bootstrap vs. main BERTurk Cased & TF-IDF
    tier1_ref_df = pd.read_csv(BERTURK_REPORTS_DIR / "test_predictions.csv").sort_values("record_id").reset_index(drop=True)
    tier1_sorted = test_df.sort_values("record_id").reset_index(drop=True)
    if not (tier1_ref_df["record_id"].values == tier1_sorted["record_id"].values).all():
        raise ValueError("Tier 1 reference test_predictions.csv record_id mismatch!")

    tier2_ref_path = TIER2_REPORTS_DIR / "berturk_tier2_predictions.csv"
    tier2_ref_df = (
        pd.read_csv(tier2_ref_path).sort_values("record_id").reset_index(drop=True)
        if tier2_ref_path.exists()
        else None
    )

    ABLATIONS_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_records: dict[str, Any] = {}
    summary_path = ABLATIONS_REPORTS_DIR / "ablation_summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summary_records = json.load(f).get("ablations", {})

    for key in args.models:
        spec = ABLATION_SPECS[key]
        report_path = ABLATIONS_REPORTS_DIR / f"{key}_report.json"
        model_dir = ABLATIONS_MODELS_DIR / key / "selected_model"

        if args.skip_existing and report_path.exists():
            logger.info("[%s] Existing report found at %s; skipping.", key, report_path)
            with open(report_path, encoding="utf-8") as f:
                summary_records[key] = json.load(f)
            continue

        logger.info("--- Running Ablation: %s (%s) ---", spec.key, spec.model_id)
        if args.eval_only or (model_dir / "model.safetensors").exists() and (model_dir / "experiment_config.json").exists():
            logger.info("[%s] Loading existing checkpoint from %s", key, model_dir)
            model, tokenizer, exp_config = load_berturk_artifact(model_dir, device=device)
        else:
            tokenizer = load_ablation_tokenizer(spec)
            metadata = {
                "ablation_key": spec.key,
                "display_name": spec.display_name,
                "model_id": spec.model_id,
                "do_lower_case": spec.do_lower_case,
                "ablation_axis": spec.ablation_axis,
                "description": spec.description,
            }
            model, exp_config = train_and_refit_ablation(
                model_factory=lambda s=spec: load_ablation_model(s),
                tokenizer=tokenizer,
                train_df=train_df,
                val_df=val_df,
                out_dir=model_dir,
                metadata=metadata,
                max_length=DEFAULT_MAX_LENGTH,
                batch_size=args.batch_size,
                learning_rate=2e-5,
                max_epochs=args.max_epochs,
                patience=2,
                warmup_ratio=0.1,
                weight_decay=0.01,
                seed=RANDOM_SEED,
                device=device,
            )

        # Evaluate on Tier 1 Frozen Test (sorted by record_id to match tier1_ref_df)
        t0 = time.time()
        t1_preds, t1_probs = predict_texts(
            model=model,
            tokenizer=tokenizer,
            texts=tier1_sorted["text_raw"].tolist(),
            device=device,
            max_length=DEFAULT_MAX_LENGTH,
            batch_size=64,
            num_workers=0,
        )
        t1_eval_sec = round(time.time() - t0, 2)

        t1_eval_df = tier1_sorted[["record_id", "text_raw", "label_binary", "source", "source_group"]].copy()
        t1_eval_df["pred"] = t1_preds
        t1_eval_df["prob_toxic"] = np.round(t1_probs, 4)
        t1_eval_df.to_csv(ABLATIONS_REPORTS_DIR / f"{key}_tier1_predictions.csv", index=False, encoding="utf-8")

        t1_metrics = compute_classification_metrics(
            y_true=t1_eval_df["label_binary"],
            y_pred=t1_preds,
            y_prob=t1_probs,
        )
        t1_metrics["macro_f1_bootstrap"] = bootstrap_single_model_macro_f1(
            y_true=t1_eval_df["label_binary"].to_numpy(),
            y_pred=t1_preds,
            n_bootstraps=args.bootstraps,
            seed=RANDOM_SEED,
        )
        t1_slices = compute_source_sliced_metrics(
            df=t1_eval_df,
            y_true_col="label_binary",
            y_pred_col="pred",
            y_prob_col="prob_toxic",
        )
        t1_vs_cased = paired_bootstrap_macro_f1(
            y_true=tier1_ref_df["label_true"].to_numpy(),
            y_pred_a=t1_preds,
            y_pred_b=tier1_ref_df["berturk_pred"].to_numpy(),
            n_bootstraps=args.bootstraps,
            seed=RANDOM_SEED,
            delta_min=MEANINGFUL_DIFFERENCE_DELTA,
        )
        t1_vs_tfidf = paired_bootstrap_macro_f1(
            y_true=tier1_ref_df["label_true"].to_numpy(),
            y_pred_a=t1_preds,
            y_pred_b=tier1_ref_df["tfidf_pred"].to_numpy(),
            n_bootstraps=args.bootstraps,
            seed=RANDOM_SEED,
            delta_min=MEANINGFUL_DIFFERENCE_DELTA,
        )

        # Evaluate on Tier 2 Locked Benchmark
        t0 = time.time()
        t2_preds, t2_probs = predict_texts(
            model=model,
            tokenizer=tokenizer,
            texts=tier2_df["text"].tolist(),
            device=device,
            max_length=DEFAULT_MAX_LENGTH,
            batch_size=64,
            num_workers=0,
        )
        t2_eval_sec = round(time.time() - t0, 3)

        t2_pred_df = tier2_df[["record_id", "text", "is_consensus", "label_consensus", "primary_slice"]].copy()
        t2_pred_df["pred"] = t2_preds
        t2_pred_df["prob_toxic"] = np.round(t2_probs, 4)
        t2_pred_df.to_csv(ABLATIONS_REPORTS_DIR / f"{key}_tier2_predictions.csv", index=False, encoding="utf-8")

        t2_metrics = evaluate_model_on_tier2(
            tier2_df=tier2_df,
            y_pred=t2_preds,
            y_prob=t2_probs,
            n_bootstraps=args.bootstraps,
            seed=RANDOM_SEED,
        )
        t2_vs_cased = None
        t2_vs_tfidf = None
        if tier2_ref_df is not None:
            t2_vs_cased = paired_tier2_comparison(
                tier2_df=tier2_df,
                pred_a=t2_preds,
                pred_b=tier2_ref_df["berturk_pred"].to_numpy(dtype=int),
                n_bootstraps=args.bootstraps,
                seed=RANDOM_SEED,
                delta_min=MEANINGFUL_DIFFERENCE_DELTA,
            )
            t2_vs_tfidf = paired_tier2_comparison(
                tier2_df=tier2_df,
                pred_a=t2_preds,
                pred_b=tier2_ref_df["tfidf_pred"].to_numpy(dtype=int),
                n_bootstraps=args.bootstraps,
                seed=RANDOM_SEED,
                delta_min=MEANINGFUL_DIFFERENCE_DELTA,
            )

        report = {
            "ablation_key": spec.key,
            "display_name": spec.display_name,
            "model_id": spec.model_id,
            "ablation_axis": spec.ablation_axis,
            "description": spec.description,
            "evaluation_timestamp": datetime.now(UTC).isoformat(),
            "experiment_config": exp_config,
            "tier1": {
                "eval_duration_seconds": t1_eval_sec,
                "overall": t1_metrics,
                "slices": t1_slices,
                "paired_bootstrap_vs_berturk_cased": t1_vs_cased,
                "paired_bootstrap_vs_tfidf": t1_vs_tfidf,
            },
            "tier2": {
                "eval_duration_seconds": t2_eval_sec,
                "metrics": t2_metrics,
                "paired_bootstrap_vs_berturk_cased": t2_vs_cased,
                "paired_bootstrap_vs_tfidf": t2_vs_tfidf,
            },
        }
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        summary_records[key] = report

        logger.info(
            "[%s] DONE | Tier1 F1=%.4f (vs Cased %+.4f) | Tier2 Consensus F1=%.4f | Train=%.1fs",
            key,
            t1_metrics["macro_f1"],
            t1_vs_cased["observed_delta"],
            t2_metrics["binary_contrasts"]["consensus_overall"]["macro_f1"],
            exp_config.get("total_train_seconds", 0.0),
        )

        # Free VRAM before next ablation
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Persist summary incrementally
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "generated_at": datetime.now(UTC).isoformat(),
                    "seed": RANDOM_SEED,
                    "ablations": summary_records,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )

    # Post-evaluation lockfile verification
    _verify_tier1_lock()
    verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH, TIER2_CHECKSUM_PATH, TIER2_MEMBERSHIP_PATH
    )
    logger.info("=== All Requested Ablations Completed & Lockfiles Verified ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
