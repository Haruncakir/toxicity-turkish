#!/usr/bin/env python3
"""CLI runner for GPU Stage: Partition SHAP, Input x Gradient, Integrated Gradients, and Faithfulness on Tier 2."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from toxicity_detection.config import (
    BERTURK_SELECTED_MODEL_DIR,
    RANDOM_SEED,
    TIER2_CHECKSUM_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_XAI_REPORTS_DIR,
)
from toxicity_detection.data.tier2 import verify_tier2_lockfiles
from toxicity_detection.explainability import (
    compare_xai_methods_bootstrap,
    compute_input_x_gradient,
    compute_integrated_gradients,
    compute_partition_shap,
    evaluate_faithfulness_for_attributions,
    evaluate_random_baseline_faithfulness,
    verify_records_surface_alignment,
)
from toxicity_detection.models.berturk import DEFAULT_MAX_LENGTH, load_berturk_artifact

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("tier2_xai")


def _write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(rec, ensure_ascii=False) + "\n" for rec in records)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _slice_faithfulness(
    method_per_rec: dict[str, list[dict[str, Any]]],
    tier2_df: pd.DataFrame,
    n_bootstraps: int,
    seed: int,
) -> dict[str, Any]:
    """Compute per-slice faithfulness summaries and paired bootstrap comparisons."""
    id_to_idx = {rid: idx for idx, rid in enumerate(tier2_df["record_id"].tolist())}
    slice_masks = {
        "all_300": np.ones(len(tier2_df), dtype=bool),
        "consensus_283": tier2_df["is_consensus"].to_numpy(dtype=bool),
        "consensus_toxic": (tier2_df["is_consensus"] & (tier2_df["label_consensus"] == 1)).to_numpy(dtype=bool),
        "implicit_toxic": tier2_df["slice_implicit_toxic"].to_numpy(dtype=bool),
        "sarcasm_toxic": tier2_df["slice_sarcasm_toxic"].to_numpy(dtype=bool),
        "explicit_toxic": tier2_df["slice_explicit_toxic"].to_numpy(dtype=bool),
        "hard_negative_clean": tier2_df["slice_hard_negative"].to_numpy(dtype=bool),
    }

    out: dict[str, Any] = {}
    for sl_name, mask in slice_masks.items():
        indices = [i for i, keep in enumerate(mask) if keep]
        if not indices:
            continue

        # Map each method's per-record scores aligned to tier2_df ordering
        aligned: dict[str, dict[str, np.ndarray]] = {}
        for m_name, recs in method_per_rec.items():
            rec_by_id = {r["record_id"]: r for r in recs}
            comp_f = np.array([rec_by_id[tier2_df.iloc[i]["record_id"]]["aopc_comp_frac"] for i in indices], dtype=float)
            suff_f = np.array([rec_by_id[tier2_df.iloc[i]["record_id"]]["aopc_suff_frac"] for i in indices], dtype=float)
            comp_k = np.array([rec_by_id[tier2_df.iloc[i]["record_id"]]["aopc_comp_fixed"] for i in indices], dtype=float)
            suff_k = np.array([rec_by_id[tier2_df.iloc[i]["record_id"]]["aopc_suff_fixed"] for i in indices], dtype=float)
            aligned[m_name] = {
                "comp_frac": comp_f,
                "suff_frac": suff_f,
                "comp_fixed": comp_k,
                "suff_fixed": suff_k,
            }

        method_means = {
            m_name: {
                "aopc_comprehensiveness_frac": round(float(vals["comp_frac"].mean()), 4),
                "aopc_sufficiency_frac": round(float(vals["suff_frac"].mean()), 4),
                "aopc_comprehensiveness_fixed": round(float(vals["comp_fixed"].mean()), 4),
                "aopc_sufficiency_fixed": round(float(vals["suff_fixed"].mean()), 4),
            }
            for m_name, vals in aligned.items()
        }

        pairs = [
            ("partition_shap", "random_baseline"),
            ("integrated_gradients", "random_baseline"),
            ("input_x_gradient", "random_baseline"),
            ("partition_shap", "integrated_gradients"),
            ("partition_shap", "input_x_gradient"),
        ]
        comparisons = {}
        for m_a, m_b in pairs:
            if m_a not in aligned or m_b not in aligned:
                continue
            comparisons[f"{m_a}_vs_{m_b}"] = {
                "comprehensiveness_frac": compare_xai_methods_bootstrap(
                    aligned[m_a]["comp_frac"],
                    aligned[m_b]["comp_frac"],
                    higher_is_better=True,
                    n_bootstraps=n_bootstraps,
                    seed=seed,
                ),
                "sufficiency_frac": compare_xai_methods_bootstrap(
                    aligned[m_a]["suff_frac"],
                    aligned[m_b]["suff_frac"],
                    higher_is_better=False,
                    n_bootstraps=n_bootstraps,
                    seed=seed,
                ),
                "comprehensiveness_fixed": compare_xai_methods_bootstrap(
                    aligned[m_a]["comp_fixed"],
                    aligned[m_b]["comp_fixed"],
                    higher_is_better=True,
                    n_bootstraps=n_bootstraps,
                    seed=seed,
                ),
                "sufficiency_fixed": compare_xai_methods_bootstrap(
                    aligned[m_a]["suff_fixed"],
                    aligned[m_b]["suff_fixed"],
                    higher_is_better=False,
                    n_bootstraps=n_bootstraps,
                    seed=seed,
                ),
            }

        out[sl_name] = {
            "support": len(indices),
            "methods": method_means,
            "paired_bootstrap": comparisons,
        }
    _ = id_to_idx
    return out


def main() -> int:
    """Compute Partition SHAP, Input x Gradient, Integrated Gradients, and Faithfulness on Tier 2."""
    parser = argparse.ArgumentParser(description="Tier 2 XAI Attribution & Faithfulness Runner")
    parser.add_argument("--max-evals", type=int, default=256, help="Max evaluations per sample for Partition SHAP")
    parser.add_argument("--ig-steps", type=int, default=32, help="Interpolation steps for Integrated Gradients")
    parser.add_argument("--random-trials", type=int, default=20, help="Random baseline trials per sample")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstraps", type=int, default=10000)
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing (0 = all 300)")
    parser.add_argument("--skip-existing", action="store_true", help="Reuse existing JSONL attribution files")
    args = parser.parse_args()

    total_t0 = time.time()
    logger.info("=== Tier 2 XAI Pipeline: Partition SHAP + IG + Input x Grad + Faithfulness ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Execution device: %s", device)
    if device.type == "cuda":
        logger.info("GPU: %s", torch.cuda.get_device_name(0))
        torch.cuda.reset_peak_memory_stats(device)

    tier2_df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH, TIER2_CHECKSUM_PATH, TIER2_MEMBERSHIP_PATH
    )
    if args.limit > 0:
        tier2_df = tier2_df.iloc[: args.limit].copy().reset_index(drop=True)
        logger.warning("Running in smoke-test mode with --limit=%d", len(tier2_df))

    model, tokenizer, exp_config = load_berturk_artifact(BERTURK_SELECTED_MODEL_DIR, device=device)
    max_length = int(exp_config.get("max_length", DEFAULT_MAX_LENGTH))

    texts = tier2_df["text"].tolist()
    record_ids = tier2_df["record_id"].tolist()

    TIER2_XAI_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    shap_path = TIER2_XAI_REPORTS_DIR / "partition_shap_attributions.jsonl"
    ixg_path = TIER2_XAI_REPORTS_DIR / "input_x_gradient_attributions.jsonl"
    ig_path = TIER2_XAI_REPORTS_DIR / "integrated_gradients_attributions.jsonl"

    timings: dict[str, float] = {}

    # 1. Partition SHAP
    if args.skip_existing and shap_path.exists():
        logger.info("Loading existing Partition SHAP attributions from %s", shap_path)
        shap_attrs = _read_jsonl(shap_path)
        timings["partition_shap_seconds"] = 0.0
    else:
        logger.info("Computing Partition SHAP (N=%d, max_evals=%d)...", len(texts), args.max_evals)
        t0 = time.time()
        shap_attrs = compute_partition_shap(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            record_ids=record_ids,
            device=device,
            max_length=max_length,
            batch_size=args.batch_size,
            max_evals=args.max_evals,
            seed=RANDOM_SEED,
        )
        timings["partition_shap_seconds"] = round(time.time() - t0, 2)
        _write_jsonl(shap_attrs, shap_path)
        logger.info("Saved Partition SHAP (%d records) in %.1fs", len(shap_attrs), timings["partition_shap_seconds"])

    # 2. Input x Gradient
    if args.skip_existing and ixg_path.exists():
        logger.info("Loading existing Input x Gradient attributions from %s", ixg_path)
        ixg_attrs = _read_jsonl(ixg_path)
        timings["input_x_gradient_seconds"] = 0.0
    else:
        logger.info("Computing Input x Gradient (N=%d)...", len(texts))
        t0 = time.time()
        ixg_attrs = compute_input_x_gradient(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            record_ids=record_ids,
            device=device,
            max_length=max_length,
        )
        timings["input_x_gradient_seconds"] = round(time.time() - t0, 2)
        _write_jsonl(ixg_attrs, ixg_path)
        logger.info("Saved Input x Gradient (%d records) in %.1fs", len(ixg_attrs), timings["input_x_gradient_seconds"])

    # 3. Integrated Gradients
    if args.skip_existing and ig_path.exists():
        logger.info("Loading existing Integrated Gradients attributions from %s", ig_path)
        ig_attrs = _read_jsonl(ig_path)
        timings["integrated_gradients_seconds"] = 0.0
    else:
        logger.info("Computing Integrated Gradients (N=%d, steps=%d)...", len(texts), args.ig_steps)
        t0 = time.time()
        ig_attrs = compute_integrated_gradients(
            model=model,
            tokenizer=tokenizer,
            texts=texts,
            record_ids=record_ids,
            device=device,
            max_length=max_length,
            n_steps=args.ig_steps,
        )
        timings["integrated_gradients_seconds"] = round(time.time() - t0, 2)
        _write_jsonl(ig_attrs, ig_path)
        logger.info("Saved Integrated Gradients (%d records) in %.1fs", len(ig_attrs), timings["integrated_gradients_seconds"])

    # 3b. Enforce strict surface-word alignment across all attribution methods
    verify_records_surface_alignment(
        {
            "partition_shap": shap_attrs,
            "input_x_gradient": ixg_attrs,
            "integrated_gradients": ig_attrs,
        }
    )
    logger.info("Verified identical surface-word alignment across SHAP, IxG, and IG (%d records).", len(shap_attrs))

    # 4. Faithfulness Evaluation (Comprehensiveness & Sufficiency) vs. Random-Token Baseline
    logger.info("Evaluating ERASER-style Faithfulness across all 3 methods + Random Baseline (trials=%d)...", args.random_trials)
    t0 = time.time()
    faith_shap = evaluate_faithfulness_for_attributions(
        model=model, tokenizer=tokenizer, attributions=shap_attrs, device=device, max_length=max_length, batch_size=args.batch_size
    )
    faith_ixg = evaluate_faithfulness_for_attributions(
        model=model, tokenizer=tokenizer, attributions=ixg_attrs, device=device, max_length=max_length, batch_size=args.batch_size
    )
    faith_ig = evaluate_faithfulness_for_attributions(
        model=model, tokenizer=tokenizer, attributions=ig_attrs, device=device, max_length=max_length, batch_size=args.batch_size
    )
    faith_rand = evaluate_random_baseline_faithfulness(
        model=model,
        tokenizer=tokenizer,
        reference_attributions=shap_attrs,
        device=device,
        n_trials=args.random_trials,
        seed=RANDOM_SEED,
        max_length=max_length,
        batch_size=args.batch_size,
    )
    timings["faithfulness_eval_seconds"] = round(time.time() - t0, 2)

    method_per_rec = {
        "partition_shap": faith_shap["per_record"],
        "integrated_gradients": faith_ig["per_record"],
        "input_x_gradient": faith_ixg["per_record"],
        "random_baseline": faith_rand["per_record"],
    }
    sliced_faith = _slice_faithfulness(
        method_per_rec=method_per_rec,
        tier2_df=tier2_df,
        n_bootstraps=args.bootstraps,
        seed=RANDOM_SEED,
    )

    ig_comp_errors = [r.get("completeness_error", 0.0) for r in ig_attrs]
    faith_summary = {
        "generated_at": datetime.now(UTC).isoformat(),
        "model_id": exp_config.get("model_id", "dbmdz/bert-base-turkish-cased"),
        "n_records": len(tier2_df),
        "seed": RANDOM_SEED,
        "surface_alignment": "character_offset_v1",
        "baseline_references": {
            "partition_shap": tokenizer.mask_token or "[MASK]",
            "integrated_gradients": tokenizer.pad_token or "[PAD]",
            "input_x_gradient": "none_local_gradient",
            "faithfulness_perturbation": tokenizer.mask_token or "[MASK]",
        },
        "config": {
            "shap_max_evals": args.max_evals,
            "ig_steps": args.ig_steps,
            "random_trials": args.random_trials,
            "bootstraps": args.bootstraps,
            "top_k_fractions": [0.1, 0.2, 0.3],
            "top_k_fixed": [1, 2, 3],
        },
        "ig_mean_completeness_error": round(float(np.mean(ig_comp_errors)), 5),
        "overall_summaries": {
            "partition_shap": faith_shap["summary"],
            "integrated_gradients": faith_ig["summary"],
            "input_x_gradient": faith_ixg["summary"],
            "random_baseline": faith_rand["summary"],
        },
        "slices": sliced_faith,
        "per_record_faithfulness": method_per_rec,
    }
    with open(TIER2_XAI_REPORTS_DIR / "faithfulness_summary.json", "w", encoding="utf-8") as f:
        json.dump(faith_summary, f, indent=2, ensure_ascii=False)

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if device.type == "cuda"
        else 0.0
    )
    timings["total_seconds"] = round(time.time() - total_t0, 2)
    with open(TIER2_XAI_REPORTS_DIR / "xai_runtime_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "device": str(device),
                "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
                "peak_vram_mib": peak_vram_mib,
                "timings": timings,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    # Verify Tier 2 lockfiles post-run
    verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH, TIER2_CHECKSUM_PATH, TIER2_MEMBERSHIP_PATH
    )

    cons = sliced_faith["consensus_283"]
    logger.info(
        "Consensus N=%d Comprehensiveness (frac): SHAP=%.4f | IG=%.4f | IxG=%.4f | Random=%.4f",
        cons["support"],
        cons["methods"]["partition_shap"]["aopc_comprehensiveness_frac"],
        cons["methods"]["integrated_gradients"]["aopc_comprehensiveness_frac"],
        cons["methods"]["input_x_gradient"]["aopc_comprehensiveness_frac"],
        cons["methods"]["random_baseline"]["aopc_comprehensiveness_frac"],
    )
    logger.info(
        "Consensus N=%d Sufficiency (frac, lower=better): SHAP=%.4f | IG=%.4f | IxG=%.4f | Random=%.4f",
        cons["support"],
        cons["methods"]["partition_shap"]["aopc_sufficiency_frac"],
        cons["methods"]["integrated_gradients"]["aopc_sufficiency_frac"],
        cons["methods"]["input_x_gradient"]["aopc_sufficiency_frac"],
        cons["methods"]["random_baseline"]["aopc_sufficiency_frac"],
    )
    logger.info("Total Tier 2 XAI pipeline finished in %.1fs", timings["total_seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
