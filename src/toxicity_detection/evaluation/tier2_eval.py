"""Tier 2 diagnostic evaluation, subgroup slicing, single-model bootstrap CIs, and paired comparisons."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from toxicity_detection.evaluation.bootstrap import (
    _fast_macro_f1,
    paired_bootstrap_macro_f1,
)
from toxicity_detection.evaluation.metrics import compute_classification_metrics


def bootstrap_single_model_macro_f1(
    y_true: np.ndarray | list[int],
    y_pred: np.ndarray | list[int],
    n_bootstraps: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Compute bootstrap 95% confidence interval and std for a single model's Macro-F1."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    n = len(y_t)
    obs = _fast_macro_f1(y_t, y_p)

    rng = np.random.default_rng(seed)
    scores = np.empty(n_bootstraps, dtype=float)
    for i in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        scores[i] = _fast_macro_f1(y_t[idx], y_p[idx])

    ci_lo = float(np.percentile(scores, 100.0 * (alpha / 2.0)))
    ci_hi = float(np.percentile(scores, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "observed_macro_f1": round(obs, 4),
        "bootstrap_mean": round(float(np.mean(scores)), 4),
        "bootstrap_std": round(float(np.std(scores)), 4),
        "ci_lower": round(ci_lo, 4),
        "ci_upper": round(ci_hi, 4),
    }


def evaluate_model_on_tier2(
    tier2_df: pd.DataFrame,
    y_pred: np.ndarray | list[int],
    y_prob: np.ndarray | list[float],
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate binary classification performance across all Tier 2 slices and diagnostic contrasts."""
    df = tier2_df.copy().reset_index(drop=True)
    df["pred"] = np.asarray(y_pred, dtype=int)
    df["prob_toxic"] = np.asarray(y_prob, dtype=float)

    results: dict[str, Any] = {
        "binary_contrasts": {},
        "single_class_slices": {},
        "ambiguous_slice": {},
    }

    # 1. Binary contrasts (where both classes 0 and 1 are present -> Macro-F1 valid)
    contrasts = {
        "consensus_overall": df["is_consensus"],
        "implicit_vs_hard_negative": df["slice_implicit_toxic"] | df["slice_hard_negative"],
        "sarcasm_vs_hard_negative": df["slice_sarcasm_toxic"] | df["slice_hard_negative"],
        "explicit_vs_easy_clean": df["slice_explicit_toxic"] | df["slice_easy_clean"],
    }
    for name, mask in contrasts.items():
        sub = df[mask]
        if len(sub) == 0 or sub["label_consensus"].nunique() < 2:
            continue
        metrics = compute_classification_metrics(
            y_true=sub["label_consensus"],
            y_pred=sub["pred"],
            y_prob=sub["prob_toxic"],
        )
        ci = bootstrap_single_model_macro_f1(
            y_true=sub["label_consensus"].to_numpy(),
            y_pred=sub["pred"].to_numpy(),
            n_bootstraps=n_bootstraps,
            seed=seed,
        )
        metrics["macro_f1_bootstrap"] = ci
        results["binary_contrasts"][name] = metrics

    # 2. Single-class diagnostic slices (detection rate / specificity / mean toxic prob)
    single_slices = {
        "implicit_toxic": (df["slice_implicit_toxic"], 1),
        "sarcasm_toxic": (df["slice_sarcasm_toxic"], 1),
        "explicit_toxic": (df["slice_explicit_toxic"], 1),
        "hard_negative_clean": (df["slice_hard_negative"], 0),
        "easy_clean": (df["slice_easy_clean"], 0),
    }
    for name, (mask, expected_label) in single_slices.items():
        sub = df[mask]
        n_sub = len(sub)
        if n_sub == 0:
            continue
        correct = int((sub["pred"] == expected_label).sum())
        pred_toxic = int((sub["pred"] == 1).sum())
        rate = correct / n_sub
        results["single_class_slices"][name] = {
            "support": n_sub,
            "expected_label": expected_label,
            "correct_count": correct,
            "error_count": n_sub - correct,
            "accuracy_or_recall": round(rate, 4),
            "predicted_toxic_count": pred_toxic,
            "predicted_toxic_rate": round(pred_toxic / n_sub, 4),
            "mean_prob_toxic": round(float(sub["prob_toxic"].mean()), 4),
            "median_prob_toxic": round(float(sub["prob_toxic"].median()), 4),
        }

    # 3. Ambiguous binary disagreement slice (N=17)
    amb = df[df["slice_ambiguous"]]
    if len(amb) > 0:
        n_amb = len(amb)
        pred_toxic_amb = int((amb["pred"] == 1).sum())
        agree_a1 = int((amb["pred"] == amb["annotator_01_label_binary"]).sum())
        agree_a2 = int((amb["pred"] == amb["annotator_02_label_binary"]).sum())
        results["ambiguous_slice"] = {
            "support": n_amb,
            "predicted_toxic_count": pred_toxic_amb,
            "predicted_toxic_rate": round(pred_toxic_amb / n_amb, 4),
            "agreement_with_annotator_01": round(agree_a1 / n_amb, 4),
            "agreement_with_annotator_02": round(agree_a2 / n_amb, 4),
            "mean_prob_toxic": round(float(amb["prob_toxic"].mean()), 4),
        }

    return results


def paired_tier2_comparison(
    tier2_df: pd.DataFrame,
    pred_a: np.ndarray | list[int],
    pred_b: np.ndarray | list[int],
    n_bootstraps: int = 10000,
    seed: int = 42,
    delta_min: float = 0.020,
) -> dict[str, Any]:
    """Run paired bootstrap Macro-F1 comparison between Model A and Model B across Tier 2 contrasts."""
    df = tier2_df.copy().reset_index(drop=True)
    df["pred_a"] = np.asarray(pred_a, dtype=int)
    df["pred_b"] = np.asarray(pred_b, dtype=int)

    contrasts = {
        "consensus_overall": df["is_consensus"],
        "implicit_vs_hard_negative": df["slice_implicit_toxic"] | df["slice_hard_negative"],
        "sarcasm_vs_hard_negative": df["slice_sarcasm_toxic"] | df["slice_hard_negative"],
        "explicit_vs_easy_clean": df["slice_explicit_toxic"] | df["slice_easy_clean"],
    }

    comparisons: dict[str, Any] = {}
    for name, mask in contrasts.items():
        sub = df[mask]
        if len(sub) == 0 or sub["label_consensus"].nunique() < 2:
            continue
        res = paired_bootstrap_macro_f1(
            y_true=sub["label_consensus"].to_numpy(),
            y_pred_a=sub["pred_a"].to_numpy(),
            y_pred_b=sub["pred_b"].to_numpy(),
            n_bootstraps=n_bootstraps,
            seed=seed,
            delta_min=delta_min,
        )
        # Also record Laplace-corrected one-sided p-value (k+1)/(B+1) as defined in Mid-Project protocol
        y_t = sub["label_consensus"].to_numpy()
        y_a = sub["pred_a"].to_numpy()
        y_b = sub["pred_b"].to_numpy()
        rng = np.random.default_rng(seed)
        n_le_zero = 0
        for _ in range(n_bootstraps):
            idx = rng.choice(len(y_t), size=len(y_t), replace=True)
            if _fast_macro_f1(y_t[idx], y_a[idx]) - _fast_macro_f1(y_t[idx], y_b[idx]) <= 0.0:
                n_le_zero += 1
        res["laplace_p_value_one_sided"] = round((n_le_zero + 1) / (n_bootstraps + 1), 6)
        res["support"] = len(sub)
        comparisons[name] = res

    return comparisons
