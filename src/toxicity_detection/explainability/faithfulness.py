"""Model-intrinsic XAI faithfulness (Comprehensiveness & Sufficiency) vs. empirical random baseline."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from toxicity_detection.explainability.alignment import (
    reconstruct_masked_text,
    segment_surface_units,
)
from toxicity_detection.explainability.shap_explainer import (
    _make_toxic_probability_predictor,
)


def _select_top_k_indices(
    word_scores: list[float],
    pred_label: int,
    k: int,
    eligible_indices: list[int] | None = None,
) -> list[int]:
    """Select top-k eligible unit indices supporting the predicted class.

    For predicted toxic (1), higher positive scores support class 1.
    For predicted clean (0), more negative scores (i.e. -score) support class 0.
    """
    n = len(word_scores)
    if n == 0 or k <= 0:
        return []
    candidates = list(range(n)) if eligible_indices is None else [i for i in eligible_indices if 0 <= i < n]
    if not candidates:
        return []

    cand_scores = np.array([word_scores[i] for i in candidates], dtype=float)
    support_scores = cand_scores if pred_label == 1 else -cand_scores
    order = np.argsort(-support_scores, kind="mergesort")
    return [int(candidates[i]) for i in order[: min(k, len(candidates))]]


def _resolve_offsets_and_eligible(item: dict[str, Any]) -> tuple[list[list[int]], list[int]]:
    """Resolve character offsets and eligible indices for an attribution record."""
    text = str(item["text"])
    if "word_offsets" in item and len(item["word_offsets"]) == len(item["words"]):
        offsets = [[int(o[0]), int(o[1])] for o in item["word_offsets"]]
        if "eligible_indices" in item:
            eligible = [int(i) for i in item["eligible_indices"] if 0 <= int(i) < len(offsets)]
        else:
            eligible = list(range(len(offsets)))
        return offsets, eligible

    units = segment_surface_units(text)
    if len(units) == len(item["words"]):
        offsets = [[u.start, u.end] for u in units]
        word_elig = [u.index for u in units if u.is_word]
        eligible = word_elig if word_elig else [u.index for u in units]
        return offsets, eligible

    raise ValueError(
        f"Attribution record {item.get('record_id')} lacks word_offsets matching words length."
    )


def evaluate_faithfulness_for_attributions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    attributions: list[dict[str, Any]],
    device: torch.device,
    top_k_fractions: tuple[float, ...] = (0.1, 0.2, 0.3),
    top_k_fixed: tuple[int, ...] = (1, 2, 3),
    max_length: int = 128,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Compute ERASER-style Comprehensiveness & Sufficiency over whole surface units.

    Uses [MASK] span replacement anchored to character offsets on the exact original text.
    For each item with predicted class y_hat and predicted-class probability p_orig:
      - Comprehensiveness(k) = p_orig - P(y_hat | x \\ top_k)   [higher is better]
      - Sufficiency(k)       = p_orig - P(y_hat | top_k only)  [lower is better]
    """
    predictor = _make_toxic_probability_predictor(
        model=model,
        tokenizer=tokenizer,
        device=device,
        max_length=max_length,
        batch_size=batch_size,
    )
    mask_tok = tokenizer.mask_token or "[MASK]"

    # Preserve original raw text verbatim when computing unperturbed probabilities
    base_texts = [str(item["text"]) for item in attributions]
    orig_toxic_probs = predictor(base_texts)

    per_record: list[dict[str, Any]] = []
    comp_frac_all: dict[str, list[float]] = {f"{int(f * 100)}pct": [] for f in top_k_fractions}
    suff_frac_all: dict[str, list[float]] = {f"{int(f * 100)}pct": [] for f in top_k_fractions}
    comp_fixed_all: dict[str, list[float]] = {f"top_{k}": [] for k in top_k_fixed}
    suff_fixed_all: dict[str, list[float]] = {f"top_{k}": [] for k in top_k_fixed}

    comp_queries: list[str] = []
    suff_queries: list[str] = []
    query_meta: list[tuple[int, str, str]] = []

    for r_idx, item in enumerate(attributions):
        text = str(item["text"])
        scores = item["word_scores"]
        offsets, eligible = _resolve_offsets_and_eligible(item)
        eligible_set = set(eligible)
        n_eligible = len(eligible)
        pred_label = int(orig_toxic_probs[r_idx] >= 0.5)

        for frac in top_k_fractions:
            k = max(1, min(n_eligible, math.ceil(n_eligible * frac))) if n_eligible > 0 else 0
            top_idx = set(_select_top_k_indices(scores, pred_label, k, eligible_indices=eligible))
            keep_masked = eligible_set - top_idx
            comp_queries.append(reconstruct_masked_text(text, offsets, top_idx, mask_tok))
            suff_queries.append(reconstruct_masked_text(text, offsets, keep_masked, mask_tok))
            query_meta.append((r_idx, "frac", f"{int(frac * 100)}pct"))

        for k_fix in top_k_fixed:
            k = min(n_eligible, k_fix) if n_eligible > 0 else 0
            top_idx = set(_select_top_k_indices(scores, pred_label, k, eligible_indices=eligible))
            keep_masked = eligible_set - top_idx
            comp_queries.append(reconstruct_masked_text(text, offsets, top_idx, mask_tok))
            suff_queries.append(reconstruct_masked_text(text, offsets, keep_masked, mask_tok))
            query_meta.append((r_idx, "fixed", f"top_{k_fix}"))

    comp_toxic_probs = predictor(comp_queries) if comp_queries else np.array([])
    suff_toxic_probs = predictor(suff_queries) if suff_queries else np.array([])

    per_rec_map: dict[int, dict[str, Any]] = {}
    for r_idx, item in enumerate(attributions):
        p_tox = float(orig_toxic_probs[r_idx])
        pred_label = int(p_tox >= 0.5)
        per_rec_map[r_idx] = {
            "record_id": item["record_id"],
            "pred_label": pred_label,
            "orig_pred_prob": round(p_tox if pred_label == 1 else 1.0 - p_tox, 6),
            "comp_frac": {},
            "suff_frac": {},
            "comp_fixed": {},
            "suff_fixed": {},
        }

    for q_idx, (r_idx, group, key) in enumerate(query_meta):
        rec = per_rec_map[r_idx]
        pred_label = rec["pred_label"]
        p_orig = rec["orig_pred_prob"]

        p_comp = (
            float(comp_toxic_probs[q_idx])
            if pred_label == 1
            else 1.0 - float(comp_toxic_probs[q_idx])
        )
        p_suff = (
            float(suff_toxic_probs[q_idx])
            if pred_label == 1
            else 1.0 - float(suff_toxic_probs[q_idx])
        )

        comp_delta = p_orig - p_comp
        suff_delta = p_orig - p_suff

        if group == "frac":
            rec["comp_frac"][key] = round(comp_delta, 6)
            rec["suff_frac"][key] = round(suff_delta, 6)
            comp_frac_all[key].append(comp_delta)
            suff_frac_all[key].append(suff_delta)
        else:
            rec["comp_fixed"][key] = round(comp_delta, 6)
            rec["suff_fixed"][key] = round(suff_delta, 6)
            comp_fixed_all[key].append(comp_delta)
            suff_fixed_all[key].append(suff_delta)

    aopc_comp_frac_list: list[float] = []
    aopc_suff_frac_list: list[float] = []
    aopc_comp_fixed_list: list[float] = []
    aopc_suff_fixed_list: list[float] = []

    for r_idx in range(len(attributions)):
        rec = per_rec_map[r_idx]
        c_fr = float(np.mean(list(rec["comp_frac"].values()))) if rec["comp_frac"] else 0.0
        s_fr = float(np.mean(list(rec["suff_frac"].values()))) if rec["suff_frac"] else 0.0
        c_fx = float(np.mean(list(rec["comp_fixed"].values()))) if rec["comp_fixed"] else 0.0
        s_fx = float(np.mean(list(rec["suff_fixed"].values()))) if rec["suff_fixed"] else 0.0
        rec["aopc_comp_frac"] = round(c_fr, 6)
        rec["aopc_suff_frac"] = round(s_fr, 6)
        rec["aopc_comp_fixed"] = round(c_fx, 6)
        rec["aopc_suff_fixed"] = round(s_fx, 6)
        aopc_comp_frac_list.append(c_fr)
        aopc_suff_frac_list.append(s_fr)
        aopc_comp_fixed_list.append(c_fx)
        aopc_suff_fixed_list.append(s_fx)
        per_record.append(rec)

    summary = {
        "n_records": len(attributions),
        "perturbation_mask_token": mask_tok,
        "aopc_comprehensiveness_frac": round(float(np.mean(aopc_comp_frac_list)), 4)
        if aopc_comp_frac_list
        else 0.0,
        "aopc_sufficiency_frac": round(float(np.mean(aopc_suff_frac_list)), 4)
        if aopc_suff_frac_list
        else 0.0,
        "aopc_comprehensiveness_fixed": round(float(np.mean(aopc_comp_fixed_list)), 4)
        if aopc_comp_fixed_list
        else 0.0,
        "aopc_sufficiency_fixed": round(float(np.mean(aopc_suff_fixed_list)), 4)
        if aopc_suff_fixed_list
        else 0.0,
        "by_fraction": {
            k: {
                "comprehensiveness_mean": round(float(np.mean(comp_frac_all[k])), 4),
                "sufficiency_mean": round(float(np.mean(suff_frac_all[k])), 4),
            }
            for k in comp_frac_all
        },
        "by_fixed_k": {
            k: {
                "comprehensiveness_mean": round(float(np.mean(comp_fixed_all[k])), 4),
                "sufficiency_mean": round(float(np.mean(suff_fixed_all[k])), 4),
            }
            for k in comp_fixed_all
        },
    }

    return {
        "summary": summary,
        "per_record": per_record,
    }


def evaluate_random_baseline_faithfulness(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    reference_attributions: list[dict[str, Any]],
    device: torch.device,
    n_trials: int = 10,
    seed: int = 42,
    top_k_fractions: tuple[float, ...] = (0.1, 0.2, 0.3),
    top_k_fixed: tuple[int, ...] = (1, 2, 3),
    max_length: int = 128,
    batch_size: int = 64,
) -> dict[str, Any]:
    """Compute empirical random-word baseline faithfulness over the identical eligible units."""
    rng = np.random.default_rng(seed)
    n_records = len(reference_attributions)

    trial_comp_frac = np.zeros((n_trials, n_records), dtype=float)
    trial_suff_frac = np.zeros((n_trials, n_records), dtype=float)
    trial_comp_fixed = np.zeros((n_trials, n_records), dtype=float)
    trial_suff_fixed = np.zeros((n_trials, n_records), dtype=float)

    by_frac_comp: dict[str, list[float]] = {f"{int(f * 100)}pct": [] for f in top_k_fractions}
    by_frac_suff: dict[str, list[float]] = {f"{int(f * 100)}pct": [] for f in top_k_fractions}
    by_fixed_comp: dict[str, list[float]] = {f"top_{k}": [] for k in top_k_fixed}
    by_fixed_suff: dict[str, list[float]] = {f"top_{k}": [] for k in top_k_fixed}

    for t in range(n_trials):
        rand_attrs = []
        for item in reference_attributions:
            offsets, eligible = _resolve_offsets_and_eligible(item)
            n_units = len(item["words"])
            rand_scores = [0.0] * n_units
            for u_idx in eligible:
                rand_scores[u_idx] = float(rng.standard_normal())
            rand_attrs.append(
                {
                    "record_id": item["record_id"],
                    "text": item["text"],
                    "words": item["words"],
                    "word_offsets": offsets,
                    "eligible_indices": eligible,
                    "word_scores": rand_scores,
                }
            )
        res = evaluate_faithfulness_for_attributions(
            model=model,
            tokenizer=tokenizer,
            attributions=rand_attrs,
            device=device,
            top_k_fractions=top_k_fractions,
            top_k_fixed=top_k_fixed,
            max_length=max_length,
            batch_size=batch_size,
        )
        for r_idx, rec in enumerate(res["per_record"]):
            trial_comp_frac[t, r_idx] = rec["aopc_comp_frac"]
            trial_suff_frac[t, r_idx] = rec["aopc_suff_frac"]
            trial_comp_fixed[t, r_idx] = rec["aopc_comp_fixed"]
            trial_suff_fixed[t, r_idx] = rec["aopc_suff_fixed"]
        for k, v in res["summary"]["by_fraction"].items():
            by_frac_comp[k].append(v["comprehensiveness_mean"])
            by_frac_suff[k].append(v["sufficiency_mean"])
        for k, v in res["summary"]["by_fixed_k"].items():
            by_fixed_comp[k].append(v["comprehensiveness_mean"])
            by_fixed_suff[k].append(v["sufficiency_mean"])

    per_record_avg = []
    for r_idx, item in enumerate(reference_attributions):
        per_record_avg.append(
            {
                "record_id": item["record_id"],
                "aopc_comp_frac": round(float(trial_comp_frac[:, r_idx].mean()), 6),
                "aopc_suff_frac": round(float(trial_suff_frac[:, r_idx].mean()), 6),
                "aopc_comp_fixed": round(float(trial_comp_fixed[:, r_idx].mean()), 6),
                "aopc_suff_fixed": round(float(trial_suff_fixed[:, r_idx].mean()), 6),
            }
        )

    summary = {
        "n_records": n_records,
        "n_random_trials": n_trials,
        "seed": seed,
        "aopc_comprehensiveness_frac": round(float(trial_comp_frac.mean()), 4),
        "aopc_sufficiency_frac": round(float(trial_suff_frac.mean()), 4),
        "aopc_comprehensiveness_fixed": round(float(trial_comp_fixed.mean()), 4),
        "aopc_sufficiency_fixed": round(float(trial_suff_fixed.mean()), 4),
        "by_fraction": {
            k: {
                "comprehensiveness_mean": round(float(np.mean(by_frac_comp[k])), 4),
                "sufficiency_mean": round(float(np.mean(by_frac_suff[k])), 4),
            }
            for k in by_frac_comp
        },
        "by_fixed_k": {
            k: {
                "comprehensiveness_mean": round(float(np.mean(by_fixed_comp[k])), 4),
                "sufficiency_mean": round(float(np.mean(by_fixed_suff[k])), 4),
            }
            for k in by_fixed_comp
        },
    }
    return {
        "summary": summary,
        "per_record": per_record_avg,
    }


def compare_xai_methods_bootstrap(
    scores_a: np.ndarray | list[float],
    scores_b: np.ndarray | list[float],
    higher_is_better: bool = True,
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap test comparing mean faithfulness metric of Method A vs. Method B."""
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Score arrays must have equal non-zero lengths")

    diffs = a - b
    obs_delta = float(diffs.mean())
    rng = np.random.default_rng(seed)
    n = len(diffs)
    boot_deltas = np.empty(n_bootstraps, dtype=float)
    for i in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        boot_deltas[i] = diffs[idx].mean()

    ci_lo = float(np.percentile(boot_deltas, 2.5))
    ci_hi = float(np.percentile(boot_deltas, 97.5))

    if higher_is_better:
        n_fail = int((boot_deltas <= 0.0).sum())
        is_better = bool(ci_lo > 0.0)
    else:
        n_fail = int((boot_deltas >= 0.0).sum())
        is_better = bool(ci_hi < 0.0)

    laplace_p = (n_fail + 1) / (n_bootstraps + 1)

    return {
        "method_a_mean": round(float(a.mean()), 4),
        "method_b_mean": round(float(b.mean()), 4),
        "observed_delta": round(obs_delta, 4),
        "ci_lower": round(ci_lo, 4),
        "ci_upper": round(ci_hi, 4),
        "laplace_p_value": round(float(laplace_p), 6),
        "higher_is_better": higher_is_better,
        "method_a_significantly_better": is_better,
        "n_records": n,
        "n_bootstraps": n_bootstraps,
    }
