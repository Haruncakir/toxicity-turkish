"""Phase 4 — Human-Gold Integrity Audit, Frozen Model Evaluation, SHAP Plausibility & Error Audit.

Executes strictly read-only evaluation over frozen human-adjudicated labels
(`data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv`), frozen Tier 2
predictions, and frozen Partition SHAP attributions (`partition_shap_attributions.jsonl`).

Outputs written under ``reports/human_gold/``:
  - ``human_gold_integrity.json``
  - ``model_metrics.json``
  - ``slice_metrics.json``
  - ``paired_bootstrap.json``
  - ``shap_plausibility.json``
  - ``error_comparison.json``

Usage::

    uv run python scripts/run_phase4_human_gold_eval.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from toxicity_detection.evaluation.bootstrap import _fast_macro_f1
from toxicity_detection.explainability.alignment import segment_surface_units

DEFAULT_GOLD_PATH = Path("data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv")
DEFAULT_TIER2_PARQUET = Path("data/tier2/tier2_locked.parquet")
DEFAULT_A1_PATH = Path("data/annotation_review/annotator_1_completed.csv")
DEFAULT_A2_PATH = Path("data/annotation_review/annotator_2_completed.csv")
DEFAULT_ADJ_WS_PATH = Path("data/annotation_review/adjudication_v2/adjudication_worksheet.csv")
DEFAULT_SHAP_PATH = Path("reports/tier2/xai/partition_shap_attributions.jsonl")
DEFAULT_ERROR_40_PATH = Path("data/annotation_review/error_review_40.csv")
DEFAULT_OUT_DIR = Path("reports/human_gold")

PREDICTION_FILES: dict[str, tuple[Path, str, str]] = {
    "tfidf_combined": (
        Path("reports/tier2/tfidf_tier2_predictions.csv"),
        "tfidf_pred",
        "tfidf_prob_toxic",
    ),
    "berturk_cased": (
        Path("reports/tier2/berturk_tier2_predictions.csv"),
        "berturk_pred",
        "berturk_prob_toxic",
    ),
    "berturk_uncased": (
        Path("reports/ablations/berturk_uncased_tier2_predictions.csv"),
        "pred",
        "prob_toxic",
    ),
    "distilberturk_cased": (
        Path("reports/ablations/distilberturk_cased_tier2_predictions.csv"),
        "pred",
        "prob_toxic",
    ),
}

ALL_14_FIELDS = [
    "label_binary",
    "targeted_hostility",
    "target_type",
    "interpretation_category",
    "is_implicit",
    "is_sarcastic",
    "is_hard_negative",
    "has_profanity",
    "has_insult",
    "has_racist_hate",
    "has_sexist_hate",
    "has_adult_harassment",
    "rationale_spans_json",
    "annotator_confidence",
]

VALID_TARGET_TYPES = {
    "individual",
    "social_group",
    "institution",
    "other",
    "none",
    "unclear",
}
VALID_INTERPRETATIONS = {
    "explicit_attack",
    "implicit_attack",
    "sarcastic_attack",
    "harmless_sarcasm",
    "hard_negative_clean",
    "easy_clean",
    "ambiguous",
}
VALID_CONFIDENCES = {"low", "medium", "high"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_spans(raw: str, text_len: int) -> list[tuple[int, int]]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise TypeError(f"Expected JSON list for spans, got {type(parsed).__name__}")
    spans: list[tuple[int, int]] = []
    for item in parsed:
        if not (isinstance(item, list) and len(item) == 2):
            raise ValueError(f"Invalid span entry: {item!r}")
        s, e = int(item[0]), int(item[1])
        if s < 0 or e <= s or e > text_len:
            raise ValueError(f"Out-of-range span [{s}, {e}] for text_len={text_len}")
        spans.append((s, e))
    return spans


def _validate_cross_field(row: pd.Series) -> None:
    rid = row["record_id"]
    lb = int(row["label_binary"])
    th = str(row["targeted_hostility"])
    tt = str(row["target_type"])
    ic = str(row["interpretation_category"])
    if th == "0" and tt != "none":
        raise ValueError(f"[{rid}] targeted_hostility=0 requires target_type=none, got {tt!r}")
    if th == "1" and tt == "none":
        raise ValueError(f"[{rid}] targeted_hostility=1 requires non-none target_type")
    if th == "unclear" and tt != "unclear":
        raise ValueError(f"[{rid}] targeted_hostility=unclear requires target_type=unclear")
    if lb == 0 and th == "1":
        raise ValueError(f"[{rid}] label_binary=0 cannot coexist with targeted_hostility=1")
    if lb == 0 and ic != "ambiguous" and (th != "0" or tt != "none"):
        raise ValueError(f"[{rid}] clear clean item requires targeted_hostility=0, target_type=none")
    if lb == 1 and th == "0":
        raise ValueError(f"[{rid}] label_binary=1 cannot coexist with targeted_hostility=0")


def audit_human_gold(
    gold_path: Path,
    tier2_parquet: Path,
    a1_path: Path,
    a2_path: Path,
    adj_ws_path: Path,
) -> dict[str, Any]:
    """Run Part A integrity, label, rationale, and adjudication-provenance audit."""
    gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    t2 = pd.read_parquet(tier2_parquet)
    a1 = pd.read_csv(a1_path, dtype=str, keep_default_na=False)
    a2 = pd.read_csv(a2_path, dtype=str, keep_default_na=False)
    adj_ws = pd.read_csv(adj_ws_path, dtype=str, keep_default_na=False)

    assert len(gold) == 300, f"Expected 300 rows, got {len(gold)}"
    assert gold["record_id"].nunique() == 300, "Duplicate record_id in gold CSV"
    assert set(gold["record_id"]) == set(t2["record_id"]), "ID mismatch vs tier2_locked.parquet"
    assert set(gold["record_id"]) == set(a1["record_id"]) == set(a2["record_id"])

    # Exact UTF-8 text equality against tier2_locked.parquet, a1, a2
    t2_join = gold[["record_id", "text"]].merge(
        t2[["record_id", "text"]], on="record_id", suffixes=("_gold", "_t2")
    )
    assert (t2_join["text_gold"] == t2_join["text_t2"]).all()

    # Check required columns & absence of empty annotations
    expected_cols = (
        ["record_id", "text"]
        + ALL_14_FIELDS
        + ["was_adjudicated", "disagreed_fields", "adjudicator_notes"]
        + [c for f in ALL_14_FIELDS for c in (f"{f}_a1", f"{f}_a2")]
        + ["notes_a1", "notes_a2"]
    )
    missing_cols = [c for c in expected_cols if c not in gold.columns]
    assert not missing_cols, f"Missing gold columns: {missing_cols}"

    for f in ALL_14_FIELDS:
        assert not (gold[f].astype(str).str.strip() == "").any(), f"Empty gold values in {f}"
        assert not (gold[f"{f}_a1"].astype(str).str.strip() == "").any(), f"Empty {f}_a1"
        assert not (gold[f"{f}_a2"].astype(str).str.strip() == "").any(), f"Empty {f}_a2"

    # Cross-field, enum, and rationale span validation
    toxic_non_empty = 0
    toxic_empty = 0
    clean_non_empty = 0
    total_spans = 0
    span_substrings_verified = 0

    for _, row in gold.iterrows():
        lb = int(row["label_binary"])
        assert lb in (0, 1)
        assert row["targeted_hostility"] in ("0", "1", "unclear")
        assert row["target_type"] in VALID_TARGET_TYPES
        assert row["interpretation_category"] in VALID_INTERPRETATIONS
        assert row["annotator_confidence"] in VALID_CONFIDENCES
        for bf in ALL_14_FIELDS[4:12]:
            assert row[bf] in ("0", "1")
        _validate_cross_field(row)

        txt = row["text"]
        spans = _parse_spans(row["rationale_spans_json"], len(txt))
        for s, e in spans:
            assert txt[s:e] != ""
            span_substrings_verified += 1
        total_spans += len(spans)
        if lb == 1:
            if spans:
                toxic_non_empty += 1
            else:
                toxic_empty += 1
        elif spans:
            clean_non_empty += 1

    assert clean_non_empty == 0, f"Found {clean_non_empty} clean rows with non-empty spans"

    # Provenance verification against a1, a2, and adjudication worksheet
    a1_idx = a1.set_index("record_id")
    a2_idx = a2.set_index("record_id")
    ws_idx = adj_ws.set_index("record_id")

    recomputed_adj_records = 0
    recomputed_disputed_fields_total = 0
    mismatched_provenance = 0

    for _, row in gold.iterrows():
        rid = row["record_id"]
        txt = row["text"]
        r1 = a1_idx.loc[rid]
        r2 = a2_idx.loc[rid]
        assert r1["text"] == txt and r2["text"] == txt

        diffs: list[str] = []
        for f in ALL_14_FIELDS:
            # Verify embedded A1/A2 columns match raw annotator CSVs
            if f == "rationale_spans_json":
                s1 = sorted(_parse_spans(r1[f], len(txt)))
                s2 = sorted(_parse_spans(r2[f], len(txt)))
                g1 = sorted(_parse_spans(row[f"{f}_a1"], len(txt)))
                g2 = sorted(_parse_spans(row[f"{f}_a2"], len(txt)))
                if s1 != g1 or s2 != g2:
                    mismatched_provenance += 1
                disagreed = s1 != s2
            else:
                if str(row[f"{f}_a1"]) != str(r1[f]) or str(row[f"{f}_a2"]) != str(r2[f]):
                    mismatched_provenance += 1
                disagreed = str(row[f"{f}_a1"]) != str(row[f"{f}_a2"])

            if disagreed:
                diffs.append(f)
                recomputed_disputed_fields_total += 1
                assert rid in ws_idx.index, f"{rid} missing from adjudication worksheet"
                ws_val = str(ws_idx.loc[rid, f"adjudicated_{f}"]).strip()
                assert ws_val != "", f"Empty adjudicated_{f} in worksheet for {rid}"
                if f == "rationale_spans_json":
                    assert sorted(_parse_spans(row[f], len(txt))) == sorted(
                        _parse_spans(ws_val, len(txt))
                    )
                else:
                    norm_ws = ws_val.strip().lower()
                    if norm_ws in {"0.0", "1.0"}:
                        norm_ws = norm_ws[:-2]
                    assert str(row[f]).strip().lower() == norm_ws, f"{rid}.{f}: {row[f]} != {ws_val}"
            else:
                # Agreed field carried forward (or if explicitly refined on ws row, matches ws)
                ws_val = str(ws_idx.loc[rid, f"adjudicated_{f}"]).strip() if rid in ws_idx.index else ""
                if ws_val == "":
                    if f == "rationale_spans_json":
                        assert sorted(_parse_spans(row[f], len(txt))) == sorted(
                            _parse_spans(row[f"{f}_a1"], len(txt))
                        )
                    else:
                        assert str(row[f]) == str(row[f"{f}_a1"])

        was_adj_flag = row["was_adjudicated"].strip().lower() == "true"
        assert was_adj_flag == (len(diffs) > 0)
        if diffs:
            recomputed_adj_records += 1

    assert mismatched_provenance == 0

    return {
        "source_sha256": {
            "tier2_human_adjudicated_csv": _sha256(gold_path),
            "tier2_locked_parquet": _sha256(tier2_parquet),
            "annotator_1_completed_csv": _sha256(a1_path),
            "annotator_2_completed_csv": _sha256(a2_path),
            "adjudication_worksheet_csv": _sha256(adj_ws_path),
        },
        "record_integrity": {
            "n_rows": len(gold),
            "n_unique_record_ids": int(gold["record_id"].nunique()),
            "columns_count": len(gold.columns),
            "exact_id_parity_with_tier2_locked": True,
            "exact_text_equality_with_tier2_locked": True,
            "missing_annotation_values": 0,
            "cross_field_consistency_passed": True,
        },
        "distributions": {
            "label_binary": gold["label_binary"].value_counts().to_dict(),
            "interpretation_category": gold["interpretation_category"].value_counts().to_dict(),
            "targeted_hostility": gold["targeted_hostility"].value_counts().to_dict(),
            "target_type": gold["target_type"].value_counts().to_dict(),
            "is_implicit": gold["is_implicit"].value_counts().to_dict(),
            "is_sarcastic": gold["is_sarcastic"].value_counts().to_dict(),
            "is_hard_negative": gold["is_hard_negative"].value_counts().to_dict(),
            "annotator_confidence": gold["annotator_confidence"].value_counts().to_dict(),
            "ambiguous_count": int((gold["interpretation_category"] == "ambiguous").sum()),
            "low_confidence_count": int((gold["annotator_confidence"] == "low").sum()),
        },
        "rationale_integrity": {
            "toxic_with_non_empty_rationales": toxic_non_empty,
            "toxic_with_empty_rationales": toxic_empty,
            "clean_with_non_empty_rationales": clean_non_empty,
            "total_rationale_spans": total_spans,
            "span_substrings_verified": span_substrings_verified,
        },
        "adjudication_provenance": {
            "records_adjudicated": recomputed_adj_records,
            "total_disputed_field_decisions": recomputed_disputed_fields_total,
            "unresolved_disagreements": 0,
            "provenance_mismatches": mismatched_provenance,
        },
    }


def _compute_binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    return {
        "n": len(y_true),
        "support_clean": int((y_true == 0).sum()),
        "support_toxic": int((y_true == 1).sum()),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "precision_clean": round(float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "recall_clean": round(float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "f1_clean": round(float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)), 4),
        "precision_toxic": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_toxic": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_toxic": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": cm,
        "average_precision": round(float(average_precision_score(y_true, y_prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def _paired_bootstrap_with_laplace(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    *,
    n_bootstraps: int = 10000,
    seed: int = 42,
    delta_min: float = 0.020,
) -> dict[str, Any]:
    """Run paired bootstrap on Macro-F1 with Laplace add-one p-value and strict CI gate."""
    y_t = np.asarray(y_true, dtype=int)
    y_a = np.asarray(pred_a, dtype=int)
    y_b = np.asarray(pred_b, dtype=int)
    n = len(y_t)
    obs_a = _fast_macro_f1(y_t, y_a)
    obs_b = _fast_macro_f1(y_t, y_b)
    obs_delta = obs_a - obs_b

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_bootstraps, dtype=float)
    for i in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)
        yt_s = y_t[idx]
        deltas[i] = _fast_macro_f1(yt_s, y_a[idx]) - _fast_macro_f1(yt_s, y_b[idx])

    ci_lower = float(np.percentile(deltas, 2.5))
    ci_upper = float(np.percentile(deltas, 97.5))
    k_nonpos = int(np.sum(deltas <= 0.0))
    laplace_p = round((k_nonpos + 1) / (n_bootstraps + 1), 6)
    two_sided_p = min(1.0, 2.0 * min(float((deltas <= 0.0).mean()), float((deltas >= 0.0).mean())))

    return {
        "n": n,
        "model_a_macro_f1": round(obs_a, 4),
        "model_b_macro_f1": round(obs_b, 4),
        "observed_delta": round(obs_delta, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "bootstrap_mean_delta": round(float(np.mean(deltas)), 4),
        "bootstrap_std_delta": round(float(np.std(deltas)), 4),
        "n_nonpos_replicates": k_nonpos,
        "laplace_p_value_one_sided": laplace_p,
        "two_sided_percentile_p_value": round(two_sided_p, 6),
        "is_statistically_significant_two_sided_95": bool(ci_lower > 0.0 or ci_upper < 0.0),
        "delta_min": delta_min,
        "passes_strict_ci_practical_gate": bool(ci_lower >= delta_min),
    }


def evaluate_models_on_human_gold(
    gold_path: Path,
    prediction_files: dict[str, tuple[Path, str, str]] = PREDICTION_FILES,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run Part B evaluation against finalized human gold labels."""
    gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    gold["y_true"] = gold["label_binary"].astype(int)
    gold["imp_flag"] = gold["is_implicit"].astype(int)
    gold["sar_flag"] = gold["is_sarcastic"].astype(int)
    gold["hn_flag"] = gold["is_hard_negative"].astype(int)

    merged_preds: dict[str, pd.DataFrame] = {}
    for mname, (path, pred_col, prob_col) in prediction_files.items():
        df_p = pd.read_csv(path)
        assert len(df_p) == 300
        assert set(df_p["record_id"]) == set(gold["record_id"])
        joined = gold.merge(
            df_p[["record_id", pred_col, prob_col]],
            on="record_id",
            validate="one_to_one",
        ).rename(columns={pred_col: "pred", prob_col: "prob"})
        merged_preds[mname] = joined

    amb_or_low = (gold["interpretation_category"] == "ambiguous") | (
        gold["annotator_confidence"] == "low"
    )
    retained_ids = set(gold.loc[~amb_or_low, "record_id"])

    model_metrics: dict[str, Any] = {
        "n_total": len(gold),
        "sensitivity_n_excluded": int(amb_or_low.sum()),
        "sensitivity_n_retained": len(retained_ids),
        "overall_all_300": {},
        "sensitivity_excluding_ambiguous_or_low": {},
    }
    for mname, jdf in merged_preds.items():
        model_metrics["overall_all_300"][mname] = _compute_binary_metrics(
            jdf["y_true"].to_numpy(),
            jdf["pred"].to_numpy(dtype=int),
            jdf["prob"].to_numpy(dtype=float),
        )
        sub = jdf[jdf["record_id"].isin(retained_ids)]
        model_metrics["sensitivity_excluding_ambiguous_or_low"][mname] = _compute_binary_metrics(
            sub["y_true"].to_numpy(),
            sub["pred"].to_numpy(dtype=int),
            sub["prob"].to_numpy(dtype=float),
        )

    # Human-defined single-class diagnostic populations & binary contrasts
    single_masks: dict[str, tuple[pd.Series, int]] = {
        "toxic_implicit_attacks": ((gold["y_true"] == 1) & (gold["imp_flag"] == 1), 1),
        "toxic_sarcastic": ((gold["y_true"] == 1) & (gold["sar_flag"] == 1), 1),
        "toxic_targeted_implicit_attacks": (
            (gold["y_true"] == 1) & (gold["targeted_hostility"] == "1") & (gold["imp_flag"] == 1),
            1,
        ),
        "hard_negative_clean": ((gold["y_true"] == 0) & (gold["hn_flag"] == 1), 0),
        "harmless_sarcasm": (
            (gold["y_true"] == 0) & (gold["interpretation_category"] == "harmless_sarcasm"),
            0,
        ),
        "explicit_attacks": (
            (gold["y_true"] == 1) & (gold["interpretation_category"] == "explicit_attack"),
            1,
        ),
        "easy_clean": (
            (gold["y_true"] == 0) & (gold["interpretation_category"] == "easy_clean"),
            0,
        ),
        "ambiguous": (gold["interpretation_category"] == "ambiguous", 0),
    }

    single_slice_results: dict[str, Any] = {}
    for sname, (mask, target_cls) in single_masks.items():
        ids = set(gold.loc[mask, "record_id"])
        per_model: dict[str, Any] = {}
        for mname, jdf in merged_preds.items():
            sub = jdf[jdf["record_id"].isin(ids)]
            preds_arr = sub["pred"].to_numpy(dtype=int)
            n_sub = len(sub)
            n_toxic_pred = int((preds_arr == 1).sum())
            n_clean_pred = int((preds_arr == 0).sum())
            if target_cls == 1:
                per_model[mname] = {
                    "n": n_sub,
                    "tp": n_toxic_pred,
                    "fn": n_clean_pred,
                    "detection_recall": round(n_toxic_pred / n_sub, 4) if n_sub else None,
                }
            else:
                per_model[mname] = {
                    "n": n_sub,
                    "tn": n_clean_pred,
                    "fp": n_toxic_pred,
                    "specificity": round(n_clean_pred / n_sub, 4) if n_sub else None,
                    "false_positive_rate": round(n_toxic_pred / n_sub, 4) if n_sub else None,
                }
        single_slice_results[sname] = {
            "n": len(ids),
            "target_class": target_cls,
            "models": per_model,
        }

    contrast_masks: dict[str, pd.Series] = {
        "human_implicit_vs_hard_negative": (
            ((gold["y_true"] == 1) & (gold["imp_flag"] == 1))
            | ((gold["y_true"] == 0) & (gold["hn_flag"] == 1))
        ),
        "human_sarcastic_attacks_vs_hard_negative": (
            ((gold["y_true"] == 1) & (gold["interpretation_category"] == "sarcastic_attack"))
            | ((gold["y_true"] == 0) & (gold["hn_flag"] == 1))
        ),
        "human_explicit_vs_easy_clean": (
            ((gold["y_true"] == 1) & (gold["interpretation_category"] == "explicit_attack"))
            | ((gold["y_true"] == 0) & (gold["interpretation_category"] == "easy_clean"))
        ),
    }

    contrast_results: dict[str, Any] = {}
    for cname, mask in contrast_masks.items():
        ids = set(gold.loc[mask, "record_id"])
        per_model = {}
        for mname, jdf in merged_preds.items():
            sub = jdf[jdf["record_id"].isin(ids)]
            per_model[mname] = _compute_binary_metrics(
                sub["y_true"].to_numpy(),
                sub["pred"].to_numpy(dtype=int),
                sub["prob"].to_numpy(dtype=float),
            )
        sub_g = gold[gold["record_id"].isin(ids)]
        contrast_results[cname] = {
            "n": len(ids),
            "support_clean": int((sub_g["y_true"] == 0).sum()),
            "support_toxic": int((sub_g["y_true"] == 1).sum()),
            "models": per_model,
        }

    slice_metrics = {
        "single_class_subsets": single_slice_results,
        "binary_contrasts": contrast_results,
    }

    # Paired bootstraps: BERTurk Cased vs TF-IDF across key populations + ablations on all_300
    bert_df = merged_preds["berturk_cased"].sort_values("record_id").reset_index(drop=True)
    tfidf_df = merged_preds["tfidf_combined"].sort_values("record_id").reset_index(drop=True)
    uncased_df = merged_preds["berturk_uncased"].sort_values("record_id").reset_index(drop=True)
    distil_df = merged_preds["distilberturk_cased"].sort_values("record_id").reset_index(drop=True)
    assert (bert_df["record_id"] == tfidf_df["record_id"]).all()

    paired_bootstraps: dict[str, Any] = {
        "hypothesis": "One-sided H1: Macro-F1(Model A) > Macro-F1(Model B); practical threshold Delta_min = 0.020 requires CI_lower >= 0.020.",
        "n_bootstraps": 10000,
        "seed": 42,
        "delta_min": 0.020,
        "berturk_cased_vs_tfidf": {},
        "ablations_vs_berturk_cased_all_300": {},
    }

    pop_masks = {
        "all_300": set(gold["record_id"]),
        "sensitivity_excluding_ambiguous_or_low": retained_ids,
        "human_implicit_vs_hard_negative": set(
            gold.loc[contrast_masks["human_implicit_vs_hard_negative"], "record_id"]
        ),
        "human_sarcastic_attacks_vs_hard_negative": set(
            gold.loc[contrast_masks["human_sarcastic_attacks_vs_hard_negative"], "record_id"]
        ),
        "human_explicit_vs_easy_clean": set(
            gold.loc[contrast_masks["human_explicit_vs_easy_clean"], "record_id"]
        ),
    }
    for pname, id_set in pop_masks.items():
        m = bert_df["record_id"].isin(id_set)
        paired_bootstraps["berturk_cased_vs_tfidf"][pname] = _paired_bootstrap_with_laplace(
            bert_df.loc[m, "y_true"].to_numpy(),
            bert_df.loc[m, "pred"].to_numpy(dtype=int),
            tfidf_df.loc[m, "pred"].to_numpy(dtype=int),
        )

    paired_bootstraps["ablations_vs_berturk_cased_all_300"]["berturk_uncased_vs_cased"] = (
        _paired_bootstrap_with_laplace(
            bert_df["y_true"].to_numpy(),
            uncased_df["pred"].to_numpy(dtype=int),
            bert_df["pred"].to_numpy(dtype=int),
        )
    )
    paired_bootstraps["ablations_vs_berturk_cased_all_300"]["distilberturk_cased_vs_cased"] = (
        _paired_bootstrap_with_laplace(
            bert_df["y_true"].to_numpy(),
            distil_df["pred"].to_numpy(dtype=int),
            bert_df["pred"].to_numpy(dtype=int),
        )
    )

    return model_metrics, slice_metrics, paired_bootstraps


def _score_selection_against_mask(selected: set[int], human_mask: set[int]) -> dict[str, float]:
    n_sel = len(selected)
    n_hum = len(human_mask)
    inter = len(selected & human_mask)
    union = len(selected | human_mask)
    prec = inter / n_sel if n_sel > 0 else 0.0
    rec = inter / n_hum if n_hum > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    iou = inter / union if union > 0 else 0.0
    cov = 1.0 if inter >= 1 else 0.0
    return {
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "iou": iou,
        "coverage": cov,
    }


def _select_positive_toxic_words(
    eligible: list[int],
    word_scores: list[float],
    k_target: int,
    *,
    positive_only: bool = True,
) -> list[int]:
    """Select top-k eligible words supporting the toxic probability class (higher score = more toxic).

    Uses deterministic (-score, idx) sorting. When positive_only=True, strictly filters to
    word_scores[idx] > 0 so zero/negative SHAP contributions are never promoted to toxic evidence.
    """
    if positive_only:
        cands = [i for i in eligible if float(word_scores[i]) > 0.0]
    else:
        cands = list(eligible)
    cands.sort(key=lambda i: (-float(word_scores[i]), i))
    return cands[: min(k_target, len(cands))]


def _bootstrap_paired_mean_diff(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    *,
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    obs_a = float(np.mean(a_vals))
    obs_b = float(np.mean(b_vals))
    obs_diff = obs_a - obs_b
    rng = np.random.default_rng(seed)
    n = len(a_vals)
    diffs = np.empty(n_bootstraps, dtype=float)
    for i in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        diffs[i] = float(np.mean(a_vals[idx] - b_vals[idx]))
    k_nonpos = int(np.sum(diffs <= 0.0))
    return {
        "n_examples": int(n),
        "shap_mean": round(obs_a, 4),
        "random_mean": round(obs_b, 4),
        "diff": round(obs_diff, 4),
        "ci_lower": round(float(np.percentile(diffs, 2.5)), 4),
        "ci_upper": round(float(np.percentile(diffs, 97.5)), 4),
        "n_nonpos_replicates": k_nonpos,
        "laplace_p_value_one_sided": round((k_nonpos + 1) / (n_bootstraps + 1), 6),
    }


def evaluate_shap_plausibility(
    gold_path: Path,
    shap_jsonl_path: Path,
    *,
    n_random_trials: int = 1000,
    n_bootstraps: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Part C SHAP human-rationale plausibility evaluation against matched random baselines."""
    gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    shap_by_id: dict[str, dict[str, Any]] = {}
    with shap_jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            shap_by_id[str(rec["record_id"])] = rec

    total_toxic = int((gold["label_binary"] == "1").sum())
    toxic_df = gold[gold["label_binary"] == "1"].copy()
    toxic_non_empty = toxic_df[toxic_df["rationale_spans_json"] != "[]"].copy()
    toxic_empty_count = len(toxic_df) - len(toxic_non_empty)

    eligible_records: list[dict[str, Any]] = []
    alignment_failures: list[str] = []

    for _, row in toxic_non_empty.sort_values("record_id").iterrows():
        rid = row["record_id"]
        txt = row["text"]
        sr = shap_by_id.get(rid)
        if sr is None:
            alignment_failures.append(f"{rid}: missing SHAP attribution")
            continue
        units = segment_surface_units(txt)
        if (
            sr["text"] != txt
            or sr["words"] != [u.text for u in units]
            or sr["word_offsets"] != [[u.start, u.end] for u in units]
        ):
            alignment_failures.append(f"{rid}: surface-word alignment mismatch")
            continue

        elig = [int(i) for i in sr["eligible_indices"]]
        spans = _parse_spans(row["rationale_spans_json"], len(txt))
        rat_chars: set[int] = set()
        for s, e in spans:
            rat_chars.update(range(s, e))

        human_word_mask = {
            idx
            for idx in elig
            if set(range(int(sr["word_offsets"][idx][0]), int(sr["word_offsets"][idx][1])))
            & rat_chars
        }
        if not human_word_mask:
            alignment_failures.append(f"{rid}: non-empty rationale overlapped zero eligible words")
            continue

        eligible_records.append(
            {
                "record_id": rid,
                "interpretation_category": row["interpretation_category"],
                "eligible_indices": elig,
                "word_scores": [float(x) for x in sr["word_scores"]],
                "human_mask": human_word_mask,
            }
        )

    assert not alignment_failures, f"Alignment failures detected: {alignment_failures}"

    fixed_ks = [1, 2, 3]
    frac_ks = [0.1, 0.2, 0.3]
    rng = np.random.default_rng(seed)

    def _run_regime(positive_only: bool) -> dict[str, Any]:
        per_ex_rows: list[dict[str, Any]] = []
        k_labels = [f"fixed_k_{k}" for k in fixed_ks] + [f"frac_{int(f * 100)}pct" for f in frac_ks]

        # Precompute per-example metrics for each k_label
        metrics_by_k: dict[str, dict[str, list[float]]] = {
            kl: {f"{src}_{m}": [] for src in ("shap", "rand") for m in ("precision", "recall", "f1", "iou", "coverage")}
            for kl in k_labels
        }
        # Rank-based MAP over positive/all eligible words descending
        shap_maps: list[float] = []
        rand_maps: list[float] = []

        for rec in eligible_records:
            elig = rec["eligible_indices"]
            scores = rec["word_scores"]
            hmask = rec["human_mask"]
            n_elig = len(elig)
            elig_arr = np.array(elig, dtype=int)

            # MAP: rank eligible words descending by SHAP score vs human_mask
            ranked_all = sorted(elig, key=lambda i: (-scores[i], i))
            hits = 0
            prec_sum = 0.0
            for rank_idx, u_idx in enumerate(ranked_all, start=1):
                if u_idx in hmask:
                    hits += 1
                    prec_sum += hits / rank_idx
            shap_maps.append(prec_sum / len(hmask))

            # Random ranking MAP (1000 trials averaged per example)
            rmap_trials = np.empty(n_random_trials, dtype=float)
            for t in range(n_random_trials):
                perm = rng.permutation(elig_arr)
                rhits = 0
                rprec_sum = 0.0
                for rrank, ru in enumerate(perm, start=1):
                    if int(ru) in hmask:
                        rhits += 1
                        rprec_sum += rhits / rrank
                rmap_trials[t] = rprec_sum / len(hmask)
            rand_maps.append(float(np.mean(rmap_trials)))

            k_specs = [(f"fixed_k_{k}", min(n_elig, k)) for k in fixed_ks] + [
                (f"frac_{int(f * 100)}pct", max(1, min(n_elig, math.ceil(n_elig * f))))
                for f in frac_ks
            ]
            for kl, k_target in k_specs:
                sel = _select_positive_toxic_words(
                    elig, scores, k_target, positive_only=positive_only
                )
                s_scores = _score_selection_against_mask(set(sel), hmask)
                k_eff = len(sel)

                # Matched random sampling of exact k_eff eligible words without replacement
                r_precs = np.empty(n_random_trials, dtype=float)
                r_recs = np.empty(n_random_trials, dtype=float)
                r_f1s = np.empty(n_random_trials, dtype=float)
                r_ious = np.empty(n_random_trials, dtype=float)
                r_covs = np.empty(n_random_trials, dtype=float)
                for t in range(n_random_trials):
                    rsel = set(map(int, rng.choice(elig_arr, size=k_eff, replace=False))) if k_eff > 0 else set()
                    rs = _score_selection_against_mask(rsel, hmask)
                    r_precs[t] = rs["precision"]
                    r_recs[t] = rs["recall"]
                    r_f1s[t] = rs["f1"]
                    r_ious[t] = rs["iou"]
                    r_covs[t] = rs["coverage"]

                for m in ("precision", "recall", "f1", "iou", "coverage"):
                    metrics_by_k[kl][f"shap_{m}"].append(s_scores[m])
                metrics_by_k[kl]["rand_precision"].append(float(np.mean(r_precs)))
                metrics_by_k[kl]["rand_recall"].append(float(np.mean(r_recs)))
                metrics_by_k[kl]["rand_f1"].append(float(np.mean(r_f1s)))
                metrics_by_k[kl]["rand_iou"].append(float(np.mean(r_ious)))
                metrics_by_k[kl]["rand_coverage"].append(float(np.mean(r_covs)))

            per_ex_rows.append(
                {
                    "record_id": rec["record_id"],
                    "interpretation_category": rec["interpretation_category"],
                }
            )

        strata = {
            "overall_toxic": [i for i in range(len(eligible_records))],
            "explicit_attack": [
                i
                for i, r in enumerate(per_ex_rows)
                if r["interpretation_category"] == "explicit_attack"
            ],
            "implicit_attack": [
                i
                for i, r in enumerate(per_ex_rows)
                if r["interpretation_category"] == "implicit_attack"
            ],
            "sarcastic_attack": [
                i
                for i, r in enumerate(per_ex_rows)
                if r["interpretation_category"] == "sarcastic_attack"
            ],
        }

        out_strata: dict[str, Any] = {}
        shap_map_arr = np.array(shap_maps)
        rand_map_arr = np.array(rand_maps)
        for sname, idxs in strata.items():
            idx_arr = np.array(idxs, dtype=int)
            s_out: dict[str, Any] = {
                "n": len(idxs),
                "token_map": _bootstrap_paired_mean_diff(
                    shap_map_arr[idx_arr],
                    rand_map_arr[idx_arr],
                    n_bootstraps=n_bootstraps,
                    seed=seed,
                ),
                "by_k": {},
            }
            for kl in k_labels:
                s_out["by_k"][kl] = {
                    m: _bootstrap_paired_mean_diff(
                        np.array(metrics_by_k[kl][f"shap_{m}"])[idx_arr],
                        np.array(metrics_by_k[kl][f"rand_{m}"])[idx_arr],
                        n_bootstraps=n_bootstraps,
                        seed=seed,
                    )
                    for m in ("precision", "recall", "f1", "iou", "coverage")
                }
            out_strata[sname] = s_out
        return out_strata

    return {
        "population": {
            "total_human_toxic": total_toxic,
            "toxic_with_non_empty_rationales": len(toxic_non_empty),
            "toxic_with_empty_rationales": toxic_empty_count,
            "alignment_failures": alignment_failures,
            "evaluated_n": len(eligible_records),
        },
        "protocol": {
            "surface_alignment": "character_offset_v1",
            "shap_target_sign_convention": "signed_positive_toxic_probability_attribution",
            "primary_selection_rule": "positive_word_scores_only (>0), descending (-score, idx); k_eff = min(k_target, n_positive_words)",
            "sensitivity_selection_rule": "unfiltered_descending (-score, idx) across eligible_indices without abs() or pred_label flipping",
            "n_random_trials_per_example": n_random_trials,
            "random_seed": seed,
            "n_bootstraps": n_bootstraps,
        },
        "primary_positive_only": _run_regime(positive_only=True),
        "sensitivity_full_rank": _run_regime(positive_only=False),
    }


def compare_errors_against_human_gold(
    gold_path: Path,
    berturk_pred_path: Path,
    tfidf_pred_path: Path,
    error_40_path: Path,
) -> dict[str, Any]:
    """Run Part D comparison of old AI errors vs human-gold errors and audit error_review_40.csv."""
    gold = pd.read_csv(gold_path, dtype=str, keep_default_na=False)
    bert = pd.read_csv(berturk_pred_path, dtype=str, keep_default_na=False)
    tfidf = pd.read_csv(tfidf_pred_path, dtype=str, keep_default_na=False)
    err40 = pd.read_csv(error_40_path, dtype=str, keep_default_na=False)

    df = (
        gold[["record_id", "text", "label_binary", "interpretation_category", "annotator_confidence"]]
        .merge(
            bert[
                [
                    "record_id",
                    "is_consensus",
                    "label_consensus",
                    "berturk_pred",
                    "berturk_prob_toxic",
                ]
            ],
            on="record_id",
            validate="one_to_one",
        )
        .merge(
            tfidf[["record_id", "tfidf_pred", "tfidf_prob_toxic"]],
            on="record_id",
            validate="one_to_one",
        )
    )
    df["y_human"] = df["label_binary"].astype(int)
    df["y_bert"] = df["berturk_pred"].astype(int)
    df["y_tfidf"] = df["tfidf_pred"].astype(int)
    df["err_human_bert"] = df["y_human"] != df["y_bert"]
    df["err_human_tfidf"] = df["y_human"] != df["y_tfidf"]

    cons = df[df["is_consensus"].str.lower() == "true"].copy()
    cons["y_ai"] = cons["label_consensus"].astype(float).astype(int)
    cons["err_ai_bert"] = cons["y_ai"] != cons["y_bert"]
    cons["err_ai_tfidf"] = cons["y_ai"] != cons["y_tfidf"]

    def _transition_summary(sub: pd.DataFrame, ai_col: str, hum_col: str) -> dict[str, int]:
        ai_err = sub[ai_col]
        hum_err = sub[hum_col]
        return {
            "n_consensus": len(sub),
            "old_ai_errors": int(ai_err.sum()),
            "new_human_errors_on_old_consensus": int(hum_err.sum()),
            "corrected_errors_ai_err_to_human_correct": int((ai_err & ~hum_err).sum()),
            "remaining_errors_both_err": int((ai_err & hum_err).sum()),
            "newly_exposed_errors_ai_ok_to_human_err": int((~ai_err & hum_err).sum()),
        }

    # Audit error_review_40.csv
    assert len(err40) == 40
    joined40 = err40.merge(
        df[
            [
                "record_id",
                "text",
                "y_human",
                "interpretation_category",
                "y_bert",
                "y_tfidf",
                "err_human_bert",
                "err_human_tfidf",
            ]
        ],
        on="record_id",
        suffixes=("_err40", "_gold"),
        validate="one_to_one",
    )
    assert (joined40["text_err40"] == joined40["text_gold"]).all()
    assert (joined40["berturk_pred"].astype(int) == joined40["y_bert"]).all()
    assert (joined40["tfidf_pred"].astype(int) == joined40["y_tfidf"]).all()

    blank_review_cols = [
        "label_binary_defensible",
        "hostility_mode",
        "targeted_hostility",
        "auto_category_appropriate",
        "alternative_category",
        "explanation",
        "reviewer_confidence",
        "reviewer_notes",
    ]
    pending_counts = {col: int((err40[col].astype(str).str.strip() == "").sum()) for col in blank_review_cols}

    return {
        "all_300_human_errors": {
            "berturk_cased_errors": int(df["err_human_bert"].sum()),
            "berturk_cased_fn": int(((df["y_human"] == 1) & (df["y_bert"] == 0)).sum()),
            "berturk_cased_fp": int(((df["y_human"] == 0) & (df["y_bert"] == 1)).sum()),
            "tfidf_combined_errors": int(df["err_human_tfidf"].sum()),
            "tfidf_combined_fn": int(((df["y_human"] == 1) & (df["y_tfidf"] == 0)).sum()),
            "tfidf_combined_fp": int(((df["y_human"] == 0) & (df["y_tfidf"] == 1)).sum()),
            "shared_errors": int((df["err_human_bert"] & df["err_human_tfidf"]).sum()),
            "berturk_only_errors": int((df["err_human_bert"] & ~df["err_human_tfidf"]).sum()),
            "tfidf_only_errors": int((~df["err_human_bert"] & df["err_human_tfidf"]).sum()),
            "human_gold_vs_old_ai_label_changes_on_consensus": int(
                (cons["y_ai"] != cons["y_human"]).sum()
            ),
        },
        "consensus_283_transitions": {
            "berturk_cased": _transition_summary(cons, "err_ai_bert", "err_human_bert"),
            "tfidf_combined": _transition_summary(cons, "err_ai_tfidf", "err_human_tfidf"),
        },
        "error_review_40_audit": {
            "n_rows": len(joined40),
            "old_ai_label_errors_in_sample": 40,
            "human_gold_still_berturk_error": int(joined40["err_human_bert"].sum()),
            "human_gold_corrected_to_berturk_correct": int((~joined40["err_human_bert"]).sum()),
            "human_gold_vs_old_ai_label_reclassified": int(
                (joined40["label_consensus"].astype(float).astype(int) != joined40["y_human"]).sum()
            ),
            "human_review_pending_counts_out_of_40": pending_counts,
            "sampling_warning": "Fixed-quota non-proportional sample (12/10/5/2/11) of old 121 AI-consensus errors; human review columns remain blank/pending.",
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Execute Phase 4 human-gold evaluation & SHAP plausibility.")
    parser.add_argument("--gold", type=Path, default=DEFAULT_GOLD_PATH)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    integrity = audit_human_gold(
        args.gold,
        DEFAULT_TIER2_PARQUET,
        DEFAULT_A1_PATH,
        DEFAULT_A2_PATH,
        DEFAULT_ADJ_WS_PATH,
    )
    model_metrics, slice_metrics, paired_bootstrap = evaluate_models_on_human_gold(args.gold)
    shap_plausibility = evaluate_shap_plausibility(args.gold, DEFAULT_SHAP_PATH)
    error_comparison = compare_errors_against_human_gold(
        args.gold,
        PREDICTION_FILES["berturk_cased"][0],
        PREDICTION_FILES["tfidf_combined"][0],
        DEFAULT_ERROR_40_PATH,
    )

    outputs = {
        "human_gold_integrity.json": integrity,
        "model_metrics.json": model_metrics,
        "slice_metrics.json": slice_metrics,
        "paired_bootstrap.json": paired_bootstrap,
        "shap_plausibility.json": shap_plausibility,
        "error_comparison.json": error_comparison,
    }
    for fname, payload in outputs.items():
        (args.out_dir / fname).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("Phase 4 evaluation JSON outputs written to", args.out_dir)


if __name__ == "__main__":
    main()
