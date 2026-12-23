"""Deterministic aggregate audit & summary for the 40-case qualitative error review.

Reads ``data/annotation_review/error_review_40_reviewed.csv`` (AI-assisted,
reviewer-directed qualitative review), validates all 40 rows and all 8 qualitative
review fields, verifies model-interaction parity, and emits aggregate-only JSON to
``reports/human_gold/qualitative_error_review_summary.json`` without exposing any
raw Turkish texts, ``record_id`` values, or row-level reviewer notes.

Usage::

    uv run python scripts/summarize_error_review.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_REVIEWED_CSV = Path("data/annotation_review/error_review_40_reviewed.csv")
DEFAULT_TEMPLATE_CSV = Path("data/annotation_review/error_review_40.csv")
DEFAULT_OUT_JSON = Path("reports/human_gold/qualitative_error_review_summary.json")

EXPECTED_REVIEW_COLUMNS = [
    "record_id",
    "text",
    "label_consensus",
    "primary_slice",
    "slice_sarcasm_toxic",
    "berturk_pred",
    "berturk_prob_toxic",
    "tfidf_pred",
    "tfidf_prob_toxic",
    "berturk_error_type",
    "model_interaction",
    "auto_error_category",
    "label_binary_defensible",
    "hostility_mode",
    "targeted_hostility",
    "auto_category_appropriate",
    "alternative_category",
    "explanation",
    "reviewer_confidence",
    "reviewer_notes",
]

VALID_DEFENSIBLE = ("yes", "no")
VALID_HOSTILITY_MODES = ("sarcastic", "implicit", "explicit", "none")
VALID_TARGETED = ("0", "1")
VALID_APPROPRIATE = ("yes", "no")
VALID_CONFIDENCE = ("high", "medium", "low")
VALID_AUTO_CATEGORIES = (
    "fn_missed_implicit_nonsarcastic",
    "fn_missed_sarcastic_toxicity",
    "fn_missed_explicit_toxicity",
    "fn_missed_mixed_implicit",
    "fp_hard_negative_lexical_or_topic_trigger",
)
VALID_ERROR_TYPES = ("false_negative", "false_positive")
VALID_INTERACTIONS = ("shared_error", "berturk_introduced_error")


def _norm_str(val: Any) -> str:
    return "" if pd.isna(val) else str(val).strip()


def validate_reviewed_error_df(
    df: pd.DataFrame,
    *,
    expected_n: int | None = 40,
    template_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Validate reviewed error-analysis rows, allowed categories, and cross-field rules."""
    missing_cols = [c for c in EXPECTED_REVIEW_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Reviewed CSV missing required columns: {missing_cols}")

    if expected_n is not None and len(df) != expected_n:
        raise ValueError(f"Expected {expected_n} rows in reviewed CSV, found {len(df)}")
    if len(df) == 0:
        raise ValueError("Reviewed CSV is empty.")
    if df["record_id"].duplicated().any():
        raise ValueError("Reviewed CSV contains duplicate record_id values.")

    if template_df is not None:
        if set(df["record_id"]) != set(template_df["record_id"]):
            raise ValueError("Reviewed CSV record_id set does not match error_review_40.csv template.")
        joined = df[["record_id", "text"]].merge(
            template_df[["record_id", "text"]], on="record_id", suffixes=("_rev", "_tpl")
        )
        if not (joined["text_rev"] == joined["text_tpl"]).all():
            raise ValueError("Reviewed CSV text differs from error_review_40.csv template.")

    clean_df = df.copy()
    for col in clean_df.columns:
        clean_df[col] = clean_df[col].map(_norm_str)

    for idx, row in clean_df.iterrows():
        rid = row["record_id"]
        if not rid or not row["text"]:
            raise ValueError(f"Row {idx} missing record_id or text.")

        if row["berturk_error_type"] not in VALID_ERROR_TYPES:
            raise ValueError(f"[{rid}] invalid berturk_error_type: {row['berturk_error_type']!r}")
        if row["model_interaction"] not in VALID_INTERACTIONS:
            raise ValueError(f"[{rid}] invalid model_interaction: {row['model_interaction']!r}")
        if row["auto_error_category"] not in VALID_AUTO_CATEGORIES:
            raise ValueError(f"[{rid}] invalid auto_error_category: {row['auto_error_category']!r}")

        defensible = row["label_binary_defensible"].lower()
        if defensible not in VALID_DEFENSIBLE:
            raise ValueError(
                f"[{rid}] invalid or missing label_binary_defensible: {row['label_binary_defensible']!r}"
            )

        hmode = row["hostility_mode"].lower()
        if hmode not in VALID_HOSTILITY_MODES:
            raise ValueError(f"[{rid}] invalid or missing hostility_mode: {row['hostility_mode']!r}")

        th = row["targeted_hostility"].lower()
        if th in {"0.0", "1.0"}:
            th = th[:-2]
        if th not in VALID_TARGETED:
            raise ValueError(
                f"[{rid}] invalid or missing targeted_hostility: {row['targeted_hostility']!r}"
            )

        # Consistency between hostility_mode and targeted_hostility
        if hmode == "none" and th != "0":
            raise ValueError(f"[{rid}] hostility_mode='none' requires targeted_hostility='0', got {th!r}")
        if hmode != "none" and th != "1":
            raise ValueError(
                f"[{rid}] hostile mode {hmode!r} requires targeted_hostility='1', got {th!r}"
            )

        appr = row["auto_category_appropriate"].lower()
        if appr not in VALID_APPROPRIATE:
            raise ValueError(
                f"[{rid}] invalid or missing auto_category_appropriate: {row['auto_category_appropriate']!r}"
            )

        alt = row["alternative_category"]
        if appr == "no":
            if not alt:
                raise ValueError(
                    f"[{rid}] auto_category_appropriate='no' requires non-empty alternative_category."
                )
            if alt not in VALID_AUTO_CATEGORIES:
                raise ValueError(f"[{rid}] invalid alternative_category: {alt!r}")
            if alt == row["auto_error_category"]:
                raise ValueError(
                    f"[{rid}] alternative_category {alt!r} must differ from auto_error_category."
                )
        elif alt != "":
            raise ValueError(
                f"[{rid}] auto_category_appropriate='yes' requires empty alternative_category, got {alt!r}."
            )

        if not row["explanation"]:
            raise ValueError(f"[{rid}] missing required explanation text.")

        conf = row["reviewer_confidence"].lower()
        if conf not in VALID_CONFIDENCE:
            raise ValueError(
                f"[{rid}] invalid or missing reviewer_confidence: {row['reviewer_confidence']!r}"
            )

        clean_df.at[idx, "label_binary_defensible"] = defensible
        clean_df.at[idx, "hostility_mode"] = hmode
        clean_df.at[idx, "targeted_hostility"] = th
        clean_df.at[idx, "auto_category_appropriate"] = appr
        clean_df.at[idx, "reviewer_confidence"] = conf

    return clean_df


def summarize_reviewed_errors(
    reviewed_path: Path,
    *,
    template_path: Path | None = None,
    expected_n: int | None = 40,
) -> dict[str, Any]:
    """Compute strictly aggregate-only summary statistics from a validated reviewed error CSV."""
    df_raw = pd.read_csv(reviewed_path, dtype=str, keep_default_na=False)
    tpl_df = (
        pd.read_csv(template_path, dtype=str, keep_default_na=False)
        if template_path is not None and template_path.exists()
        else None
    )
    df = validate_reviewed_error_df(df_raw, expected_n=expected_n, template_df=tpl_df)

    fn_df = df[df["berturk_error_type"] == "false_negative"]
    fp_df = df[df["berturk_error_type"] == "false_positive"]

    fn_shared = int((fn_df["model_interaction"] == "shared_error").sum())
    fn_intro = int((fn_df["model_interaction"] == "berturk_introduced_error").sum())
    fp_shared = int((fp_df["model_interaction"] == "shared_error").sum())
    fp_intro = int((fp_df["model_interaction"] == "berturk_introduced_error").sum())

    tfidf_detected_fn_df = fn_df[fn_df["tfidf_pred"] == "1"]
    inappropriate_df = df[df["auto_category_appropriate"] == "no"]
    transitions = (
        inappropriate_df.groupby(["auto_error_category", "alternative_category"])
        .size()
        .reset_index(name="count")
    )
    corrected_categories = df.apply(
        lambda r: r["alternative_category"]
        if r["auto_category_appropriate"] == "no"
        else r["auto_error_category"],
        axis=1,
    )
    med_conf_df = df[df["reviewer_confidence"] == "medium"]

    return {
        "review_methodology": {
            "type": "ai_assisted_reviewer_directed_qualitative_review",
            "source_file": str(reviewed_path),
            "n_reviewed": len(df),
            "sampling_design": "fixed_quota_non_proportional_sample_from_121_ai_consensus_errors",
            "prevalence_warning": (
                "Sample quotas (12/10/5/2/11) were fixed per automatic error category and "
                "must NOT be interpreted as full-benchmark error prevalence."
            ),
        },
        "quota_accounting": {
            "auto_error_category": {
                k: int(v) for k, v in df["auto_error_category"].value_counts().items()
            },
            "berturk_error_type": {
                k: int(v) for k, v in df["berturk_error_type"].value_counts().items()
            },
            "model_interaction": {
                k: int(v) for k, v in df["model_interaction"].value_counts().items()
            },
        },
        "qualitative_review_distributions": {
            "label_binary_defensible": {
                k: int(v) for k, v in df["label_binary_defensible"].value_counts().items()
            },
            "hostility_mode": {
                k: int(v) for k, v in df["hostility_mode"].value_counts().items()
            },
            "targeted_hostility": {
                k: int(v) for k, v in df["targeted_hostility"].value_counts().items()
            },
            "auto_category_appropriate": {
                k: int(v) for k, v in df["auto_category_appropriate"].value_counts().items()
            },
            "reviewer_confidence": {
                k: int(v) for k, v in df["reviewer_confidence"].value_counts().items()
            },
        },
        "automatic_category_validation": {
            "appropriate_count": int((df["auto_category_appropriate"] == "yes").sum()),
            "inappropriate_count": len(inappropriate_df),
            "corrections": [
                {
                    "from_category": str(r["auto_error_category"]),
                    "to_category": str(r["alternative_category"]),
                    "count": int(r["count"]),
                }
                for _, r in transitions.iterrows()
            ],
            "corrected_category_distribution": {
                k: int(v) for k, v in corrected_categories.value_counts().items()
            },
        },
        "model_comparison_overlap": {
            "false_negatives": {
                "total": len(fn_df),
                "shared_error": fn_shared,
                "berturk_introduced_error": fn_intro,
                "tfidf_detected_attacks": len(tfidf_detected_fn_df),
                "tfidf_detected_by_hostility_mode": {
                    k: int(v) for k, v in tfidf_detected_fn_df["hostility_mode"].value_counts().items()
                },
            },
            "false_positives": {
                "total": len(fp_df),
                "shared_error": fp_shared,
                "berturk_introduced_error": fp_intro,
            },
            "overall_totals": {
                "shared_errors": fn_shared + fp_shared,
                "berturk_introduced_errors": fn_intro + fp_intro,
            },
        },
        "confidence_uncertainty_audit": {
            "high_confidence_count": int((df["reviewer_confidence"] == "high").sum()),
            "medium_confidence_count": len(med_conf_df),
            "low_confidence_count": int((df["reviewer_confidence"] == "low").sum()),
            "medium_confidence_breakdown": {
                "by_error_type": {
                    k: int(v) for k, v in med_conf_df["berturk_error_type"].value_counts().items()
                },
                "by_hostility_mode": {
                    k: int(v) for k, v in med_conf_df["hostility_mode"].value_counts().items()
                },
                "by_primary_slice": {
                    k: int(v) for k, v in med_conf_df["primary_slice"].value_counts().items()
                },
            },
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate and summarize the 40-case qualitative error review."
    )
    parser.add_argument("--reviewed-csv", type=Path, default=DEFAULT_REVIEWED_CSV)
    parser.add_argument("--template-csv", type=Path, default=DEFAULT_TEMPLATE_CSV)
    parser.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = parser.parse_args(argv)

    summary = summarize_reviewed_errors(
        args.reviewed_csv, template_path=args.template_csv, expected_n=40
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote aggregate qualitative error review summary to {args.out_json}")


if __name__ == "__main__":
    main()
