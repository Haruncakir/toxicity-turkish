"""Evaluate completed dual human annotations, export complete adjudication, and assemble gold labels.

Implements Part E4, Phase 3.1, Phase 3.2, and Phase 3.3 for Team 07:
1. Strictly validates completeness, category membership, span bounds, ID/text parity, and
   all 7 cross-field consistency invariants (never silently modifying annotator answers).
2. Realigns Annotator 1 and Annotator 2 by ``record_id`` independent of row order.
3. Computes raw agreement plus:
   - Ordinary Cohen's kappa for binary/boolean and nominal fields (including
     ``targeted_hostility``, ``target_type``, and ``interpretation_category``).
   - Quadratic weighted Cohen's kappa for ordinal ``annotator_confidence``
     (``low`` < ``medium`` < ``high``).
   - Exact span agreement and character-level Jaccard similarity.
   - Explicit counts of ``ambiguous`` and ``low``-confidence decisions.
4. Exports the exact union of disagreements across all 14 annotation fields into a
   non-destructive blind adjudication worksheet containing all ``*_a1``, ``*_a2``,
   ``notes_a1``/``notes_a2``, ``adjudicated_*``, and ``adjudicator_notes`` columns,
   with zero AI/model predictions or error categories.
5. Deterministic final gold assembly (``assemble_human_gold``) carrying forward agreed
   values, requiring non-empty validated adjudicated decisions for all disagreements,
   re-validating all cross-field invariants and character spans, and preserving A1/A2
   provenance.
6. Optional post-adjudication evaluation against frozen Tier 2 models with a sensitivity
   analysis excluding adjudicated ``ambiguous`` or ``low``-confidence items.

Usage::

    # Export agreement & complete 14-field adjudication worksheet
    uv run python scripts/evaluate_human_annotations.py \
        --a1 data/annotation_review/annotator_1_completed.csv \
        --a2 data/annotation_review/annotator_2_completed.csv \
        --out-dir data/annotation_review/adjudication_v2

    # Assemble frozen 300-record human gold dataset after adjudication
    uv run python scripts/evaluate_human_annotations.py \
        --a1 data/annotation_review/annotator_1_completed.csv \
        --a2 data/annotation_review/annotator_2_completed.csv \
        --out-dir data/annotation_review/adjudication_v2 \
        --assemble-from data/annotation_review/adjudication_v2/adjudication_worksheet.csv \
        --gold-out data/annotation_review/adjudication_v2/tier2_human_adjudicated.csv
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    f1_score,
    precision_score,
    recall_score,
)

REQUIRED_ID_COL = "record_id"
TEXT_COL = "text"
BINARY_FIELDS = ["label_binary"]
BOOLEAN_FIELDS = [
    "is_implicit",
    "is_sarcastic",
    "is_hard_negative",
    "has_profanity",
    "has_insult",
    "has_racist_hate",
    "has_sexist_hate",
    "has_adult_harassment",
]
TARGETED_HOSTILITY_VALUES = ("0", "1", "unclear")
TARGET_TYPE_VALUES = (
    "individual",
    "social_group",
    "institution",
    "other",
    "none",
    "unclear",
)
INTERPRETATION_VALUES = (
    "explicit_attack",
    "implicit_attack",
    "sarcastic_attack",
    "harmless_sarcasm",
    "hard_negative_clean",
    "easy_clean",
    "ambiguous",
)
CONFIDENCE_ORDER = ("low", "medium", "high")

NOMINAL_FIELDS: dict[str, tuple[str, ...]] = {
    "targeted_hostility": TARGETED_HOSTILITY_VALUES,
    "target_type": TARGET_TYPE_VALUES,
    "interpretation_category": INTERPRETATION_VALUES,
}
ORDINAL_FIELDS: dict[str, tuple[str, ...]] = {
    "annotator_confidence": CONFIDENCE_ORDER,
}
SPAN_COL = "rationale_spans_json"

ALL_ANNOTATION_FIELDS = [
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

EXPECTED_TEMPLATE_COLUMNS = [
    REQUIRED_ID_COL,
    TEXT_COL,
    "label_binary",
    "targeted_hostility",
    "target_type",
    "interpretation_category",
    *BOOLEAN_FIELDS,
    SPAN_COL,
    "annotator_confidence",
    "notes",
]


def _parse_bool_or_int(val: Any) -> int:
    if pd.isna(val) or str(val).strip() == "":
        raise ValueError("Missing required binary/boolean annotation value.")
    s = str(val).strip().lower()
    if s in {"1", "1.0", "true", "yes", "evet"}:
        return 1
    if s in {"0", "0.0", "false", "no", "hayır", "hayir"}:
        return 0
    raise ValueError(f"Invalid binary/boolean annotation value: {val!r}")


def _normalize_targeted_hostility(val: Any) -> str:
    if pd.isna(val) or str(val).strip() == "":
        raise ValueError("Missing required targeted_hostility annotation value.")
    s = str(val).strip().lower()
    if s in {"1", "1.0"}:
        return "1"
    if s in {"0", "0.0"}:
        return "0"
    if s == "unclear":
        return "unclear"
    raise ValueError(
        f"Invalid targeted_hostility value: {val!r}; expected one of {TARGETED_HOSTILITY_VALUES}."
    )


def _normalize_enum(val: Any, allowed: tuple[str, ...], field_name: str) -> str:
    if pd.isna(val) or str(val).strip() == "":
        raise ValueError(f"Missing required value in field {field_name}.")
    s = str(val).strip().lower()
    if s not in allowed:
        raise ValueError(f"Invalid {field_name} value {val!r}; expected one of {allowed}.")
    return s


def _parse_spans(val: Any, text_len: int | None = None) -> list[tuple[int, int]]:
    if pd.isna(val) or str(val).strip() == "":
        raise ValueError("Missing rationale_spans_json (use '[]' when no hostile span exists).")
    try:
        parsed = json.loads(str(val))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in rationale_spans_json: {val!r}") from exc
    if not isinstance(parsed, list):
        raise TypeError(f"rationale_spans_json must be a JSON list, got {type(parsed).__name__}")
    spans: list[tuple[int, int]] = []
    for item in parsed:
        if not (isinstance(item, list) and len(item) == 2):
            raise ValueError(f"Each span must be [start, end], got {item!r}")
        if isinstance(item[0], bool) or isinstance(item[1], bool):
            raise TypeError(f"Span bounds must be integers, got {item!r}")
        start, end = int(item[0]), int(item[1])
        if start < 0 or end <= start:
            raise ValueError(f"Invalid character span [{start}, {end}] (must satisfy 0 <= start < end)")
        if text_len is not None and end > text_len:
            raise ValueError(
                f"Span end index {end} exceeds text length {text_len} in {item!r}"
            )
        spans.append((start, end))
    return spans


def _parse_and_validate_field(field: str, val: Any, *, text_len: int) -> Any:
    """Validate and normalize one annotation value according to its schema definition."""
    if field in BINARY_FIELDS or field in BOOLEAN_FIELDS:
        return _parse_bool_or_int(val)
    if field == "targeted_hostility":
        return _normalize_targeted_hostility(val)
    if field in NOMINAL_FIELDS:
        return _normalize_enum(val, NOMINAL_FIELDS[field], field)
    if field in ORDINAL_FIELDS:
        return _normalize_enum(val, ORDINAL_FIELDS[field], field)
    if field == SPAN_COL:
        spans = _parse_spans(val, text_len=text_len)
        return json.dumps([[s, e] for s, e in spans])
    raise ValueError(f"Unknown annotation field: {field!r}")


def _char_set(spans: list[tuple[int, int]]) -> set[int]:
    chars: set[int] = set()
    for start, end in spans:
        chars.update(range(start, end))
    return chars


def _span_jaccard(s1: list[tuple[int, int]], s2: list[tuple[int, int]]) -> float:
    c1, c2 = _char_set(s1), _char_set(s2)
    if not c1 and not c2:
        return 1.0
    if not c1 or not c2:
        return 0.0
    return len(c1 & c2) / len(c1 | c2)


def _safe_cohen_kappa(
    s1: pd.Series,
    s2: pd.Series,
    *,
    labels: list[Any],
    weights: str | None = None,
) -> float:
    unique_obs = set(s1.unique()) | set(s2.unique())
    if len(unique_obs) <= 1:
        return 1.0 if (s1 == s2).all() else 0.0
    score = float(cohen_kappa_score(s1, s2, labels=labels, weights=weights))
    if np.isnan(score):
        return 1.0 if (s1 == s2).all() else 0.0
    return score


def validate_record_consistency(
    *,
    record_id: str,
    label_binary: int,
    targeted_hostility: str,
    target_type: str,
    interpretation_category: str,
    annotator_tag: str = "",
) -> None:
    """Enforce deterministic cross-field consistency across binary, target, and category labels."""
    prefix = f"[{record_id}{annotator_tag}] "
    if targeted_hostility == "0" and target_type != "none":
        raise ValueError(
            f"{prefix}targeted_hostility='0' requires target_type='none', got {target_type!r}."
        )
    if targeted_hostility == "1" and target_type == "none":
        raise ValueError(
            f"{prefix}targeted_hostility='1' requires a non-'none' target_type "
            "(individual, social_group, institution, other, or unclear)."
        )
    if targeted_hostility == "unclear" and target_type != "unclear":
        raise ValueError(
            f"{prefix}targeted_hostility='unclear' requires target_type='unclear', got {target_type!r}."
        )
    if label_binary == 0 and targeted_hostility == "1":
        raise ValueError(
            f"{prefix}label_binary=0 must never coexist with targeted_hostility='1'."
        )
    if (
        label_binary == 0
        and interpretation_category != "ambiguous"
        and (targeted_hostility != "0" or target_type != "none")
    ):
        raise ValueError(
            f"{prefix}Clearly non-toxic item (label_binary=0, "
            f"interpretation_category={interpretation_category!r}) requires "
            "targeted_hostility='0' and target_type='none', got "
            f"targeted_hostility={targeted_hostility!r}, target_type={target_type!r}."
        )
    if label_binary == 1 and targeted_hostility == "0":
        raise ValueError(
            f"{prefix}label_binary=1 must not coexist with targeted_hostility='0'; "
            "use targeted_hostility='unclear' and target_type='unclear' if target relation is indeterminate."
        )


def load_and_validate_pair(a1_path: Path, a2_path: Path) -> pd.DataFrame:
    """Load both annotator CSVs, validate completeness/enums/spans/consistency, and merge by record_id."""
    df1 = pd.read_csv(a1_path, dtype=str, keep_default_na=False)
    df2 = pd.read_csv(a2_path, dtype=str, keep_default_na=False)

    required_input_cols = [c for c in EXPECTED_TEMPLATE_COLUMNS if c != "notes"]
    for name, df in [("annotator_1", df1), ("annotator_2", df2)]:
        missing_cols = [c for c in required_input_cols if c not in df.columns]
        if missing_cols:
            raise ValueError(f"{name} missing required schema columns: {missing_cols}")
        if df[REQUIRED_ID_COL].duplicated().any():
            raise ValueError(f"{name} contains duplicate record_id values.")
        if "notes" not in df.columns:
            df["notes"] = ""

    if set(df1[REQUIRED_ID_COL]) != set(df2[REQUIRED_ID_COL]):
        raise ValueError("Annotator 1 and Annotator 2 do not cover identical record_id sets.")

    merged = df1.merge(df2, on=REQUIRED_ID_COL, suffixes=("_a1", "_a2"), validate="one_to_one")
    if not (merged["text_a1"] == merged["text_a2"]).all():
        raise ValueError("Text mismatch detected between annotator files for at least one record_id.")

    for col in BINARY_FIELDS + BOOLEAN_FIELDS:
        for suf in ("_a1", "_a2"):
            c = f"{col}{suf}"
            if (merged[c].astype(str).str.strip() == "").any():
                raise ValueError(
                    f"Incomplete annotations in column {c}; complete all rows before running."
                )
            merged[c] = merged[c].map(_parse_bool_or_int)

    for col, allowed in NOMINAL_FIELDS.items():
        for suf in ("_a1", "_a2"):
            c = f"{col}{suf}"
            if (merged[c].astype(str).str.strip() == "").any():
                raise ValueError(
                    f"Incomplete annotations in nominal column {c}; complete all rows before running."
                )
            if col == "targeted_hostility":
                merged[c] = merged[c].map(_normalize_targeted_hostility)
            else:
                merged[c] = merged[c].map(lambda v, a=allowed, fn=col: _normalize_enum(v, a, fn))

    for col, ordered_labels in ORDINAL_FIELDS.items():
        for suf in ("_a1", "_a2"):
            c = f"{col}{suf}"
            if (merged[c].astype(str).str.strip() == "").any():
                raise ValueError(
                    f"Incomplete annotations in ordinal column {c}; complete all rows before running."
                )
            merged[c] = merged[c].map(
                lambda v, a=ordered_labels, fn=col: _normalize_enum(v, a, fn)
            )

    for suf in ("_a1", "_a2"):
        c = f"{SPAN_COL}{suf}"
        parsed_col = f"_spans{suf}"
        merged[parsed_col] = [
            _parse_spans(val, text_len=len(txt))
            for val, txt in zip(merged[c], merged["text_a1"], strict=True)
        ]

    for _, row in merged.iterrows():
        for suf in ("_a1", "_a2"):
            validate_record_consistency(
                record_id=str(row[REQUIRED_ID_COL]),
                label_binary=int(row[f"label_binary{suf}"]),
                targeted_hostility=str(row[f"targeted_hostility{suf}"]),
                target_type=str(row[f"target_type{suf}"]),
                interpretation_category=str(row[f"interpretation_category{suf}"]),
                annotator_tag=suf,
            )

    return merged


def _row_disagreed_fields(row: pd.Series) -> list[str]:
    """Return all differing annotation field names (excluding free-text notes)."""
    diffs: list[str] = []
    for col in ALL_ANNOTATION_FIELDS:
        if col == SPAN_COL:
            if sorted(row["_spans_a1"]) != sorted(row["_spans_a2"]):
                diffs.append(col)
        elif row[f"{col}_a1"] != row[f"{col}_a2"]:
            diffs.append(col)
    return diffs


def compute_agreement_summary(merged: pd.DataFrame) -> dict[str, Any]:
    """Compute raw percent agreement, ordinary/weighted Cohen's kappa, spans, and ambiguity counts."""
    results: dict[str, Any] = {"n_records": len(merged), "fields": {}}

    for col in BINARY_FIELDS + BOOLEAN_FIELDS:
        s1 = merged[f"{col}_a1"]
        s2 = merged[f"{col}_a2"]
        pct = float((s1 == s2).mean())
        kappa = _safe_cohen_kappa(s1, s2, labels=[0, 1], weights=None)
        results["fields"][col] = {
            "field_type": "binary",
            "kappa_type": "cohen_unweighted",
            "percent_agreement": round(pct, 4),
            "cohen_kappa": round(kappa, 4),
            "n_disagreements": int((s1 != s2).sum()),
        }

    for col, allowed in NOMINAL_FIELDS.items():
        s1 = merged[f"{col}_a1"]
        s2 = merged[f"{col}_a2"]
        pct = float((s1 == s2).mean())
        kappa = _safe_cohen_kappa(s1, s2, labels=list(allowed), weights=None)
        results["fields"][col] = {
            "field_type": "nominal",
            "kappa_type": "cohen_unweighted",
            "percent_agreement": round(pct, 4),
            "cohen_kappa": round(kappa, 4),
            "n_disagreements": int((s1 != s2).sum()),
        }

    for col, ordered_labels in ORDINAL_FIELDS.items():
        s1 = merged[f"{col}_a1"]
        s2 = merged[f"{col}_a2"]
        pct = float((s1 == s2).mean())
        weighted_kappa = _safe_cohen_kappa(
            s1, s2, labels=list(ordered_labels), weights="quadratic"
        )
        results["fields"][col] = {
            "field_type": "ordinal",
            "kappa_type": "cohen_weighted_quadratic",
            "ordered_labels": list(ordered_labels),
            "percent_agreement": round(pct, 4),
            "weighted_cohen_kappa": round(weighted_kappa, 4),
            "n_disagreements": int((s1 != s2).sum()),
        }

    jaccards = [
        _span_jaccard(s1, s2)
        for s1, s2 in zip(merged["_spans_a1"], merged["_spans_a2"], strict=True)
    ]
    non_empty_any = [
        _span_jaccard(s1, s2)
        for s1, s2 in zip(merged["_spans_a1"], merged["_spans_a2"], strict=True)
        if s1 or s2
    ]
    exact_matches = [
        sorted(s1) == sorted(s2)
        for s1, s2 in zip(merged["_spans_a1"], merged["_spans_a2"], strict=True)
    ]
    results["rationale_spans"] = {
        "mean_char_jaccard_all": round(float(np.mean(jaccards)), 4),
        "mean_char_jaccard_non_empty": round(float(np.mean(non_empty_any)), 4)
        if non_empty_any
        else None,
        "exact_span_match_rate": round(float(np.mean(exact_matches)), 4),
        "n_disagreements": int(len(exact_matches) - sum(exact_matches)),
        "n_any_non_empty_span": len(non_empty_any),
    }

    amb_a1 = merged["interpretation_category_a1"] == "ambiguous"
    amb_a2 = merged["interpretation_category_a2"] == "ambiguous"
    low_a1 = merged["annotator_confidence_a1"] == "low"
    low_a2 = merged["annotator_confidence_a2"] == "low"
    results["ambiguity_and_confidence"] = {
        "ambiguous_a1": int(amb_a1.sum()),
        "ambiguous_a2": int(amb_a2.sum()),
        "ambiguous_either": int((amb_a1 | amb_a2).sum()),
        "ambiguous_both": int((amb_a1 & amb_a2).sum()),
        "low_confidence_a1": int(low_a1.sum()),
        "low_confidence_a2": int(low_a2.sum()),
        "low_confidence_either": int((low_a1 | low_a2).sum()),
        "low_confidence_both": int((low_a1 & low_a2).sum()),
        "ambiguous_or_low_confidence_either": int((amb_a1 | amb_a2 | low_a1 | low_a2).sum()),
        "ambiguous_or_low_confidence_both": int(((amb_a1 | low_a1) & (amb_a2 | low_a2)).sum()),
    }
    return results


def export_disagreements(merged: pd.DataFrame, out_path: Path) -> int:
    """Export union of disagreements across all 14 fields with full A1/A2 and adjudicated columns."""
    diff_lists = [_row_disagreed_fields(row) for _, row in merged.iterrows()]
    merged_copy = merged.copy()
    merged_copy["disagreed_fields"] = [", ".join(d) for d in diff_lists]
    disagreed = (
        merged_copy[merged_copy["disagreed_fields"] != ""]
        .sort_values(REQUIRED_ID_COL, kind="mergesort")
        .copy()
    )

    pair_cols: list[str] = []
    for fld in ALL_ANNOTATION_FIELDS:
        pair_cols.extend([f"{fld}_a1", f"{fld}_a2"])
    pair_cols.extend(["notes_a1", "notes_a2"])

    export_cols = [REQUIRED_ID_COL, "text_a1", "disagreed_fields", *pair_cols]
    adj_df = disagreed[export_cols].rename(columns={"text_a1": TEXT_COL}).reset_index(drop=True)
    for fld in ALL_ANNOTATION_FIELDS:
        adj_df[f"adjudicated_{fld}"] = ""
    adj_df["adjudicator_notes"] = ""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    adj_df.to_csv(out_path, index=False)
    return len(adj_df)


def assemble_human_gold(
    a1_path: Path,
    a2_path: Path,
    adjudication_path: Path,
    out_path: Path,
) -> pd.DataFrame:
    """Assemble deterministic final human gold CSV from completed annotators and completed adjudication."""
    resolved_out = out_path.resolve()
    for label, protected in [
        ("annotator_1 input", a1_path),
        ("annotator_2 input", a2_path),
        ("adjudication worksheet input", adjudication_path),
    ]:
        if resolved_out == protected.resolve():
            raise ValueError(
                f"Refusing to assemble gold output to {out_path}: it would overwrite {label} ({protected})."
            )

    merged = load_and_validate_pair(a1_path, a2_path).sort_values(
        REQUIRED_ID_COL, kind="mergesort"
    ).reset_index(drop=True)
    adj = pd.read_csv(adjudication_path, dtype=str, keep_default_na=False)

    expected_adj_cols = [
        REQUIRED_ID_COL,
        TEXT_COL,
        *[f"adjudicated_{fld}" for fld in ALL_ANNOTATION_FIELDS],
    ]
    missing_adj_cols = [c for c in expected_adj_cols if c not in adj.columns]
    if missing_adj_cols:
        raise ValueError(f"Adjudication worksheet missing required columns: {missing_adj_cols}")
    if adj[REQUIRED_ID_COL].duplicated().any():
        raise ValueError("Adjudication worksheet contains duplicate record_id values.")
    if "adjudicator_notes" not in adj.columns:
        adj["adjudicator_notes"] = ""

    merged_ids = set(merged[REQUIRED_ID_COL])
    adj_ids = set(adj[REQUIRED_ID_COL])
    unknown_ids = adj_ids - merged_ids
    if unknown_ids:
        raise ValueError(
            f"Adjudication worksheet contains unknown record_id values: {sorted(unknown_ids)[:5]}"
        )

    # Verify exact text match for all rows in adjudication worksheet
    text_check = merged[[REQUIRED_ID_COL, "text_a1"]].merge(
        adj[[REQUIRED_ID_COL, TEXT_COL]], on=REQUIRED_ID_COL
    )
    if not (text_check["text_a1"] == text_check[TEXT_COL]).all():
        raise ValueError("Text mismatch between completed annotator CSV and adjudication worksheet.")

    adj_by_id = adj.set_index(REQUIRED_ID_COL)
    assembled_rows: list[dict[str, Any]] = []

    for _, row in merged.iterrows():
        rid = str(row[REQUIRED_ID_COL])
        txt = str(row["text_a1"])
        row_diffs = _row_disagreed_fields(row)
        has_disagreement = len(row_diffs) > 0

        if has_disagreement and rid not in adj_by_id.index:
            raise ValueError(
                f"Unresolved disagreement for [{rid}]: record missing from adjudication worksheet "
                f"(disagreed fields: {row_diffs})."
            )

        adj_row = adj_by_id.loc[rid] if rid in adj_by_id.index else None
        out_row: dict[str, Any] = {
            REQUIRED_ID_COL: rid,
            TEXT_COL: txt,
        }

        for fld in ALL_ANNOTATION_FIELDS:
            agreed = fld not in row_diffs
            adj_raw = str(adj_row[f"adjudicated_{fld}"]).strip() if adj_row is not None else ""
            if not agreed:
                if adj_raw == "":
                    raise ValueError(
                        f"Unresolved disagreement for [{rid}] in field {fld!r}: "
                        f"adjudicated_{fld} must be non-empty."
                    )
                final_val = _parse_and_validate_field(fld, adj_raw, text_len=len(txt))
            elif adj_raw != "":
                final_val = _parse_and_validate_field(fld, adj_raw, text_len=len(txt))
            else:
                final_val = _parse_and_validate_field(
                    fld, row[f"{fld}_a1"], text_len=len(txt)
                )
            out_row[fld] = final_val

        validate_record_consistency(
            record_id=rid,
            label_binary=int(out_row["label_binary"]),
            targeted_hostility=str(out_row["targeted_hostility"]),
            target_type=str(out_row["target_type"]),
            interpretation_category=str(out_row["interpretation_category"]),
            annotator_tag="_adjudicated",
        )

        out_row["was_adjudicated"] = has_disagreement
        out_row["disagreed_fields"] = ", ".join(row_diffs)
        out_row["adjudicator_notes"] = (
            str(adj_row["adjudicator_notes"]) if adj_row is not None else ""
        )
        for fld in ALL_ANNOTATION_FIELDS:
            out_row[f"{fld}_a1"] = row[f"{fld}_a1"]
            out_row[f"{fld}_a2"] = row[f"{fld}_a2"]
        out_row["notes_a1"] = row["notes_a1"]
        out_row["notes_a2"] = row["notes_a2"]
        assembled_rows.append(out_row)

    gold_df = pd.DataFrame(assembled_rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gold_df.to_csv(out_path, index=False)
    return gold_df


def _score_subset(gold: pd.DataFrame, model_specs: dict[str, tuple[Path, str]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mname, (pred_path, pred_col) in model_specs.items():
        if not pred_path.exists():
            continue
        preds = pd.read_csv(pred_path)
        joined = gold[["record_id", "y_true"]].merge(preds[["record_id", pred_col]], on="record_id")
        if len(joined) != len(gold):
            raise ValueError(f"Record mismatch joining {pred_path}")
        y_t = joined["y_true"]
        y_p = joined[pred_col]
        out[mname] = {
            "accuracy": round(float(accuracy_score(y_t, y_p)), 4),
            "macro_f1": round(float(f1_score(y_t, y_p, average="macro")), 4),
            "precision_toxic": round(
                float(precision_score(y_t, y_p, pos_label=1, zero_division=0)), 4
            ),
            "recall_toxic": round(
                float(recall_score(y_t, y_p, pos_label=1, zero_division=0)), 4
            ),
        }
    return out


def evaluate_against_frozen_models(adjudicated_path: Path) -> dict[str, Any]:
    """Compare assembled or adjudicated human gold labels against frozen models."""
    gold = pd.read_csv(adjudicated_path, dtype=str, keep_default_na=False)
    label_col = (
        "label_binary"
        if "label_binary" in gold.columns
        else "adjudicated_label_binary"
    )
    if label_col not in gold.columns or REQUIRED_ID_COL not in gold.columns:
        raise ValueError(
            "Adjudicated CSV must include record_id and label_binary (or adjudicated_label_binary)."
        )
    gold["y_true"] = gold[label_col].map(_parse_bool_or_int)

    model_specs = {
        "tfidf_combined": (Path("reports/tier2/tfidf_tier2_predictions.csv"), "tfidf_pred"),
        "berturk_cased": (Path("reports/tier2/berturk_tier2_predictions.csv"), "berturk_pred"),
        "berturk_uncased": (Path("reports/ablations/berturk_uncased_tier2_predictions.csv"), "pred"),
        "distilberturk_cased": (
            Path("reports/ablations/distilberturk_cased_tier2_predictions.csv"),
            "pred",
        ),
    }

    amb_mask = pd.Series(False, index=gold.index)
    for cat_col in ("interpretation_category", "adjudicated_interpretation_category"):
        if cat_col in gold.columns:
            amb_mask |= gold[cat_col].astype(str).str.strip().str.lower() == "ambiguous"
    for conf_col in (
        "annotator_confidence",
        "adjudicated_annotator_confidence",
        "adjudicated_confidence",
    ):
        if conf_col in gold.columns:
            amb_mask |= gold[conf_col].astype(str).str.strip().str.lower() == "low"

    retained = gold[~amb_mask].copy()
    return {
        "n_adjudicated": len(gold),
        "all_adjudicated": _score_subset(gold, model_specs),
        "sensitivity_excluding_ambiguous_or_low_confidence": {
            "n_excluded": int(amb_mask.sum()),
            "n_retained": len(retained),
            "models": _score_subset(retained, model_specs) if len(retained) > 0 else {},
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compute Tier 2 human annotation agreement, export adjudication, or assemble human gold."
    )
    parser.add_argument("--a1", type=Path, required=True, help="Completed Annotator 1 CSV")
    parser.add_argument("--a2", type=Path, required=True, help="Completed Annotator 2 CSV")
    parser.add_argument(
        "--out-dir", type=Path, default=Path("data/annotation_review/adjudication_v2")
    )
    parser.add_argument(
        "--assemble-from",
        type=Path,
        default=None,
        help="Completed adjudication worksheet CSV to assemble into final human gold (assembly mode).",
    )
    parser.add_argument(
        "--gold-out",
        type=Path,
        default=None,
        help="Output path for assembled human gold CSV (default: <out-dir>/tier2_human_adjudicated.csv).",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional explicit path for writing agreement_summary.json.",
    )
    parser.add_argument(
        "--adjudicated-csv",
        type=Path,
        default=None,
        help="Optional completed adjudicated CSV to score frozen models.",
    )
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged = load_and_validate_pair(args.a1, args.a2)
    summary = compute_agreement_summary(merged)
    worksheet_target = (args.out_dir / "adjudication_worksheet.csv").resolve()

    if args.assemble_from is not None:
        assemble_source = args.assemble_from.resolve()
        gold_out = args.gold_out or (args.out_dir / "tier2_human_adjudicated.csv")
        gold_target = gold_out.resolve()

        # Defensive path-collision validation: never overwrite assembly input or any protected input.
        if gold_target in {
            assemble_source,
            worksheet_target,
            args.a1.resolve(),
            args.a2.resolve(),
        }:
            raise ValueError(
                f"Refusing to write assembled gold to {gold_out}: path collides with protected input/worksheet."
            )

        if args.summary_out is not None:
            summary_target = args.summary_out.resolve()
            existing_summary = (args.out_dir / "agreement_summary.json").resolve()
            if summary_target in {
                assemble_source,
                worksheet_target,
                args.a1.resolve(),
                args.a2.resolve(),
                gold_target,
            } or (summary_target == existing_summary and summary_target.exists()):
                raise ValueError(
                    f"Refusing to write agreement summary to {args.summary_out}: path collides with protected artifact."
                )

        # Assembly mode never calls export_disagreements() (even when assemble_source == worksheet_target).
        gold_df = assemble_human_gold(args.a1, args.a2, args.assemble_from, gold_out)
        summary["mode"] = "assembly"
        summary["assembled_gold_rows"] = len(gold_df)
        summary["assembled_gold_path"] = str(gold_out)

        if args.summary_out is not None:
            args.summary_out.parent.mkdir(parents=True, exist_ok=True)
            args.summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        summary["mode"] = "evaluation_export"
        n_disagreed = export_disagreements(merged, args.out_dir / "adjudication_worksheet.csv")
        summary["n_adjudication_rows"] = n_disagreed
        summary_path = args.summary_out or (args.out_dir / "agreement_summary.json")
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.adjudicated_csv is not None:
        model_eval = evaluate_against_frozen_models(args.adjudicated_csv)
        eval_out = args.out_dir / "human_gold_model_eval.json"
        if args.assemble_from is not None and eval_out.resolve() == args.assemble_from.resolve():
            raise ValueError("Model eval output path collides with assembly input worksheet.")
        eval_out.write_text(json.dumps(model_eval, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
