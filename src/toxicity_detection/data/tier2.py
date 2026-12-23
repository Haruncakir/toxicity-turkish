"""Tier 2 implicit/sarcasm/hard-negative diagnostic benchmark ingestion, audit, and cryptographic locking."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from toxicity_detection.config import (
    TIER2_CHECKSUM_PATH,
    TIER2_DIR,
    TIER2_LOCKED_CSV_PATH,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MANIFEST_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_NUMBERS_PATH,
    TIER2_RAW_CSV_PATH,
)
from toxicity_detection.data.partition import compute_file_sha256

EXPECTED_TIER2_COLUMNS = [
    "record_id",
    "text",
    "is_ambiguous",
    "binary_disagreement",
    "disagreement_fields",
    "span_disagreement",
    "annotator_01_label_binary",
    "annotator_02_label_binary",
    "annotator_01_interpretation",
    "annotator_02_interpretation",
    "annotator_01_implicit",
    "annotator_02_implicit",
    "annotator_01_sarcasm",
    "annotator_02_sarcasm",
    "annotator_01_hard_negative",
    "annotator_02_hard_negative",
    "annotator_01_profanity",
    "annotator_02_profanity",
    "annotator_01_insult",
    "annotator_02_insult",
    "annotator_01_racist",
    "annotator_02_racist",
    "annotator_01_sexist",
    "annotator_02_sexist",
    "annotator_01_adult_harassment",
    "annotator_02_adult_harassment",
]

ANNOTATION_DIMENSIONS = [
    "label_binary",
    "implicit",
    "sarcasm",
    "hard_negative",
    "profanity",
    "insult",
    "racist",
    "sexist",
    "adult_harassment",
]

BINARY_INT_COLUMNS = [
    "is_ambiguous",
    "binary_disagreement",
    "span_disagreement",
] + [
    f"annotator_0{i}_{dim}"
    for dim in ANNOTATION_DIMENSIONS
    for i in (1, 2)
]


def parse_shap_numbers(numbers_path: str | Path = TIER2_NUMBERS_PATH) -> pd.DataFrame:
    """Parse Apple Numbers file (shap.numbers) into a normalized DataFrame."""
    from numbers_parser import Document

    path = Path(numbers_path)
    if not path.exists():
        raise FileNotFoundError(f"Tier 2 Numbers file not found: {path}")

    doc = Document(str(path))
    if not doc.sheets or not doc.sheets[0].tables:
        raise ValueError(f"No sheets/tables found in {path}")

    table = doc.sheets[0].tables[0]
    headers = [str(table.cell(0, c).value).strip() for c in range(table.num_cols)]
    if headers != EXPECTED_TIER2_COLUMNS:
        raise ValueError(
            f"Unexpected Tier 2 schema! Expected {EXPECTED_TIER2_COLUMNS}, got {headers}"
        )

    rows = []
    for r in range(1, table.num_rows):
        vals = [table.cell(r, c).value for c in range(table.num_cols)]
        if all(v is None or str(v).strip() == "" for v in vals):
            continue
        rows.append(dict(zip(headers, vals, strict=True)))

    df = pd.DataFrame(rows)
    return normalize_tier2_dataframe(df)


def normalize_tier2_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize data types, sort deterministically by record_id, and attach diagnostic slices."""
    missing_cols = [c for c in EXPECTED_TIER2_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required Tier 2 columns: {missing_cols}")

    out = df[EXPECTED_TIER2_COLUMNS].copy()
    out["record_id"] = out["record_id"].astype(str).str.strip()
    out["text"] = out["text"].astype(str).str.strip()

    for str_col in [
        "disagreement_fields",
        "annotator_01_interpretation",
        "annotator_02_interpretation",
    ]:
        out[str_col] = out[str_col].fillna("").astype(str).str.strip()

    for int_col in BINARY_INT_COLUMNS:
        out[int_col] = out[int_col].astype(float).astype(int)

    if out["record_id"].nunique() != len(out):
        raise ValueError("Duplicate record_id values detected in Tier 2 dataset!")
    if (out["text"] == "").any():
        raise ValueError("Empty text rows detected in Tier 2 dataset!")

    # Deterministic consensus & slice columns
    a1 = out["annotator_01_label_binary"]
    a2 = out["annotator_02_label_binary"]
    is_consensus = a1 == a2
    out["is_consensus"] = is_consensus
    out["label_consensus"] = a1.where(is_consensus, -1).astype(int)

    # Diagnostic boolean flags on unanimous consensus items
    agreed_toxic = is_consensus & (out["label_consensus"] == 1)
    agreed_clean = is_consensus & (out["label_consensus"] == 0)

    out["slice_implicit_toxic"] = (
        agreed_toxic
        & (out["annotator_01_implicit"] == 1)
        & (out["annotator_02_implicit"] == 1)
    )
    out["slice_sarcasm_toxic"] = (
        agreed_toxic
        & (out["annotator_01_sarcasm"] == 1)
        & (out["annotator_02_sarcasm"] == 1)
    )
    out["slice_explicit_toxic"] = (
        agreed_toxic
        & (out["annotator_01_implicit"] == 0)
        & (out["annotator_02_implicit"] == 0)
    )
    out["slice_hard_negative"] = (
        agreed_clean
        & (out["annotator_01_hard_negative"] == 1)
        & (out["annotator_02_hard_negative"] == 1)
    )
    out["slice_easy_clean"] = (
        agreed_clean
        & (out["annotator_01_hard_negative"] == 0)
        & (out["annotator_02_hard_negative"] == 0)
    )
    out["slice_ambiguous"] = ~is_consensus

    def _primary_slice(row: pd.Series) -> str:
        if row["slice_ambiguous"]:
            return "ambiguous_disagreement"
        if row["slice_implicit_toxic"]:
            return "implicit_toxic"
        if row["slice_explicit_toxic"]:
            return "explicit_toxic"
        if row["label_consensus"] == 1:
            return "mixed_implicit_toxic"
        if row["slice_hard_negative"]:
            return "hard_negative_clean"
        return "easy_clean"

    out["primary_slice"] = out.apply(_primary_slice, axis=1)
    out["word_count"] = out["text"].str.split().str.len().astype(int)

    # Deterministic ordering invariant to source spreadsheet row order
    return out.sort_values(by="record_id").reset_index(drop=True)


def compute_cohen_kappa(a1: list[int] | pd.Series, a2: list[int] | pd.Series) -> dict[str, Any]:
    """Compute percent agreement and Cohen's kappa for two binary label series."""
    s1 = [int(x) for x in a1]
    s2 = [int(x) for x in a2]
    n = len(s1)
    if n == 0 or len(s2) != n:
        raise ValueError("Invalid label arrays for Cohen's kappa")

    po = sum(x == y for x, y in zip(s1, s2, strict=True)) / n
    p1_a = sum(x == 1 for x in s1) / n
    p1_b = sum(y == 1 for y in s2) / n
    pe = p1_a * p1_b + (1.0 - p1_a) * (1.0 - p1_b)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0

    return {
        "n": n,
        "percent_agreement": round(po, 4),
        "expected_agreement": round(pe, 4),
        "cohen_kappa": round(kappa, 4),
        "both_positive": sum(x == 1 and y == 1 for x, y in zip(s1, s2, strict=True)),
        "either_positive": sum(x == 1 or y == 1 for x, y in zip(s1, s2, strict=True)),
        "a1_positive": sum(x == 1 for x in s1),
        "a2_positive": sum(y == 1 for y in s2),
    }


def audit_tier2_annotations(df: pd.DataFrame) -> dict[str, Any]:
    """Compute comprehensive inter-perspective agreement and slice accounting for Tier 2."""
    agreement = {
        dim: compute_cohen_kappa(
            df[f"annotator_01_{dim}"], df[f"annotator_02_{dim}"]
        )
        for dim in ANNOTATION_DIMENSIONS
    }

    consensus_df = df[df["is_consensus"]]
    slice_counts = {
        "total_records": len(df),
        "unanimous_consensus": len(consensus_df),
        "consensus_toxic": int((consensus_df["label_consensus"] == 1).sum()),
        "consensus_clean": int((consensus_df["label_consensus"] == 0).sum()),
        "ambiguous_binary_disagreement": int(df["slice_ambiguous"].sum()),
        "implicit_toxic": int(df["slice_implicit_toxic"].sum()),
        "sarcasm_toxic": int(df["slice_sarcasm_toxic"].sum()),
        "explicit_toxic": int(df["slice_explicit_toxic"].sum()),
        "mixed_implicit_toxic": int((df["primary_slice"] == "mixed_implicit_toxic").sum()),
        "hard_negative_clean": int(df["slice_hard_negative"].sum()),
        "easy_clean": int(df["slice_easy_clean"].sum()),
        "span_disagreement_flagged": int((df["span_disagreement"] == 1).sum()),
        "contrast_implicit_vs_hard_negative": int(
            (df["slice_implicit_toxic"] | df["slice_hard_negative"]).sum()
        ),
        "contrast_sarcasm_vs_hard_negative": int(
            (df["slice_sarcasm_toxic"] | df["slice_hard_negative"]).sum()
        ),
        "contrast_explicit_vs_easy_clean": int(
            (df["slice_explicit_toxic"] | df["slice_easy_clean"]).sum()
        ),
    }

    word_counts = df["word_count"]
    text_stats = {
        "unique_texts": int(df["text"].nunique()),
        "min_words": int(word_counts.min()),
        "median_words": float(word_counts.median()),
        "mean_words": round(float(word_counts.mean()), 2),
        "max_words": int(word_counts.max()),
    }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "provenance": {
            "source_file": "shap.numbers",
            "construction_type": "llm_drafted_synthetic_diagnostic_stress_test",
            "human_rationale_spans_available": False,
            "disclosure": (
                "The 300 Tier 2 diagnostic items and dual-perspective annotations were "
                "drafted with AI assistance under course time constraints as a controlled "
                "synthetic stress-test for implicit attacks, sarcasm, and hard negatives. "
                "Token-level human rationale span offsets are not included in shap.numbers; "
                "XAI evaluation therefore measures model-intrinsic faithfulness "
                "(Comprehensiveness and Sufficiency) against a random-token baseline and "
                "documents human rationale span overlap as a limitation."
            ),
        },
        "slice_counts": slice_counts,
        "text_stats": text_stats,
        "agreement": agreement,
    }


def compute_tier2_membership_hash(df: pd.DataFrame) -> str:
    """Compute deterministic SHA-256 semantic membership hash over record_id, label_consensus, and text."""
    sorted_df = df[["record_id", "label_consensus", "text"]].sort_values(by="record_id")
    lines = [
        f"{r['record_id']}\t{int(r['label_consensus'])}\t{r['text']}\n"
        for _, r in sorted_df.iterrows()
    ]
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def lock_tier2_benchmark(
    df: pd.DataFrame,
    out_dir: str | Path = TIER2_DIR,
    source_numbers_path: str | Path | None = TIER2_NUMBERS_PATH,
) -> dict[str, Any]:
    """Persist and cryptographically lock the Tier 2 diagnostic benchmark."""
    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    raw_csv_path = target_dir / TIER2_RAW_CSV_PATH.name
    parquet_path = target_dir / TIER2_LOCKED_PARQUET_PATH.name
    csv_path = target_dir / TIER2_LOCKED_CSV_PATH.name
    checksum_path = target_dir / TIER2_CHECKSUM_PATH.name
    membership_path = target_dir / TIER2_MEMBERSHIP_PATH.name
    manifest_path = target_dir / TIER2_MANIFEST_PATH.name

    df[EXPECTED_TIER2_COLUMNS].to_csv(raw_csv_path, index=False, encoding="utf-8")
    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False, encoding="utf-8")

    physical_sha = compute_file_sha256(parquet_path)
    membership_sha = compute_tier2_membership_hash(df)

    checksum_path.write_text(physical_sha + "\n", encoding="utf-8")
    membership_path.write_text(membership_sha + "\n", encoding="utf-8")

    audit = audit_tier2_annotations(df)
    source_sha = (
        compute_file_sha256(source_numbers_path)
        if source_numbers_path is not None and Path(source_numbers_path).exists()
        else None
    )

    manifest = {
        "pipeline_version": "1.0.0",
        "generated_at": audit["generated_at"],
        "provenance": audit["provenance"],
        "source_numbers_sha256": source_sha,
        "slice_counts": audit["slice_counts"],
        "text_stats": audit["text_stats"],
        "agreement": audit["agreement"],
        "checksums": {
            "tier2_locked_parquet_sha256": physical_sha,
            "tier2_membership_sha256": membership_sha,
        },
        "files": {
            "raw_csv": str(raw_csv_path),
            "locked_parquet": str(parquet_path),
            "locked_csv": str(csv_path),
        },
    }

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    return manifest


def verify_tier2_lockfiles(
    parquet_path: str | Path = TIER2_LOCKED_PARQUET_PATH,
    checksum_path: str | Path = TIER2_CHECKSUM_PATH,
    membership_path: str | Path = TIER2_MEMBERSHIP_PATH,
) -> pd.DataFrame:
    """Verify Tier 2 physical and semantic SHA-256 lockfiles and return the locked DataFrame."""
    p_path = Path(parquet_path)
    c_path = Path(checksum_path)
    m_path = Path(membership_path)

    actual_file_sha = compute_file_sha256(p_path)
    recorded_file_sha = c_path.read_text(encoding="utf-8").strip()
    if actual_file_sha != recorded_file_sha:
        raise ValueError(
            f"Tier 2 physical SHA-256 mismatch! Expected {recorded_file_sha}, got {actual_file_sha}"
        )

    df = pd.read_parquet(p_path)
    actual_mem_sha = compute_tier2_membership_hash(df)
    recorded_mem_sha = m_path.read_text(encoding="utf-8").strip()
    if actual_mem_sha != recorded_mem_sha:
        raise ValueError(
            f"Tier 2 semantic membership SHA-256 mismatch! Expected {recorded_mem_sha}, got {actual_mem_sha}"
        )

    return df
