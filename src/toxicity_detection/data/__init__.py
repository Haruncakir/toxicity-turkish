"""Data processing, canonicalization, deduplication, and partitioning module."""

from __future__ import annotations

from toxicity_detection.data.canonicalize import canonicalize_text, compute_record_id
from toxicity_detection.data.deduplicate import deduplicate_and_merge
from toxicity_detection.data.filter import (
    filter_scam_records,
    map_and_validate_binary_labels,
    read_xlsx_pure_python,
)
from toxicity_detection.data.partition import (
    compute_file_sha256,
    compute_membership_hash,
    stratified_partition,
)
from toxicity_detection.data.quarantine import (
    identify_quarantine_rows,
    save_quarantine_records,
)
from toxicity_detection.data.tier2 import (
    audit_tier2_annotations,
    compute_cohen_kappa,
    compute_tier2_membership_hash,
    lock_tier2_benchmark,
    normalize_tier2_dataframe,
    parse_shap_numbers,
    verify_tier2_lockfiles,
)

__all__ = [
    "audit_tier2_annotations",
    "canonicalize_text",
    "compute_cohen_kappa",
    "compute_file_sha256",
    "compute_membership_hash",
    "compute_record_id",
    "compute_tier2_membership_hash",
    "deduplicate_and_merge",
    "filter_scam_records",
    "identify_quarantine_rows",
    "lock_tier2_benchmark",
    "map_and_validate_binary_labels",
    "normalize_tier2_dataframe",
    "parse_shap_numbers",
    "read_xlsx_pure_python",
    "save_quarantine_records",
    "stratified_partition",
    "verify_tier2_lockfiles",
]
