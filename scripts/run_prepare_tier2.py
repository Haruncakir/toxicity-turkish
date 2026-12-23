#!/usr/bin/env python3
"""CLI runner for Phase 4 & 5: Parse shap.numbers, audit Tier 2 benchmark, and lock with SHA-256."""

from __future__ import annotations

import json
import logging
import sys

from toxicity_detection.config import (
    TIER2_CHECKSUM_PATH,
    TIER2_DIR,
    TIER2_LOCKED_PARQUET_PATH,
    TIER2_MEMBERSHIP_PATH,
    TIER2_NUMBERS_PATH,
    TIER2_REPORTS_DIR,
)
from toxicity_detection.data.tier2 import (
    lock_tier2_benchmark,
    parse_shap_numbers,
    verify_tier2_lockfiles,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("prepare_tier2")


def main() -> int:
    """Ingest shap.numbers, write Tier 2 audit reports, and cryptographically lock the dataset."""
    logger.info("=== Phase 4 & 5 — Tier 2 Diagnostic Benchmark Preparation & Locking ===")
    df = parse_shap_numbers(TIER2_NUMBERS_PATH)
    logger.info("Parsed %d records from %s", len(df), TIER2_NUMBERS_PATH)

    manifest = lock_tier2_benchmark(
        df=df,
        out_dir=TIER2_DIR,
        source_numbers_path=TIER2_NUMBERS_PATH,
    )

    TIER2_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    audit_json_path = TIER2_REPORTS_DIR / "tier2_data_audit.json"
    with open(audit_json_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Verify round-trip lockfile integrity
    verified_df = verify_tier2_lockfiles(
        TIER2_LOCKED_PARQUET_PATH,
        TIER2_CHECKSUM_PATH,
        TIER2_MEMBERSHIP_PATH,
    )
    assert len(verified_df) == len(df)

    sc = manifest["slice_counts"]
    ag = manifest["agreement"]["label_binary"]
    logger.info(
        "Tier 2 Locked: Total=%d | Consensus=%d (Toxic=%d, Clean=%d) | Ambiguous=%d",
        sc["total_records"],
        sc["unanimous_consensus"],
        sc["consensus_toxic"],
        sc["consensus_clean"],
        sc["ambiguous_binary_disagreement"],
    )
    logger.info(
        "Subgroups: Implicit=%d | Sarcasm=%d | Explicit=%d | HardNeg=%d | EasyClean=%d",
        sc["implicit_toxic"],
        sc["sarcasm_toxic"],
        sc["explicit_toxic"],
        sc["hard_negative_clean"],
        sc["easy_clean"],
    )
    logger.info(
        "Binary Agreement: %.2f%% | Cohen's kappa=%.4f",
        ag["percent_agreement"] * 100.0,
        ag["cohen_kappa"],
    )
    logger.info(
        "SHA-256 Lockfiles verified: Physical=%s | Semantic=%s",
        manifest["checksums"]["tier2_locked_parquet_sha256"][:16],
        manifest["checksums"]["tier2_membership_sha256"][:16],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
