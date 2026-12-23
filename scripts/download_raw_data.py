#!/usr/bin/env python3
"""Download and cryptographically verify raw Tier 1 datasets.

Downloads:
1. Overfit-GM/turkish-toxic-language from Hugging Face Hub
2. smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi from Kaggle via kagglehub

Verifies exact SHA-256 checksums against pinned constants in config.py.
"""

from __future__ import annotations

import logging
import shutil
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from toxicity_detection.config import (
    KAGGLE_TWEETS_EXPECTED_SHA256,
    KAGGLE_TWEETS_RAW_PATH,
    OVERFIT_GM_EXPECTED_SHA256,
    OVERFIT_GM_RAW_PATH,
)
from toxicity_detection.data import compute_file_sha256

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("download_raw_data")


def ensure_overfit_gm() -> bool:
    """Download and verify Overfit-GM/turkish-toxic-language CSV."""
    OVERFIT_GM_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if OVERFIT_GM_RAW_PATH.exists():
        sha = compute_file_sha256(OVERFIT_GM_RAW_PATH)
        if sha == OVERFIT_GM_EXPECTED_SHA256:
            logger.info("Overfit-GM already present and verified: %s", sha)
            return True
        logger.warning("Overfit-GM checksum mismatch (%s); re-downloading...", sha)

    logger.info("Downloading Overfit-GM/turkish-toxic-language from Hugging Face Hub...")
    downloaded_csv = hf_hub_download(
        repo_id="Overfit-GM/turkish-toxic-language",
        filename="turkish_toxic_language.csv",
        repo_type="dataset",
    )
    shutil.copy2(downloaded_csv, OVERFIT_GM_RAW_PATH)

    try:
        readme_file = hf_hub_download(
            repo_id="Overfit-GM/turkish-toxic-language",
            filename="README.md",
            repo_type="dataset",
        )
        shutil.copy2(readme_file, OVERFIT_GM_RAW_PATH.parent / "README.md")
    except (OSError, RuntimeError, ValueError) as exc:  # pragma: no cover
        logger.warning("Could not download Overfit-GM README.md: %s", exc)

    sha = compute_file_sha256(OVERFIT_GM_RAW_PATH)
    if sha != OVERFIT_GM_EXPECTED_SHA256:
        raise ValueError(
            f"Overfit-GM SHA-256 mismatch! Expected {OVERFIT_GM_EXPECTED_SHA256}, got {sha}"
        )
    logger.info("Overfit-GM downloaded and verified: %s", sha)
    return True


def ensure_kaggle_tweets() -> bool:
    """Download and verify Kaggle 6-Class Labeled Turkish Tweets XLSX."""
    KAGGLE_TWEETS_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if KAGGLE_TWEETS_RAW_PATH.exists():
        sha = compute_file_sha256(KAGGLE_TWEETS_RAW_PATH)
        if sha == KAGGLE_TWEETS_EXPECTED_SHA256:
            logger.info("Kaggle tweets already present and verified: %s", sha)
            return True
        logger.warning("Kaggle tweets checksum mismatch (%s); re-downloading...", sha)

    logger.info("Downloading smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi via kagglehub...")
    import kagglehub

    cache_dir = Path(
        kagglehub.dataset_download(
            "smailsariteke/trke-tweetlerin-6-snfa-gre-etiketlenmesi"
        )
    )
    candidates = list(cache_dir.rglob("Veri_Seti_10000.xlsx"))
    if not candidates:
        raise FileNotFoundError(
            f"Veri_Seti_10000.xlsx not found inside kagglehub cache dir: {cache_dir}"
        )
    shutil.copy2(candidates[0], KAGGLE_TWEETS_RAW_PATH)

    sha = compute_file_sha256(KAGGLE_TWEETS_RAW_PATH)
    if sha != KAGGLE_TWEETS_EXPECTED_SHA256:
        raise ValueError(
            f"Kaggle tweets SHA-256 mismatch! Expected {KAGGLE_TWEETS_EXPECTED_SHA256}, got {sha}"
        )
    logger.info("Kaggle tweets downloaded and verified: %s", sha)
    return True


def main() -> int:
    """Download both raw datasets and verify SHA-256 checksums."""
    logger.info("=== Phase 2 — Raw Tier 1 Dataset Acquisition & SHA-256 Verification ===")
    ensure_overfit_gm()
    ensure_kaggle_tweets()
    logger.info("=== All Raw Tier 1 Datasets Verified Successfully ===")
    return 0


if __name__ == "__main__":
    sys.exit(main())
