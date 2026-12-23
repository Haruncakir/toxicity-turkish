#!/usr/bin/env bash
# ==============================================================================
# Team 07 - TOXICITY | Zero-AI One-Command GPU Handoff Runner (RTX 4070)
# ==============================================================================
# Usage:
#   bash scripts/run_gpu_handoff.sh                  # Full run (Tier 2 + XAI + Ablations + Package)
#   bash scripts/run_gpu_handoff.sh --only-tier2-xai # Priority fast run (~12 min): Tier 2 + XAI only
#   bash scripts/run_gpu_handoff.sh --only-ablations # Run architecture ablations only (~35-40 min)
# ==============================================================================

set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

mkdir -p logs
LOG_FILE="logs/gpu_handoff_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

MODE="all"
for arg in "$@"; do
  case "$arg" in
    --only-tier2-xai) MODE="tier2_xai" ;;
    --only-ablations) MODE="ablations" ;;
    *) echo "[ERROR] Unknown argument: $arg"; exit 1 ;;
  esac
done

echo "========================================================================"
echo " Team 07 - TOXICITY | GPU Handoff Pipeline (Mode: $MODE)"
echo " Start time: $(date -Iseconds)"
echo " Log file:   $LOG_FILE"
echo "========================================================================"

# 0. Verify uv and GPU environment
if ! command -v uv >/dev/null 2>&1; then
  echo "[ERROR] 'uv' not found in PATH. Install with: curl -LsSf https://astral.sh/uv/install.sh | sh"
  exit 1
fi

echo "[Step 0] Syncing pinned CUDA environment via uv..."
uv sync --all-groups

echo "[Step 0] Verifying CUDA GPU availability..."
uv run python -c "
import torch
print('PyTorch:', torch.__version__)
print('CUDA available:', torch.cuda.is_available())
assert torch.cuda.is_available(), 'CUDA GPU is required for GPU handoff!'
print('GPU:', torch.cuda.get_device_name(0))
print('VRAM (GB):', round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))
"

# 1. Verify Tier 1 processed data & baseline (skip if already present)
if [ ! -f "data/processed/test.parquet" ] || [ ! -f "data/processed/train.parquet" ]; then
  echo "[Step 1] Processed Tier 1 parquet files missing; ensuring raw data & running run_prepare_data.py..."
  uv run python scripts/download_raw_data.py
  uv run python scripts/run_prepare_data.py
else
  echo "[Step 1] Found existing Tier 1 parquet splits in data/processed/."
fi

if [ ! -f "models/baselines/selected_baseline/pipeline.joblib" ] && [ ! -f "reports/tier2/tfidf_tier2_predictions.csv" ]; then
  echo "[Step 1b] Training TF-IDF baseline..."
  uv run python scripts/run_tfidf_baseline.py
fi

# 2. Verify main BERTurk cased checkpoint (skip retraining if already present!)
if [ ! -f "models/berturk/selected_model/model.safetensors" ]; then
  echo "[Step 2] models/berturk/selected_model/model.safetensors NOT found -> running scripts/run_berturk.py (~25 min)..."
  uv run python scripts/run_berturk.py
else
  echo "[Step 2] Found existing trained BERTurk checkpoint (models/berturk/selected_model/model.safetensors). Skipping retraining!"
fi

# 3. Verify Tier 2 locked dataset exists
if [ ! -f "data/tier2/tier2_locked.parquet" ]; then
  echo "[ERROR] Missing data/tier2/tier2_locked.parquet! Copy the data/tier2/ folder from Burak before running."
  exit 1
fi

# 4. Run Tier 2 BERTurk evaluation + XAI (Partition SHAP + IG + Input x Grad + Faithfulness)
if [ "$MODE" = "all" ] || [ "$MODE" = "tier2_xai" ]; then
  echo ""
  echo "========================================================================"
  echo " [Step 3] Running Tier 2 BERTurk Evaluation & Paired Bootstrap (~10s)"
  echo "========================================================================"
  uv run python scripts/run_tier2_berturk.py

  echo ""
  echo "========================================================================"
  echo " [Step 4] Running Tier 2 XAI: Partition SHAP + IG + InputxGrad (~10-15m)"
  echo "========================================================================"
  uv run python scripts/run_tier2_xai.py --skip-existing
fi

# 5. Run Graduate Architecture Ablations (Uncased BERTurk + DistilBERTurk Cased)
if [ "$MODE" = "all" ] || [ "$MODE" = "ablations" ]; then
  echo ""
  echo "========================================================================"
  echo " [Step 5] Running Architecture Ablations (Uncased & DistilBERTurk, ~35-40m)"
  echo "========================================================================"
  uv run python scripts/run_ablations.py --skip-existing
fi

# 6. Package lightweight results archive (~15-30 MB, excludes large .safetensors)
echo ""
echo "========================================================================"
echo " [Step 6] Packaging Lightweight Results Archive (gpu_handoff_results.tar.gz)"
echo "========================================================================"
bash scripts/package_gpu_results.sh

echo ""
echo "========================================================================"
echo " GPU HANDOFF COMPLETE! Send 'gpu_handoff_results.tar.gz' back to Burak."
echo " End time: $(date -Iseconds)"
echo "========================================================================"
