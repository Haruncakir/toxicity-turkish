#!/usr/bin/env bash
# Package ONLY lightweight GPU experiment outputs (JSON/CSV/JSONL/PNG/lockfiles)
# Excludes heavy model weights (.safetensors, .joblib, .parquet) to keep archive ~15-30 MB.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_ARCHIVE="gpu_handoff_results.tar.gz"
MANIFEST_FILE="reports/gpu_handoff_manifest.json"

python3 - <<'PY'
import hashlib, json
from datetime import datetime, timezone
from pathlib import Path

targets = []
for root_rel in ["reports/tier2", "reports/ablations", "reports/berturk", "reports/baseline", "logs"]:
    root = Path(root_rel)
    if root.exists():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                targets.append(p)

for lock_rel in [
    "data/processed/test_checksum.sha256",
    "data/processed/test_membership.sha256",
    "data/tier2/tier2_checksum.sha256",
    "data/tier2/tier2_membership.sha256",
    "models/berturk/selected_model/experiment_config.json",
]:
    p = Path(lock_rel)
    if p.exists():
        targets.append(p)

files_meta = []
for p in targets:
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    files_meta.append({"path": str(p), "size_bytes": p.stat().st_size, "sha256": h})

manifest = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "file_count": len(files_meta),
    "total_bytes": sum(f["size_bytes"] for f in files_meta),
    "files": files_meta,
}
Path("reports").mkdir(parents=True, exist_ok=True)
Path("reports/gpu_handoff_manifest.json").write_text(
    json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
)
print(f"Manifest generated: {len(files_meta)} files ({manifest['total_bytes'] / (1024*1024):.2f} MB uncompressed)")
PY

INCLUDE_PATHS=("$MANIFEST_FILE")
for p in \
  "reports/tier2" \
  "reports/ablations" \
  "reports/berturk" \
  "reports/baseline" \
  "logs" \
  "data/processed/test_checksum.sha256" \
  "data/processed/test_membership.sha256" \
  "data/tier2/tier2_checksum.sha256" \
  "data/tier2/tier2_membership.sha256" \
  "models/berturk/selected_model/experiment_config.json"; do
  if [ -e "$p" ]; then
    INCLUDE_PATHS+=("$p")
  fi
done

tar -czf "$OUT_ARCHIVE" "${INCLUDE_PATHS[@]}"
ls -lh "$OUT_ARCHIVE"
echo "Created $OUT_ARCHIVE successfully."
