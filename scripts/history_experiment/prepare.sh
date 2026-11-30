#!/bin/bash
# One-time prep on the login node (no GPU needed): download the play checkpoint and build
# the padded starting checkpoints used by every variant.
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$REPO"

mkdir -p "$CKPT_DIR" "$RUN_DIR" "$LOG_DIR" "$EVAL_DIR" "$OMNI_KIT_CACHE_PATH"

[ -f pretrained_policy/model.pth ] || "$PY" download_checkpoints.py --what play
# Released finetuned policies, as a reference point for eval.
[ -d pretrained_assembly ] || "$PY" download_checkpoints.py --what assembly

# hist0 = same play weights with per-env runtime buffers stripped, so baseline and history
# variants start from an identical state. submit_all.sh builds any other hist<K> on demand.
for v in baseline hist12; do ensure_variant_ckpt "$v"; done

echo "prepared checkpoints in $CKPT_DIR"
