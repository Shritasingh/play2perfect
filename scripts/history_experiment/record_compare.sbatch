#!/bin/bash
# Record two policies on the same N initial scenes under one condition, then pick episodes
# where A fails and B succeeds, and write Blender render dirs for them.
#
#   sbatch --export=ALL,TAG=obsdelay10 scripts/history_experiment/record_compare.sbatch
# Defaults: A = released, B = hist12_long, condition = training DR + obs delay 10.
#SBATCH --job-name=p2p-record
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=01:30:00
set -euo pipefail
source "${REPO:-/home/pdjadhav/16831/play2perfect}/scripts/history_experiment/common.sh"
cd "$REPO"

TAG=${TAG:-obsdelay10}
COND=${COND:-"env.domain_randomization.obs_delay_max=10"}
A_NAME=${A_NAME:-released}
A_CKPT=${A_CKPT:-$REPO/pretrained_assembly/tight_insertion/model.pth}
A_VARIANT=${A_VARIANT:-baseline}
B_NAME=${B_NAME:-hist12}
B_CKPT=${B_CKPT:-$RUN_DIR/0_hist12_tight_insertion_s42_long/0_hist12_tight_insertion_s42_long/last/model.pth}
B_VARIANT=${B_VARIANT:-hist12}
NENV=${NENV:-64}
SEED=${SEED:-0}
OUT=$EXP_ROOT/renders/$TAG
mkdir -p "$OUT"

rec() {  # name ckpt variant
  local ovr=()
  for o in $COND $(variant_overrides "$3"); do case "$o" in env.*) ovr+=(--override "$o");; esac; done
  [ -f "$OUT/rollouts_$1.npz" ] && { echo "have $OUT/rollouts_$1.npz"; return; }
  "$PY" scripts/history_experiment/record_rollouts.py --checkpoint "$2" --out "$OUT/rollouts_$1.npz" \
    --num-envs "$NENV" --seed "$SEED" --keep-dr "${ovr[@]}"
}
rec "$A_NAME" "$A_CKPT" "$A_VARIANT"
rec "$B_NAME" "$B_CKPT" "$B_VARIANT"

"$PY" scripts/history_experiment/make_render_dirs.py \
  --a "$OUT/rollouts_$A_NAME.npz" --a-name "$A_NAME" --a-ckpt "$A_CKPT" \
  --b "$OUT/rollouts_$B_NAME.npz" --b-name "$B_NAME" --b-ckpt "$B_CKPT" \
  --out "$OUT" --count "${COUNT:-3}"
