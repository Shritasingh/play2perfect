#!/bin/bash
# Record released / bptt32_long / hist12_long on the same 64 scenes for each case, then pick
# one episode per case with the requested fail/succeed pattern (pick_three_way.py).
# Pushes are off in all cases (clean videos); everything else is training DR + the change.
#
#   sbatch --export=ALL,CASES="train yaw30" scripts/history_experiment/record_cases.sbatch
#SBATCH --job-name=p2p-reccases
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
set -euo pipefail
source "${REPO:-/home/pdjadhav/16831/play2perfect}/scripts/history_experiment/common.sh"
cd "$REPO"

D=env.domain_randomization
NOPUSH="$D.force_scale=0.0 $D.torque_scale=0.0"
declare -A COND=(
  [train]=""
  [objpose]="$D.object_state_delay_max=20 $D.object_state_xyz_noise_std=0.03 $D.object_state_rotation_noise_degrees=15.0"
  [actdelay6]="$D.action_delay_max=6"
  [table8]="env.reset.table_reset_z_range=0.08"
  [yaw30]="env.precise_assembly.hole_yaw_range_deg=30.0"
  [yaw60]="env.precise_assembly.hole_yaw_range_deg=60.0"
  [arm03]="env.reset.reset_dof_pos_random_interval_arm=0.3"
)
# Pattern per case, in policy order released bptt32 hist12 (S = succeeds, F = fails).
declare -A PATTERN=([train]=SSS [objpose]=SSS [actdelay6]=FSS [table8]=FSS [yaw30]=SFF [yaw60]=SFF [arm03]=SSS)
declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$RUN_DIR/0_bptt32_tight_insertion_s42_long/0_bptt32_tight_insertion_s42_long/last/model.pth
  [hist12]=$RUN_DIR/0_hist12_tight_insertion_s42_long/0_hist12_tight_insertion_s42_long/last/model.pth
)
declare -A VAR=([released]=baseline [bptt32]=bptt32 [hist12]=hist12)

for c in ${CASES:-train objpose actdelay6 table8 yaw30 yaw60 arm03}; do
  OUT=$EXP_ROOT/renders/cases/$c; mkdir -p "$OUT"
  for p in released bptt32 hist12; do
    [ -f "$OUT/rollouts_$p.npz" ] && { echo "have $OUT/rollouts_$p.npz"; continue; }
    ovr=()
    for o in ${COND[$c]} $NOPUSH $(variant_overrides "${VAR[$p]}"); do
      case "$o" in env.*) ovr+=(--override "$o");; esac
    done
    "$PY" scripts/history_experiment/record_rollouts.py --checkpoint "${CKPT[$p]}" \
      --out "$OUT/rollouts_$p.npz" --num-envs "${NENV:-64}" --seed "${SEED:-0}" --keep-dr "${ovr[@]}" \
      2>&1 | grep -E "^RECORDED|Traceback|Error:" | grep -v gpu.foundation || true
  done
  echo "=== $c (pattern ${PATTERN[$c]}) ==="
  "$PY" scripts/history_experiment/pick_three_way.py --pattern "${PATTERN[$c]}" --count 1 \
    --rec released="$OUT/rollouts_released.npz" --rec bptt32="$OUT/rollouts_bptt32.npz" \
    --rec hist12="$OUT/rollouts_hist12.npz" --out "$OUT" || echo "pick failed for $c"
done
