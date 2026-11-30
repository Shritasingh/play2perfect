#!/bin/bash
# Robustness sweep: evaluate one policy under perturbations harsher than training DR.
# Each condition changes one DR knob from its training value (training DR stays on otherwise).
#
#   sbatch --export=ALL,VARIANT=hist12,PROBLEM=tight_insertion,SEED=42 \
#     scripts/history_experiment/perturb_eval.sbatch
# Released policy: VARIANT=baseline SEED=released CKPT=pretrained_assembly/<problem>/model.pth
# SWEEP=noise (sensor delays/noise/pushes, default) | task (hole yaw, table height, arm pose).
# BASE_DR=on|off; CONDS="train objdelay20" limits the sweep to some conditions.
#SBATCH --job-name=p2p-perturb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=03:00:00
set -euo pipefail
source "${REPO:-/home/pdjadhav/16831/play2perfect}/scripts/history_experiment/common.sh"
cd "$REPO"

: "${VARIANT:?set VARIANT}" "${PROBLEM:?set PROBLEM}"
SEED=${SEED:-42}
AGENT=${AGENT:-rl_games_sapg_cfg_entry_point}
NAME="0_${VARIANT}_${PROBLEM}_s${SEED}${RUN_TAG:+_$RUN_TAG}"   # RUN_TAG: separate run dir, e.g. "long"
if [ -z "${CKPT:-}" ]; then
  CKPT="$RUN_DIR/$NAME/$NAME/last/model.pth"
fi
[ -f "$CKPT" ] || { echo "no checkpoint $CKPT"; exit 1; }
ENV_OVR=$(variant_env_overrides "$VARIANT")
OUT="$EVAL_DIR/perturb"; mkdir -p "$OUT"

D=env.domain_randomization
# Training values: object_state_delay_max 10, xyz noise 0.01 m, rot noise 5 deg, obs_delay_max 3,
# action_delay_max 3, force_scale 20, torque_scale 2.
declare -A COND=(
  [train]=""
  [objdelay15]="$D.object_state_delay_max=15"
  [objdelay20]="$D.object_state_delay_max=20"
  [objnoise2x]="$D.object_state_xyz_noise_std=0.02 $D.object_state_rotation_noise_degrees=10.0"
  [objnoise3x]="$D.object_state_xyz_noise_std=0.03 $D.object_state_rotation_noise_degrees=15.0"
  [obsdelay6]="$D.obs_delay_max=6"
  [obsdelay10]="$D.obs_delay_max=10"
  [actdelay6]="$D.action_delay_max=6"
  [push2x]="$D.force_scale=40.0 $D.torque_scale=4.0"
  [push3x]="$D.force_scale=60.0 $D.torque_scale=6.0"
  [combined]="$D.object_state_delay_max=15 $D.object_state_xyz_noise_std=0.02 $D.object_state_rotation_noise_degrees=10.0 $D.obs_delay_max=6 $D.action_delay_max=6"
)
# Task-randomization sweep (SWEEP=task): widen the task beyond the pretraining range.
# Pretraining/finetuning values: hole yaw 0, table height +-1 cm, arm reset interval 0.1
# (joint = lerp(default, uniform-in-limits, interval)).
P=env.precise_assembly; R=env.reset
COND+=(
  [nominal]=""
  [yaw30]="$P.hole_yaw_range_deg=30.0"
  [yaw60]="$P.hole_yaw_range_deg=60.0"
  [table4]="$R.table_reset_z_range=0.04"
  [table8]="$R.table_reset_z_range=0.08"
  [arm0.2]="$R.reset_dof_pos_random_interval_arm=0.2"
  [arm0.3]="$R.reset_dof_pos_random_interval_arm=0.3"
  [taskall]="$P.hole_yaw_range_deg=60.0 $R.table_reset_z_range=0.08 $R.reset_dof_pos_random_interval_arm=0.3"
)
case "${SWEEP:-noise}" in
  noise) ORDER="train objdelay15 objdelay20 objnoise2x objnoise3x obsdelay6 obsdelay10 actdelay6 push2x push3x combined" ;;
  task)  ORDER="nominal yaw30 yaw60 table4 table8 arm0.2 arm0.3 taskall" ;;
  *) echo "SWEEP must be noise|task"; exit 1 ;;
esac
# BASE_DR=on keeps training sensor DR (delays/noise); off = released eval protocol. The task
# sweep's own overrides are applied after the DR-off defaults, so they win.
BASE_DR=${BASE_DR:-on}
DR_FLAG=(); SUFFIX=""
if [ "$BASE_DR" = on ]; then DR_FLAG=(--keep-dr); else SUFFIX="_droff"; fi

echo "perturb-eval $NAME ckpt=$CKPT env_overrides=[$ENV_OVR]"
for c in ${CONDS:-$ORDER}; do
  [ -f "$OUT/${NAME}_${c}${SUFFIX}.json" ] && { echo "skip $c$SUFFIX (done)"; continue; }
  ARGS=()
  for o in ${COND[$c]}; do ARGS+=(--override "$o"); done
  echo "=== condition $c: ${COND[$c]:-training DR}"
  # shellcheck disable=SC2086
  "$PY" evaluation/eval_offline.py \
    --problem "$PROBLEM" --checkpoint-path "$CKPT" --agent "$AGENT" \
    --num-envs "${EVAL_ENVS:-1024}" "${DR_FLAG[@]}" $ENV_OVR "${ARGS[@]}" \
    --results-json "$OUT/${NAME}_${c}${SUFFIX}.json" || echo "condition $c FAILED"
done
