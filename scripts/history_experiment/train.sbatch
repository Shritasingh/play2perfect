#!/bin/bash
# Finetune one (variant, problem, seed) on 1 GPU.
#
#   sbatch --export=ALL,VARIANT=hist4,PROBLEM=tight_insertion,SEED=42 \
#     scripts/history_experiment/train.sbatch
#
# Re-submitting the same (variant, problem, seed) resumes from the run's last/model.pth.
# Optional env: AGENT (default SAPG), MAX_FRAMES, NUM_ENVS, EXTRA (more hydra overrides),
# WANDB=1 (needs `wandb login` done once on the login node).
#SBATCH --job-name=p2p-hist
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=23:00:00
#SBATCH --requeue
set -euo pipefail
source "${REPO:-/home/pdjadhav/16831/play2perfect}/scripts/history_experiment/common.sh"
cd "$REPO"

: "${VARIANT:?set VARIANT}" "${PROBLEM:?set PROBLEM}"
SEED=${SEED:-42}
AGENT=${AGENT:-rl_games_sapg_cfg_entry_point}
# Play ckpt has SAPG params for 6 blocks of expl_coef_block_size=4096 -> must be 24576 envs.
NUM_ENVS=${NUM_ENVS:-24576}
MAX_FRAMES=${MAX_FRAMES:-2000000000}   # equal env-step budget across variants (BPTT changes rollout length)
NAME="0_${VARIANT}_${PROBLEM}_s${SEED}${RUN_TAG:+_$RUN_TAG}"   # RUN_TAG: separate run dir, e.g. "long"
OUT="$RUN_DIR/$NAME"
mkdir -p "$OUT"

OVR=$(variant_overrides "$VARIANT")
# First job: start from the (padded) play checkpoint in weights mode, so epoch/frame counters
# start at 0 and MAX_FRAMES is a real finetune budget. Later jobs (requeue, or chained with
# submit_all.sh CHAIN=n) resume this run's own latest checkpoint: optimizer, counters, env state.
LATEST="$OUT/$NAME/last/model.pth"   # rl_games rewrites this every 200 epochs (nn/$NAME.pth = best-reward)
# INIT_CKPT: start a NEW run (its own RUN_TAG dir) from another run's checkpoint, e.g. to extend
# a finished run without touching its files. INIT_MODE=resume keeps optimizer + frame counter.
if [ -f "$LATEST" ]; then
  CKPT=$LATEST; LOAD_MODE=resume
elif [ -n "${INIT_CKPT:-}" ]; then
  [ -f "$INIT_CKPT" ] || { echo "INIT_CKPT $INIT_CKPT not found"; exit 1; }
  # Work from a copy so the source run is only ever read.
  mkdir -p "$OUT/init"; cp -n "$INIT_CKPT" "$OUT/init/model.pth"
  CKPT="$OUT/init/model.pth"; LOAD_MODE=${INIT_MODE:-resume}
else
  CKPT=$(variant_ckpt "$VARIANT"); LOAD_MODE=weights
fi

WANDB_ARGS=()
if [ "${WANDB:-0}" = 1 ]; then
  WANDB_ARGS=(--wandb_activate --wandb_project play2perfect-history --wandb_group "$PROBLEM" --wandb_name "$NAME")
fi

echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "variant=$VARIANT problem=$PROBLEM seed=$SEED ckpt=$CKPT ($LOAD_MODE) overrides=[$OVR]"

# shellcheck disable=SC2086
"$PY" isaacsimenvs/train.py \
  --task Isaacsimenvs-PreciseAssembly-Direct-v0 \
  --agent "$AGENT" \
  --checkpoint "$CKPT" \
  --checkpoint_load_mode "$LOAD_MODE" \
  --headless \
  "${WANDB_ARGS[@]}" \
  env.precise_assembly.problem="$PROBLEM" \
  env.scene.num_envs="$NUM_ENVS" \
  agent.params.seed="$SEED" \
  agent.params.config.name="$NAME" \
  +agent.params.config.max_frames="$MAX_FRAMES" \
  hydra.run.dir="$OUT" \
  $OVR ${EXTRA:-}
