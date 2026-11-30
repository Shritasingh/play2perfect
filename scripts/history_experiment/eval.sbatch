#!/bin/bash
# Headless success-rate eval of one finetuned run, with DR off (released protocol) and on.
#
#   sbatch --export=ALL,VARIANT=hist4,PROBLEM=tight_insertion,SEED=42 \
#     scripts/history_experiment/eval.sbatch
# CKPT=<path> overrides the default (latest .pth in the run's nn/ dir).
#SBATCH --job-name=p2p-hist-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -euo pipefail
source "${REPO:-/home/pdjadhav/16831/play2perfect}/scripts/history_experiment/common.sh"
cd "$REPO"

: "${VARIANT:?set VARIANT}" "${PROBLEM:?set PROBLEM}"
SEED=${SEED:-42}
AGENT=${AGENT:-rl_games_sapg_cfg_entry_point}
NAME="0_${VARIANT}_${PROBLEM}_s${SEED}${RUN_TAG:+_$RUN_TAG}"   # RUN_TAG: separate run dir, e.g. "long"
# Default: the run's final rolling checkpoint (last/model.pth); else newest file in nn/.
# Use CKPT=$RUN_DIR/$NAME/$NAME/nn/$NAME.pth to evaluate the best-training-reward one instead.
if [ -z "${CKPT:-}" ]; then
  CKPT="$RUN_DIR/$NAME/$NAME/last/model.pth"
  [ -f "$CKPT" ] || CKPT=$(ls -t "$RUN_DIR/$NAME/$NAME"/nn/*.pth 2>/dev/null | head -1 || true)
fi
[ -f "$CKPT" ] || { echo "no checkpoint for $NAME under $RUN_DIR/$NAME/$NAME"; exit 1; }
ENV_OVR=$(variant_env_overrides "$VARIANT")
echo "eval $NAME ckpt=$CKPT env_overrides=[$ENV_OVR]"

for DR in off on; do
  DR_FLAG=(); [ "$DR" = on ] && DR_FLAG=(--keep-dr)
  # shellcheck disable=SC2086
  "$PY" evaluation/eval_offline.py \
    --problem "$PROBLEM" --checkpoint-path "$CKPT" --agent "$AGENT" \
    --num-envs "${EVAL_ENVS:-1024}" "${DR_FLAG[@]}" $ENV_OVR \
    --results-json "$EVAL_DIR/${NAME}_dr${DR}.json"
done
