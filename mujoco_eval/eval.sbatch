#!/bin/bash
# Zero-shot MuJoCo eval of the tight_insertion policies (CPU only; resumable after preemption).
#   sbatch mujoco_eval/eval.sbatch                         # all policies x all conditions
#   POLICIES="released" CONDS="nominal" EPISODES=50 sbatch mujoco_eval/eval.sbatch
#SBATCH --job-name=mujoco-eval
#SBATCH --partition=preempt
#SBATCH --account=fdumbgen
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --exclude=orchard-community-3
#SBATCH --output=/home/pdjadhav/16831/p2p_results/mujoco/logs/%x-%j.out
set -euo pipefail
REPO=/home/pdjadhav/16831/play2perfect
PY=/home/pdjadhav/16831/venvs/mujoco_venv/bin/python
OUT=${OUT:-/home/pdjadhav/16831/p2p_results/mujoco}     # results on /home: /project/community is purged
BK=/home/pdjadhav/16831/p2p_backup
declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$BK/0_bptt32_tight_insertion_s42_long/final_model.pth
  [hist12]=$BK/0_hist12_tight_insertion_s42_long/final_model.pth
)
EPISODES=${EPISODES:-200}
cd "$REPO"
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK"
for c in ${CONDS:-nominal train obsdelay6 obsdelay10 actdelay6}; do
  for p in ${POLICIES:-released bptt32 hist12}; do
    f="$OUT/${p}_${c}.json"
    if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p $c (done)"; continue; fi
    echo "=== $p $c"
    "$PY" mujoco_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$c" --episodes "$EPISODES" \
      --workers "$SLURM_CPUS_PER_TASK" --out "$f" 2>&1 | grep --line-buffered -E "SUCCESS|resuming|Error|Traceback" || true
  done
done
"$PY" mujoco_eval/summarize.py "$OUT"
