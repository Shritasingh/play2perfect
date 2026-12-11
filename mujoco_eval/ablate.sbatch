#!/bin/bash
# MuJoCo counterpart of superdex_eval/ablate.sbatch "clear": hole clearance 0.5 -> 2 mm per side, nominal, all policies.
#   sbatch mujoco_eval/ablate.sbatch
#SBATCH --job-name=mj-clear
#SBATCH --partition=preempt
#SBATCH --account=fdumbgen
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --requeue
#SBATCH --exclude=orchard-community-3
#SBATCH --output=/home/pdjadhav/16831/p2p_results/mujoco_ablate/logs/%x-%j.out
set -euo pipefail
REPO=/home/pdjadhav/16831/play2perfect
PY=/home/pdjadhav/16831/venvs/mujoco_venv/bin/python
BK=/home/pdjadhav/16831/p2p_backup
OUT=/home/pdjadhav/16831/p2p_results/mujoco_ablate/clear
declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$BK/0_bptt32_tight_insertion_s42_long/final_model.pth
  [hist12]=$BK/0_hist12_tight_insertion_s42_long/final_model.pth
)
cd "$REPO"
for p in hist12 released bptt32; do
  f="$OUT/${p}_nominal.json"
  if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p"; continue; fi
  echo "=== $p"
  "$PY" mujoco_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond nominal --episodes 200 \
    --workers "$SLURM_CPUS_PER_TASK" --phys hole_widen=0.0015 --out "$f" 2>&1 \
    | grep --line-buffered -E "SUCCESS|resuming|Error|error|\[[0-9]+0/" || true
done
