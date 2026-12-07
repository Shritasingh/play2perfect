#!/bin/bash
# Zero-shot SuperDex eval of the tight_insertion policies (CPU only; resumable after preemption).
#   sbatch superdex_eval/eval.sbatch                       # all policies x all conditions
#   POLICIES="released" CONDS="nominal" EPISODES=50 sbatch superdex_eval/eval.sbatch
#SBATCH --job-name=superdex-eval
#SBATCH --partition=preempt
#SBATCH --account=fdumbgen
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --exclude=orchard-community-3
#SBATCH --output=/home/pdjadhav/16831/p2p_results/superdex/logs/%x-%j.out
set -euo pipefail
REPO=/home/pdjadhav/16831/play2perfect
PY=/project/community/pdjadhav/superdex_venv/bin/python
OUT=${OUT:-/home/pdjadhav/16831/p2p_results/superdex}   # results on /home: /project/community is purged
BK=/home/pdjadhav/16831/p2p_backup
declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$BK/0_bptt32_tight_insertion_s42_long/final_model.pth
  [hist12]=$BK/0_hist12_tight_insertion_s42_long/final_model.pth
)
EPISODES=${EPISODES:-200}
WORKERS=$(( SLURM_CPUS_PER_TASK / 2 ))
cd "$REPO"
echo "host=$(hostname) cpus=$SLURM_CPUS_PER_TASK workers=$WORKERS"
for c in ${CONDS:-nominal train obsdelay6 obsdelay10 actdelay6}; do
  for p in ${POLICIES:-released bptt32 hist12}; do
    f="$OUT/${p}_${c}.json"
    if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p $c (done)"; continue; fi
    echo "=== $p $c"
    "$PY" superdex_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$c" --episodes "$EPISODES" \
      --workers "$WORKERS" --threads 2 --out "$f" 2>&1 \
      | grep --line-buffered -vE "WARN|SDF sign|closed surface|open boundar|collider mesh|^\s*$" | grep --line-buffered -E "SUCCESS|resuming|\[[0-9]+0/" || true
  done
done
"$PY" superdex_eval/summarize.py "$OUT"
