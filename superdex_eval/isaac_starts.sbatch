#!/bin/bash
# Zero-shot coarse-mesh SuperDex (superdex_eval, branch superdex-coarse-mesh-eval setup, no physics fixes)
# on Isaac's 1024 recorded start states. No overlap filter; scoring = eval_offline (<100-step episodes dropped).
#   (results dir also holds a copy of sim2sim isaac_ref_tight_insertion_n1024_s0.npz)
#   for c in nominal train obsdelay6 obsdelay10 actdelay6 objdelay15 objdelay20 objnoise2x objnoise3x; do
#     COND=$c sbatch --job-name=sdx-isaac-$c superdex_eval/isaac_starts.sbatch; done
#SBATCH --partition=preempt
#SBATCH --account=fdumbgen
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --exclude=orchard-community-3
#SBATCH --output=/home/pdjadhav/16831/p2p_results/superdex_isaac_starts/logs/%x-%j.out
set -euo pipefail
REPO=/home/pdjadhav/16831/play2perfect
PY=/project/community/pdjadhav/superdex_venv/bin/python
BK=/home/pdjadhav/16831/p2p_backup
D=/home/pdjadhav/16831/p2p_results/superdex_isaac_starts
REF=$D/isaac_ref_tight_insertion_n1024_s0.npz
declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$BK/0_bptt32_tight_insertion_s42_long/final_model.pth
  [hist12]=$BK/0_hist12_tight_insertion_s42_long/final_model.pth
)
COND=${COND:?set COND}
WORKERS=$(( SLURM_CPUS_PER_TASK / 2 ))
export TMPDIR=/home/pdjadhav/16831/cache/tmp; mkdir -p "$TMPDIR"
cd "$REPO"
echo "host=$(hostname) cond=$COND workers=$WORKERS"
for p in ${POLICIES:-released bptt32 hist12}; do
  f="$D/${p}_${COND}.json"
  if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p (done)"; continue; fi
  echo "=== $p"
  "$PY" superdex_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$COND" --ref "$REF" --seed0 0 --episodes 1024 \
    --workers "$WORKERS" --threads 2 --out "$f" 2>&1 \
    | grep --line-buffered -vE "WARN|SDF sign|closed surface|open boundar|collider mesh|^\s*$" \
    | grep --line-buffered -E "SUCCESS|resuming|Error|Traceback|\[[0-9]+00/" || true
done
