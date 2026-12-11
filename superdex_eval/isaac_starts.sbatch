#!/bin/bash
# SuperDex (superdex_eval) with two changes on top of the coarse-mesh zero-shot setup: dense peg/hole
# meshes and "clear" contact (PhysicsCfg defaults on branch superdex-dense-mesh-clear-contact), on
# Isaac's 1024 recorded start states. No overlap filter; scoring = eval_offline (<100-step episodes dropped).
#   (Isaac starts: copy of sim2sim isaac_ref_tight_insertion_n1024_s0.npz in p2p_results/superdex_isaac_starts)
#   for c in nominal train obsdelay6 obsdelay10 actdelay6 objdelay15 objdelay20 objnoise2x objnoise3x; do
#     COND=$c sbatch --job-name=sdx-isaac-$c superdex_eval/isaac_starts.sbatch; done
#SBATCH --partition=preempt
#SBATCH --account=fdumbgen
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --exclude=orchard-community-3
#SBATCH --output=/home/pdjadhav/16831/p2p_results/superdex_dense_clear_isaac_starts/logs/%x-%j.out
set -euo pipefail
REPO=/home/pdjadhav/16831/superdex_dense_clear       # worktree of superdex-dense-mesh-clear-contact
MAIN=/home/pdjadhav/16831/play2perfect               # pretrained checkpoints are not in git
PY=/project/community/pdjadhav/superdex_venv/bin/python
BK=/home/pdjadhav/16831/p2p_backup
D=/home/pdjadhav/16831/p2p_results/superdex_dense_clear_isaac_starts
REF=/home/pdjadhav/16831/p2p_results/superdex_isaac_starts/isaac_ref_tight_insertion_n1024_s0.npz
declare -A CKPT=(
  [released]=$MAIN/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$BK/0_bptt32_tight_insertion_s42_long/final_model.pth
  [hist12]=$BK/0_hist12_tight_insertion_s42_long/final_model.pth
)
COND=${COND:?set COND}
EPISODES=${EPISODES:-1024}   # first EPISODES Isaac starts (ids 0..EPISODES-1); raising it later resumes the same file
WORKERS=$(( SLURM_CPUS_PER_TASK / 2 ))
export TMPDIR=/home/pdjadhav/16831/cache/tmp; mkdir -p "$TMPDIR"
cd "$REPO"
echo "host=$(hostname) cond=$COND workers=$WORKERS"
for p in ${POLICIES:-released bptt32 hist12}; do
  f="$D/${p}_${COND}.json"
  if [ -f "$f" ] && "$PY" -c "import json,sys; d=json.load(open(sys.argv[1])); sys.exit(0 if 'success_rate' in d and d['n_total'] >= int(sys.argv[2]) else 1)" "$f" "$EPISODES"; then
    echo "skip $p (done)"; continue; fi
  echo "=== $p"
  "$PY" superdex_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$COND" --ref "$REF" --seed0 0 --episodes "$EPISODES" \
    --workers "$WORKERS" --threads 2 --out "$f" 2>&1 \
    | grep --line-buffered -vE "WARN|SDF sign|closed surface|open boundar|collider mesh|^\s*$" \
    | grep --line-buffered -E "SUCCESS|resuming|Error|Traceback|\[[0-9]+00/" || true
done
