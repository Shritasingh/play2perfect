#!/bin/bash
# Physics ablations of the SuperDex zero-shot gap (nominal condition, all policies). One check per job:
#   for a in fric contact hull clear; do ABL=$a sbatch --job-name=sdx-$a superdex_eval/ablate.sbatch; done
#   fric    fingertip friction 1.5 -> 2.0, so the geometric-mean grip friction = 1.0 (= Isaac's average)
#   contact penalty ramp 1 mm -> 0.1 mm (smoothing 0.5 -> 0.05 mm) with 4x substeps (480 Hz)
#   hull    robot links collide as convex hulls (as PhysX and MuJoCo) instead of open-mesh SDFs
#   clear   hole clearance 0.5 -> 2 mm per side
#SBATCH --partition=preempt
#SBATCH --account=fdumbgen
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --exclude=orchard-community-3
#SBATCH --output=/home/pdjadhav/16831/p2p_results/superdex_ablate/logs/%x-%j.out
set -euo pipefail
REPO=/home/pdjadhav/16831/play2perfect
PY=/project/community/pdjadhav/superdex_venv/bin/python
BK=/home/pdjadhav/16831/p2p_backup
declare -A CKPT=(
  [released]=$REPO/pretrained_assembly/tight_insertion/model.pth
  [bptt32]=$BK/0_bptt32_tight_insertion_s42_long/final_model.pth
  [hist12]=$BK/0_hist12_tight_insertion_s42_long/final_model.pth
)
declare -A PHYS=(
  [fric]="--phys fingertip_friction=2.0"
  [contact]="--phys smoothing=5e-05 --phys substeps=8"
  [hull]="--phys hull=1"
  [clear]="--phys hole_widen=0.0015"
)
ABL=${ABL:?set ABL to one of ${!PHYS[*]}}
OUT=/home/pdjadhav/16831/p2p_results/superdex_ablate/$ABL     # results on /home: /project/community is purged
COND=${COND:-nominal}
EPISODES=${EPISODES:-200}
WORKERS=$(( SLURM_CPUS_PER_TASK / 2 ))
cd "$REPO"
echo "host=$(hostname) abl=$ABL phys=${PHYS[$ABL]} workers=$WORKERS"
for p in ${POLICIES:-hist12 released bptt32}; do
  f="$OUT/${p}_${COND}.json"
  if [ -f "$f" ] && grep -q '"success_rate"' "$f"; then echo "skip $p (done)"; continue; fi
  echo "=== $p"
  # shellcheck disable=SC2086
  "$PY" superdex_eval/run_eval.py --ckpt "${CKPT[$p]}" --cond "$COND" --episodes "$EPISODES" \
    --workers "$WORKERS" --threads 2 ${PHYS[$ABL]} --out "$f" 2>&1 \
    | grep --line-buffered -vE "WARN|SDF sign|closed surface|open boundar|collider mesh|^\s*$" \
    | grep --line-buffered -E "SUCCESS|resuming|Error|error|\[[0-9]+0/" || true
done
