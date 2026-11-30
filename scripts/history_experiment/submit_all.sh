#!/bin/bash
# Submit the training grid: VARIANTS x PROBLEMS x SEEDS, one GPU each.
#   bash scripts/history_experiment/submit_all.sh
#   VARIANTS="baseline hist4" SEEDS="42" bash scripts/history_experiment/submit_all.sh
#   DRY=1 bash scripts/history_experiment/submit_all.sh   # print sbatch commands only
set -euo pipefail
source "$(dirname "$0")/common.sh"

VARIANTS=${VARIANTS:-"baseline bptt32 hist12 hist12_bptt32"}
PROBLEMS=${PROBLEMS:-"tight_insertion beam_assembly_step2"}
SEEDS=${SEEDS:-"42"}

[ -f "$REPO/pretrained_policy/model.pth" ] || { echo "run scripts/history_experiment/prepare.sh first"; exit 1; }
for v in $VARIANTS; do ensure_variant_ckpt "$v"; done   # pads the play ckpt for any new hist<K>
mkdir -p "$LOG_DIR"

for p in $PROBLEMS; do for v in $VARIANTS; do for s in $SEEDS; do
  cmd=(sbatch --parsable --partition="$PARTITION" --account="$ACCOUNT"
       --job-name="p2p-${v}-${p}-s${s}" --output="$LOG_DIR/%x-%j.out"
       --export="ALL,VARIANT=$v,PROBLEM=$p,SEED=$s"
       "$REPO/scripts/history_experiment/train.sbatch")
  # CHAIN=n queues n back-to-back jobs per run (each resumes the previous one's last/model.pth),
  # for budgets longer than one job's time limit.
  dep=""
  for ((c = 0; c < ${CHAIN:-1}; c++)); do
    if [ "${DRY:-0}" = 1 ]; then echo "${cmd[*]}"; continue; fi
    jid=$("${cmd[@]:0:1}" ${dep:+--dependency=afterany:$dep} "${cmd[@]:1}")
    echo "$v $p s$s [$((c + 1))/${CHAIN:-1}] -> job $jid"; dep=$jid
  done
done; done; done
