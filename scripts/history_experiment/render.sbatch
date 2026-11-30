#!/bin/bash
# Render the episodes picked by record_compare.sbatch in Blender (Cycles, GPU), then put each
# A/B pair side by side with titles.
#
#   sbatch --export=ALL,TAG=obsdelay10 scripts/history_experiment/render.sbatch
#   STILL=200 renders one PNG per episode (frame 200) instead of videos, for checking the camera.
# Options: W, H (default 960), SAMPLES (64), SPEED (1.0), CAM_EYE / CAM_LOOKAT ("x y z", relative
# to the hole), A_TITLE / B_TITLE, ENVS ("12 40" to limit which envs),
# NAMES / TITLES for more than two policies (see below).
#SBATCH --job-name=p2p-render
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
set -euo pipefail
source "${REPO:-/home/pdjadhav/16831/play2perfect}/scripts/history_experiment/common.sh"
cd "$REPO"

TAG=${TAG:-obsdelay10}
DIR=$EXP_ROOT/renders/$TAG
BLENDER=${BLENDER:-/project/community/pdjadhav/tools/blender-4.2.3-linux-x64/blender}
A_NAME=${A_NAME:-released}; B_NAME=${B_NAME:-hist12}
A_TITLE=${A_TITLE:-"Released policy"}; B_TITLE=${B_TITLE:-"History (k=12)"}
# More than two policies: NAMES="released bptt32 hist12" TITLES="Released|BPTT-32|History (k=12)"
NAMES=${NAMES:-"$A_NAME $B_NAME"}
IFS='|' read -r -a TITLE_ARR <<< "${TITLES:-$A_TITLE|$B_TITLE}"
read -r -a NAME_ARR <<< "$NAMES"
A_NAME=${NAME_ARR[0]}
W=${W:-960}; H=${H:-960}; SAMPLES=${SAMPLES:-64}; SPEED=${SPEED:-1.0}
CAM=()
[ -n "${CAM_EYE:-}" ] && CAM+=(--camera-eye $CAM_EYE)
[ -n "${CAM_LOOKAT:-}" ] && CAM+=(--camera-lookat $CAM_LOOKAT)
CAM+=(--lens "${LENS:-32}" --push-in "${PUSH_IN:-1.0}" --engine "${ENGINE:-cycles}")

envs=${ENVS:-$(ls -d "$DIR"/env*_"$A_NAME" | sed -E 's#.*/env0*([0-9]+)_.*#\1#')}
for e in $envs; do
  id=$(printf "%03d" "$e")
  for name in "${NAME_ARR[@]}"; do
    d="$DIR/env${id}_${name}"
    if [ -n "${STILL:-}" ]; then
      "$BLENDER" -b -P evaluation/blender_render_rollout.py -- --rollout "$d" \
        --still "$STILL" --out "$d/still_${STILL}.png" --width "$W" --height "$H" \
        --samples "$SAMPLES" --orbit-deg 0 "${CAM[@]}" 2>&1 | grep -E "\[blender\]|Error|error" || true
    else
      [ -s "$d/video.mp4" ] && [ "$(stat -c %s "$d/video.mp4")" -gt 10000 ] && { echo "have $d/video.mp4"; continue; }
      "$BLENDER" -b -P evaluation/blender_render_rollout.py -- --rollout "$d" \
        --out "$d/video.mp4" --width "$W" --height "$H" --samples "$SAMPLES" --speed "$SPEED" \
        --orbit-deg 0 "${CAM[@]}" 2>&1 | grep -E "\[blender\]|Error|error|Fra:.*Sample 1/" | tail -5 || true
    fi
  done
  if [ -z "${STILL:-}" ]; then
    vids=(); for name in "${NAME_ARR[@]}"; do vids+=("$DIR/env${id}_${name}/video.mp4"); done
    "$PY" evaluation/compose_side_by_side.py --videos "${vids[@]}" \
      --titles "${TITLE_ARR[@]}" --tile "$W" --out "$DIR/compare_env${id}.mp4"
  fi
done
ls -la "$DIR"/*.mp4 "$DIR"/env*/still_*.png 2>/dev/null || true
