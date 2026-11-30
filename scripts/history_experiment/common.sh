# Shared settings for the history-in-finetuning experiment. Sourced by the other scripts.
# Override any of these from the environment, e.g. `PARTITION=preempt bash submit_all.sh`.

REPO=${REPO:-/home/pdjadhav/16831/play2perfect}
PY=${PY:-$REPO/.venv_isaacsim/bin/python}
# Big outputs (runs, padded checkpoints) live on /project, not the 86%-full /home.
EXP_ROOT=${EXP_ROOT:-/project/community/pdjadhav/play2perfect/history_experiment}
CKPT_DIR=$EXP_ROOT/checkpoints
RUN_DIR=$EXP_ROOT/runs
LOG_DIR=$EXP_ROOT/slurm_logs
EVAL_DIR=$EXP_ROOT/eval

PARTITION=${PARTITION:-advanced}
ACCOUNT=${ACCOUNT:-fdumbgen}

export OMNI_KIT_ACCEPT_EULA=YES
# Persistent shader cache so only the first job pays the 2-5 min RTX shader build.
export OMNI_KIT_CACHE_PATH=${OMNI_KIT_CACHE_PATH:-/project/community/pdjadhav/play2perfect/ov_cache}

# Variant names:  baseline | bptt<N> | hist<K>[_full][_bptt<N>]
#   hist<K>   : frame-stack the last K steps of the 3 default fields (53 dims/step)
#   _full     : stack the whole 140-dim actor obs instead
#   _bptt<N>  : also set horizon_length = seq_length = N
# e.g. baseline, bptt32, hist12, hist12_bptt32, hist4, hist12_full
OBS_LIST_ALL=(joint_pos joint_vel prev_action_targets palm_pos palm_rot object_rot
              fingertip_pos_rel_palm keypoints_rel_palm keypoints_rel_goal object_scales)

_parse_variant() {  # sets K, FULL, BPTT
  K=0; FULL=0; BPTT=0
  [[ "$1" =~ ^(baseline|bptt([0-9]+)|hist([0-9]+)(_full)?(_bptt([0-9]+))?)$ ]] \
    || { echo "unknown variant $1" >&2; return 1; }
  [ -n "${BASH_REMATCH[2]}" ] && BPTT=${BASH_REMATCH[2]}
  [ -n "${BASH_REMATCH[3]}" ] && K=${BASH_REMATCH[3]}
  [ -n "${BASH_REMATCH[4]}" ] && FULL=1
  [ -n "${BASH_REMATCH[6]}" ] && BPTT=${BASH_REMATCH[6]}
  return 0
}

_full_fields_json() { local IFS=,; local q=("${OBS_LIST_ALL[@]/#/\"}"); q=("${q[@]/%/\"}"); echo "[${q[*]}]"; }

# Padded starting checkpoint for a variant (built on demand by ensure_variant_ckpt).
variant_ckpt() {
  _parse_variant "$1" || return 1
  if [ "$K" = 0 ]; then echo "$CKPT_DIR/play_hist0.pth"
  elif [ "$FULL" = 1 ]; then echo "$CKPT_DIR/play_hist${K}_full.pth"
  else echo "$CKPT_DIR/play_hist${K}.pth"; fi
}

ensure_variant_ckpt() {
  local out; out=$(variant_ckpt "$1") || return 1
  [ -f "$out" ] && return 0
  _parse_variant "$1"
  local extra=(); [ "$FULL" = 1 ] && extra=(--history-fields "${OBS_LIST_ALL[@]}")
  "$PY" "$REPO/scripts/history_experiment/pad_checkpoint.py" \
    --in "$REPO/pretrained_policy/model.pth" --out "$out" --history-len "$K" "${extra[@]}"
}

variant_overrides() {
  _parse_variant "$1" || return 1
  local o=""
  [ "$K" != 0 ] && o+="env.obs.history_len=$K "
  [ "$FULL" = 1 ] && o+="env.obs.history_fields=$(_full_fields_json) "
  [ "$BPTT" != 0 ] && o+="agent.params.config.horizon_length=$BPTT agent.params.config.seq_length=$BPTT "
  echo "$o"
}

# Env-side overrides only (needed again at eval time).
variant_env_overrides() {
  for o in $(variant_overrides "$1"); do
    case "$o" in env.*) echo -n "--override $o " ;; esac
  done
}
