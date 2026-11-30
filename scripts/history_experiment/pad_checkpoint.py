"""Pad a play (Stage-1) checkpoint so it accepts frame-stacked observations.

The env with ``obs.history_len = k`` produces actor obs laid out as

    [ base obs_list block (D0) | k * d_hist history columns ]

and, under SAPG, rl_games appends one block-id column after that. This script
inserts the k * d_hist new input columns into every tensor that is indexed by
the actor input:

  * the first input layer (LSTM ``weight_ih_l0`` when rnn.before_mlp) gets
    ZERO columns, so the padded policy is exactly the play policy at step 0;
  * ``running_mean_std`` (obs normalizer) gets entries copied from the source
    fields' stats, so history columns are normalized like their current-step
    counterparts (doesn't affect step-0 outputs since their weights are 0);
  * Adam ``exp_avg`` / ``exp_avg_sq`` for that layer get zeros (only used with
    ``--checkpoint_load_mode resume``).

The asymmetric critic (state_list) is unchanged. Per-env runtime buffers saved
in the checkpoint (obs, rnn_states, env_state, ...) are dropped because their
shapes depend on num_envs / obs dim; rl_games then starts them fresh.

``--history-len 0`` only does the runtime-buffer stripping, which gives the
baseline exactly the same starting point as the history variants.

Usage:
    python scripts/history_experiment/pad_checkpoint.py \
        --in pretrained_policy/model.pth --out checkpoints_history/play_hist4.pth \
        --history-len 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

# Must match isaacsimenvs/tasks/play/utils/obs_utils.py (kept import-free so this
# runs without Isaac Sim). Per-joint fields take their size from --num-joints.
OBS_FIELD_SIZES = {
    "joint_pos": None, "joint_vel": None, "prev_action_targets": None,
    "palm_pos": 3, "palm_rot": 4, "palm_vel": 6, "object_rot": 4, "object_vel": 6,
    "fingertip_pos_rel_palm": 15, "keypoints_rel_palm": 12, "keypoints_rel_goal": 12,
    "object_scales": 3,
}
DEFAULT_OBS_LIST = (
    "joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot",
    "object_rot", "fingertip_pos_rel_palm", "keypoints_rel_palm",
    "keypoints_rel_goal", "object_scales",
)
DEFAULT_HISTORY_FIELDS = ("keypoints_rel_goal", "keypoints_rel_palm", "prev_action_targets")
RUNTIME_KEYS = ("obs", "rnn_states", "dones", "current_rewards",
                "current_shaped_rewards", "current_lengths", "env_state")


def _size(field: str, num_joints: int) -> int:
    s = OBS_FIELD_SIZES[field]
    return num_joints if s is None else s


def _insert_cols(t: torch.Tensor, at: int, new: torch.Tensor, dim: int) -> torch.Tensor:
    return torch.cat([t.narrow(dim, 0, at), new.to(t), t.narrow(dim, at, t.shape[dim] - at)], dim=dim)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--history-len", type=int, required=True)
    ap.add_argument("--history-fields", nargs="+", default=list(DEFAULT_HISTORY_FIELDS))
    ap.add_argument("--obs-list", nargs="+", default=list(DEFAULT_OBS_LIST))
    ap.add_argument("--num-joints", type=int, default=29, help="29 = KUKA iiwa 14 (7) + Sharpa (22)")
    args = ap.parse_args()

    ckpt = torch.load(args.inp, map_location="cpu", weights_only=False)
    wrapped = isinstance(ckpt, dict) and 0 in ckpt
    w = ckpt[0] if wrapped else ckpt

    for k in RUNTIME_KEYS:
        w.pop(k, None)

    # Base obs dim and the column indices the history copies.
    offs, off = {}, 0
    for f in args.obs_list:
        offs[f] = (off, off + _size(f, args.num_joints))
        off += _size(f, args.num_joints)
    d0 = off
    src_cols = torch.cat([torch.arange(*offs[f]) for f in args.history_fields])
    k = args.history_len
    n_new = k * len(src_cols)

    model = w["model"]
    rms_key = "running_mean_std.running_mean"
    rms_dim = model[rms_key].shape[0]
    sapg = "a2c_network.extra_params" in model
    # Under SAPG the normalizer covers only the obs block (models.py: RunningMeanStd((coef_id_idx,))),
    # not the appended block-id column.
    assert rms_dim == d0, (
        f"running_mean_std dim {rms_dim} != obs_list dim {d0}; check --obs-list / --num-joints"
    )
    extra = model["a2c_network.extra_params"].shape[1] if sapg else 0
    first_in = d0 + extra  # actor input width after SAPG swaps the id column for extra_params

    first_keys = [
        key for key, t in model.items()
        if key.startswith("a2c_network.") and t.ndim == 2 and t.shape[1] == first_in
        and "extra_params" not in key
    ]
    assert len(first_keys) == 1, f"expected one first-layer weight of width {first_in}, got {first_keys}"
    first_key = first_keys[0]
    print(f"sapg={sapg}  obs_dim={d0}  first_layer={first_key} {tuple(model[first_key].shape)}  "
          f"history: {k} x {len(src_cols)} = {n_new} new cols")

    if n_new == 0:
        torch.save(ckpt, args.out)
        print(f"history_len=0: stripped runtime buffers only -> {args.out}")
        return

    old_shape = tuple(model[first_key].shape)
    model[first_key] = _insert_cols(model[first_key], d0, torch.zeros(old_shape[0], n_new), dim=1)

    rep = src_cols.repeat(k)  # history order (t-1 .. t-k), each = history_fields concat
    for stats in [model] + ([w["running_mean_std"]] if "running_mean_std" in w else []):
        for name in ("running_mean", "running_var"):
            key = name if stats is not model else f"running_mean_std.{name}"
            t = stats[key]
            stats[key] = _insert_cols(t, d0, t[rep].clone(), dim=0)

    opt = w.get("optimizer")
    n_opt = 0
    if opt is not None:
        for st in opt["state"].values():
            for name in ("exp_avg", "exp_avg_sq"):
                if name in st and tuple(st[name].shape) == old_shape:
                    st[name] = _insert_cols(st[name], d0, torch.zeros(old_shape[0], n_new), dim=1)
                    n_opt += 1
        assert n_opt in (0, 2), f"patched {n_opt} optimizer moments, expected 2"

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"padded {first_key} -> {tuple(model[first_key].shape)}, obs rms -> "
          f"{tuple(model['running_mean_std.running_mean'].shape)}, optimizer moments patched: {n_opt}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
