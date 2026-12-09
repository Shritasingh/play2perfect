"""Isaac Sim reference run for sim2sim evals.

Runs the released policy on one problem exactly like evaluation/eval_offline.py
(eval DR off, deterministic actions, first episode per env scored), and saves:

  * every env's post-reset start state (robot joints, object/hole/goal poses,
    per-episode goal-obs noise), so other simulators can replay the SAME starts;
  * every env's first-episode outcome in Isaac (paired comparison);
  * full per-step traces for the first --trace-envs envs (obs, actions, joint
    state, palm/fingertip/object poses), used for obs/policy parity checks.

All envs use SAPG block 0 (coef 50) - the block eval_offline gives all but a
couple of envs (rl_games matches the coef column by exact equality, else 0).

Run with the Isaac venv:
    .venv_isaacsim/bin/python sim2sim/record_isaac.py --num-envs 1024 --seed 0
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

TASK = "Isaacsimenvs-PreciseAssembly-Direct-v0"
AGENT = "rl_games_sapg_cfg_entry_point"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--problem", default="tight_insertion")
    p.add_argument("--checkpoint-path", default=None)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--trace-envs", type=int, default=16)
    p.add_argument("--min-episode-steps", type=int, default=100)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    ckpt = args.checkpoint_path or str(REPO_ROOT / "pretrained_assembly" / args.problem / "model.pth")
    out = Path(args.out or REPO_ROOT / "results" / "sim2sim" / f"isaac_ref_{args.problem}_n{args.num_envs}_s{args.seed}.npz")
    out.parent.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    la.enable_cameras = False
    app = AppLauncher(la).app

    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights
    from evaluation.eval_isaacsim import (
        _apply_env_overrides, _configure_agent, _instantiate_env, _load_env_cfg,
    )

    cfg = _load_env_cfg(TASK)
    _apply_env_overrides(
        cfg, problem=args.problem, goal_mode="preInsertAndFinal", random_goal_fraction=0.0,
        insertion_success_tolerance=None, retract_success_tolerance=0.005,
        num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides={},
    )
    cfg.seed = args.seed
    torch.manual_seed(args.seed)
    env = _instantiate_env(TASK, cfg)
    agent_cfg = _configure_agent(TASK, AGENT, rl_device="cuda:0", num_envs=args.num_envs,
                                 deterministic=True, games=10**9, extra_overrides={})
    agent_cfg["params"]["seed"] = args.seed
    wrapped = register_rlgames_env(
        env, rl_device="cuda:0",
        clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
        clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)),
    )
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, ckpt))
    player.has_batch_dimension = True
    if player.intr_reward_coef_embd is not None:
        player.intr_reward_coef_embd[:] = 50.0  # SAPG block 0 for every env

    player.reset()
    obs = player.env_reset(wrapped)

    n, dev, K = args.num_envs, env.device, min(args.trace_envs, args.num_envs)
    origins = env.scene.env_origins
    robot = env.robot
    lab_names = list(robot.data.joint_names)
    body_names = list(robot.data.body_names)
    palm_id = env._palm_body_id
    ft_ids = list(env._fingertip_body_ids)

    def c(t):
        return t.detach().float().cpu().numpy()

    # ---- start states (right after the initial reset, before any action) ----
    start = dict(
        joint_pos_lab=c(robot.data.joint_pos), joint_vel_lab=c(robot.data.joint_vel),
        prev_targets_lab=c(env._prev_targets),
        obj_pos=c(env.object.data.root_pos_w - origins), obj_quat_wxyz=c(env.object.data.root_quat_w),
        hole_pos=c(env.hole_pos), hole_quat_wxyz=c(env.hole_quat_wxyz),
        goal_pos=c(env.goal_viz.data.root_pos_w - origins), goal_quat_wxyz=c(env.goal_viz.data.root_quat_w),
        goal_pos_obs_noise=c(env.goal_pos_obs_noise), table_z=c(env._table_z_per_env),
        env_origins=c(origins),
        obs0=c(obs["obs"] if isinstance(obs, dict) else obs)[:, :140],
    )
    const = dict(
        lab_joint_names=np.array(lab_names), body_names=np.array(body_names),
        perm_lab_to_canon=c(env._perm_lab_to_canon).astype(np.int64),
        joint_lower_lab=c(robot.data.joint_pos_limits[0, :, 0]), joint_upper_lab=c(robot.data.joint_pos_limits[0, :, 1]),
        keypoint_offsets=c(env._keypoint_offsets[0]), keypoint_offsets_fixed=c(env._keypoint_offsets_fixed[0]),
        object_scale_obs=c(env._object_scale_per_env[0] * env._object_scale_multiplier[0]),
        insert_pos_rel=c(env._insert_pos_rel), insert_quat_wxyz=c(env._insert_quat_wxyz),
        insertion_success_tolerance=float(cfg.precise_assembly.insertion_success_tolerance),
        retract_success_tolerance=float(cfg.precise_assembly.retract_success_tolerance),
        keypoint_scale=float(cfg.reward.keypoint_scale), success_steps=int(cfg.termination.success_steps),
        max_episode_length=int(env.max_episode_length), table_half_height=float(env._table_half_height),
        robot_base_pos=c(robot.data.root_pos_w[0] - origins[0]),
        env_origin0=c(origins[0]),
    )

    # ---- rollout ----
    T = args.steps
    tr = {k: [] for k in ("obs", "action", "jpos", "jvel", "targets", "palm", "ft", "obj", "succ", "retract")}
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    first_succ = torch.zeros(n, dtype=torch.long, device=dev)
    first_full = torch.zeros(n, dtype=torch.bool, device=dev)
    first_retract = torch.zeros(n, dtype=torch.bool, device=dev)
    first_term = torch.full((n,), -1, dtype=torch.long, device=dev)  # 0 fall,1 max_succ,2 hand_far,3 timeout
    step = 0
    while step < T and not bool(done_once.all()):
        o = obs["obs"] if isinstance(obs, dict) else obs
        action = player.get_action(obs, is_deterministic=True)
        if not bool(done_once[:K].all()):
            tr["obs"].append(c(o[:K, :140])); tr["action"].append(c(action[:K]))
        obs, _r, dones, _i = player.env_step(wrapped, action)
        # post-step state of trace envs (before auto-reset these are overwritten,
        # so the state recorded on a done step is the reset state; we stop using
        # an env's trace at its first done, using first_len)
        if not bool(done_once[:K].all()):
            tr["jpos"].append(c(robot.data.joint_pos[:K])); tr["jvel"].append(c(robot.data.joint_vel[:K]))
            tr["targets"].append(c(env._cur_targets[:K]))
            tr["palm"].append(c(robot.data.body_state_w[:K, palm_id, :7]))
            tr["ft"].append(c(robot.data.body_state_w[:K][:, ft_ids, :7]))
            tr["obj"].append(c(env.object.data.root_state_w[:K, :13]))
            tr["succ"].append(c(env._successes[:K])); tr["retract"].append(c(env.retract_phase[:K]))
        newly = dones.reshape(-1).to(dev).bool() & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            succ = env._prev_episode_successes[ids]
            first_len[ids] = step + 1
            first_succ[ids] = succ.long()
            first_full[ids] = succ >= env.prev_episode_env_max_goals[ids]
            rs = env.extras.get("episode_final", {}).get("retract_success")
            if rs is not None:
                first_retract[ids] = rs[ids].to(dev) > 0.5
            reasons = getattr(env, "_termination_reasons", {})
            for code, key in enumerate(("fall", "max_successes", "hand_far", "timeout")):
                if key in reasons:
                    m = reasons[key][ids].bool()
                    first_term[ids[m & (first_term[ids] < 0)]] = code
            done_once[ids] = True
        step += 1

    valid = done_once & (first_len >= args.min_episode_steps)
    nv = int(valid.sum())
    summary = dict(
        problem=args.problem, checkpoint=ckpt, seed=args.seed, num_envs=n, steps_run=step,
        n_valid=nv, n_bad_init=int(done_once.sum()) - nv,
        success_rate=float(first_full[valid].float().mean()) if nv else 0.0,
        preinsert_rate=float((first_succ[valid] >= 1).float().mean()) if nv else 0.0,
        retract_rate=float(first_retract[valid].float().mean()) if nv else 0.0,
    )
    np.savez_compressed(
        out,
        **{f"start_{k}": v for k, v in start.items()},
        **{f"const_{k}": v for k, v in const.items() if not isinstance(v, (int, float))},
        **{f"trace_{k}": np.stack(v, 1) for k, v in tr.items() if v},
        res_done=c(done_once).astype(bool), res_len=c(first_len).astype(np.int64),
        res_successes=c(first_succ).astype(np.int64), res_full=c(first_full).astype(bool),
        res_retract=c(first_retract).astype(bool), res_term=c(first_term).astype(np.int64),
        res_valid=c(valid).astype(bool),
        scalars=json.dumps({k: v for k, v in const.items() if isinstance(v, (int, float))}),
        summary=json.dumps(summary),
    )
    print("RESULT_JSON " + json.dumps(summary), flush=True)
    print(f"saved {out}", flush=True)
    sys.stdout.flush()
    env.close()
    del app
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
