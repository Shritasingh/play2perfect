"""Record first-episode rollouts of one policy across N envs, for Blender rendering.

Every policy run with the same --seed starts from identical initial scenes (the RNG is
re-seeded right before the first reset), so the same env index can be compared across
policies. Saves, per env, the world poses of every robot body and of the object at each
policy step until that env's first episode ends, plus whether the episode succeeded.

    python scripts/history_experiment/record_rollouts.py \
        --checkpoint <model.pth> --out rollouts_hist12.npz \
        --override env.obs.history_len=4 --override env.domain_randomization.obs_delay_max=10

Pick episodes and write Blender inputs with make_render_dirs.py.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--problem", default="tight_insertion")
    ap.add_argument("--task", default="Isaacsimenvs-PreciseAssembly-Direct-v0")
    ap.add_argument("--agent", default="rl_games_sapg_cfg_entry_point")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep-dr", action="store_true", help="training-level sensor DR (as in the sweeps)")
    ap.add_argument("--override", action="append", default=[])
    args = ap.parse_args()

    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    from isaaclab.app import AppLauncher

    lp = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(lp)
    la, _ = lp.parse_known_args([])
    la.headless = True
    la.enable_cameras = False
    app = AppLauncher(la).app

    import math

    import numpy as np
    import torch

    import isaacsimenvs  # noqa: F401
    from evaluation.eval_isaacsim import (
        _apply_env_overrides, _configure_agent, _instantiate_env, _load_env_cfg,
    )
    from evaluation.eval_offline import _parse_overrides
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    def seed_all(s):
        random.seed(s)
        np.random.seed(s)
        torch.manual_seed(s)
        torch.cuda.manual_seed_all(s)

    overrides = _parse_overrides(args.override)
    seed_all(args.seed)
    cfg = _load_env_cfg(args.task)
    cfg.seed = args.seed
    _apply_env_overrides(
        cfg, problem=args.problem, goal_mode="preInsertAndFinal", random_goal_fraction=0.0,
        insertion_success_tolerance=None, retract_success_tolerance=0.005,
        num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=args.keep_dr,
        extra_overrides=overrides,
    )
    env = _instantiate_env(args.task, cfg)
    agent_cfg = _configure_agent(args.task, args.agent, rl_device="cuda:0", num_envs=args.num_envs,
                                 deterministic=True, games=10**9, extra_overrides=overrides)
    wrapped = register_rlgames_env(
        env, rl_device="cuda:0",
        clip_obs=float(agent_cfg["params"]["env"].get("clip_observations", math.inf)),
        clip_actions=float(agent_cfg["params"]["env"].get("clip_actions", math.inf)),
    )
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, args.checkpoint))
    player.has_batch_dimension = True
    player.reset()

    # Building the network consumed RNG differently per policy; re-seed so the first
    # reset (initial scenes) is identical for every policy.
    seed_all(args.seed)
    obs = player.env_reset(wrapped)

    n, dev = args.num_envs, env.device
    origins = env.scene.env_origins.clone()
    meta = {
        "hole_pos": env.hole_pos.cpu().numpy().copy(),               # env-local
        "hole_quat": env.hole_quat_wxyz.cpu().numpy().copy(),
        "table_top": (env._table_z_per_env + env._table_half_height).cpu().numpy().copy(),
    }
    rec = {"body_pos": [], "body_quat": [], "object_pos": [], "object_quat": []}

    def record():
        o = origins.unsqueeze(1)
        rec["body_pos"].append((env.robot.data.body_pos_w - o).cpu().numpy().astype(np.float32))
        rec["body_quat"].append(env.robot.data.body_quat_w.cpu().numpy().astype(np.float32))
        rec["object_pos"].append((env.object.data.root_pos_w - origins).cpu().numpy().astype(np.float32))
        rec["object_quat"].append(env.object.data.root_quat_w.cpu().numpy().astype(np.float32))

    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    success = torch.zeros(n, dtype=torch.bool, device=dev)
    goals = torch.zeros(n, dtype=torch.long, device=dev)
    retract = torch.zeros(n, dtype=torch.bool, device=dev)
    step = 0
    while step < args.steps and not bool(done_once.all()):
        record()  # pre-step pose: the env may auto-reset inside env_step
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        newly = dones.reshape(-1).to(dev).bool() & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            succ = env._prev_episode_successes[ids]
            length[ids] = step + 1
            goals[ids] = succ
            success[ids] = succ >= env.prev_episode_env_max_goals[ids]
            rs = env.extras.get("episode_final", {}).get("retract_success")
            if rs is not None:
                retract[ids] = rs[ids].to(dev) > 0.5
            done_once[ids] = True
        step += 1
    length[~done_once] = step  # still running at the step limit: timed out (failure)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        body_names=np.array(env.robot.body_names),
        **{k: np.stack(v, axis=1) for k, v in rec.items()},  # (N, T, ...)
        length=length.cpu().numpy(), success=success.cpu().numpy(),
        goals=goals.cpu().numpy(), retract=retract.cpu().numpy(),
        **meta,
    )
    summary = {"checkpoint": args.checkpoint, "overrides": overrides, "seed": args.seed,
               "num_envs": n, "success_rate": float(success.float().mean()),
               "mean_length": float(length.float().mean())}
    out.with_suffix(".json").write_text(json.dumps(summary, indent=1))
    print("RECORDED " + json.dumps(summary), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
