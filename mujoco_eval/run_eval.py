"""Zero-shot evaluation of Play2Perfect tight_insertion checkpoints in MuJoCo.

Same protocol, seeds, conditions and scoring as superdex_eval/run_eval.py (and Isaac's eval_offline.py):
success = both subgoals (pre-insert, final) with 10 consecutive near-goal steps; episodes that end before
100 steps without success are excluded ("unstable init").

    python mujoco_eval/run_eval.py --ckpt pretrained_assembly/tight_insertion/model.pth \
        --cond nominal --episodes 200 --workers 32 --out ~/16831/p2p_results/mujoco/released_nominal.json
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from superdex_eval.run_eval import CONDS, MAX_STEPS, MIN_STEPS  # noqa: E402  (stdlib-only module top)


def run_episode(args):
    ckpt, seed, cond, phys = args
    import torch
    torch.set_num_threads(1)
    from mujoco_eval.env import PegInsertEnv, PhysicsCfg
    from superdex_eval.policy import SapgLstmPolicy
    obs_d, act_d, dr = CONDS[cond]
    env = PegInsertEnv(seed=seed, obs_delay_max=obs_d, action_delay_max=act_d, sensor_dr=dr,
                       physics=PhysicsCfg(**phys))
    pol = policy_cache(ckpt, SapgLstmPolicy)
    pol.reset()
    hist_len = (pol.obs_dim - 140) // 53
    obs, hist = env.reset(), None
    t0, best = time.time(), 1e9
    info = {"successes": 0, "reason": "max_steps", "steps": 0}
    with torch.inference_mode():
        for _ in range(MAX_STEPS):
            x = torch.from_numpy(obs)[None]
            if hist_len:  # [obs | f(t-1) .. f(t-K)], f = (kp_rel_goal, kp_rel_palm, prev targets), as in Isaac
                feat = torch.cat([x[:, 125:137], x[:, 113:125], x[:, 58:87]], 1)
                if hist is None:
                    hist = [feat] * hist_len
                x = torch.cat([x] + hist, 1)
                hist = [feat] + hist[:-1]
            obs, done, info = env.step(pol(x).numpy()[0])
            best = min(best, info["goal_dist"])
            if done:
                break
    return {"seed": seed, "steps": info["steps"], "successes": info["successes"],
            "reason": info["reason"] or "max_steps", "min_goal_dist": best, "wall_s": time.time() - t0}


_POLICIES = {}


def policy_cache(ckpt, cls):
    if ckpt not in _POLICIES:
        _POLICIES[ckpt] = cls.load(ckpt)
    return _POLICIES[ckpt]


def parse_phys(items):
    """['hole_widen=0.0015'] -> {'hole_widen': 0.0015}, typed by PhysicsCfg's defaults (tuples not supported)."""
    import dataclasses
    from mujoco_eval.env import PhysicsCfg
    types = {f.name: type(f.default) for f in dataclasses.fields(PhysicsCfg)}
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in types or types[k] is tuple:
            raise SystemExit(f"cannot override PhysicsCfg field {k!r}")
        out[k] = v.lower() in ("1", "true", "yes") if types[k] is bool else types[k](v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cond", default="nominal", choices=list(CONDS))
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--phys", action="append", default=[], metavar="KEY=VALUE",
                    help="override a PhysicsCfg field (ablations), e.g. --phys hole_widen=0.0015")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    phys = parse_phys(args.phys)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    eps = []
    if args.out.exists():
        prev = json.loads(args.out.read_text())
        if prev.get("ckpt") == args.ckpt and prev.get("cond") == args.cond and prev.get("phys", {}) == phys:
            eps = prev["episodes"]
            print(f"resuming: {len(eps)} episodes already done")
    done_seeds = {e["seed"] for e in eps}
    jobs = [(args.ckpt, args.seed0 + i, args.cond, phys) for i in range(args.episodes) if args.seed0 + i not in done_seeds]
    # workers are reused (no maxtasksperchild): MuJoCo episodes are independent and the policy is reset per episode
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_episode, jobs):
            eps.append(r)
            print(f"[{len(eps)}/{args.episodes}] seed {r['seed']}: {r['reason']} after {r['steps']} steps, "
                  f"successes {r['successes']}, min goal dist {r['min_goal_dist']:.3f} m ({r['wall_s']:.0f}s)",
                  flush=True)
            args.out.write_text(json.dumps({"ckpt": args.ckpt, "cond": args.cond, "phys": phys, "episodes": eps}, indent=1))
    valid = [e for e in eps if (e["steps"] >= MIN_STEPS or e["successes"] >= 2) and e["reason"] != "max_steps"]
    sr = sum(e["successes"] >= 2 for e in valid) / max(len(valid), 1)
    summary = {"ckpt": args.ckpt, "cond": args.cond, "phys": phys, "n_valid": len(valid), "n_total": len(eps),
               "success_rate": sr, "mean_goal_ratio": sum(e["successes"] / 2 for e in valid) / max(len(valid), 1),
               "episodes": sorted(eps, key=lambda e: e["seed"])}
    args.out.write_text(json.dumps(summary, indent=1))
    print(f"SUCCESS RATE {sr*100:.1f}% (n={len(valid)}/{len(eps)})  -> {args.out}")


if __name__ == "__main__":
    main()
