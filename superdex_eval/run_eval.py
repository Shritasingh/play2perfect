"""Zero-shot evaluation of Play2Perfect tight_insertion checkpoints in SuperDex.

Scores each episode like evaluation/eval_offline.py: success = both subgoals (pre-insert, final)
reached with 10 consecutive near-goal steps; episodes ending before 100 steps ("unstable init")
are excluded. Episodes run in parallel worker processes (SuperDex physics is CPU-only).

    python superdex_eval/run_eval.py --ckpt pretrained_assembly/tight_insertion/model.pth \
        --episodes 64 --workers 32 --cond train --out ~/16831/p2p_results/superdex/released_train.json
Conditions: nominal (no delays, = Isaac eval protocol), train (training delays: obs/action 0-2 steps),
obsdelay6, obsdelay10, actdelay6 (same knobs as scripts/history_experiment/perturb_eval.sbatch).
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

# cond -> (obs_delay_max, action_delay_max, sensor_dr); "nominal" = Isaac eval protocol (no DR),
# the rest = Isaac perturb_eval.sbatch with --keep-dr (training DR on, one knob changed).
CONDS = {"nominal": (1, 1, False), "train": (3, 3, True), "obsdelay6": (6, 3, True),
         "obsdelay10": (10, 3, True), "actdelay6": (3, 6, True),
         # object-pose delay / noise (Isaac perturb_eval.sbatch): (delay_max, xyz std m, rot deg) instead of True
         "objdelay15": (3, 3, (15, 0.01, 5.0)), "objdelay20": (3, 3, (20, 0.01, 5.0)),
         "objnoise2x": (3, 3, (10, 0.02, 10.0)), "objnoise3x": (3, 3, (10, 0.03, 15.0))}
MAX_STEPS, MIN_STEPS = 2500, 100


def run_episode(args):
    ckpt, seed, cond, threads, phys, ref = args
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from superdex_eval.env import PegInsertEnv, PhysicsCfg
    from superdex_eval.policy import SapgLstmPolicy
    obs_d, act_d, dr = CONDS[cond]
    env = PegInsertEnv(seed=seed, obs_delay_max=obs_d, action_delay_max=act_d, sensor_dr=dr, threads=threads,
                       physics=PhysicsCfg(**phys))
    pol = SapgLstmPolicy.load(ckpt)
    hist_len = (pol.obs_dim - 140) // 53
    obs0_err = None
    if ref:  # start = Isaac's recorded start state number `seed` (sim2sim ref .npz); DR rng still seeded by it
        r = np.load(ref)
        perm = r["const_perm_lab_to_canon"]
        wxyz = r["start_obj_quat_wxyz"][seed].astype(float)
        obs = env.reset_to(r["start_joint_pos_lab"][seed][perm], r["start_obj_pos"][seed],
                           [*wxyz[1:], wxyz[0]], r["start_hole_pos"][seed], r["start_goal_pos_obs_noise"][seed])
        obs0_err = float(np.abs(obs - r["start_obs0"][seed]).max()) if cond == "nominal" else None
    else:
        obs = env.reset()
    hist = None
    t0 = time.time()
    info = {"successes": 0, "reason": "max_steps", "steps": 0}
    best = 1e9
    for _ in range(MAX_STEPS):
        x = torch.from_numpy(obs)[None]
        if hist_len:  # explicit history (obs_utils.append_obs_history): [obs | f(t-1) | ... | f(t-K)],
            # f = (keypoints_rel_goal, keypoints_rel_palm, prev_action_targets); filled with f(t) at start
            feat = torch.cat([x[:, 125:137], x[:, 113:125], x[:, 58:87]], 1)
            if hist is None:
                hist = [feat] * hist_len
            x = torch.cat([x] + hist, 1)
            hist = [feat] + hist[:-1]
        obs, done, info = env.step(pol(x).numpy()[0])
        best = min(best, info["goal_dist"])
        if done:
            break
    return {"seed": seed, "steps": info["steps"], "successes": info["successes"], "reason": info["reason"] or "max_steps",
            "min_goal_dist": best, "wall_s": time.time() - t0, "obs0_err": obs0_err}


def parse_phys(items):
    """['hull=1', 'substeps=8'] -> {'hull': True, 'substeps': 8}, typed by PhysicsCfg's defaults."""
    import dataclasses
    from superdex_eval.env import PhysicsCfg
    types = {f.name: type(f.default) for f in dataclasses.fields(PhysicsCfg)}
    out = {}
    for it in items:
        k, v = it.split("=", 1)
        if k not in types:
            raise SystemExit(f"unknown PhysicsCfg field {k!r}; choose from {sorted(types)}")
        out[k] = v.lower() in ("1", "true", "yes") if types[k] is bool else types[k](v)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cond", default="train", choices=list(CONDS))
    ap.add_argument("--episodes", type=int, default=64)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--threads", type=int, default=1, help="SuperDex worker threads per episode process")
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--phys", action="append", default=[], metavar="KEY=VALUE",
                    help="override a PhysicsCfg field (ablations), e.g. --phys hull=1 --phys substeps=8")
    ap.add_argument("--ref", default=None, help="Isaac start states (sim2sim isaac_ref_*.npz): episode i starts "
                    "from recorded start seed0+i instead of a freshly sampled one")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    phys = parse_phys(args.phys)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    eps = []
    if args.out.exists():  # resume (e.g. after preemption): keep finished episodes of the same run
        prev = json.loads(args.out.read_text())
        if prev.get("ckpt") == args.ckpt and prev.get("cond") == args.cond and prev.get("phys", {}) == phys \
                and prev.get("ref") == args.ref:
            eps = prev["episodes"]
            print(f"resuming: {len(eps)} episodes already done")
    done_seeds = {e["seed"] for e in eps}
    jobs = [(args.ckpt, args.seed0 + i, args.cond, args.threads, phys, args.ref) for i in range(args.episodes)
            if args.seed0 + i not in done_seeds]
    with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_episode, jobs):
            eps.append(r)
            print(f"[{len(eps)}/{args.episodes}] seed {r['seed']}: {r['reason']} after {r['steps']} steps, "
                  f"successes {r['successes']}, min goal dist {r['min_goal_dist']:.3f} m ({r['wall_s']:.0f}s)", flush=True)
            args.out.write_text(json.dumps({"ckpt": args.ckpt, "cond": args.cond, "phys": phys, "ref": args.ref, "episodes": eps}, indent=1))
    valid = [e for e in eps if e["steps"] >= MIN_STEPS or e["successes"] >= 2]
    valid = [e for e in valid if e["reason"] != "max_steps"]
    sr = sum(e["successes"] >= 2 for e in valid) / max(len(valid), 1)
    summary = {"ckpt": args.ckpt, "cond": args.cond, "phys": phys, "ref": args.ref, "n_valid": len(valid), "n_total": len(eps),
               "success_rate": sr, "mean_goal_ratio": sum(e["successes"] / 2 for e in valid) / max(len(valid), 1),
               "episodes": sorted(eps, key=lambda e: e["seed"])}
    args.out.write_text(json.dumps(summary, indent=1))
    print(f"SUCCESS RATE {sr*100:.1f}% (n={len(valid)}/{len(eps)})  -> {args.out}")


if __name__ == "__main__":
    main()
