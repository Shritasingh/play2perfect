"""Record MuJoCo reference rollouts for the SuperDex diagnostics (superdex_eval/diagnose.py).

For each seed, runs the policy (nominal condition) and saves per policy step: action, joint targets, joint
positions, peg pose, fingertip pad positions and whether any hand geom touches the peg. Then replays the same
joint-target sequence with the peg, hole and table moved out of reach ("free space") and saves the joint
positions, so joint tracking can be compared between simulators without contact.

    python mujoco_eval/dump_rollout.py --ckpt pretrained_assembly/tight_insertion/model.pth \
        --seeds 1001 1002 --out ~/16831/p2p_results/diag/mujoco
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from mujoco_eval.env import DECIMATION, PegInsertEnv  # noqa: E402
from superdex_eval.policy import SapgLstmPolicy  # noqa: E402
from superdex_eval.run_eval import MAX_STEPS  # noqa: E402

FAR = np.array([5.0, 5.0, 0.5])


def physics_step(env):
    for _ in range(DECIMATION):
        mujoco.mj_step(env.model, env.data, nstep=env.phys.substeps)


def hand_touches_peg(env):
    m, d = env.model, env.data
    peg, robot_root = env.peg_body, m.body_rootid[env.link7]
    for i in range(d.ncon):
        b1, b2 = m.geom_bodyid[d.contact[i].geom1], m.geom_bodyid[d.contact[i].geom2]
        if (b1 == peg) != (b2 == peg) and m.body_rootid[b2 if b1 == peg else b1] == robot_root:
            return True
    return False


def rollout(pol, seed):
    env = PegInsertEnv(seed=seed)
    pol.reset()
    hist_len = (pol.obs_dim - 140) // 53
    obs, hist = env.reset(), None
    rec = {k: [] for k in ("obs", "action", "targets", "q", "peg_pos", "peg_quat", "tips", "touch", "successes")}
    q0, _ = env._joint_state()
    rec_q0 = q0.copy()
    with torch.inference_mode():
        for _ in range(MAX_STEPS):
            x = torch.from_numpy(obs)[None]
            if hist_len:
                feat = torch.cat([x[:, 125:137], x[:, 113:125], x[:, 58:87]], 1)
                if hist is None:
                    hist = [feat] * hist_len
                x = torch.cat([x] + hist, 1)
                hist = [feat] + hist[:-1]
            a = pol(x).numpy()[0]
            rec["obs"].append(obs)
            obs, done, info = env.step(a)
            rec["action"].append(a)
            rec["targets"].append(env.targets.copy())
            rec["q"].append(env._joint_state()[0])
            po, qo = env._pose(env.peg_body, "peg")
            rec["peg_pos"].append(po)
            rec["peg_quat"].append(qo)
            rec["tips"].append(np.array([env.data.xpos[b] for b in env.tip_bodies]))
            rec["touch"].append(hand_touches_peg(env))
            rec["successes"].append(info["successes"])
            if done:
                break
    out = {k: np.asarray(v) for k, v in rec.items()}
    out["q0"], out["reason"] = rec_q0, np.array(info["reason"] or "max_steps")
    return out


def free_space(seed, targets):
    """Replay the joint targets with peg, hole and table out of reach; return joint positions per step."""
    env = PegInsertEnv(seed=seed)
    env.reset()
    m, d = env.model, env.data
    table = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
    m.geom_pos[table] = FAR + [0, 0, -5.0]
    d.mocap_pos[env.hole_mocap] = FAR + [2.0, 0, 0]
    qs = []
    for t in targets:
        d.qpos[env.peg_q:env.peg_q + 3] = FAR
        d.qvel[env.peg_v:env.peg_v + 6] = 0.0
        env.targets = t
        d.ctrl[env.aid] = t
        physics_step(env)
        qs.append(env._joint_state()[0])
    return np.asarray(qs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    pol = SapgLstmPolicy.load(os.path.expanduser(args.ckpt))
    for s in args.seeds:
        r = rollout(pol, s)
        r["q_free"] = free_space(s, r["targets"])
        touch = np.flatnonzero(r["touch"])
        np.savez_compressed(args.out / f"seed{s}.npz", **r)
        print(f"seed {s}: {r['reason']} after {len(r['action'])} steps, first hand-peg contact at step "
              f"{touch[0] if len(touch) else None}", flush=True)


if __name__ == "__main__":
    main()
