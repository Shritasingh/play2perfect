"""Why do Isaac-trained tight_insertion policies fail in SuperDex but work in MuJoCo? Three diagnostics.

  track   Joint tracking without contact. Replays the joint-target sequence of a MuJoCo rollout with peg, hole
          and table moved away and compares joint trajectories with MuJoCo's free-space replay. Also compares
          the torque SuperDex's pose controller applies with Isaac's PD law tau = kp (q* - q) - kd qd.
  replay  Open-loop replay of a MuJoCo rollout's actions in SuperDex from the same initial state (same seed).
          Reports when joints / peg first diverge relative to the first hand-peg contact.
  fail    Runs the policy in SuperDex on given seeds and logs peg height, hand-peg contact force and goal
          distance to classify failures: never grasped / never lifted / lifted and dropped / held but stalled.

MuJoCo references come from mujoco_eval/dump_rollout.py (run in the MuJoCo venv).

    python superdex_eval/diagnose.py track  --ref ~/16831/p2p_results/diag/mujoco --out ~/16831/p2p_results/diag
    python superdex_eval/diagnose.py replay --ref ~/16831/p2p_results/diag/mujoco --out ~/16831/p2p_results/diag
    python superdex_eval/diagnose.py fail --ckpt <ckpt> --seeds 1002 1003 --out ~/16831/p2p_results/diag
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

GROUPS = {"arm": slice(0, 7), "thumb": slice(7, 12), "fingers": slice(12, 29)}
FAR = np.array([5.0, 5.0, 0.5])
PEG_REST_Z = 0.54          # peg lying on the table
LIFT_Z = PEG_REST_Z + 0.03
TOUCH_N = 0.05             # hand-peg contact force threshold [N]


# ---------------------------------------------------------------------------------------------- helpers
def make_env(seed, **kw):
    import superdex.physics as sdp
    from superdex_eval.env import PegInsertEnv
    env = PegInsertEnv(seed=seed, threads=2, **kw)
    acts = []
    env.scene.for_each_actor(lambda a: acts.append(a))
    env.robot_links = [a for a in acts if a.get_name().startswith("kuka_sharpa/")]
    env.peg.register_query(sdp.QueryType.TOTAL_CONTACT_FORCE)
    env.robot.register_query(sdp.QueryType.ARTICULATED_CONTROLLER_FORCE)
    return env


def hand_force(env):
    """Magnitude of the total contact force the robot exerts on the peg [N]."""
    f = sum(np.asarray(env.peg.get_contact_force_from_actor_world(a), float) for a in env.robot_links)
    return float(np.linalg.norm(f))


def ctrl_torque(env):
    return np.asarray(env.robot.get_articulated_controller_force(), float)[env.canon_from_sd]


def first(mask):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def load_refs(ref_dir):
    return {int(p.stem[4:]): dict(np.load(p)) for p in sorted(Path(ref_dir).glob("seed*.npz"))}


# ---------------------------------------------------------------------------------------------- track
def track_one(args):
    seed, ref = args
    from superdex_eval.env import GAINS, _tf
    env = make_env(seed)
    env.reset()
    env.table.set_root_transform(_tf(FAR + [0, 0, -5.0]))
    for a in env.hole:
        a.set_root_transform(_tf(FAR + [2.0, 0, 0]))
    kp, kd = GAINS[:, 0], GAINS[:, 1]
    q_l, qd_l, tau_l, tau_pd_l = [], [], [], []
    for T in ref["targets"]:
        env.peg.set_root_transform(_tf(FAR))
        env.peg.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        env.targets = T
        env.robot.set_articulated_target_pose(T[env.sd_from_canon].tolist())
        for _ in range(env.phys.substeps):
            env.scene.step(1.0 / 60 / env.phys.substeps)
        q, qd = env._joint_state()
        q_l.append(q), qd_l.append(qd), tau_l.append(ctrl_torque(env))
        tau_pd_l.append(np.clip(kp * (T - q) - kd * qd, -env.effort, env.effort))
    q, tau, tau_pd = np.array(q_l), np.array(tau_l), np.array(tau_pd_l)
    T, q_mj = ref["targets"], ref["q_free"]
    out = {"seed": seed}
    for g, s in GROUPS.items():
        out[g] = {
            "rms_sd_vs_mj_rad": float(np.sqrt(np.mean((q[:, s] - q_mj[:, s]) ** 2))),
            "max_sd_vs_mj_rad": float(np.abs(q[:, s] - q_mj[:, s]).max()),
            "rms_track_err_sd_rad": float(np.sqrt(np.mean((q[:, s] - T[:, s]) ** 2))),
            "rms_track_err_mj_rad": float(np.sqrt(np.mean((q_mj[:, s] - T[:, s]) ** 2))),
            # least-squares gain of SuperDex's controller torque against the PD law (1.0 = same law)
            "torque_gain_vs_pd": float(np.sum(tau[:, s] * tau_pd[:, s]) / max(np.sum(tau_pd[:, s] ** 2), 1e-12)),
            "torque_corr_vs_pd": float(np.corrcoef(tau[:, s].ravel(), tau_pd[:, s].ravel())[0, 1]),
        }
    np.savez_compressed(OUT / "track" / f"seed{seed}.npz", q_sd=q, q_mj=q_mj, targets=T, tau=tau, tau_pd=tau_pd)
    return out


# ---------------------------------------------------------------------------------------------- replay
def replay_one(args):
    seed, ref = args
    env = make_env(seed)
    obs0 = env.reset()
    q_l, peg_l, f_l = [], [], []
    for a in ref["action"]:
        env.step(a)
        q_l.append(env._joint_state()[0])
        peg_l.append(env._pose(env.peg, "peg")[0])
        f_l.append(hand_force(env))
    q, peg, f = np.array(q_l), np.array(peg_l), np.array(f_l)
    dq = {g: np.abs(q[:, s] - ref["q"][:, s]).max(1) for g, s in GROUPS.items()}
    dpeg = np.linalg.norm(peg - ref["peg_pos"], axis=1)
    out = {"seed": seed, "steps": len(q), "obs0_max_diff": float(np.abs(obs0 - ref["obs"][0]).max()),
           "first_contact_mj": first(ref["touch"]), "first_contact_sd": first(f > TOUCH_N),
           "first_lift_mj": first(ref["peg_pos"][:, 2] > LIFT_Z), "first_lift_sd": first(peg[:, 2] > LIFT_Z),
           "peg_max_lift_sd_m": float(peg[:, 2].max() - PEG_REST_Z),
           "peg_max_lift_mj_m": float(ref["peg_pos"][:, 2].max() - PEG_REST_Z)}
    for g in GROUPS:
        out[f"first_{g}_dev_1deg"] = first(dq[g] > np.deg2rad(1))
        out[f"first_{g}_dev_5deg"] = first(dq[g] > np.deg2rad(5))
    out["first_peg_dev_5mm"] = first(dpeg > 0.005)
    out["first_peg_dev_2cm"] = first(dpeg > 0.02)
    np.savez_compressed(OUT / "replay" / f"seed{seed}.npz", q_sd=q, q_mj=ref["q"], peg_sd=peg, peg_mj=ref["peg_pos"],
                        force_sd=f, touch_mj=ref["touch"])
    return out


# ---------------------------------------------------------------------------------------------- fail
def fail_one(args):
    seed, ckpt = args
    import torch
    torch.set_num_threads(1)
    from superdex_eval.env import GOALS_REL, quat_to_mat
    from superdex_eval.policy import SapgLstmPolicy
    from superdex_eval.run_eval import MAX_STEPS
    env = make_env(seed)
    pol = SapgLstmPolicy.load(ckpt)
    hist_len = (pol.obs_dim - 140) // 53
    obs, hist = env.reset(), None
    rec = {k: [] for k in ("peg", "force", "goal_dist", "successes", "palm_peg", "tilt_deg")}
    info = {"reason": None, "successes": 0}
    with torch.inference_mode():
        for _ in range(MAX_STEPS):
            x = torch.from_numpy(obs)[None]
            if hist_len:
                feat = torch.cat([x[:, 125:137], x[:, 113:125], x[:, 58:87]], 1)
                if hist is None:
                    hist = [feat] * hist_len
                x = torch.cat([x] + hist, 1)
                hist = [feat] + hist[:-1]
            obs, done, info = env.step(pol(x).numpy()[0])
            po, qo = env._pose(env.peg, "peg")
            p7, q7 = env._pose(env.link7, "palm")
            R = quat_to_mat(qo).T @ env.goal_R       # rotation between peg and goal orientation
            rec["peg"].append(po)
            rec["force"].append(hand_force(env))
            rec["goal_dist"].append(info["goal_dist"])
            rec["successes"].append(info["successes"])
            rec["palm_peg"].append(float(np.linalg.norm(po - p7)))
            rec["tilt_deg"].append(float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))))
            if done:
                break
    r = {k: np.asarray(v) for k, v in rec.items()}
    z, f = r["peg"][:, 2], r["force"]
    touched, lifted = f > TOUCH_N, z > LIFT_Z
    lift_steps = np.flatnonzero(lifted)
    dropped = bool(len(lift_steps) and (z[lift_steps[0]:] < PEG_REST_Z + 0.01).any())
    if info["successes"] >= 2:
        mode = "success"
    elif not touched.any():
        mode = "never touched"
    elif not lifted.any():
        mode = "touched, never lifted"
    elif dropped:
        mode = "lifted, then dropped"
    elif info["successes"] == 1:
        mode = "held, reached pre-insert, stalled"
    else:
        mode = "held, never reached pre-insert"
    held = touched & lifted
    out = {"seed": seed, "reason": info["reason"], "successes": info["successes"], "steps": len(z), "mode": mode,
           "first_touch": first(touched), "first_lift": first(lifted), "max_lift_m": float(z.max() - PEG_REST_Z),
           "frac_steps_held": float(held.mean()),
           "median_hand_force_held_N": float(np.median(f[held])) if held.any() else None,
           "p95_hand_force_N": float(np.percentile(f, 95)),
           "min_goal_dist_m": float(r["goal_dist"].min()),
           "tilt_at_closest_deg": float(r["tilt_deg"][r["goal_dist"].argmin()])}
    np.savez_compressed(OUT / "fail" / f"seed{seed}.npz", **r)
    return out


# ---------------------------------------------------------------------------------------------- main
def summarize(rows, keys):
    agg = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        agg[k] = float(np.mean(vals)) if vals else None
    return agg


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["track", "replay", "fail"])
    ap.add_argument("--ref", type=Path, help="MuJoCo rollouts from mujoco_eval/dump_rollout.py (track, replay)")
    ap.add_argument("--ckpt", help="policy checkpoint (fail)")
    ap.add_argument("--seeds", type=int, nargs="*", help="seeds (fail; default: all refs)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    OUT = args.out
    (OUT / args.test).mkdir(parents=True, exist_ok=True)
    os.environ["DIAG_OUT"] = str(OUT)

    if args.test == "fail":
        jobs, fn = [(s, os.path.expanduser(args.ckpt)) for s in args.seeds], fail_one
    else:
        refs = load_refs(args.ref)
        jobs, fn = list(refs.items()), (track_one if args.test == "track" else replay_one)
    with mp.get_context("spawn").Pool(min(args.workers, len(jobs)), initializer=_init, initargs=(str(OUT),),
                                      maxtasksperchild=1) as pool:
        rows = []
        for r in pool.imap_unordered(fn, jobs):
            rows.append(r)
            print(json.dumps(r), flush=True)
    rows.sort(key=lambda r: r["seed"])
    (OUT / f"{args.test}.json").write_text(json.dumps(rows, indent=1))
    if args.test == "fail":
        from collections import Counter
        modes = Counter(r["mode"] for r in rows)
        print("\nFAILURE MODES:", ", ".join(f"{k}: {v}" for k, v in modes.most_common()))
        for m in modes:
            sub = [r for r in rows if r["mode"] == m]
            print(m, json.dumps(summarize(sub, ["first_touch", "first_lift", "max_lift_m", "frac_steps_held",
                                                "median_hand_force_held_N", "p95_hand_force_N",
                                                "min_goal_dist_m", "tilt_at_closest_deg"])))
    elif args.test == "track":
        print("\nTRACKING (mean over seeds):")
        for g in GROUPS:
            print(g, json.dumps(summarize([r[g] for r in rows], list(rows[0][g]))))
    else:
        print("\nREPLAY (per seed): see", OUT / "replay.json")


def _init(out):
    global OUT
    OUT = Path(out)


if __name__ == "__main__":
    main()
