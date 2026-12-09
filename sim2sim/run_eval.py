"""Closed-loop sim2sim eval: replay Isaac's recorded start states in another simulator.

    .venv_sim2sim/bin/python sim2sim/run_eval.py --backend mujoco \
        --ref results/sim2sim/isaac_ref_tight_insertion_n1024_s0.npz

Scoring is eval_offline's: each start is one first-episode trial; trials whose
episode ends within 100 policy steps are "bad init" and excluded; success =
reached both subgoals (pre-insert, final); retract = fingers cleared with the peg
still seated. Paired stats are computed on trials valid in both simulators.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def make_backend(name, canon_names, B, cfg):
    if name == "mujoco":
        from sim2sim.mujoco_backend import MujocoBatch, kuka_sharpa_gains
        return MujocoBatch(canon_names, kuka_sharpa_gains(), B, cfg)
    if name == "superdex":
        from sim2sim.superdex_backend import SuperdexBatch
        from sim2sim.mujoco_backend import kuka_sharpa_gains
        return SuperdexBatch(canon_names, kuka_sharpa_gains(), B, cfg)
    raise ValueError(name)


def run_chunk(job):
    try:
        return _run_chunk(job)
    except Exception:
        import traceback
        raise RuntimeError("worker failed:\n" + traceback.format_exc()) from None


def _run_chunk(job):
    import torch
    torch.set_num_threads(1)
    from sim2sim.policy import SapgLstmPolicy
    from sim2sim.task_core import RefConstants, TaskCore

    ref = np.load(job["ref"])
    C = RefConstants.from_ref(ref)
    perm = ref["const_perm_lab_to_canon"]
    all_ids = np.array(job["ids"])
    B = min(job["batch"], len(all_ids))
    be = make_backend(job["backend"], C.canon_names, B, job["cfg"])  # built once, reused per sub-batch
    pol = SapgLstmPolicy(job["ckpt"])
    out = {k: [] for k in ("ids", "done", "steps", "successes", "retract", "term", "unstable", "obs0_err")}
    if job.get("save_traj"):
        out["traj"] = []
    for start in range(0, len(all_ids), B):
        real = all_ids[start:start + B]
        nb = len(real)
        ids = np.concatenate([real, np.repeat(real[-1:], B - nb)])  # pad a short last sub-batch
        T = TaskCore(C, B)
        q0 = ref["start_joint_pos_lab"][ids][:, perm].astype(np.float64)
        qd0 = ref["start_joint_vel_lab"][ids][:, perm].astype(np.float64)
        for b, i in enumerate(ids):
            be.set_start(b, q0[b], qd0[b], ref["start_obj_pos"][i].astype(np.float64),
                         ref["start_obj_quat_wxyz"][i].astype(np.float64),
                         ref["start_hole_pos"][i].astype(np.float64), ref["start_hole_quat_wxyz"][i].astype(np.float64))
            T.reset(b, q0[b], ref["start_hole_pos"][i], ref["start_hole_quat_wxyz"][i], ref["start_goal_pos_obs_noise"][i])
        T.done[nb:] = True  # padding slots never run
        pol.reset(B)
        s = be.state()
        obs = T.obs(s)
        obs0_err = np.abs(obs - ref["start_obs0"][ids]).max(1)
        traj = [] if job.get("save_traj") else None
        for _ in range(job["max_steps"]):
            if T.done.all():
                break
            a = pol.act(torch.from_numpy(obs).float()).numpy().astype(np.float64)
            tgt = T.targets(a)
            be.step(tgt, ~T.done)
            s = be.state()
            bad = be.unstable & ~T.done
            if bad.any():  # simulator failure: end the trial, excluded from scoring
                T.term[bad] = 4
                T.done[bad] = True
            T.post_step(s)
            obs = T.obs(s)
            if traj is not None:
                traj.append(np.concatenate([s.obj, s.palm], 1)[:nb])
        for key, v in (("ids", real), ("done", T.done[:nb]), ("steps", T.steps[:nb]),
                       ("successes", T.successes[:nb]), ("retract", T.retract_ok[:nb]), ("term", T.term[:nb]),
                       ("unstable", be.unstable[:nb]), ("obs0_err", obs0_err[:nb])):
            out[key].extend(np.asarray(v).tolist())
        if traj is not None:
            out["traj"].extend(np.stack(traj, 1).tolist())
    return out


def summarize(ref, res, ref_path, min_steps=100):
    n = len(res["ids"])
    ids = np.array(res["ids"])
    done = np.array(res["done"]); steps = np.array(res["steps"]); succ = np.array(res["successes"])
    retract = np.array(res["retract"]); unstable = np.array(res["unstable"])
    valid = done & (steps >= min_steps) & ~unstable
    full = succ >= 2
    nv = int(valid.sum())
    iv = ref["res_valid"][ids]; ifull = ref["res_full"][ids]
    both = valid & iv
    nb = int(both.sum())
    term = np.array(res["term"])
    fail = valid & ~full
    s = dict(
        n_trials=n, n_valid=nv, n_bad_init=int((done & ~unstable).sum()) - nv, n_not_done=int((~done).sum()),
        n_unstable=int(unstable.sum()),
        success_rate=float(full[valid].mean()) if nv else 0.0,
        preinsert_rate=float((succ >= 1)[valid].mean()) if nv else 0.0,
        retract_rate=float(retract[valid].mean()) if nv else 0.0,
        fail_fall=float((fail & (term == 0)).sum() / max(nv, 1)),
        fail_hand_far=float((fail & (term == 2)).sum() / max(nv, 1)),
        fail_timeout_no_preinsert=float((fail & (term == 3) & (succ == 0)).sum() / max(nv, 1)),
        fail_timeout_after_preinsert=float((fail & (term == 3) & (succ >= 1)).sum() / max(nv, 1)),
        isaac_success_rate_same_starts=float(ifull[iv].mean()) if iv.any() else 0.0,
        n_valid_both=nb,
        paired_isaac_success=float(ifull[both].mean()) if nb else 0.0,
        paired_sim_success=float(full[both].mean()) if nb else 0.0,
        paired_both_success=int((ifull & full)[both].sum()),
        paired_isaac_only=int((ifull & ~full)[both].sum()),
        paired_sim_only=int((~ifull & full)[both].sum()),
        paired_both_fail=int((~ifull & ~full)[both].sum()),
        obs0_err_median=float(np.median(res["obs0_err"])),
    )
    # Clean starts: the peg does not begin interpenetrating anything (see clean_starts.py).
    # Primary sim2sim comparison: paired over clean starts valid in both simulators.
    pen_path = Path(ref_path).with_suffix(".penetration.npy")
    if pen_path.exists():
        from math import comb
        clean = np.load(pen_path)[ids] < 1e-4
        cb = both & clean
        a_ = int((ifull & ~full)[cb].sum()); b_ = int((~ifull & full)[cb].sum())
        k, m = min(a_, b_), a_ + b_
        p = min(1.0, 2 * sum(comb(m, j) for j in range(k + 1)) / 2 ** m) if m else 1.0  # exact McNemar
        cv = valid & clean
        s.update(
            clean_n=int(clean.sum()), clean_n_valid=int(cv.sum()),
            clean_success_rate=float(full[cv].mean()) if cv.any() else 0.0,
            clean_preinsert_rate=float((succ >= 1)[cv].mean()) if cv.any() else 0.0,
            clean_fail_fall=float((fail & clean & (term == 0)).sum() / max(cv.sum(), 1)),
            clean_fail_hand_far=float((fail & clean & (term == 2)).sum() / max(cv.sum(), 1)),
            clean_fail_timeout=float((fail & clean & (term == 3)).sum() / max(cv.sum(), 1)),
            clean_isaac_success_rate=float(ifull[iv & clean].mean()) if (iv & clean).any() else 0.0,
            clean_n_valid_both=int(cb.sum()),
            clean_paired_isaac_success=float(ifull[cb].mean()) if cb.any() else 0.0,
            clean_paired_sim_success=float(full[cb].mean()) if cb.any() else 0.0,
            clean_paired_isaac_only=a_, clean_paired_sim_only=b_, clean_mcnemar_p=p,
        )
    return s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="mujoco")
    p.add_argument("--ref", required=True)
    p.add_argument("--ckpt", default=str(REPO / "pretrained_assembly/tight_insertion/model.pth"))
    p.add_argument("--n", type=int, default=None, help="first n starts (default all)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=20)
    p.add_argument("--max-steps", type=int, default=3000)
    p.add_argument("--cfg", default="{}", help="JSON backend overrides")
    p.add_argument("--tag", default="main")
    p.add_argument("--save-traj", action="store_true")
    p.add_argument("--rescore", default=None, help="recompute the summary of an existing result JSON")
    a = p.parse_args()
    if a.rescore:
        res = json.loads(Path(a.rescore).read_text())
        old = res["summary"]
        s = summarize(np.load(old["ref"]), res["per_trial"], old["ref"])
        s.update({k: old[k] for k in ("backend", "tag", "cfg", "ref", "wall_s")})
        res["summary"] = s
        Path(a.rescore).write_text(json.dumps(res))
        print("RESULT_JSON " + json.dumps(s))
        return
    ref = np.load(a.ref)
    N = len(ref["start_obj_pos"]) if a.n is None else a.n
    cfg = json.loads(a.cfg)
    # one job per worker (contiguous id ranges), each reusing its backend across sub-batches of --batch
    per = -(-N // a.workers)
    jobs = [dict(backend=a.backend, ref=a.ref, ckpt=a.ckpt, ids=list(range(i, min(i + per, N))), batch=a.batch,
                 cfg=cfg, max_steps=a.max_steps, save_traj=a.save_traj) for i in range(0, N, per)]
    t0 = time.time()
    merged = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(run_chunk, jobs)):
            for key, v in r.items():
                merged.setdefault(key, []).extend(v)
            print(f"[{time.time() - t0:7.1f}s] chunk {k + 1}/{len(jobs)} done", flush=True)
    s = summarize(ref, merged, a.ref)
    s.update(backend=a.backend, tag=a.tag, cfg=cfg, ref=a.ref, wall_s=round(time.time() - t0, 1))
    out = Path(a.ref).with_name(f"{a.backend}_{a.tag}_{Path(a.ref).stem}.json")
    out.write_text(json.dumps(dict(summary=s, per_trial={k: v for k, v in merged.items() if k != "traj"}), indent=None))
    if a.save_traj:
        np.save(out.with_suffix(".traj.npy"), np.array(merged["traj"], dtype=object), allow_pickle=True)
    print("RESULT_JSON " + json.dumps(s), flush=True)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
