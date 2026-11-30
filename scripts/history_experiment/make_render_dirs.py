"""Pick episodes from two record_rollouts.py recordings and write Blender render inputs.

Selects envs where policy A fails and policy B succeeds (same initial scene, same seed),
then writes, per selected env and policy, a directory with plan.json + rollout_0.npz in
the format evaluation/blender_render_rollout.py reads.

    python scripts/history_experiment/make_render_dirs.py \
        --a rollouts_released.npz --a-name released \
        --b rollouts_hist12.npz   --b-name hist12 \
        --out renders/obsdelay10 --count 3
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def plan_for(problem: str, checkpoint: str, hole_pos, table_top, hold_end_s: float) -> dict:
    from evaluation.render_assembly_sequence import build_plan

    a = SimpleNamespace(
        robot="kuka_sharpa", problems=[problem], checkpoints=[checkpoint], policies_dir=None,
        hole_xy=[float(hole_pos[0]), float(hole_pos[1])], starts=[[0.0, -0.06, 0.0]],
        camera_eye=[0.85, -1.15, 0.70], camera_lookat=[-0.08, 0.18, 0.22], orbit_deg=0.0,
        width=1080, height=1080, max_steps=0, hold_end_s=hold_end_s, path_tracing=False,
        record_only=True, insertion_tolerance=None, spp=64,
    )
    plan = build_plan(a)
    # Use the recorded per-env scene (table height is randomized per env).
    plan["hole_pos"] = [float(v) for v in hole_pos]
    plan["table_top"] = float(table_top)
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="recording of the policy that should FAIL")
    ap.add_argument("--b", required=True, help="recording of the policy that should SUCCEED")
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--a-ckpt", default="", help="only stored in plan.json")
    ap.add_argument("--b-ckpt", default="")
    ap.add_argument("--problem", default="tight_insertion")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--min-steps", type=int, default=100, help="skip unstable inits")
    ap.add_argument("--envs", type=int, nargs="*", default=None, help="explicit env ids instead")
    args = ap.parse_args()

    A, B = np.load(args.a), np.load(args.b)
    # Same seed -> same initial scene; check before comparing episodes.
    same = (np.allclose(A["object_pos"][:, 0], B["object_pos"][:, 0], atol=1e-4)
            & np.allclose(A["hole_pos"], B["hole_pos"], atol=1e-5)
            & np.allclose(A["table_top"], B["table_top"], atol=1e-5))
    print(f"initial scenes identical across recordings: {same}")
    if not same:
        d = np.abs(A["object_pos"][:, 0] - B["object_pos"][:, 0]).max()
        print(f"  max initial object-position difference: {d:.4f} m")

    n = len(A["success"])
    print(f"{args.a_name}: success {A['success'].mean():.1%}   {args.b_name}: success {B['success'].mean():.1%}  (n={n})")
    cand = [i for i in range(n) if not A["success"][i] and B["success"][i]
            and A["length"][i] >= args.min_steps and B["length"][i] >= args.min_steps]
    print(f"{len(cand)} envs where {args.a_name} fails and {args.b_name} succeeds: {cand}")
    # Prefer clips where B finishes reasonably quickly (shorter, clearer video).
    cand.sort(key=lambda i: int(B["length"][i]))
    picks = args.envs if args.envs else cand[: args.count]

    out = Path(args.out)
    rows = []
    for i in picks:
        for name, R, ckpt in ((args.a_name, A, args.a_ckpt), (args.b_name, B, args.b_ckpt)):
            d = out / f"env{i:03d}_{name}"
            d.mkdir(parents=True, exist_ok=True)
            T = int(R["length"][i])
            np.savez_compressed(
                d / "rollout_0.npz", body_names=R["body_names"],
                body_pos=R["body_pos"][i, :T], body_quat=R["body_quat"][i, :T],
                object_pos=R["object_pos"][i, :T], object_quat=R["object_quat"][i, :T],
            )
            plan = plan_for(args.problem, ckpt or "unused", R["hole_pos"][i], R["table_top"][i], 1.0)
            plan["episode"] = {"env": int(i), "policy": name, "steps": T,
                               "success": bool(R["success"][i]), "goals": int(R["goals"][i])}
            (d / "plan.json").write_text(json.dumps(plan, indent=1))
            rows.append((i, name, T, bool(R["success"][i]), int(R["goals"][i])))
    for r in rows:
        print(f"env {r[0]:3d}  {r[1]:10s} steps={r[2]:5d}  success={r[3]}  goals={r[4]}")
    print(f"wrote render dirs under {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
