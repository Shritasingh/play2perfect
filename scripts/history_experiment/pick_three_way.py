"""Pick episodes with a given fail/succeed pattern across policies recorded on the same
scenes, preferring short clips where the object is held steadily; write Blender render
dirs (same format as make_render_dirs.py).

    python scripts/history_experiment/pick_three_way.py \
        --rec released=.../rollouts_released.npz \
        --rec bptt32=.../rollouts_bptt32.npz \
        --rec hist12=.../rollouts_hist12.npz \
        --pattern FSS --out renders/obsdelay10_3way --count 1

--pattern has one letter per --rec: S = must succeed, F = must fail.
Jitter = fraction of steps, while the object is lifted, on which it rotates > 5 degrees.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_render_dirs import plan_for  # noqa: E402


def jitter(R, i: int) -> float:
    T = int(R["length"][i])
    q = R["object_quat"][i, :T].astype(np.float64)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    dot = np.abs((q[1:] * q[:-1]).sum(1)).clip(0, 1)
    ang = np.degrees(2 * np.arccos(dot))
    z = R["object_pos"][i, :T, 2]
    lifted = z[1:] > z[0] + 0.02
    a = ang[lifted] if lifted.sum() > 10 else ang
    return float((a > 5).mean())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", action="append", required=True, help="name=path.npz")
    ap.add_argument("--pattern", default=None, help="e.g. FSS (default: first fails, rest succeed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=3)
    ap.add_argument("--min-steps", type=int, default=100)
    ap.add_argument("--problem", default="tight_insertion")
    ap.add_argument("--envs", type=int, nargs="*", default=None)
    args = ap.parse_args()

    recs = [(r.split("=", 1)[0], np.load(r.split("=", 1)[1])) for r in args.rec]
    pattern = args.pattern or ("F" + "S" * (len(recs) - 1))
    assert len(pattern) == len(recs), "one pattern letter per --rec"
    a_name, A = recs[0]
    for name, R in recs[1:]:
        same = np.allclose(A["object_pos"][:, 0], R["object_pos"][:, 0], atol=1e-4) and \
            np.allclose(A["table_top"], R["table_top"], atol=1e-5)
        print(f"initial scenes identical ({a_name} vs {name}): {same}")
    n = len(A["success"])
    print("  ".join(f"{nm}: {R['success'].mean():.1%}" for nm, R in recs) + f"  (n={n})")

    cand = [i for i in range(n)
            if all(bool(R["success"][i]) == (c == "S") for c, (_, R) in zip(pattern, recs))
            and all(R["length"][i] >= args.min_steps for _, R in recs)]
    rows = []
    for i in cand:
        j = [jitter(R, i) for _, R in recs]
        js = float(np.mean([jj for jj, c in zip(j, pattern) if c == "S"] or [0.0]))
        maxlen = max(int(R["length"][i]) for _, R in recs)
        rows.append((js + maxlen / 3000, i, j, maxlen))  # steady first, then short
    rows.sort()
    print(f"{len(cand)} envs matching pattern {pattern} ({', '.join(nm for nm, _ in recs)})")
    print("env  " + "  ".join(f"{nm:>14s}" for nm, _ in recs) + "   (jitter %, steps)")
    for _, i, j, _m in rows[:15]:
        print(f"{i:3d}  " + "  ".join(f"{100*jj:5.1f}% {int(R['length'][i]):5d}st" for jj, (_, R) in zip(j, recs)))

    picks = args.envs if args.envs else [i for _, i, _, _ in rows[: args.count]]
    out = Path(args.out)
    for i in picks:
        for name, R in recs:
            d = out / f"env{i:03d}_{name}"
            d.mkdir(parents=True, exist_ok=True)
            T = int(R["length"][i])
            np.savez_compressed(
                d / "rollout_0.npz", body_names=R["body_names"],
                body_pos=R["body_pos"][i, :T], body_quat=R["body_quat"][i, :T],
                object_pos=R["object_pos"][i, :T], object_quat=R["object_quat"][i, :T],
            )
            plan = plan_for(args.problem, "unused", R["hole_pos"][i], R["table_top"][i], 1.0)
            plan["hole_quat"] = [float(v) for v in R["hole_quat"][i]]
            plan["episode"] = {"env": int(i), "policy": name, "steps": T,
                               "success": bool(R["success"][i]), "goals": int(R["goals"][i])}
            (d / "plan.json").write_text(json.dumps(plan, indent=1))
    print(f"picked {picks}; wrote render dirs under {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
