"""Aggregate red-teaming sweeps into results/redteam/summary.json.

Pools valid runs of the same (checkpoint, problem) across seeds (trial counts
add), attaches Wilson 95% intervals and variant geometry metadata, and computes
Spearman correlations between success and the two geometric distances.

Usage:
    python evaluation/redteam_analyze.py
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "results" / "redteam"


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load(path: Path):
    if not path.is_file():
        return []
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    latest = {}
    for r in rows:  # keep the last valid row per run_id
        if r.get("valid"):
            latest[r["run_id"]] = r
    return list(latest.values())


def pool(rows):
    """Pool runs sharing (ckpt, problem) across seeds."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["ckpt"], r["problem"])].append(r)
    out = []
    for (ck, pb), rs in groups.items():
        n = sum(r["n_first_episodes"] for r in rs)
        tot = sum(r["num_envs"] for r in rs)

        def w(key):
            vals = [(r.get(key), r["n_first_episodes"]) for r in rs if r.get(key) is not None]
            m = sum(nn for _, nn in vals)
            return sum(v * nn for v, nn in vals) / m if m else None

        k = sum(r["success_rate"] * r["n_first_episodes"] for r in rs)
        lo, hi = wilson(k, n)
        base = {kk: rs[0].get(kk) for kk in ("variant", "mass", "obs")}
        out.append(dict(
            base, ckpt=ck, problem=pb, seeds=sorted(r["seed"] for r in rs), n=n, num_envs_total=tot,
            bad_init_rate=(tot - n) / tot if tot else None,
            success=k / n if n else 0.0, ci=[lo, hi],
            preinsert=w("preinsert_rate"), goal_ratio=w("mean_goal_ratio"),
            fail_dropped=w("fail_dropped"), fail_no_progress=w("fail_timeout_no_progress"),
            fail_after_preinsert=w("fail_timeout_after_preinsert"),
            mean_success_len=w("mean_success_len"),
        ))
    return out


def spearman(xs, ys):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r

    if len(xs) < 3:
        return None
    rx, ry = rank(xs), rank(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


def main() -> None:
    meta = json.loads((REPO / "assets" / "urdf" / "redteam" / "variants.json").read_text())
    vmeta = {v["name"]: v for v in meta["variants"]}

    e1 = pool(load(RES / "e1.jsonl"))
    for r in e1:
        v = vmeta.get(r.get("variant"))
        if v:
            r.update({k: v[k] for k in ("level", "label", "description", "d_task_mm", "d_play_mm",
                                         "d_task_rel", "d_play_rel", "min_cross_mm", "mass_density_g",
                                         "volume_cm3", "length")})
    main_set = [r for r in e1 if r["ckpt"] == "tight_insertion" and r.get("mass") == "density"
                and r.get("obs") == "honest" and r.get("level")]
    corr = dict(
        n=len(main_set),
        success_vs_d_task=spearman([r["d_task_rel"] for r in main_set], [r["success"] for r in main_set]),
        success_vs_d_play=spearman([r["d_play_rel"] for r in main_set], [r["success"] for r in main_set]),
        success_vs_min_cross=spearman([r["min_cross_mm"] for r in main_set], [r["success"] for r in main_set]),
        preinsert_vs_min_cross=spearman([r["min_cross_mm"] for r in main_set], [r["preinsert"] for r in main_set]),
    )
    play_set = [r for r in e1 if r["ckpt"] == "play_only" and r.get("level")]
    corr["playonly_preinsert_vs_d_play"] = spearman([r["d_play_rel"] for r in play_set],
                                                    [r["preinsert"] for r in play_set])
    # Does the finetuned policy's object-handling (reaching pre-insert) track the
    # play-only policy's, variant by variant?
    pairs = []
    by = {(r["ckpt"], r["variant"]): r for r in e1 if r.get("mass") == "density" and r.get("obs") == "honest"}
    for name in vmeta:
        a, b = by.get(("tight_insertion", name)), by.get(("play_only", name))
        if a and b:
            pairs.append((b["preinsert"], a["preinsert"], a["success"]))
    corr["finetuned_preinsert_vs_playonly_preinsert"] = spearman([p[0] for p in pairs], [p[1] for p in pairs])
    corr["finetuned_success_vs_playonly_preinsert"] = spearman([p[0] for p in pairs], [p[2] for p in pairs])

    e2 = pool(load(RES / "e2.jsonl"))
    summary = dict(reference=meta["reference"], variants=meta["variants"], e1=e1, e1_correlations=corr, e2=e2)
    (RES / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"e1 groups={len(e1)}  e2 groups={len(e2)}  -> {RES / 'summary.json'}")
    print(json.dumps(corr, indent=1))


if __name__ == "__main__":
    main()
