"""Horizontal bar charts (same style as scripts/history_experiment/plot_bars.py) for the zero-shot MuJoCo and
SuperDex evals: one figure per condition, plus the physics checks, plus a contact sheet per simulator.

    python superdex_eval/plot_bars.py [--results ~/16831/p2p_results] [--out ~/16831/p2p_results/plots]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts" / "history_experiment"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from plot_bars import plot_h  # noqa: E402  (Isaac figure style)

MIN_STEPS = 100
POLICIES = [("released", "Released", "#BC564B"), ("bptt32", "LSTM-32", "#2A6AA3"), ("hist12", "History\n(k=12)", "#D9A21B")]
CONDS = [  # (file suffix, title) - titles as in the Isaac plots where the condition is the same
    ("nominal", "Nominal (no delays, no noise)"),
    ("train", "Training conditions"),
    ("objdelay15", "Object-pose delay 0–9 → 0–14 steps"),
    ("objdelay20", "Object-pose delay 0–9 → 0–19 steps"),
    ("objnoise2x", "Object-pose noise 2× (2 cm, ±10°)"),
    ("objnoise3x", "Object-pose noise 3× (3 cm, ±15°)"),
    ("obsdelay6", "Observation delay 0–2 → 0–5 steps"),
    ("obsdelay10", "Observation delay 0–2 → 0–9 steps"),
    ("actdelay6", "Action delay 0–2 → 0–5 steps"),
]
CHECKS = {  # sim -> [(results subdir, title)], all at the nominal condition
    "superdex": [("superdex_ablate/fric", "Grip friction = Isaac (1.0)"),
                 ("superdex_ablate/hull", "Convex-hull robot collision"),
                 ("superdex_ablate/contact", "Stiffer contact, 480 Hz"),
                 ("superdex_ablate/clear", "Hole clearance 0.5 → 2 mm")],
    "mujoco": [("mujoco_ablate/clear", "Hole clearance 0.5 → 2 mm")],
}
SIM_NAME = {"superdex": "SuperDex", "mujoco": "MuJoCo"}


def load(f: Path):
    """success rate, successes, valid episodes (same exclusion rule as run_eval.py)."""
    eps = json.loads(f.read_text())["episodes"]
    valid = [e for e in eps if (e["steps"] >= MIN_STEPS or e["successes"] >= 2) and e["reason"] != "max_steps"]
    k = sum(e["successes"] >= 2 for e in valid)
    return k / max(len(valid), 1), k, len(valid)


def figure(d: Path, suffix: str, title: str, out: Path):
    files = [d / f"{p}_{suffix}.json" for p, _, _ in POLICIES]
    if not all(f.exists() and "success_rate" in json.loads(f.read_text()) for f in files):
        print("skip (not finished):", d.name, suffix)
        return None
    bars = [(label, col, *load(f)) for f, (p, label, col) in zip(files, POLICIES)]
    plot_h(bars, title, out)
    return out


def contact_sheet(pngs, out: Path, cols: int = 2):
    imgs = [plt.imread(p) for p in pngs]
    rows = (len(imgs) + cols - 1) // cols
    h = max(i.shape[0] for i in imgs) / 300
    w = max(i.shape[1] for i in imgs) / 300
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), dpi=300)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, im in zip(axes.ravel(), imgs):
        ax.imshow(im)
    fig.subplots_adjust(0, 0, 1, 1, 0.02, 0.02)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path.home() / "16831/p2p_results")
    ap.add_argument("--out", type=Path, default=Path.home() / "16831/p2p_results/plots")
    args = ap.parse_args()
    for sim, name in SIM_NAME.items():
        out = args.out / sim
        out.mkdir(parents=True, exist_ok=True)
        conds = [figure(args.results / sim, c, f"{name}: {t}", out / f"{i:02d}_{c}.png")
                 for i, (c, t) in enumerate(CONDS)]
        checks = [figure(args.results / d, "nominal", f"{name}: {t}", out / f"check_{Path(d).name}.png")
                  for d, t in CHECKS[sim]]
        conds, checks = [c for c in conds if c], [c for c in checks if c]
        contact_sheet(conds, out / "all_conditions.png")
        contact_sheet([conds[0]] + checks, out / "all_physics_checks.png")
        obj = [c for c in conds if "_obj" in c.name]
        if obj:
            contact_sheet(obj, out / "object_pose_conditions.png")
        for p in conds + checks:
            print(p)


if __name__ == "__main__":
    main()
