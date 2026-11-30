"""One bar chart per perturbation condition: released vs bptt32_long vs hist12_long.

Small figures for packing several per slide; bars labelled with success % and
successes / valid episodes.

    python scripts/history_experiment/plot_bars.py [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = Path(os.environ.get("EXP_ROOT", "/project/community/pdjadhav/play2perfect/history_experiment"))
PERT = EXP / "eval" / "perturb"

POLICIES = [  # (file prefix, label, colour)
    ("0_baseline_tight_insertion_sreleased", "Released", "#BC564B"),
    ("0_bptt32_tight_insertion_s42_long", "LSTM-32", "#2A6AA3"),
    ("0_hist12_tight_insertion_s42_long", "History\n(k=12)", "#D9A21B"),
]

CONDS = [  # (key, title, sweep)
    ("train", "Training conditions", "noise"),
    ("objdelay15", "Object-pose delay 0–9 → 0–14 steps", "noise"),
    ("objdelay20", "Object-pose delay 0–9 → 0–19 steps", "noise"),
    ("objnoise2x", "Object-pose noise 2× (2 cm, ±10°)", "noise"),
    ("objnoise3x", "Object-pose noise 3× (3 cm, ±15°)", "noise"),
    ("obsdelay6", "Observation delay 0–2 → 0–5 steps", "noise"),
    ("obsdelay10", "Observation delay 0–2 → 0–9 steps", "noise"),
    ("actdelay6", "Action delay 0–2 → 0–5 steps", "noise"),
    ("push2x", "Object pushes 2×", "noise"),
    ("push3x", "Object pushes 3×", "noise"),
    ("combined", "Combined delays + noise", "noise"),
    ("yaw30", "Hole yaw: 0° → ±30°", "task"),
    ("yaw60", "Hole yaw: 0° → ±60°", "task"),
    ("table4", "Table height: ±1 → ±4 cm", "task"),
    ("table8", "Table height: ±1 → ±8 cm", "task"),
    ("arm0.2", "Arm start: 0.1 → 0.2", "task"),
    ("arm0.3", "Arm start: 0.1 → 0.3", "task"),
    ("taskall", "All three widened", "task"),
]


def load(prefix: str, cond: str):
    d = json.loads((PERT / f"{prefix}_{cond}.json").read_text())
    d = d[0] if isinstance(d, list) else d
    n = int(d["n_first_episodes"])
    p = float(d["success_rate"])
    return p, round(p * n), n


# Smaller second line under a policy name (horizontal plots only).
H_SUBLABELS = {"History": "last 12 steps"}


def plot_h(bars, title: str, out: Path) -> None:
    """Horizontal bars, first policy on top; '% successes/total' after each bar."""
    fig, ax = plt.subplots(figsize=(2.8, 1.6), dpi=300)
    ys = list(range(len(bars)))[::-1]
    for y, (label, col, p, k, n) in zip(ys, bars):
        ax.barh(y, p * 100, height=0.7, color=col, zorder=2)
        t = ax.annotate(f"{p*100:.1f}%", (p * 100, y), xytext=(2, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=7, color="#222")
        ax.annotate(f" {k}/{n}", (1, 0.5), xycoords=t, ha="left", va="center",
                    fontsize=5, color="#555")
    # Tick labels drawn by hand so a policy can carry a smaller second line.
    ax.set_yticks(ys, [""] * len(ys))
    from matplotlib.transforms import blended_transform_factory
    tr = blended_transform_factory(ax.transAxes, ax.transData)
    for y, (label, *_rest) in zip(ys, bars):
        main = label.split("\n")[0]
        sub = H_SUBLABELS.get(main)
        ax.text(-0.03, y + (0.13 if sub else 0), main, transform=tr, ha="right", va="center",
                fontsize=7, color="#222")
        if sub:
            ax.text(-0.03, y - 0.22, sub, transform=tr, ha="right", va="center",
                    fontsize=5, color="#555")
    ax.set_xlim(0, 140)
    ax.set_xticks(range(0, 101, 25))
    ax.tick_params(axis="x", labelsize=7, length=2)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Success (%)", fontsize=7.5)
    ax.set_title(title, fontsize=8.5)
    ax.grid(axis="x", color="#e6e6e6", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines["bottom"].set_bounds(0, 100)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot(cond: str, title: str, out: Path, horizontal: bool = False) -> None:
    bars = []
    for prefix, label, col in POLICIES:
        bars.append((label, col, *load(prefix, cond)))
    if horizontal:
        return plot_h(bars, title, out)

    fig, ax = plt.subplots(figsize=(2.6, 2.1), dpi=300)
    xs = range(len(bars))
    for x, (label, col, p, k, n) in zip(xs, bars):
        ax.bar(x, p * 100, width=0.7, color=col, zorder=2)
        ax.text(x, p * 100 + 1.5, f"{k}/{n}", ha="center", va="bottom", fontsize=5, color="#555")
        ax.text(x, p * 100 + 8, f"{p*100:.1f}%", ha="center", va="bottom", fontsize=7, color="#222")
    ax.set_xticks(list(xs), [b[0] for b in bars], fontsize=7)
    ax.set_ylim(0, 118)
    ax.set_yticks(range(0, 101, 25))
    ax.tick_params(axis="y", labelsize=7, length=2)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Success (%)", fontsize=7.5)
    ax.set_title(title, fontsize=8.5)
    ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizontal", action="store_true", help="horizontal bars")
    ap.add_argument("--out", default=None,
                    help="default: plots/per_condition[_horizontal]")
    args = ap.parse_args()
    out = Path(args.out or EXP / "plots" / ("per_condition_horizontal" if args.horizontal else "per_condition"))
    out.mkdir(parents=True, exist_ok=True)
    for i, (cond, title, sweep) in enumerate(CONDS):
        f = out / f"{i:02d}_{sweep}_{cond}.png"
        plot(cond, title, f, horizontal=args.horizontal)
        print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
