"""Range diagram for the slides: training range (dark) vs tested range (light) per knob.

    python scripts/history_experiment/plot_ranges.py [--out file.png]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = Path(os.environ.get("EXP_ROOT", "/project/community/pdjadhav/play2perfect/history_experiment"))

# (label, training value, largest tested value, range text); bars scaled to the tested max.
GROUPS = [
    ("Sensor / latency", [
        ("Observation delay", 2, 9, "0–2 → 0–9 steps"),
        ("Action delay", 2, 5, "0–2 → 0–5 steps"),
        ("Object-pose noise", 1, 3, "1× → 3×"),
        ("Pushes on object", 1, 3, "1× → 3×"),
    ]),
    ("Task range", [
        ("Hole yaw", 0, 60, "0° → ±60°"),
        ("Table height", 1, 8, "±1 → ±8 cm"),
        ("Arm start pose", 0.1, 0.3, "0.1 → 0.3"),
    ]),
]
TRAIN, TEST, INK, MUTED = "#4A4A4A", "#D5D5D5", "#222222", "#666666"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(EXP / "plots" / "test_ranges.png"))
    args = ap.parse_args()

    rows = []
    for g, items in GROUPS:
        rows.append(("header", g))
        rows += [("item", it) for it in items]
    n = len(rows)
    fig, ax = plt.subplots(figsize=(5.45, 3.3), dpi=300)
    x0, x1 = 0.36, 0.70  # bar span in axes coords
    for k, (kind, v) in enumerate(rows):
        y = n - 1 - k
        if kind == "header":
            ax.text(0.0, y - 0.05, v, fontsize=11, fontweight="bold", color=INK, va="center")
            continue
        label, tr, te, txt = v
        ax.text(0.02, y, label, fontsize=10.5, color=INK, va="center")
        ax.barh(y, x1 - x0, left=x0, height=0.5, color=TEST, zorder=1)
        w = (x1 - x0) * tr / te
        ax.barh(y, max(w, 0.006), left=x0, height=0.5, color=TRAIN, zorder=2)
        ax.text(x1 + 0.02, y, txt, fontsize=10, color=INK, va="center")
    # legend
    ly = -1.15
    ax.barh(ly, 0.04, left=x0, height=0.45, color=TRAIN)
    ax.text(x0 + 0.055, ly, "training range", fontsize=9, color=MUTED, va="center")
    ax.barh(ly, 0.04, left=x0 + 0.25, height=0.45, color=TEST)
    ax.text(x0 + 0.305, ly, "tested", fontsize=9, color=MUTED, va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.6, n - 0.4)
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
