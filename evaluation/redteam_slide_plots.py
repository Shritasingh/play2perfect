"""Bar plots for the red-teaming results slide, in the deck's existing plot style.

Red: finetuned tight_insertion policy, success. Blue: play-only policy, share of
trials that reached the pre-insert pose (it is never trained to insert). Data:
results/redteam/summary.json (density / honest-box condition, ~780-1,020 trials each).

    python evaluation/redteam_slide_plots.py --out renders/redteam/plots
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
RED, BLUE = "#BC564B", "#2A6AA3"

PANELS = [
    ("same_end", "Same inserted end",
     [("lpeg_repro", "L-peg (trained)", "trained"), ("tpeg", "T-peg", ""), ("ibar", "Plain bar", ""), ("tab_mid", "Tab at middle", "")]),
    ("length", "Bar length",
     [("len150", "150 mm", ""), ("len200", "200 mm", ""), ("lpeg_repro", "250 mm (trained)", "trained"),
      ("len300", "300 mm", ""), ("len350", "350 mm", "")]),
    ("section", "New cross-section",
     [("lpeg_repro", "Square 20 (trained)", "trained"), ("square25", "Square 25", ""), ("round25", "Round 25", ""), ("hex25", "Hex 25", ""),
      ("plus30", "Plus", "non-convex"), ("square15", "Square 15", "")]),
    ("thin", "Thin, pencil-like",
     [("lpeg_repro", "L-peg (trained)", "trained"), ("pencil", "Pencil", "7.5 mm hex"), ("dowel8", "Dowel", "8 mm round"), ("blade40", "Flat blade", "40×6 mm")]),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="renders/redteam/plots")
    ap.add_argument("--w", type=float, default=3.05)
    ap.add_argument("--h-per-row", type=float, default=0.42)
    args = ap.parse_args()
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    s = json.loads((REPO / "results/redteam/summary.json").read_text())
    pick = {(r["ckpt"], r["variant"]): r for r in s["e1"] if r.get("mass") == "density" and r.get("obs") == "honest"}

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9})
    for key, title, rows in PANELS:
        n = len(rows)
        fig, ax = plt.subplots(figsize=(args.w, 0.75 + 5 * args.h_per_row), dpi=300)  # same size for every panel
        bh = 0.36
        for i, (v, label, sub) in enumerate(rows):
            y = n - 1 - i
            ft, pl = pick[("tight_insertion", v)], pick[("play_only", v)]
            for val, dy, col in ((ft["success"], bh / 2, RED), (pl["preinsert"], -bh / 2, BLUE)):
                ax.barh(y + dy, 100 * val, height=bh, color=col)
                ax.text(100 * val + 1.5, y + dy, f"{100 * val:.0f}%", va="center", fontsize=7.5, color="#222")
        ax.set_yticks(range(n))
        ax.set_yticklabels([r[1] + (f"\n{r[2]}" if r[2] and r[2] != "trained" else "") for r in rows][::-1], fontsize=8.5)
        for t, r in zip(ax.get_yticklabels(), rows[::-1]):
            if r[2] == "trained":
                t.set_fontweight("bold")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_ylim(-0.6, n - 0.4)
        ax.set_xlabel("%", labelpad=1)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.set_title(title, pad=6)
        ax.tick_params(axis="y", length=0)
        fig.tight_layout(pad=0.3)
        fig.savefig(out / f"{key}.png", facecolor="white")
        plt.close(fig)
        print(f"wrote {out / (key + '.png')}")


if __name__ == "__main__":
    main()
