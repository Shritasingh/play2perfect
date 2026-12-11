"""Print MuJoCo zero-shot success rates next to SuperDex and Isaac (same policies, conditions, seeds).

    python mujoco_eval/summarize.py ~/16831/p2p_results/mujoco
"""

import json
import math
import sys
from pathlib import Path

R = Path("/home/pdjadhav/16831/p2p_results")
mj = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "mujoco"
POL = {"released": "0_baseline_tight_insertion_sreleased", "bptt32": "0_bptt32_tight_insertion_s42_long",
       "hist12": "0_hist12_tight_insertion_s42_long"}
CONDS = ["nominal", "train", "obsdelay6", "obsdelay10", "actdelay6"]


def load(f):
    if not f.exists():
        return None
    r = json.loads(f.read_text())
    if isinstance(r, list):  # Isaac perturb results
        r = r[0]
        return r["success_rate"], r["n_first_episodes"]
    return (r["success_rate"], r["n_valid"]) if "success_rate" in r else None


def cell(x):
    if x is None:
        return "-"
    sr, n = x
    return f"{sr * 100:5.1f}% ±{1.96 * math.sqrt(max(sr * (1 - sr), 1e-9) / max(n, 1)) * 100:4.1f}"


for p, stem in POL.items():
    print(f"\n{p}")
    print(f"  {'condition':11s}{'Isaac':>16s}{'MuJoCo':>16s}{'SuperDex':>16s}")
    for c in CONDS:
        print(f"  {c:11s}{cell(load(R / 'perturb' / f'{stem}_{c}.json')):>16s}"
              f"{cell(load(mj / f'{p}_{c}.json')):>16s}{cell(load(R / 'superdex' / f'{p}_{c}.json')):>16s}")
