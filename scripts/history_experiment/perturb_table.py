"""Print the robustness-sweep table: success rate per (policy, condition), with 95% CIs.

    python scripts/history_experiment/perturb_table.py [eval_dir/perturb]
"""

import json
import math
import sys
from pathlib import Path

NOISE = ["train", "objdelay15", "objdelay20", "objnoise2x", "objnoise3x", "obsdelay6",
         "obsdelay10", "actdelay6", "push2x", "push3x", "combined"]
TASK = ["nominal", "yaw30", "yaw60", "table4", "table8", "arm0.2", "arm0.3", "taskall"]
ORDER = NOISE + TASK + [c + "_droff" for c in TASK]
d = Path(sys.argv[1] if len(sys.argv) > 1 else
         "/project/community/pdjadhav/play2perfect/history_experiment/eval/perturb")

res = {}
for f in d.glob("*.json"):
    stem = f.stem
    cond = max((c for c in ORDER if stem.endswith("_" + c)), key=len, default=None)
    if cond is None:
        continue
    policy = stem[: -len(cond) - 1]
    rows = json.loads(f.read_text())
    if rows and "success_rate" in rows[0]:
        res.setdefault(policy, {})[cond] = rows[0]

policies = sorted(res)
print(f"{'condition':12s}" + "".join(f"{p.removeprefix('0_')[:30]:>34s}" for p in policies))
for c in ORDER:
    line = f"{c:12s}"
    for p in policies:
        r = res[p].get(c)
        if r is None:
            line += f"{'-':>34s}"
            continue
        n, s = r["n_first_episodes"], r["success_rate"]
        ci = 1.96 * math.sqrt(max(s * (1 - s), 1e-9) / max(n, 1)) * 100
        line += f"{f'{s*100:5.1f}% ±{ci:3.1f} (n={n})':>34s}"
    print(line)
