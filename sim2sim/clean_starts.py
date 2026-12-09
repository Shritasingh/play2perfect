"""Flag recorded Isaac starts where the peg begins interpenetrating anything (robot, table, hole).

Isaac's reset drops the peg 0.25 m above the table with a random orientation, where the hand
hovers, so about half the starts begin with the peg inside the hand (up to ~5 cm deep). Each
simulator resolves that overlap differently (PhysX depenetration, MuJoCo soft contact, SuperDex
penalty), which confounds a sim2sim comparison. Penetration is measured with MuJoCo's collision
geometry (the same convex hulls / boxes all three simulators collide with).

    .venv_sim2sim/bin/python sim2sim/clean_starts.py results/sim2sim/isaac_ref_....npz
writes <ref>.penetration.npy (per-start max penetration depth in metres, 0 = clean).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sim2sim.mujoco_backend import MujocoBatch, kuka_sharpa_gains  # noqa: E402
from sim2sim.task_core import RefConstants  # noqa: E402


def penetration_depths(ref_path):
    d = np.load(ref_path)
    C = RefConstants.from_ref(d)
    perm = d["const_perm_lab_to_canon"]
    b = MujocoBatch(C.canon_names, kuka_sharpa_gains(), 1)
    peg = set(np.nonzero(b.model.geom_bodyid == b.peg)[0])
    out = np.zeros(len(d["start_obj_pos"]))
    for i in range(len(out)):
        b.set_start(0, d["start_joint_pos_lab"][i][perm].astype(float), np.zeros(29),
                    d["start_obj_pos"][i].astype(float), d["start_obj_quat_wxyz"][i].astype(float),
                    d["start_hole_pos"][i].astype(float), d["start_hole_quat_wxyz"][i].astype(float))
        dd = b.data[0]
        depth = 0.0
        for k in range(dd.ncon):
            c = dd.contact[k]
            if int(c.geom[0]) in peg or int(c.geom[1]) in peg:
                depth = max(depth, -float(c.dist))
        out[i] = depth
    return out


if __name__ == "__main__":
    ref = sys.argv[1]
    dep = penetration_depths(ref)
    np.save(Path(ref).with_suffix(".penetration.npy"), dep)
    print(f"{(dep > 0).sum()}/{len(dep)} starts penetrate at t=0; median depth of those "
          f"{np.median(dep[dep > 0]) * 1000:.1f} mm; saved")
