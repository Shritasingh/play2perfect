"""Geometric red-teaming variants of tight_insertion (see generate.py).

Registers, for every variant in assets/urdf/redteam/variants.json:

  objects   rt_<variant>_<mass>_<obs>
  problems  rt.<variant>.<mass>.<obs>

  mass in {density, mass}: 340 kg/m^3 (the L-peg's density) or 57.8 g (its mass)
  obs  in {honest, stale}: the object-size observation is the variant's own
       shaft bbox, or the released L-peg's (0.25, 0.03, 0.02) m box

All problems share the released task structure: pre-insert 5 cm above the
seated pose, then seated, insert quaternion -90 deg about Y, matched hole with
0.5 mm clearance per side. Imported at the END of evaluation.problems, after
the release filter, so these keys survive.
"""

import json

from evaluation.objects import NAME_TO_OBJECT, Object, get_repo_root_dir
from evaluation.problems import PROBLEM_REGISTRY, Problem, make_pre_insert_sequence

_DIR = get_repo_root_dir() / "assets" / "urdf" / "redteam"
_QUAT = (0.0, -0.70710678, 0.0, 0.70710678)

MASS_CONDITIONS = ("density", "mass")
OBS_CONDITIONS = ("honest", "stale")


def load_variants():
    p = _DIR / "variants.json"
    return json.loads(p.read_text())["variants"] if p.is_file() else []


def _register() -> None:
    for v in load_variants():
        name = v["name"]
        for mass in MASS_CONDITIONS:
            urdf = _DIR / name / f"peg_{mass}.urdf"
            if not urdf.is_file():
                continue
            for obs in OBS_CONDITIONS:
                scale = tuple(v["scale_honest"] if obs == "honest" else v["scale_stale"])
                obj = f"rt_{name}_{mass}_{obs}"
                NAME_TO_OBJECT[obj] = Object(urdf_path=urdf, scale=scale, need_vhacd=False)
                key = f"rt.{name}.{mass}.{obs}"
                PROBLEM_REGISTRY[key] = Problem(
                    name=key,
                    insertion_object_name=obj,
                    receptive_urdf=f"urdf/redteam/{name}/hole.urdf",
                    insert_pose_rel_receptive=make_pre_insert_sequence(
                        (0.0, 0.0, float(v["insert_final_z"]), *_QUAT)
                    ),
                )


def _register_controls() -> None:
    """Swap controls that attribute the V0 offset to the peg or to the hole."""
    if "rt.lpeg_repro.density.honest" not in PROBLEM_REGISTRY:
        return
    released = PROBLEM_REGISTRY["tight_insertion"]
    rebuilt = PROBLEM_REGISTRY["rt.lpeg_repro.density.honest"]
    PROBLEM_REGISTRY["rt.ctrl.released_peg_rebuilt_hole"] = Problem(
        name="rt.ctrl.released_peg_rebuilt_hole",
        insertion_object_name=released.insertion_object_name,
        receptive_urdf=rebuilt.receptive_urdf,
        insert_pose_rel_receptive=released.insert_pose_rel_receptive,
    )
    PROBLEM_REGISTRY["rt.ctrl.rebuilt_peg_released_hole"] = Problem(
        name="rt.ctrl.rebuilt_peg_released_hole",
        insertion_object_name=rebuilt.insertion_object_name,
        receptive_urdf=released.receptive_urdf,
        insert_pose_rel_receptive=released.insert_pose_rel_receptive,
    )


_register()
_register_controls()
