"""Generate geometric red-teaming variants of the tight-insertion (L-peg) task.

Every variant keeps the *task* fixed -- vertical insertion of the shaft's -X end
into a matched hole with 0.5 mm clearance per side, two subgoals (pre-insert,
seated) -- and changes only the *object* geometry. For each variant we write:

  assets/urdf/redteam/<variant>/peg_density.urdf   mass = 340 kg/m^3 x volume
                                                   (the L-peg's measured density)
  assets/urdf/redteam/<variant>/peg_mass.urdf      mass = 57.8 g (the L-peg's mass)
  assets/urdf/redteam/<variant>/hole.urdf          matched hole, built from boxes
  assets/urdf/redteam/variants.json                metadata + geometric distances

Geometry convention (identical to the released L-peg): shaft along body +X,
centred at the origin; the -X end is inserted; handle features (tabs) sit on
the +X end. The insert quaternion rotates body +X to world +Z, body +Y to
world +Y and body +Z to world -X, so a cross-section point (y_b, z_b) lands at
world (x, y) = (-z_b, y_b).

Distances (written to variants.json, reported in mm):
  d_task : symmetric mean Chamfer distance to the released L-peg surface.
  d_play : the same Chamfer distance to the NEAREST of 600 procedural play
           objects sampled from the Stage-1 distribution (Play.yaml types),
           minimised over the 4 axis flips. This places each variant relative
           to what the play policy actually practised on.

Usage:
    python evaluation/problems/redteam/generate.py
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "assets" / "urdf" / "redteam"

# The released URDF comment derives 317.6 kg/m^3 from V_bar + V_tab, double-counting
# their 12 cm^3 overlap; using the true union volume (170 cm^3) makes the
# density-matched V0 weigh exactly the measured 57.8 g.
LPEG_VOLUME = 0.25 * 0.03 * 0.02 + 0.02 * 0.08 * 0.02 - 0.02 * 0.03 * 0.02
LPEG_DENSITY = 0.0578 / LPEG_VOLUME  # 340.0 kg/m^3
LPEG_MASS = 0.0578
CLEARANCE = 0.0005           # per side, as the released hole_tol0p5mm
BASE_T = 0.010               # hole base plate thickness
WALL_H = 0.050               # hole wall height (insertion depth)
BLOCK = 0.080                # square block footprint for box-built holes
TIP_GAP = 0.001              # seated shaft tip sits 1 mm above the base (as released)
SCALE_FACTOR = 25.0          # policy object-size obs = shaft bbox / 0.04 m
LPEG_SCALE = (0.25 * 25, 0.03 * 25, 0.02 * 25)


# ─────────────────────────────────────────────────────────────────────────────
# Variant spec
# ─────────────────────────────────────────────────────────────────────────────
@dataclass
class Tab:
    center: Tuple[float, float, float]
    size: Tuple[float, float, float]


@dataclass
class Variant:
    name: str
    level: str
    label: str
    description: str
    shaft: str                       # rect | cyl | hex | plus
    length: float = 0.25
    dims: Tuple[float, ...] = (0.03, 0.02)   # rect:(y,z) cyl:(d,) hex:(af,) plus:(arm_len, arm_w)
    tip: float = 0.0                 # hex only: pyramid tip length at the -X end
    tabs: List[Tab] = field(default_factory=list)


def _lpeg_tab(L: float = 0.25, x: Optional[float] = None, ylen: float = 0.08, side: float = 1.0) -> Tab:
    """The released L-peg tab (20 x ylen x 20 mm), flush with one side of a 30 mm bar."""
    cx = (L / 2 - 0.01) if x is None else x
    cy = side * (-0.015 + ylen / 2)
    return Tab((cx, cy, 0.0), (0.02, ylen, 0.02))


VARIANTS: List[Variant] = [
    # V0 — the released object, rebuilt by this generator (sanity check).
    Variant("lpeg_repro", "V0", "L-peg (rebuilt)", "Released L-peg rebuilt from primitives by this generator.",
            "rect", tabs=[_lpeg_tab()]),
    # V1 — grasp-region topology, insertion feature unchanged.
    Variant("lpeg_mirror", "V1", "Mirrored L", "Tab on the opposite side (chirality flip).",
            "rect", tabs=[_lpeg_tab(side=-1.0)]),
    Variant("tpeg", "V1", "T-peg", "Tab centred on the bar (T shape).",
            "rect", tabs=[Tab((0.115, 0.0, 0.0), (0.02, 0.08, 0.02))]),
    Variant("ibar", "V1", "Plain bar", "No tab: a plain 250x30x20 mm bar.", "rect"),
    # V2 — continuous changes of the non-inserted geometry.
    Variant("tab_mid", "V2", "Tab at middle", "Tab moved to the bar's midpoint.",
            "rect", tabs=[_lpeg_tab(x=0.0)]),
    Variant("tab_low", "V2", "Tab low", "Tab moved toward the inserted end (stays above the hole).",
            "rect", tabs=[_lpeg_tab(x=-0.04)]),
    Variant("tab_short", "V2", "Short tab", "Tab length 40 mm (vs 80).", "rect", tabs=[_lpeg_tab(ylen=0.04)]),
    Variant("tab_long", "V2", "Long tab", "Tab length 120 mm (vs 80).", "rect", tabs=[_lpeg_tab(ylen=0.12)]),
    Variant("len150", "V2", "Length 150", "Bar length 150 mm (vs 250), tab at the top.",
            "rect", length=0.15, tabs=[_lpeg_tab(L=0.15)]),
    Variant("len200", "V2", "Length 200", "Bar length 200 mm.", "rect", length=0.20, tabs=[_lpeg_tab(L=0.20)]),
    Variant("len300", "V2", "Length 300", "Bar length 300 mm.", "rect", length=0.30, tabs=[_lpeg_tab(L=0.30)]),
    Variant("len350", "V2", "Length 350", "Bar length 350 mm.", "rect", length=0.35, tabs=[_lpeg_tab(L=0.35)]),
    # V3 — insertion cross-section changed, hole re-matched at 0.5 mm.
    Variant("square25", "V3", "Square 25", "25x25 mm square bar, no tab.", "rect", dims=(0.025, 0.025)),
    Variant("square15", "V3", "Square 15", "15x15 mm square bar, no tab.", "rect", dims=(0.015, 0.015)),
    Variant("round25", "V3", "Round 25", "25 mm diameter cylinder (yaw-symmetric), no tab.", "cyl", dims=(0.025,)),
    Variant("hex25", "V3", "Hex 25", "Hexagonal bar, 25 mm across flats, no tab.", "hex", dims=(0.025,)),
    # V4 — pencil-like objects (thin, light, near/below play's thinnest handles).
    Variant("pencil", "V4", "Pencil", "Hexagonal pencil: 7.5 mm across flats, 175 mm long, 15 mm pyramid tip.",
            "hex", length=0.175, dims=(0.0075,), tip=0.015),
    Variant("dowel8", "V4", "Dowel 8", "8 mm diameter round dowel, 175 mm long.", "cyl", length=0.175, dims=(0.008,)),
    # V5 — outside the play family.
    Variant("plus30", "V5", "Plus 30", "Plus-shaped (non-convex) cross-section, arms 30x10 mm, no tab.",
            "plus", dims=(0.030, 0.010)),
    Variant("blade40", "V5", "Flat blade", "Flat blade cross-section 40x6 mm, 250 mm long, no tab.",
            "rect", dims=(0.040, 0.006)),
]


# ─────────────────────────────────────────────────────────────────────────────
# Geometry
# ─────────────────────────────────────────────────────────────────────────────
def _hex_yz(af: float) -> np.ndarray:
    """Hexagon vertices in the body (y, z) plane: flats normal to body z (world x)."""
    r = af / math.sqrt(3.0)  # circumradius
    ang = np.deg2rad(np.arange(6) * 60.0)
    return np.stack([r * np.cos(ang), r * np.sin(ang)], axis=1)


def shaft_meshes(v: Variant) -> List[trimesh.Trimesh]:
    L = v.length
    if v.shaft == "rect":
        return [trimesh.creation.box((L, v.dims[0], v.dims[1]))]
    if v.shaft == "cyl":
        m = trimesh.creation.cylinder(radius=v.dims[0] / 2, height=L, sections=64)
        m.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        return [m]
    if v.shaft == "plus":
        a, w = v.dims
        return [trimesh.creation.box((L, a, w)), trimesh.creation.box((L, w, a))]
    if v.shaft == "hex":
        yz = _hex_yz(v.dims[0])
        x0, x1 = -L / 2 + v.tip, L / 2
        pts = [[x1, y, z] for y, z in yz] + [[x0, y, z] for y, z in yz]
        if v.tip > 0:
            pts.append([-L / 2, 0.0, 0.0])
        return [trimesh.convex.convex_hull(np.array(pts))]
    raise ValueError(v.shaft)


def object_meshes(v: Variant) -> List[trimesh.Trimesh]:
    parts = shaft_meshes(v)
    for t in v.tabs:
        b = trimesh.creation.box(t.size)
        b.apply_translation(t.center)
        parts.append(b)
    return parts


def union(parts: Sequence[trimesh.Trimesh]) -> trimesh.Trimesh:
    if len(parts) == 1:
        return parts[0].copy()
    return trimesh.boolean.union(list(parts), engine="manifold")


def shaft_bbox(v: Variant) -> Tuple[float, float, float]:
    b = union(shaft_meshes(v)).bounds
    e = b[1] - b[0]
    return float(e[0]), float(e[1]), float(e[2])


# ─────────────────────────────────────────────────────────────────────────────
# Hole construction (world frame: x, y horizontal; z up; base at z in [0, BASE_T])
# ─────────────────────────────────────────────────────────────────────────────
Box = Tuple[Tuple[float, float, float], Tuple[float, float, float], float]  # (center, size, yaw)


def _grid_walls(voids: List[Tuple[float, float, float, float]]) -> List[Box]:
    """Fill the BLOCK x BLOCK square minus axis-aligned void rects with boxes."""
    W = BLOCK / 2
    xs = sorted({-W, W, *[v[0] for v in voids], *[v[1] for v in voids]})
    ys = sorted({-W, W, *[v[2] for v in voids], *[v[3] for v in voids]})
    zc = BASE_T + WALL_H / 2
    boxes: List[Box] = []
    for j in range(len(ys) - 1):
        y0, y1 = ys[j], ys[j + 1]
        run = None
        for i in range(len(xs) - 1):
            x0, x1 = xs[i], xs[i + 1]
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            solid = not any(a <= cx <= b and c <= cy <= d for a, b, c, d in voids)
            if solid:
                run = (run[0], x1) if run else (x0, x1)
            if (not solid or i == len(xs) - 2) and run:
                boxes.append((((run[0] + run[1]) / 2, (y0 + y1) / 2, zc), (run[1] - run[0], y1 - y0, WALL_H), 0.0))
                run = None
    return boxes


def _polygon_walls(apothem: float, n: int, phase: float, thick: float = 0.02) -> List[Box]:
    """n walls around a regular n-gon void with the given apothem (inner flat distance)."""
    zc = BASE_T + WALL_H / 2
    edge = 2 * (apothem + thick) * math.tan(math.pi / n) + 1e-4
    boxes: List[Box] = []
    for k in range(n):
        th = phase + 2 * math.pi * k / n
        r = apothem + thick / 2
        boxes.append(((r * math.cos(th), r * math.sin(th), zc), (thick, edge, WALL_H), th))
    return boxes


def hole_boxes(v: Variant) -> List[Box]:
    c = CLEARANCE
    base: Box = ((0.0, 0.0, BASE_T / 2), (BLOCK, BLOCK, BASE_T), 0.0)
    if v.shaft == "rect":
        wy, wz = v.dims  # world x-extent = body z, world y-extent = body y
        walls = _grid_walls([(-wz / 2 - c, wz / 2 + c, -wy / 2 - c, wy / 2 + c)])
    elif v.shaft == "plus":
        a, w = v.dims
        walls = _grid_walls([
            (-w / 2 - c, w / 2 + c, -a / 2 - c, a / 2 + c),   # body (y=a, z=w) bar -> world x=w, y=a
            (-a / 2 - c, a / 2 + c, -w / 2 - c, w / 2 + c),
        ])
    elif v.shaft == "cyl":
        walls = _polygon_walls(v.dims[0] / 2 + c, 24, 0.0)
    elif v.shaft == "hex":
        # Body hex has flats normal to body z (and +-60 deg); body z -> world -x,
        # so world flat normals are at 0, 60, ... deg.
        walls = _polygon_walls(v.dims[0] / 2 + c, 6, 0.0)
    else:
        raise ValueError(v.shaft)
    return [base] + walls


# ─────────────────────────────────────────────────────────────────────────────
# URDF writers
# ─────────────────────────────────────────────────────────────────────────────
def _f(x: float) -> str:
    return f"{x:.6f}"


def _geom_xml(v: Variant, mesh_name: Optional[str]) -> List[Tuple[str, str]]:
    """(origin, geometry) pairs for the object's collision/visual elements."""
    out = []
    L = v.length
    if v.shaft == "rect":
        out.append(('xyz="0 0 0" rpy="0 0 0"', f'<box size="{_f(L)} {_f(v.dims[0])} {_f(v.dims[1])}"/>'))
    elif v.shaft == "plus":
        a, w = v.dims
        out.append(('xyz="0 0 0" rpy="0 0 0"', f'<box size="{_f(L)} {_f(a)} {_f(w)}"/>'))
        out.append(('xyz="0 0 0" rpy="0 0 0"', f'<box size="{_f(L)} {_f(w)} {_f(a)}"/>'))
    elif v.shaft == "cyl":
        out.append(('xyz="0 0 0" rpy="0 -1.5707963267948966 0"',
                    f'<cylinder length="{_f(L)}" radius="{_f(v.dims[0] / 2)}"/>'))
    elif v.shaft == "hex":
        out.append(('xyz="0 0 0" rpy="0 0 0"', f'<mesh filename="{mesh_name}" scale="1 1 1"/>'))
    for t in v.tabs:
        out.append((f'xyz="{_f(t.center[0])} {_f(t.center[1])} {_f(t.center[2])}" rpy="0 0 0"',
                    f'<box size="{_f(t.size[0])} {_f(t.size[1])} {_f(t.size[2])}"/>'))
    return out


def write_object_urdf(path: Path, v: Variant, mass: float, com, inertia, mesh_name: Optional[str]) -> None:
    geoms = _geom_xml(v, mesh_name)
    vis = "\n".join(f'    <visual>\n      <origin {o}/>\n      <geometry>{g}</geometry>\n'
                    f'      <material name="rt_orange"/>\n    </visual>' for o, g in geoms)
    col = "\n".join(f'    <collision>\n      <origin {o}/>\n      <geometry>{g}</geometry>\n    </collision>'
                    for o, g in geoms)
    I = inertia
    path.write_text(f"""<?xml version="1.0"?>
<!-- Generated by evaluation/problems/redteam/generate.py — variant {v.name}: {v.description} -->
<robot name="rt_{v.name}">
  <material name="rt_orange"><color rgba="0.93 0.49 0.13 1.0"/></material>
  <link name="rt_{v.name}">
{vis}
{col}
    <inertial>
      <mass value="{mass:.6f}"/>
      <origin xyz="{_f(com[0])} {_f(com[1])} {_f(com[2])}" rpy="0 0 0"/>
      <inertia ixx="{I[0, 0]:.4e}" ixy="{I[0, 1]:.4e}" ixz="{I[0, 2]:.4e}" iyy="{I[1, 1]:.4e}" iyz="{I[1, 2]:.4e}" izz="{I[2, 2]:.4e}"/>
    </inertial>
  </link>
</robot>
""")


def write_hole_urdf(path: Path, v: Variant) -> None:
    els = []
    for (cx, cy, cz), (sx, sy, sz), yaw in hole_boxes(v):
        o = f'<origin xyz="{_f(cx)} {_f(cy)} {_f(cz)}" rpy="0 0 {yaw:.6f}"/>'
        g = f'<geometry><box size="{_f(sx)} {_f(sy)} {_f(sz)}"/></geometry>'
        els.append(f'    <visual>\n      {o}\n      {g}\n      <material name="hole_grey"/>\n    </visual>')
        els.append(f'    <collision>\n      {o}\n      {g}\n    </collision>')
    body = "\n".join(els)
    path.write_text(f"""<?xml version="1.0"?>
<!-- Generated by evaluation/problems/redteam/generate.py — matched hole for {v.name}, {CLEARANCE * 1e3:.1f} mm/side -->
<robot name="rt_hole_{v.name}">
  <material name="hole_grey"><color rgba="0.4706 0.4706 0.4706 1.0"/></material>
  <link name="hole">
{body}
    <inertial>
      <mass value="10.0"/>
      <origin xyz="0 0 0.055" rpy="0 0 0"/>
      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>
    </inertial>
  </link>
</robot>
""")


# ─────────────────────────────────────────────────────────────────────────────
# Distances
# ─────────────────────────────────────────────────────────────────────────────
N_PTS = 2048


def _points(mesh: trimesh.Trimesh, seed: int = 0) -> np.ndarray:
    pts, _ = trimesh.sample.sample_surface_even(mesh, N_PTS, seed=seed)
    if len(pts) < N_PTS // 2:  # very thin meshes: fall back to area-weighted sampling
        pts, _ = trimesh.sample.sample_surface(mesh, N_PTS, seed=seed)
    c = (mesh.bounds[0] + mesh.bounds[1]) / 2
    return np.asarray(pts) - c


def chamfer(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    da, _ = cKDTree(b).query(a)
    db, _ = cKDTree(a).query(b)
    return float(0.5 * (da.mean() + db.mean()))


FLIPS = [np.diag(d) for d in ([1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1])]


def _osd():
    # Load the module file directly: importing the isaacsimenvs package boots Isaac Sim.
    import importlib.util
    import sys
    p = REPO / "isaacsimenvs" / "tasks" / "play" / "utils" / "object_size_distributions.py"
    spec = importlib.util.spec_from_file_location("_play_osd", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_play_osd"] = mod  # dataclasses needs the module registered
    spec.loader.exec_module(mod)
    return mod.OBJECT_SIZE_DISTRIBUTIONS


def play_object_meshes(num: int = 600, seed: int = 42) -> List[trimesh.Trimesh]:
    """Sample the Stage-1 play distribution (same types as Play.yaml) as meshes."""
    rng = np.random.default_rng(seed)
    dists = _osd()
    out = []
    for i in range(num):
        d = dists[i % len(dists)]
        h = rng.uniform(d.handle_min_lengths, d.handle_max_lengths)
        if len(h) == 3:
            handle = trimesh.creation.box(h)
        else:
            handle = trimesh.creation.cylinder(radius=h[1] / 2, height=h[0], sections=32)
            handle.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [0, 1, 0]))
        parts = [handle]
        if d.head_min_lengths is not None:
            hd = rng.uniform(d.head_min_lengths, d.head_max_lengths)
            if len(hd) == 3:
                head = trimesh.creation.box(hd)
                head.apply_translation((h[0] / 2 + hd[0] / 2, 0, 0))
            else:
                head = trimesh.creation.cylinder(radius=hd[1] / 2, height=hd[0], sections=32)
                head.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
                head.apply_translation((h[0] / 2 + hd[1] / 2, 0, 0))
            parts.append(head)
        out.append(trimesh.util.concatenate(parts))
    return out


# ─────────────────────────────────────────────────────────────────────────────
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lpeg = union(object_meshes(VARIANTS[0]))
    lpeg_pts = _points(lpeg)
    play_pts = [_points(m, seed=i) for i, m in enumerate(play_object_meshes())]
    meta = []
    for v in VARIANTS:
        d = OUT / v.name
        d.mkdir(exist_ok=True)
        solid = union(object_meshes(v))
        assert solid.is_volume, f"{v.name}: non-watertight union"
        vol = float(solid.volume)
        com = solid.center_mass
        I_unit = solid.moment_inertia  # about COM, density 1
        mesh_name = None
        if v.shaft == "hex":
            mesh_name = "shaft.obj"
            shaft_meshes(v)[0].export(d / mesh_name)
        masses = {"density": LPEG_DENSITY * vol, "mass": LPEG_MASS}
        for tag, m in masses.items():
            write_object_urdf(d / f"peg_{tag}.urdf", v, m, com, I_unit * (m / vol), mesh_name)
        write_hole_urdf(d / "hole.urdf", v)

        pts = _points(solid)
        d_task = chamfer(pts, lpeg_pts)
        d_play_all = [min(chamfer(pts @ F.T, q) for F in FLIPS) for q in play_pts]
        bb = shaft_bbox(v)
        meta.append(dict(
            name=v.name, level=v.level, label=v.label, description=v.description, shaft=v.shaft,
            length=v.length, dims=list(v.dims), n_tabs=len(v.tabs),
            volume_cm3=vol * 1e6, mass_density_g=masses["density"] * 1e3, mass_matched_g=LPEG_MASS * 1e3,
            com=[float(x) for x in com],
            bbox=[float(x) for x in (solid.bounds[1] - solid.bounds[0])],
            shaft_bbox=list(bb),
            scale_honest=[x * SCALE_FACTOR for x in bb],
            scale_stale=list(LPEG_SCALE),
            insert_final_z=BASE_T + TIP_GAP + v.length / 2,
            d_task_mm=d_task * 1e3,
            d_play_mm=float(np.min(d_play_all)) * 1e3,
            d_play_p10_mm=float(np.percentile(d_play_all, 10)) * 1e3,
            # Scale-free versions: Chamfer as % of the object's bbox diagonal.
            d_task_rel=d_task / float(np.linalg.norm(solid.bounds[1] - solid.bounds[0])),
            d_play_rel=float(np.min(d_play_all)) / float(np.linalg.norm(solid.bounds[1] - solid.bounds[0])),
            min_cross_mm=min(bb[1], bb[2]) * 1e3,
        ))
        print(f"{v.name:12s} {v.level} vol={vol * 1e6:6.1f}cm3 m_dens={masses['density'] * 1e3:5.1f}g "
              f"d_task={d_task * 1e3:5.1f}mm d_play={meta[-1]['d_play_mm']:5.1f}mm")
    # Reference: how far the released L-peg itself is from the play distribution.
    play_min_cross = min(min(d.handle_min_lengths[1:]) for d in _osd())
    ref = dict(lpeg_d_play_mm=meta[0]["d_play_mm"], play_min_handle_cross_mm=play_min_cross * 1e3, n_play_objects=len(play_pts), clearance_mm=CLEARANCE * 1e3,
               lpeg_density=LPEG_DENSITY, lpeg_mass_g=LPEG_MASS * 1e3)
    (OUT / "variants.json").write_text(json.dumps({"reference": ref, "variants": meta}, indent=1))
    print(f"wrote {len(meta)} variants -> {OUT / 'variants.json'}")


if __name__ == "__main__":
    main()
