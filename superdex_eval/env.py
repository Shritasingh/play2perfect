"""tight_insertion (peg-in-hole) task in SuperDex, matching the Isaac eval protocol (ISAAC_TASK_SPEC.md).

One env per process (SuperDex is CPU physics). The env reproduces what the policy sees in Isaac:
  * action pipeline (spec 4): arm delta accumulator (1.5 * dt * a, EMA 0.1), hand absolute (EMA 0.1),
    60 Hz policy, 2 x 120 Hz physics substeps with the same joint target;
  * 140-D observation in canonical joint order (spec 5), with optional obs / action delays for the
    latency conditions (training-style queues, k ~ U{0..max-1} per step);
  * goals pre-insert -> final in the hole frame, consecutive-10-step keypoint success (spec 6);
  * eval randomisation: peg xy U(+-0.1), z 0.63 +- 0.02, uniform SO(3); hole xy U(+-0.1875, +-0.1);
    per-episode 2 mm goal-XY observation noise; no joint/table noise.

Physics choices that cannot be copied 1:1 from PhysX are listed in PHYSICS below.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import superdex.physics as sdp
import superdex.robotics as sdr

REPO = Path(__file__).resolve().parents[1]
ROBOT_URDF = REPO / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"

CANON = (
    [f"iiwa14_joint_{i}" for i in range(1, 8)]
    + ["left_1_thumb_CMC_FE", "left_thumb_CMC_AA", "left_thumb_MCP_FE", "left_thumb_MCP_AA", "left_thumb_IP"]
    + ["left_2_index_MCP_FE", "left_index_MCP_AA", "left_index_PIP", "left_index_DIP"]
    + ["left_3_middle_MCP_FE", "left_middle_MCP_AA", "left_middle_PIP", "left_middle_DIP"]
    + ["left_4_ring_MCP_FE", "left_ring_MCP_AA", "left_ring_PIP", "left_ring_DIP"]
    + ["left_5_pinky_CMC", "left_pinky_MCP_FE", "left_pinky_MCP_AA", "left_pinky_PIP", "left_pinky_DIP"]
)
DEFAULT_Q = np.array([-1.571, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308] + [0.0] * 22)
# (stiffness, damping, armature) in canonical order (spec 3 joint table)
GAINS = np.array([
    (600.0, 27.027026473513512, 0.0), (600.0, 27.027026473513512, 0.0), (500.0, 24.672186769721083, 0.0),
    (400.0, 22.067474708266914, 0.0), (200.0, 9.752538131173853, 0.0), (200.0, 9.147747263670984, 0.0),
    (200.0, 9.147747263670984, 0.0),
    (6.95, 0.28676845, 0.0032), (13.2, 0.40845109, 0.0032), (4.76, 0.20394083, 0.00265),
    (6.62, 0.24044435, 0.00265), (0.9, 0.04190723, 0.0006),
    (4.76, 0.20859232, 0.00265), (6.62, 0.24595532, 0.00265), (0.9, 0.04243185, 0.0006), (0.9, 0.03504461, 0.00042),
    (4.76, 0.2085923, 0.00265), (6.62, 0.24595532, 0.00265), (0.9, 0.04243185, 0.0006), (0.9, 0.03504461, 0.00042),
    (4.76, 0.20859226, 0.00265), (6.62, 0.24595528, 0.00265), (0.9, 0.04243183, 0.0006), (0.9, 0.0350446, 0.00042),
    (1.38, 0.02782345, 0.00012), (4.76, 0.20859229, 0.00265), (6.62, 0.24595528, 0.00265),
    (0.9, 0.04243183, 0.0006), (0.9, 0.0350446, 0.00042),
])
FINGERTIP_LINKS = ["left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP"]
FINGERTIP_FRICTION_LINKS = tuple(f"left_{f}_{s}" for f in ("index", "middle", "ring", "thumb", "pinky")
                                 for s in ("DP", "elastomer", "fingertip"))
PALM_OFFSET = np.array([0.0, -0.02, 0.16])       # in iiwa14_link_7 frame
PAD_OFFSET = np.array([0.02, 0.002, 0.0])        # in each *_DP frame
CORNERS = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]], float)
OBS_KP_HALF = np.array([0.1875, 0.0225, 0.015])          # (6.25, 0.75, 0.5) * 0.04 * 1.5 / 2
SUCCESS_KP_HALF = np.array([0.10575, 0.0226875, 0.020325])  # fixed_size * 1.5 / 2
OBJECT_SCALES = np.array([6.25, 0.75, 0.5])
GOAL_QUAT_XYZW = np.array([0.0, -0.70710678, 0.0, 0.70710678])
GOALS_REL = [np.array([0.0, 0.0, 0.186]), np.array([0.0, 0.0, 0.136])]   # pre-insert, final (hole frame)
SUCCESS_TOL, SUCCESS_STEPS, MAX_EP_LEN = 0.015, 10, 601
TABLE_Z, TABLE_SIZE = 0.38, (0.475, 0.4, 0.3)
TABLE_TOP = TABLE_Z + TABLE_SIZE[2] / 2
HOLE_BOXES = [((0.08, 0.08, 0.01), (0, 0, 0.005)),
              ((0.0295, 0.08, 0.05), (0.02525, 0, 0.035)), ((0.0295, 0.08, 0.05), (-0.02525, 0, 0.035)),
              ((0.021, 0.0245, 0.05), (0, 0.02775, 0.035)), ((0.021, 0.0245, 0.05), (0, -0.02775, 0.035))]
PEG_MASS, PEG_COM = 0.0578, (0.02022, 0.004396, 0.0)
PEG_INERTIA = (1.615e-05, -2.408e-05, 0.0, 3.611e-04, 0.0, 3.734e-04)  # ixx ixy ixz iyy iyz izz (URDF)
PHYSICS_DT, DECIMATION = 1.0 / 120.0, 2
POLICY_DT = PHYSICS_DT * DECIMATION


@dataclass
class PhysicsCfg:
    """Contact settings. Isaac: contact offset 2 mm, rest offset 0 (bodies may touch), friction
    0.5 (fingertips 1.5), averaged; SuperDex: penalty contact that starts at `threshold` and ramps
    over 2 * `smoothing`, friction combined by geometric mean."""
    # "clear" contact (sim2sim branch): penalty starts 0.1 mm out and ramps over 2 x 0.05 mm, well inside
    # the hole's 0.5 mm clearance. (Coarse-mesh setup: threshold 0, smoothing 0.5 mm.)
    threshold: float = 0.0001
    smoothing: float = 0.00005
    friction: float = 0.5
    fingertip_friction: float = 1.5
    # dense meshes (sim2sim branch): SuperDex samples 3 contact points per triangle, so a 12-triangle box
    # leaves the hole rim room to slide between samples. Peg and hole faces are split into triangles with
    # edges <= mesh_edge; the table (only touched by the peg's dense samples) <= table_edge. 0 = coarse.
    mesh_edge: float = 0.002
    table_edge: float = 0.02
    # ablation switches (defaults = the setup the zero-shot eval used)
    substeps: int = 2               # physics steps per 60 Hz policy step (2 -> 120 Hz, as Isaac)
    hull: bool = False              # robot links collide as convex hulls of their meshes (as PhysX / MuJoCo)
    hole_widen: float = 0.0         # extra hole clearance per side, m (see hole_boxes)


def hole_boxes(widen: float = 0.0):
    """HOLE_BOXES with each wall moved out by `widen` m: clearance per side becomes 0.5 mm + widen.
    (Cavity 21 x 31 mm, peg section 20 x 30 mm.) The y walls grow in x so the corners stay closed."""
    base, xw1, xw2, yw1, yw2 = HOLE_BOXES
    out = [base]
    for (s, c), k in ((xw1, 1), (xw2, -1)):
        out.append((s, (c[0] + k * widen, c[1], c[2])))
    for (s, c), k in ((yw1, 1), (yw2, -1)):
        out.append(((s[0] + 2 * widen, s[1], s[2]), (c[0], c[1] + k * widen, c[2])))
    return out


HULL_CACHE = Path.home() / "16831/cache/superdex_hulls"


def _hull_file(shape_file: str) -> str:
    """Path of an STL holding the convex hull of `shape_file` (written once, then reused). The bot
    builder loads link shapes from `shape_file`, so the hull has to be a file, not a ShapeHandle."""
    import trimesh
    from scipy.spatial import ConvexHull
    src = Path(shape_file)
    out = HULL_CACHE / f"{src.parent.name}__{src.stem}_hull.stl"
    if not out.exists():
        out.parent.mkdir(parents=True, exist_ok=True)
        v = trimesh.load(src, force="mesh").vertices
        # scipy's simplices form a closed surface; trimesh.convex_hull drops faces on some of these meshes,
        # and SuperDex then warns that the collider is open
        h = trimesh.Trimesh(v, ConvexHull(v).simplices, process=True)
        h.remove_unreferenced_vertices()
        h.fix_normals()
        assert h.is_watertight, f"hull of {src} is not closed"
        tmp = out.with_suffix(f".{os.getpid()}.tmp.stl")
        h.export(tmp)
        os.replace(tmp, out)
    return str(out)


def _box_mesh(size, centre=(0, 0, 0)):
    hx, hy, hz = (s / 2 for s in size)
    v = np.array([[x, y, z] for z in (-hz, hz) for y in (-hy, hy) for x in (-hx, hx)]) + np.asarray(centre, float)
    f = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
         [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]
    return v, np.array(f)


def _lpeg_mesh():
    p = np.array([[-0.125, -0.015], [0.105, -0.015], [0.125, -0.015], [0.125, 0.015],
                  [0.125, 0.065], [0.105, 0.065], [0.105, 0.015], [-0.125, 0.015]])
    n = len(p)
    v = np.vstack([np.c_[p, np.full(n, -0.01)], np.c_[p, np.full(n, 0.01)]])
    cap = [[0, 1, 6], [0, 6, 7], [1, 2, 3], [1, 3, 6], [6, 3, 4], [6, 4, 5]]
    f = [[a + n, b + n, c + n] for a, b, c in cap] + [[a, c, b] for a, b, c in cap]
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, j + n], [i, j + n, i + n]]
    return v, np.array(f)


def _axis_grid(breaks, edge):
    """Sorted coordinates containing every break, with gaps <= edge."""
    out = [breaks[0]]
    for lo, hi in zip(breaks[:-1], breaks[1:]):
        out += list(np.linspace(lo, hi, max(1, int(np.ceil((hi - lo) / edge - 1e-9))) + 1)[1:])
    return np.array(out)


def _grid_surface(boxes, edge):
    """Closed tri-mesh of the union of axis-aligned boxes [(size, centre)], every face gridded at spacing
    <= edge (as box_mesh on the sim2sim branch). Built as the boundary of a cell grid whose lines include
    every box face, so neighbouring faces share vertices and the mesh is watertight."""
    import trimesh
    lo = [np.asarray(c, float) - np.asarray(sz, float) / 2 for sz, c in boxes]
    hi = [np.asarray(c, float) + np.asarray(sz, float) / 2 for sz, c in boxes]
    g = [_axis_grid(sorted({round(float(x[k]), 9) for x in lo + hi}), edge) for k in range(3)]
    ctr = [(gk[:-1] + gk[1:]) / 2 for gk in g]
    C = np.stack(np.meshgrid(*ctr, indexing="ij"), -1)
    occ = np.zeros(C.shape[:3], bool)
    for l, h in zip(lo, hi):
        occ |= np.all((C > l) & (C < h), -1)
    pad = np.pad(occ, 1)
    V, F = [], []
    for ax in range(3):
        u, w = [k for k in range(3) if k != ax]
        for sgn in (1, -1):
            nb = np.roll(pad, -sgn, ax)[1:-1, 1:-1, 1:-1]
            for i, j, k in np.argwhere(occ & ~nb):
                idx = [i, j, k]
                fixed = g[ax][idx[ax] + (1 if sgn > 0 else 0)]
                quad = []
                for du, dw in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    pt = [0.0, 0.0, 0.0]
                    pt[ax], pt[u], pt[w] = fixed, g[u][idx[u] + du], g[w][idx[w] + dw]
                    quad.append(pt)
                n = len(V)
                V += quad
                F += [[n, n + 1, n + 2], [n, n + 2, n + 3]]
    m = trimesh.Trimesh(np.array(V), np.array(F), process=True)  # merges shared vertices
    trimesh.repair.fix_normals(m)
    assert m.is_watertight and m.volume > 0, "grid surface is not closed"
    return m.vertices, m.faces


# L-peg as boxes (same solid as _lpeg_mesh): bar 0.25 x 0.03 x 0.02 at origin + tab 0.02 x 0.05 x 0.02
LPEG_BOXES = [((0.25, 0.03, 0.02), (0.0, 0.0, 0.0)), ((0.02, 0.05, 0.02), (0.115, 0.04, 0.0))]


def _mesh(boxes, edge, coarse):
    """Dense gridded mesh of `boxes` if edge > 0, else the original coarse mesh `coarse`."""
    return _grid_surface(boxes, edge) if edge > 0 else coarse


def _tri_shape(v, f):
    return sdp.create_tri_mesh_shape(np.ascontiguousarray(v, np.float64).ravel().tolist(),
                                     np.ascontiguousarray(f, np.int32).ravel().tolist())


def _tf(pos, quat_xyzw=(0, 0, 0, 1)):
    return sdp.TransformRT(rotation=[float(x) for x in quat_xyzw], translation=[float(x) for x in pos])


def quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def random_quat_xyzw(rng):
    u1, u2, u3 = rng.random(3)
    q = np.array([np.sqrt(1 - u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
                  np.sqrt(u1) * np.sin(2 * np.pi * u3), np.sqrt(u1) * np.cos(2 * np.pi * u3)])
    return q if q[3] >= 0 else -q


def urdf_limits():
    root = ET.parse(ROBOT_URDF).getroot()
    lim = {}
    for j in root.iter("joint"):
        l = j.find("limit")
        if l is not None and j.get("type") == "revolute":
            lim[j.get("name")] = (float(l.get("lower")), float(l.get("upper")), float(l.get("effort")))
    lo, hi, eff = (np.array([lim[n][k] for n in CANON]) for k in range(3))
    return lo, hi, eff


class PegInsertEnv:
    def __init__(self, seed: int = 0, obs_delay_max: int = 1, action_delay_max: int = 1,
                 sensor_dr: bool = False, physics: PhysicsCfg | None = None, threads: int = 1):
        """obs_delay_max / action_delay_max: queue lengths as in Isaac (1 = no delay; training uses 3,
        the latency conditions 6 / 10). sensor_dr: training's object-pose delay (0-9 steps) and noise
        (1 cm, 5 deg) and joint-velocity noise (0.1 rad/s), as kept by Isaac's --keep-dr evals.
        (Training's random pushes on the peg are not modelled.)"""
        self.rng = np.random.default_rng(seed)
        self.obs_delay_max, self.action_delay_max = obs_delay_max, action_delay_max
        self.sensor_dr = sensor_dr
        # object-pose DR (delay_max, xyz noise std [m], rotation noise [deg]); True = training values
        self.obj_dr = (10, 0.01, 5.0) if sensor_dr is True else (tuple(sensor_dr) if sensor_dr else None)
        self.phys = physics or PhysicsCfg()
        self.lo, self.hi, self.effort = urdf_limits()
        if not getattr(PegInsertEnv, "_initialized", False):
            sdp.initialize(num_worker_threads=threads)
            PegInsertEnv._initialized = True
        self.scene = sdp.create_scene("tight_insertion")
        self.scene.set_gravity([0, 0, -9.81])
        self._build()
        self.hole_pos = np.zeros(3)
        self._q_prev = {}

    # ------------------------------------------------------------------ scene
    def _contact(self, friction):
        c = sdp.ContactParams()
        c.coulomb_friction_coefficient = friction
        c.penalty_threshold_default = self.phys.threshold
        c.penalty_smoothing_half_distance = self.phys.smoothing
        return c

    def _build(self):
        ctx = sdr.create_context()
        prefab = sdr.load_bot_prefab_from_urdf_file(str(ROBOT_URDF))
        prefab.joints[0].type = sdp.ArticulatedJointType.HARD
        prefab.world_from_root = _tf((0.0, 0.8, 0.0))
        for link in prefab.links:
            if self.phys.hull and link.shape_file:
                link.shape_file = _hull_file(link.shape_file)
            link.has_gravity = False                                   # Isaac: robot gravity disabled
            link.layer = "robot"
            link.contact = self._contact(self.phys.fingertip_friction if link.name in FINGERTIP_FRICTION_LINKS
                                         else self.phys.friction)
        self.prefab = prefab
        self.bot = sdr.create_bot(self.scene, prefab, ctx)
        self.robot = self.bot.get_articulated_actor()
        self.scene.enable_layer_contact_symmetric("robot", "robot", False)  # Isaac: self-collision off

        dof_names = [j.name for j in prefab.joints if j.type == sdp.ArticulatedJointType.REVOLUTE]
        assert sorted(dof_names) == sorted(CANON) and self.robot.get_num_dofs() == 29, dof_names
        self.sd_from_canon = np.array([CANON.index(n) for n in dof_names])     # x_sd = x_canon[sd_from_canon]
        self.canon_from_sd = np.array([dof_names.index(n) for n in CANON])     # x_canon = x_sd[canon_from_sd]

        ctrl = sdp.PoseControllerParams(len(prefab.links))
        tracking = list(ctrl.joint_tracking)
        for li, j in enumerate(prefab.joints):
            if j.type == sdp.ArticulatedJointType.REVOLUTE:
                k = CANON.index(j.name)
                tracking[li] = sdp.PoseTrackingParams(stiffness=float(GAINS[k, 0]), damping=float(GAINS[k, 1]),
                                                      saturation=float(self.effort[k]))
        ctrl.joint_tracking = tracking
        self.robot.add_articulated_pose_controller(ctrl)
        try:
            arm = [float(GAINS[CANON.index(j.name), 2]) if j.type == sdp.ArticulatedJointType.REVOLUTE else 0.0
                   for j in prefab.joints]
            self.robot.set_articulated_joint_inertia_params(arm)
        except Exception as e:  # noqa: BLE001
            print("armature not set:", e)

        acts = []
        self.scene.for_each_actor(lambda a: acts.append(a))
        by_name = {a.get_name(): a for a in acts}
        self.link7 = by_name["kuka_sharpa/iiwa14_link_7"]
        self.tips = [by_name[f"kuka_sharpa/{n}"] for n in FINGERTIP_LINKS]

        c = self._contact(self.phys.friction)
        self.table = self.scene.create_rigid_actor(name="table", shape=_tri_shape(*_mesh([(TABLE_SIZE, (0, 0, 0))], self.phys.table_edge, _box_mesh(TABLE_SIZE))),
                                                   world_from_local=_tf((0, 0, TABLE_Z)), is_static=True, contact=c)
        # Hole: 5 boxes; dynamic-but-pinned is not needed, the hole only moves at reset (kinematic in Isaac).
        self.hole = [self.scene.create_rigid_actor(name=f"hole_{i}", shape=_tri_shape(*_mesh([(s, ctr)], self.phys.mesh_edge, _box_mesh(s, ctr))),
                                                   world_from_local=_tf((0, 0, TABLE_TOP)), is_static=True,
                                                   contact=self._contact(self.phys.friction))
                     for i, (s, ctr) in enumerate(hole_boxes(self.phys.hole_widen))]
        self.peg = self.scene.create_rigid_actor(name="peg", shape=_tri_shape(*_mesh(LPEG_BOXES, self.phys.mesh_edge, _lpeg_mesh())),
                                                 world_from_local=_tf((0, 0, 1.0)), contact=c,
                                                 mass=PEG_MASS, center_of_mass=list(PEG_COM))
        try:
            self.peg.set_inertia_properties(PEG_MASS, list(PEG_COM), list(PEG_INERTIA))
        except Exception as e:  # noqa: BLE001
            print("peg inertia not set:", e)

    # ------------------------------------------------------------------ state
    def _pose(self, actor, key):
        t = actor.get_root_transform()
        q = np.asarray(t.rotation, float)
        prev = self._q_prev.get(key)
        if prev is not None and np.dot(prev, q) < 0:  # keep quaternion sign continuous, like PhysX
            q = -q
        self._q_prev[key] = q
        return np.asarray(t.translation, float), q

    def _joint_state(self):
        n = 29
        q, v = sdp.DynamicArrayReal(n), sdp.DynamicArrayReal(n)
        self.robot.get_articulated_pose(q)
        self.robot.get_articulated_joint_velocities(v)
        return np.array(q)[self.canon_from_sd], np.array(v)[self.canon_from_sd]

    # ------------------------------------------------------------------ episode
    def reset(self):
        self.hole_pos = np.array([*self.rng.uniform([-0.1875, -0.1], [0.1875, 0.1]), TABLE_TOP])
        for a in self.hole:
            a.set_root_transform(_tf(self.hole_pos))
        self.robot.set_articulated_pose_from_joints(DEFAULT_Q[self.sd_from_canon].tolist())
        self.robot.set_articulated_joint_velocities([0.0] * 29)
        self.targets = DEFAULT_Q.copy()
        self.robot.set_articulated_target_pose(self.targets[self.sd_from_canon].tolist())
        peg_pos = np.array([*self.rng.uniform(-0.1, 0.1, 2), TABLE_Z + 0.25 + self.rng.uniform(-0.02, 0.02)])
        self._q_prev = {}
        q0 = random_quat_xyzw(self.rng)
        self.peg.set_root_transform(_tf(peg_pos, q0))
        self.peg.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self._q_prev["peg"] = q0
        self.goal_noise = np.array([*self.rng.uniform(-0.002, 0.002, 2), 0.0])
        self.successes, self.near_goal_steps, self.ep_len, self.total_steps = 0, 0, 0, 0
        self._set_goal()
        self.obs_queue, self.act_queue, self.obj_queue = None, None, None
        return self._observe()

    def reset_to(self, robot_q, peg_pos, peg_quat_xyzw, hole_pos, goal_noise):
        """Reset to a given start (e.g. a start state recorded in Isaac) instead of sampling one.
        robot_q in canonical order; the joint targets start at robot_q, velocities at 0, as in Isaac."""
        self.hole_pos = np.asarray(hole_pos, float)
        for a in self.hole:
            a.set_root_transform(_tf(self.hole_pos))
        robot_q = np.asarray(robot_q, float)
        self.robot.set_articulated_pose_from_joints(robot_q[self.sd_from_canon].tolist())
        self.robot.set_articulated_joint_velocities([0.0] * 29)
        self.targets = robot_q.copy()
        self.robot.set_articulated_target_pose(self.targets[self.sd_from_canon].tolist())
        self._q_prev = {}
        q0 = np.asarray(peg_quat_xyzw, float)
        self.peg.set_root_transform(_tf(np.asarray(peg_pos, float), q0))
        self.peg.set_velocity([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
        self._q_prev["peg"] = q0
        self.goal_noise = np.asarray(goal_noise, float)
        self.successes, self.near_goal_steps, self.ep_len, self.total_steps = 0, 0, 0, 0
        self._set_goal()
        self.obs_queue, self.act_queue, self.obj_queue = None, None, None
        return self._observe()

    def _set_goal(self):
        self.goal_pos = self.hole_pos + GOALS_REL[min(self.successes, 1)]
        self.goal_R = quat_to_mat(GOAL_QUAT_XYZW)

    def _keypoints(self, pos, R, half):
        return pos + (CORNERS * half) @ R.T

    def _raw_obs(self):
        q, v = self._joint_state()
        p7, q7 = self._pose(self.link7, "palm")
        R7 = quat_to_mat(q7)
        palm = p7 + R7 @ PALM_OFFSET
        tips = []
        for i, a in enumerate(self.tips):
            t = a.get_root_transform()
            tips.append(np.asarray(t.translation) + quat_to_mat(t.rotation) @ PAD_OFFSET - palm)
        po, qo = self._pose(self.peg, "peg")
        if self.sensor_dr:
            po, qo = self._noisy_object(po, qo, *self.obj_dr)
            v = v + self.rng.normal(0.0, 0.1, v.shape)
        Ro = quat_to_mat(qo)
        kp_obj = self._keypoints(po, Ro, OBS_KP_HALF)
        kp_goal = self._keypoints(self.goal_pos, self.goal_R, OBS_KP_HALF)
        obs = np.concatenate([
            2 * (q - self.lo) / (self.hi - self.lo) - 1, v, self.targets, palm, q7, qo, np.concatenate(tips),
            (kp_obj - palm).ravel(), (kp_obj - kp_goal).ravel(), OBJECT_SCALES])
        assert obs.shape == (140,)
        return obs

    def _noisy_object(self, pos, quat, delay_max=10, pos_std=0.01, rot_deg=5.0):
        st = np.concatenate([pos, quat])
        if self.obj_queue is None:
            self.obj_queue = np.repeat(st[None], delay_max, 0)
        self.obj_queue = np.roll(self.obj_queue, 1, 0)
        self.obj_queue[0] = st
        st = self.obj_queue[self.rng.integers(delay_max)]
        p = st[:3] + self.rng.normal(0.0, pos_std, 3)
        axis = self.rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        ang = np.deg2rad(self.rng.uniform(-rot_deg, rot_deg))
        qn = np.array([*(axis * np.sin(ang / 2)), np.cos(ang / 2)])
        x1, y1, z1, w1 = qn
        x2, y2, z2, w2 = st[3:]
        q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
        return p, q

    def _observe(self):
        obs = self._raw_obs()
        if self.obs_delay_max > 1:   # Isaac: whole vector delayed, queue flushed at episode start
            if self.obs_queue is None:
                self.obs_queue = np.repeat(obs[None], self.obs_delay_max, 0)
            self.obs_queue = np.roll(self.obs_queue, 1, 0)
            self.obs_queue[0] = obs
            obs = self.obs_queue[self.rng.integers(self.obs_delay_max)].copy()
        obs = np.clip(obs, -10, 10)
        obs[125:137] -= np.tile(self.goal_noise, 4)
        return np.clip(obs, -10, 10).astype(np.float32)

    def step(self, action):
        a = np.clip(np.asarray(action, float), -1, 1)
        if self.action_delay_max > 1:
            if self.act_queue is None:
                self.act_queue = np.repeat(a[None], self.action_delay_max, 0)
            self.act_queue = np.roll(self.act_queue, 1, 0)
            self.act_queue[0] = a
            a = self.act_queue[self.rng.integers(self.action_delay_max)]
        prev = self.targets
        lo, hi = self.lo, self.hi
        arm_raw = np.clip(prev[:7] + 1.5 * POLICY_DT * a[:7], lo[:7], hi[:7])
        arm = np.clip(0.1 * arm_raw + 0.9 * prev[:7], lo[:7], hi[:7])
        hand_raw = lo[7:] + 0.5 * (a[7:] + 1) * (hi[7:] - lo[7:])
        hand = np.clip(0.1 * hand_raw + 0.9 * prev[7:], lo[7:], hi[7:])
        self.targets = np.concatenate([arm, hand])
        self.robot.set_articulated_target_pose(self.targets[self.sd_from_canon].tolist())
        for _ in range(self.phys.substeps):
            self.scene.step(POLICY_DT / self.phys.substeps)
        self.ep_len += 1
        self.total_steps += 1

        # success / termination (eval protocol: consecutive near-goal steps)
        po, qo = self._pose(self.peg, "peg")
        d = np.linalg.norm(self._keypoints(po, quat_to_mat(qo), SUCCESS_KP_HALF)
                           - self._keypoints(self.goal_pos, self.goal_R, SUCCESS_KP_HALF), axis=1).max()
        self.near_goal_steps = self.near_goal_steps + 1 if d <= SUCCESS_TOL else 0
        info = {"goal_dist": float(d)}
        if self.near_goal_steps >= SUCCESS_STEPS and self.successes < 2:
            self.successes += 1
            self.ep_len, self.near_goal_steps = 0, 0
            if self.successes < 2:
                self._set_goal()
        tip_d = [np.linalg.norm(np.asarray(t.get_root_transform().translation) - po) for t in self.tips]
        done, reason = False, None
        if po[2] < 0.1:
            done, reason = True, "fall"
        elif self.successes >= 2:
            done, reason = True, "success"      # eval scores successes >= 2; retract not needed for the metric
        elif max(tip_d) > 1.5:
            done, reason = True, "hand_far"
        elif self.ep_len >= MAX_EP_LEN:
            done, reason = True, "timeout"
        info.update(successes=self.successes, reason=reason, steps=self.total_steps)
        return self._observe(), done, info
