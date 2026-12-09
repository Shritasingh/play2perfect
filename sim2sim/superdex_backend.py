"""SuperDex (facebookresearch/project_superdex) backend for the Play2Perfect sim2sim eval.

One SuperDex scene per trial, built from the same assets Isaac uses:
  * robot: the KUKA+Sharpa URDF with each collision mesh replaced by its convex
    hull (what Isaac and MuJoCo collide with; see hull_urdf.py), base welded at
    (0, 0.8, 0), gravity off on every link, no robot-robot contact, hand
    armature as joint inertia, joint-space PD via SuperDex's articulated pose
    controller (solver-level spring-damper, Isaac's kp/kd, URDF effort limit as
    saturation, target velocity forced to 0 like Isaac's position drives);
  * peg: free articulated body of the URDF's two boxes (implicit box shapes,
    welded), each with its uniform-density share of the URDF mass, so the total
    mass/CoM/inertia equal the URDF's; hole: 5 static implicit boxes; table:
    static box; ground plane;
  * friction 0.5, fingertip links 2.0: SuperDex combines Coulomb coefficients
    by geometric mean, so fingertip-vs-0.5 contacts get 1.0 = PhysX's average.
SuperDex's own contact model (penalty, elasto-plastic friction) and fully
implicit integrator are left at their defaults; step = Isaac's 1/120 s.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
ROBOT_URDF = REPO / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
HOLE_URDF = REPO / "assets/urdf/peg_in_hole/holes/hole_tol0p5mm/hole_tol0p5mm.urdf"
HULL_DIR = REPO / "results/sim2sim/cache/sharpa_hulls"
ROBOT_BASE = (0.0, 0.8, 0.0)
TABLE_POS = (0.0, 0.0, 0.38)
TABLE_HALF = (0.2375, 0.2, 0.15)
PALM = "iiwa14_link_7"
FINGERTIPS = ("left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP")
FINGER_PAD_LINKS = tuple(f"left_{f}_{p}" for f in ("index", "middle", "ring", "thumb", "pinky")
                         for p in ("DP", "elastomer", "fingertip"))
PHYSX_DT = 1.0 / 120.0
DECIMATION = 2
# L-peg = main bar A (0.25 x 0.03 x 0.02 at origin) + tab B (0.02 x 0.08 x 0.02 at (0.115, 0.025, 0));
# uniform density 317.6 kg/m^3 -> masses below sum to the URDF's 0.0578 kg (see lpeg_matchedmass.urdf).
PEG_BOXES = (((0.0, 0.0, 0.0), (0.25, 0.03, 0.02), 0.047640),
             ((0.115, 0.025, 0.0), (0.02, 0.08, 0.02), 0.010160))

SD_DEFAULTS = dict(
    substeps=1,              # SuperDex steps per Isaac physics step (1 -> dt = 1/120 s)
    robot_friction=0.5,
    pad_friction=2.0,        # geometric mean with 0.5 -> 1.0
    object_friction=0.5,
    contact=None,            # dict of ContactParams overrides applied to every actor
    mesh_edge=0.002,         # triangle size [m] of the peg and hole box meshes (contact sample spacing)
    table_edge=0.02,         # the table only meets the peg's (dense) samples, so it can be coarse
    pd="explicit",           # "explicit": JSC-style PD torque kp*(q*-q) - kd*qd, clamped at effort, recomputed
                             #   every substep and applied with set_external_forces_on_dofs (Isaac's PD law);
                             # "pose_controller": SuperDex's solver-level articulated pose controller
)

_sdp = _sdr = None


def _init():
    global _sdp, _sdr
    if _sdp is None:
        import superdex.physics as sdp
        import superdex.robotics as sdr
        try:
            sdp.initialize(num_worker_threads=0)
        except RuntimeError:  # already initialized in this process
            pass
        _sdp, _sdr = sdp, sdr
    return _sdp, _sdr


def _q(wxyz):
    sdp = _sdp
    w, x, y, z = (float(v) for v in wxyz)
    return sdp.Quaternion(x, y, z, w)


def _T(pos=(0, 0, 0), wxyz=(1, 0, 0, 0)):
    return _sdp.TransformRT(_q(wxyz), [float(v) for v in pos])


def _contact(fric, cfg):
    c = _sdp.ContactParams()
    c.coulomb_friction_coefficient = float(fric)
    for k, v in (cfg.get("contact") or {}).items():
        setattr(c, k, v)
    return c


def _box_inertia(m, size):
    a, b, c = size
    return [m / 12 * (b * b + c * c), 0.0, 0.0, m / 12 * (a * a + c * c), 0.0, m / 12 * (a * a + b * b)]


def box_mesh(size, edge):
    """Closed, outward-wound box mesh centred at the origin, every face gridded at spacing <= edge."""
    import trimesh
    h = np.asarray(size, float) / 2
    V, F = [], []
    for ax in range(3):
        u, w = [a for a in range(3) if a != ax]
        nu, nw = (max(1, int(np.ceil(size[a] / edge))) for a in (u, w))
        gu, gw = np.linspace(-h[u], h[u], nu + 1), np.linspace(-h[w], h[w], nw + 1)
        for sgn in (-1.0, 1.0):
            base = sum(len(v) for v in V)
            P = np.zeros(((nu + 1) * (nw + 1), 3))
            P[:, ax] = sgn * h[ax]
            P[:, u] = np.repeat(gu, nw + 1)
            P[:, w] = np.tile(gw, nu + 1)
            V.append(P)
            idx = lambda a, b: base + a * (nw + 1) + b  # noqa: E731
            for a in range(nu):
                for b in range(nw):
                    F += [[idx(a, b), idx(a + 1, b), idx(a + 1, b + 1)], [idx(a, b), idx(a + 1, b + 1), idx(a, b + 1)]]
    m = trimesh.Trimesh(np.concatenate(V), np.array(F), process=True)  # merges the shared edge vertices
    trimesh.repair.fix_normals(m)
    assert m.is_watertight and m.volume > 0, size
    return m


_SHAPES = {}


def _box_mesh_shape(size, edge):
    """Box tri-mesh shape for SuperDex (it bakes an SDF), cached by size.

    SuperDex tests contact at quadrature points on each body's triangles (P1Q3: 3 per triangle), so a
    12-triangle box has only ~6 contact points per face and an edge (the hole's rim) slides between
    them; the faces are gridded at `edge` spacing instead.
    """
    key = (tuple(round(float(v), 7) for v in size), float(edge))
    if key not in _SHAPES:
        m = box_mesh(size, edge)
        real = np.float64 if _sdp.uses_double_precision() else np.float32
        _SHAPES[key] = _sdp.create_tri_mesh_shape(coordinates=m.vertices.astype(real).ravel(),
                                                  connectivity=m.faces.astype(np.int32).ravel())
    return _SHAPES[key]


def _hole_boxes():
    out = []
    for col in ET.parse(HOLE_URDF).getroot().iter("collision"):
        xyz = [float(v) for v in col.find("origin").get("xyz").split()]
        size = [float(v) for v in col.find("geometry/box").get("size").split()]
        out.append((xyz, size))
    return out


class SuperdexBatch:
    def __init__(self, canon_names, gains, B, cfg=None):
        sdp, sdr = _init()
        from sim2sim.hull_urdf import hull_urdf
        self.cfg = {**SD_DEFAULTS, **(cfg or {})}
        self.urdf = str(hull_urdf(ROBOT_URDF, HULL_DIR))
        self.canon, self.gains, self.B = list(canon_names), gains, B
        self.ctx = sdr.create_context()
        self.hole_boxes = _hole_boxes()
        self.scenes = [None] * B
        self.robots = [None] * B
        self.pegs = [None] * B
        self.trial_actors = [[] for _ in range(B)]
        self._last = None
        self.unstable = np.zeros(B, bool)
        self.dt = PHYSX_DT / self.cfg["substeps"]

    # ------------------------------------------------------------------ build
    def _make_robot(self, scene, q0):
        sdp, sdr = _sdp, _sdr
        cfg = self.cfg
        pf = sdr.load_bot_prefab_from_urdf_file(self.urdf)
        pf.joints[0].type = sdp.ArticulatedJointType.HARD
        pf.world_from_root = _T(ROBOT_BASE)
        for link in pf.links:
            link.has_gravity = False
            link.layer = "robot"
            fr = cfg["pad_friction"] if link.name in FINGER_PAD_LINKS else cfg["robot_friction"]
            link.contact = _contact(fr, cfg)
        dof_of, d = {}, 0
        for j in pf.joints:
            if j.type == sdp.ArticulatedJointType.REVOLUTE:
                dof_of[j.name] = d
                d += 1
                # the loader imports URDF <dynamics damping> as passive joint damping; Isaac's drives
                # replace it (and MuJoCo zeroes it), so drop it here too
                fr = j.friction
                fr.viscous = 0.0
                j.friction = fr
                j.inertia = float(self.gains[j.name][2]) if self.gains[j.name][2] > 0 else None
        bot = sdr.create_bot(scene, pf, self.ctx)
        act = bot.get_articulated_actor()
        n = act.get_num_dofs()
        assert n == len(self.canon) == d, (n, d)
        self.dof_idx = np.array([dof_of[name] for name in self.canon])
        link_names = [l.name for l in pf.links]
        self.palm_link = link_names.index(PALM)
        self.ft_links = [link_names.index(n_) for n_ in FINGERTIPS]
        self.n_links = len(link_names)
        # joint k connects link k to its parent (prefab joints/links are index-aligned)
        pc = sdp.PoseControllerParams(len(link_names))
        for k, j in enumerate(pf.joints):
            if j.name in self.gains:
                kp, kd, _arm, effort = self.gains[j.name]
                pc.joint_tracking[k] = sdp.PoseTrackingParams(stiffness=kp, damping=kd, saturation=effort / kp)  # caps elastic torque at effort
        pose = np.zeros(n)
        pose[self.dof_idx] = q0
        act.set_articulated_pose_from_joints(pose.tolist())
        if self.cfg["pd"] == "pose_controller":
            act.add_articulated_pose_controller(pc)
            act.set_articulated_target_pose(pose.tolist())
        # per-DoF gains in actor DoF order, for the explicit PD path
        kp = np.zeros(n); kd = np.zeros(n); eff = np.zeros(n)
        for c, name in enumerate(self.canon):
            kp[self.dof_idx[c]], kd[self.dof_idx[c]], _a, eff[self.dof_idx[c]] = self.gains[name]
        self.kp, self.kd, self.eff = kp, kd, eff
        self.all_dofs = np.arange(n, dtype=np.int32)
        self.real = np.float64 if sdp.uses_double_precision() else np.float32
        return act

    def _make_peg(self, scene, pos, wxyz):
        sdp = _sdp
        links, joints = [], []
        for k, (off, size, m) in enumerate(PEG_BOXES):
            shape = _box_mesh_shape(size, self.cfg["mesh_edge"])  # dynamic links need a mesh (SDF) collider
            links.append(sdp.ArticulatedLinkParams(
                name=f"peg{k}", parent_link=k - 1, parent_joint_from_link=_T(), shape=shape, layer="peg",
                contact=_contact(self.cfg["object_friction"], self.cfg), has_gravity=True, mass=m,
                center_of_mass=[0, 0, 0], moment_of_inertia=_box_inertia(m, size)))
            joints.append(sdp.ArticulatedJointParams(
                name=f"pegj{k}", type=sdp.ArticulatedJointType.FREE if k == 0 else sdp.ArticulatedJointType.HARD,
                parent_link_from_joint=_T() if k == 0 else _T(off)))
        return scene.create_articulated_actor(name="peg", world_from_root=_T(pos, wxyz), joints=joints, links=links)

    def _static_box(self, scene, name, pos, half, wxyz=(1, 0, 0, 0), edge=None):
        sdp = _sdp
        shape = _box_mesh_shape([2 * h for h in half], edge or self.cfg["mesh_edge"])
        return scene.create_rigid_actor(name=name, layer="static", shape=shape, world_from_local=_T(pos, wxyz),
                                        is_static=True, contact=_contact(self.cfg["object_friction"], self.cfg))

    def _make_slot(self, i, q):
        """Scene + robot + table + ground for batch slot i (robot SDF baking is slow: ~20 s)."""
        sdp = _sdp
        scene = sdp.create_scene(f"slot{i}")
        scene.set_gravity([0, 0, -9.81])
        scene.enable_layer_contact_symmetric("robot", "robot", False)
        scene.enable_layer_contact_symmetric("static", "static", False)
        self.robots[i] = self._make_robot(scene, q)
        plane = sdp.create_plane_shape(normal=[0, 0, 1], distance=0)
        scene.create_rigid_actor(name="ground", layer="static", shape=plane, is_static=True,
                                 contact=_contact(self.cfg["object_friction"], self.cfg))
        self._static_box(scene, "table", TABLE_POS, TABLE_HALF, edge=self.cfg["table_edge"])
        self.scenes[i] = scene
        self.trial_actors[i] = []

    def set_start(self, i, q, qd, obj_pos, obj_quat, hole_pos, hole_quat):
        """Start a new trial in slot i, reusing its robot; peg and hole are rebuilt."""
        if self.scenes[i] is None:
            self._make_slot(i, q)
        scene, act = self.scenes[i], self.robots[i]
        for a in self.trial_actors[i]:
            scene.destroy_actor(a)
        n = len(self.canon)
        pose = np.zeros(n); pose[self.dof_idx] = q
        vel = np.zeros(n); vel[self.dof_idx] = qd
        act.set_articulated_pose_from_joints(pose.tolist())
        act.set_articulated_joint_velocities(vel.tolist())
        if self.cfg["pd"] == "pose_controller":
            act.set_articulated_target_pose(pose.tolist())
        peg = self._make_peg(scene, obj_pos, obj_quat)
        holes = []
        from sim2sim.task_core import quat_apply
        for k, (xyz, size) in enumerate(self.hole_boxes):
            p = np.asarray(hole_pos) + quat_apply(np.asarray(hole_quat, float), np.asarray(xyz, float))
            holes.append(self._static_box(scene, f"hole{k}", p, [s / 2 for s in size], hole_quat))
        self.pegs[i] = peg
        self.trial_actors[i] = [peg, *holes]
        self.unstable[i] = False

    # ------------------------------------------------------------------- step
    def step(self, targets, live):
        n = len(self.canon)
        zeros = [0.0] * n
        buf = _sdp.DynamicArrayReal(n)
        for i in np.nonzero(live)[0]:
            act, scene = self.robots[i], self.scenes[i]
            pose = np.zeros(n); pose[self.dof_idx] = targets[i]
            try:
                if self.cfg["pd"] == "pose_controller":
                    act.set_articulated_target_pose(pose.tolist())
                for _ in range(DECIMATION * self.cfg["substeps"]):
                    if self.cfg["pd"] == "pose_controller":
                        act.set_articulated_target_velocity(zeros)
                    else:
                        act.get_articulated_pose(buf); q = np.array(buf)
                        act.get_articulated_joint_velocities(buf); qd = np.array(buf)
                        tau = np.clip(self.kp * (pose - q) - self.kd * qd, -self.eff, self.eff)
                        act.set_external_forces_on_dofs(dof_indices=self.all_dofs, force_values=tau.astype(self.real))
                    scene.step(self.dt)
            except Exception:  # solver failure -> mark trial unstable, freeze it
                self.unstable[i] = True

    def _links(self, actor, n):
        arr = _sdp.DynamicArrayTransformRT(n)
        actor.get_articulated_link_transforms(arr)
        out = np.empty((n, 7))
        for k in range(n):
            t = arr[k]
            x, y, z, w = t.rotation.tolist()
            p = t.translation
            out[k] = [p[0], p[1], p[2], w, x, y, z]
        return out

    def state(self):
        from sim2sim.task_core import SimState
        B, nj = self.B, len(self.canon)
        q = np.zeros((B, nj)); qd = np.zeros((B, nj))
        palm = np.zeros((B, 7)); ft = np.zeros((B, 5, 7)); obj = np.zeros((B, 7))
        buf = _sdp.DynamicArrayReal(nj)
        for i in range(B):
            if self.unstable[i] and self._last is not None:
                q[i], qd[i], palm[i], ft[i], obj[i] = (a[i] for a in self._last)
                continue
            try:
                act = self.robots[i]
                act.get_articulated_pose(buf); q[i] = np.array(buf)[self.dof_idx]
                act.get_articulated_joint_velocities(buf); qd[i] = np.array(buf)[self.dof_idx]
                L = self._links(act, self.n_links)
                palm[i] = L[self.palm_link]; ft[i] = L[self.ft_links]
                obj[i] = self._links(self.pegs[i], 2)[0]
            except Exception:
                self.unstable[i] = True
            if not (np.isfinite(q[i]).all() and np.isfinite(obj[i]).all() and np.isfinite(ft[i]).all()):
                self.unstable[i] = True
                q[i] = qd[i] = 0.0; palm[i] = ft[i] = obj[i] = 0.0; obj[i, 3] = palm[i, 3] = 1.0; ft[i, :, 3] = 1.0
        self._last = (q.copy(), qd.copy(), palm.copy(), ft.copy(), obj.copy())
        return SimState(q=q, qd=qd, palm=palm, ft=ft, obj=obj)
