"""MuJoCo backend for the Play2Perfect sim2sim eval (KUKA iiwa14 + Sharpa hand).

Scene built with MjSpec from the SAME URDFs Isaac uses, matching the Isaac
setup where MuJoCo has an equivalent:
  * robot: fixed base at (0, 0.8, 0), fused fixed links, convex-hull mesh
    colliders, gravity off (gravcomp=1), no self-collision, joint-space PD
    position actuators with Isaac's kp/kd, URDF effort limits, hand armature;
  * peg: free body, URDF boxes + mass/inertia; hole: kinematic (mocap) boxes;
    table: static box, top at z=0.53; ground plane;
  * friction 0.5 everywhere, 1.0 on fingertip (DP) links: MuJoCo combines by
    max, PhysX by average, so this reproduces PhysX's (1.5+0.5)/2 = 1.0;
  * 60 Hz control, PD target held for 2 x 1/120 s like Isaac (decimation 2).
MuJoCo-only choices (fixed a priori, see MJ_DEFAULTS) are the solver settings.
"""

from __future__ import annotations

import re
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
ROBOT_URDF = REPO / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
PEG_URDF = REPO / "assets/urdf/peg_in_hole/lpeg_matchedmass/lpeg_matchedmass.urdf"
HOLE_URDF = REPO / "assets/urdf/peg_in_hole/holes/hole_tol0p5mm/hole_tol0p5mm.urdf"
ROBOT_BASE = (0.0, 0.8, 0.0)
TABLE_POS = (0.0, 0.0, 0.38)
TABLE_HALF = (0.2375, 0.2, 0.15)
PALM = "iiwa14_link_7"
FINGERTIPS = ("left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP")
PHYSX_DT = 1.0 / 120.0
DECIMATION = 2

MJ_DEFAULTS = dict(
    substeps=10,          # MuJoCo steps per Isaac physics step -> dt = 1/1200 s
    integrator="implicitfast",
    cone="elliptic",
    impratio=10.0,
    iterations=100,
    ls_iterations=50,
    solref=None,          # None = MuJoCo default (0.02, 1)
    solimp=None,          # None = MuJoCo default (0.9, 0.95, 0.001, 0.5, 2)
    condim=3,
    noslip_iterations=0,
)

# contype/conaffinity bits: robot never collides with itself, everything else as in Isaac.
ROBOT_BITS = (2, 0)
OBJECT_BITS = (1, 3)
STATIC_BITS = (1, 2)


def _robot_spec(robot_cfg):
    txt = ROBOT_URDF.read_text()
    inj = ('<mujoco><compiler meshdir="%s/" strippath="false" discardvisual="true" '
           'fusestatic="true" balanceinertia="true"/></mujoco>' % ROBOT_URDF.parent)
    txt = re.sub(r"(<robot[^>]*>)", r"\1" + inj, txt, count=1)
    tmp = Path(tempfile.mkdtemp()) / "robot.urdf"
    tmp.write_text(txt)
    return mujoco.MjSpec.from_file(str(tmp))


def _boxes(urdf):
    out = []
    for col in ET.parse(urdf).getroot().iter("collision"):
        o = col.find("origin")
        xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
        size = [float(v) for v in col.find("geometry/box").get("size").split()]
        out.append((xyz, size))
    return out


def _inertial(urdf):
    inl = ET.parse(urdf).getroot().find("link/inertial")
    m = float(inl.find("mass").get("value"))
    pos = [float(v) for v in inl.find("origin").get("xyz").split()]
    I = inl.find("inertia")
    g = lambda k: float(I.get(k, 0))  # noqa: E731
    return m, pos, [g("ixx"), g("iyy"), g("izz"), g("ixy"), g("ixz"), g("iyz")]


def build_model(canon_names, gains, cfg=None):
    """gains: dict name -> (kp, kd, armature, effort)."""
    cfg = {**MJ_DEFAULTS, **(cfg or {})}
    spec = _robot_spec(cfg)
    spec.option.timestep = PHYSX_DT / cfg["substeps"]
    spec.option.integrator = getattr(mujoco.mjtIntegrator, f"mjINT_{cfg['integrator'].upper()}")
    spec.option.cone = getattr(mujoco.mjtCone, f"mjCONE_{cfg['cone'].upper()}")
    spec.option.impratio = cfg["impratio"]
    spec.option.iterations = cfg["iterations"]
    spec.option.ls_iterations = cfg["ls_iterations"]
    spec.option.noslip_iterations = cfg["noslip_iterations"]
    spec.option.gravity = [0, 0, -9.81]

    def style(g, bits, fric):
        g.contype, g.conaffinity = bits
        g.friction = [fric, 0.005, 0.0001]
        g.condim = cfg["condim"]
        if cfg["solref"] is not None:
            g.solref = cfg["solref"]
        if cfg["solimp"] is not None:
            g.solimp = cfg["solimp"]

    # robot: move base, gravcomp, colliders, joints
    for b in spec.bodies:
        if b.name == "world":
            continue
        b.gravcomp = 1.0
    for g in spec.geoms:
        body = g.parent.name if hasattr(g, "parent") else ""
        style(g, ROBOT_BITS, 1.0 if body in FINGERTIPS else 0.5)
    # the URDF's root link (link_0) is fused into world: shift robot subtree
    root_children = [b for b in spec.worldbody.bodies]
    for b in root_children:
        b.pos = np.asarray(b.pos) + np.asarray(ROBOT_BASE)
    for g in list(spec.worldbody.geoms):
        g.pos = np.asarray(g.pos) + np.asarray(ROBOT_BASE)
    for j in spec.joints:
        j.damping = [0.0, 0.0, 0.0]
        j.frictionloss = 0.0
        j.armature = gains[j.name][2]
    for name in canon_names:
        kp, kd, _arm, effort = gains[name]
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp
        a.biasprm[0:3] = [0.0, -kp, -kd]
        a.forcelimited = True
        a.forcerange = [-effort, effort]

    wb = spec.worldbody
    floor = wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[5, 5, 0.1])
    style(floor, STATIC_BITS, 0.5)
    table = wb.add_body(name="table", pos=list(TABLE_POS))
    style(table.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(TABLE_HALF)), STATIC_BITS, 0.5)

    hole = wb.add_body(name="hole", mocap=True, pos=[0, 0, 0.53])
    for k, (xyz, size) in enumerate(_boxes(HOLE_URDF)):
        style(hole.add_geom(name=f"hole{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=xyz,
                            size=[s / 2 for s in size]), STATIC_BITS, 0.5)

    peg = wb.add_body(name="peg", pos=[0, 0, 1.0])
    peg.add_freejoint(name="peg")
    m, cpos, (ixx, iyy, izz, ixy, ixz, iyz) = _inertial(PEG_URDF)
    peg.mass = m
    peg.ipos = cpos
    peg.fullinertia = [ixx, iyy, izz, ixy, ixz, iyz]
    peg.explicitinertial = True
    for k, (xyz, size) in enumerate(_boxes(PEG_URDF)):
        g = peg.add_geom(name=f"peg{k}", type=mujoco.mjtGeom.mjGEOM_BOX, pos=xyz, size=[s / 2 for s in size])
        style(g, OBJECT_BITS, 0.5)
        g.mass = 0.0  # inertia comes from the URDF <inertial>
    model = spec.compile()
    return model, cfg


class MujocoBatch:
    """B independent MuJoCo worlds stepped in lockstep (one MjData each)."""

    def __init__(self, canon_names, gains, B, cfg=None):
        self.model, self.cfg = build_model(canon_names, gains, cfg)
        m = self.model
        self.B = B
        self.data = [mujoco.MjData(m) for _ in range(B)]
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in canon_names]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.dadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in canon_names])
        self.palm = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, PALM)
        self.ft = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in FINGERTIPS]
        self.peg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "peg")
        pj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "peg")
        self.peg_q, self.peg_d = m.jnt_qposadr[pj], m.jnt_dofadr[pj]
        self.unstable = np.zeros(B, bool)

    def set_start(self, i, q, qd, obj_pos, obj_quat, hole_pos, hole_quat):
        d = self.data[i]
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.qadr] = q
        d.qvel[self.dadr] = qd
        d.qpos[self.peg_q:self.peg_q + 3] = obj_pos
        d.qpos[self.peg_q + 3:self.peg_q + 7] = obj_quat
        d.mocap_pos[0] = hole_pos
        d.mocap_quat[0] = hole_quat
        d.ctrl[self.act] = q
        mujoco.mj_forward(self.model, d)
        self.unstable[i] = False

    def step(self, targets, live):
        n = DECIMATION * self.cfg["substeps"]
        for i in np.nonzero(live)[0]:
            d = self.data[i]
            d.ctrl[self.act] = targets[i]
            mujoco.mj_step(self.model, d, nstep=n)
            if d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0 or not np.isfinite(d.qpos).all():
                self.unstable[i] = True

    def state(self):
        from .task_core import SimState
        B = self.B
        q = np.empty((B, 29)); qd = np.empty((B, 29))
        palm = np.empty((B, 7)); ft = np.empty((B, 5, 7)); obj = np.empty((B, 7))
        for i, d in enumerate(self.data):
            q[i] = d.qpos[self.qadr]; qd[i] = d.qvel[self.dadr]
            palm[i, :3] = d.xpos[self.palm]; palm[i, 3:] = d.xquat[self.palm]
            ft[i, :, :3] = d.xpos[self.ft]; ft[i, :, 3:] = d.xquat[self.ft]
            obj[i, :3] = d.qpos[self.peg_q:self.peg_q + 3]; obj[i, 3:] = d.qpos[self.peg_q + 3:self.peg_q + 7]
        return SimState(q=q, qd=qd, palm=palm, ft=ft, obj=obj)


def kuka_sharpa_gains():
    """name -> (kp, kd, armature, effort) from isaacsimenvs robots.py + URDF limits."""
    import ast
    src = (REPO / "isaacsimenvs/tasks/play/robots.py").read_text()
    tree = ast.parse(src)
    vals = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "RobotSpec":
            kw = {k.arg: k.value for k in node.keywords}
            if ast.literal_eval(kw["name"]) != "kuka_sharpa":
                continue
            for key in ("arm_stiffness", "arm_damping", "hand_stiffness", "hand_damping", "hand_armature"):
                vals[key] = ast.literal_eval(kw[key])
    effort = {}
    for j in ET.parse(ROBOT_URDF).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None:
            effort[j.get("name")] = float(lim.get("effort"))
    out = {}
    for n, kp in vals["arm_stiffness"].items():
        out[n] = (kp, vals["arm_damping"][n], 0.0, effort[n])
    for n, kp in vals["hand_stiffness"].items():
        out[n] = (kp, vals["hand_damping"][n], vals["hand_armature"][n], effort[n])
    return out
