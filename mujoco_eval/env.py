"""tight_insertion (peg-in-hole) task in MuJoCo, matching the Isaac eval protocol
(superdex_eval/ISAAC_TASK_SPEC.md) and the SuperDex port (superdex_eval/env.py) step for step.

Everything the policy sees is identical to the SuperDex port: 140-D observation, action pipeline
(arm delta accumulator 1.5 * dt * a with EMA 0.1, hand absolute with EMA 0.1), 60 Hz policy holding one
joint target for 2 x 1/120 s physics steps, goals pre-insert -> final, 10-consecutive-step keypoint
success, the same reset distribution and the same latency / sensor-noise conditions.

Physics (MuJoCo-specific choices; Isaac values in brackets):
  * robot collision = convex hulls of the URDF collision meshes [PhysX: convex hulls]; self-collision off;
  * robot gravity off via gravcomp [disabled]; position actuators with Isaac stiffness / damping,
    effort limits as force limits, armature per joint [implicit PD drives];
  * peg = 2 boxes, the exact convex decomposition of the L; hole = 5 boxes on a mocap body [kinematic];
  * friction 0.5 everywhere, fingertip links 1.0: MuJoCo combines by max, so fingertip-peg = 1.0, which is
    what Isaac's average of 1.5 and 0.5 gives [0.5 / 1.5, averaged];
  * contact margin 0 [rest offset 0], elliptic friction cone, impratio 10, implicitfast integrator;
  * each 1/120 s physics step is split into SUBSTEPS MuJoCo steps for stability with the stiff hand drives.
"""

from __future__ import annotations

import os
import re
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROBOT_DIR = REPO / "assets/urdf/kuka_sharpa_description"
ROBOT_URDF = ROBOT_DIR / "iiwa14_left_sharpa_adjusted_restricted.urdf"

# ---- task constants: identical to superdex_eval/env.py --------------------------------------------
CANON = (
    [f"iiwa14_joint_{i}" for i in range(1, 8)]
    + ["left_1_thumb_CMC_FE", "left_thumb_CMC_AA", "left_thumb_MCP_FE", "left_thumb_MCP_AA", "left_thumb_IP"]
    + ["left_2_index_MCP_FE", "left_index_MCP_AA", "left_index_PIP", "left_index_DIP"]
    + ["left_3_middle_MCP_FE", "left_middle_MCP_AA", "left_middle_PIP", "left_middle_DIP"]
    + ["left_4_ring_MCP_FE", "left_ring_MCP_AA", "left_ring_PIP", "left_ring_DIP"]
    + ["left_5_pinky_CMC", "left_pinky_MCP_FE", "left_pinky_MCP_AA", "left_pinky_PIP", "left_pinky_DIP"]
)
DEFAULT_Q = np.array([-1.571, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308] + [0.0] * 22)
GAINS = np.array([  # (stiffness, damping, armature), canonical order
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
PALM_OFFSET = np.array([0.0, -0.02, 0.16])
PAD_OFFSET = np.array([0.02, 0.002, 0.0])
CORNERS = np.array([[1, 1, 1], [1, 1, -1], [-1, -1, 1], [-1, -1, -1]], float)
OBS_KP_HALF = np.array([0.1875, 0.0225, 0.015])
SUCCESS_KP_HALF = np.array([0.10575, 0.0226875, 0.020325])
OBJECT_SCALES = np.array([6.25, 0.75, 0.5])
GOAL_QUAT_XYZW = np.array([0.0, -0.70710678, 0.0, 0.70710678])
GOALS_REL = [np.array([0.0, 0.0, 0.186]), np.array([0.0, 0.0, 0.136])]
SUCCESS_TOL, SUCCESS_STEPS, MAX_EP_LEN = 0.015, 10, 601
TABLE_Z, TABLE_SIZE = 0.38, (0.475, 0.4, 0.3)
TABLE_TOP = TABLE_Z + TABLE_SIZE[2] / 2
HOLE_BOXES = [((0.08, 0.08, 0.01), (0, 0, 0.005)),
              ((0.0295, 0.08, 0.05), (0.02525, 0, 0.035)), ((0.0295, 0.08, 0.05), (-0.02525, 0, 0.035)),
              ((0.021, 0.0245, 0.05), (0, 0.02775, 0.035)), ((0.021, 0.0245, 0.05), (0, -0.02775, 0.035))]
# L-peg (superdex_eval/env.py::_lpeg_mesh) as two boxes: bar x[-.125,.125] y[-.015,.015], foot x[.105,.125] y[.015,.065]
PEG_BOXES = [((0.25, 0.03, 0.02), (0.0, 0.0, 0.0)), ((0.02, 0.05, 0.02), (0.115, 0.04, 0.0))]
PEG_MASS, PEG_COM = 0.0578, (0.02022, 0.004396, 0.0)
PEG_INERTIA = (1.615e-05, -2.408e-05, 0.0, 3.611e-04, 0.0, 3.734e-04)  # ixx ixy ixz iyy iyz izz
PHYSICS_DT, DECIMATION = 1.0 / 120.0, 2
POLICY_DT = PHYSICS_DT * DECIMATION


@dataclass
class PhysicsCfg:
    substeps: int = 8              # MuJoCo steps per 1/120 s physics step (timestep 1.04 ms)
    friction: float = 0.5
    fingertip_friction: float = 1.0  # max-combined with 0.5 -> 1.0 = Isaac's average(1.5, 0.5)
    impratio: float = 10.0
    solref: tuple = (0.004, 1.0)   # contact stiffness time constant (>= 2 * timestep)
    hole_widen: float = 0.0        # extra hole clearance per side, m (ablation; see hole_boxes)


def hole_boxes(widen: float = 0.0):
    """Same as superdex_eval/env.py::hole_boxes: walls moved out by `widen` m (clearance 0.5 mm + widen)."""
    base, xw1, xw2, yw1, yw2 = HOLE_BOXES
    out = [base]
    for (s, c), k in ((xw1, 1), (xw2, -1)):
        out.append((s, (c[0] + k * widen, c[1], c[2])))
    for (s, c), k in ((yw1, 1), (yw2, -1)):
        out.append(((s[0] + 2 * widen, s[1], s[2]), (c[0], c[1] + k * widen, c[2])))
    return out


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
    return tuple(np.array([lim[n][k] for n in CANON]) for k in range(3))


def build_model(phys: PhysicsCfg) -> mujoco.MjModel:
    lo, hi, effort = urdf_limits()
    urdf = ROBOT_URDF.read_text()
    ext = (f'<mujoco><compiler meshdir="{ROBOT_DIR}" strippath="false" discardvisual="true" '
           f'fusestatic="false" balanceinertia="true"/></mujoco>')
    urdf = re.sub(r"(<robot[^>]*>)", r"\1" + ext, urdf, count=1)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", dir=ROBOT_DIR, delete=False) as f:
        f.write(urdf)
    try:
        spec = mujoco.MjSpec.from_file(f.name)
    finally:
        os.remove(f.name)

    spec.compiler.discardvisual = False   # URDF visuals were already dropped at parse; keep floor, sky, textures
    spec.option.timestep = PHYSICS_DT / phys.substeps
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = phys.impratio
    spec.option.gravity = [0, 0, -9.81]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1920, 1080

    base = spec.body("iiwa14_link_0")
    base.pos = [0.0, 0.8, 0.0]
    for b in spec.bodies:
        if b.name == "world":
            continue
        b.gravcomp = 1.0                                       # Isaac: robot gravity disabled
        for g in b.geoms:
            # visual meshes are discarded (one exceeds MuJoCo's STL face limit); the collision meshes are
            # rendered as-is and collide through their convex hulls
            g.rgba = [0.55, 0.57, 0.6, 1] if b.name.startswith("iiwa") else [0.25, 0.25, 0.27, 1]
            g.contype, g.conaffinity = 1, 0                    # touches the world, never the robot itself
            g.friction = [phys.fingertip_friction if b.name in FINGERTIP_FRICTION_LINKS else phys.friction,
                          0.005, 0.0001]
            g.margin, g.gap = 0.0, 0.0
            g.solref = list(phys.solref)
    for k, name in enumerate(CANON):
        j = spec.joint(name)
        j.armature = float(GAINS[k, 2])
        j.damping, j.frictionloss = [0.0, 0.0, 0.0], 0.0
        j.range = [float(lo[k]), float(hi[k])]
        a = spec.add_actuator(name=f"act_{name}", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        kp, kv = float(GAINS[k, 0]), float(GAINS[k, 1])
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = kp
        a.biasprm[0], a.biasprm[1], a.biasprm[2] = 0.0, -kp, -kv
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-float(effort[k]), float(effort[k])]
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE

    world = spec.worldbody
    world_geom = dict(contype=1, conaffinity=1, friction=[phys.friction, 0.005, 0.0001], margin=0.0, gap=0.0,
                      solref=list(phys.solref))
    # rendering only: sky, checkered floor, lights (no effect on physics)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.55, 0.65, 0.8], rgb2=[0.95, 0.95, 0.97], width=512, height=3072)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.82, 0.83, 0.86], rgb2=[0.74, 0.75, 0.79], width=512, height=512)
    floor_mat = spec.add_material(name="floor_mat", texrepeat=[8, 8], reflectance=0.1)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.45, 0.45, 0.45]
    spec.visual.quality.shadowsize = 8192
    world.add_light(pos=[0.6, -0.8, 2.5], dir=[-0.25, 0.35, -1], diffuse=[0.6, 0.6, 0.6], castshadow=True)
    world.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, 0],
                   material="floor_mat", contype=0, conaffinity=0)
    world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[s / 2 for s in TABLE_SIZE],
                   pos=[0, 0, TABLE_Z], rgba=[0.62, 0.47, 0.33, 1], **world_geom)
    hole = world.add_body(name="hole", pos=[0, 0, TABLE_TOP], mocap=True)
    for i, (s, c) in enumerate(hole_boxes(phys.hole_widen)):
        hole.add_geom(name=f"hole_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[x / 2 for x in s], pos=list(c),
                      rgba=[0.3, 0.35, 0.4, 1], **world_geom)
    peg = world.add_body(name="peg", pos=[0, 0, 1.0])
    peg.add_freejoint(name="peg_free")
    for i, (s, c) in enumerate(PEG_BOXES):
        peg.add_geom(name=f"peg_{i}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[x / 2 for x in s], pos=list(c),
                     rgba=[0.9, 0.45, 0.1, 1], density=0, **world_geom)
    peg.explicitinertial = True
    peg.mass, peg.ipos = PEG_MASS, list(PEG_COM)
    ixx, ixy, ixz, iyy, iyz, izz = PEG_INERTIA
    peg.fullinertia = [ixx, iyy, izz, ixy, ixz, iyz]
    return spec.compile()


class PegInsertEnv:
    def __init__(self, seed: int = 0, obs_delay_max: int = 1, action_delay_max: int = 1,
                 sensor_dr: bool = False, physics: PhysicsCfg | None = None):
        self.rng = np.random.default_rng(seed)
        self.obs_delay_max, self.action_delay_max = obs_delay_max, action_delay_max
        self.sensor_dr = sensor_dr
        # object-pose DR (delay_max, xyz noise std [m], rotation noise [deg]); True = training values
        self.obj_dr = (10, 0.01, 5.0) if sensor_dr is True else (tuple(sensor_dr) if sensor_dr else None)
        self.phys = physics or PhysicsCfg()
        self.lo, self.hi, self.effort = urdf_limits()
        self.model = build_model(self.phys)
        self.data = mujoco.MjData(self.model)
        m = self.model
        jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in CANON]
        self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
        self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
        self.aid = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"act_{n}") for n in CANON])
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.link7, self.peg_body = bid("iiwa14_link_7"), bid("peg")
        self.tip_bodies = [bid(n) for n in FINGERTIP_LINKS]
        self.peg_q = m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "peg_free")]
        self.peg_v = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "peg_free")]
        self.hole_mocap = m.body_mocapid[bid("hole")]
        self.hole_pos = np.zeros(3)
        self._q_prev = {}

    # ------------------------------------------------------------------ state
    def _body_pose(self, b):
        w, x, y, z = self.data.xquat[b]
        return self.data.xpos[b].copy(), np.array([x, y, z, w])

    def _pose(self, b, key):
        p, q = self._body_pose(b)
        prev = self._q_prev.get(key)
        if prev is not None and np.dot(prev, q) < 0:   # keep quaternion sign continuous, like PhysX
            q = -q
        self._q_prev[key] = q
        return p, q

    def _joint_state(self):
        return self.data.qpos[self.qadr].copy(), self.data.qvel[self.vadr].copy()

    # ------------------------------------------------------------------ episode
    def reset(self):
        d = self.data
        mujoco.mj_resetData(self.model, d)
        self.hole_pos = np.array([*self.rng.uniform([-0.1875, -0.1], [0.1875, 0.1]), TABLE_TOP])
        d.mocap_pos[self.hole_mocap] = self.hole_pos
        d.qpos[self.qadr] = DEFAULT_Q
        self.targets = DEFAULT_Q.copy()
        d.ctrl[self.aid] = self.targets
        peg_pos = np.array([*self.rng.uniform(-0.1, 0.1, 2), TABLE_Z + 0.25 + self.rng.uniform(-0.02, 0.02)])
        self._q_prev = {}
        q0 = random_quat_xyzw(self.rng)
        d.qpos[self.peg_q:self.peg_q + 3] = peg_pos
        d.qpos[self.peg_q + 3:self.peg_q + 7] = [q0[3], q0[0], q0[1], q0[2]]
        mujoco.mj_forward(self.model, d)
        self._q_prev["peg"] = q0
        self.goal_noise = np.array([*self.rng.uniform(-0.002, 0.002, 2), 0.0])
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
        palm = p7 + quat_to_mat(q7) @ PALM_OFFSET
        tips = [self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ PAD_OFFSET - palm for b in self.tip_bodies]
        po, qo = self._pose(self.peg_body, "peg")
        if self.sensor_dr:
            po, qo = self._noisy_object(po, qo, *self.obj_dr)
            v = v + self.rng.normal(0.0, 0.1, v.shape)
        kp_obj = self._keypoints(po, quat_to_mat(qo), OBS_KP_HALF)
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
        x1, y1, z1, w1 = [*(axis * np.sin(ang / 2)), np.cos(ang / 2)]
        x2, y2, z2, w2 = st[3:]
        q = np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])
        return p, q

    def _observe(self):
        obs = self._raw_obs()
        if self.obs_delay_max > 1:
            if self.obs_queue is None:
                self.obs_queue = np.repeat(obs[None], self.obs_delay_max, 0)
            self.obs_queue = np.roll(self.obs_queue, 1, 0)
            self.obs_queue[0] = obs
            obs = self.obs_queue[self.rng.integers(self.obs_delay_max)].copy()
        obs = np.clip(obs, -10, 10)
        obs[125:137] -= np.tile(self.goal_noise, 4)
        return np.clip(obs, -10, 10).astype(np.float32)

    def step(self, action, on_substep=None):
        a = np.clip(np.asarray(action, float), -1, 1)
        if self.action_delay_max > 1:
            if self.act_queue is None:
                self.act_queue = np.repeat(a[None], self.action_delay_max, 0)
            self.act_queue = np.roll(self.act_queue, 1, 0)
            self.act_queue[0] = a
            a = self.act_queue[self.rng.integers(self.action_delay_max)]
        prev, lo, hi = self.targets, self.lo, self.hi
        arm_raw = np.clip(prev[:7] + 1.5 * POLICY_DT * a[:7], lo[:7], hi[:7])
        arm = np.clip(0.1 * arm_raw + 0.9 * prev[:7], lo[:7], hi[:7])
        hand_raw = lo[7:] + 0.5 * (a[7:] + 1) * (hi[7:] - lo[7:])
        hand = np.clip(0.1 * hand_raw + 0.9 * prev[7:], lo[7:], hi[7:])
        self.targets = np.concatenate([arm, hand])
        self.data.ctrl[self.aid] = self.targets
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, self.data, nstep=self.phys.substeps)
            if on_substep:
                on_substep()
        self.ep_len += 1
        self.total_steps += 1

        po, qo = self._pose(self.peg_body, "peg")
        dist = np.linalg.norm(self._keypoints(po, quat_to_mat(qo), SUCCESS_KP_HALF)
                              - self._keypoints(self.goal_pos, self.goal_R, SUCCESS_KP_HALF), axis=1).max()
        self.near_goal_steps = self.near_goal_steps + 1 if dist <= SUCCESS_TOL else 0
        info = {"goal_dist": float(dist)}
        if self.near_goal_steps >= SUCCESS_STEPS and self.successes < 2:
            self.successes += 1
            self.ep_len, self.near_goal_steps = 0, 0
            if self.successes < 2:
                self._set_goal()
        tip_d = [np.linalg.norm(self.data.xpos[b] - po) for b in self.tip_bodies]
        done, reason = False, None
        if po[2] < 0.1:
            done, reason = True, "fall"
        elif self.successes >= 2:
            done, reason = True, "success"
        elif max(tip_d) > 1.5:
            done, reason = True, "hand_far"
        elif self.ep_len >= MAX_EP_LEN:
            done, reason = True, "timeout"
        elif not np.isfinite(self.data.qpos).all():
            done, reason = True, "unstable"
        info.update(successes=self.successes, reason=reason, steps=self.total_steps)
        return self._observe(), done, info
