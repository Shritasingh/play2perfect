"""Simulator-agnostic Play2Perfect precise-assembly task logic (numpy).

Mirrors, for the eval configuration used by evaluation/eval_offline.py (all DR
off, goal_mode=preInsertAndFinal, retract on, force_consecutive_near_goal_steps):

  * isaacsimenvs/tasks/play/utils/action_utils.py::apply_action_pipeline
  * isaacsimenvs/tasks/play/utils/obs_utils.py::build_observations (+ the
    goal-xy obs noise subtraction in PreciseAssemblyEnv._get_observations)
  * obs_utils.compute_intermediate_values + PreciseAssemblyEnv._get_dones

Everything is in the policy's canonical joint order (arm 1..7, then hand), so a
backend only has to map canonical joint names to its own joint indices.
Constants (limits, keypoints, insert poses, tolerances) come from the Isaac
reference file written by sim2sim/record_isaac.py, so they cannot drift.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

PALM_CENTER_OFFSET = np.array([-0.0, -0.02, 0.16])
FINGERTIP_OFFSET = np.array([0.02, 0.002, 0.0])
DOF_SPEED_SCALE = 1.5
ARM_MA = 0.1
HAND_MA = 0.1
POLICY_DT = 1.0 / 60.0
OBS_CLIP = 10.0
FALL_Z = 0.1
HAND_FAR = 1.5
RETRACT_DIST = 0.1


def quat_apply(q, v):
    """Rotate v by wxyz quaternion q (broadcasting over leading dims)."""
    w = q[..., :1]
    xyz = q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def quat_mul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def wxyz_to_xyzw(q):
    return np.concatenate([q[..., 1:], q[..., :1]], -1)


@dataclass
class RefConstants:
    canon_names: list
    lower: np.ndarray  # canonical
    upper: np.ndarray
    kp_offsets: np.ndarray  # (4,3) obs keypoints (object-scale)
    kp_offsets_fixed: np.ndarray  # (4,3) success keypoints
    object_scale_obs: np.ndarray
    insert_pos_rel: np.ndarray  # (G,3)
    insert_quat: np.ndarray  # (G,4) wxyz
    ins_tol: float
    retract_tol: float
    success_steps: int
    max_episode_length: int

    @classmethod
    def from_ref(cls, ref):
        s = json.loads(str(ref["scalars"]))
        lab = [str(x) for x in ref["const_lab_joint_names"]]
        perm = ref["const_perm_lab_to_canon"]
        return cls(
            canon_names=[lab[i] for i in perm],
            lower=ref["const_joint_lower_lab"][perm].astype(np.float64),
            upper=ref["const_joint_upper_lab"][perm].astype(np.float64),
            kp_offsets=ref["const_keypoint_offsets"].astype(np.float64),
            kp_offsets_fixed=ref["const_keypoint_offsets_fixed"].astype(np.float64),
            object_scale_obs=ref["const_object_scale_obs"].astype(np.float64),
            insert_pos_rel=ref["const_insert_pos_rel"].astype(np.float64),
            insert_quat=ref["const_insert_quat_wxyz"].astype(np.float64),
            ins_tol=s["insertion_success_tolerance"] * s["keypoint_scale"],
            retract_tol=s["retract_success_tolerance"] * s["keypoint_scale"],
            success_steps=s["success_steps"],
            max_episode_length=s["max_episode_length"],
        )


@dataclass
class SimState:
    """What a backend reports after each policy step (batch B, canonical joints)."""
    q: np.ndarray  # (B,29)
    qd: np.ndarray  # (B,29)
    palm: np.ndarray  # (B,7) pos + wxyz, palm body (iiwa14_link_7) frame
    ft: np.ndarray  # (B,5,7) fingertip link frames: index, middle, ring, thumb, pinky
    obj: np.ndarray  # (B,7) object root frame


class TaskCore:
    def __init__(self, C: RefConstants, n: int):
        self.C, self.n = C, n
        self.num_goals = len(C.insert_pos_rel)
        z = lambda *s, dt=np.float64: np.zeros((n, *s), dtype=dt)  # noqa: E731
        self.prev_targets = z(29)
        self.hole_pos, self.hole_quat = z(3), z(4)
        self.goal_pos, self.goal_quat = z(3), z(4)
        self.goal_noise = z(3)
        self.successes = z(dt=np.int64)
        self.near_steps = z(dt=np.int64)
        self.ep_len = z(dt=np.int64)
        self.retract = z(dt=bool)
        self.retract_ok = z(dt=bool)
        self.done = z(dt=bool)
        self.steps = z(dt=np.int64)  # total steps (never reset)
        self.term = np.full(n, -1, np.int64)
        self.kp_dist = z()

    # -------------------------------------------------------------- episodes
    def reset(self, i, q0, hole_pos, hole_quat, goal_noise):
        self.prev_targets[i] = q0
        self.hole_pos[i], self.hole_quat[i] = hole_pos, hole_quat
        self.goal_noise[i] = goal_noise
        self.successes[i] = 0
        self.near_steps[i] = 0
        self.ep_len[i] = 0
        self.retract[i] = self.retract_ok[i] = self.done[i] = False
        self.steps[i] = 0
        self.term[i] = -1
        self._write_goal(np.atleast_1d(i))

    def _write_goal(self, ids):
        g = self.successes[ids] % self.num_goals
        hq = self.hole_quat[ids]
        self.goal_pos[ids] = self.hole_pos[ids] + quat_apply(hq, self.C.insert_pos_rel[g])
        self.goal_quat[ids] = quat_mul(hq, self.C.insert_quat[g])

    # ---------------------------------------------------------------- action
    def targets(self, a):
        """Policy action (B,29, canonical, in [-1,1]) -> joint position targets."""
        C, prev = self.C, self.prev_targets
        lo, hi = C.lower, C.upper
        arm = np.clip(prev[:, :7] + DOF_SPEED_SCALE * POLICY_DT * a[:, :7], lo[:7], hi[:7])
        arm = np.clip(ARM_MA * arm + (1 - ARM_MA) * prev[:, :7], lo[:7], hi[:7])
        hand = lo[7:] + 0.5 * (a[:, 7:] + 1.0) * (hi[7:] - lo[7:])
        hand = np.clip(HAND_MA * hand + (1 - HAND_MA) * prev[:, 7:], lo[7:], hi[7:])
        tgt = np.concatenate([arm, hand], 1)
        live = ~self.done
        self.prev_targets[live] = tgt[live]
        return self.prev_targets.copy()

    # ------------------------------------------------------------------- obs
    def _geometry(self, s: SimState):
        C = self.C
        palm_c = s.palm[:, :3] + quat_apply(s.palm[:, 3:], PALM_CENTER_OFFSET)
        ft = s.ft[:, :, :3] + quat_apply(s.ft[:, :, 3:], FINGERTIP_OFFSET)
        op, oq = s.obj[:, :3], s.obj[:, 3:]
        okp = op[:, None] + quat_apply(oq[:, None], C.kp_offsets[None])
        gkp = self.goal_pos[:, None] + quat_apply(self.goal_quat[:, None], C.kp_offsets[None])
        return palm_c, ft, okp, gkp

    def obs(self, s: SimState):
        C = self.C
        palm_c, ft, okp, gkp = self._geometry(s)
        jp = 2.0 * (s.q - C.lower) / (C.upper - C.lower) - 1.0
        kp_goal = (okp - gkp) - self.goal_noise[:, None]
        o = np.concatenate([
            jp, s.qd, self.prev_targets, palm_c, wxyz_to_xyzw(s.palm[:, 3:]), wxyz_to_xyzw(s.obj[:, 3:]),
            (ft - palm_c[:, None]).reshape(self.n, -1), (okp - palm_c[:, None]).reshape(self.n, -1),
            kp_goal.reshape(self.n, -1), np.broadcast_to(C.object_scale_obs, (self.n, 3)),
        ], 1)
        return np.clip(o, -OBS_CLIP, OBS_CLIP)

    # ----------------------------------------------------------------- dones
    def post_step(self, s: SimState):
        """Advance counters/goals after a physics step. Returns newly-done mask."""
        C, live = self.C, ~self.done
        self.ep_len[live] += 1
        self.steps[live] += 1
        op, oq = s.obj[:, :3], s.obj[:, 3:]
        okp = op[:, None] + quat_apply(oq[:, None], C.kp_offsets_fixed[None])
        gkp = self.goal_pos[:, None] + quat_apply(self.goal_quat[:, None], C.kp_offsets_fixed[None])
        kpd = np.linalg.norm(okp - gkp, axis=-1).max(-1)
        self.kp_dist = kpd
        ftd = np.linalg.norm(s.ft[:, :, :3] - op[:, None], axis=-1)  # link origins (no pad offset)
        near = kpd <= C.ins_tol
        self.near_steps = np.where(live, (self.near_steps + near) * near, self.near_steps)
        succ = (self.near_steps >= C.success_steps) & ~self.retract & live
        self.successes = np.minimum(self.successes + succ, self.num_goals)
        self.ep_len[succ] = 0
        entered = (self.successes >= self.num_goals) & ~self.retract & live
        self.retract |= entered
        at_goal = kpd <= C.retract_tol
        just_ret = (ftd.mean(-1) > RETRACT_DIST) & self.retract & ~self.retract_ok & at_goal & live
        self.retract_ok |= just_ret
        nxt = np.nonzero(succ & (self.successes < self.num_goals) & ~self.retract)[0]
        if nxt.size:
            self.near_steps[nxt] = 0
            self._write_goal(nxt)
        fall = op[:, 2] < FALL_Z
        hand_far = (ftd.max(-1) > HAND_FAR) & ~self.retract
        timeout = self.ep_len >= C.max_episode_length
        newly = live & (fall | self.retract_ok | hand_far | timeout)
        for code, m in enumerate((fall, self.retract_ok, hand_far, timeout)):
            sel = newly & m & (self.term < 0)
            self.term[sel] = code
        self.done |= newly
        return newly
