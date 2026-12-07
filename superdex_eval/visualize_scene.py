"""Build the tight_insertion scene in SuperDex and record it to a Rerun .rrd (no GUI / X11 needed).

Scene follows superdex_eval/ISAAC_TASK_SPEC.md sections 2-3 (eval settings):
  * KUKA iiwa14 + left Sharpa, fixed base at (0, 0.8, 0), default pose, robot gravity off,
    implicit joint PD with the Isaac actuator gains;
  * table box 0.475 x 0.4 x 0.3 centred at (0, 0, 0.38) -> top at 0.53;
  * hole_tol0p5mm (5 static boxes) on the table top;
  * L-peg (mass 0.0578 kg) dropped from z ~0.63 with a random orientation.

The URDF loader ignores primitive <box> colliders, so the table, hole and peg are built here as
triangle meshes. This only shows the scene (robot holding its default pose); no policy is run.

    /project/community/pdjadhav/superdex_venv/bin/python superdex_eval/visualize_scene.py \
        --out ~/16831/superdex_vis --seconds 2 --gif
View with:  pip install rerun-sdk==0.33.0 && rerun <file>.rrd
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import superdex.physics as sdp
import superdex.recorder as sdrec
import superdex.robotics as sdr

REPO = Path(__file__).resolve().parents[1]
ROBOT_URDF = REPO / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"

ARM_DEFAULT = [-1.571, 1.571, 0.0, 1.376, 0.0, 1.485, 1.308]
# (stiffness, damping) by joint name, from ISAAC_TASK_SPEC.md joint table.
GAINS = {
    "iiwa14_joint_1": (600.0, 27.027), "iiwa14_joint_2": (600.0, 27.027), "iiwa14_joint_3": (500.0, 24.672),
    "iiwa14_joint_4": (400.0, 22.067), "iiwa14_joint_5": (200.0, 9.753), "iiwa14_joint_6": (200.0, 9.148),
    "iiwa14_joint_7": (200.0, 9.148),
    "left_1_thumb_CMC_FE": (6.95, 0.2868), "left_thumb_CMC_AA": (13.2, 0.4085), "left_thumb_MCP_FE": (4.76, 0.2039),
    "left_thumb_MCP_AA": (6.62, 0.2404), "left_thumb_IP": (0.9, 0.0419), "left_5_pinky_CMC": (1.38, 0.0278),
}
HAND_DEFAULT_GAINS = {"MCP_FE": (4.76, 0.2086), "MCP_AA": (6.62, 0.2460), "PIP": (0.9, 0.0424), "DIP": (0.9, 0.0350)}

TABLE_Z, TABLE_SIZE = 0.38, (0.475, 0.4, 0.3)
TABLE_TOP = TABLE_Z + TABLE_SIZE[2] / 2
# hole_tol0p5mm.urdf collision boxes: (size, centre) in the hole frame (origin = bottom of base plate)
HOLE_BOXES = [((0.08, 0.08, 0.01), (0, 0, 0.005)),
              ((0.0295, 0.08, 0.05), (0.02525, 0, 0.035)), ((0.0295, 0.08, 0.05), (-0.02525, 0, 0.035)),
              ((0.021, 0.0245, 0.05), (0, 0.02775, 0.035)), ((0.021, 0.0245, 0.05), (0, -0.02775, 0.035))]


def box_mesh(size, centre=(0, 0, 0)):
    hx, hy, hz = (s / 2 for s in size)
    c = np.asarray(centre, float)
    v = np.array([[x, y, z] for z in (-hz, hz) for y in (-hy, hy) for x in (-hx, hx)]) + c
    f = [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
         [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]]
    return v, np.array(f)


def lpeg_mesh():
    """Watertight extrusion of the L outline (bar 0.25x0.03 + tab 0.02x0.08 at (0.115, 0.025)), 0.02 thick."""
    p = np.array([[-0.125, -0.015], [0.105, -0.015], [0.125, -0.015], [0.125, 0.015],
                  [0.125, 0.065], [0.105, 0.065], [0.105, 0.015], [-0.125, 0.015]])
    n = len(p)
    v = np.vstack([np.c_[p, np.full(n, -0.01)], np.c_[p, np.full(n, 0.01)]])
    cap = [[0, 1, 6], [0, 6, 7], [1, 2, 3], [1, 3, 6], [6, 3, 4], [6, 4, 5]]  # CCW seen from +z
    f = [[a + n, b + n, c + n] for a, b, c in cap] + [[a, c, b] for a, b, c in cap]
    for i in range(n):
        j = (i + 1) % n
        f += [[i, j, j + n], [i, j + n, i + n]]
    return v, np.array(f)


def tri_shape(v, f):
    return sdp.create_tri_mesh_shape(np.ascontiguousarray(v, np.float64).ravel().tolist(),
                                     np.ascontiguousarray(f, np.int32).ravel().tolist())


def tf(pos, quat_xyzw=(0, 0, 0, 1)):
    return sdp.TransformRT(rotation=list(quat_xyzw), translation=list(pos))


def random_quat_xyzw(rng):
    u1, u2, u3 = rng.random(3)
    return [np.sqrt(1 - u1) * np.sin(2 * np.pi * u2), np.sqrt(1 - u1) * np.cos(2 * np.pi * u2),
            np.sqrt(u1) * np.sin(2 * np.pi * u3), np.sqrt(u1) * np.cos(2 * np.pi * u3)]


def joint_gains(name):
    if name in GAINS:
        return GAINS[name]
    for key, g in HAND_DEFAULT_GAINS.items():
        if name.endswith(key):
            return g
    raise KeyError(name)


def build(scene, ctx, rng):
    prefab = sdr.load_bot_prefab_from_urdf_file(str(ROBOT_URDF))
    prefab.joints[0].type = sdp.ArticulatedJointType.HARD
    prefab.world_from_root = tf((0.0, 0.8, 0.0))
    prefab.self_contact_filter = sdr.SelfContactFilter.MOCHI
    for link in prefab.links:
        link.has_gravity = False
    bot = sdr.create_bot(scene, prefab, ctx)
    robot = bot.get_articulated_actor()

    dof_joints = [j for j in prefab.joints if j.type == sdp.ArticulatedJointType.REVOLUTE]
    names = [j.name for j in dof_joints]
    assert len(names) == robot.get_num_dofs() == 29, (len(names), robot.get_num_dofs())
    q0 = np.array([ARM_DEFAULT[int(n[-1]) - 1] if n.startswith("iiwa14_joint_") else 0.0 for n in names])
    robot.set_articulated_pose_from_joints(q0.tolist())

    ctrl = sdp.PoseControllerParams(len(prefab.links))
    tracking = list(ctrl.joint_tracking)
    for li, j in enumerate(prefab.joints):
        if j.type == sdp.ArticulatedJointType.REVOLUTE:
            kp, kd = joint_gains(j.name)
            tracking[li] = sdp.PoseTrackingParams(stiffness=kp, damping=kd)
    ctrl.joint_tracking = tracking
    robot.add_articulated_pose_controller(ctrl)
    robot.set_articulated_target_pose(q0.tolist())

    scene.create_rigid_actor(name="table", shape=tri_shape(*box_mesh(TABLE_SIZE)),
                             world_from_local=tf((0, 0, TABLE_Z)), is_static=True)
    hole_xy = rng.uniform([-0.1875, -0.1], [0.1875, 0.1])
    for i, (size, c) in enumerate(HOLE_BOXES):
        scene.create_rigid_actor(name=f"hole_{i}", shape=tri_shape(*box_mesh(size, c)),
                                 world_from_local=tf((*hole_xy, TABLE_TOP)), is_static=True)
    peg_pos = (*rng.uniform(-0.1, 0.1, 2), TABLE_Z + 0.25 + rng.uniform(-0.02, 0.02))
    peg = scene.create_rigid_actor(name="peg", shape=tri_shape(*lpeg_mesh()),
                                   world_from_local=tf(peg_pos, random_quat_xyzw(rng)),
                                   mass=0.0578, center_of_mass=[0.02022, 0.004396, 0.0])
    return bot, robot, peg, q0


def quat_xyzw_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


class GifRenderer:
    """Draws every rigid actor's collision surface (decimated) with matplotlib; robot links grey,
    table brown, hole blue, peg orange."""

    def __init__(self, scene, max_faces=12000):
        acts = []
        scene.for_each_actor(lambda a: acts.append(a))
        self.items = []
        for a in acts:
            if not a.has_root_transform() or str(a.get_type()).endswith("ARTICULATED"):
                continue
            m = a.get_surface_mesh()
            if m.get_num_elements() == 0:
                continue
            v = np.asarray(m.coordinates, float).reshape(-1, 3)
            f = np.asarray(m.connectivity, int).reshape(-1, 3)
            if len(f) > max_faces:
                f = f[np.linspace(0, len(f) - 1, max_faces).astype(int)]
            name = a.get_name()
            color = ("#d9822b" if name == "peg" else "#a0784f" if name == "table" else
                     "#3c78b4" if name.startswith("hole") else "#9a9a9a")
            self.items.append((a, v, f, color, 0.35 if name == "table" else 1.0))
        self.frames = []
        from matplotlib.colors import LightSource
        self.light = LightSource(azdeg=225, altdeg=45)

    def capture(self, title):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection

        fig = plt.figure(figsize=(6, 6), dpi=100)
        ax = fig.add_subplot(projection="3d")
        for a, v, f, color, alpha in self.items:
            t = a.get_root_transform()
            w = v @ quat_xyzw_to_mat(t.rotation).T + np.asarray(t.translation)
            ax.add_collection3d(Poly3DCollection(w[f], facecolors=color, alpha=alpha, shade=True,
                                                 lightsource=self.light))
        ax.set_xlim(-0.3, 0.3); ax.set_ylim(-0.2, 0.9); ax.set_zlim(0.1, 1.2)
        ax.set_box_aspect((1, 1, 1), zoom=1.35); ax.view_init(elev=22, azim=-35); ax.set_axis_off()
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.canvas.draw()
        self.frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)

    def save(self, path, fps):
        import imageio.v2 as imageio
        imageio.mimsave(path, self.frames, duration=1000 / fps, loop=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path.home() / "16831/superdex_vis")
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gif", action="store_true", help="also write a matplotlib GIF next to the .rrd")
    args = ap.parse_args()

    sdp.initialize(num_worker_threads=-1)
    scene = sdp.create_scene("tight_insertion")
    scene.set_gravity([0, 0, -9.81])
    ctx = sdr.create_context()
    bot, robot, peg, q0 = build(scene, ctx, np.random.default_rng(args.seed))

    dt, steps = 1.0 / 120.0, int(args.seconds * 120)
    args.out.mkdir(parents=True, exist_ok=True)
    recorder = sdrec.Recorder(sdrec.RecorderConfig(args.out))
    meta = sdrec.EpisodeMetadata(properties={"task": "tight_insertion", "seed": str(args.seed)})
    gif = GifRenderer(scene) if args.gif else None
    gif_every = 4  # 120 Hz physics -> 30 fps GIF
    t0 = time.time()
    with recorder.begin_episode(meta) as episode:
        physics = sdrec.PhysicsRecorder(episode, scene)
        physics.record(0, scene.get_total_simulation_time())
        if gif:
            gif.capture("SuperDex: tight_insertion  t=0.00 s")
        for k in range(steps):
            scene.step(dt)
            physics.record(k + 1, scene.get_total_simulation_time())
            if gif and (k + 1) % gif_every == 0:
                gif.capture(f"SuperDex: tight_insertion  t={(k + 1) * dt:.2f} s")
        episode.commit_sync()
        path = episode.output_path
    q = sdp.DynamicArrayReal(29); robot.get_articulated_pose(q)
    print(f"{steps} steps in {time.time() - t0:.1f}s; robot max drift {np.abs(np.array(q) - q0).max():.4f} rad; "
          f"peg at {np.round(peg.get_root_transform().translation, 3)}")
    print("wrote", path)
    if gif:
        gif_path = Path(path).with_suffix(".gif")
        gif.save(gif_path, fps=120 / gif_every)
        print("wrote", gif_path)


if __name__ == "__main__":
    main()
