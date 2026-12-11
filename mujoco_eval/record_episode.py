"""Render MuJoCo episodes with MuJoCo's own renderer (headless EGL) and tile several policies side by side.

Each panel is the same episode run_eval.py scores for that seed / condition. Writes an MP4 (and a GIF with
--gif). Needs MUJOCO_GL=egl (set below); works on CPU-only nodes through Mesa.

    python mujoco_eval/record_episode.py --seed 1031 --cond nominal \
        --policy Released=pretrained_assembly/tight_insertion/model.pth \
        --policy History-12=~/16831/p2p_backup/0_hist12_tight_insertion_s42_long/final_model.pth \
        --out ~/16831/mujoco_vis/sidebyside_nominal_seed1031.mp4
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("EGL_PLATFORM", "surfaceless")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import imageio.v2 as imageio  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from mujoco_eval.env import PegInsertEnv  # noqa: E402
from superdex_eval.policy import SapgLstmPolicy  # noqa: E402
from superdex_eval.run_eval import CONDS, MAX_STEPS  # noqa: E402

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def camera():
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.25, 0.62]
    cam.distance, cam.azimuth, cam.elevation = 1.35, 55.0, -24.0
    return cam


def run(label, ckpt, seed, cond, size, every, hold):
    obs_d, act_d, dr = CONDS[cond]
    env = PegInsertEnv(seed=seed, obs_delay_max=obs_d, action_delay_max=act_d, sensor_dr=dr)
    pol = SapgLstmPolicy.load(ckpt)
    hist_len = (pol.obs_dim - 140) // 53
    renderer = mujoco.Renderer(env.model, size[1], size[0])
    cam = camera()
    frames, obs, hist = [], env.reset(), None
    info = {"successes": 0, "reason": None, "steps": 0}

    def grab(status, t):
        renderer.update_scene(env.data, cam)
        frames.append((renderer.render().copy(), status, t))

    grab("subgoals 0/2", 0.0)
    with torch.inference_mode():
        for t in range(MAX_STEPS):
            x = torch.from_numpy(obs)[None]
            if hist_len:
                feat = torch.cat([x[:, 125:137], x[:, 113:125], x[:, 58:87]], 1)
                if hist is None:
                    hist = [feat] * hist_len
                x = torch.cat([x] + hist, 1)
                hist = [feat] + hist[:-1]
            obs, done, info = env.step(pol(x).numpy()[0])
            if (t + 1) % every == 0 or done:
                grab(f"subgoals {info['successes']}/2", info["steps"] / 60)
            if done:
                break
    end = {"success": "SUCCESS", "timeout": "timeout", "fall": "peg fell", "hand_far": "hand left peg"}
    final = f"{end.get(info['reason'], info['reason'])} at {info['steps'] / 60:.1f}s"
    for _ in range(hold):   # keep simulating (policy off, targets held) so the final state stays visible
        mujoco.mj_step(env.model, env.data, nstep=env.phys.substeps * 2 * every)
        grab(final, info["steps"] / 60)
    print(f"{label}: {info['reason']} after {info['steps']} steps, subgoals {info['successes']}/2", flush=True)
    return frames, final, info


def annotate(img, label, cond, t, status, final):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    w = im.width
    big, small = ImageFont.truetype(FONT_B, max(18, w // 28)), ImageFont.truetype(FONT, max(14, w // 40))
    d.rectangle([0, 0, w, big.size + small.size + 22], fill=(255, 255, 255))
    d.text((12, 8), label, font=big, fill=(20, 20, 20))
    d.text((12, 14 + big.size), f"MuJoCo {mujoco.__version__} zero-shot  [{cond}]   t={t:4.1f}s   {status}",
           font=small, fill=(60, 60, 60))
    if final and status == final:
        color = (30, 140, 60) if final.startswith("SUCCESS") else (190, 50, 40)
        d.text((12, im.height - small.size * 2 - 10), final, font=big, fill=color)
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", action="append", required=True, help="LABEL=CKPT (repeat for side by side)")
    ap.add_argument("--seed", type=int, default=1031)
    ap.add_argument("--cond", default="nominal", choices=list(CONDS))
    ap.add_argument("--size", default="960x720")
    ap.add_argument("--every", type=int, default=2, help="render every N policy steps (60 Hz policy -> 30 fps)")
    ap.add_argument("--hold", type=int, default=45, help="frames to keep simulating after the episode ends")
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    size = tuple(int(x) for x in args.size.split("x"))
    fps = 60 / args.every

    panels = []
    for spec in args.policy:
        label, ckpt = spec.split("=", 1)
        frames, final, _ = run(label, os.path.expanduser(ckpt), args.seed, args.cond, size, args.every, args.hold)
        panels.append((label, frames, final))
    n = max(len(f) for _, f, _ in panels)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tiled = []
    for i in range(n):
        row = []
        for label, frames, final in panels:
            img, status, t = frames[min(i, len(frames) - 1)]
            row.append(annotate(img, label, args.cond, t, status, final))
        tiled.append(np.concatenate(row, axis=1))
    imageio.mimwrite(args.out, tiled, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    print("wrote", args.out)
    if args.gif:
        gif = args.out.with_suffix(".gif")
        small = [np.asarray(Image.fromarray(f).resize((f.shape[1] // 2, f.shape[0] // 2))) for f in tiled[::2]]
        imageio.mimwrite(gif, small, duration=2 / fps * 1000, loop=0)
        print("wrote", gif)


if __name__ == "__main__":
    main()
