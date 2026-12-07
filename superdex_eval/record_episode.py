"""Record one SuperDex episode of a policy as a GIF (same episode as run_eval.py for the same seed/cond).

    python superdex_eval/record_episode.py --ckpt pretrained_assembly/tight_insertion/model.pth \
        --seed 1000 --cond nominal --out ~/16831/superdex_vis/released_seed1000.gif
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import superdex.recorder as sdrec  # noqa: E402
import torch  # noqa: E402

from superdex_eval.env import PegInsertEnv  # noqa: E402
from superdex_eval.policy import SapgLstmPolicy  # noqa: E402
from superdex_eval.run_eval import CONDS, MAX_STEPS  # noqa: E402
from superdex_eval.visualize_scene import GifRenderer  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--cond", default="nominal", choices=list(CONDS))
    ap.add_argument("--every", type=int, default=4, help="record every N policy steps (60 Hz policy)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rrd", type=Path, default=None,
                    help="also write a SuperDex episode recording (.rrd) into this directory")
    args = ap.parse_args()

    obs_d, act_d, dr = CONDS[args.cond]
    env = PegInsertEnv(seed=args.seed, obs_delay_max=obs_d, action_delay_max=act_d, sensor_dr=dr,
                       threads=args.threads)
    pol = SapgLstmPolicy.load(args.ckpt)
    hist_len = (pol.obs_dim - 140) // 53
    obs = env.reset()
    gif = GifRenderer(env.scene)
    label = args.label or Path(args.ckpt).parent.name
    hist, info = None, {"successes": 0, "reason": None}
    episode = physics = None
    if args.rrd:
        args.rrd.mkdir(parents=True, exist_ok=True)
        meta = sdrec.EpisodeMetadata(properties={
            "task": "tight_insertion", "policy": label, "checkpoint": str(args.ckpt),
            "seed": str(args.seed), "cond": args.cond})
        episode = sdrec.Recorder(sdrec.RecorderConfig(args.rrd)).begin_episode(meta).__enter__()
        physics = sdrec.PhysicsRecorder(episode, env.scene)
        physics.record(0, env.scene.get_total_simulation_time())
    for t in range(MAX_STEPS):
        if t % args.every == 0:
            gif.capture(f"SuperDex zero-shot: {label}  [{args.cond}]\n"
                        f"t={t / 60:.1f}s  subgoals {info['successes']}/2")
        x = torch.from_numpy(obs)[None]
        if hist_len:
            feat = torch.cat([x[:, 125:137], x[:, 113:125], x[:, 58:87]], 1)
            if hist is None:
                hist = [feat] * hist_len
            x = torch.cat([x] + hist, 1)
            hist = [feat] + hist[:-1]
        obs, done, info = env.step(pol(x).numpy()[0])
        if physics:
            physics.record(t + 1, env.scene.get_total_simulation_time())
        if done:
            break
    for _ in range(15):  # hold the last frame ~0.5 s
        gif.capture(f"SuperDex zero-shot: {label}  [{args.cond}]\n"
                    f"END: {info['reason']} after {info['steps'] / 60:.1f}s, subgoals {info['successes']}/2")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gif.save(args.out, fps=60 / args.every)
    if episode:
        episode.commit_sync()
        rrd = Path(episode.output_path)
        episode.__exit__(None, None, None)
        print("recording:", rrd)
    print(f"{info['reason']} after {info['steps']} steps, subgoals {info['successes']}/2 -> {args.out}")


if __name__ == "__main__":
    main()
