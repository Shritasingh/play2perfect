"""Rollout GIFs for the geometric red-teaming slides.

Three stages, each resumable:

  record   one Isaac Sim rollout per tile (render_assembly_sequence.py --record-only),
           from start poses sampled like the evaluation's reset, retrying until
           the outcome matches the tile's `want` (a success where the sweep's
           rate is >= 50%, a failure where it is lower), so a single clip is not
           a misleading outlier; every try is logged in chosen.json;
  render   each tile in Blender (blender_render_rollout.py, Cycles);
  compose  three tiles per row under a title bar, as an optimized GIF.

    python evaluation/redteam_gifs.py record
    python evaluation/redteam_gifs.py render --blender /path/to/blender
    python evaluation/redteam_gifs.py compose

Outputs: renders/redteam/<tile>/ (plan + rollout), renders/redteam/tiles/<tile>.mp4,
renders/redteam/gifs/row<k>.gif, renders/redteam/gifs/manifest.json.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "renders" / "redteam"
FT = "pretrained_assembly/tight_insertion/model.pth"
PLAY = "pretrained_policy/model.pth"

# (tile id, problem, checkpoint, caption, want)
#   want: success | fail | fail_nopre (never reaches pre-insert) | pre (reaches pre-insert)
ROWS = [
    ("Finetuned policy: same inserted end", [
        ("ft_lpeg", "rt.lpeg_repro.density.honest", FT, "L-peg (trained) · 95%", "success"),
        ("ft_tpeg", "rt.tpeg.density.honest", FT, "T-peg · 95%", "success"),
        ("ft_tabmid", "rt.tab_mid.density.honest", FT, "Tab at middle · 59%", "success"),
    ]),
    ("Finetuned policy: bar length", [
        ("ft_len200", "rt.len200.density.honest", FT, "200 mm · 78%", "success"),
        ("ft_len300", "rt.len300.density.honest", FT, "300 mm · 36%", "fail"),
        ("ft_len150", "rt.len150.density.honest", FT, "150 mm · 0%", "fail_nopre"),
    ]),
    ("Finetuned policy: cross-section", [
        ("ft_square25", "rt.square25.density.honest", FT, "Square 25 mm · 81%", "success"),
        ("ft_round25", "rt.round25.density.honest", FT, "Round 25 mm · 51%", "success"),
        ("ft_plus30", "rt.plus30.density.honest", FT, "Plus shape · 18%", "fail"),
    ]),
    ("Same 15 mm square: finetuned vs play-only", [
        ("ft_square15", "rt.square15.density.honest", FT, "Sq 15, finetuned: 2% reach", "fail_nopre"),
        ("play_square15", "rt.square15.density.honest", PLAY, "Sq 15, play-only: 50% reach", "pre"),
        ("play_pencil", "rt.pencil.density.honest", PLAY, "Pencil, play-only: 2% reach", "fail_nopre"),
    ]),
]
# Start poses are drawn exactly like the evaluation's reset (PreciseAssembly.yaml, eval
# randomization off): x, y = table centre + U(+-0.1 m), z = table_reset_z 0.38 +
# table_object_z_offset 0.25 + U(+-0.02 m), uniformly random orientation. The object
# drops onto the table, as in the sweep. Clips whose episode ends within 100 steps are
# skipped, as the sweep discards those starts as unstable.
MAX_TRIES = 10
MIN_EPISODE_STEPS = 100


def sample_start(rng):
    import numpy as np
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    if q[0] < 0:
        q = -q
    return [float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.1, 0.1)), float(0.63 + rng.uniform(-0.02, 0.02)),
            *map(float, q)]
CAMERA = dict(eye=(0.55, -0.95, 0.78), lookat=(-0.04, -0.02, 0.16))


def tiles():
    for _, row in ROWS:
        yield from row


def outcome_ok(state: dict, want: str) -> bool:
    s, g = int(state["successes"]), int(state["max_goals"])
    return {"success": s >= g, "fail": s < g, "fail_nopre": s == 0, "pre": s >= 1}[want]


def record(args) -> None:
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    for tid, problem, ckpt, cap, want in tiles():
        d = OUT / tid
        meta_p = d / "chosen.json"
        if meta_p.is_file():
            print(f"[skip] {tid}: {json.loads(meta_p.read_text())}")
            continue
        import zlib
        import numpy as np
        rng = np.random.default_rng(zlib.crc32(tid.encode()))
        chosen, history = None, []
        for k in range(args.tries):
            pose = sample_start(rng)
            cmd = [sys.executable, "evaluation/render_assembly_sequence.py", "--robot", "kuka_sharpa",
                   "--problems", problem, "--checkpoints", ckpt, "--out", str(d), "--record-only",
                   "--max-steps", "620", "--start-poses", json.dumps([pose])]
            log = OUT / f"{tid}_try{k}.log"
            with open(log, "w") as fh:
                subprocess.run(cmd, cwd=REPO, env=env, stdout=fh, stderr=subprocess.STDOUT, timeout=900)
            st_p = d / "state_0.json"
            if not st_p.is_file():
                print(f"[{tid}] try {k}: no state (see {log.name})")
                continue
            st = json.loads(st_p.read_text())
            st_p.unlink()
            unstable = int(st["steps"]) < MIN_EPISODE_STEPS and int(st["successes"]) < int(st["max_goals"])
            ok = (not unstable) and outcome_ok(st, want)
            history.append(dict(try_=k, successes=st["successes"], max_goals=st["max_goals"], steps=st["steps"],
                                unstable=unstable))
            print(f"[{tid}] try {k}: goals {st['successes']}/{st['max_goals']} retract={st['retract_succeeded']} "
                  f"steps={st['steps']}{' (unstable start, skipped)' if unstable else ''} want={want} -> "
                  f"{'OK' if ok else 'retry'}", flush=True)
            if ok:
                chosen = dict(start_pose=pose, tries=k + 1, successes=st["successes"], max_goals=st["max_goals"],
                              steps=st["steps"], want=want, matched=True, history=history)
                break
        if chosen is None:
            chosen = dict(start_pose=pose, tries=args.tries, want=want, matched=False, history=history)
            print(f"[{tid}] no try matched '{want}'; keeping the last one")
        meta_p.write_text(json.dumps(chosen))


def render(args) -> None:
    (OUT / "tiles").mkdir(parents=True, exist_ok=True)
    for tid, *_ in tiles():
        mp4 = OUT / "tiles" / f"{tid}.mp4"
        if mp4.is_file():
            continue
        cmd = [args.blender, "-b", "-P", "evaluation/blender_render_rollout.py", "--",
               "--rollout", str(OUT / tid), "--out", str(mp4), "--width", str(args.tile), "--height", str(args.tile),
               "--samples", str(args.samples), "--fps", str(args.fps), "--hold-start-s", "0.3", "--hold-end-s", "0.8",
               "--camera-eye", *map(str, CAMERA["eye"]), "--camera-lookat", *map(str, CAMERA["lookat"]),
               "--orbit-deg", "0", "--push-in", "1.0"]
        log = OUT / "tiles" / f"{tid}.log"
        with open(log, "w") as fh:
            r = subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT)
        print(f"[render] {tid}: exit {r.returncode} -> {mp4.name if mp4.is_file() else 'FAILED, see ' + log.name}",
              flush=True)


def compose(args) -> None:
    import imageio.v3 as iio
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    gdir = OUT / args.gif_dir
    gdir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", args.font)
    manifest = []
    for k, (row_title, row) in enumerate(ROWS):
        clips = [iio.imread(OUT / "tiles" / f"{tid}.mp4") for tid, *_ in row]
        n = max(len(c) for c in clips)
        T, bar = args.tile, args.bar
        frames = []
        for f in range(0, n, args.stride):
            canvas = Image.new("RGB", (T * len(row), T + bar), (40, 42, 47))
            d = ImageDraw.Draw(canvas)
            for j, (c, (tid, _, _, cap, _)) in enumerate(zip(clips, row)):
                im = Image.fromarray(c[min(f, len(c) - 1)]).resize((T, T))
                canvas.paste(im, (j * T, bar))
                w = d.textlength(cap, font=font)
                d.text((j * T + (T - w) / 2, (bar - args.font) / 2 - 2), cap, font=font, fill=(255, 255, 255))
            frames.append(canvas.quantize(colors=args.colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
        out = gdir / f"row{k + 1}.gif"
        frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / args.fps * args.stride),
                       loop=0, optimize=True, disposal=1)
        manifest.append(dict(row=k + 1, title=row_title, file=out.name, frames=len(frames),
                             tiles=[dict(id=t[0], caption=t[3], **json.loads((OUT / t[0] / "chosen.json").read_text()))
                                    for t in row]))
        print(f"[compose] {out.name}: {len(frames)} frames, {out.stat().st_size / 1e6:.1f} MB", flush=True)
    (gdir / "manifest.json").write_text(json.dumps(manifest, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["record", "render", "compose"])
    ap.add_argument("--tries", type=int, default=MAX_TRIES)
    ap.add_argument("--blender", default="blender")
    ap.add_argument("--tile", type=int, default=400)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--stride", type=int, default=1, help="keep every n-th rendered frame in the GIF")
    ap.add_argument("--bar", type=int, default=60)
    ap.add_argument("--font", type=int, default=21)
    ap.add_argument("--colors", type=int, default=192)
    ap.add_argument("--gif-dir", default="gifs", help="output folder under renders/redteam/")
    args = ap.parse_args()
    {"record": record, "render": render, "compose": compose}[args.stage](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
