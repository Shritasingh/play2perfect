"""Tile several episode GIFs horizontally; shorter ones hold their last frame.

    python superdex_eval/side_by_side.py out.gif a.gif b.gif c.gif
"""

import sys

from PIL import Image, ImageSequence


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    clips = [[f.convert("RGB") for f in ImageSequence.Iterator(Image.open(p))] for p in paths]
    dur = Image.open(paths[0]).info.get("duration", 67)
    n = max(len(c) for c in clips)
    w, h = sum(c[0].width for c in clips), max(c[0].height for c in clips)
    frames = []
    for i in range(n):
        canvas = Image.new("RGB", (w, h), "white")
        x = 0
        for c in clips:
            f = c[min(i, len(c) - 1)]
            canvas.paste(f, (x, 0))
            x += f.width
        frames.append(canvas.quantize(colors=255))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=dur, loop=0, optimize=True)
    print(f"{n} frames, {w}x{h} -> {out}")


if __name__ == "__main__":
    main()
