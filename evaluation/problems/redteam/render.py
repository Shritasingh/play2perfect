"""Render every red-teaming variant from its collision geometry (CPU, matplotlib).

For each variant: a 3-D view of the peg seated in its matched hole (hole drawn
translucent) at one shared scale, and a top-down section through the hole at
mid-wall height showing the peg cross-section inside the walls.

Writes results/redteam/variants_sheet.png and results/redteam/variants/<name>.png.

Usage:
    python evaluation/problems/redteam/render.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from matplotlib.patches import Polygon  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "results" / "redteam"

# Body -> world for the insert pose (quat -90 deg about Y): body +X up, body +Z -> world -X.
R_INSERT = np.array([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
ORANGE = np.array([0.93, 0.49, 0.13])
GREY = np.array([0.55, 0.58, 0.62])
LIGHT = np.array([-0.4, -0.6, 0.8]) / np.linalg.norm([-0.4, -0.6, 0.8])
LIM = dict(x=(-0.06, 0.06), y=(-0.115, 0.115), z=(0.0, 0.37))


def _gen():
    p = Path(__file__).with_name("generate.py")
    spec = importlib.util.spec_from_file_location("_rt_generate", p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_rt_generate"] = mod
    spec.loader.exec_module(mod)
    return mod


def _box(center, size, yaw):
    m = trimesh.creation.box(size)
    T = trimesh.transformations.rotation_matrix(yaw, [0, 0, 1])
    T[:3, 3] = center
    m.apply_transform(T)
    return m


def _shade(mesh, base, alpha):
    n = mesh.face_normals
    k = 0.38 + 0.62 * np.clip(n @ LIGHT, 0, 1)
    rgba = np.concatenate([np.clip(base[None] * k[:, None], 0, 1), np.full((len(k), 1), alpha)], axis=1)
    return rgba


def _add(ax, mesh, base, alpha, edge=None):
    pc = Poly3DCollection(mesh.vertices[mesh.faces], facecolors=_shade(mesh, base, alpha),
                          edgecolors=edge or "none", linewidths=0.15)
    ax.add_collection3d(pc)


def seated(gen, v, final_z):
    peg = gen.union(gen.object_meshes(v))
    T = np.eye(4)
    T[:3, :3] = R_INSERT
    T[:3, 3] = (0, 0, final_z)
    peg.apply_transform(T)
    holes = [_box(c, s, y) for c, s, y in gen.hole_boxes(v)]
    return peg, holes


def draw_panel(fig, spec_top, spec_bot, gen, v, meta, annotate=True):
    peg, holes = seated(gen, v, meta["insert_final_z"])
    ax = fig.add_subplot(spec_top, projection="3d")
    for h in holes:
        _add(ax, h, GREY, 0.16)
    _add(ax, peg, ORANGE, 1.0)
    ax.set_xlim(*LIM["x"]); ax.set_ylim(*LIM["y"]); ax.set_zlim(*LIM["z"])
    # Same zoom for every panel, so the shared scale holds across images.
    ax.set_box_aspect([LIM["x"][1] - LIM["x"][0], LIM["y"][1] - LIM["y"][0], LIM["z"][1] - LIM["z"][0]],
                      zoom=1.0 if annotate else 1.1)
    ax.view_init(elev=18, azim=-58)
    ax.set_axis_off()
    if annotate:
        ax.set_title(f"{v.level}  {v.label}", fontsize=10.5, fontweight="bold", loc="left", pad=0)

    # Top-down section through the walls (z = 35 mm), in the hole frame, zoomed to +-28 mm.
    a2 = fig.add_subplot(spec_bot)
    zc = gen.BASE_T + gen.WALL_H / 2
    for c, s, y in gen.hole_boxes(v)[1:]:
        corners = np.array([[-s[0] / 2, -s[1] / 2], [s[0] / 2, -s[1] / 2], [s[0] / 2, s[1] / 2], [-s[0] / 2, s[1] / 2]])
        Rz = np.array([[np.cos(y), -np.sin(y)], [np.sin(y), np.cos(y)]])
        pts = corners @ Rz.T + np.array(c[:2])
        # Opaque: overlapping translucent wall boxes would draw a moire "star" at the corners.
        a2.add_patch(Polygon(pts * 1e3, closed=True, facecolor=(0.74, 0.76, 0.79), edgecolor="none"))
    sec = peg.section(plane_origin=(0, 0, zc), plane_normal=(0, 0, 1))
    if sec is not None:
        p2, _ = (sec.to_2D if hasattr(sec, "to_2D") else sec.to_planar)(to_2D=np.eye(4))
        for poly in p2.polygons_full:
            a2.add_patch(Polygon(np.asarray(poly.exterior.coords) * 1e3, closed=True, facecolor=ORANGE, edgecolor="black", lw=0.4))
    a2.set_xlim(-28, 28); a2.set_ylim(-28, 28); a2.set_aspect("equal")
    if annotate:
        a2.tick_params(labelsize=7, length=2)
        a2.set_xticks([-20, 0, 20]); a2.set_yticks([-20, 0, 20])
        for sp in a2.spines.values():
            sp.set_linewidth(0.5)
    else:  # text-free for the report page (it supplies labels in both themes)
        a2.set_axis_off()
        a2.add_patch(Polygon([[-28, -28], [28, -28], [28, 28], [-28, 28]], closed=True, fill=False,
                             edgecolor=(0.6, 0.62, 0.66), lw=0.6))
        return ax, a2
    txt = (f"{meta['mass_density_g']:.1f} g  ·  thinnest {meta['min_cross_mm']:.1f} mm\n"
           f"d_task {100 * meta['d_task_rel']:.1f}%  ·  d_play {100 * meta['d_play_rel']:.1f}%")
    ax.text2D(0.0, 0.95, txt, transform=ax.transAxes, fontsize=8, va="top", ha="left",
              family="monospace", color="#333")
    return ax, a2


def main() -> None:
    gen = _gen()
    meta = {m["name"]: m for m in json.loads((REPO / "assets/urdf/redteam/variants.json").read_text())["variants"]}
    (OUT / "variants").mkdir(parents=True, exist_ok=True)

    cols, rows = 5, 4
    fig = plt.figure(figsize=(cols * 4.0, rows * 5.6), dpi=110)
    gs = fig.add_gridspec(rows * 2, cols, height_ratios=[3.4, 1.0] * rows, hspace=0.18, wspace=0.05,
                          left=0.01, right=0.99, top=0.965, bottom=0.02)
    for i, v in enumerate(gen.VARIANTS):
        r, c = divmod(i, cols)
        draw_panel(fig, gs[2 * r, c], gs[2 * r + 1, c], gen, v, meta[v.name])
    fig.suptitle("Geometric red-teaming variants of tight_insertion — peg seated in its matched hole "
                 "(0.5 mm/side); 3-D views share one scale; lower plots: section through the hole walls (mm)",
                 fontsize=12.5, x=0.01, ha="left")
    fig.savefig(OUT / "variants_sheet.png")
    plt.close(fig)

    for v in gen.VARIANTS:  # single-variant images for the report
        f = plt.figure(figsize=(2.4, 4.2), dpi=110)
        g = f.add_gridspec(2, 1, height_ratios=[3.4, 1.0], hspace=0.04, left=0.02, right=0.98, top=0.99, bottom=0.02)
        draw_panel(f, g[0], g[1], gen, v, meta[v.name], annotate=False)
        f.savefig(OUT / "variants" / f"{v.name}.png", transparent=True)
        plt.close(f)
    print(f"wrote {OUT / 'variants_sheet.png'} and {len(gen.VARIANTS)} single images")


if __name__ == "__main__":
    main()
