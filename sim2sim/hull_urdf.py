"""Write a copy of a URDF whose collision meshes are their convex hulls.

Isaac's URDF importer (collider_type convex_hull) and MuJoCo both collide with
each collision mesh's convex hull. SuperDex bakes an SDF from the raw mesh, and
several Sharpa meshes are not watertight; giving it the hulls keeps the contact
geometry identical across the three simulators and makes every SDF well-defined.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh


def closed_hull(m: trimesh.Trimesh) -> trimesh.Trimesh:
    """Convex hull that is a closed surface.

    qhull leaves an open face on a few Sharpa meshes whose vertices nearly
    coincide; SuperDex then warns that the SDF sign may be wrong. Merging
    vertices on a 1 um grid first closes the hull (volume change < 0.01%).
    """
    for tol in (0.0, 1e-6, 1e-5):
        v = m.vertices if tol == 0 else np.unique(np.round(m.vertices / tol) * tol, axis=0)
        h = trimesh.convex.convex_hull(v)
        if h.is_watertight:
            return h
    raise RuntimeError("could not build a closed convex hull")


def hull_urdf(src: Path, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tree = ET.parse(src)
    for col in tree.getroot().iter("collision"):
        mesh = col.find("geometry/mesh")
        if mesh is None:
            continue
        fn = mesh.get("filename")
        path = (src.parent / fn).resolve()
        hull_path = out_dir / (fn.replace("/", "__").rsplit(".", 1)[0] + "_hull_closed.obj")
        if not hull_path.exists():
            m = trimesh.load(path, force="mesh")
            tmp = hull_path.with_suffix(f".{os.getpid()}.tmp.obj")
            closed_hull(m).export(tmp)
            os.replace(tmp, hull_path)  # atomic: parallel workers never read a partial file
        mesh.set("filename", str(hull_path))
    for vis in tree.getroot().iter("visual"):
        mesh = vis.find("geometry/mesh")
        if mesh is not None:
            mesh.set("filename", str((src.parent / mesh.get("filename")).resolve()))
    out = out_dir / (src.stem + "_hulls.urdf")
    tmp = out.with_suffix(f".{os.getpid()}.tmp")
    tree.write(tmp)
    os.replace(tmp, out)  # atomic, as above
    return out
