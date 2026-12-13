"""
Check the grasp point of every bending leaf: is the "mid-blade point" the env computes (_leaf_frames) actually
on the blade, or in the air (e.g. between the edges of a folded / curled blade)?

For each leaf's middle segment (Leaf_XXX_s1) it repeats the env's computation (midline point = average of the
vertices nearest the middle of the segment, which lie on both edges) and measures the distance from that point to
the nearest point on the segment's mesh triangles. It also reports the closest surface point, which the env could
use instead.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\leaf_point_check.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Leaf grasp point check.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np
from pxr import Usd, UsdGeom

PLANT = "C:/Users/deb8/Documents/isaac_sim_io4ag/isaac_sim_assets/corn_plant_articulated.usda"


def closest_point_on_triangle(p, a, b, c):
    # Standard closest-point-on-triangle (Ericson, Real-Time Collision Detection 5.1.5)
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = ab @ ap, ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3, d4 = ab @ bp, ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + ab * (d1 / (d1 - d3))
    cp = p - c
    d5, d6 = ab @ cp, ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + ac * (d2 / (d2 - d6))
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)))
    denom = 1.0 / (va + vb + vc)
    return a + ab * (vb * denom) + ac * (vc * denom)


stage = Usd.Stage.Open(PLANT)
root = stage.GetDefaultPrim()
to_root = np.array(UsdGeom.Xformable(root).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse())
names = sorted(c.GetName()[:-3] for c in root.GetChildren() if c.GetName().endswith("_s0"))

print(f"{'leaf':10s} {'point->blade (cm)':>18s} {'blade width (cm)':>17s}")
for name in names:
    pts, tris = [], []
    for prim in Usd.PrimRange(stage.GetPrimAtPath(f"{root.GetPath()}/{name}_s1")):
        if prim.GetTypeName() != "Mesh":
            continue
        mesh = UsdGeom.Mesh(prim)
        p = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)
        m = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())) @ to_root
        p = p @ m[:3, :3] + m[3, :3]
        # Fan-triangulate the faces
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        k = 0
        for cnt in counts:
            for j in range(1, cnt - 1):
                tris.append(p[[idx[k], idx[k + j], idx[k + j + 1]]])
            k += cnt
        pts.append(p)
    pts = np.concatenate(pts)

    # Same as the env's _leaf_frames: length direction and midline point
    _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
    length = vt[0]
    proj = (pts - pts.mean(axis=0)) @ length
    near = pts[np.argsort(np.abs(proj - np.median(proj)))[:4]]
    mid = near.mean(axis=0)

    # Distance to the blade surface
    best = min((closest_point_on_triangle(mid, *t) for t in tris), key=lambda q: np.linalg.norm(q - mid))
    width = np.ptp((near - mid) @ np.linalg.svd(near - mid)[2][0]) if len(near) > 1 else 0.0
    print(f"{name:10s} {np.linalg.norm(best - mid) * 100:18.1f} {width * 100:17.1f}")

simulation_app.close()
