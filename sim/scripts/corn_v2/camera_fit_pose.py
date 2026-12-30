"""
Fit the real Spinel's POSITION and angle in the sim from one frame with the arm at #39: the robot's own meshes
(dump_scene.py) are drawn through the measured lens and matched to the dark arm + gripper in the photo.
camera_fit_scene.py can only turn the camera; this also moves it. Run with the lerobot061 python.

--level PITCH ROLL ties pitch and roll to values measured from vertical room edges (door), +/- 1 deg.
"""
import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--real", default="C:/Claude Code/robot/reference_frames/real_spinel_start39_2026-12-29_secured.png")
p.add_argument("--mesh", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-29/robot_mesh.npz")
p.add_argument("--calib", default="C:/Claude Code/robot/spinel_calib.json")
p.add_argument("--window", type=int, nargs=4, default=(425, 40, 615, 425))
p.add_argument("--thresh", type=int, default=130)
p.add_argument("--tip", type=float, default=0.149, help="fingertip correction (rad), 0 = as in the sim")
p.add_argument("--level", type=float, nargs=2, default=None)
p.add_argument("--out", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-29/pose")
args = p.parse_args()

W, H = 640, 480
EYE = np.array([-0.18, 0.15, 0.31])                     # the measured lens position used so far
lens = json.load(open(args.calib))
K, k1 = np.array(lens["K"]), lens["dist"][0]
assert lens["model"] == "fisheye" and not any(lens["dist"][1:])


def rot(yaw, pitch, roll):
    """As camera_fit_scene.py: columns = camera forward, left, up in the env frame."""
    y, pt, r = map(math.radians, (yaw, -pitch, roll))
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pt), 0, math.sin(pt)], [0, 1, 0], [-math.sin(pt), 0, math.cos(pt)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return Rz @ Ry @ Rx


def load_arm():
    """Arm + gripper + arm base triangles, vertices snapped to a 3 mm grid so there are few enough to draw quickly."""
    d = np.load(args.mesh)
    parts = []
    for i, n in enumerate(d["names"]):
        tri = d["tri"][d["link"] == i].astype(float)
        if "visuals/base_link/" in n:
            tri = tri + [0.12, 0.0, 0.184]                # the export puts the arm base at the Jackal's origin
        elif "kinova_arm" not in n:
            continue
        for side, sign in (("left", -1), ("right", 1)):
            if side + "_finger_dist" in n:                # Kinova's fingertip coupling: tip = -0.676 * base + 0.149 rad;
                j = list(d["body_names"]).index("kinova_arm_%s_finger_dist_link" % side)      # the sim leaves out the 0.149
                h = args.tip * sign
                Rz = np.array([[math.cos(h), -math.sin(h), 0], [math.sin(h), math.cos(h), 0], [0, 0, 1]])
                R, t = d["body_rot"][j], d["body_pos"][j]
                tri = (tri - t) @ R @ Rz.T @ R.T + t
        parts.append(tri)
    q = np.round(np.concatenate(parts) / 0.003)
    a, b, c = q[:, 0], q[:, 1], q[:, 2]
    ok = (a != b).any(1) & (b != c).any(1) & (a != c).any(1)
    return np.unique(q[ok].reshape(-1, 9), axis=0).reshape(-1, 3, 3) * 0.003


def silhouette(tri, pose):
    c = (tri - pose[:3]) @ rot(*pose[3:])                 # forward, left, up
    c = c[(c[..., 0] > 0.03).all(1)]
    x, y = -c[..., 1] / c[..., 0], -c[..., 2] / c[..., 0]
    r = np.hypot(x, y)
    th = np.arctan(r)
    s = th * (1 + k1 * th ** 2) / np.maximum(r, 1e-9)
    uv = np.stack([K[0, 0] * x * s + K[0, 2], K[1, 1] * y * s + K[1, 2]], -1)
    uv = uv[(th < 1.2).all(1) & ((uv.max(1) > 0) & (uv.min(1) < [W, H])).all(1)]
    im = np.zeros((H, W), np.uint8)
    for t in np.round(np.clip(uv, -2000, 2000) * 16).astype(np.int32):
        cv2.fillConvexPoly(im, t, 1, shift=4)
    return im


real = cv2.imread(args.real)
gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
# dark against the wall; the wall itself gets darker toward the floor, so the limit follows it
wall = np.array([np.median(gray[y, 500:540]) if y > 320 else 255 for y in range(H)])
mask = (gray < np.minimum(args.thresh, 0.62 * wall)[:, None]).astype(np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(1 - mask)          # fill small bright spots inside the arm (light, cables)
for i in range(1, n):
    if st[i, cv2.CC_STAT_AREA] < 400:
        mask[lab == i] = 1
x0, y0, x1, y1 = args.window
M = mask[y0:y1, x0:x1]
DT = np.minimum(cv2.distanceTransform(1 - M, cv2.DIST_L2, 5) + cv2.distanceTransform(M, cv2.DIST_L2, 5), 40)
ARM = load_arm()
SCALE = np.array([0.02, 0.02, 0.02, 3, 3, 3])


def stats(pose):
    s = silhouette(ARM, pose)[y0:y1, x0:x1]
    diff = s != M
    return (s & M).sum() / max(1, (s | M).sum()), (diff * DT).sum() / M.sum() + diff.sum() / M.sum()


def nelder_mead(f, x, size, evals):
    """Plain simplex search (this env has no scipy)."""
    S = np.vstack([x, x + np.eye(len(x)) * size])
    F = np.array([f(q) for q in S])
    n = len(S)
    while n < evals and np.abs(S[1:] - S[0]).max() > 0.005:
        o = np.argsort(F)
        S, F = S[o], F[o]
        mid = S[:-1].mean(0)
        a = mid + (mid - S[-1])
        fa = f(a)
        n += 1
        if fa < F[0]:
            b = mid + 2 * (mid - S[-1])
            fb = f(b)
            n += 1
            S[-1], F[-1] = (b, fb) if fb < fa else (a, fa)
        elif fa < F[-2]:
            S[-1], F[-1] = a, fa
        else:
            b = mid + 0.5 * ((a if fa < F[-1] else S[-1]) - mid)
            fb = f(b)
            n += 1
            if fb < min(fa, F[-1]):
                S[-1], F[-1] = b, fb
            else:
                S[1:] = S[0] + 0.5 * (S[1:] - S[0])
                F[1:] = [f(q) for q in S[1:]]
                n += len(S) - 1
    return S[np.argmin(F)], F.min()


def fit(job):
    free, start = np.array(job[0]), np.array(job[1], float)

    def cost(u):
        pose = start + np.bincount(free, u, 6) * SCALE
        c = stats(pose)[1]
        if args.level:
            c += 0.02 * ((pose[4] - args.level[0]) ** 2 + (pose[5] - args.level[1]) ** 2)
        return c
    n = len(free)
    u = np.zeros(n)
    for size in (1.0, 0.3):                               # restart once from the best point with a smaller simplex
        u, val = nelder_mead(cost, u, size, 300)
    return val, start + np.bincount(free, u, 6) * SCALE, n


if __name__ == "__main__":
    pr = args.level or (25.0, 5.0)
    ang = [(y, pr[0], pr[1]) for y in (12, 20)]
    jobs = [((3, 4, 5), (*EYE, *a)) for a in ang]
    jobs += [((0, 1, 2, 3, 4, 5), (*(EYE + e), *a)) for a in ang for e in ((0, 0, 0), (0.03, 0, 0.02), (-0.03, 0.02, -0.02))]
    print(len(ARM), "arm triangles,", int(M.sum()), "real arm pixels in the window")
    with ProcessPoolExecutor(4) as ex:
        res = sorted(ex.map(fit, jobs), key=lambda r: (r[2], r[0]))
    for c, q, n in res:
        print("%d free: cost %.3f IoU %.3f | eye %s (moved %s cm) | yaw %.2f pitch %.2f roll %.2f"
              % (n, c, stats(q)[0], np.round(q[:3], 3), np.round((q[:3] - EYE) * 100, 1), *q[3:]))
    o = real.copy()
    for n, col in ((3, (255, 80, 0)), (6, (0, 0, 255))):   # blue: only turned, red: moved too
        q = [r[1] for r in res if r[2] == n][0]
        cs, _ = cv2.findContours(silhouette(ARM, q), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(o, cs, -1, col, 1)
    cs, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, (0, 200, 0), 1)
    cv2.rectangle(o, (x0, y0), (x1 - 1, y1 - 1), (0, 200, 0), 1)
    cv2.imwrite(args.out + "_overlay.png", cv2.resize(o[:, 320:], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
    np.save(args.out + ".npy", q)
