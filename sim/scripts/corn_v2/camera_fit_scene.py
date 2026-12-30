"""
Fit the sim scene camera's aim (yaw, pitch, roll; eye fixed) to a real Spinel frame, matching the ARM + GRIPPER only.
Run with the lerobot061 python after camera_fit_render.py made the wide render.

The eye is fixed, so a new aim is a pure rotation: each candidate's 94 deg pinhole image is resampled from the one wide
(140 deg) render. Real mask = arm pixels darker than the wall (gray < --thresh) inside a window around the gripper and
upper arm; sim mask = segmentation ids of the Kinova links + the arm base. Score = IoU inside the window.
The real Spinel has barrel distortion. Without --calib the candidate camera is a 94 deg pinhole (a few-pixel residual
near the edges). With --calib robot/spinel_calib.json (robot/spinel_calibrate.py) it has the measured lens.
"""
import argparse
import json
import math

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--render", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-21/render.npz")
p.add_argument("--real", default="C:/Claude Code/robot/reference_frames/real_spinel_start39_2026-12-21_newmount.png")
p.add_argument("--thresh", type=int, default=150)
p.add_argument("--window", type=int, nargs=4, default=(450, 40, 640, 320), help="x0 y0 x1 y1 in the 640x480 real frame")
p.add_argument("--out", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-21/fit_scene")
p.add_argument("--calib", default="", help="robot/spinel_calib.json: use the measured lens instead of the pinhole")
args = p.parse_args()

W, H, FOV = 640, 480, 94.0          # real Spinel stream; sim uses the same 94 deg pinhole (rendered at 512x384)
F = W / 2 / math.tan(math.radians(FOV / 2))


def rot(yaw, pitch, roll):
    """World-from-camera rotation, camera axes forward x, left y, up z (Isaac 'world' convention)."""
    y, pt, r = map(math.radians, (yaw, -pitch, roll))
    Rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
    Ry = np.array([[math.cos(pt), 0, math.sin(pt)], [0, 1, 0], [-math.sin(pt), 0, math.cos(pt)]])
    Rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
    return Rz @ Ry @ Rx


d = np.load(args.render)
labels = json.loads(str(d["seg_labels"]))
arm_ids = [int(i) for i, path in labels.items() if "kinova_arm" in path or "base_link/visuals/base_link/" in path]
sim_mask_wide = np.isin(d["seg"], arm_ids).astype(np.uint8)
wide_rgb = d["scene_wide"]
HW, WW = sim_mask_wide.shape
FW = WW / 2 / math.tan(math.radians(float(d["wide_fov"]) / 2))
R_wide = rot(*d["aim"])

# Rays of every real pixel in camera coords (forward, left, up)
u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
rays = np.stack([np.full_like(u, F), -(u - W / 2), -(v - H / 2)], -1)
if args.calib:
    lens = json.load(open(args.calib))
    assert (lens["width"], lens["height"]) == (W, H)
    uv = np.stack([u - 0.5, v - 0.5], -1).reshape(-1, 1, 2)       # OpenCV: pixel centres at whole numbers
    K, D = np.array(lens["K"]), np.array(lens["dist"])
    if lens["model"] == "fisheye":
        xy = cv2.fisheye.undistortPoints(uv, K, D)
    else:
        xy = cv2.undistortPointsIter(uv, K, D, None, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10))
    xy = xy.reshape(H, W, 2)
    rays = np.stack([np.ones((H, W)), -xy[..., 0], -xy[..., 1]], -1)
    print(f"lens: {lens['model']}, {lens['hfov_deg']} x {lens['vfov_deg']} deg, calibration pass {lens['pass']}")


def resample(img, aim, interp=cv2.INTER_NEAREST, rays=rays):
    """The candidate camera's 640x480 view (or the part given by rays), resampled from the wide render."""
    c = rays @ (R_wide.T @ rot(*aim)).T           # candidate cam -> world -> wide cam
    mx = (WW / 2 - FW * c[..., 1] / c[..., 0]).astype(np.float32)
    my = (HW / 2 - FW * c[..., 2] / c[..., 0]).astype(np.float32)
    return cv2.remap(img, mx - 0.5, my - 0.5, interp, borderValue=0)


real = cv2.imread(args.real)
gray = cv2.cvtColor(real, cv2.COLOR_BGR2GRAY)
x0, y0, x1, y1 = args.window
win = np.zeros((H, W), bool)
win[y0:y1, x0:x1] = True
real_mask = (gray < args.thresh) & win
real_mask = cv2.morphologyEx(real_mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0


rays_win, real_win = rays[y0:y1, x0:x1], real_mask[y0:y1, x0:x1]      # only the window counts (4x faster)


def score(aim):
    m = resample(sim_mask_wide, aim, rays=rays_win) > 0
    return (m & real_win).sum() / max(1, (m | real_win).sum())


def search(center, half, step):
    best = (-1, None)
    for yaw in np.arange(center[0] - half[0], center[0] + half[0] + 1e-6, step):
        for pitch in np.arange(center[1] - half[1], center[1] + half[1] + 1e-6, step):
            for roll in np.arange(center[2] - half[2], center[2] + half[2] + 1e-6, step):
                s = score((yaw, pitch, roll))
                if s > best[0]:
                    best = (s, (round(float(yaw), 2), round(float(pitch), 2), round(float(roll), 2)))
    return best


start = tuple(float(a) for a in d["aim"])
print(f"current env aim {start}: IoU {score(start):.3f}  (real arm pixels in window {real_mask.sum()})")
s, aim = search(start, (14, 14, 14), 2.0)
print(f"coarse (2 deg): {aim} IoU {s:.3f}")
s, aim = search(aim, (2, 2, 2), 0.5)
print(f"fine (0.5 deg): {aim} IoU {s:.3f}")
s, aim = search(aim, (0.5, 0.5, 0.5), 0.25)
print(f"final (0.25 deg): yaw {aim[0]} pitch {aim[1]} roll {aim[2]}, IoU {s:.3f}")
fwd = rot(*aim)[:, 0]
print("forward unit vector (env frame)", np.round(fwd, 4), "-> target = eye + forward:",
      np.round(np.array((-0.18, 0.15, 0.31)) + fwd, 4))

# Overlays: real frame with the sim arm outline (current aim: blue, fitted: red) and the real mask window (green)
o = real.copy()
for a, col in ((start, (255, 80, 0)), (aim, (0, 0, 255))):
    cs, _ = cv2.findContours((resample(sim_mask_wide, a) > 0).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, col, 2)
rc, _ = cv2.findContours(real_mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(o, rc, -1, (0, 200, 0), 1)
cv2.rectangle(o, (x0, y0), (x1 - 1, y1 - 1), (0, 200, 0), 1)
cv2.imwrite(args.out + "_overlay.png", o)
cv2.imwrite(args.out + "_sim_resampled.png", cv2.cvtColor(resample(wide_rgb, aim, cv2.INTER_LINEAR), cv2.COLOR_RGB2BGR))
np.save(args.out + "_aim.npy", np.array(aim))
print("wrote", args.out + "_overlay.png")
