#!/usr/bin/env python3
"""Fit the Spinel lens (intrinsics + distortion) from the checkerboard photos of spinel_capture.py.

    python3 robot/spinel_calibrate.py                              # newest folder in robot/calib_spinel/
    python3 robot/spinel_calibrate.py --views robot/calib_spinel/20261230_140000

Works with OpenCV 4.2 (robot PC) and newer (Windows, lerobot061 env); no ROS.
Fits three lens models and compares them on photos left out of the fit (5 folds):
  standard: cv2.calibrateCamera (k1 k2 p1 p2 k3)       fisheye: cv2.fisheye.calibrate (k1..k4)
  fisheye_k1: the same fisheye with only k1 (k2..k4 = 0): cannot fold back when the image corners have no photos
The better one goes to robot/spinel_calib.json. Look at the check picture: the door and wall edges must become straight.
"""
import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"      # the CPU is enough, and it avoids OpenCL driver messages
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
p = argparse.ArgumentParser()
p.add_argument("--views", default="", help="folder with view_*.png (default: newest in robot/calib_spinel)")
p.add_argument("--square_mm", type=float, default=25.0, help="measured square size (does not change the lens numbers)")
p.add_argument("--frame", default=os.path.join(HERE, "reference_frames", "real_spinel_start39_2026-12-21_newmount.png"))
p.add_argument("--out", default=os.path.join(HERE, "spinel_calib.json"))
args = p.parse_args()

BOARD = (9, 6)
folder = args.views
if not folder:
    folders = sorted(glob.glob(os.path.join(HERE, "calib_spinel", "*", "")))
    if not folders:
        raise SystemExit("no photos: run spinel_capture.py first")
    folder = folders[-1]
obj = np.zeros((54, 1, 3), np.float64)
obj[:, 0, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * args.square_mm / 1000.0

MODELS = ("standard", "fisheye", "fisheye_k1")
pool = ThreadPoolExecutor(max(1, (os.cpu_count() or 2) - 1))       # OpenCV releases the GIL, so threads run in parallel


def find_board(f):
    """Image size and the 54 corners (None if not found) of one photo."""
    gray = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    ok, c = cv2.findChessboardCornersSB(gray, BOARD, flags=cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_ACCURACY)
    if not ok:                                              # OpenCV 4.2 misses some boards: use the classic finder
        ok, c = cv2.findChessboardCorners(gray, BOARD, flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE)
        if ok:
            g = c.reshape(6, 9, 2)                          # search window under half the smallest corner spacing
            gap = min(np.linalg.norm(np.diff(g, axis=0), axis=-1).min(), np.linalg.norm(np.diff(g, axis=1), axis=-1).min())
            win = int(np.clip(gap / 2 - 1, 2, 7))
            c = cv2.cornerSubPix(gray, c, (win, win), (-1, -1),
                                 (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01))
    return (gray.shape[1], gray.shape[0]), (c if ok else None)


names, pts = [], []
size = None
files = sorted(glob.glob(os.path.join(folder, "view_*.png")))
for f, (this_size, c) in zip(files, pool.map(find_board, files)):
    size = size or this_size
    if this_size != size:
        raise SystemExit("photos have different sizes: " + f)
    if c is None:
        print("  %s: board not found, skipped" % os.path.basename(f))
        continue
    names.append(os.path.basename(f))
    pts.append(c.reshape(-1, 1, 2).astype(np.float64))
print("%s: %d usable photos, %dx%d" % (folder, len(pts), size[0], size[1]))
if len(pts) < 10:
    raise SystemExit("need at least 10 usable photos (20 is better)")
W, H = size


def fit(model, idx):
    """Lens from the photos idx: camera matrix K and distortion D."""
    f0 = (W / 2) / np.radians(47)                           # first guess: 94 deg lens
    K = np.array([[f0, 0, W / 2], [0, f0, H / 2], [0, 0, 1.0]])
    if model == "standard":
        _, K, D, _, _ = cv2.calibrateCamera([obj.astype(np.float32)] * len(idx), [pts[i].astype(np.float32) for i in idx],
                                            size, K, None, flags=cv2.CALIB_USE_INTRINSIC_GUESS)
    else:
        flags = cv2.fisheye.CALIB_USE_INTRINSIC_GUESS + cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC + cv2.fisheye.CALIB_FIX_SKEW
        if model == "fisheye_k1":
            flags += cv2.fisheye.CALIB_FIX_K2 + cv2.fisheye.CALIB_FIX_K3 + cv2.fisheye.CALIB_FIX_K4
        _, K, D, _, _ = cv2.fisheye.calibrate([obj.reshape(1, -1, 3)] * len(idx), [pts[i].reshape(1, -1, 2) for i in idx],
                                              size, K, np.zeros((4, 1)), flags=flags,
                                              criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-8))
    return K, D.reshape(-1)


def try_fit(job):
    """fit() for the thread pool: returns the OpenCV error instead of raising it."""
    try:
        return fit(*job)
    except cv2.error as e:
        return e


def to_rays(model, K, D, uv):
    """Pixels -> x/z, y/z of their viewing rays (lens removed)."""
    uv = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    if model == "standard":
        # The default 5 iterations are not enough near the image corners of a wide lens
        return cv2.undistortPointsIter(uv, K, D, None, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-10))
    return cv2.fisheye.undistortPoints(uv, K, D)


def errors(model, K, D, i):
    """Reprojection error (px) of each corner of photo i, and the board tilt (deg). Only the board pose is fitted here."""
    _, rvec, tvec = cv2.solvePnP(obj, to_rays(model, K, D, pts[i]), np.eye(3), None)
    if model == "standard":
        _, rvec, tvec = cv2.solvePnP(obj, pts[i], K, D, rvec, tvec, True)
        proj = cv2.projectPoints(obj, rvec, tvec, K, D)[0]
    else:
        proj = cv2.fisheye.projectPoints(obj, rvec, tvec, K, D)[0]
    tilt = np.degrees(np.arccos(min(1.0, abs(cv2.Rodrigues(rvec)[0][2, 2]))))
    return np.linalg.norm(proj.reshape(-1, 2) - pts[i].reshape(-1, 2), axis=1), tilt


def rms(e):
    return float(np.sqrt(np.mean(np.square(e))))


def reaches_corners(model, K, D):
    """True if the lens curve keeps growing out to the image corners (a bad polynomial folds back)."""
    c = np.array([[0.5, 0.5], [W - 0.5, 0.5], [0.5, H - 0.5], [W - 0.5, H - 0.5]])
    n = to_rays(model, K, D, c).reshape(-1, 2)
    if not np.isfinite(n).all() or np.abs(n).max() > 20:
        return False
    for ray in n:                                           # walk from the centre to each corner
        line = np.linspace(0, 1, 200)[:, None] * ray
        p3 = np.concatenate([line, np.ones((200, 1))], 1).reshape(-1, 1, 3)
        zero = np.zeros(3)
        if model == "standard":
            uv = cv2.projectPoints(p3, zero, zero, K, D)[0]
        else:
            uv = cv2.fisheye.projectPoints(p3, zero, zero, K, D)[0]
        r = np.linalg.norm(uv.reshape(-1, 2) - K[:2, 2], axis=1)
        if (np.diff(r) <= 0).any():
            return False
    return bool(np.abs(uv.reshape(-1, 2)[-1] - c[-1]).max() < 1.0)      # and the inverse agrees


# Drop photos that fit no lens model (motion blur, bent board)
keep = list(range(len(pts)))
per_model = []
for model, res in zip(MODELS, pool.map(try_fit, [(m, keep) for m in MODELS])):
    if not isinstance(res, cv2.error):
        per_model.append([rms(errors(model, res[0], res[1], i)[0]) for i in keep])
if not per_model:
    raise SystemExit("no lens model could be fitted: take new photos")
per_view = np.min(per_model, axis=0)
limit = max(0.5, 3 * np.median(per_view))
for i in [i for i in keep if per_view[i] > limit]:
    print("  dropped %s: error %.2f px (limit %.2f)" % (names[i], per_view[i], limit))
    keep.remove(i)

all_uv = np.concatenate([pts[i].reshape(-1, 2) for i in keep])
far = np.linalg.norm(all_uv - [W / 2, H / 2], axis=1) > 0.4 * W                       # outer part of the image
results = {}
# Per model: 5 fits without every 5th photo (tested on those), then one with all photos
photo_sets = [[i for j, i in enumerate(keep) if j % 5 != fold] for fold in range(5)] + [keep]
fits = list(pool.map(try_fit, [(m, s) for m in MODELS for s in photo_sets]))
for n, model in enumerate(MODELS):
    mine = fits[6 * n:6 * n + 6]
    failed = [x for x in mine if isinstance(x, cv2.error)]
    if failed:
        print("%s: fit failed (%s)" % (model, str(failed[0]).strip().splitlines()[-1]))
        continue
    held = [errors(model, mine[j % 5][0], mine[j % 5][1], i)[0] for j, i in enumerate(keep)]
    K, D = mine[5]
    held = np.concatenate(held)
    e_all = np.concatenate([errors(model, K, D, i)[0] for i in keep])
    side = to_rays(model, K, D, [[0, K[1, 2]], [W, K[1, 2]], [K[0, 2], 0], [K[0, 2], H]]).reshape(-1, 2)
    hfov = np.degrees(np.arctan(-side[0, 0]) + np.arctan(side[1, 0]))
    vfov = np.degrees(np.arctan(-side[2, 1]) + np.arctan(side[3, 1]))
    results[model] = dict(K=K, D=D, fit=rms(e_all), held=rms(held), held_far=rms(held[far]) if far.any() else float("nan"),
                          ok=reaches_corners(model, K, D), hfov=hfov, vfov=vfov)
    r = results[model]
    print("%-10s fit %.3f px | left-out %.3f px (outer image %.3f) | fx %.1f fy %.1f cx %.1f cy %.1f | FOV %.1f x %.1f deg | "
          "usable to the corners: %s" % (model, r["fit"], r["held"], r["held_far"], K[0, 0], K[1, 1], K[0, 2], K[1, 2], hfov, vfov,
                                         "yes" if r["ok"] else "NO"))
    print("         distortion", np.round(D, 5).tolist())

usable = [m for m in results if results[m]["ok"]]
if not usable:
    raise SystemExit("no usable lens model: take more photos near the image edges and corners")
best = min(usable, key=lambda m: results[m]["held"])
r = results[best]
K, D = r["K"], r["D"]

# Are the photos good enough?
cells = set((int(x * 8 / W), int(y * 6 / H)) for x, y in all_uv)
tilted = sum(errors(best, K, D, i)[1] > 15 for i in keep)
problems = []
if r["held"] > 0.5:
    problems.append("left-out error %.2f px is over 0.5 (blurred photos or a bent board?)" % r["held"])
if len(cells) < 42:
    problems.append("only %d of 48 image cells covered: more photos at the edges" % len(cells))
if tilted < 8:
    problems.append("only %d photos tilted over 15 deg (want 8)" % tilted)
print("\nchosen: %s | %d photos, %d/48 cells, %d tilted" % (best, len(keep), len(cells), tilted))
print("RESULT: " + ("PASS" if not problems else "CHECK: " + "; ".join(problems)))

json.dump({
    "camera": "Spinel 5M WDR, 640x480 MJPEG, raw frames",
    "model": best.split("_")[0], "fitted_as": best, "width": W, "height": H,
    "K": K.tolist(), "dist": D.tolist(),
    "hfov_deg": round(float(r["hfov"]), 2), "vfov_deg": round(float(r["vfov"]), 2),
    "fit_rms_px": round(r["fit"], 4), "left_out_rms_px": round(r["held"], 4),
    "photos": len(keep), "pass": not problems,
    "folder": os.path.basename(os.path.normpath(folder)),
}, open(args.out, "w"), indent=2)
print("wrote", args.out)

# Check picture: raw frame next to the same frame with the lens removed
img = cv2.imread(args.frame)
if img is not None and (img.shape[1], img.shape[0]) == size:
    f = (W / 2) / np.tan(np.radians(94.0 / 2))
    P = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    if best == "standard":
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, P, size, cv2.CV_32FC1)
    else:
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), P, size, cv2.CV_32FC1)
    out = os.path.splitext(args.out)[0] + "_check.png"
    cv2.imwrite(out, np.hstack([img, cv2.remap(img, m1, m2, cv2.INTER_LINEAR)]))
    print("wrote", out, "(left raw, right undistorted: door and wall edges must be straight)")
