"""
Give sim renders the real cameras' lenses: a wide pinhole render goes in, a 512x384 picture as the real camera (after
the 640x480 -> 512x384 resize) comes out. numpy + cv2 only, no Isaac.

    from lens_warp import SCENE, WRIST, warp
    scene = warp(SCENE, wide_scene_rgb)      # wide_scene_rgb: SCENE["wide_h"] x SCENE["wide_w"] x 3
    wrist = warp(WRIST, wide_wrist_rgb)

Spawn each sim camera as a centred pinhole with the wide size and, for any focal_length F:
    width=wide_w, height=wide_h, horizontal_aperture = F * wide_w / wide_f, vertical_aperture = F * wide_h / wide_f

SCENE = Spinel, measured lens (robot/spinel_calib.json, fisheye). WRIST = D435 colour: no distortion, but its optical
centre is off the picture centre; the picture is turned 180 deg on the robot, so here the centre is right of / above
the middle. robot/tools/fit_wrist_cam.py used the same centre when it fitted wrist_cam_pos: keep that position.

Self-test (any PC): python sim/scripts/corn_v2/lens_warp.py
"""
import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_W, OUT_H = 512, 384


def find_calib():
    """robot/spinel_calib.json, next to the repo's sim/ folder or in the Windows checkout."""
    for path in (os.path.join(HERE, "..", "..", "..", "robot", "spinel_calib.json"), "C:/Claude Code/robot/spinel_calib.json"):
        if os.path.exists(path):
            return path
    raise FileNotFoundError("robot/spinel_calib.json")


def make(rays, wide_f):
    """rays: x/z and y/z (right, down) seen by each output pixel. Returns the wide render size and the cv2.remap maps."""
    # even sizes, just wide enough for the outermost ray plus 2 pixels
    wide_w = 2 * int(np.ceil(np.abs(rays[..., 0]).max() * wide_f + 2))
    wide_h = 2 * int(np.ceil(np.abs(rays[..., 1]).max() * wide_f + 2))
    map_x = (rays[..., 0] * wide_f + wide_w / 2 - 0.5).astype(np.float32)
    map_y = (rays[..., 1] * wide_f + wide_h / 2 - 0.5).astype(np.float32)
    return {"wide_w": wide_w, "wide_h": wide_h, "wide_f": wide_f, "map_x": map_x, "map_y": map_y}


def warp(cam, wide):
    assert wide.shape[:2] == (cam["wide_h"], cam["wide_w"]), (wide.shape, cam["wide_h"], cam["wide_w"])
    return cv2.remap(np.ascontiguousarray(wide), cam["map_x"], cam["map_y"], cv2.INTER_LINEAR)


# Centre of every 512x384 output pixel, in the real 640x480 picture (OpenCV: pixel centres at whole numbers)
u, v = np.meshgrid((np.arange(OUT_W) + 0.5) * 640 / OUT_W - 0.5, (np.arange(OUT_H) + 0.5) * 480 / OUT_H - 0.5)

lens = json.load(open(find_calib()))
assert lens["model"] == "fisheye" and (lens["width"], lens["height"]) == (640, 480)
K, D = np.array(lens["K"]), np.array(lens["dist"])
scene_rays = cv2.fisheye.undistortPoints(np.stack([u, v], -1).reshape(-1, 1, 2), K, D).reshape(OUT_H, OUT_W, 2)
SCENE = make(scene_rays, 360.0)          # 360 px = the real lens's detail at its centre (448 px at 640 wide)

FX, FY, CX, CY = 603.50, 603.05, 639 - 309.94, 479 - 249.02      # D435 colour 640x480, picture turned 180 deg
WRIST = make(np.stack([(u - CX) / FX, (v - CY) / FY], -1), 483.0)


def self_test():
    """Points in space -> wide pinhole picture -> warp, against the real lens model of the same points."""
    rng = np.random.default_rng(0)
    for name, cam in (("scene", SCENE), ("wrist", WRIST)):
        worst = 0.0
        for _ in range(300):
            i, j = rng.integers(8, OUT_H - 8), rng.integers(8, OUT_W - 8)
            x = (cam["map_x"][i, j] - cam["wide_w"] / 2 + 0.5) / cam["wide_f"]
            y = (cam["map_y"][i, j] - cam["wide_h"] / 2 + 0.5) / cam["wide_f"]
            if name == "scene":
                uv = cv2.fisheye.projectPoints(np.array([[[x, y, 1.0]]]), np.zeros(3), np.zeros(3), K, D)[0].reshape(2)
            else:
                uv = np.array([FX * x + CX, FY * y + CY])
            want = (uv + 0.5) * OUT_W / 640 - 0.5
            wide = np.zeros((cam["wide_h"], cam["wide_w"], 3), np.float32)       # a soft dot at that direction
            px, py = cam["map_x"][i, j], cam["map_y"][i, j]
            x0, y0 = int(px) - 15, int(py) - 15
            gx, gy = np.meshgrid(np.arange(x0, x0 + 31), np.arange(y0, y0 + 31))
            ok = (gx >= 0) & (gy >= 0) & (gx < cam["wide_w"]) & (gy < cam["wide_h"])
            if not ok.all():
                continue
            wide[gy, gx] = np.exp(-((gx - px) ** 2 + (gy - py) ** 2) / (2 * 3.0 ** 2))[..., None]
            out = warp(cam, wide)[..., 0]
            peak = np.unravel_index(np.argmax(out), out.shape)
            worst = max(worst, np.hypot(peak[1] - want[0], peak[0] - want[1]))
        fov = [np.degrees(2 * np.arctan(cam[k] / 2 / cam["wide_f"])) for k in ("wide_w", "wide_h")]
        print("%s: render %d x %d, f %.0f px (%.1f x %.1f deg) | worst error %.2f px"
              % (name, cam["wide_w"], cam["wide_h"], cam["wide_f"], fov[0], fov[1], worst))
        assert worst < 1.0


if __name__ == "__main__":
    self_test()
