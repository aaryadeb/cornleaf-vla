"""Sheets from real_cameras_check.py: fitted sim views next to the real photos (with edge outlines), and the random looks."""
import cv2
import numpy as np
O = "C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-29/"
R = "C:/Claude Code/robot/reference_frames/"
d = np.load(O + "check.npz")
sim = lambda k: d[k][..., ::-1].copy()
real = {k: cv2.resize(cv2.imread(R + f), (512, 384), interpolation=cv2.INTER_AREA) for k, f in
        (("scene", "real_spinel_start39_2026-12-29_secured.png"), ("open", "real_wrist_start39_2026-12-21_wedge12.png"),
         ("closed", "real_wrist_start39_2026-12-21_wedge12_closed.png"))}


def tag(im, t):
    cv2.putText(im, t, (6, 20), 0, 0.55, (0, 0, 0), 3); cv2.putText(im, t, (6, 20), 0, 0.55, (0, 255, 255), 1)
    return im


rows = []
for k, s in (("scene", "neutral_scene"), ("open", "neutral_wrist"), ("closed", "closed_wrist")):
    a, b = real[k], sim(s)
    e = cv2.Canny(cv2.GaussianBlur(b, (3, 3), 0), 60, 140)
    o = a.copy(); o[e > 0] = (0, 0, 255)
    rows.append(np.hstack([tag(a, "real " + k), tag(b, "sim " + k), tag(o, "real + sim edges")]))
cv2.imwrite(O + "check_fit.png", np.vstack(rows))
names = ["neutral", "wristjit", "scenejit", "hue_minus", "hue_plus", "leaf_one", "sunlow", "arm_dark", "sun16", "amb0.5", "amb1.5", "amb3.0"] + ["rand%d" % i for i in range(12)]
cells = [np.vstack([tag(cv2.resize(sim(n + "_scene"), (320, 240)), n), cv2.resize(sim(n + "_wrist"), (320, 240))]) for n in names]
cv2.imwrite(O + "check_looks.png", np.vstack([np.hstack(cells[i:i + 6]) for i in range(0, 24, 6)]))


def hue(im):                                     # leaf pixels: clearly green-ish and saturated
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(int); m = (h[..., 1] > 70) & (h[..., 2] > 25) & (h[..., 0] > 20) & (h[..., 0] < 60)
    return (np.percentile(h[..., 0][m] * 2, (5, 50, 95)).round(), int(np.median(h[..., 2][m]))) if m.sum() > 500 else None


for n in names:
    print(n, "scene hue 5/50/95, value:", hue(sim(n + "_scene")), "| wrist:", hue(sim(n + "_wrist")))
print("real 12-21 plant:", hue(cv2.imread(R + "real_spinel_start39_2026-12-21_newmount.png")))
