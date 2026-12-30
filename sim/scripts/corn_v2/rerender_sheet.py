"""
Contact sheet of re-rendered episodes: scene and wrist picture at the start and when the gripper closes, real photos on top.
    <lerobot061 python> rerender_sheet.py <out.png> <folder or npz> ...     (--every N: take every Nth episode)
"""
import argparse
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("src", nargs="+")
p.add_argument("--every", type=int, default=1)
args = p.parse_args()
R = "C:/Claude Code/robot/reference_frames/"
files = [f for s in args.src for f in (sorted(glob.glob(os.path.join(s, "**", "episode_*.npz"), recursive=True)) if os.path.isdir(s) else [s])][::args.every]
S = (256, 192)


def tag(im, t):
    im = im.copy()
    cv2.putText(im, t, (4, 14), 0, 0.4, (0, 0, 0), 3)
    cv2.putText(im, t, (4, 14), 0, 0.4, (0, 255, 255), 1)
    return im


def hue(im):
    h = cv2.cvtColor(im, cv2.COLOR_BGR2HSV).astype(int)
    m = (h[..., 1] > 70) & (h[..., 2] > 25) & (h[..., 0] > 15) & (h[..., 0] < 75)
    return np.percentile(h[..., 0][m] * 2, (5, 50, 95)).round().astype(int).tolist() if m.sum() > 1500 else None


def cell(f):
    d = np.load(f)
    close = int(np.argmax(d["action"][:, 7] > 0.5)) + 15
    w, s = d["wrist"][..., ::-1], d["scene"][..., ::-1]
    name = "%s/%s" % (os.path.basename(os.path.dirname(f))[:8], os.path.basename(f)[8:12])
    pics = [s[0], s[close], w[0], w[close]]
    look = json.loads(str(d["look"])) if "look" in d.files else {}
    print("%s %s %s | %d frames | mean scene %.0f (min frame %.0f) wrist %.0f (min frame %.0f) | leaf hue scene %s wrist %s | ambient %.2f sun %.2f ground %s" % (
        name, d["target_leaf"], str(d["instruction"])[:18], len(w), s.mean(), s.mean((1, 2, 3)).min(), w.mean(), w.mean((1, 2, 3)).min(),
        hue(s[0]), hue(w[0]), look.get("ambient", 0), look.get("sun_gain", 0), look.get("ground")), flush=True)
    pics = [cv2.resize(np.ascontiguousarray(q), S, interpolation=cv2.INTER_AREA) for q in pics]
    return np.vstack([tag(pics[0], name + " start"), tag(pics[1], "closing"), pics[2], pics[3]])


real = [cv2.resize(cv2.imread(R + f), S, interpolation=cv2.INTER_AREA) for f in ("real_spinel_start39_2026-12-21_newmount.png",
        "real_spinel_start39_2026-12-29_secured.png", "real_wrist_start39_2026-12-21_wedge12.png", "real_wrist_start39_2026-12-21_wedge12_closed.png")]
with ThreadPoolExecutor(5) as ex:
    cells = [np.vstack([tag(real[0], "REAL 12-21"), tag(real[1], "REAL 12-29"), real[2], real[3]])] + list(ex.map(cell, files))
n = 6
while len(cells) % n:
    cells.append(np.zeros_like(cells[0]))
cv2.imwrite(args.out, np.vstack([np.hstack(cells[i:i + n]) for i in range(0, len(cells), n)]))
