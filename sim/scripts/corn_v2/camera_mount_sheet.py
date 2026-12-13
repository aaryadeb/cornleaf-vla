"""
Contact sheet + ranking for camera_mount_study.py output. Run with the lerobot061 python:
    python camera_mount_sheet.py <study_dir> [candidate indices to show, default = the top 8 by score]
Writes <study_dir>/sheet.png (rows = candidates, columns = start / grasp frames of the stored episodes, 94 deg view,
60 deg crop outlined) and prints the ranking.
"""
import json
import math
import sys

import numpy as np
from PIL import Image, ImageDraw

study = sys.argv[1]
m = json.load(open(study + "/metrics.json"))
t = np.load(study + "/thumbs.npz")
thumbs, info = t["thumbs"], t["info"]          # (frames, candidates, 120, 160, 3)
n = len(m["candidates"])
clear = np.array(m["clearance_m"])


def score(fov):
    r = m[fov]
    return (np.array(r["leaf_start"]) + np.array(r["leaf_grasp"]) + np.array(r["grip_approach"])) / 3


rank = {}
for fov in ("94deg",):
    s = score(fov)
    s_ok = np.where(clear >= 0.10, s, -1)       # needs 10 cm between the camera and the arm's centre line
    rank[fov] = np.argsort(-s_ok)
    print(f"== {fov} lens: top 10 (clearance >= 10 cm)")
    for i in rank[fov][:10]:
        c = m["candidates"][i]
        r = m[fov]
        print(f"  #{i:2d} x {c['x']:+.2f} y {c['y']:.2f} z {c['z']:.3f} aim_z {c['aim_z']:.2f} | score {s[i]:.2f} | leaf start "
              f"{r['leaf_start'][i]:.2f} grasp {r['leaf_grasp'][i]:.2f} | gripper in view {r['grip_approach'][i]:.2f} | clearance {clear[i]:.2f} m")

show = [int(a) for a in sys.argv[2:]] or list(rank["94deg"][:8])
crop = math.tan(math.radians(30)) / math.tan(math.radians(47))      # 60 deg crop of the 94 deg image
rows = []
for i in show:
    tiles = []
    for f in range(len(thumbs)):
        im = Image.fromarray(thumbs[f, i])
        d = ImageDraw.Draw(im)
        w, h = im.size
        d.rectangle([w / 2 * (1 - crop), h / 2 * (1 - crop), w / 2 * (1 + crop), h / 2 * (1 + crop)], outline=(255, 0, 255))
        tiles.append(np.array(im))
    row = Image.fromarray(np.concatenate(tiles, axis=1))
    c = m["candidates"][i]
    ImageDraw.Draw(row).text((3, 3), f"#{i} x{c['x']:+.2f} y{c['y']:.2f} h{c['z'] - m['plate_z']:.2f} aim{c['aim_z']:.2f}", fill=(255, 0, 0))
    rows.append(np.array(row))
Image.fromarray(np.concatenate(rows, axis=0)).save(study + "/sheet.png")
print("columns:", list(info))
