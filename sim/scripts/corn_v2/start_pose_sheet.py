"""
Contact sheet for start_pose_search.py (run with the lerobot061 python): one row per rendered start pose (old pose
first): label, wrist camera, scene camera, two third-person photos of the arm.

    python scripts/corn_v2/start_pose_sheet.py [--ids 12 40]   (default: all rendered poses)
"""

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

parser = argparse.ArgumentParser()
parser.add_argument("--dir", default="C:/IsaacLab/outputs/corn_v2/start_pose_search")
parser.add_argument("--ids", type=int, nargs="*", default=None)
parser.add_argument("--out", default="sheet.png")
args = parser.parse_args()

res = json.load(open(os.path.join(args.dir, "results.json")))
by_id = {r["id"]: r for r in res["results"]}
imgs = np.load(os.path.join(args.dir, "images.npz"))
ids = args.ids if args.ids else res["rendered"]

TW, TH, LW = 320, 240, 300
cols = ["wrist", "scene", "front_right", "rear_right"]
rows = ["old"] + [str(i) for i in ids]
sheet = Image.new("RGB", (LW + TW * len(cols), 30 + TH * len(rows)), "white")
d = ImageDraw.Draw(sheet)
f = ImageFont.truetype("arial.ttf", 15)
for c, name in enumerate(["wrist camera", "scene camera", "arm, front right", "arm, rear right"]):
    d.text((LW + c * TW + TW // 2, 15), name, fill="black", font=f, anchor="mm")
for r, key in enumerate(rows):
    y = 30 + r * TH
    if key == "old":
        text = "OLD start pose (training data)\nJ3 -154 = past the real\nlimit 149.5"
    else:
        p = by_id[int(key)]
        j = " ".join("%.0f" % v for v in p["joints_deg"])
        text = ("#%s  EE %s\naim %s\njoints (deg):\n%s\nmin margin %.0f deg (J%d)\nplant hits arm %s"
                % (key, p["ee_pos"], "level" if p["look_z"] is None else "z %.2f" % p["look_z"], j,
                   p["min_margin_deg"], p["tight_joint"], p.get("plant_hits", "?")))
    d.text((8, y + 10), text, fill="black", font=f)
    for c, col in enumerate(cols):
        k = "%s_%s" % (col, key)
        if k in imgs:
            sheet.paste(Image.fromarray(imgs[k]).resize((TW, TH)), (LW + c * TW, y))
    d.line([(0, y), (sheet.width, y)], fill="grey")
out = os.path.join(args.dir, args.out)
sheet.save(out)
print("wrote", out)
