"""
Turn recorded episodes (.npz) into MP4s for manual review: wrist | scene side by side (2x size), with the
instruction, target leaf, time and gripper command written on top. Writes <folder>/videos/episode_XXXX.mp4.

Usage (any Python with numpy, Pillow and PyAV, e.g. the lerobot061 env):
    C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe scripts/corn_v2/review_videos.py C:/IsaacLab/outputs/corn_v2/scripted_demos_review
    (add episode numbers after the folder to convert only those)
"""

import glob
import os
import sys

import av
import numpy as np
from PIL import Image, ImageDraw

folder = sys.argv[1]
out_dir = os.path.join(folder, "videos")
os.makedirs(out_dir, exist_ok=True)

# Optional: only these episode numbers (e.g. ... folder 0 5 11)
only = {int(a) for a in sys.argv[2:]}
for path in sorted(glob.glob(os.path.join(folder, "episode_*.npz"))):
    if only and int(os.path.basename(path)[8:12]) not in only:
        continue
    ep = np.load(path)
    wrist, scene, action = ep["wrist"], ep["scene"], ep["action"]
    fps = int(ep["fps"])
    title = f"{os.path.basename(path)[:-4]} | {ep['instruction']} | target {ep['target_leaf']}"
    name = os.path.join(out_dir, os.path.basename(path)[:-4] + ".mp4")

    container = av.open(name, mode="w")
    stream = container.add_stream("h264", rate=fps)
    stream.width, stream.height = 1024, 512 + 40          # two 512x512 views + a 40 px caption bar
    stream.pix_fmt = "yuv420p"
    for t in range(len(wrist)):
        frame = Image.new("RGB", (1024, 552), (0, 0, 0))
        frame.paste(Image.fromarray(wrist[t]).resize((512, 512), Image.NEAREST), (0, 40))
        frame.paste(Image.fromarray(scene[t]).resize((512, 512), Image.NEAREST), (512, 40))
        draw = ImageDraw.Draw(frame)
        gripper = "CLOSE" if action[t, 7] > 0.5 else "half open"
        draw.text((8, 4), title, fill=(255, 255, 255))
        draw.text((8, 22), f"t {t / fps:4.1f} s   gripper cmd: {gripper}   (left: wrist cam, right: scene cam)", fill=(255, 255, 0))
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    print(f"[REVIEW] {name}  ({len(wrist)} frames, {ep['instruction']}, {ep['target_leaf']})")
