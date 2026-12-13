"""
Inspect a recorded teleop episode (.npz): shapes, gripper timeline, how well the EE followed the actions,
and a contact sheet of wrist + scene frames.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\inspect_episode.py C:/IsaacLab/outputs/corn_v2/teleop_demos/episode_0000.npz
"""

import sys

import numpy as np
from PIL import Image

path = sys.argv[1]
ep = np.load(path)
for key in ep.files:
    v = ep[key]
    print(f"[EP] {key:14s} {str(v.shape):20s} {v.dtype}" + (f"  = {v}" if v.ndim == 0 or v.size <= 3 else ""))

T = len(ep["action"])
state, action = ep["state"], ep["action"]
print(f"[EP] {T} frames = {T / int(ep['fps']):.1f} s")

# Gripper: command vs measured, sampled every 0.5 s
print("[EP] t(s)  grip_cmd  grip_state  EE(base) xyz")
for t in range(0, T, 15):
    p = state[t, 7:10]
    print(f"[EP] {t / 30:4.1f}  {action[t, 7]:.0f}         {state[t, 6]:5.2f}       ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})")

# Tracking: action at t vs EE position at t+1 (what the robot reached one step later)
err = np.linalg.norm(action[:-1, 0:3] - state[1:, 7:10], axis=1)
print(f"[EP] EE vs action (one step later): mean {err.mean() * 100:.2f} cm, max {err.max() * 100:.2f} cm")
print(f"[EP] path length {np.linalg.norm(np.diff(state[:, 7:10], axis=0), axis=1).sum() * 100:.1f} cm")
print(f"[EP] image mean: wrist {ep['wrist'].mean():.1f}  scene {ep['scene'].mean():.1f}")

# Contact sheet: 6 evenly spaced frames, wrist on top, scene below
idx = np.linspace(0, T - 1, 6).astype(int)
sheet = np.concatenate([np.concatenate([ep["wrist"][i] for i in idx], axis=1),
                        np.concatenate([ep["scene"][i] for i in idx], axis=1)], axis=0)
out = path.replace(".npz", "_sheet.png")
Image.fromarray(sheet).save(out)
print(f"[EP] contact sheet: {out}")
