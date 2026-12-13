"""
Check the plant randomization: 8 resets, each holds the start pose for 1 s.
Prints the plant pose and how far the EE drifted (a leaf spawning into the arm would push it),
and saves one scene image per reset plus a 4x2 grid to C:/IsaacLab/outputs/corn_v2/dr_*.png.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\dr_check.py --enable_cameras --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Plant randomization check.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import math

import gymnasium as gym
import numpy as np
import torch
from PIL import Image

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

OUT_DIR = "C:/IsaacLab/outputs/corn_v2"

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped

images = []
for k in range(8):
    obs, _ = env.reset()
    start = obs["policy"][0, 7:10].clone()
    action = torch.cat([obs["policy"][:, 7:14], torch.zeros(1, 1, device=raw_env.device)], dim=-1)
    for _ in range(30):
        obs, _, _, _, _ = env.step(action)
    drift = torch.norm(obs["policy"][0, 7:10] - start).item()

    pos = (raw_env.corn_plant.data.root_pos_w[0] - raw_env.scene.env_origins[0]).cpu().numpy()
    q = raw_env.corn_plant.data.root_quat_w[0].cpu().numpy()
    yaw = math.degrees(2 * math.atan2(q[3], q[0]))
    print(f"[DR] reset {k}: plant x {pos[0]:.3f} y {pos[1]:.3f} yaw {yaw:+6.1f} deg | EE drift {drift * 100:.2f} cm")

    img = raw_env.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    images.append(img)

grid = np.concatenate([np.concatenate(images[0:4], axis=1), np.concatenate(images[4:8], axis=1)], axis=0)
Image.fromarray(grid).save(f"{OUT_DIR}/dr_grid.png")
print("[DR] saved dr_grid.png")

env.close()
simulation_app.close()
