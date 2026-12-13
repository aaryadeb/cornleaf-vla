"""
Render close-ups of the gripper + D435 box (to compare with photos of the real mount) and one wrist camera frame.
Moves the scene camera next to the gripper; saves to C:/IsaacLab/outputs/corn_v2/closeup_*.png.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\wrist_closeup.py --enable_cameras --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Gripper close-up renders.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import gymnasium as gym
import torch
from PIL import Image

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import quat_apply
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

OUT_DIR = "C:/IsaacLab/outputs/corn_v2"

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
obs, _ = env.reset()
hold = torch.cat([obs["policy"][:, 7:14], torch.zeros(1, 1, device=raw_env.device)], dim=-1)   # hold pose, gripper open

ee_id = raw_env._ee_body_id
ee_pos = raw_env.robot.data.body_pos_w[0, ee_id]
ee_quat = raw_env.robot.data.body_quat_w[0, ee_id]


def ee_axis(v):
    # EE-frame direction -> world direction
    return quat_apply(ee_quat, torch.tensor(v, device=raw_env.device))


# Look point: middle of the gripper (5 cm along the gripper axis); views from the front (like photo 2) and the side
look = ee_pos + 0.05 * ee_axis([0.0, 0.0, 1.0])
views = {
    "front": look + 0.35 * ee_axis([0.0, 0.0, 1.0]) + 0.05 * ee_axis([1.0, 0.0, 0.0]),
    "side": look + 0.35 * ee_axis([0.0, 1.0, 0.0]) + 0.08 * ee_axis([1.0, 0.0, 0.0]),
}

for name, eye in views.items():
    raw_env.scene_camera.set_world_poses_from_view(eye.unsqueeze(0), look.unsqueeze(0))
    for _ in range(10):                      # a few frames so the renderer settles
        obs, _, _, _, _ = env.step(hold)
    img = raw_env.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    Image.fromarray(img).save(f"{OUT_DIR}/closeup_{name}.png")
    print(f"[CLOSEUP] saved closeup_{name}.png")

wrist = raw_env.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
Image.fromarray(wrist).save(f"{OUT_DIR}/closeup_wrist_view.png")
print("[CLOSEUP] saved closeup_wrist_view.png")

env.close()
simulation_app.close()
