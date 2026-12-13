"""
First check of Isaac-CornLeafGrasp-v2: IK holds the arm still, gripper opens/closes, a small move tracks.

Timeline (30 Hz steps):
    0-3 s   hold the start EE pose, gripper open
    3-6 s   close gripper
    6-9 s   open gripper
    9-12 s  move EE 5 cm up (+z in arm base frame)
At 1 s it saves one wrist and one scene camera frame to C:/IsaacLab/outputs/corn_v2/.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\hold_test.py --enable_cameras
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hold test for Isaac-CornLeafGrasp-v2.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import os

import gymnasium as gym
import torch
from PIL import Image

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

OUT_DIR = "C:/IsaacLab/outputs/corn_v2"
os.makedirs(OUT_DIR, exist_ok=True)

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped

obs, _ = env.reset()
state = obs["policy"]                     # (1, 14): joints 6, gripper 1, EE xyz 3, EE quat 4
start_pose = state[:, 7:14].clone()       # EE pose in arm base frame at reset
print("[TEST] instruction:", raw_env.instructions[0])
print("[TEST] start EE pose (base frame):", start_pose.cpu().numpy().round(3))

# Where the wrist camera is and where it looks (world frame; camera forward is +X in the "world" convention)
from isaaclab.utils.math import quat_apply
cam_pos = raw_env.wrist_camera.data.pos_w[0]
cam_quat = raw_env.wrist_camera.data.quat_w_world[0]
cam_fwd = quat_apply(cam_quat, torch.tensor([1.0, 0.0, 0.0], device=cam_quat.device))
print("[TEST] wrist cam pos_w:", cam_pos.cpu().numpy().round(3), " forward:", cam_fwd.cpu().numpy().round(2))
print("[TEST] plant root pos_w:", raw_env.corn_plant.data.root_pos_w[0].cpu().numpy().round(3))
print("[TEST] EE pos_w:", raw_env.robot.data.body_pos_w[0, raw_env._ee_body_id].cpu().numpy().round(3))

step = 0
black_wrist = 0
black_scene = 0
while simulation_app.is_running() and step < 12 * 30:
    t = step / 30.0

    # Build the action: target pose + gripper
    target = start_pose.clone()
    gripper = 0.0
    if 3.0 <= t < 6.0:
        gripper = 1.0
    if t >= 9.0:
        target[:, 2] += 0.05
    action = torch.cat([target, torch.full((1, 1), gripper, device=target.device)], dim=-1)

    obs, _, _, _, _ = env.step(action)
    state = obs["policy"]

    # Save one frame from each camera at 1 s and 10 s (the renderer may need warm-up frames)
    wrist = raw_env.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    scene = raw_env.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    if step in (30, 300):
        Image.fromarray(wrist).save(f"{OUT_DIR}/wrist_{step}.png")
        Image.fromarray(scene).save(f"{OUT_DIR}/scene_{step}.png")
        print(f"[TEST] saved camera frames to {OUT_DIR} | wrist {wrist.shape} scene {scene.shape}")

    # Print tracking error and mean image brightness (0 = black) once per second
    # Count black frames (mean pixel below 5)
    black_wrist += int(wrist.mean() < 5.0)
    black_scene += int(scene.mean() < 5.0)
    if step % 30 == 0:
        print(f"[TEST] step {step} mean pixel: wrist {wrist.mean():.1f}  scene {scene.mean():.1f}")
        pos_err = torch.norm(state[0, 7:10] - target[0, :3]).item()
        print(f"[TEST] t={t:4.1f}s  gripper_cmd={gripper:.0f}  gripper_state={state[0, 6].item():.2f}  "
              f"EE pos error={pos_err * 100:.2f} cm")
    step += 1

print(f"[TEST] black frames out of {step}: wrist {black_wrist}  scene {black_scene}")
env.close()
simulation_app.close()
