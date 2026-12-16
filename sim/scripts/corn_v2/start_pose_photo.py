"""
Close-up photos of the arm at a start pose (and the old start pose for comparison), plant at its nominal pose.
Renders with the scene camera moved to a few viewpoints; saves images.npz for start_pose_photo_sheet (lerobot061).

    isaaclab.bat -p scripts/corn_v2/start_pose_photo.py --headless --joints_deg -51.87 -87.99 -93.09 56.25 -85.71 5.02
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--joints_deg", type=float, nargs=6, required=True)
parser.add_argument("--out", default="C:/IsaacLab/outputs/corn_v2/start_pose_search/photos.npz")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg)

OLD_JOINTS_DEG = [-20.03, -134.99, -154.0, 20.0, -80.0, 20.0]
USD_LIMITS_DEG = (154.1256, 154.1256, 154.1256, 148.3961, 147.2501, 148.3961)
VIEWS = {"right_side": ((0.20, -1.00, 0.55), (0.12, 0.05, 0.50)),
         "front_right": ((0.80, -0.55, 0.80), (0.10, 0.05, 0.48)),
         "rear_left_high": ((-0.65, 0.55, 1.15), (0.15, 0.05, 0.45))}

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
env_cfg.plant_pos_range_x = env_cfg.plant_pos_range_y = 0.0
env_cfg.plant_yaw_range = 0.0
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw = env.unwrapped
dev = raw.device
robot = raw.robot
arm_ids = raw._arm_joint_ids
org = raw.scene.env_origins
images = {}

for name, joints, limits in (("old", OLD_JOINTS_DEG, USD_LIMITS_DEG), ("new", args_cli.joints_deg, REAL_ARM_LIMITS_DEG_MARGIN5)):
    lim = torch.deg2rad(torch.tensor(limits, device=dev))
    robot.write_joint_position_limit_to_sim(torch.stack([-lim, lim], dim=-1).unsqueeze(0), joint_ids=arm_ids,
                                            warn_limit_violation=False)
    robot.data.default_joint_pos[0, arm_ids] = torch.deg2rad(torch.tensor(joints, device=dev))
    obs, _ = env.reset()
    hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
    for _ in range(10):
        obs, _, _, _, _ = env.step(hold)
    print("[PHOTO] %s joints %s" % (name, np.round(np.degrees(obs["policy"][0, 0:6].cpu().numpy()), 1)), flush=True)
    images["wrist_" + name] = raw.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    images["scene_" + name] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    for view, (eye, target) in VIEWS.items():
        raw.scene_camera.set_world_poses_from_view(org + torch.tensor(eye, device=dev), org + torch.tensor(target, device=dev))
        for _ in range(4):
            env.step(hold)
        images["%s_%s" % (view, name)] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    raw.scene_camera.set_world_poses_from_view(org + torch.tensor(env_cfg.scene_camera_eye, device=dev),
                                               org + torch.tensor(env_cfg.scene_camera_target, device=dev))

np.savez_compressed(args_cli.out, **images)
print("[PHOTO] wrote", args_cli.out, flush=True)
env.close()
simulation_app.close()
