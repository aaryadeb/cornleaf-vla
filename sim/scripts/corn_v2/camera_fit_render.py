"""
Renders for fitting the sim cameras to real reference frames (2026-12-21), arm at a start pose, plant at its nominal pose.

1. Scene camera at the env eye with a WIDE pinhole (140 deg, 1600x1200) aimed at --yaw/--pitch/--roll, with an
   instance-id segmentation image: camera_fit_scene.py (lerobot061) fits yaw/pitch/roll by reprojecting this one
   render (the eye is fixed, so a rotation needs no new render).
2. Optional --check yaw pitch roll: the normal 94 deg scene camera (512x384) at that aim, for the side by side.
3. Wrist camera (env default offset and tilt) with the gripper at its start opening and after closing.

    isaaclab.bat -p scripts/corn_v2/camera_fit_render.py --headless --start_joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--start_joints_deg", type=float, nargs=6, required=True)
parser.add_argument("--yaw", type=float, default=30.0, help="wide render aim, deg from forward toward the plant (+y)")
parser.add_argument("--pitch", type=float, default=16.0, help="deg up")
parser.add_argument("--roll", type=float, default=0.0, help="deg about the viewing axis")
parser.add_argument("--check", type=float, nargs=3, default=None, help="yaw pitch roll for a normal 94 deg render")
parser.add_argument("--out", default="C:/IsaacLab/outputs/corn_v2/camera_fit_2026-12-21/render.npz")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json
import math
import os

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg)

WIDE_W, WIDE_H, WIDE_FOV = 1600, 1200, 140.0


def aim_quat(yaw, pitch, roll):
    """World-convention camera quaternion (w, x, y, z): forward +x, up +z; yaw about z, then pitch up, then roll."""
    y, p, r = math.radians(yaw), math.radians(-pitch), math.radians(roll)   # -pitch: a positive y rotation tips +x down
    qz = (math.cos(y / 2), 0.0, 0.0, math.sin(y / 2))
    qy = (math.cos(p / 2), 0.0, math.sin(p / 2), 0.0)
    qx = (math.cos(r / 2), math.sin(r / 2), 0.0, 0.0)

    def mul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return (w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2)
    return mul(mul(qz, qy), qx)


env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
env_cfg.plant_pos_range_x = env_cfg.plant_pos_range_y = 0.0
env_cfg.plant_yaw_range = 0.0
for i, v in enumerate(args_cli.start_joints_deg):
    env_cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
if args_cli.check is None:
    # wide scene camera + segmentation (same focal length, bigger sensor, same pixel aspect)
    env_cfg.scene_camera.width, env_cfg.scene_camera.height = WIDE_W, WIDE_H
    ap = 2 * 3.6 * math.tan(math.radians(WIDE_FOV / 2))
    env_cfg.scene_camera.spawn.horizontal_aperture = ap
    env_cfg.scene_camera.spawn.vertical_aperture = ap * WIDE_H / WIDE_W
    env_cfg.scene_camera.data_types = ["rgb", "instance_id_segmentation_fast"]
    env_cfg.scene_camera.colorize_instance_id_segmentation = False
print("[FIT] wrist_cam_pos", env_cfg.wrist_cam_pos, "rot", env_cfg.wrist_camera.offset.rot, flush=True)

env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw = env.unwrapped
dev = raw.device
org = raw.scene.env_origins
out = {}

obs, _ = env.reset()
hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
if args_cli.check is not None:
    # the env's own aim (set_world_poses_from_view from the cfg eye/target), to verify aim_quat against it
    for _ in range(12):
        env.step(hold)
    out["scene_env_default"] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
eye = org + torch.tensor(env_cfg.scene_camera_eye, device=dev)
aim = args_cli.check if args_cli.check is not None else (args_cli.yaw, args_cli.pitch, args_cli.roll)
raw.scene_camera.set_world_poses(eye, torch.tensor([aim_quat(*aim)], device=dev), convention="world")
for _ in range(12):
    obs, _, _, _, _ = env.step(hold)
print("[FIT] joints (deg)", np.round(np.degrees(obs["policy"][0, 0:6].cpu().numpy()), 2), flush=True)
print("[FIT] scene camera pos", raw.scene_camera.data.pos_w[0].cpu().numpy() - org[0].cpu().numpy(),
      "quat_w_world", raw.scene_camera.data.quat_w_world[0].cpu().numpy(), "aim", aim, flush=True)
tag = "scene_wide" if args_cli.check is None else "scene_check"
out[tag] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
out["aim"] = np.array(aim)
if args_cli.check is None:
    out["seg"] = raw.scene_camera.data.output["instance_id_segmentation_fast"][0, :, :, 0].cpu().numpy()
    info = raw.scene_camera.data.info
    info = info[0] if isinstance(info, list) else info
    labels = info["instance_id_segmentation_fast"]["idToLabels"]
    out["seg_labels"] = np.array(json.dumps({str(k): str(v) for k, v in labels.items()}))
    out["wide_fov"] = np.array(WIDE_FOV)
out["wrist_open"] = raw.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
close = hold.clone()
close[0, 7] = 1.0
for _ in range(45):
    obs, _, _, _, _ = env.step(close)
print("[FIT] gripper after closing", round(float(obs["policy"][0, 6]), 3), flush=True)
out["wrist_closed"] = raw.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()

os.makedirs(os.path.dirname(args_cli.out), exist_ok=True)
np.savez_compressed(args_cli.out, **out)
print("[FIT] wrote", args_cli.out, flush=True)
env.close()
simulation_app.close()
