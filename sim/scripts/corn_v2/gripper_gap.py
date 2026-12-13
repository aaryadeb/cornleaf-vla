"""
Gap between the fingertips at several gripper commands (0 = fully open, 1 = closed). For each command: hold the arm,
set the gripper, wait 1.5 s, then measure the distal finger meshes in the EE frame: the opening between the
fingertips across the closing direction (EE y) and how far ahead they reach (EE z).

Usage:
    .\isaaclab.bat -p scripts\corn_v2\gripper_gap.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Gripper fingertip gap.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch
from pxr import Usd, UsdGeom

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, subtract_frame_transforms
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw = env.unwrapped
obs, _ = env.reset()
pose = obs["policy"][:, 7:14].clone()

stage = raw.sim.stage
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
data = raw.robot.data


def tip_box(side):
    """Mesh corners of the distal finger link, in the EE frame (8, 3)."""
    name = f"kinova_arm_{side}_finger_dist_link"
    body = raw.robot.find_bodies(name)[0][0]
    r = bbox.ComputeUntransformedBound(stage.GetPrimAtPath(f"/World/envs/env_0/Robot/pagbot/{name}")).ComputeAlignedRange()
    lo, hi = r.GetMin(), r.GetMax()
    c = torch.tensor([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], device=raw.device)
    c_w = data.body_pos_w[0, body].repeat(8, 1) + quat_apply(data.body_quat_w[0, body].repeat(8, 1), c)
    c_ee, _ = subtract_frame_transforms(data.body_pos_w[0, raw._ee_body_id].repeat(8, 1),
                                        data.body_quat_w[0, raw._ee_body_id].repeat(8, 1), c_w)
    return c_ee


for cmd in (0.0, 0.25, 0.5, 1.0):
    action = torch.cat([pose, torch.tensor([[cmd]], device=raw.device)], dim=-1)
    for _ in range(45):
        obs, _, _, _, _ = env.step(action)
    left, right = tip_box("left"), tip_box("right")
    # The fingers close along EE y: the gap is between the inner faces of the two tip boxes
    if left[:, 1].mean() < right[:, 1].mean():
        gap = right[:, 1].min() - left[:, 1].max()
    else:
        gap = left[:, 1].min() - right[:, 1].max()
    outer = max(left[:, 1].abs().max().item(), right[:, 1].abs().max().item())
    print(f"[GAP] cmd {cmd:.2f} ({100 * (1 - cmd):3.0f}% open) | closure state {obs['policy'][0, 6].item():.2f} | "
          f"tip gap {gap.item() * 100:5.1f} cm | outer width {2 * outer * 100:5.1f} cm | "
          f"tips reach EE z {max(left[:, 2].max().item(), right[:, 2].max().item()):.3f} m")

env.close()
simulation_app.close()
