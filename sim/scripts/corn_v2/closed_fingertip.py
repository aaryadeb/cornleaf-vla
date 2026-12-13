"""
Where are the fingertips when the gripper is closed? Prints the furthest point of the distal finger meshes along
the gripper axis (EE z), in the end-effector frame.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\closed_fingertip.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Closed fingertip position.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import gymnasium as gym
import torch
from pxr import Usd, UsdGeom

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import quat_apply, subtract_frame_transforms
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
obs, _ = env.reset()

# Hold the pose and close the gripper for 2 s
action = torch.cat([obs["policy"][:, 7:14], torch.ones(1, 1, device=raw_env.device)], dim=-1)
for _ in range(60):
    obs, _, _, _, _ = env.step(action)
print(f"[TIP] gripper state {obs['policy'][0, 6].item():.2f} (1 = closed)")

stage = raw_env.sim.stage
bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
data = raw_env.robot.data
ee_id = raw_env._ee_body_id

for side in ["left", "right"]:
    name = f"kinova_arm_{side}_finger_dist_link"
    body_id = raw_env.robot.find_bodies(name)[0][0]
    # Mesh box in the link's own frame (does not depend on the joint angle)
    rng = bbox.ComputeUntransformedBound(stage.GetPrimAtPath(f"/World/envs/env_0/Robot/pagbot/{name}")).ComputeAlignedRange()
    lo, hi = rng.GetMin(), rng.GetMax()
    corners = torch.tensor([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])],
                           device=raw_env.device)
    # Corners -> world (closed pose) -> EE frame
    pos_w = data.body_pos_w[0, body_id].repeat(8, 1)
    quat_w = data.body_quat_w[0, body_id].repeat(8, 1)
    corners_w = pos_w + quat_apply(quat_w, corners)
    corners_ee, _ = subtract_frame_transforms(
        data.body_pos_w[0, ee_id].repeat(8, 1), data.body_quat_w[0, ee_id].repeat(8, 1), corners_w
    )
    print(f"[TIP] {side} distal finger, closed: furthest EE z = {corners_ee[:, 2].max().item():.4f} m")

env.close()
simulation_app.close()
