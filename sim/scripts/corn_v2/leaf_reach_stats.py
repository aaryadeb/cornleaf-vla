"""
Which leaves pass the env's reachability filter (distance from arm base, min height) over random plant poses,
and how often each one would be the lowest / highest reachable leaf.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\leaf_reach_stats.py --enable_cameras --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Leaf reachability stats.")
parser.add_argument("--samples", type=int, default=2000)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, quat_from_euler_xyz
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

cfg = CornLeafGraspV2EnvCfg()
cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=cfg)
raw = env.unwrapped
env.reset()
dev = raw.device

# Same plant pose sampling and reachability test as the env's _reset_idx, done in bulk without stepping
n = args_cli.samples
L = len(raw.LEAF_NAMES)
pos = torch.zeros(n, 3, device=dev)
pos[:, 0] = cfg.plant_nominal_xy[0] + (torch.rand(n, device=dev) * 2 - 1) * cfg.plant_pos_range_x
pos[:, 1] = cfg.plant_nominal_xy[1] + (torch.rand(n, device=dev) * 2 - 1) * cfg.plant_pos_range_y
yaw = (torch.rand(n, device=dev) * 2 - 1) * cfg.plant_yaw_range
z = torch.zeros(n, device=dev)
quat = quat_from_euler_xyz(z, z, yaw)
mids = pos.unsqueeze(1) + quat_apply(quat.unsqueeze(1).expand(n, L, 4).reshape(-1, 4),
                                     raw._leaf_mid_local.repeat(n, 1)).reshape(n, L, 3)
base_pos, _ = raw._arm_base_pose_w()
base = base_pos[0] - raw.scene.env_origins[0]
dist = torch.norm(mids - base, dim=-1)
height = mids[..., 2]
reach = (dist <= cfg.target_reach_max) & (height >= cfg.target_min_height)
big = torch.full_like(height, 1e9)
lowest = torch.where(reach, height, big).argmin(1)
highest = torch.where(reach, height, -big).argmax(1)
anyr = reach.any(1)

print(f"\narm base (env frame) {base.tolist()}, reach max {cfg.target_reach_max} m, min height {cfg.target_min_height} m")
print(f"{'leaf':10s} {'mid z':>6s} {'dist min-max':>13s} {'reachable':>9s} {'lowest':>7s} {'highest':>8s}")
for i, name in enumerate(raw.LEAF_NAMES):
    print(f"{name:10s} {height[0, i].item():6.2f} {dist[:, i].min().item():6.2f}-{dist[:, i].max().item():4.2f} "
          f"{reach[:, i].float().mean().item() * 100:8.0f}% {((lowest == i) & anyr).float().mean().item() * 100:6.0f}% "
          f"{((highest == i) & anyr).float().mean().item() * 100:7.0f}%")
print(f"no reachable leaf: {(~anyr).float().mean().item() * 100:.0f}% | reachable leaves per pose: mean "
      f"{reach.sum(1).float().mean().item():.1f}")
env.close()
simulation_app.close()
