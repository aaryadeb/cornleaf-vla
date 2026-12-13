"""
Print the finger joints (limits, drive gains) and their positions with the gripper open and closed.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\finger_joints.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Finger joint check.")
parser.add_argument("--usd", type=str, default="", help="Robot USD to use instead of the cfg's (comparison runs).")
parser.add_argument("--both_actuated", action="store_true", help="Drive both finger base joints (pre-coupling setup).")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
if args_cli.usd:
    env_cfg.robot.spawn.usd_path = args_cli.usd
if args_cli.both_actuated:
    env_cfg.robot.actuators["kinova_fingers"].joint_names_expr = [
        "kinova_arm_left_finger_bottom_joint", "kinova_arm_right_finger_bottom_joint"]
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
robot = raw_env.robot
obs, _ = env.reset()

finger_ids, finger_names = robot.find_joints(".*finger.*")
limits = robot.data.joint_pos_limits[0, finger_ids]
stiff = robot.data.joint_stiffness[0, finger_ids]
damp = robot.data.joint_damping[0, finger_ids]
for i, name in enumerate(finger_names):
    print(f"[FINGER] {name}: limits [{limits[i, 0]:.3f}, {limits[i, 1]:.3f}]  stiffness {stiff[i]:.1f}  damping {damp[i]:.1f}")

for label, g in [("start (half open)", 0.5), ("open", 0.0), ("closed", 1.0), ("half open", 0.5)]:
    action = torch.cat([obs["policy"][:, 7:14], torch.full((1, 1), g, device=raw_env.device)], dim=-1)
    for _ in range(60):
        obs, _, _, _, _ = env.step(action)
    q = robot.data.joint_pos[0, finger_ids].cpu().numpy().round(3)
    print(f"[FINGER] {label}: " + "  ".join(f"{n.replace('kinova_arm_', '')}={v}" for n, v in zip(finger_names, q)))

env.close()
simulation_app.close()
