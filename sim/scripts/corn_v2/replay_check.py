"""
Contract test, replay half: replay the actions read back from the LeRobot dataset open-loop in the sim and check
the EE path matches the recorded one (target: within ~1 cm). Input: replay_check.npz written by to_lerobot.py.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\replay_check.py --replay C:/IsaacLab/outputs/corn_v2/lerobot/cornleaf_v2_contract/replay_check.npz --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Open-loop replay check.")
parser.add_argument("--replay", required=True)
parser.add_argument("--max_episodes", type=int, default=0, help="replay only the first N episodes (0 = all)")
parser.add_argument("--start_joints_deg", type=float, nargs=6, default=None,
                    help="arm start pose (6 joint angles, deg) the demos were recorded from, if not the env cfg default")
parser.add_argument("--real_limits", action="store_true", help="real Gen3 Lite joint limits minus 5 deg, as recorded")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg)

PASS_CM = 1.0

data = np.load(args_cli.replay)
env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0           # no time-outs during replay
env_cfg.success_terminates = False          # demos may hold frames past success (rerender --post_hold): no reset mid-replay
if args_cli.start_joints_deg is not None:
    for i, v in enumerate(args_cli.start_joints_deg):
        env_cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
if args_cli.real_limits:
    env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device
plant = raw_env.corn_plant

worst = 0.0
n_eps = int(data["n_episodes"])
if args_cli.max_episodes:
    n_eps = min(n_eps, args_cli.max_episodes)
for e in range(n_eps):
    action = torch.tensor(data[f"ep{e}_action"], device=dev)
    state = data[f"ep{e}_state"]
    pose = torch.tensor(data[f"ep{e}_plant_pose"], device=dev).unsqueeze(0)

    obs, _ = env.reset()
    # Put the plant where it was during recording, leaves at rest
    pose[:, 0:3] += raw_env.scene.env_origins[0]
    plant.write_root_pose_to_sim(pose)
    plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    q0 = plant.data.default_joint_pos
    plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    # Same settle as the teleop: hold the first action for 10 steps
    for _ in range(10):
        obs, _, _, _, _ = env.step(action[0:1])

    start_err = np.linalg.norm(obs["policy"][0, 7:10].cpu().numpy() - state[0, 7:10]) * 100
    errors = []
    for t in range(len(action) - 1):
        obs, _, _, _, _ = env.step(action[t:t + 1])
        ee = obs["policy"][0, 7:10].cpu().numpy()
        errors.append(np.linalg.norm(ee - state[t + 1, 7:10]) * 100)       # replayed vs recorded, one step later
    errors = np.array(errors)
    grip_diff = np.abs(obs["policy"][0, 6].item() - state[-1, 6])
    worst = max(worst, errors.max())
    print(f"[REPLAY] episode {e}: {len(action)} frames | start {start_err:.2f} cm | EE path error mean {errors.mean():.2f} "
          f"max {errors.max():.2f} cm (at {errors.argmax() / 30:.1f} s) | final gripper diff {grip_diff:.2f} | "
          f"{'PASS' if errors.max() < PASS_CM else 'FAIL'}")

print(f"[REPLAY] worst EE error over all episodes: {worst:.2f} cm -> {'PASS' if worst < PASS_CM else 'FAIL'} (target < {PASS_CM} cm)")
env.close()
simulation_app.close()
