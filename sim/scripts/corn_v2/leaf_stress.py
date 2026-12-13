"""
Stress test for the bending leaves: 10 random plant poses; in each, drive the EE 25 cm towards the plant
(arm base +y) and 8 cm down over 3 s, then back over 2 s. Reports per run: physics blow-up (non-finite values),
largest leaf joint deflection (deg) and largest EE tracking error (cm).

Usage:
    .\isaaclab.bat -p scripts\corn_v2\leaf_stress.py --enable_cameras --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Leaf stress test.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import math

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device

n_blowups = 0
for run in range(10):
    obs, _ = env.reset()
    start = obs["policy"][0, 7:14].clone()
    print(f"[STRESS] run {run}: gripper state at reset {obs['policy'][0, 6].item():.2f} (0 = open)")
    max_bend, max_err, finite = 0.0, 0.0, True
    for step in range(150):                       # 3 s in, 2 s out
        t = step / 30.0
        frac = min(t / 3.0, 1.0) if t <= 3.0 else max(1.0 - (t - 3.0) / 2.0, 0.0)
        target = start.clone()
        target[1] += 0.25 * frac
        target[2] -= 0.08 * frac
        action = torch.cat([target, torch.zeros(1, device=dev)]).unsqueeze(0)
        obs, _, _, _, _ = env.step(action)

        robot_q = raw_env.robot.data.joint_pos
        plant_q = raw_env.corn_plant.data.joint_pos
        if not (torch.isfinite(robot_q).all() and torch.isfinite(plant_q).all()):
            finite = False
            break
        max_bend = max(max_bend, math.degrees(plant_q.abs().max().item()))
        max_err = max(max_err, torch.norm(obs["policy"][0, 7:10] - target[0:3]).item())
    n_blowups += 0 if finite else 1
    print(f"[STRESS] run {run}: {'OK' if finite else 'BLEW UP'} | max leaf bend {max_bend:5.1f} deg | max EE error {max_err * 100:5.1f} cm")

print(f"[STRESS] blow-ups: {n_blowups} / 10")
env.close()
simulation_app.close()
