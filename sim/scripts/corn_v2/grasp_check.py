"""
Check the target-leaf choice and the success check: for a few random plant poses, move the EE in a straight line
to the target leaf's mid-blade point (start orientation kept), close the gripper and hold. Prints which plant
bodies each finger touches (by name) and the success conditions every 0.5 s.
This is not the scripted expert, just a probe; many runs will miss the leaf.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\grasp_check.py --enable_cameras --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Success-check probe.")
parser.add_argument("--runs", type=int, default=4)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import subtract_frame_transforms
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device
names = [f"{n}_s{k}" for n in raw_env.LEAF_NAMES for k in range(3)] + ["stalk"]
print("[GRASP] bending leaves:", raw_env.LEAF_NAMES)


def touched(link_names):
    hits = set()
    for link in link_names:
        mask = raw_env._touching(raw_env.finger_contacts[link])[0]
        hits |= {names[i] for i in torch.nonzero(mask).flatten().tolist()}
    return sorted(hits)


for run in range(args_cli.runs):
    obs, _ = env.reset()
    start = obs["policy"][0, 7:14].clone()
    base_pos, base_quat = raw_env._arm_base_pose_w()
    goal_b, _ = subtract_frame_transforms(base_pos, base_quat, raw_env._target_leaf_world)
    goal_b = goal_b[0]
    leaf = raw_env.LEAF_NAMES[raw_env._leaf_idx[0].item()]
    print(f"[GRASP] run {run}: target {leaf} (reachable {bool(raw_env._target_reachable[0])}), mid-blade in arm base "
          f"frame {goal_b.cpu().numpy().round(3)}, EE start {start[0:3].cpu().numpy().round(3)}")

    for step in range(180):                      # 3 s approach, 1 s close, 2 s hold
        t = step / 30.0
        target = start.clone()
        frac = min(t / 3.0, 1.0)
        target[0:3] = start[0:3] + frac * (goal_b - start[0:3])
        gripper = 1.0 if t >= 3.0 else 0.0
        obs, _, terminated, _, _ = env.step(torch.cat([target, torch.tensor([gripper], device=dev)]).unsqueeze(0))
        if step % 15 == 14 or terminated.any():
            g = {k: (v[0].item() if v.dtype == torch.bool or v.dtype == torch.long else v[0]) for k, v in raw_env.grasp_info.items()}
            print(f"[GRASP]   t={t:4.1f} EE->goal {torch.norm(obs['policy'][0, 7:10] - goal_b).item() * 100:5.1f} cm | "
                  f"left {touched(['left_finger_prox', 'left_finger_dist'])} right {touched(['right_finger_prox', 'right_finger_dist'])} | "
                  f"on_leaf L{int(g['left_on_leaf'])} R{int(g['right_on_leaf'])} in_box {int(g['in_box'])} "
                  f"closure {float(g['closure']):.2f} "
                  f"stalk {int(g['stalk'])} hold {g['hold_steps']}")
        if terminated.any():
            print(f"[GRASP]   SUCCESS at t={t:.1f} s")
            break

env.close()
simulation_app.close()
