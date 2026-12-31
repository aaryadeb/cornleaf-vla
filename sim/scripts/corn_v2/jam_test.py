"""
Why does the sim gripper jam open? Replays recorded rollouts open-loop, physics only (no pictures), and prints what
touches the fingers when they are pushed open before any close command.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\jam_test.py --headless --list <file with npz paths> [--old_gripper] [--lead 0.15 1.0] [--trace]
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Gripper jam test.")
parser.add_argument("--list", required=True, help="text file with one .npz path per line")
parser.add_argument("--lead", type=float, nargs="+", default=[0.15], help="finger_sync_lead values to try, one pass over the files each")
parser.add_argument("--trace", action="store_true", help="print every step from 3 before to 12 after the jam starts")
parser.add_argument("--force_drive", type=float, nargs=3, default=None, metavar=("K", "D", "LIMIT"),
                    help="other finger torques than the env's: stiffness N m/rad, damping, limit N m")
parser.add_argument("--old_gripper", action="store_true", help="the weak finger drive used before 2026-12-30")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import os
import time


import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg, old_gripper)

START = [-51.88, -108.57, -110.3, 56.36, -88.51, 3.15]      # start pose #39 (deg)

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
env_cfg.success_terminates = False
for i, v in enumerate(START):
    env_cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
if args_cli.force_drive:
    fingers = env_cfg.robot.actuators["kinova_fingers"]
    fingers.stiffness, fingers.damping, fingers.effort_limit_sim = args_cli.force_drive
if args_cli.old_gripper:
    old_gripper(env_cfg)
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
print("[DRIVE]", env_cfg.finger_drive_type, env_cfg.robot.actuators["kinova_fingers"], flush=True)
raw = env.unwrapped
dev = raw.device
plant = raw.corn_plant
links = list(raw.finger_contacts)
names = [p.split("/")[-1] for p in raw._contact_filters]
finger_ids, finger_names = raw.robot.find_joints(".*finger.*")
print("[JAM] contact sensors on", links, "| finger joints", finger_names,
      "limits", np.round(raw.robot.data.joint_pos_limits[0, finger_ids].cpu().numpy(), 3).tolist(),
      "effort limits", raw.robot.data.joint_effort_limits[0, finger_ids].tolist(), flush=True)
print("[JAM] robot self collisions:", raw.cfg.robot.spawn.articulation_props.enabled_self_collisions, flush=True)


def step(action):
    raw._pre_physics_step(action)
    for _ in range(raw.cfg.decimation):
        raw._apply_action()
        raw.scene.write_data_to_sim()
        raw.sim.step(render=False)
        raw.scene.update(dt=raw.physics_dt)


def closures():
    q = raw.robot.data.joint_pos[0, raw._finger_joint_ids]
    return ((q - raw._gripper_open) / (raw._gripper_closed - raw._gripper_open)).reshape(-1).cpu().numpy()


def contacts():
    """Per finger link: total contact force, and the part that comes from each plant body (N)."""
    out = []
    for link in links:
        d = raw.finger_contacts[link].data
        net = float(torch.norm(d.net_forces_w[0, 0]))
        f = torch.norm(d.force_matrix_w[0, 0], dim=-1).cpu().numpy()
        top = [f"{names[i]} {f[i]:.1f}" for i in np.argsort(-f)[:2] if f[i] > 0.01]
        out.append(f"{link.replace('kinova_arm_', '')}: total {net:.1f} N, plant [{', '.join(top)}]")
    return " | ".join(out)


args_cli.files = open(args_cli.list).read().split()
leaf_index = {n: i for i, n in enumerate(raw.LEAF_NAMES)}
for lead in args_cli.lead:
    raw.cfg.finger_sync_lead = lead
    n_jam = n_stuck = n_grasp = n_blow = 0
    t0 = time.time()
    for path in args_cli.files:
        d = np.load(path)
        action = torch.tensor(d["action"], device=dev)
        env.reset()
        pose = torch.tensor(np.concatenate([d["plant_pos"], d["plant_quat"]]), device=dev, dtype=torch.float32).unsqueeze(0)
        pose[:, 0:3] += raw.scene.env_origins[0]
        plant.write_root_pose_to_sim(pose)
        plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
        q0 = plant.data.default_joint_pos
        plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
        raw.set_target_leaf(0, leaf_index[str(d["target_leaf"])])
        grasped, last_leaf_v = False, 0.0
        hold = action[0:1].clone()
        hold[0, 7] = 0.25
        for _ in range(40):
            step(hold)
        grip = action[:, 7].cpu().numpy() > 0.5
        close = int(np.argmax(grip)) if grip.any() else len(action)
        jam, seen, low = None, [], 1.0
        for t in range(len(action)):
            step(action[t:t + 1])
            grasped |= bool(raw._get_dones()[0].any()) or bool(raw.grasp_info["success"][0])
            last_leaf_v = max(last_leaf_v, float(plant.data.joint_vel.abs().max()))
            c = closures()
            low = min(low, c.min()) if t < close else low
            tip = raw.robot.data.joint_pos[0, finger_ids].cpu().numpy()
            seen.append(f"      step {t}: closure L {c[0]:.2f} R {c[1]:.2f}, finger joints {np.round(tip, 2).tolist()} | {contacts()}")
            if jam is None and t < close and c.min() < 0.15:
                jam = t
                if args_cli.trace:
                    print("\n".join(seen[-4:]), flush=True)
            elif jam is not None and args_cli.trace and t <= jam + 12:
                print(seen[-1], flush=True)
        n_jam += jam is not None
        stuck = bool(grip[-60:].all()) and closures().min() < 0.3
        n_stuck += stuck
        n_grasp += grasped
        n_blow += bool(raw._physics_broken[0])
        print(f"[JAM] lead {lead} {os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}: jam at "
              f"{jam}, close at {close}, lowest closure before the close {low:.2f}, end closure {np.round(closures(), 2).tolist()}"
              f"{' STUCK OPEN' if stuck else ''} | grasp {grasped} | fastest leaf joint {last_leaf_v:.0f} rad/s{' BLOWUP' if raw._physics_broken[0] else ''} | at the end {contacts()}", flush=True)
    print(f"[JAM] lead {lead}: {n_jam} of {len(args_cli.files)} jammed before the close, {n_stuck} stuck open at the end, {n_grasp} grasps, {n_blow} blow-ups, {(time.time() - t0) / len(args_cli.files):.1f} s per file", flush=True)
env.close()
simulation_app.close()
