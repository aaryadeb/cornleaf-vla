"""
Search for a new arm start pose that the REAL Gen3 Lite can hold with room to move (2026-12-15).
The old start pose has J3 at -153.9 deg, past the real limit (149.54 deg); the robot USD allowed 154.1.

Phase A (plant moved away): for a grid of start EE poses (arm base frame) the env's own differential IK drives the
arm there from the old start pose (J2/J3 clamped into the real limits), with the real joint limits minus 5 deg in
the sim. Keeps poses that are reached (< 1 cm, < 3 deg), have every joint >= --min_margin_deg from the REAL limits,
and keep the arm away from the Jackal plate and the scene camera.
Phase B (plant back, randomized): the best --n_render poses become the env's start pose; for each, one reset with the
plant at its nominal pose (yaw 0) gives the wrist/scene images, then --n_resets random plant poses count how often
the plant spawns into the arm (EE pushed > 5 mm while holding, the expert's reset check).

    .\isaaclab.bat -p scripts/corn_v2/start_pose_search.py --headless
Output: outputs/corn_v2/start_pose_search/ (results.json, images.npz). Sheet: start_pose_sheet.py (lerobot061).
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/start_pose_search")
parser.add_argument("--min_margin_deg", type=float, default=20.0)
parser.add_argument("--n_render", type=int, default=16)
parser.add_argument("--n_resets", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import itertools
import json
import os

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import quat_error_magnitude, quat_from_angle_axis, quat_mul
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG, REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg)

os.makedirs(args_cli.out_dir, exist_ok=True)
torch.manual_seed(args_cli.seed)

OLD_START_JOINTS_DEG = [-20.0, -135.0, -154.0, 20.0, -80.0, 20.0]          # cfg init_state (rounded)
OLD_START_QUAT = [0.72378, -0.68705, 0.00013, 0.02688]                       # its EE quat (wxyz, base frame)
STALK_BASE_XY = (0.30 - 0.12, 0.381)                                         # nominal stalk in the arm base frame
CAM_BASE = np.array([-0.20 - 0.12, 0.20, 0.264 - 0.234])                     # scene camera in the arm base frame
PLATE_HALF = (0.254, 0.215)                                                  # Jackal half length / width (m)

# Candidate grid (arm base frame). Gripper axis (EE z) aims at the stalk: horizontally (look_z None) or at a height.
XS = [0.10, 0.20, 0.30, 0.40]
YS = [-0.10, -0.03, 0.04]
ZS = [0.30, 0.40, 0.50, 0.60]
LOOK_ZS = [None, 0.25, 0.45]

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
nominal_xy, range_x, range_y, range_yaw = (env_cfg.plant_nominal_xy, env_cfg.plant_pos_range_x,
                                           env_cfg.plant_pos_range_y, env_cfg.plant_yaw_range)
env_cfg.plant_nominal_xy = (4.0, 4.0)        # phase A: plant out of the way
env_cfg.plant_pos_range_x = env_cfg.plant_pos_range_y = 0.0
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw = env.unwrapped
dev = raw.device
robot = raw.robot
arm_ids = raw._arm_joint_ids
obs, _ = env.reset()

arm_body_ids = [i for i, n in enumerate(robot.body_names) if n.startswith("kinova_arm") and "base" not in n]
print("[SEARCH] arm bodies checked for clearance:", [robot.body_names[i] for i in arm_body_ids], flush=True)


def sim_step(action):
    """One 30 Hz step, physics only (as scripted_expert.py)."""
    raw._pre_physics_step(action)
    for _ in range(raw.cfg.decimation):
        raw._apply_action()
        raw.scene.write_data_to_sim()
        raw.sim.step(render=False)
        raw.scene.update(dt=raw.physics_dt)


# Third-person views of the arm (env-local eye, target), taken with the scene camera, which is moved back afterwards
PHOTO_VIEWS = {"front_right": ((0.95, -0.75, 0.85), (0.10, 0.12, 0.45)),
               "rear_right": ((-0.75, -0.85, 1.05), (0.12, 0.12, 0.40))}


def photos(hold):
    out = {}
    org = raw.scene.env_origins
    for name, (eye, target) in PHOTO_VIEWS.items():
        raw.scene_camera.set_world_poses_from_view(org + torch.tensor(eye, device=dev), org + torch.tensor(target, device=dev))
        for _ in range(4):
            env.step(hold)
        out[name] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    raw.scene_camera.set_world_poses_from_view(org + torch.tensor(env_cfg.scene_camera_eye, device=dev),
                                               org + torch.tensor(env_cfg.scene_camera_target, device=dev))
    for _ in range(4):
        env.step(hold)
    return out


def set_arm(joints_rad):
    q = robot.data.joint_pos.clone()
    q[0, arm_ids] = joints_rad
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    robot.set_joint_position_target(q)


def aim_quat(pos, look_z):
    """Old start orientation turned (shortest rotation) so the gripper axis points at the stalk."""
    q_old = torch.tensor(OLD_START_QUAT, device=dev)
    axis_old = torch.tensor([0.0, 0.9986, 0.052], device=dev)   # old start's gripper axis (EE z) in the base frame
    tz = pos[2] if look_z is None else look_z
    d = torch.tensor([STALK_BASE_XY[0] - pos[0], STALK_BASE_XY[1] - pos[1], tz - pos[2]], device=dev)
    d = d / d.norm()
    c = torch.cross(axis_old, d, dim=0)
    ang = torch.atan2(c.norm(), torch.dot(axis_old, d))
    if c.norm() < 1e-6:
        return q_old
    r = quat_from_angle_axis(ang.unsqueeze(0), (c / c.norm()).unsqueeze(0))[0]
    return quat_mul(r.unsqueeze(0), q_old.unsqueeze(0))[0]


# Seed: old start pose clamped into the sim's (real - 5 deg) limits
lim_sim = torch.deg2rad(torch.tensor(REAL_ARM_LIMITS_DEG_MARGIN5, device=dev))
seed = torch.clamp(torch.deg2rad(torch.tensor(OLD_START_JOINTS_DEG, device=dev)), -lim_sim, lim_sim)
real_lim = np.array(REAL_ARM_LIMITS_DEG)

# ---------------- Phase A ----------------
results = []
for k, (x, y, z, look_z) in enumerate(itertools.product(XS, YS, ZS, LOOK_ZS)):
    pos = torch.tensor([x, y, z], device=dev)
    quat = aim_quat([x, y, z], look_z)
    action = torch.cat([pos, quat, torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
    set_arm(seed)
    for _ in range(150):                         # 5 s at 30 Hz
        sim_step(action)
    s = raw._get_observations()["policy"][0]
    err_cm = (s[7:10] - pos).norm().item() * 100
    err_deg = float(np.degrees(quat_error_magnitude(s[10:14].unsqueeze(0), quat.unsqueeze(0)).item()))
    joints_deg = np.degrees(s[0:6].cpu().numpy())
    margins = real_lim - np.abs(joints_deg)
    # clearance: arm bodies in the arm base frame
    base_w = robot.data.root_pos_w[0] + torch.tensor(env_cfg.arm_base_offset, device=dev)
    bodies = (robot.data.body_pos_w[0, arm_body_ids] - base_w).cpu().numpy()
    bx_w = bodies[:, 0] + 0.12                                     # Jackal frame x (centre at 0)
    over_plate = (np.abs(bx_w) < PLATE_HALF[0] + 0.05) & (np.abs(bodies[:, 1]) < PLATE_HALF[1] + 0.05)
    plate_clear = float(np.min(np.where(over_plate, bodies[:, 2], 1.0)))
    cam_clear = float(np.min(np.linalg.norm(bodies - CAM_BASE, axis=1)))
    r = {"id": k, "ee_pos": [x, y, z], "look_z": look_z, "ee_quat": [round(float(v), 5) for v in quat.cpu()],
         "joints_deg": [round(float(v), 2) for v in joints_deg], "err_cm": round(err_cm, 2), "err_deg": round(err_deg, 2),
         "min_margin_deg": round(float(margins.min()), 1), "tight_joint": int(np.argmin(margins)) + 1,
         "plate_clear_m": round(plate_clear, 3), "cam_clear_m": round(cam_clear, 3)}
    r["ok_A"] = bool(err_cm < 1.0 and err_deg < 3.0 and r["min_margin_deg"] >= args_cli.min_margin_deg
                     and plate_clear > 0.06 and cam_clear > 0.15)
    results.append(r)
    print("[A] %3d pos %s look %-5s err %5.2f cm %5.2f deg | min margin %6.1f (J%d) | plate %.2f cam %.2f %s"
          % (k, r["ee_pos"], look_z, err_cm, err_deg, r["min_margin_deg"], r["tight_joint"], plate_clear, cam_clear,
             "OK" if r["ok_A"] else ""), flush=True)

# ---------------- Phase B ----------------
ok = [r for r in results if r["ok_A"]]
ok.sort(key=lambda r: -min(r["min_margin_deg"], 35.0) + 0.01 * r["id"])
chosen = ok[:args_cli.n_render]
print("[SEARCH] %d of %d poses pass phase A; rendering %d" % (len(ok), len(results), len(chosen)), flush=True)

images = {}
USD_LIMITS_DEG = (154.1256, 154.1256, 154.1256, 148.3961, 147.2501, 148.3961)


def write_limits(deg):
    lim = torch.deg2rad(torch.tensor(deg, device=dev))
    robot.write_joint_position_limit_to_sim(torch.stack([-lim, lim], dim=-1).unsqueeze(0), joint_ids=arm_ids,
                                            warn_limit_violation=False)


# The old start pose, for comparison (needs the USD's looser limits)
write_limits(USD_LIMITS_DEG)
robot.data.default_joint_pos[0, arm_ids] = torch.deg2rad(torch.tensor([-20.03, -134.99, -154.0, 20.0, -80.0, 20.0], device=dev))
raw.cfg.plant_nominal_xy = nominal_xy
raw.cfg.plant_pos_range_x = raw.cfg.plant_pos_range_y = 0.0
raw.cfg.plant_yaw_range = 0.0
obs, _ = env.reset()
hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
for _ in range(15):
    obs, _, _, _, _ = env.step(hold)
images["wrist_old"] = raw.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
images["scene_old"] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
for name, im in photos(hold).items():
    images["%s_old" % name] = im
print("[B] old start pose joints %s" % np.round(np.degrees(obs["policy"][0, 0:6].cpu().numpy()), 1), flush=True)
write_limits(REAL_ARM_LIMITS_DEG_MARGIN5)

for r in chosen:
    joints = torch.deg2rad(torch.tensor(r["joints_deg"], device=dev))
    robot.data.default_joint_pos[0, arm_ids] = joints
    # nominal plant, yaw 0: images
    raw.cfg.plant_nominal_xy = nominal_xy
    raw.cfg.plant_pos_range_x = raw.cfg.plant_pos_range_y = 0.0
    raw.cfg.plant_yaw_range = 0.0
    obs, _ = env.reset()
    start = obs["policy"][0, 7:14].clone()
    hold = torch.cat([start, torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
    for _ in range(15):
        obs, _, _, _, _ = env.step(hold)
    images["wrist_%d" % r["id"]] = raw.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    images["scene_%d" % r["id"]] = raw.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
    r["start_hold_cm"] = round((obs["policy"][0, 7:10] - start[0:3]).norm().item() * 100, 2)
    for name, im in photos(hold).items():
        images["%s_%d" % (name, r["id"])] = im
    # random plant poses: how often does the plant spawn into the arm?
    raw.cfg.plant_pos_range_x, raw.cfg.plant_pos_range_y, raw.cfg.plant_yaw_range = range_x, range_y, range_yaw
    pushed = 0
    for _ in range(args_cli.n_resets):
        obs, _ = env.reset()
        start = obs["policy"][0, 7:14].clone()
        hold = torch.cat([start, torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
        for _ in range(10):
            obs, _, _, _, _ = env.step(hold)
        if (obs["policy"][0, 7:10] - start[0:3]).norm().item() > 0.005:
            pushed += 1
    r["plant_hits"] = "%d/%d" % (pushed, args_cli.n_resets)
    r["green_wrist"] = round(float(np.mean((images["wrist_%d" % r["id"]][..., 1].astype(int)
                                            > images["wrist_%d" % r["id"]][..., 2].astype(int) + 10))), 3)
    print("[B] %3d pos %s look %-5s joints %s | min margin %.1f (J%d) | plant hits %s | wrist green %.2f"
          % (r["id"], r["ee_pos"], r["look_z"], r["joints_deg"], r["min_margin_deg"], r["tight_joint"],
             r["plant_hits"], r["green_wrist"]), flush=True)

json.dump({"real_limits_deg": REAL_ARM_LIMITS_DEG, "sim_limits_deg": REAL_ARM_LIMITS_DEG_MARGIN5,
           "results": results, "rendered": [r["id"] for r in chosen]},
          open(os.path.join(args_cli.out_dir, "results.json"), "w"), indent=1)
np.savez_compressed(os.path.join(args_cli.out_dir, "images.npz"), **images)
print("[SEARCH] wrote", args_cli.out_dir, flush=True)
env.close()
simulation_app.close()
