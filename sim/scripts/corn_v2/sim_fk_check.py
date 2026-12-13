"""
Sim <-> real frame check (step 7 of docs/REAL_ROBOT_SETUP.md in the cornleaf-vla repo).

Puts the sim arm at each pose's joint angles and reads the sim EE pose (kinova_arm_end_effector_link in the arm base
frame, the frame of observation.state and of the actions). Two kinds of pose files:
  - robot/calib_poses.json (from the sim data: has ee_pos_m / ee_quat_wxyz): self-test, sim EE must match (< 1 mm).
  - robot/real_poses.json (record_real_poses.py on the robot: has kortex_tool_*): fits the fixed transform from the
    Kortex tool frame to the sim EE frame, T_off = inv(T_kortex) * T_sim, per pose. If the joint angle conventions
    and the base frames agree, T_off is the same for every pose (spread < ~1 cm / 2 deg). Writes frame_calib.json
    (used by the robot bridge). A large spread means: a joint zero / sign differs, the arm base frame differs from
    the sim's, or the Kortex Euler convention in robot/frames.py is wrong. Stop and look before running the policy.

    .\isaaclab.bat -p scripts/corn_v2/sim_fk_check.py --headless --poses "C:/Claude Code/robot/real_poses.json"
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--poses", required=True)
parser.add_argument("--out", default="", help="frame_calib.json path (default: next to the poses file)")
parser.add_argument("--frames_dir", default="C:/Claude Code/robot", help="folder with frames.py (the repo's robot/)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True             # the env spawns its cameras (not rendered here)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import json
import os
import sys

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

sys.path.insert(0, args_cli.frames_dir)
from frames import pose_inv, pose_mul, quat_normalize, rotvec_between  # noqa: E402

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.plant_nominal_xy = (4.0, 4.0)       # plant out of the way: nothing may push the arm
env_cfg.plant_pos_range_x = 0.0
env_cfg.plant_pos_range_y = 0.0
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw = env.unwrapped
env.reset()
robot = raw.robot
arm_ids = raw._arm_joint_ids

data = json.load(open(args_cli.poses))
rows = []
for p in data["poses"]:
    q = robot.data.joint_pos.clone()
    q[0, arm_ids] = torch.tensor(p["joints_rad"], device=raw.device)
    for _ in range(10):                      # write and hold, physics only (gravity is off for the robot)
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)
        raw.scene.write_data_to_sim()
        raw.sim.step(render=False)
        raw.scene.update(raw.physics_dt)
    s = raw._get_observations()["policy"][0].cpu().numpy().astype(np.float64)
    reached = float(np.abs(s[0:6] - np.array(p["joints_rad"])).max())
    rows.append((p, s[7:10], quat_normalize(s[10:14]), reached))

print("\n[FK] pose | sim EE pos (m) | sim EE quat (w,x,y,z) | joint read-back error (rad)")
for p, pos, quat, reached in rows:
    print("[FK] %-14s %s %s %.4f" % (p["name"], np.round(pos, 4), np.round(quat, 4), reached))
    if reached > 0.01:
        print("[FK]   WARNING: the sim arm did not hold these joint angles (outside the sim joint limits?)")

if "ee_pos_m" in data["poses"][0]:
    # Self-test against the stored sim EE poses
    for p, pos, quat, _ in rows:
        dp = np.linalg.norm(pos - np.array(p["ee_pos_m"])) * 100
        da = np.degrees(np.linalg.norm(rotvec_between(np.array(p["ee_quat_wxyz"]), quat)))
        print("[FK] self-test %-14s pos error %.2f cm, angle error %.2f deg" % (p["name"], dp, da))

if "kortex_tool_pos_m" in data["poses"][0]:
    # T_off = inv(T_kortex) * T_sim, per pose
    offs = []
    for p, pos, quat, _ in rows:
        kp, kq = pose_inv(p["kortex_tool_pos_m"], p["kortex_tool_quat_wxyz"])
        offs.append(pose_mul(kp, kq, pos, quat))
    off_pos = np.mean([o[0] for o in offs], axis=0)
    ref = offs[0][1]
    qs = [o[1] if np.dot(o[1], ref) >= 0 else -o[1] for o in offs]
    off_quat = quat_normalize(np.mean(qs, axis=0))
    print("\n[FK] tool -> sim EE offset per pose (should all be the same):")
    worst_p, worst_a = 0.0, 0.0
    for (p, _, _, _), (op, oq) in zip(rows, offs):
        dp = np.linalg.norm(op - off_pos) * 100
        da = np.degrees(np.linalg.norm(rotvec_between(off_quat, oq)))
        worst_p, worst_a = max(worst_p, dp), max(worst_a, da)
        print("[FK]   %-14s pos %s quat %s | off the mean by %.2f cm, %.2f deg" % (p["name"], np.round(op, 4), np.round(oq, 4), dp, da))
    ok = worst_p < 1.0 and worst_a < 2.0
    print("[FK] mean offset pos %s quat %s | worst spread %.2f cm, %.2f deg -> %s"
          % (np.round(off_pos, 4), np.round(off_quat, 4), worst_p, worst_a, "PASS" if ok else "FAIL (do not run the policy)"))
    out = args_cli.out or os.path.join(os.path.dirname(os.path.abspath(args_cli.poses)), "frame_calib.json")
    json.dump({
        "note": "Kortex tool frame -> sim EE frame (kinova_arm_end_effector_link). sim_EE = kortex_tool * offset. From sim_fk_check.py.",
        "tool_to_sim_ee_pos_m": [round(float(v), 5) for v in off_pos],
        "tool_to_sim_ee_quat_wxyz": [round(float(v), 6) for v in off_quat],
        "worst_spread_cm": round(worst_p, 3), "worst_spread_deg": round(worst_a, 3), "pass": bool(ok),
        "poses_file": os.path.basename(args_cli.poses),
    }, open(out, "w"), indent=1)
    print("[FK] wrote", out)

env.close()
simulation_app.close()
