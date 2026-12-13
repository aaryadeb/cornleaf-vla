"""
Keyboard Teleoperation + Episode Recording for CornLeafGraspEnv
================================================================
Controls:
  W / S       : +/- X translation
  A / D       : +/- Y translation
  Q / E       : +/- Z translation (up/down)
  Z / X       : Roll
  T / G       : Pitch
  C / V       : Yaw
  K           : Toggle gripper open/close
  L           : Reset / discard current episode
  Enter       : Save current episode
  Ctrl+C      : Quit

Usage:
  .\isaaclab.bat -p .\source\isaaclab_tasks\isaaclab_tasks\direct\corn_leaf_grasp\teleop_record_keyboard.py --num_envs 1 --device cuda:0
"""

import argparse
import numpy as np
import torch
import h5py
import scipy
from datetime import datetime

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Keyboard teleoperation for corn leaf grasp env")
parser.add_argument("--num_envs", type=int, default=1,    help="Number of envs (keep 1 for teleop)")
parser.add_argument("--output",   type=str, default=None, help="HDF5 output path (auto-named if omitted)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = False

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import isaaclab.sim as sim_utils
from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg

from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_env import CornLeafGraspEnv
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_env_cfg import CornLeafGraspEnvCfg


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_hdf5(path):
    f = h5py.File(path, "w")
    f.create_group("data")
    f.attrs["env"]     = "CornLeafGraspEnv"
    f.attrs["teleop"]  = "Se3Keyboard"
    f.attrs["created"] = datetime.now().isoformat()
    return f


def save_episode(hdf5_file, episode_idx, ep_obs, ep_actions, ep_rgb, ep_depth):
    ep = hdf5_file["data"].create_group(f"demo_{episode_idx}")
    ep.create_dataset("obs",     data=np.array(ep_obs,     dtype=np.float32))
    ep.create_dataset("actions", data=np.array(ep_actions, dtype=np.float32))
    if ep_rgb:
        ep.create_dataset("rgb",   data=np.array(ep_rgb,   dtype=np.uint8))
    if ep_depth:
        ep.create_dataset("depth", data=np.array(ep_depth, dtype=np.float32))
    ep.attrs["num_steps"] = len(ep_obs)
    hdf5_file.flush()
    print(f"  [Saved] demo_{episode_idx}: {len(ep_obs)} steps -> {hdf5_file.filename}")


def clear_episode(ep_obs, ep_actions, ep_rgb, ep_depth):
    ep_obs.clear()
    ep_actions.clear()
    ep_rgb.clear()
    ep_depth.clear()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    # ── Environment ───────────────────────────────────────────────────────────
    env_cfg = CornLeafGraspEnvCfg()
    env_cfg.episode_length_s   = 9999.0   # no timeout during teleoperation
    env_cfg.scene.num_envs     = 1
    env_cfg.sim.device         = args.device
    env = CornLeafGraspEnv(cfg=env_cfg)

    robot = env.scene["robot"]

    # Cache fixed values — computed once
    ee_body_idx = robot.find_bodies("kinova_arm_end_effector_link")[0][0]
    physx_idx   = int(ee_body_idx) - 1        # PhysX Jacobian excludes base body
    arm_ids     = env._arm_joint_ids           # correct arm joint indices (excludes wheels)
    finger_ids  = env._finger_joint_ids        # finger joint indices

    print(f"[Info] Joint names   : {robot.data.joint_names}")
    print(f"[Info] Arm joint ids : {arm_ids}")
    print(f"[Info] EE body idx   : {ee_body_idx}, PhysX idx: {physx_idx}")

    # ── Differential IK controller ────────────────────────────────────────────
    ik_cfg = DifferentialIKControllerCfg(
        command_type="pose",
        use_relative_mode=False,
        ik_method="dls",
        ik_params={"lambda_val": 0.01},
    )
    ik_controller = DifferentialIKController(cfg=ik_cfg, num_envs=1, device=env.device)

    # ── Keyboard device ───────────────────────────────────────────────────────
    teleop = Se3Keyboard(cfg=Se3KeyboardCfg(
        pos_sensitivity=0.005,
        rot_sensitivity=0.01,
        gripper_term=True,
        sim_device=args.device,
    ))

    reset_flag = [False]
    save_flag  = [False]
    teleop.add_callback("L",     lambda: reset_flag.__setitem__(0, True))
    teleop.add_callback("ENTER", lambda: save_flag.__setitem__(0, True))

    # ── HDF5 output ───────────────────────────────────────────────────────────
    ts        = datetime.now().strftime("%Y%m%d_%H%M%S")
    hdf5_path = args.output if args.output else f"corn_leaf_demos_{ts}.hdf5"
    hdf5_file = make_hdf5(hdf5_path)

    print("\n" + "=" * 60)
    print("  Keyboard Teleoperation - CornLeafGraspEnv")
    print("=" * 60)
    print("  W / S       : +/- X translation")
    print("  A / D       : +/- Y translation")
    print("  Q / E       : +/- Z (up / down)")
    print("  Z / X       : Roll")
    print("  T / G       : Pitch")
    print("  C / V       : Yaw")
    print("  K           : Toggle gripper open/close")
    print("  L           : Discard & reset episode")
    print("  Enter       : Save episode & reset")
    print("  Ctrl+C      : Quit")
    print("=" * 60)
    print(f"  Output      : {hdf5_path}\n")

    # ── Episode buffers ───────────────────────────────────────────────────────
    ep_obs:      list = []
    ep_actions:  list = []
    ep_rgb:      list = []
    ep_depth:    list = []
    episode_idx: int  = 0

    obs, _ = env.reset()
    ik_controller.reset()

    # ── Main loop ─────────────────────────────────────────────────────────────
    while simulation_app.is_running():

        # --- Keyboard input --------------------------------------------------
        command      = teleop.advance()                    # (7,) tensor
        delta_pose   = torch.as_tensor(command[:6], dtype=torch.float32, device=env.device)
        gripper_open = command[6] > 0.0                    # +1.0=open, -1.0=close

        # --- Reset (L key) ---------------------------------------------------
        if reset_flag[0]:
            reset_flag[0] = False
            clear_episode(ep_obs, ep_actions, ep_rgb, ep_depth)
            obs, _ = env.reset()
            ik_controller.reset()
            print("[Reset] Episode discarded. Starting fresh.")
            continue

        # --- Save (Enter key) ------------------------------------------------
        if save_flag[0]:
            save_flag[0] = False
            if len(ep_obs) > 10:
                save_episode(hdf5_file, episode_idx, ep_obs, ep_actions, ep_rgb, ep_depth)
                episode_idx += 1
            else:
                print(f"[Skip] Episode too short ({len(ep_obs)} steps), not saved.")
            clear_episode(ep_obs, ep_actions, ep_rgb, ep_depth)
            obs, _ = env.reset()
            ik_controller.reset()
            continue

        # --- Compute action --------------------------------------------------
        # env._pre_physics_step does: _joint_pos_targets += actions * action_scale
        # Action must be a DELTA, not absolute joint targets.

        if delta_pose.abs().max() < 1e-6:
            # No key pressed — zero delta, arm holds position
            action = torch.zeros(1, 8, device=env.device)
        else:
            # Current EE and joint state
            ee_pos        = robot.data.body_pos_w[:, ee_body_idx, :]    # (1, 3)
            ee_quat       = robot.data.body_quat_w[:, ee_body_idx, :]   # (1, 4)
            arm_joint_pos = robot.data.joint_pos[:, arm_ids]            # (1, 6)

            # Jacobian: slice to EE body row and arm joints only (excludes wheels)
            jacobian_full = robot.root_physx_view.get_jacobians()       # (1, num_bodies, 6, num_dofs)
            jacobian      = jacobian_full[:, physx_idx, :, :][:, :, arm_ids]  # (1, 6, 6)

            """ ik_controller.set_command(
                delta_pose.unsqueeze(0).to(env.device),                 # (1, 6)
                ee_pos=ee_pos,
                ee_quat=ee_quat,
            ) """

            desired_pos = ee_pos[0] + delta_pose[:3]                   # (3,)

            # Rotation: compose current quat with delta rotation
            from scipy.spatial.transform import Rotation as R
            delta_rot = R.from_rotvec(delta_pose[3:].cpu().numpy())
            current_rot = R.from_quat([
                ee_quat[0, 1].item(), ee_quat[0, 2].item(),
                ee_quat[0, 3].item(), ee_quat[0, 0].item()  # xyzw for scipy
            ])
            desired_rot  = current_rot * delta_rot
            desired_quat_xyzw = desired_rot.as_quat()                  # xyzw
            desired_quat = torch.tensor(
                [desired_quat_xyzw[3], desired_quat_xyzw[0],
                 desired_quat_xyzw[1], desired_quat_xyzw[2]],          # wxyz for Isaac
                dtype=torch.float32, device=env.device
            )

            # Absolute 7-element command: [x, y, z, qw, qx, qy, qz]
            abs_command = torch.cat([desired_pos, desired_quat]).unsqueeze(0)  # (1, 7)

            ik_controller.set_command(abs_command)          

            abs_targets = ik_controller.compute(ee_pos, ee_quat, jacobian, arm_joint_pos)  # (1, 6)

            # Convert absolute IK targets → delta for env
            arm_delta = (abs_targets - arm_joint_pos) / env.cfg.action_scale  # (1, 6)

            # Finger: drive toward open/close target
            current_fingers = robot.data.joint_pos[:, finger_ids]       # (1, 2)
            finger_target   = torch.tensor(
                [[-0.088, -0.088]] if gripper_open else [[-0.960, -0.960]],
                device=env.device,
            )
            finger_delta = (finger_target - current_fingers) / env.cfg.action_scale  # (1, 2)

            action = torch.cat([arm_delta, finger_delta], dim=-1)       # (1, 8)

        # --- Step environment ------------------------------------------------
        obs_next, reward, terminated, truncated, info = env.step(action)

        # --- Record ----------------------------------------------------------
        ep_obs.append(obs["policy"].cpu().numpy().squeeze(0))  # (26,)
        ep_actions.append(action.cpu().numpy().squeeze(0))     # (8,)

        if "wrist_camera" in env.scene.sensors:
            cam = env.scene.sensors["wrist_camera"]
            ep_rgb.append(cam.data.output["rgb"][0].cpu().numpy())
            ep_depth.append(cam.data.output["depth"][0].cpu().numpy())

        obs = obs_next

    # ── Cleanup ───────────────────────────────────────────────────────────────
    if len(ep_obs) > 10:
        print(f"\n[Exit] Saving partial episode ({len(ep_obs)} steps)...")
        save_episode(hdf5_file, episode_idx, ep_obs, ep_actions, ep_rgb, ep_depth)

    total = episode_idx + (1 if len(ep_obs) > 10 else 0)
    print(f"\n[Done] {total} episodes saved to {hdf5_path}")

    hdf5_file.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
