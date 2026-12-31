"""
Does the sim finger drive hold against a push? Plant moved away, gripper told to stay 75% open (or closed), then a
known force pushes the right finger link outward. Prints the closure reached.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\finger_push_test.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Finger push test.")
parser.add_argument("--force_drive", type=float, nargs=3, default=None, metavar=("K", "D", "LIMIT"),
                    help="other finger torques than the env's: stiffness N m/rad, damping, limit N m")
parser.add_argument("--old_gripper", action="store_true", help="the weak finger drive used before 2026-12-30")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app



import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg, old_gripper

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
if args_cli.force_drive:
    fingers = env_cfg.robot.actuators["kinova_fingers"]
    fingers.stiffness, fingers.damping, fingers.effort_limit_sim = args_cli.force_drive
if args_cli.old_gripper:
    old_gripper(env_cfg)
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
print("[DRIVE]", env_cfg.finger_drive_type, env_cfg.robot.actuators["kinova_fingers"], flush=True)
raw = env.unwrapped
dev = raw.device
robot = raw.robot
obs, _ = env.reset()
pose = torch.tensor([[5.0, 5.0, 0.0, 1.0, 0.0, 0.0, 0.0]], device=dev)
raw.corn_plant.write_root_pose_to_sim(pose)

for prim in raw.sim.stage.Traverse():
    for name in ("physxArticulation:solverPositionIterationCount", "physxArticulation:solverVelocityIterationCount",
                 "physxArticulation:enabledSelfCollisions"):
        a = prim.GetAttribute(name)
        if a and a.HasAuthoredValue():
            print("[PUSH]", prim.GetPath(), name, a.Get(), flush=True)

body = robot.find_bodies("kinova_arm_right_finger_prox_link")[0]
print("[PUSH] body", robot.body_names[body[0]], "mass", float(robot.root_physx_view.get_masses()[0, body[0]]),
      "| finger bodies", [n for n in robot.body_names if "finger" in n], flush=True)
fid = raw._finger_joint_ids[1]
ee_id = raw._ee_body_id


def run(cmd, force_n, steps=60):
    """force_n: N on the right finger link, along the world direction that points away from the left finger."""
    a = torch.cat([obs["policy"][0, 7:14], torch.tensor([cmd], device=dev)]).unsqueeze(0)
    left = robot.find_bodies("kinova_arm_left_finger_prox_link")[0]
    peak = 0.0
    for _ in range(steps):
        raw._pre_physics_step(a)
        for _ in range(raw.cfg.decimation):
            out = robot.data.body_pos_w[0, body[0]] - robot.data.body_pos_w[0, left[0]]
            out = out / out.norm()
            q = robot.data.body_quat_w[0, body[0]]
            from isaaclab.utils.math import quat_apply_inverse
            f_b = quat_apply_inverse(q.unsqueeze(0), (out * force_n).unsqueeze(0))
            robot.set_external_force_and_torque(f_b.unsqueeze(1), torch.zeros(1, 1, 3, device=dev), body_ids=body)
            raw._apply_action()
            raw.scene.write_data_to_sim()
            raw.sim.step(render=False)
            raw.scene.update(dt=raw.physics_dt)
    q = robot.data.joint_pos[0, raw._finger_joint_ids]
    c = ((q - raw._gripper_open) / (raw._gripper_closed - raw._gripper_open)).reshape(-1).tolist()
    tau = robot.root_physx_view.get_dof_projected_joint_forces()[0, fid]
    print(f"[PUSH] command {cmd}, push {force_n} N: closure L {c[0]:.3f} R {c[1]:.3f}, target {float(raw._finger_targets[0, 1]):.3f} rad, "
          f"joint {float(q.reshape(-1)[1]):.3f} rad, joint force {float(tau):.2f}", flush=True)


for cmd in (0.25, 1.0):
    for f in (0.0, 0.5, 2.0, 10.0, 50.0, 200.0, 0.0):
        run(cmd, f)
env.close()
simulation_app.close()
