"""
Wrist camera tilt test (2026-12-11): replay a few recorded demos with the wrist camera tilted toward the fingers by
--tilt_deg (rotation about the camera's own x axis, applied on top of the cfg offset), and save wrist frames at fixed
moments plus simple pixel measures. One tilt per launch (the camera offset is set before the env is built).

The fingertip pads render blue, the leaves green, so:
  blue  = share of pixels that are fingertip pad (finger visibility)
  green = share of pixels that are leaf (how much plant the camera still sees)

Usage:
    .\isaaclab.bat -p scripts/corn_v2/wrist_tilt_test.py --headless --tilt_deg 12
Writes C:/IsaacLab/outputs/corn_v2/wrist_tilt_test/tilt_<deg>.npz
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--tilt_deg", type=float, default=0.0, help="tilt toward the fingers (image up), degrees")
parser.add_argument("--src_dir", default="C:/IsaacLab/outputs/corn_v2/scripted_demos_thin_full")
parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5], help="episode numbers to replay")
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/wrist_tilt_test")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import math
import os

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401

from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg, wrist_cam_rot

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
# Tilt: rotate about the camera's own x axis (opengl camera: looks along -z, image up = +y), so a positive angle
# turns the view toward the top of the image, where the fingertips sit. Absolute angle (the cfg default is 12 since
# 2026-12-11; the test sheets were made with this same rotation applied to the untilted camera).
env_cfg.wrist_camera.offset.rot = wrist_cam_rot(args_cli.tilt_deg)
print(f"[TILT] {args_cli.tilt_deg} deg, wrist offset rot {env_cfg.wrist_camera.offset.rot}", flush=True)

env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device
plant = raw_env.corn_plant
origin = raw_env.scene.env_origins[0]
leaf_index = {name: i for i, name in enumerate(raw_env.LEAF_NAMES)}


def measures(img):
    """share of blue (fingertip pad) and green (leaf) pixels in an HxWx3 uint8 image"""
    r, g, b = (img[..., i].astype(int) for i in range(3))
    blue = (b > 120) & (b > r + 60) & (b > g + 40)
    green = (g > 60) & (g > r + 10) & (g > b + 20)
    return blue.mean(), green.mean()


frames, names, blue, green, info = [], [], [], [], []
for ep in args_cli.episodes:
    d = np.load(os.path.join(args_cli.src_dir, f"episode_{ep:04d}.npz"))
    action = torch.tensor(d["action"], device=dev)
    n = len(action)
    t_close = int(np.argmax(d["action"][:, 7] > 0.5))
    # moments: start, halfway to the close, 1 s before the close, the close, 0.5 s after, last frame
    moments = [0, t_close // 2, max(t_close - 30, 0), t_close, min(t_close + 15, n - 1), n - 1]
    env.reset()
    raw_env.instructions[0] = str(d["instruction"])
    pose = torch.tensor(np.concatenate([d["plant_pos"], d["plant_quat"]]), device=dev).unsqueeze(0)
    pose[:, 0:3] += origin
    plant.write_root_pose_to_sim(pose)
    plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    q0 = plant.data.default_joint_pos
    plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    raw_env.set_target_leaf(0, leaf_index[str(d["target_leaf"])])
    for _ in range(40):                       # settle at the first action, as rerender_demos.py
        env.step(action[0:1])
    ep_frames, ep_blue, ep_green = [], [], []
    for t in range(n):
        if t in moments:
            img = raw_env.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy()
            bl, gr = measures(img)
            ep_frames.append(img)
            ep_blue.append(bl)
            ep_green.append(gr)
        _, _, terminated, truncated, _ = env.step(action[t].unsqueeze(0))
        if terminated.any() or truncated.any():
            break
    while len(ep_frames) < len(moments):      # replay ended early (success fired): repeat the last frame
        ep_frames.append(ep_frames[-1])
        ep_blue.append(ep_blue[-1])
        ep_green.append(ep_green[-1])
    frames.append(np.stack(ep_frames))
    blue.append(ep_blue)
    green.append(ep_green)
    names.append(f"ep{ep} {d['instruction'].item().split()[2]} {d['target_leaf']}")
    print(f"[TILT] {names[-1]}: blue % at close {100 * ep_blue[3]:.2f}, after {100 * ep_blue[4]:.2f} | "
          f"green % start {100 * ep_green[0]:.1f}, halfway {100 * ep_green[1]:.1f}, 1 s before close {100 * ep_green[2]:.1f}", flush=True)

os.makedirs(args_cli.out_dir, exist_ok=True)
out = os.path.join(args_cli.out_dir, f"tilt_{int(round(args_cli.tilt_deg)):02d}.npz")
np.savez_compressed(out, frames=np.stack(frames), blue=np.array(blue), green=np.array(green), names=np.array(names),
                    moments=np.array(["start", "halfway", "close-1s", "close", "close+0.5s", "end"]),
                    tilt_deg=args_cli.tilt_deg)
print(f"[TILT] wrote {out}", flush=True)
env.close()
simulation_app.close()
