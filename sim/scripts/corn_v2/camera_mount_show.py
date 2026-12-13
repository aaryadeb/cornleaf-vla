"""
Show a candidate scene-camera mount: a red camera body + yellow view line at the mount, rendered from two outside
views, then the camera's own view (marker hidden) at the start and at the grasp of a recorded demo.
Mount in the Jackal base_link frame, same as camera_mount_study.py (default = study candidate #7).

Usage:
    .\isaaclab.bat -p scripts\corn_v2\camera_mount_show.py --headless --episode episode_0001.npz
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Show a scene camera mount.")
parser.add_argument("--demo_dir", default="C:/IsaacLab/outputs/corn_v2/scripted_demos_thin_full")
parser.add_argument("--episode", default="episode_0001.npz")
parser.add_argument("--mount", type=float, nargs=3, default=[-0.20, 0.20, 0.184 + 0.03], help="x y z in base_link frame")
parser.add_argument("--aim", type=float, nargs=3, default=[0.3, 0.381, 0.65], help="look-at point, env frame")
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/camera_mount_study")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import math
import os

import gymnasium as gym
import numpy as np
import torch
from PIL import Image, ImageDraw

import isaaclab.sim as sim_utils
import isaaclab_tasks  # noqa: F401
from isaaclab.utils.math import quat_apply, quat_from_matrix
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

W, H, F_MM, FOV = 640, 480, 3.6, 94.0

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
cam = env_cfg.scene_camera
cam.width, cam.height = W, H
cam.update_latest_camera_pose = True
cam.spawn.focal_length = F_MM
cam.spawn.horizontal_aperture = 2 * F_MM * math.tan(math.radians(FOV / 2))
cam.spawn.vertical_aperture = cam.spawn.horizontal_aperture * H / W
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device
plant, robot, scene_cam = raw_env.corn_plant, raw_env.robot, raw_env.scene_camera
origin = raw_env.scene.env_origins[0]

# Mount pose in world: base_link + mount offset, looking at the aim point
root = robot.data.default_root_state[0, :7].clone()
root[:3] += origin
eye = root[:3] + quat_apply(root[3:7], torch.tensor(args_cli.mount, device=dev))
target = origin + torch.tensor(args_cli.aim, device=dev)
fwd = (target - eye) / torch.norm(target - eye)
left = torch.linalg.cross(torch.tensor([0.0, 0.0, 1.0], device=dev), fwd)
left = left / torch.norm(left)
up = torch.linalg.cross(fwd, left)
quat = quat_from_matrix(torch.stack([fwd, left, up], dim=1))               # x = viewing direction
yaw = math.degrees(math.atan2(fwd[1].item(), fwd[0].item()))
pitch = math.degrees(math.asin(fwd[2].item()))
print(f"[SHOW] mount world {eye.cpu().numpy().round(3)} | yaw {yaw:.1f} deg left of forward, pitch {pitch:.1f} deg up", flush=True)

def add_marker():
    # Marker: camera board (thin along the view axis) + a 0.5 m view line (visual only). Added after the camera's own
    # views are rendered (hiding it with USD visibility does not reach the renderer).
    marker_root = "/World/CamMountMarker"
    q = tuple(quat.cpu().tolist())
    red = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.0, 0.0), emissive_color=(0.4, 0.0, 0.0))
    yellow = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.9, 0.0), emissive_color=(0.6, 0.5, 0.0))
    body_cfg = sim_utils.CuboidCfg(size=(0.02, 0.04, 0.04), visual_material=red)
    body_cfg.func(marker_root + "/body", body_cfg, translation=tuple(eye.cpu().tolist()), orientation=q)
    line_c = eye + fwd * 0.27
    ray_cfg = sim_utils.CuboidCfg(size=(0.5, 0.006, 0.006), visual_material=yellow)
    ray_cfg.func(marker_root + "/ray", ray_cfg, translation=tuple(line_c.cpu().tolist()), orientation=q)

# Recorded demo: plant pose + actions
d = np.load(os.path.join(args_cli.demo_dir, args_cli.episode))
action = torch.tensor(d["action"], device=dev)
close_t = int(np.argmax(d["action"][:, 7] > 0.5))
env.reset()
pose = torch.tensor(np.concatenate([d["plant_pos"], d["plant_quat"]]), device=dev).unsqueeze(0)
pose[:, 0:3] += origin
plant.write_root_pose_to_sim(pose)
plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
q0 = plant.data.default_joint_pos
plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
for _ in range(10):
    env.step(action[0:1])


def shot(eye_w, target_w):
    scene_cam.set_world_poses_from_view(eye_w.unsqueeze(0), target_w.unsqueeze(0))
    for _ in range(3):
        raw_env.sim.render()
    scene_cam.update(dt=0.0, force_recompute=True)
    return scene_cam.data.output["rgb"][0, :, :, :3].cpu().numpy()


def base(p):
    # base_link-frame point -> world
    return root[:3] + quat_apply(root[3:7], torch.tensor(p, device=dev, dtype=torch.float32))


shots = {}
shots["camera view at start"] = shot(eye, target)
for t in range(1, min(close_t + 10, len(action))):
    _, _, terminated, truncated, _ = env.step(action[t:t + 1])
    if terminated.any() or truncated.any():
        break
shots["camera view at grasp"] = shot(eye, target)
add_marker()
shots["overview (behind-left, above)"] = shot(base([-1.0, 0.75, 0.85]), base([0.05, 0.25, 0.35]))
shots["close-up of the mount"] = shot(base([-0.55, 0.50, 0.45]), base([-0.10, 0.20, 0.25]))
shots["from the plant side"] = shot(base([0.1, 1.1, 0.5]), base([-0.05, 0.1, 0.25]))
shots["top-down"] = shot(base([0.0, 0.1, 1.6]), base([0.0, 0.1001, 0.0]))

tiles = []
for name, img in shots.items():
    im = Image.fromarray(img)
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 20], fill=(0, 0, 0))
    dr.text((5, 4), f"{name} | {args_cli.episode} {d['target_leaf']}", fill=(255, 255, 0))
    tiles.append(np.array(im))
grid = np.concatenate([np.concatenate(tiles[i:i + 3], axis=1) for i in (0, 3)], axis=0)
out = os.path.join(args_cli.out_dir, f"mount_show_{os.path.splitext(args_cli.episode)[0]}.png")
Image.fromarray(grid).save(out)
print(f"[SHOW] saved {out}", flush=True)
env.close()
simulation_app.close()
