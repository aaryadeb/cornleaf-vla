"""
Where to mount the second (scene) camera on the Jackal so it can be copied on the real robot.

Replays recorded scripted demos (plant at the recorded pose, actions open-loop) and, at a few key frames, moves a
test camera through candidate mounts on the plant-side (+y) edge of the top plate, above the wheel fenders, looking
up at the plant. For every candidate it scores:
  - leaf_start / leaf_grasp: fraction of the target leaf's surface points in the image and not hidden by anything
    nearer (depth image check), at the start pose and at the final grasp
  - grip_approach: fraction of approach frames (last 1.5 s before closing) where the point between the fingers is
    in view and not hidden
  - clearance: closest distance between the camera and the arm (link centre lines) over every replayed step
Two lenses are scored from one render: the camera is rendered at 94 deg horizontal FOV (Newegg spec of the Spinel
UC50MPD 3.6 mm) and a 60 deg lens (Spinel's UC50MPA spec) is the centre crop of the same image (pinhole).

Positions are in the Jackal base_link frame (x forward, y left = plant side, z up). Writes
outputs/corn_v2/camera_mount_study/{metrics.json, thumbs.npz}.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\camera_mount_study.py --headless --episodes 10
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scene camera mount study.")
parser.add_argument("--demo_dir", default="C:/IsaacLab/outputs/corn_v2/scripted_demos_thin_full")
parser.add_argument("--episodes", type=int, default=10, help="half lowest, half highest")
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/camera_mount_study")
parser.add_argument("--debug_candidate", type=int, default=-1, help="save full images with the projected leaf points for this candidate")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import glob
import json
import math
import os

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import quat_apply, quat_apply_inverse
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

W, H = 640, 480                      # the real camera's resolution
F_MM = 3.6                           # lens focal length
FOVS = {"94deg": 94.0}                # Aarya: the 94 deg spec is right
RENDER_FOV = 94.0                    # render wide; narrower lenses are centre crops
PLATE_Z = 0.184                      # top plate height above base_link (= arm base mount height, cfg arm_base_offset)

# Candidate mounts (base_link frame). x along the fenders (front fender x 0.03..0.23, rear -0.23..-0.03), y at the
# plate edge above the wheels (0.20) or 5 cm inboard (0.15), z = plate + bracket height. Aim = a point on the
# nominal stalk line (plant at (0.3, 0.381)) at one of three heights.
XS = [-0.20, -0.12, -0.04, 0.04, 0.12, 0.20]
YS = [0.15, 0.20]
ZS = [PLATE_Z + 0.03, PLATE_Z + 0.12]
AIM_Z = [0.45, 0.65, 0.85]
STALK_XY = (0.3, 0.381)
CANDIDATES = [(x, y, z, a) for x in XS for y in YS for z in ZS for a in AIM_Z]

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0
cam = env_cfg.scene_camera
cam.width, cam.height = W, H
cam.data_types = ["rgb", "distance_to_image_plane"]
cam.update_latest_camera_pose = True      # else data.pos_w / quat stay at the old pose after set_world_poses_from_view
cam.spawn.focal_length = F_MM
cam.spawn.horizontal_aperture = 2 * F_MM * math.tan(math.radians(RENDER_FOV / 2))
cam.spawn.vertical_aperture = cam.spawn.horizontal_aperture * H / W
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device
plant, robot, scene_cam = raw_env.corn_plant, raw_env.robot, raw_env.scene_camera
origin = raw_env.scene.env_origins[0]
leaf_index = {name: i for i, name in enumerate(raw_env.LEAF_NAMES)}

# Arm bodies in chain order, for the clearance check (centre lines between successive body origins)
ARM_CHAIN = ["kinova_arm_base_link", "kinova_arm_shoulder_link", "kinova_arm_arm_link", "kinova_arm_forearm_link",
             "kinova_arm_lower_wrist_link", "kinova_arm_upper_wrist_link", "kinova_arm_end_effector_link"]
chain_ids = [robot.body_names.index(n) for n in ARM_CHAIN if n in robot.body_names]
print(f"[MOUNT] arm chain bodies found: {[robot.body_names[i] for i in chain_ids]}", flush=True)

# Pick episodes: half lowest, half highest, spread over the files
files = sorted(glob.glob(args_cli.demo_dir + "/episode_*.npz"))
by_ins = {"lowest": [], "highest": []}
for f in files:
    ins = str(np.load(f)["instruction"])
    key = "lowest" if "lowest" in ins else "highest"
    by_ins[key].append(f)
n_half = args_cli.episodes // 2
chosen = []
for key in by_ins:
    step = max(1, len(by_ins[key]) // n_half)
    chosen += by_ins[key][::step][:n_half]

# Candidate camera poses in world coordinates (robot base_link + mount position)
root = robot.data.default_root_state[0, :7].clone()
root[:3] += origin
eyes, targets = [], []
for x, y, z, a in CANDIDATES:
    eyes.append(root[:3] + quat_apply(root[3:7], torch.tensor([x, y, z], device=dev)))
    targets.append(origin + torch.tensor([STALK_XY[0], STALK_XY[1], a], device=dev))
eyes, targets = torch.stack(eyes), torch.stack(targets)


def project(points_w, cam_pos, cam_quat_ros, fov_deg):
    """Pixel coords (in the 640x480 image of a lens with this FOV) and depth of world points; ROS camera frame."""
    p = quat_apply_inverse(cam_quat_ros.expand(points_w.shape[0], 4), points_w - cam_pos)
    fx = (W / 2) / math.tan(math.radians(fov_deg / 2))
    u = W / 2 + fx * p[:, 0] / p[:, 2]
    v = H / 2 + fx * p[:, 1] / p[:, 2]
    return u, v, p[:, 2]


def visible(points_w, cam_pos, cam_quat, depth, fov_deg, tol):
    """Boolean per point: inside this lens's image and not behind something nearer (depth from the wide render)."""
    u, v, z = project(points_w, cam_pos, cam_quat, fov_deg)
    inside = (z > 0.02) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    uw, vw, _ = project(points_w, cam_pos, cam_quat, RENDER_FOV)          # where the point is in the rendered image
    ui = uw.clamp(0, W - 1).long()
    vi = vw.clamp(0, H - 1).long()
    seen = z <= depth[vi, ui] + tol
    return inside & seen


def render_candidates(frame_kind, keep_thumbs):
    """Move the test camera through every candidate, render, and return per-candidate visibility numbers."""
    leaf_pts = raw_env.target_leaf_points_w()[0]
    ee_pos = robot.data.body_pos_w[0, raw_env._ee_body_id]
    ee_quat = robot.data.body_quat_w[0, raw_env._ee_body_id]
    grip_pt = (ee_pos + quat_apply(ee_quat, torch.tensor([0.0, 0.0, 0.1275], device=dev))).unsqueeze(0)
    out = []
    for c in range(len(CANDIDATES)):
        scene_cam.set_world_poses_from_view(eyes[c:c + 1], targets[c:c + 1])
        for _ in range(2):
            raw_env.sim.render()
        scene_cam.update(dt=0.0, force_recompute=True)
        depth = scene_cam.data.output["distance_to_image_plane"][0, :, :, 0]
        depth = torch.nan_to_num(depth, nan=1e3, posinf=1e3)
        pos, quat = scene_cam.data.pos_w[0:1], scene_cam.data.quat_w_ros[0:1]
        res = {}
        for name, fov in FOVS.items():
            res[f"leaf_{name}"] = visible(leaf_pts, pos, quat, depth, fov, 0.02).float().mean().item()
            res[f"grip_{name}"] = visible(grip_pt, pos, quat, depth, fov, 0.03).float().mean().item()
        if args_cli.debug_candidate == c:
            # full-size check image: target leaf points visible (green) / hidden or outside (red), gripper point (blue)
            from PIL import Image
            img = scene_cam.data.output["rgb"][0, :, :, :3].cpu().numpy().copy()
            for pts_, col in ((leaf_pts, None), (grip_pt, (0, 0, 255))):
                uw, vw, z = project(pts_, pos, quat, RENDER_FOV)
                vis = visible(pts_, pos, quat, depth, RENDER_FOV, 0.02)
                for k in range(len(uw)):
                    if 0 <= uw[k] < W - 2 and 0 <= vw[k] < H - 2 and z[k] > 0:
                        img[int(vw[k]):int(vw[k]) + 3, int(uw[k]):int(uw[k]) + 3] = col or ((0, 255, 0) if vis[k] else (255, 0, 0))
            Image.fromarray(img).save(os.path.join(args_cli.out_dir, f"debug_c{c}_{frame_kind}_{len(os.listdir(args_cli.out_dir))}.png"))
        if keep_thumbs:
            rgb = scene_cam.data.output["rgb"][0, :, :, :3]
            res["thumb"] = rgb[::4, ::4].cpu().numpy()                      # 160x120 of the wide view
        res["black"] = scene_cam.data.output["rgb"][0, :, :, :3].float().mean().item() < 5
        out.append(res)
    return out


os.makedirs(args_cli.out_dir, exist_ok=True)
n_c = len(CANDIDATES)
sums = {k: np.zeros(n_c) for k in ["leaf_start", "leaf_grasp", "grip_approach"]}
sums_fov = {f: {k: np.zeros(n_c) for k in sums} for f in FOVS}
counts = {"leaf_start": 0, "leaf_grasp": 0, "grip_approach": 0}
clearance = np.full(n_c, 1e3)
thumbs, thumb_info = [], []
n_black = 0

for e, f in enumerate(chosen):
    d = np.load(f)
    action = torch.tensor(d["action"], device=dev)
    close_t = int(np.argmax(d["action"][:, 7] > 0.5))
    pose = torch.tensor(np.concatenate([d["plant_pos"], d["plant_quat"]]), device=dev).unsqueeze(0)
    env.reset()
    pose[:, 0:3] += origin
    plant.write_root_pose_to_sim(pose)
    plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    q0 = plant.data.default_joint_pos
    plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    for _ in range(10):
        env.step(action[0:1])
    raw_env.set_target_leaf(0, leaf_index[str(d["target_leaf"])])

    approach = set(range(max(0, close_t - 45), close_t, 15))               # 3 frames in the 1.5 s before closing
    key_frames = {0: "start", min(close_t + 10, len(action) - 1): "grasp"}   # fingers closing on the leaf; at the end the env has already scored success and reset
    for t in approach:
        key_frames[t] = "approach"
    keep = e < 4                                                          # thumbnails from the first 2 + ...
    keep = keep or e in (n_half, n_half + 1)                              # ... first 2 highest episodes
    for t in range(len(action)):
        if t > 0:
            _, _, terminated, truncated, _ = env.step(action[t:t + 1])
            if terminated.any() or truncated.any():      # success (or time-out) resets the env: stop this replay
                break
        # clearance: sample 8 points on each arm centre-line segment
        arm_base = robot.data.root_pos_w[0] + quat_apply(robot.data.root_quat_w[0], torch.tensor(env_cfg.arm_base_offset, device=dev))
        pts = torch.cat([arm_base.unsqueeze(0), robot.data.body_pos_w[0, chain_ids]])
        s = torch.linspace(0, 1, 8, device=dev).unsqueeze(1)                # (8, 1)
        seg = torch.cat([pts[i] + (pts[i + 1] - pts[i]) * s for i in range(len(pts) - 1)])   # (8 * segments, 3)
        dist = torch.cdist(eyes, seg).min(dim=1).values.cpu().numpy()
        clearance = np.minimum(clearance, dist)
        if t not in key_frames:
            continue
        kind = key_frames[t]
        res = render_candidates(kind, keep and kind in ("start", "grasp"))
        n_black += sum(r["black"] for r in res)
        metric = {"start": "leaf_start", "grasp": "leaf_grasp", "approach": "grip_approach"}[kind]
        counts[metric] += 1
        for fov in FOVS:
            key = f"leaf_{fov}" if kind != "approach" else f"grip_{fov}"
            sums_fov[fov][metric] += np.array([r[key] for r in res])
        if keep and kind in ("start", "grasp"):
            thumbs.append(np.stack([r["thumb"] for r in res]))
            thumb_info.append(f"{os.path.basename(f)} {d['target_leaf']} {kind}")
    print(f"[MOUNT] episode {e + 1}/{len(chosen)} {os.path.basename(f)} {d['target_leaf']} done", flush=True)

result = {"candidates": [dict(x=x, y=y, z=z, aim_z=a) for x, y, z, a in CANDIDATES],
          "clearance_m": clearance.tolist(), "episodes": [os.path.basename(f) for f in chosen],
          "black_renders": int(n_black), "plate_z": PLATE_Z, "stalk_xy": STALK_XY}
for fov in FOVS:
    result[fov] = {k: (sums_fov[fov][k] / max(counts[k], 1)).tolist() for k in sums}
with open(os.path.join(args_cli.out_dir, "metrics.json"), "w") as fh:
    json.dump(result, fh, indent=1)
np.savez_compressed(os.path.join(args_cli.out_dir, "thumbs.npz"), thumbs=np.stack(thumbs), info=np.array(thumb_info))
print(f"[MOUNT] done: {n_c} candidates x {len(chosen)} episodes, black renders {n_black}", flush=True)
env.close()
simulation_app.close()
