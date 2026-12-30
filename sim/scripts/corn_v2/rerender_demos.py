"""
Re-render recorded demos with the current camera config (2026-12-07: scene camera on the Jackal plate, both cameras
512x384) by replaying them: same plant pose, same target leaf and instruction, recorded actions open-loop. The env's
success check must fire again, else the episode is dropped. Frames, state and joint targets are re-recorded in the
same order as scripted_expert.py (camera + state, then step with the action, then joint targets), so images and
state always come from the replay itself.

Writes <out_dir>/<source folder name>/<same file name>.npz with the source's metadata plus `source_file`.
Skips outputs that already exist, so a stopped run can be restarted with the same command.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\rerender_demos.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Re-render recorded demos with the current cameras.")
parser.add_argument("--src_dirs", nargs="+", default=[
    "C:/IsaacLab/outputs/corn_v2/scripted_demos_thin_full",
    "C:/IsaacLab/outputs/corn_v2/transformed_demos",
    "C:/IsaacLab/outputs/corn_v2/teleop_demos_thin",
    "C:/IsaacLab/outputs/corn_v2/teleop_demos_thin_leaf003",
])
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/rerender_512")
parser.add_argument("--settle", type=int, default=40, help="steps holding the first action before recording (10 left some replays ~0.5 cm off and they failed; 40 fixed it in a 4-episode test)")
parser.add_argument("--max_episodes", type=int, default=0, help="stop after this many (0 = all), for testing")
parser.add_argument("--extra_hold", type=int, default=45, help="if the recorded actions end without success, hold the last one this many steps")
parser.add_argument("--post_hold", type=int, default=0,
                    help="after the success check fires, keep recording this many more frames holding that step's action "
                         "(gripper closed, arm still); the episode is kept only if the grasp still holds at the end. 0 = stop at success (old)")
parser.add_argument("--start_joints_deg", type=float, nargs=6, default=None,
                    help="arm start pose (6 joint angles, deg) the demos were recorded from, if not the env cfg default")
parser.add_argument("--real_limits", action="store_true", help="real Gen3 Lite joint limits minus 5 deg, as recorded")
parser.add_argument("--wrist_tilt_deg", type=float, default=None,
                    help="wrist camera tilt (deg) instead of the env cfg default (12); 0 = no wedge, as the real demos")
parser.add_argument("--scene_eye", type=float, nargs=3, default=None,
                    help="scene camera position (env frame: Jackal centre x/y, z above ground) instead of the cfg default")
parser.add_argument("--scene_target", type=float, nargs=3, default=None, help="scene camera look-at point (env frame)")
parser.add_argument("--real_lens", action="store_true",
                    help="both cameras as on the real robot since 2026-12-29: fitted scene pose, wide renders warped through the real lenses")
parser.add_argument("--randomize", type=int, default=None, metavar="SEED",
                    help="with --real_lens: new camera jitter, light, background, ground and leaf colours per episode (real_cameras.Look.draw)")
parser.add_argument("--check_only", action="store_true", help="only test at startup whether this run has black cameras, then exit")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import glob
import json
import os
import sys
import time
import zlib

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg, wrist_cam_rot)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if args_cli.real_lens:
    import real_cameras as rc
assert args_cli.real_lens or args_cli.randomize is None, "--randomize needs --real_lens"

BRIGHT_MEAN = 235.0         # washed out: rejected too (--randomize only)
BLACK_MEAN = 5.0            # as the recorders: any frame darker than this rejects the episode

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0           # no time-outs: episode lengths come from the recordings
env_cfg.success_terminates = args_cli.post_hold == 0   # held frames need the episode to keep running past success
if args_cli.start_joints_deg is not None:
    for i, v in enumerate(args_cli.start_joints_deg):
        env_cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
if args_cli.real_limits:
    env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
if args_cli.wrist_tilt_deg is not None:
    env_cfg.wrist_camera.offset.rot = wrist_cam_rot(args_cli.wrist_tilt_deg)
if args_cli.scene_eye is not None:
    env_cfg.scene_camera_eye = tuple(args_cli.scene_eye)
    env_cfg.scene_camera_target = tuple(args_cli.scene_target)
print(f"[RERENDER] scene camera eye {env_cfg.scene_camera_eye} target {env_cfg.scene_camera_target}", flush=True)
print(f"[RERENDER] start joints {args_cli.start_joints_deg}, real limits {args_cli.real_limits}, "
      f"wrist camera offset rot {env_cfg.wrist_camera.offset.rot}", flush=True)
if args_cli.real_lens:
    rc.setup(env_cfg)
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
if args_cli.real_lens:
    look = rc.Look(raw_env)
    print(f"[RERENDER] real lenses, scene camera eye {rc.SCENE_EYE} aim {rc.SCENE_AIM} (replaces the eye / target above)", flush=True)
dev = raw_env.device
plant = raw_env.corn_plant
origin = raw_env.scene.env_origins[0]
leaf_index = {name: i for i, name in enumerate(raw_env.LEAF_NAMES)}


def camera_frames():
    """This step's wrist and scene picture."""
    if args_cli.real_lens:
        return rc.frames(raw_env)
    return [c.data.output["rgb"][0, :, :, :3].cpu().numpy() for c in (raw_env.wrist_camera, raw_env.scene_camera)]


def replay(d):
    """Replay one recorded episode. Returns (buffers, success, max EE deviation from the recording in cm, why)."""
    action = torch.tensor(d["action"], device=dev)
    rec_state = d["state"]
    env.reset()
    raw_env.instructions[0] = str(d["instruction"])
    pose = torch.tensor(np.concatenate([d["plant_pos"], d["plant_quat"]]), device=dev).unsqueeze(0)
    pose[:, 0:3] += origin
    plant.write_root_pose_to_sim(pose)
    plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    q0 = plant.data.default_joint_pos
    plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    raw_env.set_target_leaf(0, leaf_index[str(d["target_leaf"])])
    for _ in range(args_cli.settle):
        obs, _, _, _, _ = env.step(action[0:1])
    buf = {"wrist": [], "scene": [], "state": [], "action": [], "joint_targets": []}
    global start_dev
    start_dev = float(np.linalg.norm(obs["policy"][0, 7:10].cpu().numpy() - rec_state[0, 7:10])) * 100
    max_dev = 0.0
    n = len(action)
    t_success = None                          # --post_hold: step at which the success check first fired
    for t in range(n + args_cli.extra_hold + args_cli.post_hold):
        if t_success is None:
            a = action[min(t, n - 1)].unsqueeze(0)
        # after success: keep `a` (the action of the success step) for the held frames
        wrist_frame, scene_frame = camera_frames()
        buf["wrist"].append(wrist_frame)
        buf["scene"].append(scene_frame)
        state = obs["policy"][0].cpu().numpy()
        buf["state"].append(state)
        buf["action"].append(a[0].cpu().numpy())
        if t < n:
            max_dev = max(max_dev, float(np.linalg.norm(state[7:10] - rec_state[t, 7:10])) * 100)
        obs, _, terminated, truncated, _ = env.step(a)
        buf["joint_targets"].append(raw_env._joint_pos_targets[0].cpu().numpy())
        if terminated.any():
            return buf, True, max_dev, "ok"
        if truncated.any():
            return buf, False, max_dev, "physics_blowup"
        if args_cli.post_hold:
            g = raw_env.grasp_info
            if t_success is None and bool(g["success"][0]):
                t_success = t
            if t_success is not None and t - t_success >= args_cli.post_hold:
                held = int(g["hold_steps"][0]) >= raw_env.cfg.success_hold_steps + args_cli.post_hold
                return buf, held, max_dev, "ok" if held else (f"lost_during_hold(closure {g['closure'][0].item():.2f}, "
                                                              f"leaf points between fingers {int(g['n_inside'][0])})")
    g = raw_env.grasp_info
    return buf, False, max_dev, (f"no_success(closure {g['closure'][0].item():.2f}, leaf points between fingers "
                                 f"{int(g['n_inside'][0])}, enclosed {bool(g['enclosed'][0])}, near_closed {bool(g['near_closed'][0])})")


# Some Isaac runs give black pictures from start to end (about 1 in 6): find out now, so the caller can start again.
def black_run():
    obs, _ = env.reset()
    hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([env_cfg.gripper_start], device=dev)]).unsqueeze(0)
    low = []
    for t in range(45):
        env.step(hold)
        if t >= 15:
            low.append([float(f.mean()) for f in camera_frames()])
    low = np.array(low)
    print(f"[RERENDER] startup check: darkest frame wrist {low[:, 0].min():.0f}, scene {low[:, 1].min():.0f}, "
          f"black {int((low < BLACK_MEAN).any(axis=1).sum())} of {len(low)}", flush=True)
    return bool((low < BLACK_MEAN).any())


def leave(message):
    print(message, flush=True)
    env.close()
    simulation_app.close()
    sys.exit(0)


if black_run():
    leave("[RERENDER] BLACK_RUN: start this command again")
if args_cli.check_only:
    leave("[RERENDER] cameras fine")

n_black = 0                                   # episodes in a row lost to black frames
sources = []
for src in args_cli.src_dirs:
    sources += sorted(glob.glob(os.path.join(src, "episode_*.npz")))
print(f"[RERENDER] {len(sources)} source episodes from {len(args_cli.src_dirs)} folders", flush=True)

n_done, n_ok, n_fail, n_skip, t0 = 0, 0, 0, 0, time.time()
failed = []
for path in sources:
    out = os.path.join(args_cli.out_dir, os.path.basename(os.path.dirname(path)), os.path.basename(path))
    if os.path.exists(out):
        n_skip += 1
        continue
    if args_cli.max_episodes and n_done >= args_cli.max_episodes:
        break
    d = np.load(path)
    meta = {k: d[k] for k in d.files if k not in ("wrist", "scene", "state", "action", "joint_targets", "fps")}
    # one retry: a black frame or a contact that went differently can pass the second time
    rel = os.path.relpath(path, os.path.dirname(os.path.dirname(path)))
    for attempt in range(2):
        if args_cli.randomize is not None:    # the draw depends only on seed + episode + try, so it can be repeated
            key = [args_cli.randomize, zlib.crc32(rel.replace(os.sep, "/").encode()), attempt]
            drawn = look.draw(np.random.default_rng(key))
            look.apply(drawn)
            meta["look"] = json.dumps({"key": key, **drawn})
        buf, success, max_dev, why = replay(d)
        wrist, scene = np.stack(buf["wrist"]), np.stack(buf["scene"])
        black = (wrist.mean(axis=(1, 2, 3)) < BLACK_MEAN).any() or (scene.mean(axis=(1, 2, 3)) < BLACK_MEAN).any()
        if black:
            why = "black_frame"
        if args_cli.randomize is not None and max(wrist.mean(), scene.mean()) > BRIGHT_MEAN:
            black, why = True, "washed_out"
        if success and not black:
            break
    n_done += 1
    if success and not black:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, wrist=wrist, scene=scene, state=np.stack(buf["state"]), action=np.stack(buf["action"]),
                            joint_targets=np.stack(buf["joint_targets"]), fps=30, source_file=rel, **meta)
        n_ok += 1
    else:
        n_fail += 1
        failed.append(f"{rel}:{why}")
    n_black = n_black + 1 if why == "black_frame" else 0
    rate = (time.time() - t0) / n_done
    print(f"[RERENDER] {rel} {d['target_leaf']}: {'OK' if success and not black else 'FAIL ' + why} | {len(wrist)} frames "
          f"(recorded {len(d['action'])}) | EE start {start_dev:.2f} cm, max deviation {max_dev:.2f} cm | tries {attempt + 1} | "
          f"{n_ok} ok / {n_fail} failed / {n_skip} already done | {rate:.0f} s per episode", flush=True)
    if n_black == 2:
        leave("[RERENDER] BLACK_RUN: start this command again")

print(f"[RERENDER] done: {n_ok} saved, {n_fail} failed, {n_skip} skipped (already done) | failed: {failed}", flush=True)
env.close()
simulation_app.close()
