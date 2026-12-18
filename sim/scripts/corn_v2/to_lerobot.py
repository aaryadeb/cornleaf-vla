"""
Convert recorded teleop episodes (.npz) to a LeRobot 0.6.1 dataset, then reload it through LeRobot and check
it matches the source. Also writes replay_check.npz (actions, states, plant poses read back from the dataset)
for scripts/corn_v2/replay_check.py.

Run with the lerobot061 env (not Isaac's python):
    C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe scripts/corn_v2/to_lerobot.py \
        --episodes C:/IsaacLab/outputs/corn_v2/teleop_demos/episode_0002.npz ... \
        --root C:/IsaacLab/outputs/corn_v2/lerobot/cornleaf_v2_contract --repo_id aarya/cornleaf_v2_contract
    (or --folder <dir> [<dir> ...] to convert whole folders, in that order)

Dataset keys (the action contract):
    observation.images.wrist / .scene   RGB video, size as recorded (512x384 since 2026-12-07; was 256x256)
    observation.state                   14: arm joints 6, gripper 1, EE xyz 3, EE quat wxyz 4 (arm base frame)
    action                              8: EE target xyz 3, quat wxyz 4, gripper 1 (arm base frame), 30 Hz
    joint_targets                       8: arm 6 + finger 2 joint targets from the sim IK (logged, not a policy input)
    plant_pose                          7: plant xyz (env-local) + quat wxyz, constant per episode (for replay)

Real demos (--real, from robot/real_teleop.py): JPEG frames (wrist_jpg / scene_jpg, 640x480, true RGB), no plant pose
and no joint targets: both are filled with zeros so the dataset can be merged with the sim sets. The hold after the
close is trimmed to --keep_after_close frames (the sim #39 demos end ~83 frames after the close).
    ... to_lerobot.py --real --resize 512 384 --exclude episode_0005.npz episode_0013.npz episode_0050.npz         --folder C:/IsaacLab/outputs/corn_v2/real_demos/demos --root ... --repo_id ...
"""

import argparse
import glob
import io
import os

import numpy as np
from PIL import Image
from lerobot.datasets.lerobot_dataset import LeRobotDataset


LOW_LEAVES = ("Leaf_003", "Leaf_004", "Leaf_102")       # as scripted_expert.py: grasp z 0.16-0.37 m vs 0.42-0.72 m
NEW_WORDING = {                                         # instruction wording since 2026-12-08 (env INSTRUCTIONS)
    "grasp the lowest reachable leaf": "grasp the lowest leaf, near the bottom of the plant",
    "grasp the highest reachable leaf": "grasp the highest leaf, near the top of the plant",
}


def resize(img, size):
    """uint8 HxWx3 -> size (W, H), PIL bilinear (antialiased). policy_server.py --resize uses the same code."""
    return np.asarray(Image.fromarray(img).resize(size, Image.BILINEAR))


def decode_jpg(b):
    """JPEG bytes -> uint8 HxWx3 RGB. real_teleop.py encoded RGB->BGR before cv2.imencode, so the JPEG holds true
    colours and PIL decodes it straight to RGB."""
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))


def load_episode(ep, args, size):
    """One source episode -> (wrist, scene, state, action, joint_targets, plant_pose, task) for the dataset."""
    action, state = ep["action"].astype(np.float32), ep["state"].astype(np.float32)
    if args.real:
        closed = np.where(action[:, 7] > 0.5)[0]
        end = min(len(action), int(closed[0]) + args.keep_after_close) if len(closed) else len(action)
        action, state = action[:end], state[:end]
        wrist = np.stack([decode_jpg(b) for b in ep["wrist_jpg"][:end]])
        scene = np.stack([decode_jpg(b) for b in ep["scene_jpg"][:end]])
        joints = np.zeros((end, 8), np.float32)
        plant_pose = np.zeros(7, np.float32)
    else:
        # Load each array once: indexing ep["wrist"] directly would decompress the whole array on every frame
        wrist, scene = ep["wrist"], ep["scene"]
        joints = ep["joint_targets"].astype(np.float32)
        plant_pose = np.concatenate([ep["plant_pos"], ep["plant_quat"]]).astype(np.float32)
    if size:
        wrist = np.stack([resize(im, size) for im in wrist])
        scene = np.stack([resize(im, size) for im in scene])
    task = str(ep["instruction"])
    if args.new_wording:
        task = NEW_WORDING.get(task, task)
    return wrist, scene, state, action, joints, plant_pose, task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", nargs="+", default=[])
    parser.add_argument("--folder", nargs="+", default=None, help="convert every episode_*.npz in these folders, in the order given (instead of --episodes)")
    parser.add_argument("--root", required=True)
    parser.add_argument("--repo_id", required=True)
    parser.add_argument("--resize", type=int, nargs=2, default=None, metavar=("W", "H"),
                        help="downscale both cameras to W x H (default: keep the recorded size)")
    parser.add_argument("--skip_wrong_tier", action="store_true",
                        help="skip episodes whose target leaf is in the other height group than the instruction says")
    parser.add_argument("--new_wording", action="store_true", help="rename old instruction strings to NEW_WORDING")
    parser.add_argument("--real", action="store_true", help="real-robot demos from robot/real_teleop.py (see the docstring)")
    parser.add_argument("--keep_after_close", type=int, default=83, help="--real: frames kept after the first close command")
    parser.add_argument("--exclude", nargs="+", default=[], help="file names to leave out (e.g. episode_0005.npz)")
    args = parser.parse_args()
    size = tuple(args.resize) if args.resize else None
    if args.folder:
        args.episodes = [p for f in args.folder for p in sorted(glob.glob(os.path.join(f, "episode_*.npz")))]

    if os.path.exists(args.root):
        raise SystemExit(f"{args.root} already exists; pick a new --root (this script never overwrites datasets)")

    STATE_NAMES = [f"joint_{i}" for i in range(1, 7)] + ["gripper", "ee_x", "ee_y", "ee_z", "ee_qw", "ee_qx", "ee_qy", "ee_qz"]
    ACTION_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz", "gripper"]
    features = {
        "observation.images.wrist": None,     # filled in below from the first episode's image size
        "observation.images.scene": None,
        "observation.state": {"dtype": "float32", "shape": (14,), "names": STATE_NAMES},
        "action": {"dtype": "float32", "shape": (8,), "names": ACTION_NAMES},
        "joint_targets": {"dtype": "float32", "shape": (8,), "names": [f"joint_{i}" for i in range(1, 7)] + ["finger_left", "finger_right"]},
        "plant_pose": {"dtype": "float32", "shape": (7,), "names": ["x", "y", "z", "qw", "qx", "qy", "qz"]},
    }

    # Only episodes that recorded the full plant pose can be replayed exactly
    sources = []
    for path in args.episodes:
        if os.path.basename(path) in args.exclude:
            print(f"[LEROBOT] skip {path}: in --exclude")
            continue
        ep = np.load(path, allow_pickle=args.real)       # real demos hold JPEG bytes as object arrays (our own files)
        if args.real:
            sources.append((path, ep))
            continue
        if "plant_quat" not in ep.files:
            print(f"[LEROBOT] skip {path}: no plant_quat (recorded before the plant yaw was saved)")
            continue
        if args.skip_wrong_tier and (str(ep["target_leaf"]) in LOW_LEAVES) != ("lowest" in str(ep["instruction"])):
            print(f"[LEROBOT] skip {path}: wrong_tier ('{ep['instruction']}' but target {ep['target_leaf']})")
            continue
        sources.append((path, ep))
    if not sources:
        raise SystemExit("no usable episodes")
    # Image size as recorded in the first episode (checked for every episode below: one dataset = one size per camera)
    for cam in ("wrist", "scene"):
        shape = decode_jpg(sources[0][1][cam + "_jpg"][0]).shape if args.real else sources[0][1][cam].shape[1:]
        if size:
            shape = (size[1], size[0], 3)
        features[f"observation.images.{cam}"] = {"dtype": "video", "shape": shape, "names": ["height", "width", "channels"]}
    print(f"[LEROBOT] image size wrist {features['observation.images.wrist']['shape']}, scene {features['observation.images.scene']['shape']}")

    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=30, features=features, root=args.root, use_videos=True)
    kept = []                                  # per episode: (action, state, first wrist frame) for the read-back check
    for path, ep in sources:
        wrist, scene, state, action, joints, plant_pose, task = load_episode(ep, args, size)
        if wrist.shape[1:] != features["observation.images.wrist"]["shape"] or scene.shape[1:] != features["observation.images.scene"]["shape"]:
            raise SystemExit(f"{path}: image size {wrist.shape[1:]} / {scene.shape[1:]} differs from the first episode")
        kept.append((action.copy(), state.copy(), wrist[0].copy()))   # copies: a view would keep the whole episode alive
        for t in range(len(action)):
            ds.add_frame({
                "observation.images.wrist": wrist[t],
                "observation.images.scene": scene[t],
                "observation.state": state[t],
                "action": action[t],
                "joint_targets": joints[t],
                "plant_pose": plant_pose,
                "task": task,
            })
        ds.save_episode(parallel_encoding=False)   # encode in this process (no worker pool)
        print(f"[LEROBOT] added {path}: {len(action)} frames (source {len(ep['action'])}), task '{task}'")
    ds.finalize()

    # ── Read back through LeRobot and compare with the source ─────────────────────
    back = LeRobotDataset(args.repo_id, root=args.root)
    print(f"[LEROBOT] reloaded: {back.num_episodes} episodes, {back.num_frames} frames, fps {back.fps}")
    replay = {}
    frame = 0
    for e, (src_action, src_state, src_wrist0) in enumerate(kept):
        T = len(src_action)
        # Numeric columns straight from the dataset table; decode video for the first frame only
        table = back.hf_dataset.with_format("numpy")[frame:frame + T]
        action = np.stack(table["action"])
        state = np.stack(table["observation.state"])
        pose = np.stack(table["plant_pose"])[0]
        first = back[frame]
        wrist0 = first["observation.images.wrist"].numpy()          # (3, H, W) float in [0, 1]
        img_err = np.abs(wrist0.transpose(1, 2, 0) * 255.0 - src_wrist0).mean()
        print(f"[LEROBOT] episode {e}: action diff {np.abs(action - src_action).max():.2e}, state diff "
              f"{np.abs(state - src_state).max():.2e}, wrist frame 0 mean pixel diff {img_err:.1f} (video compression), "
              f"task '{first['task']}'")
        replay[f"ep{e}_action"] = action
        replay[f"ep{e}_state"] = state
        replay[f"ep{e}_plant_pose"] = pose
        frame += T
    replay["n_episodes"] = len(sources)
    out = os.path.join(args.root, "replay_check.npz")
    np.savez(out, **replay)
    print(f"[LEROBOT] wrote {out}")


# Windows starts worker processes by re-importing this file, so the work must sit behind this guard
if __name__ == "__main__":
    main()
