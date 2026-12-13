"""
SpaceMouse teleop for Isaac-CornLeafGrasp-v2, with optional demo recording (--record).

The puck is a velocity command for the EE target; the target is sent to the env as an absolute
EE pose in the arm base frame, the same action the policy will use.
Directions are relative to the fixed GUI view (looking from behind-right of the robot towards the plant):
    - slide cap away from you / towards you  -> EE moves into / out of the screen (towards / away from the plant)
    - slide cap right / left                 -> EE moves right / left on screen
    - lift / press cap                       -> EE moves up / down
    - twist cap                              -> rotate EE about the vertical
    - tilt cap (clearly, without sliding)    -> tilt EE
    - hold left / right side button          -> rotate the wrist (about the gripper axis)
    - keyboard G                             -> toggle gripper open (75%, cfg gripper_start) / closed (starts open)
    - keyboard R                             -> discard the episode and reset
    - keyboard S                             -> (with --record) episode succeeded: save it and reset (manual override)
    - keyboard 1 / 2 / 3                     -> GUI view: default / close on the target leaf / close from above
                                                (all look along +y, so the puck directions do not change)
The target leaf is covered in magenta dots in the GUI viewport (overlay only: not in the recorded camera images).
When the env's success check fires (both fingers on the target leaf, gripper closed, held 1 s), the episode is
saved automatically (with --record) and a new one starts.
With --record, an episode that reaches 20 s (the eval limit) is discarded and reset automatically.
Saved episodes: idle frames before the first motion are trimmed (5 kept); episodes with a black camera frame are rejected.

Each saved episode is one .npz in OUT_DIR, 30 Hz, frame t = what the robot saw (images, state) and the action sent at t:
    wrist, scene    (T, H, W, 3) uint8 (512x384 since 2026-12-07; was 256x256)
    state           (T, 14)  arm joints 6, gripper 1, EE xyz 3, EE quat wxyz 4 (arm base frame)
    action          (T, 8)   EE target xyz 3, quat wxyz 4, gripper 1 (arm base frame) = exactly what env.step got
    joint_targets   (T, 8)   arm 6 + finger 2 joint targets the IK produced for that action
    instruction, plant_pos (env-local), plant_quat (wxyz), target_leaf, fps

Usage:
    .\isaaclab.bat -p scripts\corn_v2\teleop_spacemouse.py --enable_cameras            (practice)
    .\isaaclab.bat -p scripts\corn_v2\teleop_spacemouse.py --enable_cameras --record   (record demos)
Remote SpaceMouse (plugged into the Mac you Remote Desktop from), carried over the Remote Desktop connection itself:
    on the Mac run spacemouse_mac_writer.py in a folder shared through the Windows App (folder redirection), then
    .\isaaclab.bat -p scripts\corn_v2\teleop_spacemouse.py --enable_cameras --remote_file \\tsclient\spacemouse\puck.json
    Keys G, R, S still go to the Isaac window through Remote Desktop.
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SpaceMouse teleop for Isaac-CornLeafGrasp-v2.")
parser.add_argument("--record", action="store_true", help="Save episodes marked successful with S.")
parser.add_argument("--out_dir", type=str, default="C:/IsaacLab/outputs/corn_v2/teleop_demos", help="Folder for saved episodes.")
parser.add_argument("--remote_file", type=str, default="",
                    help=r"Read the puck from this file, written by spacemouse_mac_writer.py (e.g. \\tsclient\spacemouse\puck.json).")
parser.add_argument("--only_leaf", type=str, default="",
                    help="Reset until the env's own target is this leaf (e.g. Leaf_003), so the instruction label stays right.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import json
import os
import threading
import time

import carb
import gymnasium as gym
import numpy as np
import omni.appwindow
import torch

from omni.kit.viewport.utility import get_active_viewport_window
from omni.ui import scene as sc
from isaacsim.core.utils.viewports import set_camera_view

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import normalize, quat_from_angle_axis, quat_mul
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import CornLeafGraspV2EnvCfg

DT = 1.0 / 30.0        # one env step
MAX_LIN_VEL = 0.15     # m/s at full puck deflection
MAX_ANG_VEL = 0.6      # rad/s at full puck deflection (and for the wrist buttons)
MAX_LEAD = 0.05        # m, how far the target may run ahead of the real EE
REMOTE_STALE = 0.25    # s; with --remote_file, no new message for this long counts as "puck released" (arm stops)
DEADBAND = 0.1         # puck readings below this (out of 1) are ignored
TILT_RATIO = 1.9       # tilt counts only when this many times bigger than the slide (slides gave up to 1.65, a real tilt 2.2)
AXIS_KEEP = 0.7        # translation axes weaker than this fraction of the strongest axis are dropped

# Recording
OUT_DIR = args_cli.out_dir
MAX_STEPS = 20 * 30    # 20 s at 30 Hz, same as the eval episode limit
KEEP_IDLE = 5          # frames kept before the first motion
BLACK_MEAN = 5.0       # a camera frame with mean pixel below this counts as black
START_DRIFT = 0.005    # m; if holding the start pose moves the EE more than this, the plant spawned into the arm

# GUI camera, fixed so that screen right = arm base +x and into the screen = arm base +y (towards the plant)
VIEW_EYE = (0.25, -1.3, 0.9)
VIEW_LOOKAT = (0.25, 0.3, 0.35)
# View presets (keys 1 / 2 / 3). All look along +y, so screen right stays +x and the puck directions still match.
# 2 and 3 are centred on the target leaf: eye = leaf mid-blade + offset (metres).
VIEW_CLOSE = (0.0, -0.55, 0.20)     # 2: close, from the side, slightly above
VIEW_HIGH = (0.0, -0.40, 0.45)      # 3: close, from higher up (looking down on the leaf)


# ── SpaceMouse reader (background thread) ─────────────────────────────────────
# Puck values are stored in the view frame: [right, forward (away from you), up], each about -1..1.
puck = {"lin": [0.0, 0.0, 0.0], "rot": [0.0, 0.0, 0.0], "buttons": 0}
last_msg = {"time": 0.0}   # --remote_file only: when the last fresh message arrived


def to_unit(lo, hi):
    # Two bytes -> signed 16-bit -> about -1..1 (same scaling as Isaac Lab's driver)
    x = lo | (hi << 8)
    if x >= 32768:
        x -= 65536
    return max(-1.0, min(1.0, x / 350.0))


def read_spacemouse():
    import hid   # only needed for the local USB SpaceMouse
    dev = hid.device()
    dev.open(0x256F, 0xC635)   # SpaceMouse Compact
    while True:
        d = dev.read(13)
        if not d:
            continue
        if d[0] == 1:            # translation; raw axes: d1-2 right, d3-4 towards you, d5-6 down
            puck["lin"] = [to_unit(d[1], d[2]), -to_unit(d[3], d[4]), -to_unit(d[5], d[6])]
        elif d[0] == 2:          # rotation, same axis order as translation (about right, forward, up)
            puck["rot"] = [to_unit(d[1], d[2]), -to_unit(d[3], d[4]), -to_unit(d[5], d[6])]
        elif d[0] == 3:          # buttons: bit 0 left, bit 1 right (0 when released)
            puck["buttons"] = d[1]


def poll_puck_file(path):
    # Re-read the file the Mac script keeps rewriting in place; a new "seq" means fresh data.
    # The file stays open: opening it each time costs several round trips to the Mac (~5 reads/s instead of ~80).
    last_seq = None
    n_fail = 0
    f = None
    while True:
        try:
            if f is None:
                f = open(path, "rb", buffering=0)   # unbuffered: every read goes to the Mac
            f.seek(0)
            msg = json.loads(f.read(200))
            n_fail = 0
            if msg["seq"] != last_seq:
                if last_msg["time"] == 0.0 or time.time() - last_msg["time"] > 1.0:
                    print(f"[REMOTE] SpaceMouse data arriving from {path}")
                last_seq = msg["seq"]
                puck["lin"], puck["rot"], puck["buttons"] = msg["lin"], msg["rot"], msg["buttons"]
                last_msg["time"] = time.time()
        except (OSError, ValueError, KeyError) as e:
            # Half-written file or link hiccup: keep the last value (the stale check stops the arm if it lasts).
            # If the file itself is gone (Mac script restarted, session reconnected), reopen it.
            if isinstance(e, OSError):
                if f is not None:
                    f.close()
                    f = None
                time.sleep(0.1)   # wait a little before reopening
            n_fail += 1
            if n_fail == 120:
                print(f"[REMOTE] cannot read {path} (is spacemouse_mac_writer.py running and the folder shared?)")
        time.sleep(1.0 / 120.0)


if args_cli.remote_file:
    threading.Thread(target=poll_puck_file, args=(args_cli.remote_file,), daemon=True).start()
else:
    threading.Thread(target=read_spacemouse, daemon=True).start()


# ── keyboard: G gripper, R reset ──────────────────────────────────────────────
keys = {"reset": False, "save": False, "gripper_closed": False, "view": 1, "view_changed": False}
VIEW_KEYS = {"KEY_1": 1, "KEY_2": 2, "KEY_3": 3, "NUMPAD_1": 1, "NUMPAD_2": 2, "NUMPAD_3": 3}


def on_key(event, *args):
    if event.type == carb.input.KeyboardEventType.KEY_PRESS:
        if event.input.name in VIEW_KEYS:
            keys["view"] = VIEW_KEYS[event.input.name]
            keys["view_changed"] = True
        if event.input.name == "R":
            keys["reset"] = True
        if event.input.name == "S":
            keys["save"] = True
        if event.input.name == "G":
            keys["gripper_closed"] = not keys["gripper_closed"]
            print("[TELEOP] gripper", "closed" if keys["gripper_closed"] else "open (75%)")
    return True


input_iface = carb.input.acquire_input_interface()
keyboard = omni.appwindow.get_default_app_window().get_keyboard()
key_sub = input_iface.subscribe_to_keyboard_events(keyboard, on_key)


# ── env ───────────────────────────────────────────────────────────────────────
env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0          # no time-outs while teleoperating; reset with R
env_cfg.viewer.eye = VIEW_EYE
env_cfg.viewer.lookat = VIEW_LOOKAT
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
device = raw_env.device


def new_buffer():
    # first_motion: index of the first step whose action differs from the first action (None until then)
    return {"wrist": [], "scene": [], "state": [], "action": [], "joint_targets": [], "first_motion": None}


def save_episode(buf):
    # Trim idle frames: find the first step whose action differs from the first action
    actions = np.stack(buf["action"])
    moved = np.where(np.abs(actions - actions[0]).max(axis=1) > 1e-6)[0]
    if len(moved) == 0:
        print("[RECORD] nothing happened in this episode, not saved")
        return
    start = max(0, moved[0] - KEEP_IDLE)
    wrist = np.stack(buf["wrist"])[start:]
    scene = np.stack(buf["scene"])[start:]

    # Reject the episode if any camera frame is black (intermittent renderer issue)
    n_black = int((wrist.mean(axis=(1, 2, 3)) < BLACK_MEAN).sum() + (scene.mean(axis=(1, 2, 3)) < BLACK_MEAN).sum())
    if n_black > 0:
        print(f"[RECORD] {n_black} black camera frames, episode rejected")
        return

    # Next free file name, never overwrite
    os.makedirs(OUT_DIR, exist_ok=True)
    index = 0
    while os.path.exists(f"{OUT_DIR}/episode_{index:04d}.npz"):
        index += 1
    path = f"{OUT_DIR}/episode_{index:04d}.npz"

    np.savez_compressed(
        path,
        wrist=wrist,
        scene=scene,
        state=np.stack(buf["state"])[start:],
        action=actions[start:],
        joint_targets=np.stack(buf["joint_targets"])[start:],
        fps=30,
        **buf["meta"],
    )
    print(f"[RECORD] saved {path}: {len(wrist)} frames ({len(wrist) / 30:.1f} s)")


# Target-leaf marker: magenta dots on the target leaf's surface, drawn as a viewport UI overlay (omni.ui.scene).
# Checked: the overlay is NOT in the wrist / scene camera images (debug_draw points were, so not used).
viewport = get_active_viewport_window()
with viewport.get_frame("target_marker"):
    marker_view = sc.SceneView()
    with marker_view.scene:
        marker = sc.Points([[0.0, 0.0, -10.0]], colors=[[1.0, 0.0, 1.0, 0.6]], sizes=[1.0])
viewport.viewport_api.add_scene_view(marker_view)


def mark_target_leaf():
    pts = raw_env.target_leaf_points_w()[0, ::4].cpu().numpy()     # every 4th surface point (~150 dots)
    marker.positions = [[float(v) for v in p] for p in pts]
    marker.colors = [[1.0, 0.0, 1.0, 0.6]] * len(pts)
    marker.sizes = [5.0] * len(pts)


def apply_view():
    # Point the GUI perspective camera at the chosen preset (and make it the viewport's camera again,
    # in case the viewport was switched to Front / Top)
    viewport.viewport_api.camera_path = "/OmniverseKit_Persp"
    if keys["view"] == 1:
        eye, lookat = VIEW_EYE, VIEW_LOOKAT
    else:
        leaf = raw_env.target_leaf_point_w()[0].cpu().numpy()
        offset = VIEW_CLOSE if keys["view"] == 2 else VIEW_HIGH
        eye, lookat = [float(leaf[i] + offset[i]) for i in range(3)], [float(v) for v in leaf]
    set_camera_view(eye=list(eye), target=list(lookat), camera_prim_path="/OmniverseKit_Persp")


def start_episode():
    global obs, buf
    # Reset until the random plant pose does not push the arm: hold the start pose a few steps and check the
    # EE did not move (a leaf spawned into the arm pushes it)
    for attempt in range(300):
        obs, _ = env.reset()
        # --only_leaf: skip plant poses where the env's target (first candidate for the instruction) is another leaf
        if args_cli.only_leaf and raw_env.LEAF_NAMES[raw_env._leaf_idx[0].item()] != args_cli.only_leaf:
            continue
        start = obs["policy"][:, 7:14].clone()
        hold = torch.cat([start, torch.full((1, 1), raw_env.cfg.gripper_start, device=device)], dim=-1)
        for _ in range(10):
            obs, _, _, _, _ = env.step(hold)
        drift = torch.norm(obs["policy"][0, 7:10] - start[0, 0:3]).item()
        if drift < START_DRIFT:
            break
        print(f"[TELEOP] plant spawned into the arm (EE pushed {drift * 100:.1f} cm), resampling")
    keys["gripper_closed"] = False
    buf = new_buffer()
    # Episode metadata, captured now: on success the env resets itself inside step(), so it cannot be read at save time
    buf["meta"] = {
        "instruction": raw_env.instructions[0],
        "plant_pos": (raw_env.corn_plant.data.root_pos_w[0] - raw_env.scene.env_origins[0]).cpu().numpy(),
        "plant_quat": raw_env.corn_plant.data.root_quat_w[0].cpu().numpy(),    # wxyz, for exact replay
        "target_leaf": raw_env.LEAF_NAMES[raw_env._leaf_idx[0].item()],
    }
    print(f"[TELEOP] new episode | instruction: {raw_env.instructions[0]} | target {buf['meta']['target_leaf']}")
    # Start the target at the current EE pose (state[7:14] = EE xyz + quat wxyz, base frame)
    if keys["view"] != 1:
        apply_view()      # re-aim the close view at the new target leaf
    return obs["policy"][0, 7:14].clone()


target = start_episode()
step_count = 0
if args_cli.record:
    print(f"[RECORD] recording to {OUT_DIR}: S = success (save + reset), R = discard + reset, 20 s limit")

while simulation_app.is_running():
    if keys["view_changed"]:
        keys["view_changed"] = False
        apply_view()
        print(f"[TELEOP] view {keys['view']} (1 default, 2 close on target leaf, 3 close from above)")
    if keys["reset"]:
        keys["reset"] = False
        if args_cli.record:
            print("[RECORD] episode discarded")
        target = start_episode()
    if keys["save"]:
        keys["save"] = False
        if args_cli.record:
            save_episode(buf)
            target = start_episode()
    # 20 s limit, counted from the first motion (idle frames before it are trimmed on save anyway)
    if args_cli.record and buf["first_motion"] is not None and len(buf["action"]) - buf["first_motion"] >= MAX_STEPS:
        print("[RECORD] 20 s limit reached, episode discarded")
        target = start_episode()

    lin_in = torch.tensor(puck["lin"], device=device)
    ang_in = torch.tensor(puck["rot"], device=device)
    buttons = puck["buttons"]
    # Remote: if the stream went quiet (network hiccup), treat the puck as released
    if args_cli.remote_file and time.time() - last_msg["time"] > REMOTE_STALE:
        lin_in, ang_in, buttons = lin_in * 0.0, ang_in * 0.0, 0
    lin_in = lin_in * (lin_in.abs() > DEADBAND)
    ang_in = ang_in * (ang_in.abs() > DEADBAND)

    # Sliding the cap also reads as a tilt about as big as the slide, but barely as a twist.
    # So: translation and twist always; tilt only when it is clearly bigger than the slide (then no translation).
    if ang_in[0:2].abs().max() > TILT_RATIO * lin_in.abs().max():
        lin_in = lin_in * 0.0
    else:
        ang_in[0:2] = 0.0
    # Sideways slides also press the cap down a bit: drop the weaker translation axes
    lin_in = lin_in * (lin_in.abs() >= AXIS_KEEP * lin_in.abs().max())

    # View frame (right, forward, up) = arm base frame (x, y, z) with the fixed GUI view above
    lin = lin_in * MAX_LIN_VEL * DT
    ang = ang_in * MAX_ANG_VEL * DT

    # Move the target position, but keep it within MAX_LEAD of the real EE
    ee_pos = obs["policy"][0, 7:10]
    target[0:3] = target[0:3] + lin
    lead = target[0:3] - ee_pos
    if torch.norm(lead) > MAX_LEAD:
        target[0:3] = ee_pos + lead / torch.norm(lead) * MAX_LEAD

    # Rotate the target about the arm base axes (twist / tilt)
    angle = torch.norm(ang)
    if angle > 1e-6:
        dq = quat_from_angle_axis(angle.unsqueeze(0), (ang / angle).unsqueeze(0))[0]
        target[3:7] = normalize(quat_mul(dq.unsqueeze(0), target[3:7].unsqueeze(0)))[0]

    # Side buttons: rotate about the gripper's own axis (EE local z), multiplied on the right
    wrist = 0.0
    if buttons == 1:
        wrist = MAX_ANG_VEL * DT
    if buttons == 2:
        wrist = -MAX_ANG_VEL * DT
    if wrist != 0.0:
        dq = quat_from_angle_axis(torch.tensor([wrist], device=device), torch.tensor([[0.0, 0.0, 1.0]], device=device))
        target[3:7] = normalize(quat_mul(target[3:7].unsqueeze(0), dq))[0]

    gripper = 1.0 if keys["gripper_closed"] else raw_env.cfg.gripper_start   # env: 0 open, 1 closed; G toggles 75% open / closed
    action = torch.cat([target, torch.tensor([gripper], device=device)]).unsqueeze(0)

    # Record what the robot sees now (images, state) together with the action sent now
    if args_cli.record:
        buf["wrist"].append(raw_env.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy())
        buf["scene"].append(raw_env.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy())
        buf["state"].append(obs["policy"][0].cpu().numpy())
        buf["action"].append(action[0].cpu().numpy())
        if buf["first_motion"] is None and np.abs(buf["action"][-1] - buf["action"][0]).max() > 1e-6:
            buf["first_motion"] = len(buf["action"]) - 1

    obs, _, terminated, _, _ = env.step(action)
    mark_target_leaf()     # redraw every step: the leaf bends and the target changes at reset

    # Joint targets the IK produced for this action (arm 6 + fingers 2)
    if args_cli.record:
        buf["joint_targets"].append(raw_env._joint_pos_targets[0].cpu().numpy())

    # The env's success check fired (grasp held 1 s). The env has already reset itself inside step(),
    # so save what was recorded up to here and start a fresh episode.
    if terminated.any():
        print("[TELEOP] success detected: grasp held 1 s")
        if args_cli.record:
            save_episode(buf)
        target = start_episode()
        continue

    # Debug: twice a second while the puck or a button is active, print the input and where the EE is
    step_count += 1
    if step_count % 15 == 0 and (lin_in.abs().max() > 0 or ang_in.abs().max() > 0 or wrist != 0.0):
        e = ee_pos.cpu().numpy().round(3)
        print(f"[PUCK] applied lin (right, fwd, up) {lin_in.cpu().numpy().round(2)} rot {ang_in.cpu().numpy().round(2)}"
              f" wrist {wrist:+.3f} | EE base frame x {e[0]:.3f} y {e[1]:.3f} z {e[2]:.3f}")

env.close()
simulation_app.close()
