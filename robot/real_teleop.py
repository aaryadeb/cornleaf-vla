"""
SpaceMouse teleop on the real Gen3 Lite, recording demos in the same format as the sim recorder
(sim/scripts/corn_v2/teleop_spacemouse.py), so real and sim episodes can be co-trained.

The puck moves an absolute EE target (sim EE frame, arm base frame, metres + quat wxyz). The arm follows it with the
SAME controller as robot/real_bridge.py (P-control on the Kortex Cartesian velocity, gain, speed limits, workspace
clamp, reach cap), so a recorded action means exactly what a policy action means on this robot.

DRY RUN BY DEFAULT: the target moves and is printed, nothing is sent to the arm. Add --execute to move.
Run it in your own terminal (it reads single key presses):

    python3 robot/real_teleop.py --wrist_rot180                 (dry run: check the puck directions)
    python3 robot/real_teleop.py --wrist_rot180 --execute       (record demos)

Needs: arm driver, D435 (rs_camera.launch), Spinel (usb_cam on /scene_cam/image_raw, 640x480), SpaceMouse on USB
(pip3 install --user hidapi). Base Protection Zone OFF (python3 robot/base_zone.py off), as for the bridge.
D435 infrared projector OFF (its dots show in the colour image up close; the sim has none): start the D435 with
enable_depth:=false (the projector only fires while depth streams). Cameras locked: python3 robot/camera_lock.py lock night

Keys (terminal):
    Enter   open the gripper fully, move to start pose #39 (joint move), set the gripper 75 % open, start a new demo
    i       switch the instruction for the next demo (it alternates lowest / highest by itself after each save)
    1 - 4   the plant was moved to this taped spot (new plant pose)      n   the plant was turned (new plant pose)
            After one lowest + one highest demo the script moves on to a new pose by itself and tells you to turn the plant.
    g       toggle the gripper: 75 % open <-> closed
    s       success: stop and save the demo (only press after the leaf was held 1 s, no stalk contact; dry run: never saves)
            then 1 - 9 = which leaf, counted from the bottom of the plant (0 = not sure)
    d       discard the demo (stops the arm)
    q       quit (stops the arm; an unsaved demo is discarded)
Puck (operator stands on the robot's RIGHT side, facing the plant, like the sim GUI view; change with --facing_deg):
    slide away / towards you -> EE towards / away from the plant;  slide right / left -> EE forward / back (robot)
    lift / press -> up / down;  twist -> rotate about the vertical;  clear tilt -> tilt;  side buttons -> wrist roll

Each saved demo is one .npz in --out_dir, 30 Hz, frame t = what the robot saw (images, state) and the action sent at t:
    wrist_jpg, scene_jpg (T,) JPEG bytes (quality 95) of the 640x480 RGB frames: wrist already turned 180 deg if
                         --wrist_rot180; scene = RAW Spinel (NOT undistorted: undistort later, after the calibration)
    state       (T, 14)  arm joints 6, gripper 1, EE xyz 3, EE quat wxyz 4 (sim EE frame, arm base frame), as in sim
    action      (T, 8)   EE target xyz 3, quat wxyz 4, gripper 1 (0.25 = 75 % open, 1 = closed), as in sim
    t, kortex_tool_pos, kortex_tool_quat, twist_lin, twist_ang, gripper_reading, joint_margin_deg  (T, ...) real-robot extras
    instruction, fps, start_joints_deg, plant_note, args, real=True, label="success"
    pose_id (plant pose number), spot (1-4), leaf_from_bottom, light, camera_settings (JSON, from camera_lock.py),
    close_s, pause_before_close_s, hold_s, n_closes (see close_stats)
Decode a frame: cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] (RGB).
"""

import argparse
import glob
import json
import os
import select
import subprocess
import sys
import termios
import threading
import time
import tty

import cv2
import numpy as np
import rospy

import kortex_ros as kr
from frames import pose_inv, pose_mul, quat_mul, quat_normalize, rotvec_between, wrap_angle

HERE = os.path.dirname(os.path.abspath(__file__))
INSTRUCTIONS = {   # exactly the training wording (cornleaf_v2_sim_512_clean, start39 dataset)
    "lowest": "grasp the lowest leaf, near the bottom of the plant",
    "highest": "grasp the highest leaf, near the top of the plant",
}
START_39_DEG = [-51.88, -108.57, -110.3, 56.36, -88.51, 3.15]   # start pose #39 (sim demos: cornleaf_v2_sim_512_start39_hold)
WS_MIN = np.array([-0.17, -0.17, 0.10])     # same workspace clamp as real_bridge.py (sim EE frame, arm base frame, m)
WS_MAX = np.array([0.55, 0.42, 0.75])
GRIPPER_OPEN = 0.25                          # sim scale: 0.25 = 75 % open, 1 = closed
# Real Gen3 Lite joint limits (deg, Kinova URDF, as move_to_start.py). Kortex stops ALL Cartesian motion when a joint
# reaches its limit (J3 at -150 deg stalled the arm 2026-12-17); the #39 sim demos stay >= 5 deg away.
REAL_LIMITS_DEG = np.array([153.55, 149.54, 149.54, 148.97, 144.96, 148.97])
LIMIT_WARN_DEG = 5.0

# Puck handling, as in the sim teleop
DEADBAND = 0.1          # puck readings below this (out of 1) are ignored
TILT_RATIO = 1.9        # tilt counts only when this many times bigger than the slide
AXIS_KEEP = 0.7         # translation axes weaker than this fraction of the strongest axis are dropped
MAX_LEAD = 0.05         # m, how far the target may run ahead of the real EE
KEEP_IDLE = 5           # frames kept before the first motion

parser = argparse.ArgumentParser()
parser.add_argument("--execute", action="store_true", help="really move the arm (default: dry run)")
parser.add_argument("--robot_name", default="my_gen3_lite")
parser.add_argument("--wrist_topic", default="/camera/color/image_raw")
parser.add_argument("--scene_topic", default="/scene_cam/image_raw")
parser.add_argument("--wrist_rot180", action="store_true", help="D435 mounted upside down: turn its image 180 deg")
parser.add_argument("--instruction", default="lowest", choices=["lowest", "highest"], help="instruction of the first demo")
parser.add_argument("--out_dir", default=os.path.join(HERE, "demos", "real_start39_wedge12"))
parser.add_argument("--plant_note", default="", help="free text saved with every demo (e.g. plant placement)")
parser.add_argument("--light", default="", help="lighting name saved with every demo, e.g. night or morning")
parser.add_argument("--spot", type=int, default=0, help="taped plant spot 1-4 (default: the last saved demo's)")
parser.add_argument("--pose", type=int, default=0, help="plant pose number (default: continue from the saved demos)")
parser.add_argument("--hz", type=float, default=30.0)
parser.add_argument("--max_s", type=float, default=30.0, help="s from the first motion; then the arm holds and you save or discard")
parser.add_argument("--puck_lin", type=float, default=0.08, help="m/s target speed at full puck deflection")
parser.add_argument("--puck_ang_deg", type=float, default=30.0, help="deg/s target rotation at full deflection (and side buttons)")
parser.add_argument("--facing_deg", type=float, default=90.0,
                    help="direction the operator faces, as an angle in the arm base frame (90 = +y = towards the plant)")
parser.add_argument("--gain", type=float, default=3.0, help="1/s, as real_bridge.py")
parser.add_argument("--max_lin", type=float, default=0.08, help="m/s controller speed limit")
parser.add_argument("--max_ang_deg", type=float, default=30.0, help="deg/s controller rotation limit")
parser.add_argument("--max_reach", type=float, default=0.55, help="m, horizontal reach cap, as real_bridge.py")
args = parser.parse_args()

calib = json.load(open(os.path.join(HERE, "frame_calib.json")))
OFF_P = np.array(calib["tool_to_sim_ee_pos_m"])
OFF_Q = quat_normalize(calib["tool_to_sim_ee_quat_wxyz"])
INV_P, INV_Q = pose_inv(OFF_P, OFF_Q)
START_RAD = np.radians(np.array(START_39_DEG))

# Operator view -> arm base frame: puck (right, forward, up) -> base (x, y, z)
f = np.radians(args.facing_deg)
fwd = np.array([np.cos(f), np.sin(f), 0.0])
right = np.array([np.sin(f), -np.cos(f), 0.0])
VIEW_TO_BASE = np.column_stack([right, fwd, [0.0, 0.0, 1.0]])


# ── SpaceMouse reader (background thread), same decoding as the sim teleop ──────
puck = {"lin": np.zeros(3), "rot": np.zeros(3), "buttons": 0, "thread": None}


def to_unit(lo, hi):
    x = lo | (hi << 8)
    if x >= 32768:
        x -= 65536
    return max(-1.0, min(1.0, x / 350.0))


def read_spacemouse(dev):
    while True:
        d = dev.read(13)
        if not d:
            continue
        if d[0] == 1:            # translation; raw axes: right, towards you, down
            puck["lin"] = np.array([to_unit(d[1], d[2]), -to_unit(d[3], d[4]), -to_unit(d[5], d[6])])
        elif d[0] == 2:          # rotation about the same axes
            puck["rot"] = np.array([to_unit(d[1], d[2]), -to_unit(d[3], d[4]), -to_unit(d[5], d[6])])
        elif d[0] == 3:          # buttons: bit 0 left, bit 1 right
            puck["buttons"] = d[1]


def open_spacemouse():
    import hid
    found = [d for d in hid.enumerate() if d["vendor_id"] == 0x256F]   # 3Dconnexion
    if not found:
        raise SystemExit("no 3Dconnexion SpaceMouse found on USB")
    dev = hid.device()
    dev.open(found[0]["vendor_id"], found[0]["product_id"])
    print("[TELEOP] SpaceMouse:", found[0]["product_string"])
    puck["thread"] = threading.Thread(target=read_spacemouse, args=(dev,), daemon=True)
    puck["thread"].start()


def puck_input():
    """Filtered puck: translation (right, fwd, up) and rotation, each about -1..1, plus buttons."""
    lin = puck["lin"] * (np.abs(puck["lin"]) > DEADBAND)
    rot = puck["rot"] * (np.abs(puck["rot"]) > DEADBAND)
    if np.abs(rot[0:2]).max() > TILT_RATIO * np.abs(lin).max():   # a clear tilt: no translation
        lin = lin * 0.0
    else:                                                         # otherwise only translation and twist
        rot = rot.copy()
        rot[0:2] = 0.0
    lin = lin * (np.abs(lin) >= AXIS_KEEP * np.abs(lin).max())    # drop the weaker translation axes
    return lin, rot, puck["buttons"]


def quat_from_rotvec(v):
    angle = np.linalg.norm(v)
    if angle < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0])
    axis = v / angle
    return np.concatenate([[np.cos(angle / 2)], np.sin(angle / 2) * axis])


# ── Keyboard: single key presses without Enter ─────────────────────────────────
def get_key(timeout=0.0):
    """One key from the terminal, or '' if none within timeout seconds."""
    r, _, _ = select.select([sys.stdin], [], [], timeout)
    return sys.stdin.read(1) if r else ""


# ── Robot helpers ─────────────────────────────────────────────────────────────
def sim_state():
    """14 floats as in training: 6 joints (rad), gripper 0..1, sim EE pos (m) + quat (w,x,y,z), arm base frame."""
    kp, kq, _ = kr.tool_pose()
    ep, eq = pose_mul(kp, kq, OFF_P, OFF_Q)
    return np.concatenate([kr.arm_joints_rad(), [kr.gripper_01()], ep, eq]).astype(np.float32), kp, kq


def clamp_target(tp, tq):
    """Workspace clamp + reach cap, exactly as real_bridge.py. Returns the sim target actually used and its Kortex pose."""
    tp = np.clip(tp, WS_MIN, WS_MAX)
    kt_p, kt_q = pose_mul(tp, tq, INV_P, INV_Q)
    reach = np.hypot(kt_p[0], kt_p[1])
    if reach > args.max_reach:
        kt_p = kt_p.copy()
        kt_p[:2] *= args.max_reach / reach
        tp, _ = pose_mul(kt_p, kt_q, OFF_P, OFF_Q)     # back to the sim frame, so the recorded action = what was sent
    return tp, kt_p, kt_q


def move_to_start(io):
    if not args.execute:
        print("[TELEOP] dry run: not moving to #39")
        return
    print("[TELEOP] opening the gripper fully (lets go of the leaf), then moving to start pose #39 ...")
    kr.send_gripper(io, 0.0)                      # fully open first, so the arm does not drag the plant on its way back
    time.sleep(1.5)
    kr.play_joints(io, START_RAD)
    t0 = time.time()
    while time.time() - t0 < 30 and not rospy.is_shutdown():
        if np.abs(wrap_angle(kr.arm_joints_rad() - START_RAD)).max() < np.radians(0.5):
            break
        time.sleep(0.1)
    kr.send_gripper(io, GRIPPER_OPEN)             # back to 75 % open, as every training demo starts
    t0 = time.time()
    while time.time() - t0 < 5 and abs(kr.gripper_01() - GRIPPER_OPEN) > 0.03:   # wait until it really is there
        time.sleep(0.1)
    time.sleep(0.3)
    print("[TELEOP] at #39, gripper reading %.2f" % kr.gripper_01())


def at_start():
    return np.degrees(np.abs(wrap_angle(kr.arm_joints_rad() - START_RAD)).max()) < 2.0


def close_stats(actions, state):
    """Seconds from the start to the first close, still time just before it (EE under 1 cm/s), hold after it, closes."""
    closed = actions[:, 7] > 0.5
    n_closes = int(np.sum(closed[1:] & ~closed[:-1]))
    if n_closes == 0:
        return 0.0, 0.0, 0.0, 0
    c = int(np.argmax(closed))
    ee = state[:, 7:10]
    still = 0
    while c - still - 6 >= 0 and np.linalg.norm(ee[c - still] - ee[c - still - 6]) < 0.01 * 6 / 30.0:
        still += 1
    return c / 30.0, still / 30.0, (len(closed) - c) / 30.0, n_closes


def save_demo(buf, instruction, plant):
    actions = np.array(buf["action"])
    moved = np.where(np.abs(actions - actions[0]).max(axis=1) > 1e-6)[0]
    if len(moved) == 0:
        print("[RECORD] nothing happened in this demo, not saved")
        return False
    start = max(0, moved[0] - KEEP_IDLE)
    os.makedirs(args.out_dir, exist_ok=True)
    index = 0
    while os.path.exists(os.path.join(args.out_dir, "episode_%04d.npz" % index)):
        index += 1
    path = os.path.join(args.out_dir, "episode_%04d.npz" % index)
    print("[RECORD] encoding %d frames ..." % (len(actions) - start))

    leaf = plant["leaf"]
    close_s, pause_s, hold_s, n_closes = close_stats(actions[start:], np.array(buf["state"][start:]))

    def jpgs(images):
        out = np.empty(len(images), dtype=object)
        for i, im in enumerate(images):
            out[i] = cv2.imencode(".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        return out

    np.savez_compressed(
        path,
        wrist_jpg=jpgs(buf["wrist"][start:]), scene_jpg=jpgs(buf["scene"][start:]),
        state=np.array(buf["state"][start:], dtype=np.float32), action=actions[start:].astype(np.float32),
        t=np.array(buf["t"][start:]), kortex_tool_pos=np.array(buf["kp"][start:]), kortex_tool_quat=np.array(buf["kq"][start:]),
        twist_lin=np.array(buf["lin"][start:]), twist_ang=np.array(buf["ang"][start:]),
        gripper_reading=np.array(buf["grip"][start:]),
        joint_margin_deg=np.array(buf["margin"][start:]),      # per frame: closest joint's distance to its real limit
        instruction=INSTRUCTIONS[instruction], fps=30, start_joints_deg=np.array(START_39_DEG), plant_note=args.plant_note,
        args=json.dumps(vars(args)), real=True, label="success",
        pose_id=plant["pose"], spot=plant["spot"], leaf_from_bottom=leaf, light=args.light,
        camera_settings=json.dumps(plant["cameras"]),
        close_s=close_s, pause_before_close_s=pause_s, hold_s=hold_s, n_closes=n_closes,
    )
    print("[RECORD] saved %s: %d frames (%.1f s), '%s'" % (path, len(actions) - start, (len(actions) - start) / 30.0, instruction))
    print("[RECORD] pose %d, spot %d, leaf %d | close at %.1f s, still before it %.1f s, hold %.1f s"
          % (plant["pose"], plant["spot"], leaf, close_s, pause_s, hold_s))
    if n_closes != 1:
        print("\a[RECORD] NOTE: %d closes in this demo (want exactly 1)" % n_closes)
    if pause_s > 0.3:
        print("\a[RECORD] NOTE: the gripper waited %.1f s before closing: close while still moving in" % pause_s)
    if close_s > 9:
        print("[RECORD] NOTE: slow, aim for a close at 5-7 s")
    if hold_s < 1.0:
        print("[RECORD] NOTE: short hold, keep it closed and still for 1-2 s")
    m = min(buf["margin"][start:])
    if m < LIMIT_WARN_DEG:
        print("[RECORD] NOTE: a joint came within %.1f deg of its limit in this demo (sim demos keep >= %.0f deg)" % (m, LIMIT_WARN_DEG))
    return True


def run_demo(io, instruction, plant):
    """One demo. Returns 'saved', 'discarded' or 'quit'."""
    s, _, _ = sim_state()
    tp, tq = s[7:10].astype(np.float64), quat_normalize(s[10:14])
    closed = False
    buf = {k: [] for k in ("wrist", "scene", "state", "action", "t", "kp", "kq", "lin", "ang", "grip", "margin")}
    last_limit_print = 0.0
    first_motion = None
    holding = False                     # after --max_s: arm holds, recording stopped, waiting for s / d
    dt = 1.0 / args.hz
    rate = rospy.Rate(args.hz)
    t0 = time.time()
    print("[TELEOP] demo: '%s' | %s | g gripper, s save, d discard, q quit"
          % (INSTRUCTIONS[instruction], "EXECUTE" if args.execute else "DRY RUN"))
    try:
        while not rospy.is_shutdown():
            key = get_key()
            if key in ("s", "d", "q"):
                if args.execute:
                    kr.stop(io)
                if key == "s" and not args.execute:
                    print("[TELEOP] dry run: nothing saved (the arm did not move, so it is not a demo)")
                    return "discarded"
                if key == "s":
                    print("[TELEOP] which leaf, counted from the bottom? 1-9 (0 = not sure, d = discard)")
                    answer = ""
                    while answer not in tuple("0123456789d"):
                        answer = get_key(timeout=None)
                    if answer == "d":
                        print("[TELEOP] demo discarded")
                        return "discarded"
                    plant["leaf"] = int(answer)
                    return "saved" if save_demo(buf, instruction, plant) else "discarded"
                print("[TELEOP] demo discarded")
                return "quit" if key == "q" else "discarded"
            if key == "g":
                closed = not closed
                print("[TELEOP] gripper", "CLOSED" if closed else "open (75 %)")
                if args.execute:
                    kr.send_gripper(io, 1.0 if closed else GRIPPER_OPEN)

            stale = [n for n, lim in (("joints", 0.1), ("feedback", 0.1), ("wrist", 0.2), ("scene", 0.2)) if kr.age(n) > lim]
            if stale:
                if args.execute:
                    kr.stop(io)
                print("[TELEOP] stale input %s: arm stopped, demo discarded" % stale)
                return "discarded"

            s, kp, kq = sim_state()
            ee = s[7:10].astype(np.float64)
            margins = REAL_LIMITS_DEG - np.abs(np.degrees(s[0:6]))       # s[0:6] = joints (rad), wrapped to (-pi, pi]
            j = int(np.argmin(margins))
            if margins[j] < LIMIT_WARN_DEG and time.time() - last_limit_print > 1.0:
                last_limit_print = time.time()
                print("\a[LIMIT] J%d %.1f deg from its limit: move the gripper away from the robot (toward the plant or up)"
                      % (j + 1, margins[j]))
            if holding:                 # time limit reached: keep the arm where it is, record nothing
                if args.execute:
                    kr.stop(io)
                rate.sleep()
                continue

            # Puck -> new target (velocity integration in the operator's view, mapped to the arm base frame)
            lin_in, rot_in, buttons = puck_input()
            if not puck["thread"].is_alive():              # SpaceMouse reader died (unplugged): stop
                if args.execute:
                    kr.stop(io)
                print("[TELEOP] SpaceMouse reader stopped (unplugged?): arm stopped, demo discarded")
                return "discarded"
            tp = tp + VIEW_TO_BASE @ lin_in * args.puck_lin * dt
            lead = tp - ee
            if np.linalg.norm(lead) > MAX_LEAD:
                tp = ee + lead / np.linalg.norm(lead) * MAX_LEAD
            rot_base = VIEW_TO_BASE @ rot_in * np.radians(args.puck_ang_deg) * dt
            tq = quat_normalize(quat_mul(quat_from_rotvec(rot_base), tq))            # about the base axes
            roll = {1: 1.0, 2: -1.0}.get(buttons, 0.0) * np.radians(args.puck_ang_deg) * dt
            if roll:
                tq = quat_normalize(quat_mul(tq, quat_from_rotvec(np.array([0.0, 0.0, roll]))))  # about the gripper axis
            tp, kt_p, kt_q = clamp_target(tp, tq)

            # Same P-control as real_bridge.py
            lin = args.gain * (kt_p - kp)
            if np.linalg.norm(lin) > args.max_lin:
                lin = lin / np.linalg.norm(lin) * args.max_lin
            ang = args.gain * rotvec_between(kq, kt_q)
            if np.linalg.norm(ang) > np.radians(args.max_ang_deg):
                ang = ang / np.linalg.norm(ang) * np.radians(args.max_ang_deg)
            if args.execute:
                kr.send_twist(io, lin, ang)

            # Record what the robot sees now (images, state) with the action sent now
            action = np.concatenate([tp, tq, [1.0 if closed else GRIPPER_OPEN]])
            wrist = kr.image_rgb("wrist")
            if args.wrist_rot180:
                wrist = np.ascontiguousarray(wrist[::-1, ::-1])
            scene = kr.image_rgb("scene")
            for k, v in (("wrist", wrist), ("scene", scene), ("state", s), ("action", action), ("t", time.time() - t0),
                         ("kp", kp), ("kq", kq), ("lin", lin), ("ang", ang), ("grip", kr.gripper_01()),
                         ("margin", float(margins[j]))):
                buf[k].append(v)
            if first_motion is None and np.abs(action - buf["action"][0]).max() > 1e-6:
                first_motion = len(buf["action"]) - 1
            if first_motion is not None and (len(buf["action"]) - first_motion) * dt >= args.max_s:
                holding = True
                print("[TELEOP] %.0f s limit: arm holds, recording stopped. s = save anyway, d = discard" % args.max_s)
            if len(buf["action"]) % 15 == 0 and (np.abs(lin_in).max() > 0 or np.abs(rot_in).max() > 0 or roll):
                print("[PUCK] (right, fwd, up) %s rot %s | EE %s | target %s"
                      % (np.round(lin_in, 2), np.round(rot_in, 2), np.round(ee, 3), np.round(tp, 3)))
            rate.sleep()
    except Exception:
        if args.execute:
            kr.stop(io)
        raise
    return "quit"


def saved_demos():
    """(pose_id, spot, instruction) of every demo already in --out_dir, in order."""
    demos = []
    for path in sorted(glob.glob(os.path.join(args.out_dir, "episode_*.npz"))):
        d = np.load(path, allow_pickle=True)
        demos.append((int(d["pose_id"]), int(d["spot"]), "lowest" if "lowest" in str(d["instruction"]) else "highest"))
    return demos


def locked_cameras():
    """The values saved by camera_lock.py, after checking that both cameras still have them."""
    r = subprocess.run([sys.executable, os.path.join(HERE, "camera_lock.py"), "check"], stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, universal_newlines=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        if args.execute:
            raise SystemExit("cameras are not locked: python3 robot/camera_lock.py lock <light>  (or: apply)")
        return {}
    return json.load(open(os.path.join(HERE, "camera_settings", "current.json")))


def main():
    rospy.init_node("cornleaf_real_teleop", anonymous=True)
    io = kr.start(args.robot_name, args.wrist_topic, args.scene_topic)
    kr.wait_for(["joints", "feedback", "wrist", "scene"])
    for name in ("wrist", "scene"):
        shape = kr.image_rgb(name).shape
        if shape != (480, 640, 3):
            raise SystemExit("%s camera is %s, want 640x480" % (name, shape))
    open_spacemouse()
    if not args.wrist_rot180:
        print("[TELEOP] WARNING: no --wrist_rot180; the current D435 mount needs it")
    plant = {"pose": 1, "spot": 1, "leaf": 0, "cameras": locked_cameras()}
    if not args.light:
        args.light = plant["cameras"].get("light", "")
    instruction = args.instruction
    done = saved_demos()                         # continue where the last session stopped
    if done:
        plant["pose"], plant["spot"] = done[-1][0], done[-1][1]
        if len(set(d[2] for d in done if d[0] == plant["pose"])) == 2:
            plant["pose"] += 1
        else:
            instruction = "highest" if done[-1][2] == "lowest" else "lowest"
    plant["pose"] = args.pose or plant["pose"]
    plant["spot"] = args.spot or plant["spot"]
    n_saved = 0
    is_tty = sys.stdin.isatty()                  # keys may also come from a pipe (e.g. a FIFO written by another program)
    if is_tty:
        old = termios.tcgetattr(sys.stdin)
        tty.setcbreak(sys.stdin.fileno())     # single key presses, no Enter needed (restored at the end)
    try:
        while not rospy.is_shutdown():
            print("\n[TELEOP] %d saved (%d in the folder). Next: '%s', plant pose %d, spot %d"
                  % (n_saved, len(done), instruction, plant["pose"], plant["spot"]))
            print("         Enter = go to #39 and start | i = switch instruction | n = plant turned | 1-4 = plant moved to spot | q = quit")
            key = get_key(timeout=None)
            if key == "q":
                break
            if key == "i":
                instruction = "highest" if instruction == "lowest" else "lowest"
                continue
            if key in ("n", "1", "2", "3", "4"):
                if any(d[0] == plant["pose"] for d in done):     # this pose already has a demo: start a new one
                    plant["pose"] += 1
                if key != "n":
                    plant["spot"] = int(key)
                continue
            if key not in ("\n", "\r"):
                continue
            move_to_start(io)
            if args.execute and not at_start():
                print("[TELEOP] not at #39 (> 2 deg off): demo not started")
                continue
            result = run_demo(io, instruction, plant)
            if result == "saved":
                n_saved += 1
                done.append((plant["pose"], plant["spot"], instruction))
                instruction = "highest" if instruction == "lowest" else "lowest"    # alternate, as planned
                if len(set(d[2] for d in done if d[0] == plant["pose"])) == 2:
                    plant["pose"] += 1
                    turns = len(set(d[0] for d in done if d[1] == plant["spot"]))
                    print("\a[TELEOP] pose done: TURN THE PLANT about 45 degrees (%d poses at spot %d)" % (turns, plant["spot"]))
                    if turns >= 8:
                        print("[TELEOP] full circle at this spot: move the plant to the next taped spot and press its number")
            if result == "quit":
                break
    finally:
        if args.execute:
            kr.stop(io)
        if is_tty:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)
        print("[TELEOP] done: %d demos saved in %s" % (n_saved, args.out_dir))


if __name__ == "__main__":
    main()
