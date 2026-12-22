"""
Runs a trained policy on the real Gen3 Lite: reads the two cameras and the arm state from ROS, asks the policy server
(sim/scripts/corn_v2/policy_server.py, in the conda env) for the next action, and turns the absolute EE pose target
into a Cartesian velocity command (P-control, speed-limited), at 30 Hz. Same messages as the sim eval
(scripted_expert.py --policy_port), so the policy cannot tell sim from real.

DRY RUN BY DEFAULT: computes and prints everything but sends nothing to the arm. Add --execute to move.
UNTESTED on the robot (written 2026-12-13 without ROS): follow docs/REAL_ROBOT_SETUP.md steps 6-10 in order.

    python3 robot/real_bridge.py --instruction lowest                  (dry run)
    python3 robot/real_bridge.py --instruction lowest --execute --max_lin 0.05

Frames: the policy's state and actions use the sim EE frame (kinova_arm_end_effector_link) in the arm base frame.
Kortex reports and moves its tool frame. robot/frame_calib.json (from sim_fk_check.py) holds the fixed offset:
    sim_EE = kortex_tool * offset,   kortex_tool_target = sim_EE_target * inv(offset)
"""

import argparse
import json
import os
import threading
import time
from multiprocessing.connection import Client

import numpy as np
import rospy

import kortex_ros as kr
from frames import pose_inv, pose_mul, quat_normalize, rotvec_between

HERE = os.path.dirname(os.path.abspath(__file__))
INSTRUCTIONS = {   # exactly the training wording (cornleaf_v2_sim_512_clean)
    "lowest": "grasp the lowest leaf, near the bottom of the plant",
    "highest": "grasp the highest leaf, near the top of the plant",
}
# EE targets are clamped to the range seen in the training actions (+/- 3 cm), arm base frame, metres
WS_MIN = np.array([-0.17, -0.17, 0.10])
WS_MAX = np.array([0.55, 0.42, 0.75])

parser = argparse.ArgumentParser()
parser.add_argument("--instruction", required=True, choices=["lowest", "highest"])
parser.add_argument("--execute", action="store_true", help="really move the arm (default: dry run)")
parser.add_argument("--robot_name", default="my_gen3_lite")
parser.add_argument("--wrist_topic", default="/camera/color/image_raw", help="D435 colour, 640x480")
parser.add_argument("--scene_topic", default="/scene_cam/image_raw", help="Spinel plate camera, 640x480")
parser.add_argument("--scene_image", default="",
                    help="no Spinel: send this fixed image as the scene camera (dry-run testing only; resized to 640x480)")
parser.add_argument("--wrist_rot180", action="store_true",
                    help="D435 mounted upside down on the front side plate: rotate its image 180 deg (2026-12-13 mount)")
parser.add_argument("--port", type=int, default=5600, help="policy_server.py port (localhost)")
parser.add_argument("--hz", type=float, default=30.0)
parser.add_argument("--episode_s", type=float, default=20.0)
parser.add_argument("--stop_after_close", type=float, default=0.0,
                    help="s: end the run once the gripper has stayed closed this long without reopening (0 = off)")
parser.add_argument("--still_stop_s", type=float, default=0.0,
                    help="s: end the run if the EE moved less than 1 cm over this long (0 = off)")
parser.add_argument("--gain", type=float, default=3.0, help="1/s: velocity = gain x pose error")
parser.add_argument("--max_lin", type=float, default=0.05, help="m/s speed limit (start slow; sim demos: median 0.05, p95 0.18 m/s)")
parser.add_argument("--max_ang_deg", type=float, default=30.0, help="deg/s rotation speed limit")
parser.add_argument("--max_reach", type=float, default=0.55,
                    help="m: cap on the Kortex tool target's horizontal distance from the arm base axis (training plant "
                         "range puts the stalk at <= ~0.51 m; trials 2-3 reached 0.46, trial 4 0.61 = arm stretched flat)")
parser.add_argument("--start_joints_deg", type=float, nargs=6, default=[-51.88, -108.57, -110.3, 56.36, -88.51, 3.15],
                    help="start pose the policy was trained from (default #39, as move_to_start.py --joints_deg)")
parser.add_argument("--start_tol_deg", type=float, default=2.0, help="refuse to start if any joint is further than this from the start pose")
parser.add_argument("--log_dir", default=os.path.join(HERE, "logs"))
args = parser.parse_args()

calib = json.load(open(os.path.join(HERE, "frame_calib.json")))
if not calib["pass"]:
    raise SystemExit("frame_calib.json did not pass the frame check: fix the frames first (step 7)")
OFF_P = np.array(calib["tool_to_sim_ee_pos_m"])
OFF_Q = quat_normalize(calib["tool_to_sim_ee_quat_wxyz"])
INV_P, INV_Q = pose_inv(OFF_P, OFF_Q)

rospy.init_node("cornleaf_policy_bridge", anonymous=True)
STATIC_SCENE = None
if args.scene_image:                     # stand-in scene image instead of the Spinel camera
    from PIL import Image as PILImage
    STATIC_SCENE = np.array(PILImage.open(args.scene_image).convert("RGB").resize((640, 480), PILImage.BILINEAR))
    print("[BRIDGE] NO SCENE CAMERA: sending the fixed image %s" % args.scene_image)
io = kr.start(args.robot_name, args.wrist_topic, None if args.scene_image else args.scene_topic)
kr.wait_for(["joints", "feedback", "wrist"] + ([] if args.scene_image else ["scene"]))


def sim_state():
    """14 floats as in training: 6 joints (rad), gripper 0..1, sim EE pos (m) + quat (w,x,y,z), arm base frame."""
    kp, kq, _ = kr.tool_pose()
    ep, eq = pose_mul(kp, kq, OFF_P, OFF_Q)
    return np.concatenate([kr.arm_joints_rad(), [kr.gripper_01()], ep, eq]).astype(np.float32), kp, kq


# The policy only saw episodes that started at the start pose (#39): check we are there (run move_to_start.py)
s, _, _ = sim_state()
joint_err = np.degrees(s[:6]) - np.array(args.start_joints_deg)
joint_err = (joint_err + 180) % 360 - 180          # wrap to -180..180 deg
print("[BRIDGE] joints vs start pose (deg): %s, worst %.2f" % (np.round(joint_err, 2), np.abs(joint_err).max()))
if np.abs(joint_err).max() > args.start_tol_deg:
    raise SystemExit("too far from the start pose: run move_to_start.py --joints_deg %s first"
                     % " ".join(str(j) for j in args.start_joints_deg))

conn = Client(("localhost", args.port), authkey=b"cornleaf")
conn.send("reset")
policy_info = conn.recv()
print("[BRIDGE] policy:", policy_info)
task = INSTRUCTIONS[args.instruction]
print("[BRIDGE] instruction: '%s' | %s | gain %.1f, max %.2f m/s, %.0f deg/s"
      % (task, "EXECUTE" if args.execute else "DRY RUN (nothing sent to the arm)", args.gain, args.max_lin, args.max_ang_deg))

# Two loops (the policy computes a new 50-step chunk every 15 steps, ~150 ms on the RTX 4000 Ada, maybe more on the
# 4060; a single loop would leave the last velocity command running during that pause):
#   policy thread: at most 30 Hz, sends the latest observation, stores the returned action as the current target
#   main loop:     exactly 30 Hz, P-control toward the current target (so a slow inference only delays the target)
SHARED = {"action": None, "error": None, "running": True}
LOCK = threading.Lock()
plog = {k: [] for k in ("t", "state", "action", "infer_ms")}      # policy thread log (one row per policy action)
clog = {k: [] for k in ("t", "target_kortex_pos", "lin", "ang")}  # control loop log (30 Hz)
frames = {"wrist": [], "scene": []}
t_start = time.time()


def policy_loop():
    period = 1.0 / args.hz
    next_t = time.time()
    n = 0
    try:
        while SHARED["running"]:
            s, _, _ = sim_state()
            wrist = kr.image_rgb("wrist")
            scene = STATIC_SCENE if STATIC_SCENE is not None else kr.image_rgb("scene")
            if args.wrist_rot180:                # upside-down mount: 180 deg turn = flip rows and columns
                wrist = np.ascontiguousarray(wrist[::-1, ::-1])
            if wrist.shape != (480, 640, 3) or scene.shape != (480, 640, 3):
                raise RuntimeError("camera size %s / %s, want 640x480" % (wrist.shape, scene.shape))
            t0 = time.time()
            conn.send({"wrist": wrist.tobytes(), "scene": scene.tobytes(), "image_shape": (480, 640, 3),
                       "state": s.tobytes(), "task": task})
            a = np.frombuffer(conn.recv(), dtype=np.float32).astype(np.float64)
            with LOCK:
                SHARED["action"] = a
            for k, v in (("t", time.time() - t_start), ("state", s), ("action", a), ("infer_ms", (time.time() - t0) * 1000)):
                plog[k].append(v)
            if n % 3 == 0:                       # images at 10 Hz in the log
                frames["wrist"].append(wrist)
                frames["scene"].append(scene)
            n += 1
            next_t += period                     # policy steps no faster than 30 Hz; after a slow chunk, carry on
            time.sleep(max(0.0, next_t - time.time()))
            if time.time() - next_t > period:
                next_t = time.time()
    except Exception as e:                       # noqa: BLE001  (any failure stops the arm in the main loop)
        SHARED["error"] = repr(e)


worker = threading.Thread(target=policy_loop, daemon=True)
worker.start()
gripper_sent = None
rate = rospy.Rate(args.hz)
step = 0
reason = "time limit"
n_reach_capped = 0
t_close_start = None                             # start of the current closed spell (for --stop_after_close)
ee_hist = []                                     # (t, EE position) for --still_stop_s
try:
    while not rospy.is_shutdown() and time.time() - t_start < args.episode_s:
        if SHARED["error"]:
            reason = "policy thread: " + SHARED["error"]
            break
        # Stale inputs = something is wrong: stop
        inputs = (("joints", 0.1), ("feedback", 0.1), ("wrist", 0.2)) + (() if args.scene_image else (("scene", 0.2),))
        stale = [n for n, lim in inputs if kr.age(n) > lim]
        if stale:
            reason = "stale input: %s" % stale
            break
        # Arm fault (e.g. a joint following error when pushing on the stalk): the arm is frozen, stop now
        fault = kr.arm_fault()
        if fault:
            reason = "ARM FAULT: " + fault
            break
        with LOCK:
            a = SHARED["action"]
        if a is None:                            # first action not there yet (first inference is slow)
            rate.sleep()
            continue
        _, kp, kq = sim_state()

        # Target: sim EE pose -> Kortex tool pose, clamped to the training workspace
        tp = np.clip(a[0:3], WS_MIN, WS_MAX)
        tq = quat_normalize(a[3:7])
        kt_p, kt_q = pose_mul(tp, tq, INV_P, INV_Q)
        reach = np.hypot(kt_p[0], kt_p[1])
        if reach > args.max_reach:               # real-robot reach cap (horizontal, about the arm base axis)
            kt_p = kt_p.copy()
            kt_p[:2] *= args.max_reach / reach
            n_reach_capped += 1

        # P-control in the base frame with speed limits
        lin = args.gain * (kt_p - kp)
        if np.linalg.norm(lin) > args.max_lin:
            lin = lin / np.linalg.norm(lin) * args.max_lin
        ang = args.gain * rotvec_between(kq, kt_q)
        max_ang = np.radians(args.max_ang_deg)
        if np.linalg.norm(ang) > max_ang:
            ang = ang / np.linalg.norm(ang) * max_ang

        # Gripper: closed above 0.5 (as in the sim eval), else 75 % open; sent only when it changes
        g = 1.0 if a[7] > 0.5 else 0.25
        if args.execute:
            kr.send_twist(io, lin, ang)
            if g != gripper_sent:
                kr.send_gripper(io, g)
        if g != gripper_sent:
            print("[BRIDGE] t %.2f s: gripper -> %.2f" % (time.time() - t_start, g))
            gripper_sent = g

        # Optional stop rules: some time after the first close, or when the arm has stopped moving
        now = time.time() - t_start
        if g == 1.0 and t_close_start is None:
            t_close_start = now
        if g != 1.0:                             # reopened: start counting again at the next close
            t_close_start = None
        if args.stop_after_close > 0 and t_close_start is not None and now - t_close_start >= args.stop_after_close:
            reason = "gripper held closed %.1f s (closed at %.1f s)" % (args.stop_after_close, t_close_start)
            break
        if args.still_stop_s > 0:
            ee_hist.append((now, kp.copy()))
            while ee_hist[0][0] < now - args.still_stop_s:
                ee_hist.pop(0)
            span = np.ptp(np.array([p for _, p in ee_hist]), axis=0)
            if now > args.still_stop_s + 2.0 and np.linalg.norm(span) < 0.01:
                reason = "EE moved < 1 cm in the last %.0f s" % args.still_stop_s
                break

        for k, v in (("t", time.time() - t_start), ("target_kortex_pos", kt_p), ("lin", lin), ("ang", ang)):
            clog[k].append(v)
        if step % 30 == 0:
            print("[BRIDGE] t %.1f s | target %s | EE->target %.1f cm | gripper cmd %.2f | policy steps %d, last infer %.0f ms"
                  % (time.time() - t_start, np.round(tp, 3), np.linalg.norm(kt_p - kp) * 100, a[7], len(plog["t"]),
                     plog["infer_ms"][-1] if plog["infer_ms"] else 0))
        step += 1
        rate.sleep()
except KeyboardInterrupt:
    reason = "Ctrl-C"
except Exception as e:                           # e.g. a gripper command refused by a faulted arm: keep the log
    reason = "ERROR: %r" % e
finally:
    SHARED["running"] = False
    if args.execute:
        kr.stop(io)
    print("[BRIDGE] stopped: %s after %d control steps, %d policy steps (%.1f s)"
          % (reason, step, len(plog["t"]), time.time() - t_start))
    print("[BRIDGE] reach cap %.2f m applied on %d of %d control steps" % (args.max_reach, n_reach_capped, step))
    worker.join(timeout=2.0)

try:
    label = input("Outcome? s = success (held 1 s, no stalk contact), f = fail, x = do not label > ").strip().lower()
except EOFError:                         # no keyboard attached: leave it unlabelled
    label = "x"
os.makedirs(args.log_dir, exist_ok=True)
name = time.strftime("%Y%m%d_%H%M%S") + "_%s_%s.npz" % (args.instruction, "exec" if args.execute else "dry")
np.savez_compressed(os.path.join(args.log_dir, name),
                    **{"policy_" + k: np.array(v) for k, v in plog.items()},
                    **{"control_" + k: np.array(v) for k, v in clog.items()},
                    wrist=np.array(frames["wrist"], dtype=np.uint8), scene=np.array(frames["scene"], dtype=np.uint8),
                    instruction=task, executed=args.execute, stop_reason=reason, label=label, n_reach_capped=n_reach_capped,
                    policy=policy_info, args=json.dumps(vars(args)))
print("[BRIDGE] saved", os.path.join(args.log_dir, name))
