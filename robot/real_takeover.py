"""
Correction demos (DAgger style): the policy drives the arm from #39; when it goes wrong the operator touches the
SpaceMouse, takes over at once and finishes the grasp. Training uses the demo from the takeover on (takeover_frame).

Puck, start pose, cameras, clamps and demo format are the recorder's own (real_teleop.py is imported), and the policy part
follows real_bridge.py. All real_teleop.py options work here too (--execute, --wrist_rot180, --light, --out_dir, ...).

    policy server first (conda env lerobot061), as for real_bridge.py, with --latch 3
    python3 robot/real_takeover.py --wrist_rot180                              (dry run: nothing is sent to the arm)
    python3 robot/real_takeover.py --wrist_rot180 --execute --light night

Keys:
    Enter   open the gripper, move to #39, let the POLICY drive        i   (before Enter) switch lowest / highest
    puck    take over: the policy stops at once, the arm is yours      t   take over without moving (the arm holds still)
    g       toggle the gripper (while the policy drives: takes over too, e.g. to reopen after a missed close)
    s       leaf held 1-2 s: save the correction (ignored while the gripper is open). Without a takeover: counted as a policy success, no demo saved
    d       discard (same instruction again)                           q   quit
The policy never gets the arm back within a run. After s the instruction alternates.

Saved: the npz of real_teleop.py for the last --keep_policy_s seconds of the policy + the whole correction, plus
    takeover_frame   first frame driven by the operator: START TRAINING HERE. The frames before show the policy's mistake
    policy, takeover_s (s after the policy started), correction=True
Differences to a clean demo: it does not start at #39, and the gripper may be closed at takeover_frame and reopen later.
Every run (policy success / corrected / discarded) is one line in <out_dir>/runs.csv.
"""

import argparse
import json
import os
import sys
import threading
import time
from multiprocessing.connection import Client

import cv2
import numpy as np
import rospy

parser = argparse.ArgumentParser(epilog="All options of real_teleop.py work here too.")
parser.add_argument("--port", type=int, default=5600, help="policy_server.py port (localhost)")
parser.add_argument("--policy_s", type=float, default=60.0, help="s the policy may drive; then the arm holds and waits for you")
parser.add_argument("--policy_max_lin", type=float, default=0.05, help="m/s speed limit while the policy drives (as real_bridge.py)")
parser.add_argument("--keep_policy_s", type=float, default=10.0, help="s of policy driving kept before the takeover")
mine, rest = parser.parse_known_args()
if not any(a.startswith("--out_dir") for a in rest):
    rest += ["--out_dir", os.path.join(os.path.dirname(os.path.abspath(__file__)), "demos", "corrections_round1")]
sys.argv = [sys.argv[0]] + rest            # real_teleop.py reads its own options from here when it is imported

import kortex_ros as kr                    # noqa: E402
import real_teleop as rt                   # noqa: E402
from frames import quat_mul, quat_normalize, rotvec_between    # noqa: E402

args = rt.args
KEYS = ("wrist", "scene", "state", "action", "t", "kp", "kq", "lin", "ang", "grip", "margin")


def jpg(image):
    return cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()


def pictures():
    wrist = kr.image_rgb("wrist")
    if args.wrist_rot180:
        wrist = np.ascontiguousarray(wrist[::-1, ::-1])
    return wrist, kr.image_rgb("scene")


def policy_loop(conn, task, shared):
    """Background thread: latest observation -> policy -> shared['action'], at most 30 Hz, until shared['run'] is False."""
    try:
        while shared["run"]:
            t0 = time.time()
            s, _, _ = rt.sim_state()
            wrist, scene = pictures()
            conn.send({"wrist": wrist.tobytes(), "scene": scene.tobytes(), "image_shape": (480, 640, 3),
                       "state": s.tobytes(), "task": task})
            shared["action"] = np.frombuffer(conn.recv(), dtype=np.float32).astype(np.float64)
            time.sleep(max(0.0, 1.0 / args.hz - (time.time() - t0)))
    except Exception as e:                 # any failure stops the arm in the main loop
        shared["error"] = repr(e)


def drive(io, tp, tq, kp, kq, max_lin):
    """One step of the recorder's / bridge's P-control. Returns the clamped target and the velocities."""
    tp, kt_p, kt_q = rt.clamp_target(tp, tq)
    lin = args.gain * (kt_p - kp)
    if np.linalg.norm(lin) > max_lin:
        lin = lin / np.linalg.norm(lin) * max_lin
    ang = args.gain * rotvec_between(kq, kt_q)
    if np.linalg.norm(ang) > np.radians(args.max_ang_deg):
        ang = ang / np.linalg.norm(ang) * np.radians(args.max_ang_deg)
    if args.execute:
        kr.send_twist(io, lin, ang)
    return tp, lin, ang


def run(io, conn, instruction, policy, cameras):
    """One run. Returns (result, takeover time in s or None); result: policy success / corrected / discarded / quit."""
    conn.send("reset")
    conn.recv()
    shared = {"action": None, "error": None, "run": True}
    worker = threading.Thread(target=policy_loop, args=(conn, rt.INSTRUCTIONS[instruction], shared), daemon=True)
    buf = {k: [] for k in KEYS}
    human = False                          # who drives
    first = None                           # index in buf of the operator's first frame
    takeover_s = None
    tp = tq = None                         # operator's target
    closed = False                         # last gripper command
    touched = 0                            # control steps in a row with the puck deflected
    holding = False                        # operator's time is up: arm holds, nothing recorded
    last_limit_print = 0.0
    dt = 1.0 / args.hz
    rate = rospy.Rate(args.hz)
    print("\n[RUN] the POLICY drives: '%s' | %s | touch the puck (or t) to take over, s = policy did it, d = discard"
          % (rt.INSTRUCTIONS[instruction], "EXECUTE" if args.execute else "DRY RUN"))
    worker.start()
    t0 = time.time()
    try:
        while not rospy.is_shutdown():
            key = rt.get_key()
            if key == "s" and not closed:
                print("\a[RUN] the gripper is OPEN, so this is no grasp: s ignored (g = close it, d = discard)")
                key = ""
            if key in ("s", "d", "q"):
                if args.execute:
                    kr.stop(io)
                if key == "q":
                    return "quit", takeover_s
                if key == "d":
                    print("[RUN] discarded")
                    return "discarded", takeover_s
                if not human:
                    return "policy success", None
                if not args.execute:
                    print("[RUN] dry run: nothing saved")
                    return "discarded", takeover_s
                if first is None:
                    print("[RUN] you took over but did not move or grasp: nothing saved")
                    return "discarded", takeover_s
                save(buf, first, takeover_s, instruction, policy, cameras)
                return "corrected", takeover_s

            # Anything wrong with the inputs or the arm: stop
            stale = [n for n, lim in (("joints", 0.1), ("feedback", 0.1), ("wrist", 0.2), ("scene", 0.2)) if kr.age(n) > lim]
            problem = "stale input %s" % stale if stale else kr.arm_fault()
            if not human and shared["error"]:
                problem = "policy: " + shared["error"]
            if not rt.puck["thread"].is_alive():
                problem = "SpaceMouse stopped (unplugged?)"
            if problem:
                if args.execute:
                    kr.stop(io)
                print("\a[RUN] %s: arm stopped, run discarded" % problem)
                return "discarded", takeover_s

            s, kp, kq = rt.sim_state()
            ee = s[7:10].astype(np.float64)
            now = time.time() - t0

            # Take over? Puck deflected for 2 steps in a row (one stray reading does not count), t, g, or policy time up
            lin_in, rot_in, buttons = rt.puck_input()
            moving = np.abs(lin_in).max() > 0 or np.abs(rot_in).max() > 0 or buttons in (1, 2)
            touched = touched + 1 if moving else 0
            if not human and (touched >= 2 or key in ("t", "g") or now > mine.policy_s):
                human = True
                shared["run"] = False
                takeover_s = now
                tp, tq = ee.copy(), quat_normalize(s[10:14].astype(np.float64))     # start from where the arm is: no jump
                print("\a[RUN] YOU HAVE THE ARM (%.1f s%s) | gripper is %s | g gripper, s save, d discard"
                      % (now, ", policy time is up" if now > mine.policy_s else "", "CLOSED" if closed else "open"))

            if not human:                  # ---- policy drives
                a = shared["action"]
                if a is None:              # first inference is slow
                    rate.sleep()
                    continue
                want = bool(a[7] > 0.5)
                target_p, target_q, max_lin = a[0:3], quat_normalize(a[3:7]), mine.policy_max_lin
            else:                          # ---- operator drives, exactly as in real_teleop.py
                if holding:
                    if args.execute:
                        kr.stop(io)
                    rate.sleep()
                    continue
                want = (not closed) if key == "g" else closed
                tp = tp + rt.VIEW_TO_BASE @ lin_in * args.puck_lin * dt
                lead = tp - ee
                if np.linalg.norm(lead) > rt.MAX_LEAD:
                    tp = ee + lead / np.linalg.norm(lead) * rt.MAX_LEAD
                rot_base = rt.VIEW_TO_BASE @ rot_in * np.radians(args.puck_ang_deg) * dt
                tq = quat_normalize(quat_mul(rt.quat_from_rotvec(rot_base), tq))
                roll = {1: 1.0, 2: -1.0}.get(buttons, 0.0) * np.radians(args.puck_ang_deg) * dt
                if roll:
                    tq = quat_normalize(quat_mul(tq, rt.quat_from_rotvec(np.array([0.0, 0.0, roll]))))
                target_p, target_q, max_lin = tp, tq, args.max_lin

            if want != closed:
                closed = want
                print("[RUN] gripper", "CLOSED" if closed else "open (75 %)")
                if args.execute:
                    kr.send_gripper(io, 1.0 if closed else rt.GRIPPER_OPEN)
            target_p, lin, ang = drive(io, target_p, target_q, kp, kq, max_lin)
            if human:
                tp = target_p

            margins = rt.REAL_LIMITS_DEG - np.abs(np.degrees(s[0:6]))
            j = int(np.argmin(margins))
            if margins[j] < rt.LIMIT_WARN_DEG and time.time() - last_limit_print > 1.0:
                last_limit_print = time.time()
                print("\a[LIMIT] J%d %.1f deg from its limit" % (j + 1, margins[j]))

            # Record: always while the policy drives, for the operator from the first puck motion or gripper key on
            if human and first is None and (moving or key == "g"):
                first = len(buf["t"])
            if not human or first is not None:
                wrist, scene = pictures()
                action = np.concatenate([target_p, target_q, [1.0 if closed else rt.GRIPPER_OPEN]])
                for k, v in zip(KEYS, (jpg(wrist), jpg(scene), s, action, now, kp, kq, lin, ang, kr.gripper_01(), float(margins[j]))):
                    buf[k].append(v)
            if not human and len(buf["t"]) > mine.keep_policy_s * args.hz:
                for k in KEYS:
                    buf[k].pop(0)          # only the last seconds of the policy are kept
            if first is not None and (len(buf["t"]) - first) * dt >= args.max_s:
                holding = True
                print("\a[RUN] %.0f s limit: arm holds, recording stopped. s = save anyway, d = discard" % args.max_s)
            rate.sleep()
        return "quit", takeover_s
    finally:                               # also on Ctrl-C or an error
        if args.execute:
            kr.stop(io)
        shared["run"] = False
        worker.join(timeout=5.0)           # its last answer must be read before the next "reset"


def save(buf, first, takeover_s, instruction, policy, cameras):
    os.makedirs(args.out_dir, exist_ok=True)
    index = 0
    while os.path.exists(os.path.join(args.out_dir, "episode_%04d.npz" % index)):
        index += 1
    path = os.path.join(args.out_dir, "episode_%04d.npz" % index)
    action, state = np.array(buf["action"], dtype=np.float32), np.array(buf["state"], dtype=np.float32)

    # The last close is the grasp (the gripper may have been closed by the policy, and reopened)
    shut = action[:, 7] > 0.5
    open_frames = np.where(~shut[first:])[0]
    last_close = first + (open_frames[-1] + 1 if len(open_frames) else 0)
    hold_s = (len(shut) - last_close) / args.hz
    n_closes = int(np.sum(shut[first + 1:] & ~shut[first:-1]))
    before = np.where(shut[:last_close])[0]                      # frames since the last reopening: still time before the grasp
    opened = max(first, before[-1] + 1 if len(before) else 0)
    _, pause_s, _, _ = rt.close_stats(action[opened:], state[opened:])

    def objects(jpgs):
        out = np.empty(len(jpgs), dtype=object)
        out[:] = jpgs
        return out

    np.savez_compressed(
        path, wrist_jpg=objects(buf["wrist"]), scene_jpg=objects(buf["scene"]), state=state, action=action,
        t=np.array(buf["t"]), kortex_tool_pos=np.array(buf["kp"]), kortex_tool_quat=np.array(buf["kq"]),
        twist_lin=np.array(buf["lin"]), twist_ang=np.array(buf["ang"]), gripper_reading=np.array(buf["grip"]),
        joint_margin_deg=np.array(buf["margin"]), instruction=rt.INSTRUCTIONS[instruction], fps=30,
        start_joints_deg=np.array(rt.START_39_DEG), plant_note=args.plant_note,
        args=json.dumps(dict(vars(args), **vars(mine))), real=True, label="success", light=args.light,
        camera_settings=json.dumps(cameras), close_s=(last_close - first) / args.hz, hold_s=hold_s, n_closes=n_closes,
        pause_before_close_s=pause_s,
        takeover_frame=first, takeover_s=takeover_s, policy=policy, correction=True,
    )
    print("[RECORD] saved %s: %d policy + %d correction frames, '%s', hold %.1f s"
          % (path, first, len(shut) - first, instruction, hold_s))
    if pause_s > 0.3:
        print("\a[RECORD] NOTE: the gripper waited %.1f s before closing: close while still moving in" % pause_s)
    if hold_s < 2.0:
        print("[RECORD] NOTE: short hold, count one after the gripper has shut, then s")


def main():
    rospy.init_node("cornleaf_real_takeover", anonymous=True)
    io = kr.start(args.robot_name, args.wrist_topic, args.scene_topic)
    kr.wait_for(["joints", "feedback", "wrist", "scene"])
    for name in ("wrist", "scene"):
        if kr.image_rgb(name).shape != (480, 640, 3):
            raise SystemExit("%s camera is %s, want 640x480" % (name, kr.image_rgb(name).shape))
    rt.open_spacemouse()
    if not args.wrist_rot180:
        print("[RUN] WARNING: no --wrist_rot180; the current D435 mount needs it")
    conn = Client(("localhost", mine.port), authkey=b"cornleaf")
    conn.send("reset")
    policy = conn.recv()
    print("[RUN] policy:", policy)
    cameras = rt.cameras_to_auto()
    instruction = args.instruction
    count = {"policy success": 0, "corrected": 0, "discarded": 0}
    is_tty = sys.stdin.isatty()
    if is_tty:
        old = rt.termios.tcgetattr(sys.stdin)
        rt.tty.setcbreak(sys.stdin.fileno())
    try:
        while not rospy.is_shutdown():
            print("\n[RUN] policy successes %d, corrected %d, discarded %d. NEXT: '%s'. Enter = go, i = switch instruction, q = quit"
                  % (count["policy success"], count["corrected"], count["discarded"], instruction.upper()))
            key = rt.get_key(timeout=None)
            if key == "q":
                break
            if key == "i":
                instruction = "highest" if instruction == "lowest" else "lowest"
            if key not in ("\n", "\r"):
                continue
            rt.move_to_start(io)
            if args.execute and not rt.at_start():
                print("[RUN] not at #39 (> 2 deg off): not started")
                continue
            result, takeover_s = run(io, conn, instruction, policy, cameras)
            if result == "quit":
                break
            count[result] += 1
            if args.execute:
                os.makedirs(args.out_dir, exist_ok=True)
                with open(os.path.join(args.out_dir, "runs.csv"), "a") as f:
                    f.write("%s,%s,%s,%s,%s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), instruction, result,
                                                  "" if takeover_s is None else "%.1f" % takeover_s, policy))
            if result != "discarded":
                instruction = "highest" if instruction == "lowest" else "lowest"
    finally:
        if args.execute:
            kr.stop(io)
        if is_tty:
            rt.termios.tcsetattr(sys.stdin, rt.termios.TCSADRAIN, old)
        print("[RUN] done:", count)


if __name__ == "__main__":
    main()
