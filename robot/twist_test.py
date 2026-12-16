"""
Step 9 of docs/REAL_ROBOT_SETUP.md: check the velocity commands BEFORE the policy drives the arm. Uses the same
P-control as real_bridge.py to reach three small targets from the current pose (Kortex tool frame, arm base frame):
    1) 3 cm up (+z)    2) back down    3) a 10 deg turn about the base z axis, then back
and prints the remaining error. If the arm moves the wrong way, too fast, or the error does not shrink: Ctrl-C (it
stops the arm), and check the Twist units / Euler convention in kortex_ros.py and frames.py.

    python3 robot/twist_test.py --robot_name my_gen3_lite
"""

import argparse
import time

import numpy as np
import rospy

import kortex_ros as kr
from frames import quat_mul, quat_normalize, rotvec_between

parser = argparse.ArgumentParser()
parser.add_argument("--robot_name", default="my_gen3_lite")
parser.add_argument("--gain", type=float, default=3.0)
parser.add_argument("--max_lin", type=float, default=0.03)
parser.add_argument("--max_ang_deg", type=float, default=10.0)
args = parser.parse_args()

rospy.init_node("twist_test", anonymous=True)
io = kr.start(args.robot_name)
kr.wait_for(["joints", "feedback"])


def go(target_p, target_q, seconds=5.0):
    rate = rospy.Rate(30)
    t0 = time.time()
    while time.time() - t0 < seconds and not rospy.is_shutdown():
        p, q, _ = kr.tool_pose()
        lin = args.gain * (target_p - p)
        if np.linalg.norm(lin) > args.max_lin:
            lin = lin / np.linalg.norm(lin) * args.max_lin
        ang = args.gain * rotvec_between(q, target_q)
        if np.linalg.norm(ang) > np.radians(args.max_ang_deg):
            ang = ang / np.linalg.norm(ang) * np.radians(args.max_ang_deg)
        kr.send_twist(io, lin, ang)
        rate.sleep()
    kr.stop(io)
    time.sleep(0.5)
    p, q, _ = kr.tool_pose()
    print("   remaining error: %.2f cm, %.2f deg" % (np.linalg.norm(target_p - p) * 100,
                                                     np.degrees(np.linalg.norm(rotvec_between(q, target_q)))))


p0, q0, _ = kr.tool_pose()
print("start tool pose:", np.round(p0, 4), np.round(q0, 4))
# Gen3 Lite joint limits (deg, Kinova URDF gen3_lite_macro.xacro). Near a limit Kortex slows or refuses Cartesian moves.
REAL_LIMITS_DEG = [153.55, 149.54, 149.54, 148.97, 144.96, 148.97]
joints_deg = np.degrees(kr.arm_joints_rad())
joints_deg = (joints_deg + 180.0) % 360.0 - 180.0          # Kortex may report 0..360: show -180..180
print("joint   angle (deg)   margin to real limit (deg)")
for i in range(6):
    print("  %d   %8.1f   %8.1f" % (i + 1, joints_deg[i], REAL_LIMITS_DEG[i] - abs(joints_deg[i])))
input("Arm clear, E-stop in hand? Enter to start (Ctrl-C stops) > ")
try:
    print("1) 3 cm up")
    go(p0 + np.array([0, 0, 0.03]), q0)
    print("2) back down")
    go(p0, q0)
    turn = quat_normalize([np.cos(np.radians(5)), 0, 0, np.sin(np.radians(5))])    # 10 deg about base z
    print("3) turn 10 deg about the base z axis (seen from above: counter-clockwise)")
    go(p0, quat_mul(turn, q0))
    print("   and back")
    go(p0, q0)
finally:
    kr.stop(io)
print("done. All errors should be < 0.5 cm / 1 deg, and the moves in the stated directions.")
