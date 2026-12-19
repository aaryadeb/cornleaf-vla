"""
Move the real arm to the sim start pose (every training episode started there) and set the gripper 75 % open.
Uses Kortex's own joint trajectory (Kortex plans the speed and refuses targets outside its joint limits).
Run it before every policy episode. Only after the frame check (step 7) passed: it trusts that sim and real joint
angles mean the same thing.

    python3 robot/move_to_start.py --robot_name my_gen3_lite
    python3 robot/move_to_start.py --joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15     (start pose #39)
"""

import argparse
import json
import os
import time

import numpy as np
import rospy

import kortex_ros as kr
from frames import wrap_angle

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--robot_name", default="my_gen3_lite")
parser.add_argument("--yes", action="store_true", help="do not ask for Enter before moving")
parser.add_argument("--joints_deg", type=float, nargs=6, default=None,
                    help="go to these 6 joint angles (deg, J1..J6) instead of the old sim start pose in calib_poses.json")
parser.add_argument("--real_start", action="store_true",
                    help="use robot/real_start_pose.json (sim start pose is outside the real joint 3 limit)")
args = parser.parse_args()

# Real Gen3 Lite joint limits (deg), from Kinova's URDF (kortex_description gen3_lite_macro.xacro)
REAL_LIMITS_DEG = np.array([153.55, 149.54, 149.54, 148.97, 144.96, 148.97])
MARGIN_DEG = 5.0                   # warn when a target joint is closer than this to its limit

if args.joints_deg is not None:
    target = np.radians(np.array(args.joints_deg))
elif args.real_start:
    # reachable pose near the sim start (2.2 cm off, same orientation), see the note in the file
    target = np.array(json.load(open(os.path.join(HERE, "real_start_pose.json")))["joints_rad"])
else:
    start = [p for p in json.load(open(os.path.join(HERE, "calib_poses.json")))["poses"] if p["name"] == "sim_start_pose"][0]
    target = np.array(start["joints_rad"])
margin = REAL_LIMITS_DEG - np.abs(np.degrees(wrap_angle(target)))
if margin.min() < 0:                # past a real limit: Kortex would refuse it anyway
    print("target joint %d is %.1f deg PAST its real limit: not moving. Margins (deg): %s"
          % (int(np.argmin(margin)) + 1, -margin.min(), np.round(margin, 1)))
    raise SystemExit(1)
if margin.min() < MARGIN_DEG:
    print("WARNING: target joint %d is only %.1f deg from its real limit" % (int(np.argmin(margin)) + 1, margin.min()))

rospy.init_node("move_to_start", anonymous=True)
io = kr.start(args.robot_name)
kr.wait_for(["joints", "feedback"])

now = kr.arm_joints_rad()
print("joint   now (deg)   target (deg)   change (deg)   margin to real limit (deg)")
for i in range(6):
    print("  %d   %8.1f   %8.1f   %8.1f   %8.1f" % (i + 1, np.degrees(wrap_angle(now[i])), np.degrees(target[i]),
                                                np.degrees(wrap_angle(target[i] - now[i])), margin[i]))
if not args.yes:
    input("Arm clear of the robot, the plant and people? E-stop in hand? Enter to move, Ctrl-C to cancel > ")

kr.send_gripper(io, 0.25)          # open first: a gripper left closed on a leaf would drag the plant along
time.sleep(1.5)
kr.play_joints(io, target)
t0 = time.time()
while time.time() - t0 < 30 and not rospy.is_shutdown():      # wait until the joints arrive
    err = np.abs(wrap_angle(kr.arm_joints_rad() - target)).max()
    if err < np.radians(0.5):
        break
    time.sleep(0.1)
print("joint error at the end: %.2f deg" % np.degrees(err))
kr.send_gripper(io, 0.25)          # sim scale: 0.25 = 75 % open (every training episode started like this)
time.sleep(1.5)
pos, quat, _ = kr.tool_pose()
print("at target pose. Kortex tool pos %s, gripper reading %.2f (want ~0.25)" % (np.round(pos, 4), kr.gripper_01()))
