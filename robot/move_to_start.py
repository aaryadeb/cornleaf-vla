"""
Move the real arm to the sim start pose (every training episode started there) and set the gripper 75 % open.
Uses Kortex's own joint trajectory (Kortex plans the speed and refuses targets outside its joint limits).
Run it before every policy episode. Only after the frame check (step 7) passed: it trusts that sim and real joint
angles mean the same thing.

    python3 robot/move_to_start.py --robot_name my_gen3_lite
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
args = parser.parse_args()

start = [p for p in json.load(open(os.path.join(HERE, "calib_poses.json")))["poses"] if p["name"] == "sim_start_pose"][0]
target = np.array(start["joints_rad"])

rospy.init_node("move_to_start", anonymous=True)
io = kr.start(args.robot_name)
kr.wait_for(["joints", "feedback"])

now = kr.arm_joints_rad()
print("joint   now (deg)   start pose (deg)   change (deg)")
for i in range(6):
    print("  %d   %8.1f   %8.1f   %8.1f" % (i + 1, np.degrees(now[i]), np.degrees(target[i]), np.degrees(wrap_angle(target[i] - now[i]))))
if not args.yes:
    input("Arm clear of the robot, the plant and people? E-stop in hand? Enter to move, Ctrl-C to cancel > ")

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
print("at start pose. Kortex tool pos %s, gripper reading %.2f (want ~0.25)" % (np.round(pos, 4), kr.gripper_01()))
