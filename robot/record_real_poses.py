"""
Step 7 of docs/REAL_ROBOT_SETUP.md: record real arm poses for the sim <-> real frame check. Nothing is commanded:
move the arm yourself (Kinova web app / joystick) to 5-8 different poses, press Enter at each one. Saves joint
angles (rad), the Kortex tool pose and the gripper reading to robot/real_poses.json. Then run
sim/scripts/corn_v2/sim_fk_check.py on the Windows PC (Isaac Sim) with that file.

    python3 robot/record_real_poses.py --robot_name my_gen3_lite
"""

import argparse
import json
import os

import rospy

import kortex_ros as kr

parser = argparse.ArgumentParser()
parser.add_argument("--robot_name", default="my_gen3_lite")
parser.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "real_poses.json"))
args = parser.parse_args()

rospy.init_node("record_real_poses", anonymous=True)
kr.start(args.robot_name)
kr.wait_for(["joints", "feedback"])

poses = []
print("Move the arm to a pose (spread them out: different heights, reaches, wrist angles), then press Enter.")
print("Type q + Enter to finish. 5-8 poses are enough.")
while not rospy.is_shutdown():
    if input("pose %d > " % len(poses)).strip().lower() == "q":
        break
    joints = kr.arm_joints_rad()
    pos, quat, euler = kr.tool_pose()
    p = {
        "name": "real_%d" % len(poses),
        "joints_rad": [round(float(v), 5) for v in joints],
        "kortex_tool_pos_m": [round(float(v), 5) for v in pos],
        "kortex_tool_theta_deg": [round(float(v), 3) for v in euler],
        "kortex_tool_quat_wxyz": [round(float(v), 5) for v in quat],
        "gripper_01": round(float(kr.gripper_01()), 3),
    }
    poses.append(p)
    print("  joints (deg)", [round(float(v), 1) for v in joints * 57.2958], "| tool pos", p["kortex_tool_pos_m"],
          "| theta", p["kortex_tool_theta_deg"], "| gripper", p["gripper_01"])

json.dump({"robot_name": args.robot_name, "poses": poses}, open(args.out, "w"), indent=1)
print("saved %d poses to %s" % (len(poses), args.out))
