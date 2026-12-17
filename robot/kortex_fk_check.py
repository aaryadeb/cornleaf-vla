"""
Frame check on the robot PC, no Isaac needed (alternative to step 7's record + sim_fk_check.py).

robot/calib_poses.json holds 6 poses from the sim data: joint angles + the sim EE pose they gave in Isaac. Here the
arm's own forward kinematics (Kortex compute_forward_kinematics service, the same math behind the tool pose it
reports) gives the Kortex tool pose for the same joint angles. Then, as in sim_fk_check.py, per pose:
    T_off = inv(T_kortex_tool) * T_sim_ee
If the joint zeros / signs, the base frames and the Euler convention in frames.py all agree, T_off is the same for
every pose (spread < 1 cm / 2 deg) -> PASS, and robot/frame_calib.json is written for the bridge. Nothing moves.

    python3 robot/kortex_fk_check.py
"""

import json
import os

import numpy as np
import rospy
from kortex_driver.msg import JointAngle
from kortex_driver.srv import ComputeForwardKinematics, ComputeForwardKinematicsRequest

from frames import kortex_euler_to_quat, pose_inv, pose_mul, quat_normalize, rotvec_between

HERE = os.path.dirname(os.path.abspath(__file__))

rospy.init_node("kortex_fk_check", anonymous=True)
name = "/my_gen3_lite/base/compute_forward_kinematics"
rospy.wait_for_service(name, timeout=10)
fk = rospy.ServiceProxy(name, ComputeForwardKinematics)

poses = json.load(open(os.path.join(HERE, "calib_poses.json")))["poses"]
offs = []
for p in poses:
    # Kortex wants degrees in 0..360
    req = ComputeForwardKinematicsRequest()
    for i, a in enumerate(p["joints_rad"]):
        ja = JointAngle()
        ja.joint_identifier = i
        ja.value = float(np.degrees(a) % 360.0)
        req.input.joint_angles.append(ja)
    out = fk(req).output
    kp = np.array([out.x, out.y, out.z])
    kq = kortex_euler_to_quat(out.theta_x, out.theta_y, out.theta_z)
    # offset from the Kortex tool frame to the sim EE frame for this pose
    ip, iq = pose_inv(kp, kq)
    offs.append(pose_mul(ip, iq, np.array(p["ee_pos_m"]), quat_normalize(p["ee_quat_wxyz"])))

# mean offset, then how far each pose is from it
off_pos = np.mean([o[0] for o in offs], axis=0)
ref = offs[0][1]
qs = [o[1] if np.dot(o[1], ref) >= 0 else -o[1] for o in offs]
off_quat = quat_normalize(np.mean(qs, axis=0))
print("tool -> sim EE offset per pose (should all be the same):")
worst_p, worst_a = 0.0, 0.0
for p, (op, oq) in zip(poses, offs):
    dp = np.linalg.norm(op - off_pos) * 100
    da = np.degrees(np.linalg.norm(rotvec_between(off_quat, oq)))
    worst_p, worst_a = max(worst_p, dp), max(worst_a, da)
    print("  %-14s pos %s quat %s | off the mean by %.2f cm, %.2f deg" % (p["name"], np.round(op, 4), np.round(oq, 4), dp, da))
ok = worst_p < 1.0 and worst_a < 2.0
print("mean offset pos %s quat %s | worst spread %.2f cm, %.2f deg -> %s"
      % (np.round(off_pos, 4), np.round(off_quat, 4), worst_p, worst_a, "PASS" if ok else "FAIL (do not run the policy)"))

out_file = os.path.join(HERE, "frame_calib.json")
json.dump({
    "note": "Kortex tool frame -> sim EE frame (kinova_arm_end_effector_link). sim_EE = kortex_tool * offset. "
            "From kortex_fk_check.py (Kortex FK of the calib_poses.json joint angles vs their sim EE poses).",
    "tool_to_sim_ee_pos_m": [round(float(v), 5) for v in off_pos],
    "tool_to_sim_ee_quat_wxyz": [round(float(v), 6) for v in off_quat],
    "worst_spread_cm": round(worst_p, 3), "worst_spread_deg": round(worst_a, 3), "pass": bool(ok),
    "poses_file": "calib_poses.json",
}, open(out_file, "w"), indent=1)
print("wrote", out_file)
