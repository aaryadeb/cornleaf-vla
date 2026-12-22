"""
ROS1 (kortex_driver) input/output for the Gen3 Lite, shared by the robot scripts. Python 3, rospy.

UNTESTED on the real robot (written 2026-12-13 on the Windows PC, without ROS). Topic, service and field names follow
the ros_kortex (ROS1) examples; check each one on the robot with `rostopic list`, `rosservice list` and
`rosmsg show kortex_driver/<Type>` before trusting it (step 6 of docs/REAL_ROBOT_SETUP.md).

Everything we read is kept in the dict LATEST: name -> (receive time, message).
"""

import time

import numpy as np
import rospy
from kortex_driver.msg import (
    BaseCyclic_Feedback,
    CartesianReferenceFrame,
    Finger,
    GripperMode,
    JointAngle,
    TwistCommand,
)
from kortex_driver.srv import (
    PlayJointTrajectory,
    PlayJointTrajectoryRequest,
    SendGripperCommand,
    SendGripperCommandRequest,
)
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Empty

from frames import kortex_euler_to_quat, wrap_angle

LATEST = {}
ARM_JOINTS = ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"]   # names in /<robot>/joint_states


def _keep(name):
    def callback(msg):
        LATEST[name] = (time.time(), msg)
    return callback


def start(robot_name, wrist_topic=None, scene_topic=None):
    """Subscribe to the arm feedback (and the cameras if given); returns the command publishers and services."""
    ns = "/" + robot_name
    rospy.Subscriber(ns + "/joint_states", JointState, _keep("joints"), queue_size=1)
    rospy.Subscriber(ns + "/base_feedback", BaseCyclic_Feedback, _keep("feedback"), queue_size=1)
    if wrist_topic:
        rospy.Subscriber(wrist_topic, Image, _keep("wrist"), queue_size=1, buff_size=2 ** 24)
    if scene_topic:
        rospy.Subscriber(scene_topic, Image, _keep("scene"), queue_size=1, buff_size=2 ** 24)
    io = {
        "twist": rospy.Publisher(ns + "/in/cartesian_velocity", TwistCommand, queue_size=1),
        "stop": rospy.Publisher(ns + "/in/stop", Empty, queue_size=1),
    }
    rospy.wait_for_service(ns + "/base/send_gripper_command", timeout=10)
    io["gripper"] = rospy.ServiceProxy(ns + "/base/send_gripper_command", SendGripperCommand)
    rospy.wait_for_service(ns + "/base/play_joint_trajectory", timeout=10)
    io["joint_traj"] = rospy.ServiceProxy(ns + "/base/play_joint_trajectory", PlayJointTrajectory)
    return io


def wait_for(names, timeout=10.0):
    t0 = time.time()
    while not rospy.is_shutdown() and time.time() - t0 < timeout:
        if all(n in LATEST for n in names):
            return True
        time.sleep(0.05)
    missing = [n for n in names if n not in LATEST]
    raise RuntimeError("no messages yet from: %s" % missing)


def age(name):
    """Seconds since the last message of this kind (inf if none yet)."""
    return time.time() - LATEST[name][0] if name in LATEST else float("inf")


def arm_joints_rad():
    """6 arm joint angles in radians, wrapped to (-pi, pi]."""
    msg = LATEST["joints"][1]
    pos = dict(zip(msg.name, msg.position))
    return wrap_angle(np.array([pos[n] for n in ARM_JOINTS]))


def tool_pose():
    """Kortex tool pose in the arm base frame: pos (m), quat (w, x, y, z), raw Euler angles (deg)."""
    b = LATEST["feedback"][1].base
    pos = np.array([b.tool_pose_x, b.tool_pose_y, b.tool_pose_z])
    euler = [b.tool_pose_theta_x, b.tool_pose_theta_y, b.tool_pose_theta_z]
    return pos, kortex_euler_to_quat(*euler), euler


def arm_fault():
    """'' if the arm is fine, else a short description of the fault (Kortex arm state 4 = IN_FAULT).
    Names the joints whose actuator reports a fault (fault_bank_a 1 is usually a following error)."""
    fb = LATEST["feedback"][1]
    if fb.base.active_state != 4 and fb.base.fault_bank_a == 0 and fb.base.fault_bank_b == 0:
        return ""
    joints = ["J%d bank_a %d" % (i + 1, act.fault_bank_a) for i, act in enumerate(fb.actuators) if act.fault_bank_a]
    return "arm state %d, base fault_bank_a %d; %s" % (fb.base.active_state, fb.base.fault_bank_a, ", ".join(joints) or "no joint named")


def gripper_01():
    """Gripper opening 0 (open) .. 1 (closed), from the gripper motor position (0..100 %).
    CHECK on the robot: fully open must read ~0 and fully closed ~1 (sim scale: 0.25 = 75 % open)."""
    fb = LATEST["feedback"][1]
    return fb.interconnect.oneof_tool_feedback.gripper_feedback[0].motor[0].position / 100.0


def image_rgb(name):
    """Latest camera image as a uint8 (H, W, 3) RGB array. Handles rgb8 and bgr8."""
    msg = LATEST[name][1]
    img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
    img = img.reshape(msg.height, msg.width, 3)
    if msg.encoding == "bgr8":
        img = img[:, :, ::-1]
    elif msg.encoding != "rgb8":
        raise RuntimeError("camera %s sends encoding %s; set it to rgb8 or bgr8" % (name, msg.encoding))
    return np.ascontiguousarray(img)


def send_twist(io, lin, ang_rad):
    """Cartesian velocity in the BASE frame: lin in m/s, ang in rad/s.
    The ROS driver converts the angular part from rad/s to deg/s itself (kortex_subscribers.cpp new_twist_cb,
    checked 2026-12-13), so it is sent in rad/s here. Converting here too made rotations 57x too fast."""
    cmd = TwistCommand()
    cmd.reference_frame = CartesianReferenceFrame.CARTESIAN_REFERENCE_FRAME_BASE
    cmd.duration = 0
    ang = np.asarray(ang_rad, dtype=np.float64)
    cmd.twist.linear_x, cmd.twist.linear_y, cmd.twist.linear_z = [float(v) for v in lin]
    cmd.twist.angular_x, cmd.twist.angular_y, cmd.twist.angular_z = [float(v) for v in ang]
    io["twist"].publish(cmd)


def stop(io):
    send_twist(io, np.zeros(3), np.zeros(3))
    io["stop"].publish(Empty())


def send_gripper(io, value):
    """value 0 = fully open .. 1 = fully closed (Kortex finger position)."""
    req = SendGripperCommandRequest()
    finger = Finger()
    finger.finger_identifier = 0
    finger.value = float(value)
    req.input.gripper.finger.append(finger)
    req.input.mode = GripperMode.GRIPPER_POSITION
    io["gripper"](req)


def play_joints(io, joints_rad):
    """Move to these 6 joint angles (rad) with Kortex's own joint trajectory (it plans the speed)."""
    req = PlayJointTrajectoryRequest()
    for i, a in enumerate(joints_rad):
        ja = JointAngle()
        ja.joint_identifier = i
        ja.value = float(np.degrees(a) % 360.0)      # Kortex uses 0..360 deg
        req.input.joint_angles.joint_angles.append(ja)
    io["joint_traj"](req)
