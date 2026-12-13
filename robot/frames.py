"""
Small numpy helpers for poses: quaternions (w, x, y, z, as in Isaac Lab and our datasets), rotation matrices and the
Kortex Euler angles. Plain Python 3.8 + numpy, so ROS Noetic's system Python can import it.

A pose here is (pos, quat): pos = 3 floats (m), quat = 4 floats (w, x, y, z).
"""

import numpy as np


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    if q[0] < 0:            # same rotation, w >= 0 (the env and the datasets use this sign)
        q = -q
    return q


def quat_mul(a, b):
    """Rotation a then b in the body frame: R(a) @ R(b)."""
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_inv(q):
    return np.array([q[0], -q[1], -q[2], -q[3]]) / np.dot(q, q)


def quat_to_mat(q):
    w, x, y, z = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(m):
    # Shepperd's method: pick the largest diagonal term for numerical safety
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return quat_normalize(q)


def kortex_euler_to_quat(theta_x_deg, theta_y_deg, theta_z_deg):
    """Kortex tool pose angles (degrees) -> quaternion. ASSUMED convention: extrinsic X, then Y, then Z,
    i.e. R = Rz @ Ry @ Rx. The frame calibration (sim_fk_check.py) shows whether this is right: with a wrong
    convention the fitted tool offset differs a lot between poses."""
    x, y, z = np.radians([theta_x_deg, theta_y_deg, theta_z_deg])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rz = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]])
    return mat_to_quat(rz @ ry @ rx)


def rotvec_between(q_from, q_to):
    """Rotation vector (rad, in the base frame) that turns orientation q_from into q_to."""
    m = quat_to_mat(q_to) @ quat_to_mat(q_from).T
    q = mat_to_quat(m)                      # w >= 0, so the angle is <= pi
    s = np.linalg.norm(q[1:])
    if s < 1e-9:
        return np.zeros(3)
    angle = 2 * np.arctan2(s, q[0])
    return q[1:] / s * angle


def pose_mul(p1, q1, p2, q2):
    """Pose 1 composed with pose 2 (pose 2 expressed in frame 1)."""
    return np.asarray(p1) + quat_to_mat(q1) @ np.asarray(p2), quat_normalize(quat_mul(q1, q2))


def pose_inv(p, q):
    qi = quat_inv(quat_normalize(q))
    return -(quat_to_mat(qi) @ np.asarray(p)), quat_normalize(qi)


def wrap_angle(a):
    """Radians -> (-pi, pi]. Kortex reports joint angles as 0..360 deg."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
