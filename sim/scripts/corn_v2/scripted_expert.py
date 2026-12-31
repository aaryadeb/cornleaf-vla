"""
Scripted expert for Isaac-CornLeafGrasp-v2: grasps the env's target leaf (lowest reachable) at mid-blade and keeps
only episodes where the env's success check fires. Same .npz format as the teleop recorder.

Grasp frame (plane fit to the live leaf surface within 3 cm of the mid-blade point):
    gripper y (closing direction) = +/- blade normal  -> the blade is pinched between the finger pads
    gripper z (approach)          = across the blade width (normal x length), pointing away from the robot,
                                    optionally rotated about the normal (APPROACH_OFFSETS)
    finger pads (D_PAD ahead of the EE frame along z) on the leaf's mid-blade point
Phases (randomized): move to pre-grasp (backed off along -z), slow approach, close, hold until success.
Before each recorded attempt the candidate grasps are tried silently (physics only, no rendering) and the state is
restored after each; the first candidate whose probe passes the env's success check is executed and recorded.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\scripted_expert.py --enable_cameras --headless --attempts 10            (dry run)
    .\isaaclab.bat -p scripts\corn_v2\scripted_expert.py --enable_cameras --headless --attempts 500 --record
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Scripted expert demos.")
parser.add_argument("--attempts", type=int, default=10)
parser.add_argument("--start_joints_deg", type=float, nargs=6, default=None,
                    help="arm start pose (6 joint angles, deg) instead of the env cfg init_state")
parser.add_argument("--real_limits", action="store_true",
                    help="arm joint limits = real Gen3 Lite (Kinova URDF) minus 5 deg, instead of the robot USD")
parser.add_argument("--record", action="store_true", help="Save successful episodes.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--post_hold", type=int, default=0,
                    help="recording: after the success check fires, keep recording this many frames holding that step's "
                         "action; kept only if the grasp still holds at the end (as rerender_demos.py --post_hold)")
parser.add_argument("--old_gripper", action="store_true", help="the weak finger drive used before 2026-12-30, to repeat old evals")
parser.add_argument("--wrist_tilt_deg", type=float, default=None,
                    help="wrist camera tilt toward the fingers (default: the env cfg's, 12 since 2026-12-11; use 0 for checkpoints trained on older data)")
parser.add_argument("--max_saved", type=int, default=0, help="stop after saving this many episodes (0 = no limit)")
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/scripted_demos")
parser.add_argument("--gripper_start", type=float, default=None,
                    help="override the env gripper opening before closing (0 = fully open, 0.5 = half open)")
parser.add_argument("--plant_usd", default=None, help="test only: use this plant USD instead of the env default")
parser.add_argument("--normal_offset", type=float, default=0.0,
                    help="test only: shift the grasp point this far (m) along the blade normal, towards one finger")
parser.add_argument("--d_pad", type=float, default=0.150,
                    help="m from the EE frame to where the leaf is placed between the fingers, along the gripper axis")
parser.add_argument("--real_lens", action="store_true",
                    help="cameras as in the data re-rendered from 2026-12-29 on (real_cameras.py): use it to evaluate checkpoints trained on that data")
parser.add_argument("--policy_port", type=int, default=0,
                    help="evaluation: run the policy served by policy_server.py on this port instead of the expert plan "
                         "(the expert probe still picks the target leaf, so only reachable poses are counted)")
parser.add_argument("--instruction", default="", choices=["", "lowest", "highest"],
                    help="only use episodes with this instruction (default: both)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import os
import sys

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import (
    normalize,
    quat_apply,
    quat_conjugate,
    quat_error_magnitude,
    quat_from_angle_axis,
    quat_from_matrix,
    quat_slerp,
    subtract_frame_transforms,
)
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg, old_gripper, wrist_cam_rot)

OUT_DIR = args_cli.out_dir
D_PAD = args_cli.d_pad     # m from the EE frame to where the leaf goes between the fingers (fingertips meet at ~0.157)
PRE_RANGE = (0.08, 0.14)   # m, pre-grasp back-off along the approach direction
T_MOVE = (2.0, 3.0)        # s, start -> pre-grasp
T_APPROACH = (1.2, 2.0)    # s, pre-grasp -> grasp
T_SETTLE = (0.1, 0.4)      # s, pause before closing
POINT_NOISE = 0.01         # m, random offset of the grasp point (each axis)
ANGLE_NOISE = 10.0         # deg, random rotation of the approach direction about the blade normal
STEP_NOISE = 0.0005        # m, per-step noise on the commanded position
MAX_STEPS = 20 * 30        # eval episode limit
START_DRIFT = 0.005        # m; reset again if holding the start pose moves the EE more than this
LOCAL_R = 0.03             # m, radius of leaf surface used for the local blade frame at the grasp point
APPROACH_OFFSETS = (0.0, -25.0, 25.0, -50.0, 50.0)   # deg, extra approach rotations about the blade normal to try
MAX_FROM_COLLAR = 0.45     # skip approaches whose direction points this much along the blade towards the tip
                           # (i.e. starting from the stalk side)
REACH_TOL = 0.03           # m   } probe: the pre-grasp pose counts as reached within these
REACH_TOL_DEG = 15.0       # deg }
BLACK_MEAN = 5.0

torch.manual_seed(args_cli.seed)
rng = np.random.default_rng(args_cli.seed)

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0           # the script enforces the 20 s limit itself
if args_cli.old_gripper:
    old_gripper(env_cfg)
print(f"[EXPERT] finger drive {env_cfg.finger_drive_type}, stiffness {env_cfg.robot.actuators['kinova_fingers'].stiffness}", flush=True)
if args_cli.wrist_tilt_deg is not None:
    env_cfg.wrist_camera.offset.rot = wrist_cam_rot(args_cli.wrist_tilt_deg)
print(f"[EXPERT] wrist camera offset rot {env_cfg.wrist_camera.offset.rot}", flush=True)
if args_cli.start_joints_deg is not None:
    for i, v in enumerate(args_cli.start_joints_deg):
        env_cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
    print(f"[EXPERT] arm start joints (deg) {args_cli.start_joints_deg}", flush=True)
if args_cli.real_limits:
    env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
    print(f"[EXPERT] arm joint limits (deg) {REAL_ARM_LIMITS_DEG_MARGIN5}", flush=True)
if args_cli.gripper_start is not None:
    # Spawn opening must match too: base joints at (1 - g) * 0.95, fingertips = -0.676 * base (mimic coupling)
    g = args_cli.gripper_start
    env_cfg.gripper_start = g
    base = (1.0 - g) * 0.95
    jp = env_cfg.robot.init_state.joint_pos
    jp["kinova_arm_left_finger_bottom_joint"], jp["kinova_arm_right_finger_bottom_joint"] = -base, base
    jp["kinova_arm_left_finger_tip_joint"], jp["kinova_arm_right_finger_tip_joint"] = 0.676 * base, -0.676 * base
if args_cli.plant_usd:
    env_cfg.corn_plant.spawn.usd_path = args_cli.plant_usd
if args_cli.real_lens:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import real_cameras as rc
    rc.setup(env_cfg)
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
if args_cli.real_lens:
    rc.Look(raw_env)                        # aims the scene camera at the fitted pose
    print(f"[EXPERT] real lenses, scene camera eye {rc.SCENE_EYE} aim {rc.SCENE_AIM}", flush=True)
dev = raw_env.device


# Leaf frames from the env (plant frame, at rest): mid-blade point, length direction, surface normal
leaf_len = raw_env._leaf_len_local
leaf_nrm = raw_env._leaf_nrm_local


def quat_from_axes(x, y, z):
    return quat_from_matrix(torch.stack([x, y, z], dim=-1).unsqueeze(0))[0]


def reset_episode():
    """Reset until the plant does not spawn into the arm; returns the start EE pose (base frame)."""
    global obs
    for _ in range(100):
        obs, _ = env.reset()
        if args_cli.instruction and args_cli.instruction not in raw_env.instructions[0]:
            continue                      # instruction picked at random each reset: draw again
        start = obs["policy"][0, 7:14].clone()
        hold = torch.cat([start, torch.tensor([raw_env.cfg.gripper_start], device=dev)]).unsqueeze(0)
        for _ in range(10):
            obs, _, _, _, _ = env.step(hold)
        # A physics blow-up during these hold steps makes the env reset itself and draw a NEW random instruction
        # (2026-12-13 bug: a "lowest" eval ran one "highest" episode), so check the instruction again here.
        if args_cli.instruction and args_cli.instruction not in raw_env.instructions[0]:
            continue
        if torch.norm(obs["policy"][0, 7:10] - start[0:3]).item() < START_DRIFT:
            break
    else:
        raise RuntimeError("reset_episode: no usable reset in 100 tries")
    # Check: the live-tracked mid-blade point should still sit where the env computed it at reset (leaf at rest)
    drift = torch.norm(raw_env.target_leaf_point_w()[0] - raw_env._target_leaf_world[0]).item()
    if drift > 0.005:
        print(f"[EXPERT] warning: live leaf point is {drift * 100:.1f} cm from its rest position after reset")
    return obs["policy"][0, 7:14].clone()


def to_base_frame(p_w):
    """(M, 3) world points -> arm base frame."""
    base_pos, base_quat = raw_env._arm_base_pose_w()
    q = quat_conjugate(base_quat[0]).unsqueeze(0).expand(p_w.shape[0], -1)
    return quat_apply(q, p_w - base_pos[0])


def local_leaf_frame(k):
    """Grasp point, blade length direction and blade normal (arm base frame) from the LIVE leaf surface around
    the mid-blade point: a plane fit (PCA) to the surface points within LOCAL_R of it. The blade is curved and
    may have been nudged at spawn, so this matches the blade the fingers actually meet better than the middle
    segment's mean normal at rest."""
    point = to_base_frame(raw_env.target_leaf_point_w()[0:1])[0]
    pts = to_base_frame(raw_env.target_leaf_points_w()[0])
    d = torch.norm(pts - point, dim=1)
    near = pts[d < LOCAL_R]
    if near.shape[0] < 15:                                  # too few: take the 30 nearest points
        near = pts[d.argsort()[:30]]
    centered = near - near.mean(dim=0)
    _, _, vt = torch.linalg.svd(centered, full_matrices=False)
    n = normalize(vt[2])                                    # smallest spread = blade normal
    # Length direction: the rest-frame one (collar -> tip) projected into the fitted plane. Not the largest spread:
    # within a few cm the blade is about as wide as it is long, so that axis is arbitrary.
    plant_q = raw_env.corn_plant.data.root_quat_w[0]
    base_q = quat_conjugate(raw_env._arm_base_pose_w()[1][0])
    l_rest = quat_apply(base_q, quat_apply(plant_q, leaf_len[k]))
    l = normalize(l_rest - torch.dot(l_rest, n) * n)
    return point, l, n


def plan(start):
    """Candidate (pre-grasp, grasp, quat, label) EE poses (arm base frame) for the current target leaf, best first.
    Randomization (grasp point, approach jitter, pre-grasp distance) is drawn once and shared by all candidates.
    Candidates: closing direction = +/- blade normal, approach rotated about the normal by APPROACH_OFFSETS."""
    k = raw_env._leaf_idx[0].item()
    point, l, n = local_leaf_frame(k)
    # Approach across the blade, away from the robot
    z0 = normalize(torch.cross(n, l, dim=-1))
    # Grasp point noise in the blade plane only (along the leaf and across it); noise along the normal would
    # push the blade towards one finger
    point = point + float(rng.uniform(-POINT_NOISE, POINT_NOISE)) * l + float(rng.uniform(-POINT_NOISE, POINT_NOISE)) * z0
    point = point + args_cli.normal_offset * n      # test only (default 0): leaf off-centre between the fingers
    if torch.dot(z0, point) < 0:
        z0 = -z0
    jitter = rng.uniform(-ANGLE_NOISE, ANGLE_NOISE)
    back = rng.uniform(*PRE_RANGE)
    cands = []
    for offset in APPROACH_OFFSETS:
        angle = torch.tensor([np.radians(jitter + offset)], dtype=torch.float32, device=dev)
        z = normalize(quat_apply(quat_from_angle_axis(angle, n.unsqueeze(0))[0], z0))
        if torch.dot(z, l) > MAX_FROM_COLLAR:      # approach would start on the stalk side of the grasp point
            continue
        grasp = point - D_PAD * z
        pre = grasp - back * z
        for s in (1.0, -1.0):
            quat = quat_from_axes(torch.cross(s * n, z, dim=-1), s * n, z)
            turn = quat_error_magnitude(quat.unsqueeze(0), start[3:7].unsqueeze(0)).item()
            # Score: prefer no extra approach rotation, then less wrist turn from the start pose
            cands.append((abs(offset) / 25.0 + turn / np.pi, pre, grasp, quat, f"{offset:+.0f}deg/{'+' if s > 0 else '-'}n"))
    cands.sort(key=lambda c: c[0])
    return [c[1:] for c in cands], k


def sim_step(action):
    """One 30 Hz env step, physics only: no rendering, no observation, no episode counter (for probing)."""
    raw_env._pre_physics_step(action)
    for _ in range(raw_env.cfg.decimation):
        raw_env._apply_action()
        raw_env.scene.write_data_to_sim()
        raw_env.sim.step(render=False)
        raw_env.scene.update(dt=raw_env.physics_dt)


def save_state():
    r, p = raw_env.robot.data, raw_env.corn_plant.data
    return (r.joint_pos.clone(), r.joint_vel.clone(), p.joint_pos.clone(), p.joint_vel.clone())


def restore_state(s):
    rq, rv, pq, pv = s
    raw_env.robot.write_joint_state_to_sim(rq, torch.zeros_like(rv))
    raw_env.robot.set_joint_position_target(rq)
    raw_env.corn_plant.write_joint_state_to_sim(pq, torch.zeros_like(pv))
    raw_env._ik.reset()
    raw_env._finger_targets[:] = raw_env._finger_start
    raw_env._gripper_cmd[:] = raw_env.cfg.gripper_start
    raw_env._hold_steps[:] = 0
    raw_env._physics_broken[:] = False


def command(step, start, pre, grasp, quat, n1, n2, n3, noise):
    """Commanded action at this step of an attempt: move to pre-grasp, approach, settle, close."""
    if step < n1:
        tau = (step + 1) / n1
        tau = 0.5 - 0.5 * np.cos(np.pi * tau)              # smooth start and stop
        pos = start[0:3] + tau * (pre - start[0:3])
        q = quat_slerp(start[3:7], quat.clone(), tau)     # quat_slerp may flip its 2nd argument in place
    elif step < n1 + n2:
        tau = (step - n1 + 1) / n2
        tau = 0.5 - 0.5 * np.cos(np.pi * tau)
        pos = pre + tau * (grasp - pre)
        q = quat
    else:
        pos, q = grasp, quat
    gripper = 1.0 if step >= n1 + n2 + n3 else raw_env.cfg.gripper_start   # half open until closing
    if noise:
        pos = pos + torch.tensor(rng.normal(0.0, STEP_NOISE, 3), dtype=torch.float32, device=dev)
    return torch.cat([pos, q, torch.tensor([gripper], device=dev)]).unsqueeze(0)


def probe(start, pre, grasp, quat, n1, n2, n3):
    """Run one candidate silently (physics only, no noise) and say why it fails, or "ok" if the env's success
    check fires. The caller restores the state afterwards."""
    for step in range(n1 + n2 + n3 + 90):
        sim_step(command(step, start, pre, grasp, quat, n1, n2, n3, noise=False))
        if raw_env._physics_broken[0]:
            return "blowup"
        if step == n1 - 1:                        # end of the move: did the EE get to the pre-grasp pose?
            base_pos, base_quat = raw_env._arm_base_pose_w()
            ee_b, ee_q = subtract_frame_transforms(
                base_pos[0:1], base_quat[0:1],
                raw_env.robot.data.body_pos_w[0:1, raw_env._ee_body_id], raw_env.robot.data.body_quat_w[0:1, raw_env._ee_body_id],
            )
            rot_err = np.degrees(quat_error_magnitude(ee_q, quat.unsqueeze(0)).item())
            pos_err = torch.norm(ee_b[0] - pre).item()
            if pos_err > REACH_TOL or rot_err > REACH_TOL_DEG:
                return f"unreachable({pos_err * 100:.1f}cm,{rot_err:.0f}deg)"
        success, _ = raw_env._get_dones()
        if step == n1 + n2 + n3 - 1 and int(raw_env.grasp_info["n_inside"][0]) < raw_env.cfg.enclosed_min_points:
            return "pushed"                       # leaf not between the fingers when closing starts
        if success[0]:
            return "ok"
    return "no_grasp"


policy_conn = None
black_seen = False                                # policy evals: a black camera frame was sent to the policy
if args_cli.policy_port:
    from multiprocessing.connection import Client
    policy_conn = Client(("localhost", args_cli.policy_port), authkey=b"cornleaf")


def camera_frames():
    """This step's wrist and scene picture."""
    if args_cli.real_lens:
        return rc.frames(raw_env)
    return [c.data.output["rgb"][0, :, :, :3].cpu().numpy() for c in (raw_env.wrist_camera, raw_env.scene_camera)]


def policy_action(obs):
    """Ask the policy server for the action at this step. Arrays travel as raw bytes (the two Python envs have
    different numpy versions, so no pickled numpy arrays)."""
    global black_seen
    wrist, scene = camera_frames()
    if min(wrist.mean(), scene.mean()) < BLACK_MEAN:
        black_seen = True                         # the policy is blind here: this rollout does not count
    policy_conn.send({
        "wrist": wrist.tobytes(),
        "scene": scene.tobytes(),
        "state": obs["policy"][0].cpu().numpy().astype(np.float32).tobytes(),
        "task": raw_env.instructions[0],
        "image_shape": tuple(int(n) for n in wrist.shape),   # (H, W, 3), same for both cameras
    })
    action = torch.tensor(np.frombuffer(policy_conn.recv(), dtype=np.float32).copy(), device=dev)
    action[3:7] = normalize(action[3:7])          # the network's quaternion is not exactly unit length
    return action.unsqueeze(0)


# About 1 Isaac run in 10 has one camera black from start to end (as rerender_demos.py): find out before anything counts.
if args_cli.real_lens:
    obs, _ = env.reset()
    hold = torch.cat([obs["policy"][0, 7:14], torch.tensor([raw_env.cfg.gripper_start], device=dev)]).unsqueeze(0)
    low = []
    for t in range(45):
        obs, _, _, _, _ = env.step(hold)
        if t >= 15:
            low.append(min(float(f.mean()) for f in camera_frames()))
    print(f"[EXPERT] startup check: darkest camera frame {min(low):.0f}", flush=True)
    if min(low) < BLACK_MEAN:
        print("[EXPERT] BLACK_RUN: start this command again", flush=True)
        env.close()
        simulation_app.close()
        sys.exit(0)


def new_buffer():
    return {"wrist": [], "scene": [], "state": [], "action": [], "joint_targets": []}


def save_episode(buf, meta):
    wrist, scene = np.stack(buf["wrist"]), np.stack(buf["scene"])
    if (wrist.mean(axis=(1, 2, 3)) < BLACK_MEAN).any() or (scene.mean(axis=(1, 2, 3)) < BLACK_MEAN).any():
        print("[EXPERT]   black camera frame, episode rejected")
        return False
    os.makedirs(OUT_DIR, exist_ok=True)
    index = 0
    while os.path.exists(f"{OUT_DIR}/episode_{index:04d}.npz"):
        index += 1
    np.savez_compressed(
        f"{OUT_DIR}/episode_{index:04d}.npz", wrist=wrist, scene=scene, state=np.stack(buf["state"]),
        action=np.stack(buf["action"]), joint_targets=np.stack(buf["joint_targets"]), fps=30, **meta,
    )
    print(f"[EXPERT]   saved episode_{index:04d}.npz ({len(wrist)} frames)")
    return True


# Height groups (2026-12-08, from the grasp z at close over all 527 training demos, arm base frame): low leaves
# 0.16-0.37 m, high leaves 0.42-0.72 m, nothing in between. "lowest" must target a low leaf, "highest" a high one.
LOW_LEAVES = ("Leaf_003", "Leaf_004", "Leaf_102")

n_success, n_saved, n_planned, fail_reasons, per_target = 0, 0, 0, {}, {}
for attempt in range(args_cli.attempts):
    start = reset_episode()
    instruction = raw_env.instructions[0]
    n1 = int(rng.uniform(*T_MOVE) * 30)
    n2 = int(rng.uniform(*T_APPROACH) * 30)
    n3 = int(rng.uniform(*T_SETTLE) * 30)

    # Target leaf = the first leaf in the env's candidate list (lowest or highest first, per instruction) that has a
    # working grasp. For each leaf, try its grasp candidates silently, best first; the state is restored after
    # each probe.
    state0 = save_state()
    chosen, tried, blown = None, [], False
    for k in raw_env.target_candidates(0):
        raw_env.set_target_leaf(0, k)
        cands, _ = plan(start)
        results = []
        for pre, grasp, quat, label in cands:
            result = probe(start, pre, grasp, quat, n1, n2, n3)
            restore_state(state0)
            results.append(f"{label}:{result}")
            if result == "ok":
                chosen = (pre, grasp, quat, label)
                break
            if result == "blowup":       # restoring joint states does not clear a blow-up: drop this plant pose
                blown = True
                break
        tried.append(f"{raw_env.LEAF_NAMES[k]}[{' '.join(results)}]")
        if chosen is not None or blown:
            break
    if chosen is None:
        reason = "probe_blowup" if blown else "no_plan"
        fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
        print(f"[EXPERT] attempt {attempt}: '{instruction}' {reason} | {' '.join(tried)}")
        continue
    if len(tried) > 1:
        print(f"[EXPERT]   skipped (no working grasp): {' '.join(tried[:-1])}")
    # The fallback can land in the other height group (e.g. "lowest" -> Leaf_105 when the low leaves are out of
    # reach). The cameras cannot show reachability, so such a label contradicts the images: drop the pose.
    if (raw_env.LEAF_NAMES[k] in LOW_LEAVES) != ("lowest" in instruction):
        fail_reasons["wrong_tier"] = fail_reasons.get("wrong_tier", 0) + 1
        print(f"[EXPERT] attempt {attempt}: '{instruction}' wrong_tier | target {raw_env.LEAF_NAMES[k]} is in the other height group")
        continue
    n_planned += 1
    pre, grasp, quat, label = chosen
    meta = {
        "instruction": instruction,
        "plant_pos": (raw_env.corn_plant.data.root_pos_w[0] - raw_env.scene.env_origins[0]).cpu().numpy(),
        "plant_quat": raw_env.corn_plant.data.root_quat_w[0].cpu().numpy(),
        "target_leaf": raw_env.LEAF_NAMES[k],
    }
    # Let the restored state settle (and the cameras catch up) before recording; start again from the live pose
    hold = torch.cat([start, torch.tensor([raw_env.cfg.gripper_start], device=dev)]).unsqueeze(0)
    for _ in range(5):
        obs, _, _, _, _ = env.step(hold)
    start = obs["policy"][0, 7:14].clone()
    buf = new_buffer()
    success = False
    # Diagnostics: most target-leaf points ever between the fingers, and where the mid-blade point was (EE frame)
    # when the gripper started closing
    max_inside = 0
    leaf_at_close = None
    blowup = False
    closed_steps = 0                              # policy: consecutive steps with the gripper commanded closed
    t_success, hold_lost = None, False            # --post_hold: step at which the success check first fired
    if args_cli.post_hold:
        raw_env.cfg.success_terminates = False    # keep the episode running past success (probes above need True)
    if policy_conn is not None:
        black_seen = False
        policy_conn.send("reset")                 # clear the policy's action queue
        print(f"[EVAL] attempt {attempt}: policy {policy_conn.recv()}")
    for step in range(MAX_STEPS):
        if t_success is not None:
            action = held_action                  # held frames: the action of the success step
        elif policy_conn is not None:
            action = policy_action(obs)
        else:
            action = command(step, start, pre, grasp, quat, n1, n2, n3, noise=True)

        if args_cli.record:
            wrist_frame, scene_frame = camera_frames()
            buf["wrist"].append(wrist_frame)
            buf["scene"].append(scene_frame)
            buf["state"].append(obs["policy"][0].cpu().numpy())
            buf["action"].append(action[0].cpu().numpy())
        obs, _, terminated, truncated, _ = env.step(action)
        if args_cli.record:
            buf["joint_targets"].append(raw_env._joint_pos_targets[0].cpu().numpy())
        g = raw_env.grasp_info
        max_inside = max(max_inside, int(g["n_inside"][0]))
        if step == n1 + n2 + n3:
            leaf_at_close = g["leaf_ee"][0].cpu().numpy()
        if terminated.any():
            success = True
            break
        if truncated.any():                   # physics blew up (the env printed what went bad) and reset itself
            blowup = True
            break
        if args_cli.post_hold:
            if t_success is None and bool(g["success"][0]):
                t_success, held_action = step, action.clone()
            if t_success is not None:
                if step - t_success >= args_cli.post_hold:
                    success = int(g["hold_steps"][0]) >= raw_env.cfg.success_hold_steps + args_cli.post_hold
                    hold_lost = not success
                    break
                continue                      # no give-up while holding
        if policy_conn is None and step > n1 + n2 + n3 + 90:   # expert closed for 3 s without success: give up
            break
        if policy_conn is not None:           # policy: same give-up after 3 s of commanded close (demos never reopen)
            closed_steps = closed_steps + 1 if action[0, 7].item() > 0.5 else 0
            if closed_steps > 90:
                break
    raw_env.cfg.success_terminates = True
    if black_seen:
        n_planned -= 1
        fail_reasons["black_frame"] = fail_reasons.get("black_frame", 0) + 1
        print(f"[EXPERT] attempt {attempt}: black camera frame, attempt not counted")
        continue

    if success:
        n_success += 1
        tally = f"{instruction.split()[2]} {raw_env.LEAF_NAMES[k]}"
        per_target[tally] = per_target.get(tally, 0) + 1
        g = raw_env.grasp_info
        print(f"[EXPERT] attempt {attempt}: {raw_env.LEAF_NAMES[k]} ({instruction.split()[2]}) SUCCESS in {(step + 1) / 30:.1f} s ({label}) | "
              f"closure {g['closure'][0].item():.2f} | leaf points between fingers {int(g['n_inside'][0])} | "
              f"contacts L{int(g['left_on_leaf'][0])} R{int(g['right_on_leaf'][0])} | stalk {int(g['stalk'][0])}")
        if args_cli.record and policy_conn is None and save_episode(buf, meta):
            n_saved += 1
            if args_cli.max_saved and n_saved >= args_cli.max_saved:
                break
    else:
        # Failure reason from the last step (same terms as the env's success check)
        g = raw_env.grasp_info
        closure = g["closure"][0].item()
        ee = obs["policy"][0, 7:10]
        if blowup:
            reason = "physics_blowup"
        elif hold_lost:
            reason = "lost_during_hold"
        elif not g["enclosed"][0]:
            # leaf not between the fingers at the end: never was (pose not reached / wrong point) or slipped out
            reason = "leaf_slipped_out" if max_inside >= raw_env.cfg.enclosed_min_points else "leaf_never_between_fingers"
        elif not g["near_closed"][0]:
            reason = "gripper_stopped_early"      # enclosed, but the fingers stalled below grasp_min_closure
        else:
            reason = "other"
        fail_reasons[reason] = fail_reasons.get(reason, 0) + 1
        rot_err = np.degrees(quat_error_magnitude(obs["policy"][0:1, 10:14], quat.unsqueeze(0)).item())
        cm = lambda v: "none" if v is None else "(" + " ".join(f"{x * 100:+.1f}" for x in v) + ")"
        print(f"[EXPERT] attempt {attempt}: {raw_env.LEAF_NAMES[k]} ({instruction.split()[2]}) fail ({reason}, plan {label} probed ok) | EE->grasp "
              f"{torch.norm(ee - grasp).item() * 100:.1f} cm, {rot_err:.0f} deg | closure {closure:.2f} | "
              f"leaf in EE cm: at close {cm(leaf_at_close)}, end {cm(g['leaf_ee'][0].cpu().numpy())} "
              f"| leaf points between fingers: end {int(g['n_inside'][0])}, max {max_inside} | contacts "
              f"L{int(g['left_on_leaf'][0])} R{int(g['right_on_leaf'][0])} | stalk {int(g['stalk'][0])}")
    if args_cli.record and policy_conn is not None:   # evaluation: keep every rollout, with its outcome
        meta["success"] = success
        save_episode(buf, meta)

n_tried = attempt + 1
if policy_conn is not None:
    print(f"[EVAL] policy success on reachable poses: {n_success}/{n_planned} "
          f"({100 * n_success / max(1, n_planned):.0f}%)")
print(f"[EXPERT] success {n_success}/{n_tried} ({100 * n_success / max(1, n_tried):.0f}%) | "
      f"plan found {n_planned}, executed plans that succeeded {n_success}/{n_planned} | saved {n_saved}")
print(f"[EXPERT] failure reasons: {fail_reasons}")
print(f"[EXPERT] successes by instruction and leaf: {dict(sorted(per_target.items()))}")
env.close()
simulation_app.close()
