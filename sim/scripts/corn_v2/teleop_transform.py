"""
Teleop transform for Isaac-CornLeafGrasp-v2: turn each SpaceMouse demo into new demos at new plant poses.

For each new episode:
  1. The env resets (new plant position / yaw, new instruction). The target leaf is the env's FIRST candidate for
     that instruction (lowest or highest that passes the env's reach filter). If no teleop demo of that leaf works
     here, the pose is dropped: skipping to the next leaf could mislabel the instruction (the first leaf might
     still be graspable, just not with our demos).
  2. Grasp segment of a teleop demo of that leaf: from the last time the EE was SEG_DIST away from where the final
     close happened, to the end (close + hold). It is expressed in the plant frame (leaf at rest = fixed in the
     plant frame), then moved to the new plant pose, with a small random shift of the whole segment.
  3. New approach: smooth move from the start pose to the first pose of the segment, gripper at its start opening.
  4. The plan is tried silently first (physics only, like the scripted expert's probe; state restored after).
     The first demo whose probe passes the env success check is executed with small noise and recorded.
Same .npz format as the teleop recorder, plus source_episode.

Usage:
    .\isaaclab.bat -p scripts\corn_v2\teleop_transform.py --headless --attempts 10            (dry run)
    .\isaaclab.bat -p scripts\corn_v2\teleop_transform.py --headless --attempts 600 --max_saved 150 --max_per_instruction 75 --record
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Teleop transform demos.")
parser.add_argument("--src_dir", nargs="+", default=["C:/IsaacLab/outputs/corn_v2/teleop_demos_thin", "C:/IsaacLab/outputs/corn_v2/teleop_demos_thin_leaf003"])
parser.add_argument("--out_dir", default="C:/IsaacLab/outputs/corn_v2/transformed_demos")
parser.add_argument("--attempts", type=int, default=10)
parser.add_argument("--record", action="store_true", help="Save successful episodes.")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--max_saved", type=int, default=0, help="stop after saving this many episodes (0 = no limit)")
parser.add_argument("--max_tries", type=int, default=4, help="teleop demos to probe per plant pose")
parser.add_argument("--max_per_instruction", type=int, default=0,
                    help="skip plant poses whose instruction already has this many saved episodes (0 = no cap)")
parser.add_argument("--start_joints_deg", type=float, nargs=6, default=None,
                    help="arm start pose (6 joint angles, deg) instead of the env cfg init_state")
parser.add_argument("--real_limits", action="store_true",
                    help="clamp the arm joints to the real Gen3 Lite limits minus 5 deg (REAL_ARM_LIMITS_DEG_MARGIN5)")
parser.add_argument("--post_hold", type=int, default=0,
                    help="after the success check fires, keep recording this many frames holding that step's action; "
                         "kept only if the grasp still holds at the end")
parser.add_argument("--own_pose", action="store_true",
                    help="one episode per source demo, at the source's own plant pose, instruction and target leaf "
                         "(no shift): rebuilds the raw teleop demos with a new approach from the start pose")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import glob
import os

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401  (registers the corn envs)
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_slerp, subtract_frame_transforms
from isaaclab_tasks.direct.corn_leaf_grasp.corn_leaf_grasp_v2_env_cfg import (
    REAL_ARM_LIMITS_DEG_MARGIN5, CornLeafGraspV2EnvCfg)

SEG_DIST = 0.08           # m, the grasp segment starts where the EE was last this far from the final close pose
SHIFT = 0.005             # m, random shift of the whole grasp segment (each axis, plant frame)
SPEED = (0.08, 0.12)      # m/s, approach speed (start pose -> first pose of the segment)
T_APPROACH = (1.5, 4.0)   # s, approach duration limits
STEP_NOISE = 0.0005       # m, per-step noise on the commanded position (recorded run only)
HOLD_MAX = 90             # steps to keep holding the last action if the env has not reported success yet
MAX_STEPS = 20 * 30       # episode limit
START_DRIFT = 0.005       # m; reset again if holding the start pose moves the EE more than this
REACH_TOL = 0.03          # m   } probe: the first segment pose counts as reached within these
REACH_TOL_DEG = 15.0      # deg }
BLACK_MEAN = 5.0
LOW_LEAVES = ("Leaf_003", "Leaf_004", "Leaf_102")   # as scripted_expert.py: "lowest" must target one of these

torch.manual_seed(args_cli.seed)
rng = np.random.default_rng(args_cli.seed)

env_cfg = CornLeafGraspV2EnvCfg()
env_cfg.scene.num_envs = 1
env_cfg.episode_length_s = 3600.0           # the script enforces the 20 s limit itself
if args_cli.start_joints_deg is not None:
    for i, v in enumerate(args_cli.start_joints_deg):
        env_cfg.robot.init_state.joint_pos["kinova_arm_joint_%d" % (i + 1)] = float(np.radians(v))
    print(f"[TRANSFORM] arm start joints (deg) {args_cli.start_joints_deg}", flush=True)
if args_cli.real_limits:
    env_cfg.arm_joint_limits_deg = REAL_ARM_LIMITS_DEG_MARGIN5
    print(f"[TRANSFORM] arm joint limits (deg) {REAL_ARM_LIMITS_DEG_MARGIN5}", flush=True)
print(f"[TRANSFORM] wrist camera offset rot {env_cfg.wrist_camera.offset.rot}", flush=True)
env = gym.make("Isaac-CornLeafGrasp-v2", cfg=env_cfg)
raw_env = env.unwrapped
dev = raw_env.device
G_OPEN = raw_env.cfg.gripper_start
leaf_index = {name: i for i, name in enumerate(raw_env.LEAF_NAMES)}


def plant_pose_b(pos_local, quat_w):
    """Plant root pose (env-local position, world quat) -> arm base frame."""
    base_pos, base_quat = raw_env._arm_base_pose_w()
    pos_w = torch.as_tensor(pos_local, dtype=torch.float32, device=dev) + raw_env.scene.env_origins[0]
    quat_w = torch.as_tensor(quat_w, dtype=torch.float32, device=dev)
    return subtract_frame_transforms(base_pos[0:1], base_quat[0:1], pos_w.unsqueeze(0), quat_w.unsqueeze(0))


# ── load the teleop demos: grasp segment of each, in the plant frame ─────────
demos = {}    # leaf name -> list of (source file, segment actions (S, 8) with poses in the plant frame)
own = []      # --own_pose: (source file, segment, source npz) in source order
for path in sorted(p for d in args_cli.src_dir for p in glob.glob(os.path.join(d, "episode_*.npz"))):
    ep = np.load(path)
    a = ep["action"].astype(np.float32)
    closed = a[:, 7] > 0.5
    rising = [i for i in range(1, len(a)) if closed[i] and not closed[i - 1]]
    if not rising:
        print(f"[TRANSFORM] {os.path.basename(path)}: gripper never closes, skipped")
        continue
    close = rising[-1]
    dist = np.linalg.norm(a[:close + 1, 0:3] - a[close, 0:3], axis=1)
    far = np.where(dist >= SEG_DIST)[0]
    s = int(far[-1]) if len(far) else 0
    seg = torch.tensor(a[s:], device=dev)
    p_pos, p_quat = plant_pose_b(ep["plant_pos"], ep["plant_quat"])
    n = len(seg)
    pos_p, quat_p = subtract_frame_transforms(p_pos.repeat(n, 1), p_quat.repeat(n, 1), seg[:, 0:3], seg[:, 3:7])
    seg_p = torch.cat([pos_p, quat_p, seg[:, 7:8]], dim=1)
    leaf = str(ep["target_leaf"])
    demos.setdefault(leaf, []).append((os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path), seg_p))
    own.append((demos[leaf][-1][0], seg_p, ep))
    print(f"[TRANSFORM] {os.path.basename(path)} {leaf}: segment frames {s}..{len(a) - 1} ({n / 30:.1f} s), close at {close}")
print(f"[TRANSFORM] demos per leaf: { {k: len(v) for k, v in demos.items()} }")
uses = {}     # source file -> times used in a saved episode (least used is tried first)


def reset_episode():
    """Reset until the plant does not spawn into the arm; returns the start EE pose (base frame)."""
    global obs
    for _ in range(20):
        obs, _ = env.reset()
        start = obs["policy"][0, 7:14].clone()
        hold = torch.cat([start, torch.tensor([G_OPEN], device=dev)]).unsqueeze(0)
        for _ in range(10):
            obs, _, _, _, _ = env.step(hold)
        if torch.norm(obs["policy"][0, 7:10] - start[0:3]).item() < START_DRIFT:
            break
    return obs["policy"][0, 7:14].clone()


def own_pose_reset(d):
    """--own_pose: reset, then put the plant at the source demo's pose with its instruction and target leaf.
    Returns the start EE pose, or None if the plant pushes the arm at this pose."""
    global obs
    obs, _ = env.reset()
    raw_env.instructions[0] = str(d["instruction"])
    pose = torch.tensor(np.concatenate([d["plant_pos"], d["plant_quat"]]), dtype=torch.float32, device=dev).unsqueeze(0)
    pose[:, 0:3] += raw_env.scene.env_origins[0]
    raw_env.corn_plant.write_root_pose_to_sim(pose)
    raw_env.corn_plant.write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))
    q0 = raw_env.corn_plant.data.default_joint_pos
    raw_env.corn_plant.write_joint_state_to_sim(q0, torch.zeros_like(q0))
    raw_env.set_target_leaf(0, leaf_index[str(d["target_leaf"])])
    start = obs["policy"][0, 7:14].clone()
    hold = torch.cat([start, torch.tensor([G_OPEN], device=dev)]).unsqueeze(0)
    for _ in range(10):
        obs, _, _, _, _ = env.step(hold)
    if torch.norm(obs["policy"][0, 7:10] - start[0:3]).item() >= START_DRIFT:
        return None
    return obs["policy"][0, 7:14].clone()


def make_plan(start, seg_p):
    """Full action list (T, 8), arm base frame: approach from start, then the segment at the current plant pose."""
    p_pos, p_quat = plant_pose_b(raw_env.corn_plant.data.root_pos_w[0] - raw_env.scene.env_origins[0],
                                 raw_env.corn_plant.data.root_quat_w[0])
    n = len(seg_p)
    shift = torch.tensor(rng.uniform(-SHIFT, SHIFT, 3), dtype=torch.float32, device=dev)
    if args_cli.own_pose:
        shift[:] = 0.0
    pos_b, quat_b = combine_frame_transforms(p_pos.repeat(n, 1), p_quat.repeat(n, 1), seg_p[:, 0:3] + shift, seg_p[:, 3:7])
    seg_b = torch.cat([pos_b, quat_b, seg_p[:, 7:8]], dim=1)
    # Approach: cosine-eased straight line + slerp to the first segment pose
    dist = torch.norm(seg_b[0, 0:3] - start[0:3]).item()
    n1 = int(np.clip(dist / rng.uniform(*SPEED), *T_APPROACH) * 30)
    approach = []
    for i in range(n1):
        tau = 0.5 - 0.5 * np.cos(np.pi * (i + 1) / n1)
        pos = start[0:3] + tau * (seg_b[0, 0:3] - start[0:3])
        q = quat_slerp(start[3:7], seg_b[0, 3:7].clone(), tau)     # quat_slerp may flip its 2nd argument in place
        approach.append(torch.cat([pos, q, torch.tensor([G_OPEN], device=dev)]))
    return torch.cat([torch.stack(approach), seg_b], dim=0), n1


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
    raw_env._gripper_cmd[:] = G_OPEN
    raw_env._hold_steps[:] = 0
    raw_env._physics_broken[:] = False


def ee_pose_b():
    base_pos, base_quat = raw_env._arm_base_pose_w()
    return subtract_frame_transforms(
        base_pos[0:1], base_quat[0:1],
        raw_env.robot.data.body_pos_w[0:1, raw_env._ee_body_id], raw_env.robot.data.body_quat_w[0:1, raw_env._ee_body_id],
    )


def probe(plan, n1):
    """Run the plan silently (no noise); "ok" if the env's success check fires, else why not."""
    for step in range(len(plan) + HOLD_MAX):
        sim_step(plan[min(step, len(plan) - 1)].unsqueeze(0))
        if raw_env._physics_broken[0]:
            return "blowup"
        if step == n1 - 1:
            ee_p, ee_q = ee_pose_b()
            pos_err = torch.norm(ee_p[0] - plan[n1 - 1, 0:3]).item()
            rot_err = np.degrees(quat_error_magnitude(ee_q, plan[n1 - 1:n1, 3:7]).item())
            if pos_err > REACH_TOL or rot_err > REACH_TOL_DEG:
                return f"unreachable({pos_err * 100:.1f}cm,{rot_err:.0f}deg)"
        if raw_env._get_dones()[0][0]:
            return "ok"
    return "no_grasp"


def save_episode(buf, meta):
    wrist, scene = np.stack(buf["wrist"]), np.stack(buf["scene"])
    if (wrist.mean(axis=(1, 2, 3)) < BLACK_MEAN).any() or (scene.mean(axis=(1, 2, 3)) < BLACK_MEAN).any():
        print("[TRANSFORM]   black camera frame, episode rejected")
        return False
    os.makedirs(args_cli.out_dir, exist_ok=True)
    index = 0
    while os.path.exists(f"{args_cli.out_dir}/episode_{index:04d}.npz"):
        index += 1
    np.savez_compressed(
        f"{args_cli.out_dir}/episode_{index:04d}.npz", wrist=wrist, scene=scene, state=np.stack(buf["state"]),
        action=np.stack(buf["action"]), joint_targets=np.stack(buf["joint_targets"]), fps=30, **meta,
    )
    print(f"[TRANSFORM]   saved episode_{index:04d}.npz ({len(wrist)} frames)")
    return True


n_saved, n_success, fails, per_target, saved_per_instruction = 0, 0, {}, {}, {}
n_attempts = len(own) if args_cli.own_pose else args_cli.attempts
for attempt in range(n_attempts):
    if args_cli.own_pose:
        name, seg_p, src = own[attempt]
        start = own_pose_reset(src)
        instruction = raw_env.instructions[0]
        leaf = str(src["target_leaf"])
        if start is None:
            fails["start_hit"] = fails.get("start_hit", 0) + 1
            print(f"[TRANSFORM] attempt {attempt}: {name} plant pushes the arm at the start pose, skipped")
            continue
        order = [(name, seg_p)]
    else:
        start = reset_episode()
        instruction = raw_env.instructions[0]
        if args_cli.max_per_instruction and saved_per_instruction.get(instruction, 0) >= args_cli.max_per_instruction:
            continue                    # this instruction is full: wait for a reset with the other one
        cands = raw_env.target_candidates(0)
        if not cands:
            fails["no_candidate"] = fails.get("no_candidate", 0) + 1
            print(f"[TRANSFORM] attempt {attempt}: '{instruction}' no candidate leaf")
            continue
        k = cands[0]
        leaf = raw_env.LEAF_NAMES[k]
        raw_env.set_target_leaf(0, k)
        if leaf not in demos:
            fails["no_demo_for_leaf"] = fails.get("no_demo_for_leaf", 0) + 1
            print(f"[TRANSFORM] attempt {attempt}: '{instruction}' target {leaf}: no teleop demo of this leaf")
            continue

        # Probe this leaf's demos, least used first (random among equals)
        order = sorted(demos[leaf], key=lambda d: (uses.get(d[0], 0), rng.random()))[:args_cli.max_tries]
    if (leaf in LOW_LEAVES) != ("lowest" in instruction):   # label would contradict the images (as scripted_expert)
        fails["wrong_tier"] = fails.get("wrong_tier", 0) + 1
        print(f"[TRANSFORM] attempt {attempt}: '{instruction}' wrong_tier | target {leaf} is in the other height group")
        continue
    state0 = save_state()
    chosen, tried = None, []
    for name, seg_p in order:
        plan, n1 = make_plan(start, seg_p)
        result = probe(plan, n1)
        restore_state(state0)
        tried.append(f"{name}:{result}")
        if result == "ok":
            chosen = (name, plan, n1)
            break
        if result == "blowup":      # restoring joint states does not clear a blow-up: drop this plant pose
            break
    if chosen is None:
        reason = "probe_blowup" if tried[-1].endswith("blowup") else "no_plan"
        fails[reason] = fails.get(reason, 0) + 1
        print(f"[TRANSFORM] attempt {attempt}: '{instruction}' target {leaf} {reason} | {' '.join(tried)}")
        continue
    name, plan, n1 = chosen

    meta = {
        "instruction": instruction,
        "plant_pos": (raw_env.corn_plant.data.root_pos_w[0] - raw_env.scene.env_origins[0]).cpu().numpy(),
        "plant_quat": raw_env.corn_plant.data.root_quat_w[0].cpu().numpy(),
        "target_leaf": leaf,
        "source_episode": name,
    }
    # Let the restored state settle (and the cameras catch up) before recording; re-plan from the live start pose
    hold = torch.cat([start, torch.tensor([G_OPEN], device=dev)]).unsqueeze(0)
    for _ in range(5):
        obs, _, _, _, _ = env.step(hold)
    start_live = obs["policy"][0, 7:14].clone()
    plan[0:n1, 0:3] += (start_live[0:3] - start[0:3]) * torch.linspace(1.0, 0.0, n1, device=dev).unsqueeze(1)

    buf = {"wrist": [], "scene": [], "state": [], "action": [], "joint_targets": []}
    success, blowup, hold_lost, t_success = False, False, False, None
    if args_cli.post_hold:
        raw_env.cfg.success_terminates = False    # keep the episode running past success (probes need True)
    for step in range(min(len(plan) + HOLD_MAX, MAX_STEPS) + args_cli.post_hold):
        if t_success is not None:
            action = held_action                  # held frames: the action of the success step
        else:
            action = plan[min(step, len(plan) - 1)].clone().unsqueeze(0)
            action[0, 0:3] += torch.tensor(rng.normal(0.0, STEP_NOISE, 3), dtype=torch.float32, device=dev)
        if args_cli.record:
            buf["wrist"].append(raw_env.wrist_camera.data.output["rgb"][0, :, :, :3].cpu().numpy())
            buf["scene"].append(raw_env.scene_camera.data.output["rgb"][0, :, :, :3].cpu().numpy())
            buf["state"].append(obs["policy"][0].cpu().numpy())
            buf["action"].append(action[0].cpu().numpy())
        obs, _, terminated, truncated, _ = env.step(action)
        if args_cli.record:
            buf["joint_targets"].append(raw_env._joint_pos_targets[0].cpu().numpy())
        if terminated.any():
            success = True
            break
        if truncated.any():
            blowup = True
            break
        if args_cli.post_hold:
            g = raw_env.grasp_info
            if t_success is None and bool(g["success"][0]):
                t_success, held_action = step, action.clone()
            if t_success is not None and step - t_success >= args_cli.post_hold:
                success = int(g["hold_steps"][0]) >= raw_env.cfg.success_hold_steps + args_cli.post_hold
                hold_lost = not success
                break
            if t_success is None and step >= min(len(plan) + HOLD_MAX, MAX_STEPS) - 1:
                break                             # same give-up point as without --post_hold
    raw_env.cfg.success_terminates = True

    g = raw_env.grasp_info
    if success:
        n_success += 1
        tally = f"{instruction.split()[2]} {leaf}"
        per_target[tally] = per_target.get(tally, 0) + 1
        print(f"[TRANSFORM] attempt {attempt}: {leaf} ({instruction.split()[2]}) from {name} SUCCESS in {(step + 1) / 30:.1f} s "
              f"(approach {n1 / 30:.1f} s) | closure {g['closure'][0].item():.2f} | leaf points between fingers {int(g['n_inside'][0])}")
        if args_cli.record and save_episode(buf, meta):
            n_saved += 1
            uses[name] = uses.get(name, 0) + 1
            saved_per_instruction[instruction] = saved_per_instruction.get(instruction, 0) + 1
            if args_cli.max_saved and n_saved >= args_cli.max_saved:
                break
    else:
        reason = "physics_blowup" if blowup else ("lost_during_hold" if hold_lost else "recorded_run_failed")
        fails[reason] = fails.get(reason, 0) + 1
        print(f"[TRANSFORM] attempt {attempt}: {leaf} from {name} fail ({reason}, probed ok) | closure "
              f"{g['closure'][0].item():.2f} | leaf points between fingers {int(g['n_inside'][0])}")

n_tried = attempt + 1
print(f"[TRANSFORM] success {n_success}/{n_tried} ({100 * n_success / max(1, n_tried):.0f}%) | saved {n_saved}")
print(f"[TRANSFORM] failure reasons: {fails}")
print(f"[TRANSFORM] successes by instruction and leaf: {dict(sorted(per_target.items()))}")
print(f"[TRANSFORM] saved per instruction: {saved_per_instruction}")
print(f"[TRANSFORM] source demo uses: {dict(sorted(uses.items()))}")
env.close()
simulation_app.close()
