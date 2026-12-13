"""
SmolVLA inference script for corn leaf grasping in Isaac Lab.

Runs the fine-tuned SmolVLA policy in the Isaac Lab simulation,
feeding wrist camera RGB images and joint states to get joint actions.

Usage (Isaac Lab Python):
    .\isaaclab.bat -p scripts\reinforcement_learning\rsl_rl\play_smolvla.py \
        --task Isaac-CornLeafGrasp-v0 \
        --num_envs 1 \
        --smolvla_path C:/Users/deb8/smolvla_output/checkpoints/010000/pretrained_model \
        --enable_cameras
"""

import argparse
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Run SmolVLA inference in Isaac Lab.")
parser.add_argument("--task",         type=str,   default="Isaac-CornLeafGrasp-v0")
parser.add_argument("--num_envs",     type=int,   default=1)
parser.add_argument("--smolvla_path", type=str,
    default="C:/Users/deb8/smolvla_output/checkpoints/010000/pretrained_model",
    help="Path to fine-tuned SmolVLA checkpoint")
parser.add_argument("--task_instruction", type=str, default="grasp the corn leaf")
parser.add_argument("--max_steps",    type=int,   default=2000)
parser.add_argument("--action_scale", type=float, default=1.0,
    help="Scale factor for SmolVLA actions before applying to joints")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True   # always need cameras for SmolVLA

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── imports after sim launch ──────────────────────────────────────────────────
import gymnasium as gym
import numpy as np
import sys
import torch

# Add lerobot to path
sys.path.insert(0, "C:/Users/deb8/lerobot_src/src")

from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.hydra import hydra_task_config
from isaaclab.envs import DirectRLEnvCfg

# ── load SmolVLA ──────────────────────────────────────────────────────────────
print(f"[SMOLVLA] Loading model from: {args_cli.smolvla_path}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

smolvla = SmolVLAPolicy.from_pretrained(
    args_cli.smolvla_path.replace("\\", "/")
).to(device).eval()

print(f"[SMOLVLA] Model loaded on {device}")
print(f"[SMOLVLA] Task instruction: '{args_cli.task_instruction}'")

# ── environment ───────────────────────────────────────────────────────────────
env_cfg_entry = "isaaclab_tasks.direct.corn_leaf_grasp:CornLeafGraspEnvCfg"

env = gym.make(
    args_cli.task,
    cfg=None,
    render_mode=None,
)
env.reset()
raw_env = env.unwrapped

# Override num_envs if needed
if args_cli.num_envs != raw_env.num_envs:
    print(f"[WARN] num_envs mismatch — using environment default: {raw_env.num_envs}")

N = raw_env.num_envs
print(f"[SMOLVLA] Running {N} environment(s)")

# ── action buffer — SmolVLA predicts chunk_size actions at once ───────────────
action_queue  = []   # list of (8,) action tensors to execute
chunk_size    = smolvla.config.chunk_size
n_action_steps = smolvla.config.n_action_steps

print(f"[SMOLVLA] chunk_size={chunk_size}, n_action_steps={n_action_steps}")

# ── main loop ─────────────────────────────────────────────────────────────────
step = 0
success_count = 0
episode_count = 0

while simulation_app.is_running() and step < args_cli.max_steps:

    # ── get wrist camera image ────────────────────────────────────────────────
    try:
        cam_data  = raw_env.wrist_camera.data
        rgb_raw   = cam_data.output["rgb"]   # (N, H, W, 4) RGBA uint8
        rgb_env0  = rgb_raw[0, :, :, :3]     # (H, W, 3) uint8 — use env 0
    except Exception as e:
        print(f"[WARN] Camera read failed: {e} — using zeros")
        rgb_env0 = torch.zeros(224, 224, 3, dtype=torch.uint8, device=device)

    # ── get joint state ───────────────────────────────────────────────────────
    joint_pos = raw_env.robot.data.joint_pos[0, raw_env._all_joint_ids]  # (8,)

    # ── run SmolVLA inference if action queue is empty ────────────────────────
    if len(action_queue) == 0:

        # Prepare observation for SmolVLA
        # Image: (H, W, 3) uint8 → (1, C, H, W) float32 normalized
        rgb_float = rgb_env0.float() / 255.0                     # (H, W, 3)
        rgb_chw   = rgb_float.permute(2, 0, 1).unsqueeze(0)      # (1, 3, H, W)

        # State: (8,) → (1, 8)
        state = joint_pos.unsqueeze(0).float()                    # (1, 8)

        obs = {
            "observation.images.wrist_rgb": rgb_chw.to(device),
            "observation.state":            state.to(device),
            "task":                         [args_cli.task_instruction],
        }

        with torch.inference_mode():
            # SmolVLA returns (1, chunk_size, action_dim)
            action_chunk = smolvla.select_action(obs)   # (1, 8) or (1, chunk, 8)

        # Handle both single action and chunk output
        if action_chunk.dim() == 2:
            # Single action (1, 8) — queue n_action_steps copies
            for _ in range(n_action_steps):
                action_queue.append(action_chunk[0])
        elif action_chunk.dim() == 3:
            # Chunk (1, chunk_size, 8) — queue all
            for t in range(min(action_chunk.shape[1], n_action_steps)):
                action_queue.append(action_chunk[0, t])

    # ── execute next action from queue ────────────────────────────────────────
    if len(action_queue) > 0:
        action = action_queue.pop(0)   # (8,)

        # Apply action scale and expand to all envs
        action_batch = action.unsqueeze(0).expand(N, -1) * args_cli.action_scale

        # Step environment
        _, _, terminated, truncated, _ = env.step(action_batch)

        # Check success/timeout
        if terminated.any() or truncated.any():
            ee_pos   = raw_env.robot.data.body_pos_w[0, raw_env._ee_body_id, :]
            dist     = torch.norm(ee_pos - raw_env._target_leaf_world[0]).item()
            success  = dist < 0.10
            episode_count += 1
            if success:
                success_count += 1
            print(
                f"[SMOLVLA] Episode {episode_count} done | "
                f"dist={dist:.3f}m | "
                f"{'SUCCESS' if success else 'TIMEOUT'} | "
                f"success_rate={success_count/episode_count:.1%}",
                flush=True,
            )
            action_queue.clear()
            env.reset()
    else:
        # No action — step with zeros
        env.step(torch.zeros(N, 8, device=device))

    step += 1

    if step % 100 == 0:
        ee_pos = raw_env.robot.data.body_pos_w[0, raw_env._ee_body_id, :]
        dist   = torch.norm(ee_pos - raw_env._target_leaf_world[0]).item()
        print(f"[SMOLVLA] step={step} dist={dist:.3f}m queue={len(action_queue)}", flush=True)

print(f"[SMOLVLA] Done. Episodes: {episode_count} | Success rate: {success_count/max(episode_count,1):.1%}")
env.close()
simulation_app.close()
