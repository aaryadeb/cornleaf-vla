# Plan: moving the project to the real robot (Jackal + RTX 4060)

Written 2026-12-11. Started 2026-12-13: repo made from this folder; step-by-step guide in docs/REAL_ROBOT_SETUP.md.
Recipe and paper plan (Claude Doc): https://claude.ai/artifact/WfugmLFJfRtZiNcCDj6HrB

## Code and context
- Make one private git repo for the project: `CLAUDE.md`, `RESULTS.md`, this file, `scripts/corn_v2/`, the env folder
  `source/isaaclab_tasks/isaaclab_tasks/direct/corn_leaf_grasp/`, and a new `robot/` folder for the ROS bridge.
  Today none of it is in our own repo: `C:/Claude Code` is not a git repo, `C:/IsaacLab` is the upstream Isaac Lab
  clone owned by another user account.
- Clone the repo on the Jackal. Add a "Robot PC" section to CLAUDE.md with its Linux paths.
- Copy the auto-memory notes into CLAUDE.md (memory is stored per machine: `~/.claude/projects/<project>/memory/`).

## Checkpoint
- Only `checkpoints/<step>/pretrained_model/` is needed: 865 MB for SmolVLA run 6 10k
  (`C:/Claude Code/outputs/smolvla_cornleaf_v2_512_vision/checkpoints/010000/pretrained_model`); the full checkpoint
  with training state is 1.5 GB.
- Too big for plain git. Move by USB drive, or `scp`/`rsync` if the two machines reach each other (the campus network
  blocked direct connections to this PC before: test first). A private Hugging Face model repo also works but uploads
  the model to an outside service (Aarya's call).

## Software on the Jackal
- Policy in its own conda env: LeRobot 0.6.1 + CUDA PyTorch for the RTX 4060, separate from ROS's Python (Ubuntu
  20.04's Python 3.8 is too old for LeRobot). Talks to ROS through the existing ZeroMQ bridge
  (`policy_server.py` logic: images 640x480 -> 512x384, state, instruction -> 8-D action).
- Still open (CLAUDE.md): Ubuntu / ROS version, NVIDIA driver and CUDA version on the AgBot PC.
- Real robot needs async chunk inference (one chunk every 15 steps at 30 Hz).

## Claude Code on the Jackal
- Supported on Ubuntu 20.04+, x64 or ARM64, 4 GB+ RAM, internet access. Install:
  `curl -fsSL https://claude.ai/install.sh | bash`, then sign in with the claude.ai account; `claude doctor` checks it.
- Sessions are stored per machine (`~/.claude/projects/<project>/<session-id>.jsonl`); resuming a session on another
  machine is not supported. Context travels through CLAUDE.md / RESULTS.md in the repo.
- Ways to work there:
  1. Claude Code directly on the Jackal, in the cloned repo (recommended).
  2. Remote Control: `claude remote-control` on the Jackal, driven from claude.ai/code or the phone app (outbound
     HTTPS only).
  3. Claude Desktop app SSH session from this PC to the Jackal (needs key-based SSH reachable from here).

Docs: https://code.claude.com/docs/en/setup.md, https://code.claude.com/docs/en/sessions.md,
https://code.claude.com/docs/en/remote-control.md, https://code.claude.com/docs/en/desktop.md
