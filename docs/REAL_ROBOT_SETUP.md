# Running SmolVLA run 6 on the real robot (Jackal + Gen3 Lite)

Written 2026-12-13. Follow the steps in order. Steps 1-2 happen on the Windows training PC, the rest on the robot PC
(the AgBot / Jackal computer with the RTX 4060). Each step says how to check it worked; do not skip a check.

**What to expect.** Run 6 10k (61 % in sim) was trained on sim images only: flat blue sky, plain ground, no lighting or
colour randomization, and a sim plant whose leaves sit where the fake plant's may not. A zero-shot sim-to-real
success rate near 0 is quite possible. The point of this first test is to prove the whole chain works (cameras ->
policy -> arm, same frames and units as in sim) and to see *how* it fails, before collecting real demos.

**What is untested.** The robot-side code in `robot/` was written without ROS or the arm. Its message format and math
were tested on the Windows PC against the real policy (fake ROS replaying a sim demo: the policy reproduced the demo
to 0.7 cm and closed at the same step). The ROS names, Kortex units and Euler convention are best guesses from the
ros_kortex examples: steps 6, 7 and 9 exist to catch mistakes there before the policy moves the arm.

## Safety rules (every session)
- Hardware E-stop within reach whenever the arm can move. Nobody inside the arm's reach.
- Always do a dry run (no `--execute`) before an executed run after any change.
- Start slow: `--max_lin 0.03-0.05` m/s. Raise it only after several clean runs (sim demos: median 0.05, p95 0.18 m/s).
- Ctrl-C in the bridge sends a zero velocity and a Kortex stop. If anything looks wrong, Ctrl-C first, think later.
- The bridge stops by itself on stale camera/arm data, a policy error, or the 20 s limit.

---

## Step 1 (Windows PC): GitHub repo
The repo is this folder (`C:/Claude Code`): CLAUDE.md, RESULTS.md, `robot/` (real robot code), `sim/` (a copy of the
Isaac Lab scripts and env; the originals stay in `C:/IsaacLab`, refresh the copy with `bash sync_sim_code.sh` before
each commit), `docs/`. Not in git: `outputs/` (checkpoints, 60 GB), datasets, logs (`.gitignore`).
1. On github.com: New repository -> name `cornleaf-vla` -> **Private** -> no README / licence / .gitignore -> Create.
2. Give Claude the URL; it adds the remote and pushes (Git Credential Manager opens a browser login the first time).
3. Check: the repo page shows `CLAUDE.md`, `robot/`, `sim/`, `docs/`, and no `outputs/`.

## Step 2 (Windows PC): checkpoint and SmolVLM2 files onto a USB drive
The checkpoint is too big for git (865 MB).
1. Copy the whole folder
   `C:/Claude Code/outputs/smolvla_cornleaf_v2_512_vision/checkpoints/010000/pretrained_model`
   to the USB drive as `run6_10k/pretrained_model`.
2. Only if the robot PC has no internet: also copy
   `C:/Users/deb8/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct` (3.8 GB; the
   policy loads this base model's tokenizer and config on start-up; with internet it downloads ~2 GB by itself).
   Alternative to USB, if the two PCs can reach each other: `scp -r` (test first; the campus network blocked
   direct connections to the Windows PC before).

## Step 3 (robot PC): check the machine
Run these and keep the output (Claude on the robot will want it):
```
lsb_release -a          # Ubuntu version: Claude Code needs 20.04 or newer
rosversion -d           # ROS1 distro: expect noetic (Python 3). melodic = Python 2: stop and ask
nvidia-smi              # driver version and "CUDA Version" (decides the torch build in step 5)
free -h; df -h ~        # RAM (>= 4 GB free) and disk (>= 15 GB free)
curl -sI https://claude.ai | head -1     # internet: needed for Claude Code and pip
```
If the Ubuntu is older than 20.04, or ROS is melodic: stop here; the plan needs changing (Claude Code does not run,
and the bridge is Python 3).

## Step 4 (robot PC): clone the repo and install Claude Code
1. Git access to the private repo, easiest first:
   - GitHub CLI: `sudo apt install gh` (or see cli.github.com), `gh auth login` -> HTTPS -> browser/code login.
   - or a personal access token (github.com -> Settings -> Developer settings -> fine-grained token, read/write
     access to `cornleaf-vla` only) used as the password when git asks.
2. `cd ~ && git clone https://github.com/aaryadeb/cornleaf-vla.git && cd cornleaf-vla`
   Clone into your home folder, NOT into a catkin workspace: the robot scripts are plain rospy scripts run with
   `python3 robot/...`, not a ROS package (no package.xml), so nothing needs building.
3. Install Claude Code: `curl -fsSL https://claude.ai/install.sh | bash`, open a new terminal, then `claude doctor`.
4. Start it inside the repo: `cd ~/cornleaf-vla && claude`. Sign in with the same claude.ai account (it shows a
   URL/code; you can open it on another device if the robot PC has no browser).
5. What carries over: CLAUDE.md, RESULTS.md and this file (Claude reads CLAUDE.md automatically). What does not:
   this Windows conversation, Claude's memory and the Windows paths. A good first prompt there:
   > Read CLAUDE.md (especially "Robot PC") and docs/REAL_ROBOT_SETUP.md. We are at step 4 done. Check this machine
   > (step 3 output below) and help me with step 5. Ask before running anything that moves the arm.
6. Optional, to drive the robot-PC session from your laptop/phone: `claude remote-control` there, then open the
   session from claude.ai/code or the Claude app (outbound HTTPS only, no ports to open).

## Step 5 (robot PC): policy environment and policy server
1. Miniconda (if not installed): https://docs.conda.io/en/latest/miniconda.html (Linux x86_64 installer).
2. ```
   conda create -n lerobot061 python=3.12 -y
   conda activate lerobot061
   ```
3. PyTorch 2.11 with CUDA, matching `nvidia-smi`'s "CUDA Version": 12.8 or higher ->
   `pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128`.
   If it shows a lower CUDA version (older driver), use the matching index (cu126, ...) or update the driver.
4. `pip install -r robot/requirements_policy.txt`
5. Check: `python -c "import torch, lerobot; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), lerobot.__version__)"`
   -> `True NVIDIA GeForce RTX 4060 ... 0.6.1`.
6. Checkpoint from the USB drive:
   ```
   mkdir -p checkpoints && cp -r /media/$USER/<usb>/run6_10k checkpoints/
   cd checkpoints/run6_10k/pretrained_model && sha256sum -c ../../../robot/checkpoint_run6_10k.sha256 && cd -
   ```
   Every line must say OK. (No internet: copy the SmolVLM2 folder from step 2 to
   `~/.cache/huggingface/hub/` and `export HF_HUB_OFFLINE=1` before starting the server.)
7. Start the server (own terminal, keep it running):
   ```
   unset PYTHONPATH          # ROS sets it; it would mix ROS's Python 3.8 packages into the conda env
   conda activate lerobot061
   python sim/scripts/corn_v2/policy_server.py --policy_path checkpoints/run6_10k/pretrained_model --port 5600 --resize 512 384
   ```
   Check: it prints `smolvla loaded` and `listening on localhost:5600`. `--resize 512 384` turns the 640x480 camera
   images into the 512x384 the policy was trained on. GPU memory use should be ~2-3 GB (`nvidia-smi`).

## Step 6 (robot PC): ROS, cameras and the camera mounts
Two kinds of terminals from here on:
- **Policy server terminal**: `conda activate lerobot061` (step 5), nothing from ROS.
- **ROS terminals** (driver, cameras, every `python3 robot/...`): `conda deactivate` (until no `(base)` /
  `(lerobot061)` in the prompt), then `source /opt/ros/noetic/setup.bash` and
  `source ~/<kortex catkin ws>/devel/setup.bash` (the workspace where `kortex_driver` is built, e.g. `~/catkin_ws`),
  then `cd ~/cornleaf-vla`. Check: `python3 -c "import rospy, kortex_driver.msg"` prints nothing.
  The robot scripts need the system python3 (rospy + the kortex_driver messages), not conda's python 3.12.

1. Start the arm driver as you normally do, e.g.
   `roslaunch kortex_driver kortex_driver.launch arm:=gen3_lite ip_address:=<arm IP> gripper:=gen3_lite_2f`.
2. Check the names the robot code assumes (`robot/kortex_ros.py`), with `my_gen3_lite` = the robot name:
   ```
   rostopic list | grep my_gen3_lite          # /my_gen3_lite/joint_states, /base_feedback, /in/cartesian_velocity, /in/stop
   rosservice list | grep -E "send_gripper_command|play_joint_trajectory"
   rostopic echo -n1 /my_gen3_lite/joint_states       # names joint_1 .. joint_6 ?
   rostopic echo -n1 /my_gen3_lite/base_feedback | grep -E "tool_pose|gripper_feedback" -A2
   ```
   Any name that differs: fix it in `robot/kortex_ros.py` (Claude on the robot can do this).
   Gripper reading: open the gripper fully and close it fully (Kinova web app); `gripper_01()` must read ~0 and ~1.
3. Cameras, both 640x480 at 30 fps, colour:
   - D435: `roslaunch realsense2_camera rs_camera.launch color_width:=640 color_height:=480 color_fps:=30`
     -> `/camera/color/image_raw`.
   - Spinel: e.g. `usb_cam` with `image_width 640, image_height 480, framerate 30` -> set the topic with
     `--scene_topic` (default `/scene_cam/image_raw`).
   - Check: `rostopic hz <topic>` ~30, and the encoding is `rgb8` or `bgr8` (`rostopic echo -n1 <topic> | grep encoding`).
4. Mounts must match the sim (compare live images, `rqt_image_view`, with `robot/reference_frames/`):
   - **Wrist D435: NOT tilted** (run 6 was trained before the 12 deg tilt; no wedge for this checkpoint). Lens on
     the gripper's side plate, 65 mm to the side of the finger plane, ~50 mm behind the palm face, looking straight
     along the gripper axis (sim `wrist_cam_pos` (0.065, 0, 0.028) in the EE frame).
   - **Scene camera (Spinel 94 deg)**: rear-left corner of the Jackal, 20 cm behind and 20 cm left of the Jackal
     centre, lens 26 cm above the floor (~3 cm above the top plate), aimed at a point 30 cm in front of the Jackal
     centre, 38 cm to the left, 65 cm above the floor (about 20 deg yaw toward the plant, 36 deg up).
     Drawing: `docs/scene_camera_mount.png` (top view, side view, and what the camera should see).
5. **Plant placement** (as in training): stalk 30 cm in front of the Jackal centre (+/- 10 cm) and 38 cm (15 in) to
   its left (+/- 5 cm), any rotation. Leaves the policy reaches: low leaves ~16-37 cm above the arm base, high
   leaves ~42-72 cm (arm base is ~23 cm above the floor).

## Step 7: frame check (robot PC records, Windows PC computes)
The policy speaks in the sim's frames (EE link pose in the arm base frame, joint angles in radians). This step
proves the real arm reports the same thing.
1. Robot PC, plant away, arm clear: `python3 robot/record_real_poses.py`. Move the arm by hand control (Kinova web
   app / joystick) to 6-8 varied poses (high, low, reaching out, wrist turned), Enter at each, `q` to finish.
2. `git add robot/real_poses.json && git commit -m "real poses for the frame check" && git push`
3. Windows PC (Claude there can do it): `git pull`, then
   `isaaclab.bat -p sim/scripts/corn_v2/sim_fk_check.py --headless --poses "C:/Claude Code/robot/real_poses.json"`
   (or the copy in `C:/IsaacLab/scripts/corn_v2/`). It writes `robot/frame_calib.json`; commit and push it.
4. Must print **PASS** (the fitted tool -> sim EE offset agrees across poses within 1 cm / 2 deg). The offset itself
   should look like a few cm to ~15 cm along the tool axis (the sim EE link and the Kortex tool frame are both on
   the gripper). FAIL = a joint zero or sign, the base frame, or the Euler convention differs: do not continue;
   the per-pose numbers show which.
5. Robot PC: `git pull` (the bridge refuses to run without a passing `frame_calib.json`).

## Step 8 (robot PC): move to the start pose
Every training episode started from one arm pose (`robot/calib_poses.json`, `sim_start_pose`).
1. `python3 robot/move_to_start.py`: it prints current vs target joint angles and waits for Enter.
2. Known risk: the sim start pose has joint 3 at -153.9 deg. If the Gen3 Lite's joint 3 limit is smaller (check the
   arm's specs / web app), Kortex will refuse the move. Then stop and ask: the start pose has to be changed (needs
   new sim data or a test of how the policy copes with a nearby start).
3. Check: final joint error < 0.5 deg, gripper reading ~0.25 (75 % open), and the wrist camera view looks like
   `robot/reference_frames/sim_wrist_*_start.png` (plant in view the same way).
4. Other poses: `python3 robot/move_to_start.py --joints_deg J1 J2 J3 J4 J5 J6` (deg). It refuses a target past a
   real joint limit (Kinova URDF values) and warns within 5 deg. Confirmed 2026-12-15: the old start pose is 4.4 deg
   past the real J3 limit. New candidate start pose #39 (picture `docs/start_pose_39.png`, needs a retrained policy):
   `python3 robot/move_to_start.py --joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15`
   Near the old folded pose (for the twist test): `--joints_deg -20 -135 -145 20 -80 20`.

## Step 9 (robot PC): velocity command test (no policy)
`python3 robot/twist_test.py`: 3 cm up, back down, 10 deg turn about the vertical, back. Each move must go the
stated way, slowly, and end within 0.5 cm / 1 deg. Too fast/slow rotation = the Twist angular unit is wrong
(`kortex_ros.send_twist`, assumed deg/s); wrong direction = frame/convention problem. Fix before step 10.

## Step 10 (robot PC): dry run with the policy
Plant placed as in step 6, arm at the start pose (step 8), policy server running (step 5).
```
python3 robot/real_bridge.py --instruction lowest          # no --execute: nothing is sent to the arm
```
Check the printout: `EE is x cm from the sim start pose` (< 3), the policy reply names the run 6 checkpoint, the
targets start near the current EE and head toward the plant, inference times (first one slow, then ~10 ms with a
~150-300 ms chunk every 15 steps), and no `stopped: stale input`. The log goes to `robot/logs/*.npz` (images at
10 Hz, all states/actions).

## Step 11 (robot PC): executed runs
```
python3 robot/move_to_start.py --yes
python3 robot/real_bridge.py --instruction lowest --execute --max_lin 0.05
```
- Label each run when asked: `s` = gripper closed on the blade near mid-length, held 1 s, no stalk contact.
- Alternate `lowest` / `highest`; move/rotate the plant between runs within the step 6 ranges.
- After a few clean runs: `--max_lin 0.10`, then up to 0.15. Note that the arm lags the policy more at low speeds.
- Suggested first batch: 10 lowest + 10 highest. Bring the logs back (they are not in git: copy `robot/logs/` by
  USB/scp) and add a row to RESULTS.md (real, zero-shot).

## What to tell Claude on the Windows PC afterwards
Frame check numbers, whether the start pose was reachable, twist test result, inference times on the 4060, and the
labelled outcomes. Those decide the next step (real demos for co-training, visual randomization in sim, or fixes).
