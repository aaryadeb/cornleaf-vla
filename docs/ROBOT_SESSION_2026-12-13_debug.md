# Robot PC session 2026-12-13 (evening): camera check, VLA dry run, executed runs

Robot PC `cpr-j100-0864`, after a reboot at ~23:10. Run 6 10k SmolVLA checkpoint, Gen3 Lite on the Jackal.
Times are robot PC local time.

## Summary

- The dry run works end to end: arm driver, wrist D435, policy server and bridge, with no stale inputs and fast
  inference.
- **Open problem: the arm does not move under the bridge's velocity commands.** Two executed runs (22:10, 23:16) sent
  Cartesian twist commands at 30 Hz for 20 s and the arm did not move at all (0.0 cm of travel), with no driver error.
  Joint-trajectory moves (`move_to_start.py`) and manual control work.
- In both the dry and executed runs, the policy's targets never head for the plant. They cycle within ~4 cm of the
  start pose and the gripper never closes (see "Policy behaviour").
- The session was stopped at 23:2x by Aarya's request, with the arm away from the start pose (moved manually).

## 1. After the reboot: cameras

What the PC saw on USB:

| Device | State |
| --- | --- |
| Intel RealSense D435 (wrist), serial 935523024896 | OK, USB 3 (bus 2), `/dev/video0`-`5` |
| Microstrain GX5 IMU | OK. `usb 1-2 ... error -71` twice at boot, then enumerated on the retry: harmless |
| Jackal MCU | OK |
| 5M WDR front camera (`/usb_cam`) | **Missing from USB** |
| Logitech Brio rear, 2511LVF11WK8 (`/brio_rear`) | **Missing from USB** |
| Logitech Brio spare front, 2512LVC36YS8 (`/brio_front`) | **Missing from USB** |

- No kernel messages at all for the three USB webcams, and no USB hub enumerated. That points to cabling or an
  unpowered hub, not drivers.
- No camera driver starts at boot: `ros.service` launches only the base, accessories, Microstrain and the two VLP16s.
  Cameras are always started by hand (`agbot_vision_nav cameras.launch`, `realsense2_camera rs_camera.launch`).
- Separately: one Velodyne logs `Velodyne poll() timeout` every second (no data from that lidar).

## 2. Bring-up for the VLA run (what was started, and how)

| Component | Command | Check |
| --- | --- | --- |
| Arm driver | `roslaunch kortex_driver kortex_driver.launch arm:=gen3_lite ip_address:=192.168.0.222 gripper:=gen3_lite_2f start_rviz:=false start_moveit:=false` | `/my_gen3_lite/joint_states` 40 Hz |
| Wrist D435 | `roslaunch realsense2_camera rs_camera.launch color_width:=640 color_height:=480 color_fps:=30 enable_depth:=false enable_infra1:=false enable_infra2:=false` | `/camera/color/image_raw` 29.7 Hz |
| Policy server | `unset PYTHONPATH; conda activate lerobot061; python -u sim/scripts/corn_v2/policy_server.py --policy_path checkpoints/run6_10k/pretrained_model --port 5600 --resize 512 384` | `smolvla loaded`, `listening on localhost:5600` |

Gotchas:
- **Arm IP is 192.168.0.222** (reached over `wlp3s0`). `192.168.1.10` from older shell history (the 7-DOF Gen3)
  does not answer.
- The RealSense log shows repeated `control_transfer returned error ... Resource temporarily unavailable`: routine,
  and the stream runs at 30 Hz anyway.
- ROS sets `PYTHONPATH`. Unset it before `conda activate lerobot061`, or ROS's Python 3.8 packages leak into the env.

## 3. Dry run

Command (same settings as the 22:08 dry run):
```
python3 robot/real_bridge.py --instruction lowest \
  --scene_image robot/reference_frames/sim_scene_ep0001_start.png --wrist_rot180
```
- No scene (Spinel) camera: a fixed sim scene image stands in for it. `--wrist_rot180` is for the upside-down D435 mount.

### Problem: start-pose check refused the run
- The first two attempts stopped with `EE is 3.8 cm from the sim start pose` -> `too far from the start pose` (limit
  `--start_tol_cm 3.0`). Moving the plant does not affect this: the check compares only the arm's EE with the
  training start pose.
- **The sim start pose is not reachable on the real arm** (joint 3 limit). Use the recorded reachable pose:
  `python3 robot/move_to_start.py --real_start --yes`. It moved the arm (largest change 13 deg on joint 1) and
  finished with a joint error of 0.25 deg, gripper 0.25, Kortex tool pos (0.1703, 0.1852, 0.320). EE then 2.2 cm from
  the sim start, which passes.

### Result (log `robot/logs/20261213_231539_lowest_dry.npz`)
- Policy reply names `checkpoints/run6_10k/pretrained_model n_action_steps=15 latch=0`.
- Inference: first call 1.2 s, then a median of 13 ms, up to ~30 ms when a new chunk is computed. Well inside the 30 Hz loop.
- No stale inputs. Stopped at the 20 s time limit (563 control steps, 360 policy steps).
- The 22:08 dry run (`20261213_220805_lowest_dry.npz`) gave almost the same numbers.

## 4. Policy behaviour (dry and executed runs)

| Log | target x (m) | target y (m) | target z (m) | gripper cmd max |
| --- | --- | --- | --- | --- |
| 220805 dry | 0.180-0.221 | 0.054-0.073 | 0.313-0.338 | 0.27 |
| 231539 dry | 0.181-0.224 | 0.054-0.074 | 0.309-0.332 | 0.26 |

- The targets cycle with a ~4 s period: out ~4 cm in +x, then back to near the start. They never head toward the
  plant (stalk ~0.38 m to the left; the target y never passes ~0.07 m). The gripper never closes.
- In a dry run this is partly expected: the arm stays still, so the policy keeps seeing the start observation and
  replays the start of its plan. With the arm not moving in the executed runs either (section 5), there is
  **no evidence yet of how the policy behaves closed loop on the real robot**.
- The scene input is the fixed sim image, so moving the real plant changes only the wrist view.

## 5. Executed runs: the arm does not move (OPEN)

Command:
```
python3 robot/real_bridge.py --instruction lowest --execute --max_lin 0.05 \
  --scene_image robot/reference_frames/sim_scene_ep0001_start.png --wrist_rot180
```

| Log | EE travel | commanded linear speed | commanded angular (rad/s, before the driver's deg conversion) | stop |
| --- | --- | --- | --- | --- |
| 20261213_221030_lowest_exec | 0.0 cm | 0.030 m/s (constant at the cap) | median 0.29, max 0.43 | time limit |
| 20261213_231652_lowest_exec | 0.0 cm | 0.050 m/s (constant at the cap) | median 0.29, max 0.43 | time limit |

The EE (from `base_feedback`) stayed at (0.176, 0.055, 0.314) to the millimetre for 20 s in both runs.

Checked and ruled out:
- **Topic wiring:** the bridge publishes `kortex_driver/TwistCommand` on `/my_gen3_lite/in/cartesian_velocity`;
  `rostopic info` shows the driver (`/my_gen3_lite/my_gen3_lite_driver`) subscribed.
- **Arm state:** `base_feedback` shows `active_state: 7` = ARMSTATE_SERVOING_READY (normal), with fault and warning
  banks all 0.
- **Units:** the driver's `new_twist_cb` (`ros_kortex/kortex_driver/src/non-generated/driver/kortex_subscribers.cpp`)
  converts angular rad/s -> deg/s itself. `kortex_ros.send_twist` was changed tonight (uncommitted) to send rad/s.
  **The 22:10 run predates that fix**, so its rotation was sent ~57x too large (deg treated as rad again). The 23:16 run
  has the fix and still did not move, so units alone do not explain it.
- **Silent driver errors:** the callback logs `KDetailedException` as WARN, but a `std::runtime_error` only at
  DEBUG. Debug logging was turned on (`rosservice call /my_gen3_lite/my_gen3_lite_driver/set_logger_level
  "{logger: 'ros.kortex_driver', level: 'debug'}"`; **still on** until the driver restarts) and two zero twists were
  sent. The driver logged nothing. Not yet tested with a non-zero twist while debug logging is on.
- **Link to the arm:** joint-trajectory moves (`play_joint_trajectory` via `move_to_start.py`) and manual control
  work over the same Wi-Fi link.

Not known:
- Whether `robot/twist_test.py` (setup step 9) ever passed. The comment in `kortex_ros.py` ("rotations 57x too fast")
  suggests twists moved the arm at some point, but the arm driver was relaunched at 22:55 and 23:02, after the
  22:10 run.
- Whether the E-stop/pause was engaged during the 23:16 run, and whether the arm twitched at all.

Suggested next steps:
1. With debug logging on, run `python3 robot/twist_test.py` (3 cm up and back, 10 deg turn and back; E-stop in hand)
   and watch the driver output.
2. If it doesn't move: check for twist-specific errors at DEBUG level; check whether the Gen3 Lite needs a servoing
   mode or a `duration`/`reference_frame` setting other than the one sent; try a single
   `rostopic pub -r 30 /my_gen3_lite/in/cartesian_velocity ...` with a small z velocity; check the Kinova web app
   for a twist/velocity limit or a protection zone (`/my_gen3_lite/base/read_all_protection_zones`).
3. Only after twists move the arm: rerun the executed `lowest` run at 0.05 m/s.

## 6. Arm moved outside the scripts (23:19)

- A third executed attempt at ~23:20 was refused: `EE is 12.1 cm from the sim start pose`.
- With debug logging on, the driver logged a burst of `ACTION_START` / `ACTION_PAUSE` / `ACTION_ABORT` /
  `ACTION_FEEDBACK` notifications between 23:18:58 and 23:19:22, when no script of Claude's was running. That
  matches manual control (joystick or Kinova web app). The ABORTs at 23:18:58-59 may be the two zero twists from the
  test above.
- Kortex tool pos afterwards: (0.255, 0.189, 0.390), about 8.5 cm forward and 7 cm higher than where the last run
  left it.
- Before moving back to the start pose, check the path is clear (the plant was moved closer).

## 7. State at the end of the session

- Stopped at Aarya's request: a Kortex stop (`/my_gen3_lite/in/stop`) was sent, and no arm script is running.
- Still running in the background (started by Claude): the kortex driver, the D435 `rs_camera.launch`, and the policy
  server on port 5600. None of these moves the arm on its own.
- The arm is **not** at the start pose.
- Logs from this session: `robot/logs/20261213_231539_lowest_dry.npz`, `robot/logs/20261213_231652_lowest_exec.npz`
  (unlabelled).
- Uncommitted changes in the repo from earlier tonight: `CLAUDE.md`, `docs/REAL_ROBOT_SETUP.md`, `robot/kortex_ros.py`,
  `robot/move_to_start.py`, `robot/real_bridge.py`, plus the untracked `robot/frame_calib.json`,
  `robot/kortex_fk_check.py`, `robot/real_poses.json`, `robot/real_start_pose.json`.
