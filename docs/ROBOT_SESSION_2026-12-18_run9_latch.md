# Robot PC session 2026-12-18: run 9 (co-trained SmolVLA) on the real robot, first real grasps with the grasp latch

Checkpoint: run 9 = `smolvla_cornleaf_v2_cotrain_s2/checkpoints/010000` (sim #39 + Spinel re-render + 97 real demos,
real ~53 % of samples; see CLAUDE.md "Run 9"). Copied from the Lexar USB to `checkpoints/cotrain_s2_10k/`, all 7
files pass `sha256sum -c robot/checkpoint_cotrain_s2_10k.sha256`.

## Result

- **First real successes of the project: 6/12 with the grasp latch** (`policy_server.py --latch 3`): lowest 3/6,
  highest 3/6. **Without the latch: 0/5.** Operator labels (Aarya), stored in each log's `label`.
- Run 9 reads the real cameras and follows the instruction: "lowest" goes toward the plant and down, "highest" toward
  the plant and up, in every trial (run 6 on 12-17 never did). Failures are the last few cm at the leaf.
- **Without the latch the policy hesitates at the leaf:** close flickers of 1-5 policy steps, too short for the fingers
  to move (trial 4: ~12 flickers in 14 s, gripper reading never above 0.45). The latch (3 consecutive close commands
  -> gripper closed + EE held until the end) turned these into real closes. In sim the latch gave no net gain
  (run 6: 60 % vs 61 %); on the real robot it is what made grasps happen.
- **Remaining failure modes:** (1) highest runs close 1-2 cm ABOVE the blade, the leaf touches the lower finger and
  slips out (trials 6, 10); (2) lowest closes above the blade without the lower finger getting under it (trial 17) or
  on air (trial 11); (3) a hard plant pose (leaves edge-on to the Spinel) gave no latch at all on highest (trial 16).
- **The plant layout decides which leaf the policy goes for.** The real demos alternate between two leaves per
  instruction (lowest: 21 demos at the very low leaf near the stalk base, close z < 0.20 m; 26 at a mid-low leaf,
  z >= 0.27; none between. Highest: two clusters, (0.38, 0.15, 0.45) x32 and (0.22, 0.22, 0.50) x18), and the
  choice went with how the plant was turned. With an unchanged plant the policy picks the same leaf every time;
  moving or rotating the plant switched it (trial 11 went to the mid-low height after the plant was moved left).

## All executed trials

`real_bridge.py --instruction <ins> --wrist_rot180 --execute --max_lin 0.05 --episode_s 60 --stop_after_close 2`,
from start pose #39 each time (`move_to_start.py --joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15`).
Logs `robot/logs/20261218_<time>_<ins>_exec.npz` (gitignored, robot PC only).

| # | log time | ins | latch | plant | result | notes |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 201640 | lowest | - | as found | f | down to the stalk base (z 0.13), 1-step close flickers, hovered below the leaves |
| 2 | 203519 | highest | - | | f | up to z 0.56 by the upper leaf, gripper output max 0.26, never closed |
| 3 | 204055 | lowest | - | not anchored | f | onto the stalk, flickered, pushed outward and **knocked the plant over** |
| 4 | 204546 | highest | - | base anchored | f | z 0.49, leaf across the wrist view, ~12 flickers, never physically closed |
| 5 | 204751 | lowest | - | | f | z 0.25, closed (2 s hold) a little above the leaf |
| 6 | 205446 | highest | 3 | | f | latched 30.1 s, z 0.53, above the leaf; leaf touched the lower finger, slipped out |
| 7 | 205807 | lowest | 3 | | **s** | latched 24.1 s, z 0.19, lowest leaf near the stalk |
| 8 | 210236 | highest | 3 | | **s** | latched 28.7 s, z 0.53; **arm fault at the end** (below) |
| 9 | 210837 | lowest | 3 | | **s** | latched 20.8 s, z 0.20 |
| 10 | 211421 | highest | 3 | moved left | f | latched 43.8 s, z 0.53, slipped out above the leaf again |
| 11 | 211754 | lowest | 3 | | f | went to mid-low height (z 0.31), closed past the stalk on air |
| 12 | 212105 | highest | 3 | rotated | **s** | latched 16.9 s, z 0.51 |
| 13 | 212248 | lowest | 3 | | **s** | latched 13.3 s, z 0.29 (mid-low leaf; counted by Aarya) |
| 14 | 212904 | highest | 3 | rotated 45 deg | **s** | latched 27.4 s, z 0.53 |
| 15 | 213138 | lowest | 3 | | f | latched 25.7 s, z 0.33, close miss |
| 16 | 213623 | highest | 3 | another 45 deg (hard) | f | no latch, hovered z 0.41-0.43, flickers, 60 s cap |
| 17 | 213857 | lowest | 3 | | f | latched 48.4 s, z 0.14, lower finger never got under the blade, closed above it |

Dry runs (no arm motion) before the first trial: `201225_lowest_dry`, `201301_highest_dry`, `201510_lowest_dry`
(2 s check of the new start check). Dry runs only show the first 0.5 s of motion (targets within 2 cm of #39; the
demos also move a median 1.1 cm in their first 0.5 s), so they cannot show the direction.

## Setup and checks

- Processes (logs `robot/logs/procs_20261218/`): driver `roslaunch kortex_driver kortex_driver.launch arm:=gen3_lite
  ip_address:=192.168.1.10 gripper:=gen3_lite_2f start_rviz:=false start_moveit:=false` (USB, `joint_states` 40 Hz);
  D435 `rs_camera.launch color 640x480@30, depth/infra off` (IR projector on, as in the demos); Spinel `usb_cam` ->
  `/scene_cam/image_raw` 29.7 Hz; policy server (lerobot061 python)
  `sim/scripts/corn_v2/policy_server.py --policy_path checkpoints/cotrain_s2_10k/pretrained_model --port 5600
  --resize 512 384 [--latch 3]`. Inference 12-35 ms per chunk (rare ~300 ms outliers), control loop ~28-30 Hz.
- **D435 on a USB 2.1 port failed** ("failed to set power state", re-enumerated mid-launch); on a USB 3 port (5 Gb/s)
  it starts fine.
- **Base Protection Zone was ON** (arm power-cycled since 12-17): `python3 robot/base_zone.py off`.
- **Spinel re-aimed against the real demos** (template match of the gripper region at #39 against demo frame 0, script
  kept in the session scratchpad as `aim_check.py`): it started +18..+26 px right / 0..+10 px down of the demos
  (~3 deg yaw; the demos themselves drifted 9-10 px over the session). Three nudges -> +4 / -1 px vs demo 0049,
  inside the demo drift. New reference: `robot/reference_frames/real_spinel_start39_2026-12-18_aligned.png`. Note:
  demo scene JPEGs decode to correct BGR with `cv2.imdecode` (do not channel-flip them).
- **Door behind the plant must be closed** (closed in every demo).
- **Anchor the plant base:** trial 3 pushed the stalk and knocked the plant over; every lowest run touches the stalk.
- Plant positions used: as found, anchored at the demo spot, moved left (~15-20 px left in the Spinel view, left edge
  of the demo range), rotated, rotated 45 deg more, rotated 45 deg more (leaves edge-on, hard).

## Code changes (committed today)

- `robot/real_bridge.py`: the start check compared the EE with the OLD sim start pose (19 cm from #39) and refused to
  start. It now compares the 6 joint angles with #39: `--start_joints_deg` (default #39), `--start_tol_deg` 2.0;
  `--start_tol_cm` removed. The check runs once before the policy starts and changes nothing the policy sees.
- `robot/move_to_start.py`: opens the gripper (0.25) BEFORE moving. A gripper left closed on a leaf dragged the plant
  along when the arm returned to #39 (Aarya).
- Backups `*.bak_2026-12-18` kept on the robot PC (not committed).

## Arm fault after trial 8

- At the end of trial 8 (gripper latched on a leaf of the anchored plant, arm holding its pose) joint 5 reported a
  FOLLOWING_ERROR -> base `JOINT_FAULT`, `active_state` 4; every command (twist, gripper) was then rejected
  (`ROBOT_IN_FAULT` in the driver log). Most likely the anchored leaf pulling on the wrist while the arm held still.
- Cleared with `rosservice call /my_gen3_lite/base/clear_faults "{}"` (Aarya OK): back to SERVOING_READY (state 7),
  zone stayed off, no repeat in the 9 trials after. If it recurs, try `--stop_after_close 1` (still >= the 1 s hold).
- Decode faults with `rostopic echo -n1 /my_gen3_lite/base_feedback` (base and per-actuator `fault_bank_a`) and
  `~/catkin_ws/src/ros_kortex/kortex_driver/msg/generated/{base/Base_SafetyIdentifier,actuator_config/SafetyIdentifierBankA}.msg`.

## Why the policy does not back off and re-approach (discussed with Aarya)

- No demo, sim or real, shows a recovery: every demo approaches once and closes once.
- The wrist camera cannot see the fingertips at wrist tilt 0, and the Spinel at ~1 m / 512x384 barely resolves
  "lower finger 1 cm above or below the blade", so the policy is nearly blind to the relation that matters.
- The latch forbids reopening by design.
- The gripper reads 1.0 on a hit and on a miss, so nothing in the state says a grasp failed.
- Next (Aarya will look into it later): recovery data. Pre-recorded recovery demos (many in sim: scripted expert closes
  1-2 cm above the blade, detects the miss, reopens, backs off, re-approaches; some by SpaceMouse on the real robot)
  plus DAgger-style real corrections (policy drives, operator takes over when it goes wrong). Leave the deliberate
  mistake out of training (mask it; with DAgger train on the takeover frames). Pair it with the 12 deg wrist wedge so
  the miss is visible, and give the latch a release rule (or drop it) so a recovery can happen.
- Left/right-of-the-stalk instructions were discussed and dropped: not agronomically meaningful. Better language
  targets: leaf position (ear leaf, uppermost fully collared leaf, lowest) and condition (yellowing, lesions).

## State at the end of the session / resume here

- Arm at #39, gripper open, no faults, Base Protection Zone off. All processes started today were stopped (driver,
  D435, Spinel, policy server); the Jackal's own ROS stack keeps running. Plant anchored, in the "another 45 deg" pose.
- Lexar still mounted at `/mnt/lexar` (`sudo umount /mnt/lexar` before unplugging).
- Next on the robot PC: more latch trials over plant poses for a proper success rate; recovery/DAgger recording mode
  in `real_bridge.py` (policy drives until the SpaceMouse is touched) when Aarya decides. Next on Windows: recovery
  demos in sim, wrist wedge re-render, and a sim-only #39 + Spinel baseline (run 9's sim 29 % is not attributed yet).
