# Robot PC session 2026-12-16: why the arm does not move under the VLA bridge (SOLVED: protection zone)

Follow-up to `ROBOT_SESSION_2026-12-13_debug.md` section 5 ("the arm does not move", OPEN).

## Result

**The arm's "Base Protection Zone" blocks all Cartesian motion.** With it enabled, Kortex accepts twist commands
(and Cartesian pose moves) without any error, switches to `ARMSTATE_SERVOING_MANUALLY_CONTROLLED` (9), and executes
zero velocity: the commanded tool pose never changes. With the zone disabled, the same twist (0.02 m/s up for
0.5 s) moved the tool 1.00 cm up, as commanded. Joint motion (joint trajectories, joint velocity) ignores protection
zones, which is why `move_to_start.py` and joint control always worked.

`real_bridge.py` and `twist_test.py` drive the arm only with Cartesian twists, so the policy could never move it.

The zone (unchanged, re-enabled after the test; full dump read with `rosservice call
/my_gen3_lite/base/read_all_protection_zones`):
- "Base Protection Zone", id 1, enabled: cylinder, origin (-0.05, 0, 0) in the arm base frame, dimensions
  [0.35, 0.17].
- "Jackal", id 10000, disabled: box at z -0.17, [2.0, 1.0, 0.3] (user-made).

Note: the start-pose area (tool ~0.17, 0.19, 0.32) and both test poses (tool 0.13, 0.37, 0.52 and 0.12, 0.20, 0.54)
are all within 0.35 m (horizontally) of the zone axis. How exactly Kortex applies the zone's height was not
checked; the on/off test is what shows the cause.

## What was ruled out on the way (all with the zone enabled)

| Test | Result |
| --- | --- |
| `twist_test.py` from a pose with >= 21 deg margin to every real joint limit (twice, before and after an arm reboot) | no motion; 3.00 cm / 10.00 deg error left. So the J3-near-limit start pose was not the cause |
| Twist in BASE, TOOL, MIXED frames; `send_twist_command` service; `send_twist_joystick_command` | no motion, no error reply |
| `play_cartesian_trajectory` 1 cm up | no motion, not even an ACTION_START notification |
| Joint velocity (`in/joint_velocity`, J6 5 deg/s for 1 s) | moved 4.97 deg |
| Kinova web app closed; no gamepad | no change (controllers listed by `get_all_connected_controllers`, types 2 and 3, are built-in entries) |
| Arm power cycle | no change |
| Topic wiring, message md5, units (driver converts rad/s -> deg/s), servoing mode (single level), twist soft limits (CARTESIAN_JOYSTICK 0.25 m/s, 45.8 deg/s), hard limits, tool config (z 0.13), payload, gravity, product config (L31, 6 DOF, L31 2F gripper), faults/warnings (0), operating mode (RUN) | all normal |
| Wi-Fi link (arm 192.168.0.222 via `wlp3s0`, no USB) | 0 % loss, ~6 ms RTT; joint commands work over it, so not the cause |

`abort_details: 55` seen on the action topic = `CONTROL_MANUAL_STOP`, i.e. our own stop command at the end of a probe.

## Twist tests with the zone disabled (Aarya approved; zone left OFF afterwards)

Zone toggled with a small script (`read_all_protection_zones` + `update_protection_zone`, same zone with
`is_enabled` flipped).

| Test | Pose | Result (remaining error after each move: up / down / turn / back) |
| --- | --- | --- |
| A: `twist_test.py` | J (81.6, -126.4, -121.3, -70.5, 18.3, 1.4), all margins >= 23 deg | 0.03 cm / 0.11 cm / 0.22 deg / 0.13 deg: **PASS** |
| B: `move_to_start.py --real_start --yes` then `twist_test.py` | real start pose, J3 -149.3 (0.2 deg from the limit), tool (0.171, 0.185, 0.320) | 1st try: "3 cm up" ended **4.76 cm** off (moved, but not to the target); down / turn / back passed |
| B, step 1 open loop (0.02 m/s up, 1 s) | same | 1.59 cm straight up; J3 moved away from the limit (-149.4 -> -148.1) |
| B, step 1 closed loop (twist_test's P-control, logged) | same | 3.00 cm up, 0.01 cm error |
| B repeated exactly (move_to_start, then twist_test) | same | 0.03 cm / 0.06 cm / 0.11 deg / 0.12 deg: **PASS** |

The one failed "3 cm up" in the first B run did not repeat (2 later runs from the same pose were clean). Its cause is
unknown; it came right after a large joint move (J1 -99 deg, J4 +89 deg, J5 -99 deg) to the start pose. If it
shows up again in a bridge run, the bridge log (`robot/logs/*.npz`) has the EE path.

Twist units (rad/s sent, driver converts) and the BASE frame directions are confirmed by these tests.

## First executed run and the arm link (2026-12-16 evening)

- Trial 1 (`robot/logs/20261216_195253_lowest_exec.npz`, run 6 10k, `lowest`, 5 cm/s, fixed sim scene image, real
  start pose, plant placed per setup step 6.5): **the arm moved under the policy**, tracking the target within
  0.5-1.5 cm; target went x 0.18 -> 0.36 m, z +4 cm, y ~constant (0.054 -> 0.067). Stopped at 7.5 s:
  `stale input: ['feedback']`.
- Cause: Wi-Fi. 30 s idle: `base_feedback` 30 Hz, max gap 3007 ms, 7 gaps > 100 ms; ping 2 % loss. A twist keeps
  running on the arm until the next command, so a dropout can let it travel at the last commanded speed.
- Fix: USB. `usb0` joins the bridge `br0` automatically (192.168.1.1/24); the arm answers at 192.168.1.10 through
  `br0` (ping 0.29 ms, 0 % loss). Do NOT give `usb0` its own address/route (it is a bridge port; that broke it).
  Driver relaunched with `ip_address:=192.168.1.10`: feedback 40 Hz, worst gap 30 ms, 0 gaps > 100 ms.
- Lighting (wrist D435 at the start pose): mean brightness 105 vs sim 115, but flatter (p95 158 vs 205) and warm;
  usable, more light on the plant would help contrast and motion blur.

## State at the end of the session / resume here

- Base Protection Zone: **OFF** on the arm (Aarya's choice for the tests; it does NOT survive an arm power cycle: run `base_zone.py off` after every arm restart).
  Turn on/off: `python3 robot/base_zone.py on|off|show`. Long-term: keep off for policy runs, or replace by a
  smaller zone that covers only the base (then re-run `twist_test.py`). Aarya's call.
- Arm link: USB, driver `ip_address:=192.168.1.10` (see above). Arm left where trial 1 ended, ~14 cm in front of the
  start pose (Kortex tool 0.31, 0.18, 0.33), closer to the plant.
- Start pose (discussed with Aarya): run 6 was trained from the sim start (J3 -153.9, past the real limit);
  `real_start_pose.json` is the closest reachable copy (2.2 cm off). Plan: a few run 6 trials from it as a
  closed-loop system test, then a #39 policy for the real evaluation (dataset `cornleaf_v2_sim_512_start39_hold`
  is ready, not trained; it was rendered with the 12 deg wrist tilt, so either a 12 deg wedge on the real D435 or
  re-render the #39 demos with tilt 0 first; then the bridge's start check must use #39, not `sim_start_pose`).
- **Next:** check the path is clear -> `python3 robot/move_to_start.py --real_start` -> trial 2:
  `python3 robot/real_bridge.py --instruction lowest --execute --max_lin 0.05 --scene_image
  robot/reference_frames/sim_scene_ep0001_start.png --wrist_rot180` (needs the D435 `rs_camera.launch` and the
  policy server running; plant per setup step 6.5; E-stop in hand). Label each run.

## Resumed 2026-12-16, ~22:00 (after a robot PC reboot and an arm power cycle)

- **Base Protection Zone was found ON** again (`base_zone.py show` -> True), although it had been left off. So either
  someone re-enabled it or the setting does not survive an arm power cycle: **check `base_zone.py show` after every
  arm restart.** Turned off again (Aarya); "Jackal" zone (id 10000) also confirmed off.
- Arm was not where trial 1 ended: tool (0.136, 0.192, 0.440) (moved between sessions).
- Restarted: D435 `rs_camera.launch`, policy server (run 6 10k, hashes OK), Kortex driver over USB
  (192.168.1.10 via `br0`): feedback 40 Hz, worst gap 27 ms, 0 gaps > 100 ms; no faults.
- `move_to_start.py --real_start --yes`: joint error 0.39 deg, tool (0.171, 0.185, 0.320). Ready for trial 2.
- **Trial 2** (`robot/logs/20261216_220707_lowest_exec.npz`, run 6 10k, `lowest`, 5 cm/s, same flags as trial 1): **f**
  (Aarya: arm moved but did not get close to a leaf). Full 20 s, stop = time limit; tool 19 cm forward/left, 3-4 cm
  down at the end; tracking 0.3-1.7 cm for 15 s, then 2-3 cm (27 % of steps at the 5 cm/s cap); gripper never
  closed (0.24-0.28). USB link clean: control dt 33 ms, no stale inputs. (Wrist orientation: see the arrow test below; an
  earlier note here that the raw frame had the floor on the left was wrong: the bridge logs the wrist image AFTER
  `--wrist_rot180`.)
- **Trial 3** (`robot/logs/20261216_221015_lowest_exec.npz`, same flags, from the start pose again): label `f` was
  entered by Claude before Aarya confirmed it (to be confirmed). Almost the same path as trial 2: 20 s time limit, ends
  at (0.31, 0.28, 0.29) vs (0.35, 0.27, 0.29), lowest z 0.278 vs 0.280, gripper never closed (max 0.28); 36 % of
  steps at the 5 cm/s cap. Two near-identical runs suggest the policy is mostly replaying a fixed motion and not
  reacting to the real wrist view (the scene input is a fixed sim image).
- **Wrist orientation dry runs** (arm at the start pose, 10 s each, `lowest`): with `--wrist_rot180`
  (`robot/logs/20261216_221150_lowest_dry.npz`) and without (`..._221205_lowest_dry.npz`). Mean position target
  identical to the mm (0.196, 0.060, 0.321) in both; per-dim action difference between the runs (0.002-0.009) is no
  larger than the jitter within one run (0.003-0.010). **Turning the wrist image 180 deg makes no measurable
  difference: the policy is close to ignoring the real wrist view**, so trials 2-3 follow the same path whatever the
  plant does. Orientation question therefore not settled by this test, and not what limits the runs.
- **Arrow test** (arm at the start pose, phone with a red arrow pointing at the ceiling held in front of the D435,
  frame from `/camera/color/image_raw`): the arrow points **left** in the raw image, so raw = world-up to the left;
  after `--wrist_rot180` (what the policy gets) world-up is to the **right** and the floor on the left. Sim wrist
  start frame (`reference_frames/sim_wrist_ep0001_start.png`): the tan ground is on the left, i.e. world-up to the
  right as well. So **`--wrist_rot180` looks correct** (keep it). Tentative only on the sim side (read from the ground
  colour in one frame); confirm on Windows from the sim wrist camera pose at the start. Note: `real_bridge.py` logs
  the wrist frames after the rotation, not raw.
- **Scene-image dry runs** (start pose, 10 s, `lowest`, `--wrist_rot180`, real wrist view unchanged): fixed scene
  `sim_scene_ep0001_start.png` (`robot/logs/20261216_222128_lowest_dry.npz`) vs `sim_scene_ep0000_lowest_start.png`
  (`..._222142_lowest_dry.npz`, different plant placement). Mean position target moved 1.5 cm (x 0.195 -> 0.210);
  per-dim action change x 0.015 and two orientation dims 0.045 / 0.023, i.e. 3-7x the run-to-run jitter
  (0.003-0.009; a repeat of the ep0001 run matched the earlier one within jitter). Gripper unchanged (open).
  **The scene image steers the policy; the wrist image hardly does.** Next: the real scene (Spinel) camera, so the
  scene input shows the real plant. Only the first chunk from a static arm is measured in a dry run; over a full
  run the effect may be larger.
- **Second arm power cycle: Base Protection Zone was ON again** -> confirmed: it does NOT stay off across arm
  restarts. Turned off again; `python3 robot/base_zone.py off` belongs in every startup after the driver.
- Scene camera stand-in (no Spinel yet): USB webcam "Sonix USB 2.0 Camera" (`0c45:6366`), started with
  `rosrun usb_cam usb_cam_node __name:=scene_cam _video_device:=/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0 _image_width:=640 _image_height:=480 _pixel_format:=mjpeg _framerate:=30`
  -> `/scene_cam/image_raw` (the bridge's default `--scene_topic`). Runs ~14 Hz in this light (auto-exposure).
  First frame: aimed too high, too close, a cable across the lens; being re-aimed to match `sim_scene_ep0001_start.png`.
- **Webcam wide mode:** at 640x480 the webcam shows only the middle of its sensor (957 of 1280 px across, full
  height; ORB match between modes). 1280x720 is 34 % wider, same height, and fits stalk + gripper. New
  `robot/scene_cam_convert.py bars|squash` turns it into 640x480 on `/scene_cam/image_640` (bars: 640x360 + 60 px
  black bars; squash: stretched). Bridge: `--scene_topic /scene_cam/image_640`.
- **Webcam dry runs** (start pose, 10 s, `lowest`, `--wrist_rot180`): bars `robot/logs/20261216_224541_lowest_dry.npz`,
  squash `..._224609_lowest_dry.npz`. Position target within 0.3 cm of the fixed sim image ep0001 run
  (0.195, 0.058, 0.319); two orientation dims changed 0.034 / 0.020 (3-5x jitter, the same dims ep0000 moved);
  gripper open. Bars vs squash: max dim 0.011, about jitter, so no real difference. Caveat: a dry run only shows the
  first chunk from a still arm, and even sim ep0000 vs ep0001 differ by only 1.5 cm there; an executed run is the
  real test.
- **Trial 4** (`robot/logs/20261216_224837_lowest_exec.npz`, webcam 1280x720 -> bars -> `--scene_topic
  /scene_cam/image_640`, otherwise as trials 2-3): **f**. **The path changed:** 34.9 cm of travel vs
  17-19 cm, end (0.51, 0.28, 0.30) vs (0.31-0.35, 0.27-0.28, 0.29) in Kortex; 10-19 cm away from trials 2/3 at
  t = 5/10/15 s, while trials 2 and 3 were within 1-2 cm of each other. Gripper never closed (max 0.28); 49 % of
  steps at the 5 cm/s cap; 20 s time limit. So a real scene image does steer the executed path, unlike the wrist view.
  Aarya: the arm moved a lot and extended fully out from the base (J2 -131 -> -81 deg, arm horizontal); the gripper
  ended near the tip of leaf 3 and kept going right (away from the robot), not toward the lowest leaf near the stalk.
  End joints (7.8, -80.8, -17.8, -12.4, -93.0, -32.5). Policy x reached 0.541 (bridge clamp `WS_MAX` x 0.55, the
  training workspace box); Kortex target up to 0.61 m horizontally from the arm base. The box clamp is the only
  limit; consider a tighter real-robot reach limit before more runs with a live scene camera.
- Arm back to the start pose after trial 4 (joint error 0.13 deg; plant cleared by Aarya first).
- **New `real_bridge.py --max_reach` (default 0.55 m):** caps the Kortex tool target's horizontal distance from the
  arm base axis (scales x, y; z and orientation untouched). Trials 2-3 reached 0.46 m, trial 4 0.61 m; the training
  plant range puts the stalk at <= ~0.51 m. Prints how many control steps were capped and logs `n_reach_capped`.
  Tested in a dry run with `--max_reach 0.15` (`robot/logs/20261216_225433_lowest_dry.npz`, test only): capped on
  109/109 steps, logged target reach 0.150 m.
- **Trial 5** (`robot/logs/20261216_225532_lowest_exec.npz`, as trial 4 + `--max_reach 0.55`): **f**, same as trial 4 (Aarya: ended near the tip of leaf 3);
  repeated trial 4's path (1-2 cm apart at 5-10 s, 4-5 cm at 15-20 s; trials 2-3 were 1-4 cm apart). Reach cap
  engaged from t = 11.5 s on 203/589 steps; max target reach 0.550 vs 0.606. Ended at (0.49, 0.25, 0.31), joints
  (4.9, -78.6, -18.5, -11.9, -97.7, -31.3): J2 still -79 deg (trial 4: -81), so **0.55 m does not keep the arm from
  stretching out**; it only stops it ~5 cm sooner. 65 % of steps at the 5 cm/s cap. Gripper never closed.
- Arm back to the start pose after trial 5 (0.14 deg). Webcam being moved further back (Aarya) to bring the plant
  closer to the sim scene camera's framing.
- **Deferred (Aarya): why run 6 hardly uses the real wrist view.** Likely: the scene camera carries "where" by
  design (ACT wrist-only lowest 47 % vs 71 %), the dry runs only tested the start pose, and the real wrist view is far
  from the unrandomized sim look. The 12 deg tilt targets the grasp phase, so it is not expected to change this.
  To do: sim eval of run 6 with the wrist image blanked; real dry runs with the arm placed near a leaf, wrist
  normal vs blanked; then domain randomization / scene-camera dropout in training.
- **Webcam moved back and tilted down** (Aarya, 3 steps checked against the sim view): stalk just left of centre,
  gripper fully in view on the right at mid-height, three leaves visible; plant base still just below the frame.
  Still 1280x720 + bars. Dry run (`robot/logs/20261216_230722_lowest_dry.npz`, start pose, 10 s): same as the
  close webcam setup within jitter (0.4 cm, max dim 0.011), i.e. the start-pose dry run cannot tell the two camera
  placements apart; an executed run is the test.
- **Trial 6** (`robot/logs/20261216_230830_lowest_exec.npz`, webcam moved back + tilted down, bars, `--max_reach
  0.55`): **f** (Aarya: same as trials 4-5); **same path as trial 5** (2-4 cm apart during the run, 0.4 cm at the end; end
  (0.49, 0.25, 0.32), joints (4.0, -80.0, -19.7, -8.6, -98.0, -31.9), J2 -80 = stretched out again). Reach cap on
  249/590 steps; gripper never closed. So the better webcam placement did not change where the policy goes.
- **Trial 7** (`robot/logs/20261216_231018_lowest_exec.npz`, repeat of trial 6; Aarya said stop during it, but the
  20 s run had already ended; bridge interrupted + `base/stop` sent, arm still; label pending): same path as
  trial 6 (1-3 cm apart), end (0.49, 0.24, 0.31), reach cap on 285/589 steps.
- **Trial 8** (`robot/logs/20261216_231232_lowest_exec.npz`, webcam switched to plain 640x480 = centre of the sensor,
  no converter, `--scene_topic /scene_cam/image_raw`; only the fingertips at the right edge; label pending): **same
  path again**, 1-5 cm from trials 6-7 (they are 1-3 cm from each other), end (0.50, 0.23, 0.33), reach cap on
  283/589 steps, gripper never closed. Webcam mode (wide + bars vs 640x480 crop) makes no difference.
- **Trial 9** (`robot/logs/20261216_231421_highest_exec.npz`, `--instruction highest`, otherwise as trial 8: webcam
  640x480): **f** (Aarya: did not reach a leaf; gripper closed slightly a few times); **completely different path: the instruction is used.** Tool went UP 31 cm
  (z 0.33 -> 0.67) and back toward the base (x 0.17 -> 0.08), reach <= 0.28 m (cap never hit), end (0.08, 0.19,
  0.64), joints (11.6, -67.8, -66.0, 55.0, -80.7, -1.8). **First gripper closes of any real trial**: at t 18.8 s
  and 19.6 s, each reopened within ~0.4 s (the sim "dithering at the close" pattern), then the 20 s limit ended it.
- Next (Aarya): repeat `highest` trials with the plant rotated between runs.
- **Trial 10** (`robot/logs/20261216_231725_highest_exec.npz`, `highest`, plant rotated 90 deg clockwise, 30 s,
  webcam 640x480): **f** (Aarya: did not reach a leaf); up again (max z 0.65, reach <= 0.30 m), following trial 9 for the first ~10 s
  (2-3 cm apart), then diverging: by 15-20 s 13-18 cm apart (trial 10 stays forward at x ~0.24, trial 9 went back
  to x 0.08). End (0.15, 0.12, 0.64), joints (-4.2, -43.9, -6.1, 64.2, -120.9, -8.8). Gripper never closed.
- **Trial 11** (`robot/logs/20261216_232139_highest_exec.npz`, repeat of trial 10: `highest`, plant still at 90 deg
  cw, 30 s): **f** (Aarya: gripper close to a leaf but did not land on it); first 10 s as trials 9-10, then **followed trial 9's path (1-5 cm), not trial 10's
  (13-16 cm away)**. So the trial 9 vs 10 split was NOT caused by the plant rotation: at the top the policy
  takes one of (at least) two endings from run to run. Gripper dithered from 24 s (open/close every ~0.5 s), then
  stayed closed for the last 2 s (cmd 0.99). End tool (0.06, 0.17, 0.65), only ~0.18 m out from the base axis,
  i.e. above the arm base, not at the plant (stalk ~0.42 m out). Joints (19.2, -61.8, -50.0, 63.8, -91.7, 0.5).
- **Trial 12** (`robot/logs/20261216_232436_highest_exec.npz`, repeat of trials 10-11, plant at 90 deg): **f**; followed trial 11 (0.6-3 cm to 25 s, 6 cm at the end), not trial 10 (8-14 cm). Gripper first close at
  21.6 s, dithered, closed at the end (cmd 0.99). End tool (0.10, 0.22, 0.66), joints (16.4, -46.5, -22.9, 49.1,
  -105.0, -7.7). So far `highest`: 3 of 4 runs take the "back toward the base + close" ending (9, 11, 12), 1 the
  "stay forward, no close" ending (10), with no link to the plant rotation.
- Plant moved a bit closer to the robot (Aarya) before trial 13; pre-flight checks skipped from here (Aarya).
- **Trial 13** (`robot/logs/20261216_232644_highest_exec.npz`, `highest`, 30 s, plant moved closer): **f** (Aarya: no plant contact, so the ~3 cm lag is a moving target, not contact);
  the "stay forward" ending like trial 10 (4-8 cm from it, 12-19 cm from trial 12). Climbed less (max z 0.62),
  went further forward (x ~0.35 in the policy frame, y ~0), gripper never closed. Tracking error stayed ~3 cm with
  the speed at the 5 cm/s cap for the last 10 s (trial 12: 3.5 cm/s), i.e. the target kept moving. End tool
  (0.21, 0.07, 0.60), joints (-14.0, -50.0, -3.7, 66.3, -127.6, -11.6).
- **Trial 14** (`robot/logs/20261216_232851_highest_exec.npz`, repeat of trial 13, plant closer): **f**;
  "stay forward" ending again, within 0.7-2 cm of trial 13 all the way; end (0.19, 0.08, 0.62); gripper never closed.
  With the plant closer, 2 of 2 runs took the "forward" ending (at 90 deg before: 1 of 3).
- Trial 15: Aarya chose --max_lin 0.15 (3x) for highest; all other limits unchanged.
- **Trial 15** (`robot/logs/20261216_233155_highest_exec.npz`, `highest`, 30 s, plant closer, **`--max_lin 0.15`**):
  **f** (Aarya: worse than the 5 cm/s runs); speed limit hit on only 2 % of steps (trials 13-14 at 5 cm/s: 88-90 %); median speed 5.9 cm/s,
  max 15. Same first 10 s as trial 14 (2 cm), then a different ending, 12-21 cm away: further out and lower, end
  tool (0.35, 0.20, 0.56), joints (-4.0, -48.4, -13.8, 7.7, -106.6, -15.7). Gripper never closed.
  **Target jitter:** over the last 10 s the policy's position target travelled 112 / 121 / 141 cm (trials 13 / 14 /
  15) for a net change of only 1.4 / 2.0 / 5.4 cm, i.e. it jumps back and forth ~0.6 cm per policy step. At 5 cm/s
  the arm could not follow that (hence the constant cap and ~3 cm lag); the jitter itself is the policy's.
- Plant moved a little back again (Aarya) before trial 16; trial 16 at `--max_lin 0.10`.
- **Trial 16** (`robot/logs/20261216_233430_highest_exec.npz`, `highest`, 30 s, plant moved a little back,
  `--max_lin 0.10`): **f** (Aarya: 10 and 15 cm/s both did far worse than 5); speed limit hit on 4 % of steps; tracking 0.7-1.7 cm. Followed trial 15's path
  (1-4 cm all the way), not trial 14's (12-21 cm): end tool (0.33, 0.23, 0.57), joints (1.2, -48.6, -18.4, 6.3,
  -105.3, -12.6). Gripper never closed. Target jitter as before (129 cm of target travel for 6.8 cm net in the
  last 10 s). So with the arm able to keep up (10 or 15 cm/s) the run takes the "out and lower" ending; at 5 cm/s
  the "forward" ending: the speed limit changes the outcome via the state the policy sees.
- Back to `--max_lin 0.05` for trial 17 (Aarya), plant where trial 16 had it.
- **Trial 17** (`robot/logs/20261216_233827_highest_exec.npz`, `highest`, 30 s, `--max_lin 0.05`, plant as in
  trial 16): **f** (Aarya: about the same as 15-16); took the **"out and lower" ending of trials 15-16** (1.6-5 cm from trial 16), not the
  "forward" ending of trials 13-14 at the same speed (14-19 cm away). Speed limit on 45 % of steps (trial 14: 90 %).
  End tool (0.32, 0.22, 0.57). Gripper never closed. **Correction:** the speed limit does NOT decide the ending
  (trial 16's note above is wrong): 5 cm/s gave both endings (13-14 forward, 17 out-and-lower), and neither speed
  nor plant position separates the runs cleanly (trial 15, plant closer, also went out-and-lower).
- **Aarya's summary of the highest series:** the best run got closer to a leaf and the gripper closed; all others
  were random and worse. Aarya named it trial 14, but the logs show no close command in trial 14 (gripper action
  max 0.26); the runs with closes were 9, 11 and 12 (12: closed for the last ~2 s). To confirm which run it was.

## End of session 2026-12-16 (~23:45) / resume here

- Arm at the real start pose; all processes started this session stopped (driver, D435, webcam, converter,
  streams, policy server). Both protection zones OFF (Base zone comes back ON after an arm power cycle).
- **Findings (trials 2-17, run 6 10k, all f):** with a fixed sim scene image the policy replays one motion; with any
  real scene image (webcam, any placement / mode) it takes a different default motion; `lowest` stretches out to
  the reach cap at a leaf tip, `highest` climbs and ends in one of ~3 endings that no change (speed, plant rotation,
  distance) predicts. The instruction is used (lowest vs highest differ a lot); the real wrist view hardly is;
  the policy target jitters ~0.6 cm per step. Best run: a `highest` run that closed near a leaf (Aarya; logs say
  trial 11 or 12, to confirm). Conclusion: run 6 cannot read the real cameras; the gap is visual sim-to-real,
  not mounts or limits.
- New today (uncommitted): `real_bridge.py --max_reach` (0.55 m), `robot/scene_cam_convert.py`, this doc, CLAUDE.md
  zone note.
- **Next (Aarya):** Spinel scene camera tomorrow (mount per REAL_ROBOT_SETUP step 6, compare with the sim view,
  then a few `highest`/`lowest` runs from a fixed plant); ACT test later (checkpoints not on the robot PC yet:
  copy `act_cornleaf_v2_highest_256x192` + `act_cornleaf_v2_lowest_512` `pretrained_model` folders by USB into
  `checkpoints/`, serve on port 5601, bridge `--port 5601`).
