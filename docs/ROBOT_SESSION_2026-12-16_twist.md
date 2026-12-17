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

- Base Protection Zone: **OFF** on the arm (Aarya's choice for the tests; persists across reboots of the arm).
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
