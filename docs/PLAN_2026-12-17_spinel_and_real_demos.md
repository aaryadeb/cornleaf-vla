# Plan for 2026-12-17: Spinel scene camera mount, then first real demos

Context: `docs/ROBOT_SESSION_2026-12-16_twist.md` (end section "End of session 2026-12-16 / resume here"). Run 6 failed
all 16 real trials (2-17): it cannot read the real cameras (visual sim-to-real gap). Real demos (co-training with sim)
are the direct fix; they lock in the camera geometry, so the mounts must be final first.

Nothing below is written yet (Aarya: hold off on code until decided).

## Open decisions (before the first demo)

1. **Start pose for the demos** must equal the start pose of the next policy trained on them: current
   `robot/real_start_pose.json` (2.2 cm from run 6's sim start, J3 0.2 deg from its real limit) or #39
   (joints -51.88 -108.57 -110.3 56.36 -88.51 3.15, >= 39 deg from every real limit, sim demos ready in
   `cornleaf_v2_sim_512_start39_hold` but rendered with the 12 deg wrist tilt).
2. **Wrist tilt: 0 deg** (recommended; no wedge). The tilt showed no clear gain in sim (run 8 53 % vs run 6 61 %) and the
   real wrist view is hardly used yet. If #39 is used, re-render its demos at tilt 0 (replay re-render; ideally in the
   same pass as domain randomization).
3. **SpaceMouse**: bring the SpaceMouse Compact and plug it into the robot PC (needs `hidapi` for the system python3).

## Part 1 (morning): Spinel mount

Goal: a mount that works physically, then make the SIM match the real camera (not the other way round).

1. Mount at the sim position as a starting point: 20 cm behind and 20 cm left of the Jackal centre, lens 26 cm above the
   floor, aimed at (30 cm forward, 38 cm left, 65 cm up) (REAL_ROBOT_SETUP step 6, `docs/scene_camera_mount.png`).
2. Physical check: solid bracket, cable routing, clearance from the arm (jog the arm slowly through a few training
   paths while watching that corner).
3. View check: arm at the start pose, plant at its nominal spot (30 cm forward, 38 cm left of the Jackal centre), live
   feed next to `robot/reference_frames/sim_scene_ep0001_start.png`. Move the camera if another spot is clearly better.
   Live view: same MJPEG-over-SSH-tunnel stream as on 12-16 (port 8090).
4. Calibrate:
   - **Intrinsics + distortion**: ~15 photos of a printed checkerboard (OpenCV 4.2 is on the robot PC). A 94 deg 3.6 mm
     lens likely has barrel distortion; the sim camera is a pinhole, so undistort every frame (to a 94 deg pinhole)
     before the policy / recorder sees it.
   - **Extrinsics (camera pose in the arm base frame)**: ArUco marker taped to the gripper, 10-15 arm poses with known
     Kortex tool poses, solve for the camera pose (`cv2.aruco` available).
   - **On Windows**: put the measured pose (and intrinsics) into the sim scene camera for the next re-render, so sim and
     real data share the same view.
5. Remember after every arm power cycle: `python3 robot/base_zone.py off` (the Base Protection Zone comes back ON).

## Part 2 (afternoon): real demo pipeline, then demos

To build (not started): `robot/real_teleop.py`
- SpaceMouse moves a target pose; the arm follows it with the same P-controller as `real_bridge.py` (gain 3, speed
  limits, reach cap), so recorded actions mean exactly what policy actions mean on the robot.
- Records at 30 Hz in the sim contract: wrist image (rot180, 640x480), undistorted Spinel image (640x480), state 14
  (joints 6, gripper 1, EE xyz 3, quat wxyz 4; sim/arm-base frame via `frames.py`), action 8 (target xyz, quat,
  gripper); saves `.npz` like the sim recorder. `to_lerobot.py` needs an option for real episodes (no `plant_pose`,
  no `joint_targets`).
- Controls: gripper toggle, save as success, discard. Success = as in sim: hold 1 s, no stalk contact.

Steps:
1. 3-5 practice demos through the whole pipeline; convert; check on Windows (load, replay/contract check, look at
   the videos).
2. Main collection once the round-trip works: ~20-50 demos per instruction, alternating `lowest` / `highest`; move and
   rotate the plant between demos within the training ranges (stalk 30 cm +/-10 forward, 38 cm +/-5 left, any
   rotation); approach smoothly, close once, hold (the policy learns from demos that close exactly once).

## Later (not tomorrow)

- ACT on the robot: copy `act_cornleaf_v2_highest_256x192` and `act_cornleaf_v2_lowest_512` `pretrained_model`
  folders by USB into `checkpoints/`, serve on port 5601, bridge `--port 5601`.
- Sim: run 6 eval with the wrist image blanked (how much it uses the wrist even in sim); domain randomization
  (lighting, leaf colour/texture, background, camera jitter) and occasional scene-camera dropout in training.
- Confirm which `highest` run got closest with a gripper close (Aarya said trial 14; logs say 11 or 12).
