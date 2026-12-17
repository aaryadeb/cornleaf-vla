# Real demos 2026-12-17: handoff to the Windows PC

100 SpaceMouse teleop demos on the real Gen3 Lite, recorded with `robot/real_teleop.py` on the robot PC.
Raw files: `robot/demos/real_start39/episode_0000-0099.npz` (robot PC, 7.7 GB), copied to the Lexar USB drive as
`cornleaf_real_start39_2026-12-17/demos/` with `SHA256SUMS` (check with `sha256sum -c SHA256SUMS` in Git Bash).
Keep the robot PC originals until the checksums pass on Windows.

## What is in the set

- 50 `grasp the lowest leaf, near the bottom of the plant`, 50 `grasp the highest leaf, near the top of the plant`
  (alternating). 54,079 frames, 30 Hz, 13-27 s per demo (median 17.6 s).
- Every demo starts at start pose #39 (joints deg -51.88 -108.57 -110.3 56.36 -88.51 3.15), wrist tilt 0
  (no 12 deg wedge). Sim EE at the start: (0.20, -0.10, 0.40). Recording starts 5 frames before the first puck move.
- Grasp target: mid-blade, approach across the blade from the side away from the robot, as the scripted expert.
- One close per demo (gripper action 0.25 -> 1.0), held until the operator saved: **holds after the close are
  median 5.9 s, max 17.1 s**; sim demos end ~2.8 s after the close command. Trim at conversion.
- All labelled `success` (failed attempts were discarded during recording, not saved).

## Leave out at conversion

- 0005: arm stalled at a joint limit 0.7 s before the close (J2 at its real limit).
- 0013: arm stalled 1.7 s at the J3 limit while the action kept pointing 5 cm further (action and images disagree).
- 0050: regrasp (close 14.4 s, reopen 15.7 s, close 18.4 s); sim demos never reopen.
- Keep 0015 and 0062: they touched a joint limit but the arm kept tracking.

97 usable demos.

## npz layout (see the docstring of `robot/real_teleop.py`)

- `wrist_jpg`, `scene_jpg`: object arrays of JPEG bytes (quality 95), one per frame, 640x480.
  **Encoded from RGB via OpenCV, so `cv2.imdecode` returns BGR: convert to RGB.** Wrist already turned 180 deg
  (`--wrist_rot180`), so it matches the sim wrist view.
- `state` (T, 14) float32: joints 6 (rad), gripper 1, EE xyz 3, EE quat wxyz 4, in the sim EE frame and arm base
  frame (converted with `frame_calib.json`), same as sim.
- `action` (T, 8) float32: EE target xyz 3, quat wxyz 4, gripper 1 (0.25 = 75 % open, 1 = closed), same as sim.
- Real-robot extras (T, ...): `t` (s), `kortex_tool_pos`, `kortex_tool_quat`, `twist_lin`, `twist_ang`,
  `gripper_reading` (0-1), `joint_margin_deg` (closest joint's distance to its real limit; missing in
  0000, 0001, 0003).
- Scalars: `instruction`, `fps` (30), `start_joints_deg`, `plant_note` (empty), `args` (JSON of the teleop args),
  `real` (True), `label` ("success").
- No `plant_pos`, `plant_quat` or `joint_targets`: `to_lerobot.py` needs a `--real` mode that skips them, decodes the
  JPEGs (BGR -> RGB), trims the hold after the close to match the sim demos, and skips the leave-out list.

## Conditions to know about

- **D435 IR projector ON for all 100 demos.** It resets to on whenever the camera reconnects. Faint purple speckle
  on leaves within a few cm of the wrist camera. Keep it on for real tests too, for consistency.
- **Scene camera (Spinel 5M WDR, MJPEG 640x480, full sensor view, visible barrel distortion), NOT calibrated.**
  Mounted at the rear left of the Jackal top plate, about 20 cm left x 16 cm behind the Jackal centre (lens height not
  measured), looking at the plant past the arm. Its aim moved about 1 deg after episode 0035 (USB cable tug at 17:02).
  Reference frame: `robot/reference_frames/real_spinel_start39_2026-12-17_whitebg.png`.
- Background: white walls with a door; bright room. Plant (artificial corn) at roughly 35-40 cm forward and about
  40 cm left of the Jackal centre, rotated between demos; exact positions not noted.
- Teleop speed limits: 8 cm/s, 30 deg/s.

## Next steps (Windows)

1. Check the checksums, copy the demos into `C:/IsaacLab/outputs/corn_v2/real_demos/`.
2. Add `--real` to `to_lerobot.py` (see above); convert; reload through LeRobot and compare with the source.
3. Merge with the sim set for co-training, real oversampled to about half of each batch (CLAUDE.md).
   Re-render the #39 sim demos at wrist tilt 0 first if they still have the 12 deg wedge.
4. ACT on the same data first, as a check (CLAUDE.md).
