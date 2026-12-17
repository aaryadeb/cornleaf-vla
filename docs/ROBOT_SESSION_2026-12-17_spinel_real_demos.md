# Robot PC session 2026-12-17: Spinel scene camera mounted, run 6 retested, 100 real demos recorded

Plan for the day: `docs/PLAN_2026-12-17_spinel_and_real_demos.md`. Handoff for the demos:
`docs/REAL_DEMOS_2026-12-17.md`.

## Result

- **Spinel scene camera mounted and locked** at the rear left of the Jackal top plate, about 20 cm left x 16 cm
  behind the Jackal centre (lens height not measured), turned 10-15 deg right, looking up at the plant past the arm.
  NOT calibrated (no checkerboard; Aarya chose to skip it for now). Raw 640x480 MJPEG is recorded; undistort later.
- **Run 6 still fails with the real Spinel** (5 executed runs, all f). The visual sim-to-real gap remains.
- **Decisions (Aarya):** dry runs use the run 6 start pose (`robot/real_start_pose.json`); real demos use start pose
  #39 (joints deg -51.88 -108.57 -110.3 56.36 -88.51 3.15) with wrist tilt 0 (no wedge).
- **`robot/real_teleop.py` written and used: 100 real demos** (50 lowest / 50 highest, 97 usable), copied with
  checksums to the Lexar USB drive for the Windows PC. Committed and pushed (`3c94d70`).

## Spinel placement (morning)

- Front right corner: the arm hid about 40 % of the view. Rear left (plant side): good.
- Plant moved to the nominal spot (30 cm forward, 38 cm left of the Jackal centre); camera turned and tilted until the
  view matched the sim at the run 6 start pose (camera then at 15 L x 16 B).
- At #39 the near arm link hid the gripper body: camera slid 5 cm toward the plant side (about 20 L x 16 B) and turned
  10-15 deg right. Final view at #39: stalk x ~300 (sim ~310), gripper x ~480-570 (sim 470-560), gripper ~80 px
  higher than in the sim.
- Device: `/dev/v4l/by-id/usb-5M_WDR_Camera_5M_WDR_Camera_SN20210707-video-index0`; MJPEG 640x480 is a scaled full
  sensor view (same FOV as 2592x1944), 4:3, visible barrel distortion. Node:
  `rosrun usb_cam usb_cam_node __name:=scene_cam _video_device:=<by-id path> _image_width:=640 _image_height:=480
  _pixel_format:=mjpeg _framerate:=30` -> `/scene_cam/image_raw` (rgb8).
- **The Spinel USB link is fragile:** it dropped 4 times today (cable tugs while moving it, once when the arm returned
  to #39, and at 18:08 it stopped enumerating, `error -71`). Each tug moved the aim (~2 deg before the demos, ~1 deg
  after episode 0035). Secure the cable (strain relief at the mount), try another port or a powered hub.
- Reference frames: `robot/reference_frames/real_spinel_start39_2026-12-17.png` (living room spot) and
  `..._whitebg.png` (white-background spot used for all demos; current reference). Check the aim against it each
  session (phase correlation on the arm region, scratchpad script in the session log).

## Run 6 with the Spinel (all f)

- Dry runs at the start pose: the first chunk is the same with the Spinel and with a sim scene image (within ~1 cm),
  so dry runs cannot tell the cameras apart.
- `real_bridge.py` got `--stop_after_close S` (end once the gripper has stayed closed S s) and `--still_stop_s S`
  (end if the EE moved < 1 cm over S s), to run without a fixed time cap.
- Executed runs (logs `robot/logs/20261217_*_exec.npz`, all relabelled f):
  - 144825 lowest, 20 s cap: went forward to the reach cap, no close.
  - 144938 highest, 20 s cap: climbed, no close.
  - 145427 lowest: closed at 31 s, ended at 34 s by the first stop rule (it fired on a gripper flicker; rule changed to
    a sustained close).
  - 145722 highest, no cap: hovered around (0.35, 0.02, 0.59) for 120 s, never closed.
  - 150031 lowest, no cap: reached the low leaf tip after ~90 s, hovered, closed on air at ~95-111 s (Aarya: it tried
    the tip, hovered, missed, then closed).
- Conclusion: same as 12-16; real demos (co-training) are the fix.

## Real demo pipeline: `robot/real_teleop.py`

- SpaceMouse Compact (256f:c635) on the robot PC through hidapi (`pip3 install --user hidapi`, udev rule
  `/etc/udev/rules.d/99-spacemouse.rules` MODE 0666). Same decoding as the sim teleop (right, away, up); raw logger
  confirmed every sign. Operator stands on the robot's right facing the plant (`--facing_deg 90`).
- Same P-control as `real_bridge.py` (gain 3, reach cap 0.55 m, workspace clamp); teleop limits 8 cm/s, 30 deg/s.
- Keys: menu Enter = start (opens the gripper fully, moves to #39, sets 75 % open), i = switch instruction, q = quit;
  in a demo g = gripper, s = save, d = discard. Dry run by default (`--execute` to move), dry runs never save.
  Always `--wrist_rot180`. Instruction alternates after each save.
- Saves `episode_XXXX.npz` (JPEG q95 frames to save disk, ~76 MB per demo): idle start trimmed to 5 frames before the
  first move; 30 s limit from the first move.
- Joint-limit guard (added after stalls): beep + `[LIMIT]` line within 5 deg of a real limit, per-frame
  `joint_margin_deg` saved. Cause of the stalls: J3 (once J2) at -150 deg when the gripper was pulled close to the
  robot and low; Kortex then stops all Cartesian motion while the command continues.
- Grasp: mid-blade, across the blade from the side away from the robot (as the scripted expert); close, hold still
  ~3 s, then s.

## Collection

- Robot moved to a brighter spot with white walls (16:10), plant moved further forward (about 35-40 cm forward,
  ~40 cm left, rotated between demos; positions not noted). Practice demos before that were deleted.
- 100 demos 16:16-17:50, 0000-0099, all files complete, 30 Hz, one close each except 0050.
- Leave out: 0005 and 0013 (stalled at a joint limit), 0050 (regrasp). 0015, 0062 touched a limit but tracked: keep.
- Holds after the close: median 5.9 s, max 17.1 s (sim ~2.8 s): trim at conversion.
- **D435 IR projector ON in all 100** (it was turned off at ~16:00, then the D435 reconnected at 16:10 when the robot
  was moved and the projector reset to on). Kept on for consistency; keep it on for real tests too. To turn it off
  for good, start the D435 with depth disabled (the projector only fires while depth streams).
- Copied to the Lexar USB `cornleaf_real_start39_2026-12-17/` (demos + `SHA256SUMS`, handoff note, `real_teleop.py`,
  reference frame); all 100 checksums OK on the drive. Originals kept in `robot/demos/real_start39/` until Windows
  confirms.

## Robot PC notes learned today

- **Arm USB drop** (while moving the camera): the link came back by itself but the driver's services failed; restart
  the Kortex driver, and turn the Base Protection Zone OFF again (the arm had rebooted).
- **Disk:** 7.3 GB free after the demos (demos 7.7 GB). `swapspace` creates swap files in `/var/lib/swapspace` under
  memory pressure (it held ~6 GB this afternoon, then released it), so keep >= 7 GB free.
- **USB sticks over SSH:** `usbmount` auto-mounts every stick at `/media/usb0` inside systemd-udevd's private mount
  namespace (invisible to `mount`), with `sync` and owner root; while it exists, any new mount reuses those settings
  (`uid=1000` ignored). Remove it first:
  `sudo nsenter -t $(pgrep -o systemd-udevd) -m umount /media/usb0`, then
  `sudo mount -o uid=1000,gid=1000 /dev/sdb1 /mnt`.

## State at the end of the session / resume here

- Arm at #39, Base Protection Zone OFF. Still running from this session: Kortex driver, D435 node (projector on),
  run 6 policy server. Spinel node stopped (camera not enumerating). Teleop quit.
- **Next on Windows:** check `SHA256SUMS`, add a `--real` mode to `to_lerobot.py` (JPEG BGR -> RGB, no plant pose or
  joint targets, trim holds, skip 0005/0013/0050), convert, then co-train with the #39 sim demos (re-render them at
  wrist tilt 0 first), real about half of each batch; ACT on the same data first.
- **Next on the robot PC:** re-seat and secure the Spinel cable, check its aim against the white-background reference
  frame; delete the demo originals only after Windows confirms the checksums (ask Aarya).
