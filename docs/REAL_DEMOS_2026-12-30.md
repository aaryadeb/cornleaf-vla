# Real demos 2026-12-30 (12 deg wedge, new camera mount): handoff to the Windows PC

137 SpaceMouse teleop demos on the real Gen3 Lite, recorded with `robot/real_teleop.py`. **129 usable: 119 to train on, 10 held out.**
Raw files: `robot/demos/real_start39_wedge12/episode_0000-0136.npz` on the robot PC (6.2 GB, not in git).
Checksums: `robot/real_start39_wedge12.sha256` (in the demo folder: `sha256sum -c <that file>`).
Keep the robot PC originals until the checksums pass on Windows.

## Which files to use

| | Files | Demos |
| --- | --- | --- |
| Leave out | 0001 0003 0004 0005 0008 0015 0073 0104 | 8 |
| Held out, never train on | 0024 0025 0028 0029 0034 0035 (day), 0048 0049 0076 0077 (night) | 10 |
| Train | all others | 119 (60 lowest, 59 highest; 26 day, 93 night) |

- Leave out: 0001, 0003, 0004, 0005, 0008 and 0015 took a different leaf than another demo with the same instruction and plant position;
  0073 was stuck at a joint limit; 0104 was rejected by Aarya while recording.
- Held out: 5 whole plant positions (one highest + one lowest each) that no training demo repeats; spots 1, 2, 2, 4, 3.
- **Labels of 0107-0115 were swapped while recording and corrected afterwards** (Aarya's OK; each checked against the height where
  the gripper closed). Use the files as they are; the originals in `robot/demos/backup_labels_2026-12-30/` have the WRONG label.

```
--exclude episode_0001.npz episode_0003.npz episode_0004.npz episode_0005.npz episode_0008.npz episode_0015.npz episode_0073.npz episode_0104.npz \
  episode_0024.npz episode_0025.npz episode_0028.npz episode_0029.npz episode_0034.npz episode_0035.npz \
  episode_0048.npz episode_0049.npz episode_0076.npz episode_0077.npz
```

## What is in the set (129 usable)

- Instructions: `grasp the lowest leaf, near the bottom of the plant` (65), `grasp the highest leaf, near the top of the plant` (64).
  41,543 frames at 30 Hz, 7.1-17.0 s per demo (median 10.7; the 2026-12-17 set 17.6).
- Lowest = the bottom-most leaf in reach, highest = the top-most in reach. Where the bottom leaf points away from the robot, the next
  one up counts as lowest. EE height at the close: lowest 0.10-0.36 m, highest 0.44-0.62 m (the sim tiers: 0.16-0.37 / 0.42-0.72).
- Real plant: mid-blade of the 4 reachable leaves at 43, 60, 77 and 87 cm above the floor (0.20, 0.37, 0.54, 0.64 m above the arm base).
- Start pose #39 in every demo, one close per demo at 4.6-14.6 s (median 8.0). Still time before the close > 0.3 s only in
  0037, 0068 and 0087 (the old set paused ~0.8 s, the cause of run 10 never closing).
- **Hold after the close command 1.9-4.4 s (median 2.6).** The gripper needs ~1.7 s to shut; then the demo goes on for 0.2-2.7 s
  (median 0.9) with the arm still (< 0.2 cm). 82 demos are shorter than `--keep_after_close 83`: the converter then keeps all frames.
- Plant about 35 cm forward and 40 cm left, turned ~45 deg after each pair; 4 spots (cm forward / left of the Jackal centre, by tape
  or by the stalk in the picture): 1 = 32/36, 2 = 32/41, 3 = 38/36, 4 = 38/41. All daylight demos are at spots 1 and 2.
- npz layout as in `docs/REAL_DEMOS_2026-12-17.md`, plus `light` ("day" 0000-0037, "night" = room lamps 0038-0136), `camera_settings`,
  `close_s`, `pause_before_close_s`, `hold_s`, `n_closes`. `plant_note` is empty. Use `light` from the file, not the clock time.

## Cameras

- Wrist: 12 deg wedge (= sim tilt 12). **Infrared projector OFF** (it was ON in the 2026-12-17 set): keep it off for real tests.
- Scene: Spinel as secured on 2026-12-29 (the mount the sim cameras were fitted to), raw pictures, not undistorted.
- **0000-0012: locked exposure and white balance; the wrist picture is ~14 % low in green (purple tint).** From 0013 on: automatic, neutral.
  Optional at conversion: multiply the wrist green channel of 0000-0012 by ~1.16. 8 of these 13 are usable.
- Real tests: cameras on automatic (`python3 robot/camera_lock.py auto`), as in most demos.

## Next steps (Windows)

1. Copy, check the checksums.
2. Convert with `to_lerobot.py --real --resize 512 384` and the `--exclude` list above; look at a few frames against the source.
3. Merge with the shifted sim set `cornleaf_v2_sim_512_start39_calib_shift7`, real about half of each batch. Do not add the
   2026-12-17 demos without asking: no wedge, other scene camera aim, projector on.
4. Ask Aarya before training. Before a checkpoint goes to the robot: `heldout_check.py` on the 10 held-out demos.
