# Overnight sim re-render with the calibrated cameras + randomization (Windows PC, 2026-12-29)

Aarya asked for this re-render on 2026-12-29 ("regenerate the sim data as planned overnight with the changed fixed
cameras and randomization"). **No training until Aarya approves.** Prepared on the robot PC; only `lens_warp.py` was
tested there, the Isaac parts below still have to be written and tested on Windows.

Recordings to replay (520 demos from start #39): `scripted_demos_start39`, `transformed_demos_start39`,
`teleop_own_start39` in `C:/IsaacLab/outputs/corn_v2/`. Out: `rerender_start39_calib/`, dataset
`lerobot/cornleaf_v2_sim_512_start39_calib` (repo_id `aarya/cornleaf_v2_sim_512_start39_calib`).

## 1. Get the files

`git pull`, then copy `sim/scripts/corn_v2/lens_warp.py` to `C:/IsaacLab/scripts/corn_v2/` **before** running
`sync_sim_code.sh` (it deletes the repo's sim folder and copies Isaac Lab over it). Run `python lens_warp.py`
(lerobot061): both errors must be under 1 px. Isaac Lab's Python needs cv2 for the warp inside the re-render.

## 2. Refit the scene camera aim (mount secured 2026-12-29)

- `camera_fit_scene.py --real <robot/reference_frames/real_spinel_start39_2026-12-29_secured.png> --calib
  "C:/Claude Code/robot/spinel_calib.json" --window 425 40 615 320`. Eye stays (-0.18, 0.15, 0.31) (Aarya: within 1 cm).
- Expect a roll of about 3 deg. `set_world_poses_from_view` (env __init__) cannot hold a roll: add a
  `scene_camera_aim_deg` (yaw, pitch, roll) to the env cfg and set the pose as a rotation, as `camera_fit_render.py`
  does with `aim_quat`. Keep the old eye/target path for evals of old checkpoints.
- Check: overlay sheet, real vs warped sim render at #39. Gripper and arm edge within ~5 px. Wrist: closed fingertips
  as in `real_wrist_start39_2026-12-21_wedge12_closed.png`, now with the optical centre included.

## 3. Lens warp in the renders

- Spawn both cameras at the wide sizes in `lens_warp.SCENE` / `WRIST` (scene 1408 x 1056, wrist 532 x 404), warp each
  frame to 512x384 before saving. Do the same in `scripted_expert.py --policy_port` evals of new checkpoints.
- The scene render has ~7.5x more pixels than before (it was 27 s per episode). Time 5 episodes first. If 520 episodes
  do not fit in the night, lower the 360 in `SCENE = make(scene_rays, 360.0)` (270 = 1/4 less detail, half the pixels).

## 4. Randomization, drawn once per episode and saved in the npz

| What | Range (first guess) |
| --- | --- |
| Scene camera pose | +/- 1 cm, +/- 2 deg around the fitted pose |
| Wrist camera pose | +/- 3 mm, +/- 1 deg (the mount is rigid and measured) |
| Sun | intensity x0.4-1.6, direction anywhere above 25 deg elevation, colour 2700-6500 K |
| Sky / background | half the episodes near-white or light grey (the real room has white walls), half other colours |
| Ground | brown, grey or beige, brightness +/- 40 % |
| Leaf colour | hue +/- 8 deg, saturation x0.7-1.2, brightness x0.6-1.3, per leaf a little different |

- **Leaves must stay green** (Aarya). Measured on the real plant (night lock, HSV hue, 5-95 %): 58-104 deg in the Spinel,
  52-96 deg in the wrist view. Check the sim leaves against that in the smoke test; if one looks yellow, brown or blue,
  halve the hue range.
- Keep the plant pose, the actions and the target leaf as recorded: only the picture changes.
- No dome light with `visible_in_primary_ray` (crashed before). Keep the black-frame check, and reject episodes whose
  mean brightness is over 235.
- Save the seed and every drawn value per episode, so an episode can be rendered again.

## 5. Order for tonight

1. Smoke test, 10 episodes: contact sheet next to a real frame. Leaves visible, no black or washed-out frames, replays
   still succeed. Show it to Aarya before the long run.
2. Full run: `--start_joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15 --real_limits --post_hold 45`, env default
   wrist tilt 12. It restarts by itself where it stopped. Then a retry pass.
3. Convert with `to_lerobot.py` (new folder name), then the contract replay on 5 episodes.
4. Pause Windows Update / forced reboots for the night (2026-12-12: a reboot killed the run at 278/537).

## Not in this run

- **Arm lag: no re-render needed.** On 25 of the old real demos the EE follows its target 10 frames later (0.33 s, error
  0.09 cm; it is the bridge's P-gain of 3). In the sim the EE is on the target at once, so sim labels lead by nothing and
  real ones by 0.33 s. Fix at conversion: sim pose action at frame t = recorded pose action at t + 10 (last one repeated),
  gripper column unchanged. It changes the action labels of the dataset: **ask Aarya first**, and keep an unshifted
  copy, because the open-loop contract replay only works on the unshifted actions.
  **Done 2026-12-30 with a shift of 7, not 10 (Aarya approved):** the sim EE is not on the target at once, it follows 3 frames
  later (measured on all 518 episodes; real 10). Copy: `cornleaf_v2_sim_512_start39_calib_shift7`, made by `shift_actions.py`.
- **Real plant size, measured 2026-12-30 (Aarya):** mid-blade of the 4 reachable leaves at 43, 60, 77 and 87 cm above the floor = 0.20, 0.37,
  0.54 and 0.64 m above the arm base (base at 0.234 m, which Aarya confirmed within small errors): two in the low band, two in the high band. Matches
  the sim; the 60 cm leaf sits at the top edge of the low band. Before that: Aarya still had to measure the leaf heights (sim bands: low 0.16-0.37 m, high 0.42-0.72 m, EE z at
  the grasp in the arm base frame, which is 0.184 m above the Jackal's `base_link`).
- More demos than the 520: a later decision.
