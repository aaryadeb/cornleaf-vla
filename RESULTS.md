# Corn Leaf VLA v2: training runs and results

All sim evals: `scripted_expert.py --policy_port 5600 --attempts 20 --seed 200 --instruction {highest|lowest}`, success = env success check, counted on reachable poses (poses the expert probe drops as no_plan / probe_blowup / wrong_tier are excluded). About 18 poses per cell, so one pose is ~6%. Same seed does not give identical poses across policies (episode length changes the env RNG use).
Eval logs: `C:/IsaacLab/outputs/corn_v2/eval_<tag>.log`; rollouts: `C:/IsaacLab/outputs/corn_v2/eval/<tag>/`. Checkpoints and training logs: `C:/Claude Code/outputs/<run>/` and `<run>.log`. Training via `C:/IsaacLab/scripts/corn_v2/lerobot_train_win.py` (LeRobot 0.6.1, env `lerobot061`, RTX 4000 Ada).

## Datasets

| Dataset (`C:/IsaacLab/outputs/corn_v2/lerobot/`) | Episodes / frames | Cameras | Images | Instruction wording |
| --- | --- | --- | --- | --- |
| `cornleaf_v2_sim_all` | 537 / 93,817 | wrist 86 deg + old high scene camera (not buildable) | 256x256 | "... reachable leaf" |
| `cornleaf_v2_sim_all_wrist` | 537 | wrist only | 256x256 | old |
| `cornleaf_v2_sim_512` | 527 / 92,154 | wrist 55 deg (fx 615) + plate camera #7 (94 deg) | 512x384 | old |
| `cornleaf_v2_sim_512_wrist` | 527 | wrist only | 512x384 | old |
| `cornleaf_v2_sim_512_to256x192` | 527 / 92,154 | as sim_512 | 256x192 (PIL bilinear) | old |
| `cornleaf_v2_sim_256x192_clean` | 499 / 87,674 | as sim_512 | 256x192 | new: "grasp the lowest leaf, near the bottom of the plant" / "grasp the highest leaf, near the top of the plant" |
| `cornleaf_v2_sim_512_clean` | 499 / 87,674 | as sim_512 | 512x384 | new |
| `cornleaf_v2_sim_512_tilt12_hold` | 502 / 110,661 | wrist fx 603.5 tilted 12 deg toward the fingers + plate camera #7 | 512x384 | new (wrong-tier skipped) |
| `cornleaf_v2_sim_512_start39_tilt0_spinel` | 517 / 114,939 | start pose #39, real joint limits, wrist tilt 0 (fx 603.5) + Spinel scene camera as measured (eye (-0.18, 0.15, 0.31), pitch 16) | 512x384 | new (+45 held frames) |
| `cornleaf_v2_real_start39` | 97 / 42,417 | REAL: D435 wrist (no wedge) + Spinel, trimmed to first close + 83 frames | 640x480 -> 512x384 | new |
| `cornleaf_v2_cotrain_start39_spinel` | 614 / 157,356 | the two above merged (sim eps 0-516, real 517-613) | 512x384 | new |
| `cornleaf_v2_sim_512_start39_calib_shift7` | 518 / 115,200 | start pose #39, wrist tilt 12 + Spinel, both through the measured real lenses, random looks, arm targets shifted 7 frames | 512x384 | new (+45 held frames) |
| `cornleaf_v2_sim_512_start39_newgrip_shift7` | 512 / 111,708 | same demos as calib_shift7, re-rendered 2026-12-31 with the fixed gripper (real force, 1.6 s close) and white / dark fingers | 512x384 | new |
| `cornleaf_v2_real_start39_wedge12` | 119 / 37,960 | real demos 2026-12-30, 12 deg wedge, 10 more held out | 512x384 | new |
| `cornleaf_v2_cotrain_start39_newgrip` | 631 / 149,668 | the two above merged (real from episode 512; x3 = 50% real); not trained yet | 512x384 | new |

"Clean" = 28 episodes whose target leaf was in the other height group dropped (`sim_256x192_clean_dropped.txt`).

## ACT (no language input: one policy per instruction)

Common: batch 32, 15k steps, lr 1e-5, chunk 50, n_action_steps 50, ~11 epochs of the instruction's episodes. Seed 1000 unless noted.

| Run (`outputs/act_cornleaf_v2_*`) | Dataset | Instruction | Seed | Final loss | Success | Date |
| --- | --- | --- | --- | --- | --- | --- |
| `highest` | sim_all (256x256) | highest | 1000 | 0.052 | 14/18 (78%) | 2026-12-06 |
| `lowest` | sim_all (256x256) | lowest | 1000 | 0.058 | 12/17 (71%) | 2026-12-06 |
| `highest_wrist` | sim_all_wrist | highest | 1000 | 0.059 | 13/18 (72%) | 2026-12-07 |
| `lowest_wrist` | sim_all_wrist | lowest | 1000 | 0.062 | 9/19 (47%) | 2026-12-07 |
| `highest_512` | sim_512 | highest | 1000 | 0.055 | 8/20 (40%) | 2026-12-07 |
| `lowest_512` | sim_512 | lowest | 1000 | 0.063 | 11/19 (58%) | 2026-12-07 |
| `highest_512_wrist` | sim_512_wrist | highest | 1000 | 0.064 | 10/20 (50%) | 2026-12-07 |
| **`highest_256x192`** | sim_512_to256x192 | highest | 1000 | 0.055 | **16/19 (84%)** | 2026-12-08 |
| `lowest_256x192` | sim_512_to256x192 | lowest | 1000 | 0.061 | 1/18 (6%) | 2026-12-08 |
| **`lowest_256x192_seed2000`** | sim_512_to256x192 | lowest | 2000 | 0.059 | **12/19 (63%)** | 2026-12-08 |

Throughput: 7 steps/s at 256x256, 6.5 at 256x192, 2.45 at 512x384. Seed variance is large (lowest 256x192: 1/18 vs 12/19).

## SmolVLA (both instructions in one policy)

Common unless noted: from `C:/Users/deb8/models/smolvla_base`, batch 32, chunk 50, n_action_steps 15, warmup 1000 steps then cosine decay to 2.5e-6 (scaled per group), `scheduler_decay_steps` = steps, seed 1000, camera rename map wrist -> camera1, scene -> camera2, vision encoder frozen. "LM" = the SmolVLM language model; "expert" = the action expert (100M).

| Run (`outputs/smolvla_cornleaf_v2_*`) | Dataset | Start from | Trained parts (params) | Steps / batch | LR | Final loss | Highest | Lowest | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 `sim` | sim_all 256x256 | smolvla_base | expert (100M) | 15k / 32 | 1e-4 | 0.030 | 6/18 (33%) | 13/19 (68%) | 19/37 (51%) |
| 2 `256x192_lm` | sim_512_to256x192 | smolvla_base | expert + LM (306M) | 15k / 32 | 1e-4 all | 0.021 | 11/18 (61%) | 4/19 (21%) | 15/37 (41%) |
| 3 `256x192_clean` (control) | 256x192_clean | smolvla_base | expert (100M) | 15k / 32 | 1e-4 | 0.030 | 7/17 (41%) | 5/17 (29%) | 12/34 (35%) |
| 4 `256x192_lmlow` | 256x192_clean | smolvla_base | expert + LM (306M) | 15k / 32 | LM 2e-5, rest 1e-4 | 0.029 | 5/16 (31%) | 6/19 (32%) | 11/35 (31%) |
| 5 `512_clean` | 512_clean | smolvla_base | expert (100M) | 15k / 32 | 1e-4 | 0.030 | 7/17 (41%) | 10/19 (53%) | 17/36 (47%) |
| **6 `512_vision`, 10k** | 512_clean | run 5, 15k | expert + LM + vision (393M) | 10k / 16 | vision + LM 2e-5, rest 5e-5 | 0.023 | **11/18 (61%)** | **11/18 (61%)** | **22/36 (61%)** |
| 6 `512_vision`, 5k | | | | | | 0.032 | 7/16 (44%) | 7/18 (39%) | 14/34 (41%) |
| 7 `512_vision2`, 10k | 512_clean | run 6, 10k | expert + LM + vision (393M) | 10k / 16 | vision + LM 2e-5, rest 5e-5 | 0.020 | 10/17 (59%) | 11/18 (61%) | 21/35 (60%) |
| 7 `512_vision2`, 5k | | | | | | 0.025 | 5/18 (28%) | 10/17 (59%) | 15/35 (43%) |
| 6 `512_vision`, 10k, re-eval on **50 + 50 poses** (`--wrist_tilt_deg 0`, 2026-12-13) | | | | | | | 28/43 (65%) | 25/44 (57%) | 53/87 (61%) |
| 8 `tilt12_hold_s2`, 10k (**50 + 50 poses**) | 512_tilt12_hold (+45 held frames after success) | s1 = run 5 recipe on the same data (15k, loss 0.024) | expert + LM + vision (393M) | 10k / 16 | vision + LM 2e-5, rest 5e-5 | 0.019 | 26/42 (62%) | 21/46 (46%) | 47/88 (53%) |
| 9 `cotrain_s2`, 10k (2026-12-18, **real deploy candidate**; sim eval at start #39, real limits, tilt 0, Spinel camera) | cotrain_start39_spinel, real oversampled x3 = 53% of samples | s1 = run 5 recipe on the same data (15k, loss 5k 0.052 / 15k 0.027) | expert + LM + vision (393M) | 10k / 16 | vision + LM 2e-5, rest 5e-5 | 0.021 (5k 0.026) | 4/16 (25%) | 6/18 (33%) | 10/34 (29%) |
| 10 `cotrain75_s2`, 10k (2026-12-19, real-robot comparison with run 9, `docs/PLAN_cotrain_real75.md`) | cotrain_start39_spinel, real oversampled x8 = 75% of samples | s1 = run 5 recipe on the same data (15k, loss 5k 0.045 / 15k 0.024) | expert + LM + vision (393M) | 10k / 16 | vision + LM 2e-5, rest 5e-5 | 0.017 (5k 0.022) | - | - | - |
| 11 `simonly_s2`, 10k (2026-12-30, paper policy A, sim only; eval with `--real_lens`, start #39, real limits, `--latch 3`) | sim_512_start39_calib_shift7, colour augmentation | s1 = run 5 recipe on the same data (15k, loss 0.024) | expert + LM + vision (393M) | 10k / 16 | vision + LM 2e-5, rest 5e-5 | 0.017 | 8/16 (50%) | 7/18 (39%) | 15/34 (44%) |

Eval-only variants:

| Checkpoint | Change at eval | Highest | Lowest | Total |
| --- | --- | --- | --- | --- |
| Run 1, 10k | none | 7/20 (35%) | | |
| Run 1, 15k | `--n_action_steps 5` | 2/20 (10%) | | |
| Run 6, 10k | grasp latch `--latch 3` | 9/18 (50%) | 12/17 (71%) | 21/35 (60%) |
| Run 11, 10k | fixed gripper force (2026-12-31; still the fast close and blue fingers), 0 jams | 7/16 (44%) | 10/20 (50%) | 17/36 (47%) |

Notes:
- Runs 2 and earlier use the old wording and include the 28 contradicting labels. Run 2's lowest failures climbed to upper-leaf height: training the LM at 1e-4 on those labels broke instruction following.
- Runs 3-7 follow the instruction (peak EE z lowest 0.30-0.44 m, highest 0.46-0.71 m); remaining failures are placement precision at the leaf.
- The sim gripper was fixed on 2026-12-31 (cause: finger drive far too weak). All runs in the main table, run 11 included, were evaluated with the weak gripper.
- Sim gripper jams (found 2026-12-30): in some rollouts contact pushes the fingers from 75% to fully open during the approach (closure < 0.15 before any close command). Run 11 lowest 11/18 rollouts (1 success; without a jam 6/7), run 9 lowest 11/18, run 6 lowest 9/44 (1 success); highest 1/16, 3/16, 3/43. Never seen in the 100 real demos (gripper reading never below 0.24). Success in jammed rollouts is probably too low, but jams also happen on harder poses, so do not simply leave them out.
- SmolVLA pads images to 512x512 keeping the aspect ratio (black rows on top), so 256x192 inputs are upscaled 2x.
- The LR split uses `SMOLVLA_LM_LR` in `lerobot_train_win.py`: parameters under `vlm_with_expert.vlm.*` (LM, plus vision when unfrozen) get that peak LR; the rest get `--policy.optimizer_lr`. The logged `lr` is the rest group.
- Throughput: expert only 1.42 steps/s (7.7 GB); expert + LM 1.31 (9.7 GB); + vision at batch 16 1.24-1.26 (15.4 GB). 512x384 costs the same as 256x192. Inference ~14-32 ms per request.

Best so far: ACT 256x192 (74% over both instructions) and SmolVLA run 6 10k (61%, `C:/Claude Code/outputs/smolvla_cornleaf_v2_512_vision/checkpoints/010000`).
