# Plan: run 10 = co-training with ~75 % real samples (Aarya, 2026-12-18)

Goal: compare with run 9 (real ~53 % of samples, 6/12 real successes with `--latch 3` on 2026-12-18). Same data,
same recipe, only the real share changes.

## What changes vs run 9

- Data: the SAME merged dataset `lerobot/cornleaf_v2_cotrain_start39_spinel` (repo_id
  `aarya/cornleaf_v2_cotrain_start39_spinel`; sim episodes 0-516 = 114,939 frames, real 517-613 = 42,417 frames). No
  new merge or conversion needed.
- `COTRAIN_REAL_REPEAT=8` instead of 3 (`COTRAIN_REAL_FROM=517` unchanged): real = 8 x 42,417 / (114,939 + 8 x 42,417)
  = **74.7 %** of samples. `lerobot_train_win.py` prints `[TRAIN_WIN] co-training: ... -> real 75% of samples` at
  startup: check it.
- Output dirs: `C:/Claude Code/outputs/smolvla_cornleaf_v2_cotrain75_s1` and `..._cotrain75_s2`.
- Everything else as run 9 (copy `cotrain_overnight.sh` from the 2026-12-17 Windows session, skip its wait/merge
  steps, change only the two items above):
  - s1 = run 5 recipe from `C:/Users/deb8/models/smolvla_base`: expert only, batch 32, 15k steps,
    `scheduler_decay_steps` 15k, lr 1e-4, chunk 50 / n_action_steps 15, save every 5k, camera rename map.
  - s2 = run 6 recipe from s1 `checkpoints/015000/pretrained_model` (new run, fresh optimizer): vision + LM trained
    (`train_expert_only=false`, `freeze_vision_encoder=false`), `SMOLVLA_LM_LR=2e-5`, expert lr 5e-5, batch 16, 10k
    steps, decay 10k.
  - Expected time like run 9: s1 ~3 h (1.40 steps/s), s2 ~2.2 h (1.24 steps/s).
- Deploy candidate: s2 `checkpoints/010000/pretrained_model`; write `robot/checkpoint_cotrain75_s2_10k.sha256`
  (`sha256sum *` inside `pretrained_model`), copy to the Lexar USB as `cotrain75_s2_10k/`.

## What to expect

- Each real frame is seen ~8.5x in s1 (run 9: ~6x), each sim frame ~1x (run 9: ~2x). More real fitting, less sim
  variety: possibly better on plant layouts the real demos cover, worse on new poses. Watch for overfitting (s1 loss
  much lower than run 9's 0.027 at 15k is a hint).
- Sim eval optional (sim success likely drops; it does not decide this test).

## Real-robot test (decides it)

- **Test BEFORE fitting the 12 deg wrist wedge:** all 97 real demos are at wrist tilt 0.
- Same setup as 2026-12-18 (`docs/ROBOT_SESSION_2026-12-18_run9_latch.md`): start pose #39, `--wrist_rot180`,
  `policy_server.py --latch 3`, plant anchored, door closed, Spinel aim checked against
  `robot/reference_frames/real_spinel_start39_2026-12-18_aligned.png`.
- Fixed plant poses, both instructions, run 9 and run 10 interleaved in the same session (conditions change between
  days): e.g. 5 poses x 2 instructions x 2 trials = 20 trials per policy. A difference of a few successes in 20 is
  within noise.
