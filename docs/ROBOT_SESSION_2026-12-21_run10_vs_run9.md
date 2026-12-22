# Real robot session 2026-12-21: run 10 (real ~75 %) vs run 9 (real ~53 %)

Robot PC, Gen3 Lite on the Jackal, start pose #39, wrist D435 tilt 0, Spinel at the 12-18 aim. Both checkpoints served
side by side with `policy_server.py --resize 512 384 --latch 3`: run 10 (`checkpoints/cotrain75_s2_10k`) on port 5600,
run 9 (`checkpoints/cotrain_s2_10k`) on port 5601. Bridge as on 12-18:
`real_bridge.py --port <p> --instruction <ins> --wrist_rot180 --execute --max_lin 0.05 --episode_s 60 --stop_after_close 2`.
Trial runner `robot/tools/run_pair.sh` (`PORT=5601 bash robot/tools/run_pair.sh highest lowest`).

## Result: run 10 is worse, 0/6, and never once commanded a close

Same plant pose for both checkpoints, 3 poses (pose 1 = like 12-18 trials 8/9, pose 2 = turned 180 deg, pose 3 = turned again).

| Pose | Run 10 highest | Run 10 lowest | Run 9 highest | Run 9 lowest |
|---|---|---|---|---|
| 1 | f, hovered z 0.53-0.55, no close (`194628`) | f, pushed the stalk, J4 fault at 33 s (`194835`) | **s**, latched 44.1 s z 0.48 (`200832`) | f, z ~0.12, hit the stalk, J5 fault, log lost |
| 2 | f, hovered z 0.52, no close (`201424`) | f, hovered z 0.25, no close (`201607`) | **s**, closed 19.9 s z 0.51 (`201709`) | f, closed 34.5 s z 0.27, missed the blade (`201814`) |
| 3 | f, hovered z 0.52, no close (`202042`) | f, z ~0.10, no close (`202214`) | f, hovered z 0.50, no close (`202356`) | f, closed 24.4 s z 0.15, missed (`202506`) |

Run 10 0/6, gripper output never above 0.27. Run 9 2/6, closed in 4 of 6. Logs `robot/logs/20261221_*_exec.npz` (labels
set with `robot/tools/label.py`), process logs `robot/logs/procs_20261221/`. Both instructions still steer the arm
(highest up, lowest down) for both checkpoints. Pictures in `docs/robot_2026-12-21/`.

## Why: the close is always planned ~1 s ahead (receding-horizon procrastination)

`robot/tools/chunk_probe.py` asks a checkpoint for its full 50-step chunk on logged observations. Only steps 0-14 are
executed before the next inference.

- At live hover moments: run 10 plans the first close at chunk step **18-45**, run 9 at **13-37**. Every 15 steps the
  plan is redone and the close stays ~1 s away, so it never runs. Run 9 occasionally dips under 15 and the latch fires:
  that is how all its real grasps happened.
- On real **training** demo frames run 10 times the close exactly (30 frames before the operator's close -> step ~29,
  10 before -> ~9). It can close; on live frames it never thinks it is within 0.5 s.
- The real demos teach this (`robot/tools/demo_close_stats.py`, 97 demos): in the last 2 s the operator creeps at
  ~1 cm/s, then holds still **0.8 s median (p90 1.5 s)** before pressing close; target lead 0.2 cm in that window.
  From a still arm the policy cannot tell how far into the pause it is. Sim demos close without a pause. More real
  weight (75 % vs 53 %) = close planned later.
- Recording itself is correct: action = the target actually sent (same clamp / reach cap as the bridge), gripper
  0.25 / 1.0, wrist turned 180 deg in both teleop and bridge, LeRobot round trip exact.

Fix options: (1) server rule: close + latch when consecutive chunks plan a close within K (~30-40) steps (not built);
(2) trim the still frames before each close at conversion (`to_lerobot.py --real`, not built); (3) in new demos,
close as soon as the blade is between the fingers, without stopping first. Aarya will re-record the real demos
after the camera changes (12 deg wrist wedge + permanent scene camera mount), so (3) + (2) are the main path; check
each new checkpoint with `chunk_probe.py` (planned close within steps 0-14 at a hover moment) before robot trials.

## Other changes and notes

- **`real_bridge.py` stops on arm faults** (new `kortex_ros.arm_fault()`; reason `ARM FAULT: arm state 4, ...; J5
  bank_a 1`) and keeps the log on any error (`except Exception`; before, a gripper command refused by a faulted arm
  crashed the bridge and lost the log). Tested: dry run, fake faulted feedback.
- Two faults today, both lowest trials pushing on the stalk (J4, J5 following errors). Cleared with
  `rosservice call /my_gen3_lite/base/clear_faults "{}"`, then `move_to_start.py`.
- Kortex reports `active_state` 9 for a few seconds after a joint move, then 7 (ready). The runner waits for 7.
- Base Protection Zone was ON after the arm power cycle: `python3 robot/base_zone.py off`.
- Spinel aim at #39 vs the 12-18 aligned reference: gripper -1 / -6 px, doorknob +3 / -7 px (inside the demo drift),
  no re-aim (`robot/tools/aim_check.py` + `aim_match.py`).
- Running a CPU-heavy script during a trial slowed inference to 54-93 ms (722 instead of ~1170 policy steps in 60 s).
- Lexar remount over this shell: `sudo bash` a script that runs `nsenter -t $(pgrep -o systemd-udevd) -m umount
  /dev/sdb1` then `mount -t vfat -o uid=1000,gid=1000,umask=022 /dev/sdb1 /mnt/lexar`.

## State at the end of the session / resume here

All session processes stopped for a reboot (Aarya changes the wrist wedge to 12 deg and fits a permanent scene camera
mount). After that: new Spinel + wrist reference frames at #39, measure the new scene camera pose (for the sim scene
camera fit and sim re-render), re-record real demos closing promptly. Base Protection Zone will be ON again after the
arm power cycle.
