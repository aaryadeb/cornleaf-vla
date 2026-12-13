# cornleaf-vla

Fine-tuning SmolVLA to grasp a lower corn leaf with a Kinova Gen3 Lite on a Clearpath Jackal (P-AgBot). Trained in
Isaac Lab sim (Isaac Sim 5.0 / Isaac Lab 2.2.1, Windows), deployed on the robot PC (RTX 4060, ROS1 kortex_driver).

| Path | What |
| --- | --- |
| `CLAUDE.md` | Project brief and full status log (also read by Claude Code). Start here. |
| `RESULTS.md` | Every ACT / SmolVLA run: data, settings, sim eval results. |
| `docs/REAL_ROBOT_SETUP.md` | Step-by-step: run a checkpoint on the real robot. |
| `robot/` | Real-robot code: ROS bridge to the policy server, frame check, start pose, tests. |
| `sim/scripts/corn_v2/` | Copy of the sim scripts (demo generation, conversion, training wrapper, eval, policy server). |
| `sim/corn_leaf_grasp/` | Copy of the Isaac Lab env (`Isaac-CornLeafGrasp-v2`). |

The sim code runs from `C:/IsaacLab` on the Windows PC; `sync_sim_code.sh` refreshes the copies here. Checkpoints,
datasets and logs are not in git (see `.gitignore`).

Best checkpoints so far (sim, 50 + 50 poses): SmolVLA run 6 10k, 61 % (`smolvla_cornleaf_v2_512_vision/checkpoints/010000`).
