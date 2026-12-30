#!/bin/bash
# Copy the sim code from the Isaac Lab install (where it runs and is edited) into this repo. Run before each commit
# on the Windows PC. Backups (*.bak*), caches and the old v1 backups/ folder are skipped.
set -e
cd "$(dirname "$0")"
SRC_SCRIPTS=/c/IsaacLab/scripts/corn_v2
SRC_ENV=/c/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/direct/corn_leaf_grasp
rm -rf sim/scripts/corn_v2 sim/corn_leaf_grasp
mkdir -p sim/scripts/corn_v2 sim/corn_leaf_grasp/agents
cp "$SRC_SCRIPTS"/*.py "$SRC_SCRIPTS"/*.sh sim/scripts/corn_v2/
cp "$SRC_ENV"/*.py sim/corn_leaf_grasp/
cp "$SRC_ENV"/agents/*.py "$SRC_ENV"/agents/*.yaml sim/corn_leaf_grasp/agents/
echo "synced: $(ls sim/scripts/corn_v2 | wc -l) scripts, $(ls sim/corn_leaf_grasp/*.py | wc -l) env files"
