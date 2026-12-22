#!/bin/bash
# One pair of run 10 trials: highest, back to #39, lowest, back to #39. Stops on any error.
set -eo pipefail
cd ~/cornleaf-vla
source /opt/ros/noetic/setup.bash; source ~/catkin_ws/devel/setup.bash
J39="-51.88 -108.57 -110.3 56.36 -88.51 3.15"
for ins in ${@:-highest lowest}; do
  for i in $(seq 10); do
    st=$(timeout 5 rostopic echo -n1 /my_gen3_lite/base_feedback | grep -m1 -E '^\s+active_state:' | awk '{print $2}')
    [ "$st" = "7" ] && break; sleep 1
  done
  [ "$st" = "7" ] || { echo "ARM NOT READY (active_state $st; 4 = fault), stopping"; exit 1; }
  echo "=== $(date +%T) trial: $ins (port ${PORT:-5600})"
  python3 robot/real_bridge.py --port ${PORT:-5600} --instruction $ins --wrist_rot180 --execute --max_lin 0.05 --episode_s 60 --stop_after_close 2 < /dev/null 2>&1 \
    | grep -E 'BRIDGE|close|latch|Error|error|refuse' | grep -v -E '^\s*$' | tail -8
  echo "=== $(date +%T) back to #39"
  python3 robot/move_to_start.py --yes --joints_deg $J39 2>&1 | tail -2
done
