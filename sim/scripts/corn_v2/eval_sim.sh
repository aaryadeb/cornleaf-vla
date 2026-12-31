#!/bin/bash
# Sim eval of a SmolVLA checkpoint, highest then lowest, as on the robot (real lenses, start pose #39, --latch 3).
#   bash eval_sim.sh <.../pretrained_model> <name> [poses per instruction, 20] [seed, 200] [more scripted_expert.py options, e.g. --old_gripper]
# INS=highest or INS=lowest: only that instruction (ACT: one checkpoint per instruction).
# Logs eval_<name>_{highest,lowest}.log, rollouts eval/<name>_{highest,lowest}. Runs that start with black cameras are repeated.
CK=$1; NAME=$2; N=${3:-20}; SEED=${4:-200}; PORT=${PORT:-5612}; EXTRA=("${@:5}")
PY=C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe
S=C:/IsaacLab/scripts/corn_v2; O=C:/IsaacLab/outputs/corn_v2
export PYTHONUNBUFFERED=1
say(){ echo "== $(date '+%m-%d %H:%M') $*"; }
for ins in ${INS:-highest lowest}; do
  E=$O/eval_${NAME}_$ins
  if [ -e "$O/eval/${NAME}_$ins" ]; then say "eval $ins: $O/eval/${NAME}_$ins already exists, pick another name"; exit 1; fi
  for try in 1 2 3 4 5; do
    $PY $S/policy_server.py --policy_path "$CK" --resize 512 384 --latch 3 --clients 1 --port $PORT > ${E}_server.log 2>&1 &
    SRV=$!
    until grep -aqE "listening|Error" ${E}_server.log; do sleep 3; kill -0 $SRV 2>/dev/null || break; done
    (cd /c/IsaacLab && ./isaaclab.bat -p scripts/corn_v2/scripted_expert.py --headless --real_lens --real_limits \
      --start_joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15 --policy_port $PORT --instruction $ins --attempts $N --seed $SEED "${EXTRA[@]}" \
      --record --out_dir $O/eval/${NAME}_$ins > $E.log 2>&1)
    if grep -aq "\[EVAL\] policy success" $E.log; then break; fi
    say "eval $ins: try $try ended early ($(grep -aq BLACK_RUN $E.log && echo black cameras || echo crash))"
    grep -aq "client connected" ${E}_server.log || { say "server had no client, stopping"; exit 1; }
    wait $SRV
  done
  say "eval $ins: $(grep -a '\[EVAL\] policy success' $E.log | tail -1) | $(grep -a 'failure reasons' $E.log | tail -1)"
done
