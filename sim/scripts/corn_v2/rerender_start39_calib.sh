#!/bin/bash
# Overnight chain (2026-12-29): re-render the #39 demos with the real lenses + random looks -> retry pass -> LeRobot
# dataset -> contract replay. No training. Restartable: run it again and it goes on where it stopped.
#   bash scripts/corn_v2/rerender_start39_calib.sh                 full run
#   bash scripts/corn_v2/rerender_start39_calib.sh smoke 4         test: 4 episodes per folder, separate output names
cd /c/IsaacLab
O=C:/IsaacLab/outputs/corn_v2
PY=/c/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe
# V = version: "calib" was made 2026-12-30 with the old weak gripper (and --post_hold 45); "newgrip" = real torques and closing
# speed, dark fingertips. The slower close makes the success check fire ~25 frames later, so 20 held frames end at the same length.
V=${V:-newgrip}
NAME=rerender_start39_$V; DS=cornleaf_v2_sim_512_start39_$V; MAX=0
if [ "$1" = smoke ]; then NAME=${NAME}_smoke; DS=${DS}_smoke; MAX=$2; fi
LOG=$O/${NAME}_chain.log
START="--start_joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15 --real_limits"
FOLDERS="scripted_demos_start39 transformed_demos_start39 teleop_own_start39"
export PYTHONUNBUFFERED=1
say(){ echo "== $(date '+%m-%d %H:%M') $*" | tee -a $LOG; }

render(){   # $1 = random seed, $2 = log name; one folder after the other
  for f in $FOLDERS; do
   for try in 1 2 3 4 5 6 7 8 9 10 11 12; do      # a run with black cameras quits by itself: start it again
    M=$O/${NAME}_part.log
    ./isaaclab.bat -p scripts/corn_v2/rerender_demos.py --headless --src_dirs $O/$f --out_dir $O/$NAME $START --post_hold 20 \
      --real_lens --randomize $1 --max_episodes $MAX > $M 2>&1
    cat $M >> $O/${NAME}_$2.log
    if grep -aq '\[RERENDER\] done' $M; then say "$2 $f: $(grep -a '\[RERENDER\] done' $M | cut -c1-90)"; break; fi
    say "$2 $f: try $try ended early ($(grep -aq BLACK_RUN $M && echo black cameras || echo crash)), $(count) episodes so far"
   done
  done
}
count(){ ls $O/$NAME/*/episode_*.npz 2>/dev/null | wc -l; }

say "start, $(count) episodes already there"
render 100 run
[ $MAX = 0 ] && render 101 retry        # other seed: a washed-out look gets a new draw
N=$(count); say "re-rendered: $N"
if [ $MAX = 0 ] && [ $N -lt 480 ]; then say "STOP: fewer than 480 of 520, look at the logs"; exit 1; fi

if [ ! -d $O/lerobot/$DS ]; then
  $PY scripts/corn_v2/to_lerobot.py --folder $O/$NAME/scripted_demos_start39 $O/$NAME/transformed_demos_start39 $O/$NAME/teleop_own_start39 \
    --root $O/lerobot/$DS --repo_id aarya/$DS --new_wording --skip_wrong_tier > $O/${NAME}_convert.log 2>&1
fi
say "dataset: $(grep -a 'LEROBOT\]' $O/${NAME}_convert.log | tail -3 | tr '\n' '|')"
./isaaclab.bat -p scripts/corn_v2/replay_check.py --headless --replay $O/lerobot/$DS/replay_check.npz $START --max_episodes 5 > $O/${NAME}_replay.log 2>&1
grep -a "\[REPLAY\]" $O/${NAME}_replay.log | tee -a $LOG
$PY scripts/corn_v2/rerender_sheet.py $O/$NAME/sheet.png $O/$NAME --every $([ $MAX = 0 ] && echo 23 || echo 1) > $O/${NAME}_sheet.log 2>&1
say "ALL_DONE"
