#!/bin/bash
# Two-stage SmolVLA training (runs 9 / 10 recipe) + colour augmentation, then a sim eval with the real-lens cameras.
#   bash train_two_stage.sh <dataset name in outputs/corn_v2/lerobot> <run name>
# stage 1: action expert only, batch 32, 15k steps, lr 1e-4;  stage 2: everything, batch 16, 10k steps, vision + LM 2e-5, expert 5e-5
# Co-training: set COTRAIN_REAL_FROM and COTRAIN_REAL_REPEAT (see lerobot_train_win.py).
# Restartable: finished stages are skipped. SMOKE=1 = a few steps of each stage and no eval, into <run name>_smoke.
DATA=$1; RUN=$2; PORT=5612
PY=C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe
S=C:/IsaacLab/scripts/corn_v2; O=C:/IsaacLab/outputs/corn_v2; OUT="C:/Claude Code/outputs"
S1=15000; S2=10000; SAVE=5000; WORKERS=${WORKERS:-4}
[ -n "$SMOKE" ] && { RUN=${RUN}_smoke; S1=120; S2=60; SAVE=1000; }
LOG=$O/train_${RUN}_chain.log
say(){ echo "== $(date '+%m-%d %H:%M') $*" | tee -a $LOG; }
export PYTHONUNBUFFERED=1
# Colour changes only. LeRobot's default "affine" (turn 5 deg, shift 5 %) moves the picture but not the action: left out.
TFS='{"brightness":{"weight":1.0,"type":"ColorJitter","kwargs":{"brightness":[0.8,1.2]}},"contrast":{"weight":1.0,"type":"ColorJitter","kwargs":{"contrast":[0.8,1.2]}},"saturation":{"weight":1.0,"type":"ColorJitter","kwargs":{"saturation":[0.5,1.5]}},"hue":{"weight":1.0,"type":"ColorJitter","kwargs":{"hue":[-0.05,0.05]}},"sharpness":{"weight":1.0,"type":"SharpnessJitter","kwargs":{"sharpness":[0.5,1.5]}}}'
train(){ # name, start weights, steps, further options
  local name=$1 from=$2 steps=$3; shift 3
  local dir="$OUT/$name" ck=$(printf %06d $steps)
  if [ -f "$dir/checkpoints/$ck/pretrained_model/model.safetensors" ]; then say "$name: already trained"; return; fi
  if [ -e "$dir" ]; then say "$name: unfinished folder in the way, look at it first: $dir"; exit 1; fi
  say "$name: start, $steps steps"
  $PY $S/lerobot_train_win.py --policy.path="$from" --policy.push_to_hub=false --policy.device=cuda \
    --dataset.repo_id=aarya/$DATA --dataset.root=$O/lerobot/$DATA --dataset.video_backend=pyav \
    --dataset.image_transforms.enable=true --dataset.image_transforms.tfs="$TFS" \
    --rename_map='{"observation.images.wrist": "observation.images.camera1", "observation.images.scene": "observation.images.camera2"}' \
    --steps=$steps --policy.scheduler_decay_steps=$steps --policy.chunk_size=50 --policy.n_action_steps=15 \
    --save_freq=$SAVE --num_workers=$WORKERS --wandb.enable=false --output_dir="$dir" "$@" > "$dir.log" 2>&1
  if [ ! -f "$dir/checkpoints/$ck/pretrained_model/model.safetensors" ]; then say "$name: FAILED, see $dir.log"; exit 1; fi
  say "$name: done, $(grep -a 'loss:' "$dir.log" | tail -1 | grep -oE 'loss:[0-9.]+')"
}
A=smolvla_cornleaf_v2_${RUN}
train ${A}_s1 C:/Users/deb8/models/smolvla_base $S1 --batch_size=32
export SMOLVLA_LM_LR=2e-5
train ${A}_s2 "$OUT/${A}_s1/checkpoints/$(printf %06d $S1)/pretrained_model" $S2 --batch_size=16 \
  --policy.train_expert_only=false --policy.freeze_vision_encoder=false --policy.optimizer_lr=5e-5
[ -n "$SMOKE" ] && { say SMOKE_DONE; exit 0; }

# Sim eval, 20 poses per instruction, as on the robot (--latch 3)
CK="$OUT/${A}_s2/checkpoints/010000/pretrained_model"
for ins in highest lowest; do
  E=$O/eval_smolvla_${RUN}_s2_10k_$ins
  for try in 1 2 3 4 5; do
    $PY $S/policy_server.py --policy_path "$CK" --resize 512 384 --latch 3 --clients 1 --port $PORT > ${E}_server.log 2>&1 &
    SRV=$!
    until grep -aqE "listening|Error" ${E}_server.log; do sleep 3; kill -0 $SRV 2>/dev/null || break; done
    (cd /c/IsaacLab && ./isaaclab.bat -p scripts/corn_v2/scripted_expert.py --headless --real_lens --real_limits \
      --start_joints_deg -51.88 -108.57 -110.3 56.36 -88.51 3.15 --policy_port $PORT --instruction $ins --attempts 20 --seed 200 \
      --record --out_dir $O/eval/smolvla_${RUN}_s2_10k_$ins > $E.log 2>&1)
    if grep -aq "\[EVAL\] policy success" $E.log; then break; fi
    say "eval $ins: try $try ended early ($(grep -aq BLACK_RUN $E.log && echo black cameras || echo crash))"
    grep -aq "client connected" ${E}_server.log || { say "server had no client, stopping"; exit 1; }
    wait $SRV
  done
  say "eval $ins: $(grep -a '\[EVAL\] policy success' $E.log | tail -1) | $(grep -a 'failure reasons' $E.log | tail -1)"
done
say ALL_DONE
