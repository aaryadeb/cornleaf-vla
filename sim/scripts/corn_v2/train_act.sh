#!/bin/bash
# ACT baseline on a merged dataset: one policy per instruction (ACT cannot read instructions), then a sim eval of each.
#   bash train_act.sh <dataset name in outputs/corn_v2/lerobot> <run name> [chain log to wait for]
# Earlier ACT recipe (batch 32, 15k steps, lr 1e-5, chunk 50) + the same colour augmentation as train_two_stage.sh.
# COTRAIN_REAL_FROM / COTRAIN_REAL_REPEAT as there. Restartable. SMOKE=1 = 20 steps each, no eval.
DATA=$1; RUN=$2; WAIT=$3
PY=C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061/python.exe
S=C:/IsaacLab/scripts/corn_v2; O=C:/IsaacLab/outputs/corn_v2; OUT="C:/Claude Code/outputs"
STEPS=15000; WORKERS=${WORKERS:-4}
[ -n "$SMOKE" ] && { RUN=${RUN}_smoke; STEPS=20; }
CK=$(printf %06d $STEPS); LOG=$O/train_act_${RUN}_chain.log
say(){ echo "== $(date '+%m-%d %H:%M') $*" | tee -a $LOG; }
export PYTHONUNBUFFERED=1
if [ -n "$WAIT" ]; then
  say "waiting for $WAIT"
  until grep -qE "ALL_DONE|FAILED|in the way" "$WAIT"; do sleep 30; done
  say "$(tail -1 "$WAIT")"
fi
TFS=$(grep "^TFS=" $S/train_two_stage.sh | sed "s/^TFS='//; s/'\$//")
for ins in highest lowest; do
  dir="$OUT/act_cornleaf_v2_${RUN}_$ins"
  if [ -f "$dir/checkpoints/$CK/pretrained_model/model.safetensors" ]; then say "$ins: already trained"; continue; fi
  if [ -e "$dir" ]; then say "$ins: unfinished folder in the way, look at it first: $dir"; exit 1; fi
  EPS=$($PY -c "
import glob, pandas as pd
t = pd.concat([pd.read_parquet(f, columns=['episode_index', 'tasks']) for f in sorted(glob.glob('$O/lerobot/$DATA/meta/episodes/*/*.parquet'))])
print([int(e) for e, k in zip(t.episode_index, t.tasks) if '$ins' in k[0]])" | tr -d ' \r')
  say "$ins: start, $STEPS steps, $(echo $EPS | tr ',' '\n' | wc -l) episodes"
  $PY $S/lerobot_train_win.py --policy.type=act --policy.push_to_hub=false --policy.device=cuda \
    --dataset.repo_id=aarya/$DATA --dataset.root=$O/lerobot/$DATA --dataset.video_backend=pyav --dataset.episodes="$EPS" \
    --dataset.image_transforms.enable=true --dataset.image_transforms.tfs="$TFS" \
    --policy.chunk_size=50 --policy.n_action_steps=50 --policy.optimizer_lr=1e-5 --policy.optimizer_lr_backbone=1e-5 \
    --batch_size=32 --steps=$STEPS --save_freq=5000 --num_workers=$WORKERS --wandb.enable=false --output_dir="$dir" > "$dir.log" 2>&1
  if [ ! -f "$dir/checkpoints/$CK/pretrained_model/model.safetensors" ]; then say "$ins: FAILED, see $dir.log"; exit 1; fi
  say "$ins: done, $(grep -a 'loss:' "$dir.log" | tail -1 | grep -oE ' loss:[0-9.]+')"
done
[ -n "$SMOKE" ] && { say SMOKE_DONE; exit 0; }
for ins in highest lowest; do
  INS=$ins bash $S/eval_sim.sh "$OUT/act_cornleaf_v2_${RUN}_$ins/checkpoints/$CK/pretrained_model" act_${RUN}_15k | tee -a $LOG
done
say ALL_DONE
