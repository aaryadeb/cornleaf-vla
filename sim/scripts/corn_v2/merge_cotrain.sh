#!/bin/bash
# Sim set -> targets shifted 7 frames -> merged with the real demos (sim episodes first, real last) -> checks. Never overwrites.
#   bash merge_cotrain.sh <sim dataset> <real dataset> <merged name>      (names in outputs/corn_v2/lerobot)
SIM=$1; REAL=$2; OUT=$3
L=C:/IsaacLab/outputs/corn_v2/lerobot; S=C:/IsaacLab/scripts/corn_v2
ENV=C:/Users/deb8/AppData/Local/miniconda3/envs/lerobot061
for d in $SIM $REAL; do [ -f $L/$d/meta/info.json ] || { echo "MERGE STOP: no dataset $d"; exit 1; }; done
[ -d $L/${SIM}_shift7 ] || $ENV/python.exe $S/shift_actions.py $L/$SIM $L/${SIM}_shift7 --frames 7 || { echo "MERGE STOP: shift"; exit 1; }
[ -e $L/$OUT ] && { echo "MERGE STOP: $OUT already exists"; exit 1; }
$ENV/Scripts/lerobot-edit-dataset.exe --new_repo_id aarya/$OUT --new_root $L/$OUT --operation.type merge \
  --operation.repo_ids "['aarya/${SIM}_shift7','aarya/$REAL']" --operation.roots "['$L/${SIM}_shift7','$L/$REAL']" || { echo "MERGE STOP: merge"; exit 1; }
$ENV/python.exe $S/merge_check.py $L/$SIM $L/${SIM}_shift7 $L/$REAL $L/$OUT
