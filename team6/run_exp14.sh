#!/bin/bash
# Team 6, experiment 14 (PLAN.md section 34): model L, re-plan every 40 steps with and without cross-fading chunks. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp14; mkdir -p $L
P=~/vla_lab_runs/smolvla_h100k/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp14 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
ev(){ out=$1; shift; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "T7 T9 T10" "$@" > $L/$out.log 2>&1; stamp "$out exit $?"; }
ev eval_L_n40_rep1 --n-action-steps 40 & sleep 90
ev eval_L_n40b10_rep1 --n-action-steps 40 --blend-steps 10 & sleep 90
ev eval_L_n40_rep2 --n-action-steps 40 & sleep 90
ev eval_L_n40b10_rep2 --n-action-steps 40 --blend-steps 10 &
wait
kill $MON
for o in eval_L_n40_rep1 eval_L_n40_rep2 eval_L_n40b10_rep1 eval_L_n40b10_rep2; do
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
stamp "EXP14_DONE"
