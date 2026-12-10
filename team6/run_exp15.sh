#!/bin/bash
# Team 6, experiment 15 (PLAN.md section 36): model L, re-plan every 10 or 25 steps (default 50). Evaluation only. Waits for experiment 14.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp15; mkdir -p $L
P=~/vla_lab_runs/smolvla_h100k/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp15 waiting for exp14 and exp16"
until grep -qE "EXP14_DONE|STOP" ~/vla_lab_runs/exp14/progress.txt && grep -qsE "EXP16_DONE|STOP" ~/vla_lab_runs/exp16/progress.txt; do sleep 120; done
stamp "exp15 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
ev(){ out=$1; shift; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "T10" "$@" > $L/$out.log 2>&1; stamp "$out exit $?"; }
ev eval_L_n10_rep1 --n-action-steps 10 & sleep 90
ev eval_L_n25_rep1 --n-action-steps 25 & sleep 90
ev eval_L_n10_rep2 --n-action-steps 10 & sleep 90
ev eval_L_n25_rep2 --n-action-steps 25 &
wait
kill $MON
for o in eval_L_n10_rep1 eval_L_n10_rep2 eval_L_n25_rep1 eval_L_n25_rep2; do
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
python team6/analysis/t10_lateral.py eval_L_n10_rep1 eval_L_n10_rep2 > $L/t10_lateral_n10.txt 2>&1
python team6/analysis/t10_lateral.py eval_L_n25_rep1 eval_L_n25_rep2 > $L/t10_lateral_n25.txt 2>&1
stamp "EXP15_DONE"
