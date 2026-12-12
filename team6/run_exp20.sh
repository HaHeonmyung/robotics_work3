#!/bin/bash
# Team 6, experiment 20 (PLAN.md section 49): model K (50k) with --avg-samples 8 on T7 T9 T10. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp20; mkdir -p $L
P=~/vla_lab_runs/smolvla_h50k/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp20 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
ev(){ r=$1; out=eval_K_avg8_t7910_rep$r; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "T7 T9 T10" --avg-samples 8 > $L/$out.log 2>&1; stamp "$out exit $?"; }
for r in 1 2; do ev $r & sleep 90; done
wait
kill $MON
for r in 1 2; do python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_K_avg8_t7910_rep$r > $L/rep${r}_failure.log 2>&1; done
python team6/analysis/t10_lateral.py eval_K_avg8_t7910_rep1 eval_K_avg8_t7910_rep2 > $L/t10_lateral.txt 2>&1
stamp "EXP20_DONE"
