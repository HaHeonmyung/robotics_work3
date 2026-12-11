#!/bin/bash
# Team 6, experiment 19 (PLAN.md section 47): model H (25k), number of averaged action samples K = 2, 4, 16 on T7 T9 T10. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp19; mkdir -p $L
P=~/vla_lab_runs/smolvla_vis_t9panel/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp19 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
ev(){ k=$1; r=$2; out=eval_H_avg${k}_t7910_rep$r; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "T7 T9 T10" --avg-samples $k > $L/$out.log 2>&1; stamp "$out exit $?"; }
for k in 4 2 16; do for r in 1 2; do ev $k $r & sleep 90; done; done
wait
kill $MON
for k in 2 4 16; do
  for r in 1 2; do python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_H_avg${k}_t7910_rep$r > $L/avg${k}_rep${r}_failure.log 2>&1; done
  python team6/analysis/t10_lateral.py eval_H_avg${k}_t7910_rep1 eval_H_avg${k}_t7910_rep2 > $L/t10_lateral_avg$k.txt 2>&1
done
stamp "EXP19_DONE"
