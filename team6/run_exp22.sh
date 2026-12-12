#!/bin/bash
# Team 6, experiment 22 (PLAN.md section 55): model H (25k), one sample with the flow-matching start noise scaled by 0 and 0.5, T7 T9 T10. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp22; mkdir -p $L
P=~/vla_lab_runs/smolvla_vis_t9panel/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp22 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
ev(){ s=$1; n=$2; r=$3; out=eval_H_noise${n}_t7910_rep$r; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "T7 T9 T10" --noise-scale $s > $L/$out.log 2>&1; stamp "$out exit $?"; }
for c in "0 0" "0.5 05"; do set -- $c; for r in 1 2; do ev $1 $2 $r & sleep 90; done; done
wait
kill $MON
for n in 0 05; do
  for r in 1 2; do python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_H_noise${n}_t7910_rep$r > $L/noise${n}_rep${r}_failure.log 2>&1; done
  python team6/analysis/t10_lateral.py eval_H_noise${n}_t7910_rep1 eval_H_noise${n}_t7910_rep2 > $L/t10_lateral_noise$n.txt 2>&1
done
stamp "EXP22_DONE"
