#!/bin/bash
# Team 6, experiment 18 (PLAN.md section 46): model H (25k), mean of 8 sampled chunks, re-plan every 25 steps. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp18; mkdir -p $L
P=~/vla_lab_runs/smolvla_vis_t9panel/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp18 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
ev(){ out=$1; tag=$2; tasks=$3; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "$tasks" --avg-samples 8 --n-action-steps 25 > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ out=$1; ev $out a "T9 T1 T6 T5" & sleep 90; ev $out b "T10 T2 T4" & sleep 90; ev $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
if [ "$(freegb)" -ge 38 ]; then stamp "both repeats together (free $(freegb) GB)"; full eval_H_avg8_n25_rep1; sleep 90; full eval_H_avg8_n25_rep2; wait
else stamp "one repeat at a time (free $(freegb) GB)"; full eval_H_avg8_n25_rep1; wait; full eval_H_avg8_n25_rep2; wait; fi
kill $MON
for o in eval_H_avg8_n25_rep1 eval_H_avg8_n25_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
python team6/analysis/t10_lateral.py eval_H_avg8_n25_rep1 eval_H_avg8_n25_rep2 > $L/t10_lateral.txt 2>&1
python team6/analysis/hand_shake.py eval_H_avg8_n25_rep1 eval_H_avg8_n25_rep2 > $L/hand_shake.txt 2>&1
stamp "EXP18_DONE"
