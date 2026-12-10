#!/bin/bash
# Team 6, experiment 12 (PLAN.md section 31): experiment 7 data (model H), 200,000 training steps instead of 100,000.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp12; mkdir -p $L
DS=~/datasets/vla_lab
M=$DS/merged/RBY1-T1-T10-vis-T9panel; OUT=~/vla_lab_runs/smolvla_h200k
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp12 start"
[ -d $M/meta ] || { stamp "STOP: merged dataset missing"; exit 1; }
VLA_DATASET_ROOT=$M python vla_lab/scripts/vram_monitor.py --out $L/vram_train.csv -- ./vla_lab/train_smolvla.sh --output_dir $OUT --steps=200000 --policy.scheduler_decay_steps=200000 --save_freq=200000 > $L/train.log 2>&1; stamp "train exit $?"
[ -d $OUT/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint"; exit 1; }
ev(){ out=$1; tag=$2; tasks=$3; ./vla_lab/eval_smolvla.sh --policy-path $OUT/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ out=$1; ev $out a "T9 T1 T6 T5" & sleep 90; ev $out b "T10 T2 T4" & sleep 90; ev $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
stamp "waiting for exp13 evaluation"; until grep -q "EXP13_DONE\|STOP" ~/vla_lab_runs/exp13/progress.txt; do sleep 60; done
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
if [ "$(freegb)" -ge 38 ]; then stamp "both repeats together (free $(freegb) GB)"; full eval_h200k_rep1; sleep 90; full eval_h200k_rep2; wait
else stamp "one repeat at a time (free $(freegb) GB)"; full eval_h200k_rep1; wait; full eval_h200k_rep2; wait; fi
kill $MON
for o in eval_h200k_rep1 eval_h200k_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
python team6/analysis/t10_reach.py eval_h200k_rep1 eval_h200k_rep2 > $L/t10_reach.log 2>&1
stamp "EXP12_DONE"
