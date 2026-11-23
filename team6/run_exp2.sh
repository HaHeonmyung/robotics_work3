#!/bin/bash
# Team 6, experiment 2 (PLAN.md section 6): train the VLM layers too (train_expert_only=false), same data and schedule.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp2; mkdir -p $L
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp2 start"
TEAM6_VRAM_GB=10.0 python vla_lab/scripts/vram_monitor.py --out $L/vram_train_vlm.csv -- ./team6/train_team6.sh --output_dir ~/vla_lab_runs/smolvla_vlm_train --policy.train_expert_only=false > $L/train_vlm.log 2>&1; stamp "train vlm exit $?"
[ -d ~/vla_lab_runs/smolvla_vlm_train/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint"; exit 1; }
# evaluation waits for experiment 1 so that the two drivers never compete for GPU memory
while ! grep -q "EXP1_DONE\|STOP" ~/vla_lab_runs/exp1/progress.txt; do sleep 120; done
ev(){ out=$1; tag=$2; tasks=$3; ./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/smolvla_vlm_train/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ out=$1; ev $out a "T9 T1 T6 T5" & sleep 90; ev $out b "T10 T2 T4" & sleep 90; ev $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
if [ "$(freegb)" -ge 40 ]; then stamp "both repeats together (free $(freegb) GB)"; full eval_vlm_train_rep1; sleep 90; full eval_vlm_train_rep2; wait
else stamp "one repeat at a time (free $(freegb) GB)"; full eval_vlm_train_rep1; wait; full eval_vlm_train_rep2; wait; fi
for o in eval_vlm_train_rep1 eval_vlm_train_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
stamp "EXP2_DONE"
