#!/bin/bash
# Team 6, experiment 1, remaining steps after the T4 collection (replaces the tail of run_exp1.sh so that the evaluation
# concurrency adapts to how much GPU memory other users of the workstation are holding).
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp1
DS=~/datasets/vla_lab
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "rest driver start"
while ! grep -qa "^SUMMARY" $L/collect_T4_pull19.log; do sleep 30; done
while pgrep -f "collect_oracle.py --task T4" > /dev/null; do sleep 10; done
stamp "collect finished: $(grep -a '^SUMMARY' $L/collect_T4_pull19.log | cut -c1-110)"
./export_dataset.sh --output $DS/T4_pull19/oracle --format rby1 --validate > $L/export_T4_pull19.log 2>&1; stamp "export exit $?"
grep -q '"numeric_arrays_exact_to_raw": true' $L/export_T4_pull19.log || { stamp "STOP: validation failed"; exit 1; }
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DS/T1/oracle $DS/T2/oracle $DS/T3/oracle $DS/T4_pull19/oracle $DS/T5/oracle $DS/T6/oracle $DS/T7/oracle $DS/T8/oracle $DS/T9/oracle $DS/T10/oracle \
    --output $DS/merged/RBY1-T1-T10-T4pull19 > $L/merge.log 2>&1; stamp "merge exit $?"
grep -q "MERGED .* 500 episodes" $L/merge.log || { stamp "STOP: merge failed"; exit 1; }
./run_python.sh vla_lab/scripts/summarize_dataset.py --root $DS/merged/RBY1-T1-T10-T4pull19 > $L/summary.log 2>&1
VLA_DATASET_ROOT=$DS/merged/RBY1-T1-T10-T4pull19 python vla_lab/scripts/vram_monitor.py --out $L/vram_train_t4pull19.csv -- ./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_t4pull19 > $L/train_t4pull19.log 2>&1; stamp "train t4pull19 exit $?"
while ! grep -q "train base_rerun exit" $L/progress.txt; do sleep 60; done
for m in smolvla_t4pull19 smolvla_base_rerun; do [ -d ~/vla_lab_runs/$m/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint $m"; exit 1; }; done

ev(){ model=$1; out=$2; tag=$3; tasks=$4; ./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/$model/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ model=$1; out=$2; ev $model $out a "T9 T1 T6 T5" & sleep 90; ev $model $out b "T10 T2 T4" & sleep 90; ev $model $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
round(){ # two full evaluations; together when at least 40 GB of GPU memory is free, otherwise one after the other
  if [ "$(freegb)" -ge 40 ]; then stamp "round $3: both together (free $(freegb) GB)"; full $1 eval_${1#smolvla_}_rep$3; sleep 90; full $2 eval_${2#smolvla_}_rep$3; wait
  else stamp "round $3: one at a time (free $(freegb) GB)"; full $1 eval_${1#smolvla_}_rep$3; wait; full $2 eval_${2#smolvla_}_rep$3; wait; fi; }
round smolvla_t4pull19 smolvla_base_rerun 1
round smolvla_t4pull19 smolvla_base_rerun 2
for o in eval_t4pull19_rep1 eval_t4pull19_rep2 eval_base_rerun_rep1 eval_base_rerun_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
stamp "EXP1_DONE"
