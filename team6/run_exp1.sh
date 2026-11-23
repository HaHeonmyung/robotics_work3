#!/bin/bash
# Team 6, experiment 1 (PLAN.md section 3): T4 demos with a longer pull (0.19 m) vs baseline and a baseline retrain.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp1; mkdir -p $L
DS=~/datasets/vla_lab
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp1 start"

# control A': retrain the baseline on the identical merged dataset (starts now, independent of collection)
( python vla_lab/scripts/vram_monitor.py --out $L/vram_train_base_rerun.csv -- ./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_base_rerun > $L/train_base_rerun.log 2>&1; stamp "train base_rerun exit $?" ) &
TRAIN_A=$!

# B: collect T4 with pull 0.19, export, merge with the other nine unchanged task datasets
ORACLE_T4_PULL=0.19 ./vla_lab/collect_oracle.sh --task T4 --num-demos 50 --seed-start 0 --output $DS/T4_pull19/oracle > $L/collect_T4_pull19.log 2>&1; stamp "collect exit $?"
./export_dataset.sh --output $DS/T4_pull19/oracle --format rby1 --validate > $L/export_T4_pull19.log 2>&1; stamp "export exit $?"
grep -q '"numeric_arrays_exact_to_raw": true' $L/export_T4_pull19.log || { stamp "STOP: validation failed"; exit 1; }
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DS/T1/oracle $DS/T2/oracle $DS/T3/oracle $DS/T4_pull19/oracle $DS/T5/oracle $DS/T6/oracle $DS/T7/oracle $DS/T8/oracle $DS/T9/oracle $DS/T10/oracle \
    --output $DS/merged/RBY1-T1-T10-T4pull19 > $L/merge.log 2>&1; stamp "merge exit $?"
grep -q "MERGED .* 500 episodes" $L/merge.log || { stamp "STOP: merge failed"; exit 1; }
./run_python.sh vla_lab/scripts/summarize_dataset.py --root $DS/merged/RBY1-T1-T10-T4pull19 > $L/summary.log 2>&1
VLA_DATASET_ROOT=$DS/merged/RBY1-T1-T10-T4pull19 python vla_lab/scripts/vram_monitor.py --out $L/vram_train_t4pull19.csv -- ./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_t4pull19 > $L/train_t4pull19.log 2>&1; stamp "train t4pull19 exit $?"
wait $TRAIN_A

ev(){ model=$1; out=$2; tag=$3; tasks=$4; ./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/$model/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ model=$1; out=$2; ev $model $out a "T9 T1 T6 T5" & sleep 90; ev $model $out b "T10 T2 T4" & sleep 90; ev $model $out c "T7 T3 T8" & }
for m in smolvla_t4pull19 smolvla_base_rerun; do [ -d ~/vla_lab_runs/$m/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint $m"; exit 1; }; done
stamp "eval round 1 start"
full smolvla_t4pull19 eval_t4pull19_rep1; sleep 90; full smolvla_base_rerun eval_base_rerun_rep1; wait
stamp "eval round 2 start"
full smolvla_t4pull19 eval_t4pull19_rep2; sleep 90; full smolvla_base_rerun eval_base_rerun_rep2; wait
for o in eval_t4pull19_rep1 eval_t4pull19_rep2 eval_base_rerun_rep1 eval_base_rerun_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
stamp "EXP1_DONE"
