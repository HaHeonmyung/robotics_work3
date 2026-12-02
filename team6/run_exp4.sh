#!/bin/bash
# Team 6, experiment 4 (PLAN.md section 13): T7 demos whose drawer grasp point is 6 mm lower (ORACLE_T7_GRASP_DZ=-0.006).
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp4; mkdir -p $L
DS=~/datasets/vla_lab
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp4 start"
ORACLE_T7_GRASP_DZ=-0.006 ./vla_lab/collect_oracle.sh --task T7 --num-demos 50 --seed-start 0 --output $DS/T7_dz6/oracle > $L/collect_T7_dz6.log 2>&1; stamp "collect exit $? $(grep -a '^SUMMARY' $L/collect_T7_dz6.log | cut -c1-120)"
./export_dataset.sh --output $DS/T7_dz6/oracle --format rby1 --validate > $L/export_T7_dz6.log 2>&1; stamp "export exit $?"
grep -q '"numeric_arrays_exact_to_raw": true' $L/export_T7_dz6.log || { stamp "STOP: validation failed"; exit 1; }
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DS/T1/oracle $DS/T2/oracle $DS/T3/oracle $DS/T4/oracle $DS/T5/oracle $DS/T6/oracle $DS/T7_dz6/oracle $DS/T8/oracle $DS/T9/oracle $DS/T10/oracle \
    --output $DS/merged/RBY1-T1-T10-T7dz6 > $L/merge.log 2>&1; stamp "merge exit $?"
grep -q "MERGED .* 500 episodes" $L/merge.log || { stamp "STOP: merge failed"; exit 1; }
./run_python.sh vla_lab/scripts/summarize_dataset.py --root $DS/merged/RBY1-T1-T10-T7dz6 > $L/summary.log 2>&1
VLA_DATASET_ROOT=$DS/merged/RBY1-T1-T10-T7dz6 python vla_lab/scripts/vram_monitor.py --out $L/vram_train.csv -- ./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_t7dz6 > $L/train.log 2>&1; stamp "train exit $?"
[ -d ~/vla_lab_runs/smolvla_t7dz6/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint"; exit 1; }
ev(){ out=$1; tag=$2; tasks=$3; ./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/smolvla_t7dz6/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ out=$1; ev $out a "T9 T1 T6 T5" & sleep 90; ev $out b "T10 T2 T4" & sleep 90; ev $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
if [ "$(freegb)" -ge 38 ]; then stamp "both repeats together (free $(freegb) GB)"; full eval_t7dz6_rep1; sleep 90; full eval_t7dz6_rep2; wait
else stamp "one repeat at a time (free $(freegb) GB)"; full eval_t7dz6_rep1; wait; full eval_t7dz6_rep2; wait; fi
for o in eval_t7dz6_rep1 eval_t7dz6_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
python team6/analysis/t7_first_pull_rate.py eval_t7dz6_rep1 eval_t7dz6_rep2 > $L/first_pull.log 2>&1
stamp "EXP4_DONE"
