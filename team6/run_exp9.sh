#!/bin/bash
# Team 6, experiment 9 (PLAN.md section 25): experiment 7 data plus 50 more demos (seeds from 100) for each of T7, T9 (panel finish), T10.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp9; mkdir -p $L
DS=~/datasets/vla_lab
M=$DS/merged/RBY1-T1-T10-vis-T9panel-C100; OUT=~/vla_lab_runs/smolvla_c100
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp9 start"
exp(){ ./export_dataset.sh --output $DS/$1/oracle --format rby1 --validate > $L/export_$1.log 2>&1; stamp "export $1 exit $?"; }
col(){ t=$1; name=$2; shift 2; env "$@" ./vla_lab/collect_oracle.sh --task $t --num-demos 50 --seed-start 100 --output $DS/$name/oracle > $L/collect_$name.log 2>&1; stamp "collect $name exit $? $(grep -a '^SUMMARY' $L/collect_$name.log | cut -c1-120)"; exp $name & }
col T10 T10_b X=1
col T7 T7_b X=1
col T9 T9_panel_b ORACLE_T9_FINISH=panel
wait
for n in T10_b T7_b T9_panel_b; do grep -q '"numeric_arrays_exact_to_raw": true' $L/export_$n.log || { stamp "STOP: validation failed $n"; exit 1; }; done
python team6/analysis/robot_visible.py $DS/T10_b/oracle_raw $DS/T7_b/oracle_raw $DS/T9_panel_b/oracle_raw > $L/visible.log 2>&1
[ "$(grep -c '50 episodes .* not drawn in 0' $L/visible.log)" = 3 ] || { stamp "STOP: visibility check failed"; exit 1; }
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DS/T1/oracle $DS/T2_vis/oracle $DS/T3/oracle $DS/T4/oracle $DS/T5_vis/oracle $DS/T6/oracle $DS/T7/oracle $DS/T8/oracle $DS/T9_panel/oracle $DS/T10_vis/oracle \
    $DS/T7_b/oracle $DS/T9_panel_b/oracle $DS/T10_b/oracle --output $M > $L/merge.log 2>&1; stamp "merge exit $?"
grep -q "MERGED .* 650 episodes" $L/merge.log || { stamp "STOP: merge failed"; exit 1; }
./run_python.sh vla_lab/scripts/summarize_dataset.py --root $M > $L/summary.log 2>&1
VLA_DATASET_ROOT=$M python vla_lab/scripts/vram_monitor.py --out $L/vram_train.csv -- ./vla_lab/train_smolvla.sh --output_dir $OUT > $L/train.log 2>&1; stamp "train exit $?"
[ -d $OUT/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint"; exit 1; }
ev(){ out=$1; tag=$2; tasks=$3; ./vla_lab/eval_smolvla.sh --policy-path $OUT/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ out=$1; ev $out a "T9 T1 T6 T5" & sleep 90; ev $out b "T10 T2 T4" & sleep 90; ev $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
if [ "$(freegb)" -ge 38 ]; then stamp "both repeats together (free $(freegb) GB)"; full eval_c100_rep1; sleep 90; full eval_c100_rep2; wait
else stamp "one repeat at a time (free $(freegb) GB)"; full eval_c100_rep1; wait; full eval_c100_rep2; wait; fi
for o in eval_c100_rep1 eval_c100_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
python team6/analysis/t10_reach.py eval_c100_rep1 eval_c100_rep2 > $L/t10_reach.log 2>&1
stamp "EXP9_DONE"
