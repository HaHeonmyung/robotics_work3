#!/bin/bash
# Team 6, experiment 5 (PLAN.md section 17): T10 demos re-collected so that the robot is drawn in the camera images (the original T10
# demos were recorded without the robot). T2 and T5 have the same defect; they are re-collected here too but NOT used in this experiment.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp5; mkdir -p $L
DS=~/datasets/vla_lab
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp5 start"
col(){ ./vla_lab/collect_oracle.sh --task $1 --num-demos 50 --seed-start 0 --output $DS/$1_vis/oracle > $L/collect_$1_vis.log 2>&1; stamp "collect $1 exit $? $(grep -a '^SUMMARY' $L/collect_$1_vis.log | cut -c1-120)"; }
col T10 & P10=$!
# early check: stop if the first recorded episode again lacks the robot
for i in $(seq 60); do sleep 30; ls $DS/T10_vis/oracle_raw/episode-*/first_person/000000.png > /dev/null 2>&1 && break; done
python team6/analysis/robot_visible.py $DS/T10_vis/oracle_raw > $L/visible_early.log 2>&1
grep -q "not drawn in 0" $L/visible_early.log || { stamp "STOP: robot not drawn in the first new T10 episode"; pkill -P $P10; kill $P10; exit 1; }
stamp "early check ok: $(cut -d'|' -f3 $L/visible_early.log)"
( col T2; col T5; python team6/analysis/robot_visible.py $DS/T2_vis/oracle_raw $DS/T5_vis/oracle_raw > $L/visible_T2_T5.log 2>&1; stamp "T2/T5 side collection done" ) &
wait $P10
python team6/analysis/robot_visible.py $DS/T10_vis/oracle_raw > $L/visible_T10.log 2>&1
grep -q "50 episodes .* not drawn in 0" $L/visible_T10.log || { stamp "STOP: T10_vis is not 50 episodes with the robot drawn"; exit 1; }
./export_dataset.sh --output $DS/T10_vis/oracle --format rby1 --validate > $L/export_T10_vis.log 2>&1; stamp "export exit $?"
grep -q '"numeric_arrays_exact_to_raw": true' $L/export_T10_vis.log || { stamp "STOP: validation failed"; exit 1; }
./run_python.sh vla_lab/scripts/merge_datasets.py --inputs $DS/T1/oracle $DS/T2/oracle $DS/T3/oracle $DS/T4/oracle $DS/T5/oracle $DS/T6/oracle $DS/T7/oracle $DS/T8/oracle $DS/T9/oracle $DS/T10_vis/oracle \
    --output $DS/merged/RBY1-T1-T10-T10vis > $L/merge.log 2>&1; stamp "merge exit $?"
grep -q "MERGED .* 500 episodes" $L/merge.log || { stamp "STOP: merge failed"; exit 1; }
./run_python.sh vla_lab/scripts/summarize_dataset.py --root $DS/merged/RBY1-T1-T10-T10vis > $L/summary.log 2>&1
VLA_DATASET_ROOT=$DS/merged/RBY1-T1-T10-T10vis python vla_lab/scripts/vram_monitor.py --out $L/vram_train.csv -- ./vla_lab/train_smolvla.sh --output_dir ~/vla_lab_runs/smolvla_t10vis > $L/train.log 2>&1; stamp "train exit $?"
[ -d ~/vla_lab_runs/smolvla_t10vis/checkpoints/last/pretrained_model ] || { stamp "STOP: no checkpoint"; exit 1; }
wait
ev(){ out=$1; tag=$2; tasks=$3; ./vla_lab/eval_smolvla.sh --policy-path ~/vla_lab_runs/smolvla_t10vis/checkpoints/last/pretrained_model --output ~/vla_lab_runs/$out --tasks "$tasks" > $L/${out}_$tag.log 2>&1; stamp "$out $tag exit $?"; }
full(){ out=$1; ev $out a "T9 T1 T6 T5" & sleep 90; ev $out b "T10 T2 T4" & sleep 90; ev $out c "T7 T3 T8" & }
freegb(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | awk '{print int($1/1024)}'; }
if [ "$(freegb)" -ge 38 ]; then stamp "both repeats together (free $(freegb) GB)"; full eval_t10vis_rep1; sleep 90; full eval_t10vis_rep2; wait
else stamp "one repeat at a time (free $(freegb) GB)"; full eval_t10vis_rep1; wait; full eval_t10vis_rep2; wait; fi
for o in eval_t10vis_rep1 eval_t10vis_rep2; do
  ./run_python.sh vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/$o > $L/${o}_summary.log 2>&1
  python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/$o > $L/${o}_failure.log 2>&1
done
python team6/analysis/t10_reach.py eval_t10vis_rep1 eval_t10vis_rep2 > $L/t10_reach.log 2>&1
stamp "EXP5_DONE"
