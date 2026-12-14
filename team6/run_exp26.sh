#!/bin/bash
# Team 6, experiment 26 (PLAN.md section 66): model K's recipe with temporally smooth start noise (sigma 4), then ten tasks x 2 with --avg-samples 8.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp26; mkdir -p $L
RUN=~/vla_lab_runs/smolvla_h50k_smooth4
P=$RUN/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp26 start"
if [ ! -d $P ]; then
  python vla_lab/scripts/vram_monitor.py --out $L/vram_train.csv > /dev/null 2>&1 &
  MON=$!; disown $MON
  VLA_DATASET_ROOT=$HOME/datasets/vla_lab/merged/RBY1-T1-T10-vis-T9panel SMOOTH_NOISE_SIGMA=4 ./vla_lab/train_smooth_noise_experiment.sh \
    --output_dir=$RUN --steps=50000 --policy.scheduler_decay_steps=50000 --save_freq=50000 > $L/train.log 2>&1
  stamp "train exit $?"
  kill $MON
fi
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
free(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}'; }
ev(){ r=$1; g=$2; t="$3"; out=eval_K_smooth4_avg8_rep$r; ./vla_lab/eval_smooth_noise.sh --sigma 4 --policy-path $P --output ~/vla_lab_runs/$out --tasks "$t" --avg-samples 8 > $L/${out}_$g.log 2>&1; stamp "$out $g exit $?"; }
for job in "1 a T9 T1 T6" "2 a T9 T1 T6" "1 b T10 T2 T4" "2 b T10 T2 T4" "1 c T7 T3 T8" "2 c T7 T3 T8" "1 d T5" "2 d T5"; do
  set -- $job; r=$1; g=$2; shift 2
  while [ "$(free)" -lt 8500 ]; do sleep 60; done
  stamp "launch rep$r $g ($*) free $(free) MiB"
  ev $r $g "$*" &
  sleep 150
done
wait
kill $MON
for r in 1 2; do python vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/eval_K_smooth4_avg8_rep$r > /dev/null 2>&1; python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_K_smooth4_avg8_rep$r > $L/rep${r}_failure.log 2>&1; done
python vla_lab/scripts/jitter_metric.py ~/vla_lab_runs/eval_K_avg8_rest_rep1 ~/vla_lab_runs/eval_K_avg8_t7910_rep1 ~/vla_lab_runs/eval_K_smooth4_avg8_rep1 ~/vla_lab_runs/eval_K_smooth4_avg8_rep2 > $L/jitter.txt 2>&1
python team6/analysis/t10_lateral.py eval_K_smooth4_avg8_rep1 eval_K_smooth4_avg8_rep2 > $L/t10_lateral.txt 2>&1
stamp "EXP26_DONE"
