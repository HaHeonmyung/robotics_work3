#!/bin/bash
# Team 6, experiment 26 resumed (PLAN.md section 66): the evaluation was stopped on the user's request at 02:37 on 12/15;
# this continues it from the next unfinished seed of every task (team6/analysis/eval_smooth_resume.py).
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
export PYTHONPATH=$PWD/vla_lab/scripts
L=~/vla_lab_runs/exp26
P=~/vla_lab_runs/smolvla_h50k_smooth4/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp26 resume"
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval_resume.csv > /dev/null 2>&1 &
MON=$!; disown $MON
free(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}'; }
ev(){ r=$1; g=$2; shift 2; out=~/vla_lab_runs/eval_K_smooth4_avg8_rep$r
  for T in "$@"; do
    [ -f $out/$T/summary.json ] && continue
    rm -f $out/$T/_tmp_seed*.mp4
    ./run_python.sh team6/analysis/eval_smooth_resume.py --sigma 4 --task $T --policy-path $P --output $out --avg-samples 8 2>&1 \
      | grep --line-buffered -E "^(POLICY|\[T|TASK_SUMMARY|SMOOTH_NOISE|RESUME)|Error|Traceback" >> $L/resume_rep${r}_$g.log
    [ -f $out/$T/summary.json ] || { stamp "rep$r $T FAILED"; return 1; }
  done; stamp "rep$r $g done"; }
for job in "1 a T9" "2 a T9" "1 b T10 T2 T4" "2 b T10 T2 T4" "1 c T7 T3 T8" "2 c T7 T3 T8" "1 d T5 T1 T6" "2 d T5 T1 T6"; do
  set -- $job
  while [ "$(free)" -lt 8500 ]; do sleep 60; done
  stamp "launch rep$1 $2 free $(free) MiB"
  ev "$@" &
  sleep 150
done
wait
kill $MON
for r in 1 2; do python vla_lab/scripts/eval_summary.py --output ~/vla_lab_runs/eval_K_smooth4_avg8_rep$r > $L/rep${r}_summary.txt 2>&1; python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_K_smooth4_avg8_rep$r > $L/rep${r}_failure.log 2>&1; done
python vla_lab/scripts/jitter_metric.py ~/vla_lab_runs/eval_K_avg8_rest_rep1 ~/vla_lab_runs/eval_K_avg8_t7910_rep1 ~/vla_lab_runs/eval_K_smooth4_avg8_rep1 ~/vla_lab_runs/eval_K_smooth4_avg8_rep2 > $L/jitter.txt 2>&1
python team6/analysis/t10_lateral.py eval_K_smooth4_avg8_rep1 eval_K_smooth4_avg8_rep2 > $L/t10_lateral.txt 2>&1
stamp "EXP26_DONE"
