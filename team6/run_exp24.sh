#!/bin/bash
# Team 6, experiment 24 (PLAN.md section 59): model K (50k), one sample with zero start noise, ten tasks. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp24; mkdir -p $L
P=~/vla_lab_runs/smolvla_h50k/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp24 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
free(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}'; }
ev(){ r=$1; g=$2; t="$3"; out=eval_K_noise0_rep$r; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "$t" --noise-scale 0 > $L/${out}_$g.log 2>&1; stamp "$out $g exit $?"; }
for job in "1 a T9 T1 T6 T5" "2 a T9 T1 T6 T5" "1 b T10 T2 T4" "2 b T10 T2 T4" "1 c T7 T3 T8" "2 c T7 T3 T8"; do
  set -- $job; r=$1; g=$2; shift 2
  while [ "$(free)" -lt 8500 ]; do sleep 60; done
  stamp "launch rep$r $g ($*) free $(free) MiB"
  ev $r $g "$*" &
  sleep 150
done
wait
kill $MON
for r in 1 2; do python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_K_noise0_rep$r > $L/rep${r}_failure.log 2>&1; done
python team6/analysis/t10_lateral.py eval_K_noise0_rep1 eval_K_noise0_rep2 > $L/t10_lateral.txt 2>&1
stamp "EXP24_DONE"
