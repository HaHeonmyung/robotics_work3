#!/bin/bash
# Team 6, experiment 21 (PLAN.md section 52): model K (50k) with --avg-samples 8 on the seven remaining tasks. Evaluation only.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
cd ~/lightwheel_rby1_transfer
L=~/vla_lab_runs/exp21; mkdir -p $L
P=~/vla_lab_runs/smolvla_h50k/checkpoints/last/pretrained_model
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp21 start"
[ -d $P ] || { stamp "STOP: no checkpoint"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
free(){ nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits | awk -F, '{print $1-$2}'; }
ev(){ r=$1; g=$2; t="$3"; out=eval_K_avg8_rest_rep$r; ./vla_lab/eval_smolvla.sh --policy-path $P --output ~/vla_lab_runs/$out --tasks "$t" --avg-samples 8 > $L/${out}_$g.log 2>&1; stamp "$out $g exit $?"; }
for job in "1 a T1 T6 T5" "2 a T1 T6 T5" "1 b T2 T4" "2 b T2 T4" "1 c T3 T8" "2 c T3 T8"; do
  set -- $job; r=$1; g=$2; shift 2
  while [ "$(free)" -lt 7500 ]; do sleep 60; done
  stamp "launch rep$r $g ($*) free $(free) MiB"
  ev $r $g "$*" &
  sleep 150
done
wait
kill $MON
for r in 1 2; do python vla_lab/scripts/failure_analysis.py --eval ~/vla_lab_runs/eval_K_avg8_rest_rep$r > $L/rep${r}_failure.log 2>&1; done
stamp "EXP21_DONE"
