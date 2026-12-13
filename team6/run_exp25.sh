#!/bin/bash
# Team 6, experiment 25 (PLAN.md section 63): the submission command as written, from a freshly cloned folder, all ten tasks, one process.
source ~/anaconda3/etc/profile.d/conda.sh && conda activate vla-lab
L=~/vla_lab_runs/exp25; mkdir -p $L
F=~/team6_fresh_check/robotics_work3
stamp(){ echo "$(date +%F_%T) $*" >> $L/progress.txt; }
stamp "exp25 start"
cd $F || { stamp "STOP: no fresh folder"; exit 1; }
git pull -q origin team6/vla-project; stamp "fresh folder at $(git log --oneline | head -1 | cut -c1-7)"
[ -d final_weights/pretrained_model ] || { stamp "STOP: no weights"; exit 1; }
python vla_lab/scripts/vram_monitor.py --out $L/vram_eval.csv > /dev/null 2>&1 &
MON=$!; disown $MON
RBY1_REPOS_ROOT=$HOME ./vla_lab/eval_smolvla.sh --policy-path final_weights/pretrained_model --output ~/team6_fresh_check/eval_final_full --avg-samples 8 > $L/eval_final_full.log 2>&1
stamp "eval_final_full exit $?"
kill $MON
python vla_lab/scripts/failure_analysis.py --eval ~/team6_fresh_check/eval_final_full > $L/failure.log 2>&1
stamp "EXP25_DONE"
