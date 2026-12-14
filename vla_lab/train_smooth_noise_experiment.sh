#!/usr/bin/env bash
# Same as train_smolvla.sh (same defaults: 25k steps, batch 16, seed 1000) but with temporally smooth
# flow-matching noise. SMOOTH_NOISE_SIGMA (default 4 steps) must match the evaluation's --sigma.
#   ./vla_lab/train_smooth_noise_experiment.sh --output_dir "$HOME/vla_lab_runs/smolvla_smooth_noise_s4"
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_ROOT="${VLA_DATASET_ROOT:-${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab/merged/RBY1-T1-T10-Oracle}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/train_smooth_noise_experiment.py" \
    --sigma "${SMOOTH_NOISE_SIGMA:-4}" --max-vram-gb 7.0 -- \
    --policy.path=lerobot/smolvla_base \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.scheduler_decay_steps=25000 \
    --dataset.repo_id=local/RBY1-T1-T10-Oracle \
    --dataset.root="$DATASET_ROOT" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 \
    --steps=25000 \
    --save_freq=5000 \
    --log_freq=100 \
    --num_workers=4 \
    --seed=1000 \
    --wandb.enable=false \
    "$@"
