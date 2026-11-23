#!/usr/bin/env bash
# Team 6 training wrapper: identical to vla_lab/train_smolvla.sh except that the PyTorch memory cap is a
# variable (TEAM6_VRAM_GB, default 7.0 like the course wrapper). The project rule allows up to 16 GB.
#   TEAM6_VRAM_GB=15.0 ./team6/train_team6.sh --output_dir ~/vla_lab_runs/<name> [lerobot-train overrides]
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_ROOT="${VLA_DATASET_ROOT:-${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab/merged/RBY1-T1-T10-Oracle}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
exec "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/train_smolvla.py" --max-vram-gb "${TEAM6_VRAM_GB:-7.0}" -- \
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
