#!/usr/bin/env bash
# Запуск из ~/ap-physicalai-1 с активным ~/venv-physai.
set -euo pipefail

lab=$(cd -- "$(dirname -- "$0")" && pwd)
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONHASHSEED=1
export JAX_COMPILATION_CACHE_DIR="$PWD/run_logs/jax_lr2_cache"

mkdir -p run_logs
control=lr2_gb4_control_seeded_20261208
reduced=lr2_gb2_reduced_seeded_20261208

train() {
    local weight=$1 experiment=$2
    local checkpoint="logs/$experiment/model_29.pt"
    if [[ -s "$checkpoint" ]]; then
        printf 'Using %s\n' "$checkpoint"
        return
    fi
    if [[ -e "logs/$experiment" || -e "run_logs/$experiment.train.log" ]]; then
        printf 'Incomplete training output: %s\n' "$experiment" >&2
        return 1
    fi
    python -u "$lab/train_override.py" --torch-seed 1 --reward "gripper_box=$weight" -- \
        --num_envs 512 --max_iters 30 --seed 1 --save_interval 10 --exp_name "$experiment" \
        2>&1 | tee "run_logs/$experiment.train.log"
    test -s "$checkpoint"
}

train 4.0 "$control"
train 2.0 "$reduced"
python -u "$lab/evaluate_checkpoints.py" \
    "logs/$control/model_29.pt" "logs/$reduced/model_29.pt" \
    --out run_logs/lr2_reward_comparison_20261208.csv
