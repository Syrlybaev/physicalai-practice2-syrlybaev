#!/usr/bin/env bash
# Полная воспроизводимая серия экспериментов Практики 2 (PandaPickCube).
# Запуск из корня ~/ap-physicalai-1 с активированным ~/venv-physai:
#   bash /path/to/physicalai-practice2-syrlybaev/run_practice2_series.sh
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")" && pwd)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONHASHSEED=1
export JAX_COMPILATION_CACHE_DIR="$PWD/run_logs/jax_lr2_cache"
mkdir -p run_logs

train_run() {
    local reward_arg=$1
    local exp_name=$2
    local ckpt="logs/$exp_name/model_29.pt"
    if [[ -s "$ckpt" ]]; then
        printf 'Using existing checkpoint: %s\n' "$ckpt"
        return 0
    fi
    python3 -u "$repo/train_override.py" --torch-seed 1 --reward "$reward_arg" -- \
        --num_envs 512 --max_iters 30 --seed 1 --save_interval 10 --exp_name "$exp_name" \
        2>&1 | tee "run_logs/$exp_name.train.log"
    test -s "$ckpt"
}

# 1. Контрольный baseline на бюджете 30 итераций (512 сред)
train_run "gripper_box=4.0" "lr2_gb4_control_seeded_20261208"

# 2. Обязательная серия: qpos_strong (reward hacking: robot_target_qpos = 10.0 вместо 0.3)
train_run "robot_target_qpos=10.0" "lr2_qpos_strong_20261217"

# 3. Обязательная серия: box_target_strong (box_target = 20.0 вместо 8.0)
train_run "box_target=20.0" "lr2_box_target_strong_20261217"

# 4. Самостоятельный эксперимент: снижение gripper_box до 2.0
train_run "gripper_box=2.0" "lr2_gb2_reduced_seeded_20261208"

# 5. Единая независимая оценка (headless-инференс, 10 эпизодов, seed 42..51)
python3 -u "$repo/evaluate_all.py" --episodes 10 --seed 42 \
    --out-csv run_logs/practice2_eval_20261217.csv \
    --out-summary run_logs/practice2_eval_summary_20261217.json \
    baseline_full=logs/my_first_run/model_1000.pt \
    baseline_30=logs/lr2_gb4_control_seeded_20261208/model_29.pt \
    qpos_strong=logs/lr2_qpos_strong_20261217/model_29.pt \
    box_target_strong=logs/lr2_box_target_strong_20261217/model_29.pt \
    gripper_box_reduced=logs/lr2_gb2_reduced_seeded_20261208/model_29.pt \
    2>&1 | tee run_logs/practice2_inference_20261217.log
