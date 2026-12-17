# Практика 2 — Настройка обучения агента в Physical AI (PandaPickCube)

**Студент:** Сырлыбаев Баймурат Салихович  
**Группа:** ИДБ-23-13  
**ВУЗ:** ФГБОУ ВО «МГТУ «СТАНКИН»»  
**Курс:** Яндекс Практикум — Ассоциированные программы, «Физический ИИ»  
**Модуль:** Архитектура решений → Практика 2  

---

## Описание работы

В рамках Практики 2 изучена конфигурация и настройка обучения RL-агента (алгоритм PPO, библиотека RSL-RL) в среде симуляции `PandaPickCube` (манипулятор Franka Emika Panda, захват и перенос куба к целевой точке, `mujoco_playground` / репозиторий `ap-physicalai-1`), проведена **обязательная серия экспериментов** (`baseline_full`, `baseline_30`, `qpos_strong`, `box_target_strong`) и **самостоятельный эксперимент** (`gripper_box_reduced`) без правки исходного `train.py`.

Для всех 5 обученных политик в репозитории сохранены **чекпоинты (`model_*.pt`)**, конфиги (`config.json`), полные **логи обучения** и единый **лог независимого инференса** (10 эпизодов, `seed` 42–51, стандартная среда `PandaPickCube`, порог успеха `< 0.05 м`).

### Ключевые группы параметров обучения
1. **Среда и задача (`pick.py` / `default_config()`):** `episode_length = 150`, `ctrl_dt = 0.02`, `action_scale = 0.04`, веса награды по умолчанию: `gripper_box = 4.0`, `box_target = 8.0`, `no_floor_collision = 0.25`, `robot_target_qpos = 0.3`.
2. **Модель политики (`config.py`):** MLP актора и критика `[512, 256, 128]`, активация `elu`, `INIT_NOISE_STD = 1.0`.
3. **Алгоритм PPO и запуск (`rsl_rl_config()` + CLI `train.py`):** `learning_rate = 1e-3` (adaptive, `desired_kl = 0.01`), `gamma = 0.97`, `lam = 0.95`, `clip_param = 0.2`, `num_envs`, `max_iters`, `seed`, `save_interval`.

---

## Сводная таблица всех запусков (обязательная серия + самостоятельный эксперимент)

Окружение: Windows 11 + WSL2 (Ubuntu 24.04), NVIDIA GeForce RTX 2050 (4 ГБ), `venv-physai` (`mujoco 3.5.0`, `mujoco_playground 0.1.0`, `jax 0.6.2`, `rsl-rl-lib`), базовый коммит `ap-physicalai-1`: `70ea0fe`.  
Во всех запусках с бюджетом 30 итераций зафиксированы `--num_envs 512`, `--max_iters 30`, `num_steps_per_env = 40` (614 400 переходов), `--seed 1`, `--torch-seed 1`. Оценка всех 5 чекпоинтов проведена в одном прогоне (`evaluate_all.py`, 10 эпизодов, `seed` 42–51).

| Запуск | Серия | Изменённый вес награды | Бюджет (`envs × iters`) | `train_mean_reward` (финал) | `eval_mean_reward` (станд. среда) | Захваты | **SR (10 эп.)** | Среднее конечное расстояние, м | Чекпоинт |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **`baseline_full`** | Обязательная (эталон) | по умолчанию (`gb=4.0, bt=8.0, nfc=0.25, qpos=0.3`) | `4096 × 1001` | **1366.67** | **1386.36** | 10/10 | **9/10 (90%)** | **0.0197** | [`checkpoints/baseline_full/model_1000.pt`](checkpoints/baseline_full/model_1000.pt) |
| **`baseline_30`** | Обязательная (контроль 30 ит.) | по умолчанию | `512 × 30` | 338.56 | 398.12 | 0/10 | 0/10 (0%) | 0.3799 | [`checkpoints/baseline_30/model_29.pt`](checkpoints/baseline_30/model_29.pt) |
| **`qpos_strong`** | Обязательная (**reward hacking**) | `robot_target_qpos = 10.0` (было `0.3`) | `512 × 30` | **1240.26** | **136.53** | 0/10 | **0/10 (0%)** | 0.3680 | [`checkpoints/qpos_strong/model_29.pt`](checkpoints/qpos_strong/model_29.pt) |
| **`box_target_strong`** | Обязательная | `box_target = 20.0` (было `8.0`) | `512 × 30` | 333.10 | 350.86 | 0/10 | 0/10 (0%) | 0.3911 | [`checkpoints/box_target_strong/model_29.pt`](checkpoints/box_target_strong/model_29.pt) |
| **`gripper_box_reduced`** | Самостоятельный эксперимент | `gripper_box = 2.0` (было `4.0`) | `512 × 30` | 182.46 | 390.54 | 0/10 | 0/10 (0%) | 0.3952 | [`checkpoints/gripper_box_reduced/model_29.pt`](checkpoints/gripper_box_reduced/model_29.pt) |

> **Примечание по двум колонкам награды:** `train_mean_reward` — средняя награда в логе обучения `train.py` (считается с **модифицированными** весами награды запуска). `eval_mean_reward` — средняя награда при независимом инференсе в **стандартной** среде `PandaPickCube` с весами по умолчанию (`inference.py` / `evaluate_all.py`).

---

## Контрастный анализ: расхождение `mean_reward` и Success Rate (SR)

Ключевой вывод Практики 2 наглядно проявляется в сопоставлении **`baseline_full`** и **`qpos_strong`**:

1. **Высокий `train_mean_reward` при нулевом `SR` (`qpos_strong`, reward hacking):**
   - При усилении награды за близость к исходной позе (`robot_target_qpos = 10.0` вместо `0.3`) агент уже за 30 итераций достигает `train_mean_reward = 1240.26` — это в **3.7 раза выше** контрольного `baseline_30` (`338.56`) и почти на уровне полностью обученного `baseline_full` (`1366.67` за 1001 итерацию).
   - Однако независимый инференс показывает полный провал по целевой задаче: **`SR = 0/10 (0%)`**, **`grasps = 0/10`**, а в стандартной шкале награды `eval_mean_reward` обваливается до **136.53** (минимум среди всех пяти моделей).
   - Причина видна в разложении компонент награды на итерации 29 (`logs/qpos_strong.train.log`): `Mean episode robot_target_qpos = 0.7552` (против `0.1020` у `baseline_30`) и `no_floor_collision = 0.9987`, тогда как `gripper_box = 0.0906` (против `0.5387`) и `box_target = 0.0000`. Агент «взломал» функцию награды: вместо приближения к кубу и его переноса он просто удерживает манипулятор в исходной позе, получая стабильный поток очков.

2. **Контраст с полноценным `baseline_full` (`SR = 9/10`):**
   - При стандартных весах и достаточном бюджете (`4096 × 1001`) политика достигает одновременно высокого `train_mean_reward = 1366.67`, высокого `eval_mean_reward = 1386.36`, **`grasps = 10/10`**, **`SR = 9/10 (90%)`** и среднего конечного расстояния **0.0197 м** (порог успеха `0.05 м`).
   - Тем самым в одном эксперименте показаны оба полюса: истинное решение задачи (`baseline_full`: высокий `mean_reward` + `SR = 90%`) и ложный оптимум (`qpos_strong`: почти такой же `train_mean_reward = 1240.26` + `SR = 0%`).

3. **`box_target_strong` (`box_target = 20.0`):**
   - В среде `PandaPickCube` компонента `box_target` активируется только после приближения захвата к кубу (`reached_box`). На коротком бюджете в 30 итераций простое увеличение веса `box_target` с `8.0` до `20.0` не ускоряет первичный захват: `train_mean_reward = 333.10`, `eval_mean_reward = 350.86`, `SR = 0/10`, `mean_dist = 0.3911 м`.

4. **Самостоятельный эксперимент `gripper_box_reduced` (`gripper_box = 2.0`):**
   - **Гипотеза до запуска:** снижение `gripper_box` с `4.0` до `2.0` уменьшит доминирование награды за приближение руки и повысит относительный вклад переноса куба (`box_target`), что может увеличить `SR`.
   - **Результат:** на бюджете 30 итераций гипотеза не подтвердилась — в обоих запусках `SR = 0/10`, `grasps = 0/10`, а среднее конечное расстояние при `gripper_box = 2.0` оказалось на `0.0153 м` хуже (`0.3952 м` против `0.3799 м` у `baseline_30`). Ослабление сигнала приближения ухудшило начальное сближение захвата с кубом.

---

## Состав репозитория

- [`README.md`](README.md) — сводка всех 5 запусков, контрастный анализ `mean_reward` vs `SR` и команды воспроизведения.
- [`EXPERIMENT.md`](EXPERIMENT.md) — подробный протокол обязательной серии и самостоятельного эксперимента.
- [`report.md`](report.md) — теоретико-практический отчёт по ЛР №2 / Практике 2.
- [`train_override.py`](train_override.py) — обёртка над `train.py` для переопределения весов награды (`--reward key=value`) и фиксации `--torch-seed`.
- [`evaluate_all.py`](evaluate_all.py) — единый headless-инференс для серии чекпоинтов с сохранением подробного CSV и сводного JSON.
- [`run_practice2_series.sh`](run_practice2_series.sh) — воспроизводимый bash-скрипт обучения серии и единого инференса.
- [`checkpoints/`](checkpoints/) — сохранённые чекпоинты (`model_1000.pt`, `model_29.pt`) и `config.json` для всех 5 запусков:
  - `checkpoints/baseline_full/model_1000.pt`
  - `checkpoints/baseline_30/model_29.pt`
  - `checkpoints/qpos_strong/model_29.pt`
  - `checkpoints/box_target_strong/model_29.pt`
  - `checkpoints/gripper_box_reduced/model_29.pt`
- [`logs/`](logs/) — полные журналы обучения и независимого инференса:
  - `logs/baseline_full.train.log`, `logs/baseline_30.train.log`, `logs/qpos_strong.train.log`, `logs/box_target_strong.train.log`, `logs/gripper_box_reduced.train.log`
  - [`logs/practice2_inference_20261217.log`](logs/practice2_inference_20261217.log) — полный stdout инференса всех 5 политик (50 эпизодов)
  - [`logs/practice2_eval_20261217.csv`](logs/practice2_eval_20261217.csv) — поэпизодные метрики (`seed` 42–51)
  - [`logs/practice2_eval_summary_20261217.json`](logs/practice2_eval_summary_20261217.json) — агрегированная сводка по всем 5 политикам
- [`evaluate_checkpoints.py`](evaluate_checkpoints.py), [`run_comparison.sh`](run_comparison.sh), [`lr2_reward_comparison_20261208.csv`](lr2_reward_comparison_20261208.csv), [`lr2_gripper_box2.log`](lr2_gripper_box2.log) — артефакты первичной сдачи от 08.12.2026 (сохранены для истории).

---

## Независимая проверка инференсом (воспроизведение)

Из корня репозитория курса `~/ap-physicalai-1` с активированным окружением `~/venv-physai`:

### 1. Проверка всех 5 чекпоинтов единым скриптом (headless, 10 эпизодов, `seed` 42–51)
```bash
REPO=/path/to/physicalai-practice2-syrlybaev
python3 "$REPO/evaluate_all.py" --episodes 10 --seed 42 \
    --out-csv practice2_eval.csv \
    --out-summary practice2_eval_summary.json \
    baseline_full="$REPO/checkpoints/baseline_full/model_1000.pt" \
    baseline_30="$REPO/checkpoints/baseline_30/model_29.pt" \
    qpos_strong="$REPO/checkpoints/qpos_strong/model_29.pt" \
    box_target_strong="$REPO/checkpoints/box_target_strong/model_29.pt" \
    gripper_box_reduced="$REPO/checkpoints/gripper_box_reduced/model_29.pt"
```

### 2. Проверка отдельного чекпоинта штатным `inference.py` курса
```bash
python3 inference.py --checkpoint "$REPO/checkpoints/baseline_full/model_1000.pt" --episodes 10 --seed 42
python3 inference.py --checkpoint "$REPO/checkpoints/qpos_strong/model_29.pt" --episodes 10 --seed 42
python3 inference.py --checkpoint "$REPO/checkpoints/box_target_strong/model_29.pt" --episodes 10 --seed 42
python3 inference.py --checkpoint "$REPO/checkpoints/gripper_box_reduced/model_29.pt" --episodes 10 --seed 42
```

### 3. Повторное обучение всей серии с нуля
```bash
bash "$REPO/run_practice2_series.sh"
```
