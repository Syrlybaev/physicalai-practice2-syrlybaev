"""Оценка двух политик PandaPickCube без окна, из корня ap-physicalai-1."""

import argparse
import csv
import math
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs=2, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Выходной файл уже существует: {args.out}")
    for checkpoint in args.checkpoints:
        if not checkpoint.is_file():
            parser.error(f"Чекпоинт не найден: {checkpoint}")

    sys.path.insert(0, str(Path.cwd()))
    import inference as course

    seed = 42
    episodes = 10
    device = course.default_torch_device(None)
    env_cfg = course.registry.get_default_config(course.ENV_NAME)
    course.apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = course.registry.load(course.ENV_NAME, config=env_cfg)
    jit_reset = course.jax.jit(env.reset)
    jit_step = course.jax.jit(env.step)
    is_dict_obs = isinstance(env.observation_size, dict)

    rows = []
    for checkpoint in args.checkpoints:
        experiment = checkpoint.parent.name
        course.torch.manual_seed(seed)
        runner = course.build_runner(str(checkpoint), device)
        policy = runner.get_inference_policy(device=device)
        successes = 0
        grasps = 0
        for episode in range(episodes):
            episode_seed = seed + episode
            rng = course.jax.random.PRNGKey(episode_seed)
            _, reward, grasped, success, distance = course.rollout_single_episode(
                env, policy, rng, env_cfg.episode_length, is_dict_obs, jit_reset, jit_step
            )
            if not math.isfinite(distance):
                raise RuntimeError(f"{experiment}, эпизод {episode + 1}: некорректное расстояние {distance}")
            rows.append((experiment, episode + 1, episode_seed, int(grasped), int(success), distance, reward))
            print(f"{experiment} | {episode + 1}/{episodes} | {distance:.4f} м | успех {int(success)}", flush=True)
            successes += int(success)
            grasps += int(grasped)
        print(f"{experiment}: захваты {grasps}/{episodes}, SR {successes}/{episodes}", flush=True)

    with args.out.open("x", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(("experiment", "episode", "seed", "grasp", "success", "distance_m", "reward"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
