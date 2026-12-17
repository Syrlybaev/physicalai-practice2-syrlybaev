"""Единая воспроизводимая оценка (headless-инференс) политик PandaPickCube.

Запуск из корня ~/ap-physicalai-1 с активным ~/venv-physai:
    python3 evaluate_all.py --out-csv eval_episodes.csv --out-summary eval_summary.json \
        baseline_full=logs/my_first_run/model_1000.pt \
        baseline_30=logs/lr2_gb4_control_seeded_20261208/model_29.pt \
        qpos_strong=logs/lr2_qpos_strong_20261217/model_29.pt \
        box_target_strong=logs/lr2_box_target_strong_20261217/model_29.pt \
        gripper_box_reduced=logs/lr2_gb2_reduced_seeded_20261208/model_29.pt
"""

import argparse
import csv
import json
import math
from pathlib import Path
import sys


def parse_item(spec: str):
    if "=" in spec:
        label, path_str = spec.split("=", 1)
    else:
        p = Path(spec)
        label, path_str = p.parent.name, spec
    return label.strip(), Path(path_str.strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", help="label=path/to/model.pt или path/to/model.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-csv", required=True, type=Path)
    parser.add_argument("--out-summary", required=True, type=Path)
    args = parser.parse_args()

    items = [parse_item(s) for s in args.checkpoints]
    for label, ckpt in items:
        if not ckpt.is_file():
            parser.error(f"Чекпоинт не найден для {label}: {ckpt}")

    sys.path.insert(0, str(Path.cwd()))
    import inference as course

    device = course.default_torch_device(None)
    env_cfg = course.registry.get_default_config(course.ENV_NAME)
    course.apply_mjx_overrides_to_playground_cfg(env_cfg)
    env = course.registry.load(course.ENV_NAME, config=env_cfg)
    jit_reset = course.jax.jit(env.reset)
    jit_step = course.jax.jit(env.step)
    is_dict_obs = isinstance(env.observation_size, dict)

    print(f"Environment: {course.ENV_NAME} | Device: {device} | Episodes: {args.episodes} | Seed base: {args.seed}", flush=True)
    print(f"Success threshold: {course.SUCCESS_THRESHOLD:.2f} m | Grasp z threshold: {course.GRASP_Z_THRESHOLD:.2f} m", flush=True)
    print("=" * 78, flush=True)

    rows = []
    summary = []
    for label, checkpoint in items:
        course.torch.manual_seed(args.seed)
        runner = course.build_runner(str(checkpoint), device)
        policy = runner.get_inference_policy(device=device)

        successes = 0
        grasps = 0
        rewards = []
        distances = []

        print(f"\n[{label}] checkpoint={checkpoint}", flush=True)
        for ep in range(args.episodes):
            ep_seed = args.seed + ep
            rng = course.jax.random.PRNGKey(ep_seed)
            _, reward, grasped, success, distance = course.rollout_single_episode(
                env, policy, rng, env_cfg.episode_length, is_dict_obs, jit_reset, jit_step
            )
            if not math.isfinite(distance) or not math.isfinite(reward):
                raise RuntimeError(f"{label}, ep {ep + 1}: non-finite metric dist={distance}, reward={reward}")
            rows.append((label, str(checkpoint), ep + 1, ep_seed, int(grasped), int(success), round(distance, 6), round(float(reward), 4)))
            successes += int(success)
            grasps += int(grasped)
            rewards.append(float(reward))
            distances.append(float(distance))
            print(
                f"  ep {ep + 1:2d}/{args.episodes} (seed={ep_seed}): "
                f"eval_reward={reward:8.2f} | grasp={int(grasped)} | success={int(success)} | dist={distance:.4f} m",
                flush=True,
            )

        mean_reward = sum(rewards) / len(rewards)
        mean_dist = sum(distances) / len(distances)
        sr_pct = 100.0 * successes / args.episodes
        rec = {
            "label": label,
            "checkpoint": str(checkpoint),
            "episodes": args.episodes,
            "seed_start": args.seed,
            "seed_end": args.seed + args.episodes - 1,
            "grasps": grasps,
            "successes": successes,
            "sr_pct": round(sr_pct, 1),
            "eval_mean_reward": round(mean_reward, 2),
            "mean_final_distance_m": round(mean_dist, 4),
        }
        summary.append(rec)
        print(
            f"  => SUMMARY [{label}]: grasps={grasps}/{args.episodes}, "
            f"SR={successes}/{args.episodes} ({sr_pct:.0f}%), "
            f"eval_mean_reward={mean_reward:.2f}, mean_dist={mean_dist:.4f} m",
            flush=True,
        )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(("experiment", "checkpoint", "episode", "seed", "grasp", "success", "distance_m", "eval_reward"))
        w.writerows(rows)

    args.out_summary.parent.mkdir(parents=True, exist_ok=True)
    args.out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved CSV:", args.out_csv, flush=True)
    print("Saved JSON:", args.out_summary, flush=True)


if __name__ == "__main__":
    main()
