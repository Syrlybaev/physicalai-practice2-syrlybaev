"""ЛР2: запуск train.py с переопределением весов компонент награды без правки train.py.

Пример (из ~/ap-physicalai-1):
    python3 /mnt/c/.../labs/lab2/train_override.py --reward gripper_box=2.0 -- --num_envs 512 --max_iters 30 --exp_name lr2_gb2
Всё после `--` уходит в train.py как есть.
Флаг `--torch-seed` перед `--` фиксирует генератор PyTorch для сравнения запусков.
"""
import sys

from mujoco_playground import registry

argv = sys.argv[1:]
overrides = {}
if "--" in argv:
    own, rest = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
else:
    own, rest = [], argv
it = iter(own)
for a in it:
    if a == "--reward":
        k, v = next(it).split("=")
        overrides[k] = float(v)
    elif a == "--torch-seed":
        import torch

        torch.manual_seed(int(next(it)))

_orig = registry.get_default_config


def patched(name):
    cfg = _orig(name)
    for k, v in overrides.items():
        if k not in cfg.reward_config.scales:
            raise KeyError(f"нет компоненты награды {k}: {list(cfg.reward_config.scales)}")
        cfg.reward_config.scales[k] = v
    print("reward scales:", dict(cfg.reward_config.scales))
    return cfg


registry.get_default_config = patched
sys.argv = ["train.py"] + rest
sys.path.insert(0, ".")
import train  # noqa: E402  (train.py из текущей папки ~/ap-physicalai-1)

train.main()
