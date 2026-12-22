"""Обучение Panda PickCube с RSL-RL (PPO) для Практики 2.

Примеры запуска:
    python3 train.py --exp_name baseline
    python3 train.py --num_envs 2048 --exp_name num_envs_2048
    python3 train.py --max_iters 500 --exp_name max_iters_500
    python3 train.py --box_target 40.0 --exp_name box_target_strong
    python3 train.py --robot_target_qpos 30.0 --exp_name qpos_strong
    python3 train.py --no_floor_collision 2.5 --exp_name no_floor_collision_strong
    python3 train.py --learning_rate 1e-3 --exp_name lr_1e3
"""

import argparse
import json
import os
import time
from datetime import datetime

from device_utils import (
    apply_mjx_overrides_to_playground_cfg,
    default_num_envs,
    default_torch_device,
    rslrl_brax_wrapper_jax_device_rank,
)

import jax
import torch
from mujoco_playground import registry, wrapper_torch
from rsl_rl.runners import OnPolicyRunner

from config import ENV_NAME, build_runner_cfg


jax.config.update("jax_default_matmul_precision", "highest")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Обучение PandaPickCube (RSL-RL PPO)")
    parser.add_argument("--exp_name", type=str, default=None,
                        help="Имя эксперимента (default: PandaPickCube_YYYYMMDD_HHMMSS)")
    parser.add_argument("--num_envs", type=int, default=None,
                        help="Число параллельных сред (по умолчанию: 4096 на CUDA, меньше на CPU/MPS)")
    parser.add_argument("--max_iters", type=int, default=1001,
                        help="Количество итераций обучения (default: 1001)")
    parser.add_argument("--device", type=str, default=None,
                        help="Устройство PyTorch (по умолчанию: лучший доступный cuda/mps/cpu)")
    parser.add_argument("--resume", type=str, default=None,
                        help="Путь к чекпоинту для продолжения обучения")
    parser.add_argument("--save_interval", type=int, default=50,
                        help="Интервал сохранения чекпоинтов (default: 50)")
    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed (default: 1)")

    # Переопределения параметров награды (Практика 2, Уроки 5 и 7)
    parser.add_argument("--gripper_box", type=float, default=None,
                        help="Вес компоненты reward_config.scales.gripper_box (дефолт 4.0)")
    parser.add_argument("--box_target", type=float, default=None,
                        help="Вес компоненты reward_config.scales.box_target (дефолт 8.0)")
    parser.add_argument("--no_floor_collision", type=float, default=None,
                        help="Вес компоненты reward_config.scales.no_floor_collision (дефолт 0.25)")
    parser.add_argument("--robot_target_qpos", type=float, default=None,
                        help="Вес компоненты reward_config.scales.robot_target_qpos (дефолт 0.3)")

    # Переопределения гиперпараметров алгоритма/политики (Практика 2, Урок 7)
    parser.add_argument("--learning_rate", type=float, default=None,
                        help="Переопределение cfg_dict['algorithm']['learning_rate']")
    parser.add_argument("--init_noise_std", type=float, default=None,
                        help="Переопределение начального std политики")
    return parser.parse_args()


def resolve_log_dir(args) -> str:
    """Возвращает директорию лога и создаёт её."""
    if args.exp_name:
        exp_name = args.exp_name
    elif args.resume:
        exp_name = os.path.basename(os.path.dirname(os.path.abspath(args.resume)))
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_name = f"{ENV_NAME}_{timestamp}"

    log_dir = os.path.join("logs", exp_name)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def main():
    args = parse_args()

    device = default_torch_device(args.device)
    num_envs = default_num_envs(args.num_envs)
    device_rank = rslrl_brax_wrapper_jax_device_rank(device)

    log_dir = resolve_log_dir(args)

    env_cfg = registry.get_default_config(ENV_NAME)
    apply_mjx_overrides_to_playground_cfg(env_cfg)

    reward_overrides = {}
    for key in ("gripper_box", "box_target", "no_floor_collision", "robot_target_qpos"):
        val = getattr(args, key)
        if val is not None:
            env_cfg.reward_config.scales[key] = val
            reward_overrides[key] = val

    print(f"Среда:             {ENV_NAME}")
    print(f"Устройство:        {device}")
    print(f"Параллельных сред: {num_envs}")
    print(f"Итерации:          {args.max_iters}")
    print(f"Seed:              {args.seed}")
    print(f"Лог/чекпоинты:     {log_dir}")
    print(f"reward_config.scales:\n{env_cfg.reward_config.scales}")
    print()

    raw_env = registry.load(ENV_NAME, config=env_cfg)

    brax_env = wrapper_torch.RSLRLBraxWrapper(
        raw_env,
        num_actors=num_envs,
        seed=args.seed,
        episode_length=env_cfg.episode_length,
        action_repeat=1,
        device_rank=device_rank,
    )
    brax_env.device = torch.device(device)
    brax_env.cfg = {}

    cfg_dict = build_runner_cfg(raw_env.observation_size)
    cfg_dict["seed"] = args.seed
    cfg_dict["max_iterations"] = args.max_iters
    cfg_dict["save_interval"] = args.save_interval

    if args.learning_rate is not None:
        cfg_dict["algorithm"]["learning_rate"] = args.learning_rate
    if args.init_noise_std is not None:
        cfg_dict["actor"]["distribution_cfg"]["init_std"] = args.init_noise_std

    print(f"learning_rate: {cfg_dict['algorithm']['learning_rate']}")
    print(f"init_std:      {cfg_dict['actor']['distribution_cfg']['init_std']}")

    # Сохраняем полный конфиг (включая reward_config.scales и CLI-параметры)
    saved_cfg = dict(cfg_dict)
    saved_cfg["meta"] = {
        "env_name": ENV_NAME,
        "exp_name": os.path.basename(log_dir),
        "num_envs": num_envs,
        "max_iters": args.max_iters,
        "seed": args.seed,
        "reward_scales": {k: float(v) for k, v in env_cfg.reward_config.scales.items()},
        "reward_overrides": reward_overrides,
        "learning_rate_override": args.learning_rate,
        "init_noise_std_override": args.init_noise_std,
    }
    config_path = os.path.join(log_dir, "config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(saved_cfg, f, indent=2, default=str, ensure_ascii=False)
    print(f"Конфиг сохранён: {config_path}")

    runner = OnPolicyRunner(brax_env, cfg_dict, log_dir, device=device)

    if args.resume:
        print(f"Загрузка чекпоинта: {args.resume}")
        runner.load(args.resume, map_location=device)

    print("=" * 60)
    print("  Начинаю обучение...")
    print("=" * 60)
    print()

    t_start = time.time()
    runner.learn(
        num_learning_iterations=args.max_iters,
        init_at_random_ep_len=False,
    )
    elapsed = time.time() - t_start

    # Сохраняем фактическое время обучения
    meta_path = os.path.join(log_dir, "train_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "exp_name": os.path.basename(log_dir),
            "elapsed_seconds": round(elapsed, 2),
            "elapsed_minutes": round(elapsed / 60.0, 2),
            "num_envs": num_envs,
            "max_iters": args.max_iters,
            "seed": args.seed,
            "reward_scales": saved_cfg["meta"]["reward_scales"],
            "learning_rate": cfg_dict["algorithm"]["learning_rate"],
            "init_std": cfg_dict["actor"]["distribution_cfg"]["init_std"],
        }, f, indent=2, ensure_ascii=False)

    print()
    print("=" * 60)
    print(f"  Обучение завершено за {elapsed:.0f} с ({elapsed / 60:.1f} мин)")
    print(f"  Логи и чекпоинты: {log_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
