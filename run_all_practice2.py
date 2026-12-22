"""Последовательный запуск всех 5 экспериментов Практики 2 (для локального Docker).

Запуск внутри контейнера:
    python3 run_all_practice2.py
    python3 run_all_practice2.py --max_iters 1001 --base_num_envs 4096 --seed 31
"""

import argparse
import glob
import os
import re
import subprocess
import sys


def latest_checkpoint(log_dir: str) -> str:
    ckpts = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"Нет чекпоинтов в {log_dir}")
    ckpts.sort(key=lambda p: int(re.search(r"model_(\d+)\.pt$", p).group(1)))
    return ckpts[-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_num_envs", type=int, default=4096)
    parser.add_argument("--max_iters", type=int, default=1001)
    parser.add_argument("--seed", type=int, default=31)
    parser.add_argument("--base_lr", type=float, default=3e-4)
    parser.add_argument("--base_init_std", type=float, default=0.5)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()

    half_envs = args.base_num_envs // 2
    common = [
        "--max_iters", str(args.max_iters),
        "--seed", str(args.seed),
        "--learning_rate", str(args.base_lr),
        "--init_noise_std", str(args.base_init_std),
    ]

    experiments = [
        ("baseline", ["--num_envs", str(args.base_num_envs)] + common),
        (f"num_envs_{half_envs}", ["--num_envs", str(half_envs)] + common),
        ("box_target_strong", ["--num_envs", str(args.base_num_envs), "--box_target", "40.0"] + common),
        ("qpos_strong", ["--num_envs", str(args.base_num_envs), "--robot_target_qpos", "30.0"] + common),
        ("no_floor_collision_strong", ["--num_envs", str(args.base_num_envs), "--no_floor_collision", "2.5"] + common),
    ]

    for exp_name, flags in experiments:
        log_dir = os.path.join("logs", exp_name)
        eval_json = os.path.join(log_dir, "eval.json")
        if os.path.exists(eval_json):
            print(f"[SKIP] {exp_name} уже выполнен ({eval_json} существует).")
            continue

        train_cmd = [sys.executable, "train.py", "--exp_name", exp_name] + flags
        print("\n" + "=" * 70)
        print("RUN:", " ".join(train_cmd))
        print("=" * 70)
        subprocess.run(train_cmd, check=True)

        ckpt = latest_checkpoint(log_dir)
        video_path = os.path.join(log_dir, "video.mp4")
        inf_cmd = [
            sys.executable, "inference.py",
            "--checkpoint", ckpt,
            "--episodes", str(args.episodes),
            "--record", video_path,
            "--save_json", eval_json,
        ]
        print("EVAL:", " ".join(inf_cmd))
        subprocess.run(inf_cmd, check=True)

    subprocess.run([sys.executable, "analyze_experiments.py", "--logs_dir", "logs", "--out_dir", "results"], check=True)


if __name__ == "__main__":
    main()
