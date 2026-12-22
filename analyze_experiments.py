"""Анализ экспериментов Практики 2: чтение TensorBoard + eval.json,
генерация сводной таблицы и графиков сравнения.

Пример запуска:
    python3 analyze_experiments.py --logs_dir logs --out_dir results
    python3 analyze_experiments.py --logs_dir /path/to/logs --out_dir results/preliminary --runs my_first_run PandaPickCube_20261127_172345 --baseline my_first_run
"""

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


DEFAULT_ORDER = [
    "baseline",
    "num_envs_2048",
    "max_iters_500",
    "box_target_strong",
    "qpos_strong",
    "no_floor_collision_strong",
]

EXPERIMENT_LABELS = {
    "baseline": ("—", "python3 train.py --exp_name baseline"),
    "num_envs_2048": ("—", "python3 train.py --num_envs 2048 --exp_name num_envs_2048"),
    "max_iters_500": ("—", "python3 train.py --max_iters 500 --exp_name max_iters_500"),
    "box_target_strong": (
        "env_cfg.reward_config.scales.box_target = 40.0",
        "python3 train.py --exp_name box_target_strong",
    ),
    "qpos_strong": (
        "env_cfg.reward_config.scales.robot_target_qpos = 30.0",
        "python3 train.py --exp_name qpos_strong",
    ),
    "no_floor_collision_strong": (
        "env_cfg.reward_config.scales.no_floor_collision = 2.5",
        "python3 train.py --exp_name no_floor_collision_strong",
    ),
}


def load_tb_scalars(run_dir: Path) -> Dict[str, List[tuple]]:
    ea = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    ea.Reload()
    out = {}
    for tag in ea.Tags().get("scalars", []):
        # При перезапуске в той же папке берём последнее событие для каждого шага
        by_step = {}
        for e in ea.Scalars(tag):
            prev = by_step.get(e.step)
            if prev is None or e.wall_time >= prev[2]:
                by_step[e.step] = (e.step, e.value, e.wall_time)
        out[tag] = [by_step[s] for s in sorted(by_step)]
    return out


def smooth(values: np.ndarray, window: int = 15) -> np.ndarray:
    if len(values) < window or window <= 1:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window - 1, 0), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def describe_behavior(eval_data: Optional[dict]) -> str:
    if not eval_data:
        return "Заполнить после просмотра инференса"
    sr = eval_data.get("successes", 0)
    grasps = eval_data.get("grasps", 0)
    n = eval_data.get("episodes_count", 10)
    mean_err = eval_data.get("mean_final_pos_err", None)
    if sr == 0 and grasps == 0:
        if mean_err is not None and mean_err < 0.25:
            return f"Не захватывает куб (0/{n}), среднее расстояние до цели {mean_err:.3f} м."
        return f"Не захватывает и не доставляет куб (0/{n}), ср. расст. до цели {mean_err:.3f} м." if mean_err else f"Не решает задачу (0/{n})."
    if sr == n:
        return f"Уверенно захватывает ({grasps}/{n}) и точно доставляет куб к цели ({sr}/{n}, ср. ошибка {mean_err:.3f} м)."
    if sr >= max(1, int(0.7 * n)):
        return f"В большинстве эпизодов захватывает ({grasps}/{n}) и доставляет куб к цели ({sr}/{n}, ср. ошибка {mean_err:.3f} м)."
    return f"Частичный успех: захватов {grasps}/{n}, доставок {sr}/{n} (ср. ошибка {mean_err:.3f} м)."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", type=str, default="logs")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--runs", nargs="*", default=None)
    parser.add_argument("--baseline", type=str, default="baseline")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.runs:
        run_names = args.runs
    else:
        available = [p.name for p in logs_dir.iterdir() if p.is_dir() and any(p.glob("events.out.tfevents.*"))]
        ordered = [r for r in DEFAULT_ORDER if r in available]
        extras = sorted(r for r in available if r not in ordered)
        run_names = ordered + extras

    if not run_names:
        raise SystemExit(f"В {logs_dir} не найдено ни одной папки с TensorBoard логами.")

    records = []
    tb_cache = {}
    for name in run_names:
        run_dir = logs_dir / name
        scalars = load_tb_scalars(run_dir)
        tb_cache[name] = scalars

        rew_evs = scalars.get("Training/mean_reward", [])
        final_rew = rew_evs[-1][1] if rew_evs else None
        last_step = rew_evs[-1][0] if rew_evs else None
        tb_dur_min = (rew_evs[-1][2] - rew_evs[0][2]) / 60.0 if len(rew_evs) >= 2 else None

        meta_path = run_dir / "train_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            dur_min = meta.get("elapsed_minutes", tb_dur_min)
        else:
            meta = {}
            dur_min = tb_dur_min

        cfg_path = run_dir / "config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}

        eval_path = run_dir / "eval.json"
        eval_data = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else None

        code_change, cmd = EXPERIMENT_LABELS.get(name, ("см. config.json", f"python3 train.py --exp_name {name}"))
        records.append({
            "experiment": name,
            "code_change": code_change,
            "command": cmd,
            "last_step": last_step,
            "mean_reward": round(final_rew, 2) if final_rew is not None else None,
            "sr": eval_data["success_rate_str"] if eval_data else None,
            "sr_num": eval_data["successes"] if eval_data else None,
            "sr_total": eval_data["episodes_count"] if eval_data else 10,
            "grasps": f"{eval_data['grasps']}/{eval_data['episodes_count']}" if eval_data else None,
            "eval_mean_reward": eval_data["mean_reward"] if eval_data else None,
            "mean_pos_err_m": eval_data["mean_final_pos_err"] if eval_data else None,
            "train_time_min": round(dur_min, 1) if dur_min is not None else None,
            "learning_rate": cfg.get("algorithm", {}).get("learning_rate"),
            "init_std": cfg.get("actor", {}).get("distribution_cfg", {}).get("init_std"),
            "seed": cfg.get("seed"),
            "behavior": describe_behavior(eval_data),
        })

    base_rec = next((r for r in records if r["experiment"] == args.baseline), records[0])
    for r in records:
        if r["experiment"] == base_rec["experiment"]:
            r["delta_mean_reward"] = "—"
            r["delta_sr"] = "—"
        else:
            if r["mean_reward"] is not None and base_rec["mean_reward"] not in (None, 0):
                diff = r["mean_reward"] - base_rec["mean_reward"]
                pct = diff / abs(base_rec["mean_reward"]) * 100.0
                r["delta_mean_reward"] = f"{diff:+.2f} ({pct:+.1f}%)"
            else:
                r["delta_mean_reward"] = "—"
            if r["sr_num"] is not None and base_rec["sr_num"] is not None:
                dsr = r["sr_num"] - base_rec["sr_num"]
                r["delta_sr"] = f"{dsr:+d}/{r['sr_total']}"
            else:
                r["delta_sr"] = "—"

    # Сохраняем JSON и CSV
    (out_dir / "experiments_summary.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    fieldnames = [
        "experiment", "code_change", "command", "mean_reward", "sr", "grasps",
        "delta_mean_reward", "delta_sr", "train_time_min", "mean_pos_err_m",
        "learning_rate", "init_std", "seed", "behavior",
    ]
    with open(out_dir / "experiments_summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    # Markdown-таблица
    md_lines = [
        "| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | Δ mean_reward | Δ SR | Время (мин) | Поведение |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in records:
        md_lines.append(
            f"| `{r['experiment']}` | `{r['code_change']}` | `{r['command']}` | "
            f"{r['mean_reward'] if r['mean_reward'] is not None else '—'} | "
            f"{r['sr'] or '—'} | {r['delta_mean_reward']} | {r['delta_sr']} | "
            f"{r['train_time_min'] if r['train_time_min'] is not None else '—'} | {r['behavior']} |"
        )
    (out_dir / "summary_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # --- График 1: кривые обучения Training/mean_reward ---
    plt.figure(figsize=(10.5, 5.8), dpi=150)
    for name in run_names:
        evs = tb_cache[name].get("Training/mean_reward", [])
        if not evs:
            continue
        steps = np.array([e[0] for e in evs])
        vals = np.array([e[1] for e in evs])
        line, = plt.plot(steps, smooth(vals, 15), linewidth=2.0, label=name)
        plt.plot(steps, vals, alpha=0.18, linewidth=0.8, color=line.get_color())
    plt.title("Кривые обучения: Training/mean_reward", fontsize=13, fontweight="bold")
    plt.xlabel("Итерация PPO")
    plt.ylabel("mean_reward")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "learning_curves.png")
    plt.close()

    # --- График 2: компоненты награды ---
    comp_tags = [
        ("Episode/gripper_box", "gripper_box (подход к кубу)"),
        ("Episode/box_target", "box_target (перенос к цели)"),
        ("Episode/no_floor_collision", "no_floor_collision (без касания пола)"),
        ("Episode/robot_target_qpos", "robot_target_qpos (близость к старт. позе)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), dpi=150)
    for ax, (tag, title) in zip(axes.flat, comp_tags):
        for name in run_names:
            evs = tb_cache[name].get(tag, [])
            if not evs:
                continue
            steps = np.array([e[0] for e in evs])
            vals = np.array([e[1] for e in evs])
            ax.plot(steps, smooth(vals, 15), linewidth=1.8, label=name)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Итерация")
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(fontsize=8)
    fig.suptitle("Динамика компонент награды (Episode/*)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "reward_components.png")
    plt.close(fig)

    # --- График 3: mean_reward vs SR (расхождение метрик) ---
    if any(r["sr_num"] is not None for r in records):
        fig, ax1 = plt.subplots(figsize=(10, 5.2), dpi=150)
        x = np.arange(len(records))
        w = 0.36
        rews = [r["mean_reward"] or 0.0 for r in records]
        srs = [(r["sr_num"] / r["sr_total"] * 100.0) if r["sr_num"] is not None else 0.0 for r in records]
        ax1.bar(x - w / 2, rews, width=w, color="#2563eb", label="mean_reward (оптимизация PPO)")
        ax1.set_ylabel("Финальный mean_reward", color="#2563eb", fontweight="bold")
        ax1.tick_params(axis="y", labelcolor="#2563eb")
        ax1.set_xticks(x)
        ax1.set_xticklabels([r["experiment"] for r in records], rotation=18, ha="right")

        ax2 = ax1.twinx()
        ax2.bar(x + w / 2, srs, width=w, color="#16a34a", label="Success Rate, % (реальная задача)")
        ax2.set_ylabel("Success Rate (%)", color="#16a34a", fontweight="bold")
        ax2.set_ylim(0, 115)
        ax2.tick_params(axis="y", labelcolor="#16a34a")
        for xi, r, sr_pct in zip(x, records, srs):
            if r["sr"] is not None:
                ax2.text(xi + w / 2, sr_pct + 2.5, r["sr"], ha="center", va="bottom", fontsize=9, color="#166534", fontweight="bold")

        fig.suptitle("Сравнение оптимизационной (mean_reward) и целевой (SR) метрик", fontsize=12.5, fontweight="bold")
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left")
        fig.tight_layout()
        fig.savefig(out_dir / "sr_vs_reward.png")
        plt.close(fig)

    print(f"Готово! Результаты сохранены в {out_dir}")
    print("\n" + "\n".join(md_lines))


if __name__ == "__main__":
    main()
