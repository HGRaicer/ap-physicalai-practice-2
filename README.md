# Практика 2 — настройка обучения PandaPickCube

Репозиторий к Практике 2 курса «Физический ИИ» (модуль «Архитектура решений»).

## Результаты экспериментов

Все 5 запусков выполнены на общей базе: `obs_normalization=True`, `entropy_coef=0.004`, `std_range=[0.05, 1.5]`, `lr=3e-4`, `init_std=0.5`, `seed=31`, `max_iters=450`. Оценка `SR` и `eval_rew` — на дефолтной среде `PandaPickCube` (10 эпизодов, порог `0.05 м`).

| Эксперимент | Изменения в коде | Команда | `mean_reward` (TB) | `eval_rew` | Захваты | SR (k/10) | `Δ mean_reward` | `Δ SR` | Время (мин) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | `—` | `python3 train.py --exp_name baseline` | 1235.03 | 1366.50 | 10/10 | 8/10 | — | — | 39.3 |
| `num_envs_2048` | `—` | `python3 train.py --num_envs 2048 --exp_name num_envs_2048` | 932.13 | 925.40 | 10/10 | 5/10 | -302.90 (-24.5%) | -3/10 | 20.1 |
| `box_target_strong` | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong` | 725.15 | 515.23 | 0/10 | 0/10 | -509.88 (-41.3%) | -8/10 | 38.1 |
| `qpos_strong` | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong` | 4553.92 | 107.06 | 0/10 | 0/10 | +3318.89 (+268.7%) | -8/10 | 28.7 |
| `no_floor_collision_strong` | `env_cfg.reward_config.scales.no_floor_collision = 2.5` | `python3 train.py --exp_name no_floor_collision_strong` | 1028.55 | 734.42 | 0/10 | 0/10 | -206.48 (-16.7%) | -8/10 | 33.0 |

![Кривые обучения](results/learning_curves.png)
![Компоненты награды](results/reward_components.png)
![Сравнение mean_reward и SR](results/sr_vs_reward.png)

## Что где лежит

- `PRACTICE_2_REPORT.md` — полный отчёт (таблица параметров из Урока 2, сводка, сравнение, гипотеза и разбор Урока 7).
- `find-the-parameters.xlsx` — таблица параметров и сводка экспериментов в Excel (по шаблону из Урока 2).
- `results/` — графики PNG, `summary_table.md`, `experiments_summary.csv`, `experiments_summary.json` (в `results/preliminary/` лежат ранние прогоны без `obs_normalization=True`).
- `config.py` — добавлена явная передача `obs_normalization=True` в `actor` и `critic` для совместимости с `rsl-rl-lib 6.x`, а также `std_range=[0.05, 1.5]` и `entropy_coef=0.004`.
- `train.py` — добавлены флаги `--gripper_box`, `--box_target`, `--no_floor_collision`, `--robot_target_qpos`, `--learning_rate`, `--init_noise_std`, вывод параметров и сохранение `train_meta.json`.
- `inference.py` — добавлены `--headless` и `--save_json` для подсчёта и сохранения SR по эпизодам.
- `run_all_practice2.py` — скрипт последовательного запуска всех 5 экспериментов.
- `analyze_experiments.py` — сборка таблиц и графиков из логов TensorBoard и `eval.json`.
- `practice_2_colab.ipynb` — ноутбук для воспроизведения в Google Colab.

## Как воспроизвести

```bash
# В Docker (GPU):
./scripts/run_container.sh
python3 run_all_practice2.py --base_num_envs 4096 --max_iters 450 --seed 31

# Пересобрать таблицы и графики:
python3 analyze_experiments.py --logs_dir logs --out_dir results --baseline baseline
```
