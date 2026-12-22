| Эксперимент | Изменения в коде | Команда запуска | mean_reward | SR (k/10) | Δ mean_reward | Δ SR | Время (мин) | Поведение |
|---|---|---|---:|---:|---:|---:|---:|---|
| `baseline` | `—` | `python3 train.py --exp_name baseline` | 1235.03 | 8/10 | — | — | 39.3 | В большинстве эпизодов захватывает (10/10) и доставляет куб к цели (8/10, ср. ошибка 0.027 м). |
| `num_envs_2048` | `—` | `python3 train.py --num_envs 2048 --exp_name num_envs_2048` | 932.13 | 5/10 | -302.90 (-24.5%) | -3/10 | 20.1 | Частичный успех: захватов 10/10, доставок 5/10 (ср. ошибка 0.061 м). |
| `box_target_strong` | `env_cfg.reward_config.scales.box_target = 40.0` | `python3 train.py --exp_name box_target_strong` | 725.15 | 0/10 | -509.88 (-41.3%) | -8/10 | 38.1 | Не захватывает и не доставляет куб (0/10), ср. расст. до цели 0.358 м. |
| `qpos_strong` | `env_cfg.reward_config.scales.robot_target_qpos = 30.0` | `python3 train.py --exp_name qpos_strong` | 4553.92 | 0/10 | +3318.89 (+268.7%) | -8/10 | 28.7 | Не захватывает и не доставляет куб (0/10), ср. расст. до цели 0.368 м. |
| `no_floor_collision_strong` | `env_cfg.reward_config.scales.no_floor_collision = 2.5` | `python3 train.py --exp_name no_floor_collision_strong` | 1028.55 | 0/10 | -206.48 (-16.7%) | -8/10 | 33.0 | Не захватывает и не доставляет куб (0/10), ср. расст. до цели 0.326 м. |
