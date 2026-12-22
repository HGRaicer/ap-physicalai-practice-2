"""Общий конфиг среды и RSL-RL для PandaPickCube (Практика 2).

Исправлена совместимость с RSL-RL 3.x–6.x:
- obs_normalization=True передаётся явно в actor и critic (EmpiricalNormalization),
  так как в новых версиях rsl-rl-lib верхнеуровневый empirical_normalization игнорируется.
- std_range=[0.05, 1.5] и entropy_coef=0.004 предотвращают взрыв policy std.
"""

from mujoco_playground.config import manipulation_params

ENV_NAME = "PandaPickCube"

# Гиперпараметры сети
ACTOR_HIDDEN_DIMS = [512, 256, 128]
CRITIC_HIDDEN_DIMS = [512, 256, 128]
ACTIVATION = "elu"
INIT_NOISE_STD = 0.5
STD_RANGE = [0.05, 1.5]
LEARNING_RATE = 3e-4
ENTROPY_COEF = 0.004


def build_runner_cfg(obs_size) -> dict:
    """Строит конфиг OnPolicyRunner для RSL-RL 3.x / 6.x."""
    cfg = manipulation_params.rsl_rl_config(ENV_NAME).to_dict()
    cfg.pop("policy", {})
    cfg["algorithm"]["learning_rate"] = LEARNING_RATE
    cfg["algorithm"]["entropy_coef"] = ENTROPY_COEF
    cfg["actor"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": ACTOR_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "obs_normalization": True,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": INIT_NOISE_STD,
            "std_range": STD_RANGE,
        },
    }
    cfg["critic"] = {
        "class_name": "rsl_rl.models.mlp_model.MLPModel",
        "hidden_dims": CRITIC_HIDDEN_DIMS,
        "activation": ACTIVATION,
        "obs_normalization": True,
    }
    if isinstance(obs_size, dict):
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["privileged_state"]}
    else:
        cfg["obs_groups"] = {"actor": ["state"], "critic": ["state"]}
    return cfg
