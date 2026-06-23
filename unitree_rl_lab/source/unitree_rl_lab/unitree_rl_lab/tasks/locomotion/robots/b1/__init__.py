import gymnasium as gym

# ---------------------------------------------------------------------------
# MLP Baseline
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-Baseline",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1BaselineEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1BaselinePlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1BaselinePPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# TXL-CPF (plain in-context adaptation, no CTS)
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-TXL-CPF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1TxlCpfEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1TxlCpfPlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1TxlCpfPPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# CTS+TXL — flat floor, 10 000 iter (Phase 1 + 2)
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-CTS",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1CtsEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1CtsPlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1CtsPPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# CTS+TXL — terrain curriculum, 15 000 iter (second run)
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-CTS-Terrain",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1CtsTerrainEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1CtsTerrainPlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1CtsTerrainPPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# CTS+TXL — terrain V2: stiffness 160 + contact penalty -2.0 (3rd run)
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-CTS-Terrain-V2",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1CtsTerrainV2EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1CtsTerrainV2PlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1CtsTerrainV2PPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# CTS+TXL — terrain V3: LocoFormer paper rewards + CPF terrain curriculum (4th run)
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-CTS-Terrain-V3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1CtsTerrainV3EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1CtsTerrainV3PlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1CtsTerrainV3PPORunnerCfg",
    },
)

# ---------------------------------------------------------------------------
# CTS V4: paper rewards + stiffness-80 + flat terrain (clean restart)
# ---------------------------------------------------------------------------
gym.register(
    id="Unitree-B1-Velocity-CTS-V4",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotB1CtsV4EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotB1CtsV4PlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:B1CtsV4PPORunnerCfg",
    },
)
