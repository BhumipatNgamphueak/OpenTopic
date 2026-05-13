import gymnasium as gym

# MLP baseline task (kept for reference / A-B comparisons).
gym.register(
    id="Unitree-Go2-Velocity",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BasePPORunnerCfg",
    },
)

# Transformer-XL policy task (LocoFormer Block A).
gym.register(
    id="Unitree-Go2-Velocity-TXL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# MLP baseline: same DR as TXL, standard single-trial episodes, matched env-step budget.
gym.register(
    id="Unitree-Go2-Velocity-Baseline",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselinePlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

# OOD evaluation for MLP baseline: doubled DR, no trial structure.
gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOODEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOODEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

# 2x OOD evaluation for MLP baseline.
gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD2xEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

# 2x OOD evaluation for TXL (multi-trial, in-context adaptation test).
gym.register(
    id="Unitree-Go2-Velocity-TXL-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEval2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEval2xEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# Config 4: TXL with fully random trial length and episode length (no 2-phase curriculum).
gym.register(
    id="Unitree-Go2-Velocity-TXL-Random",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# OOD evaluation task: doubles every DR range to test out-of-distribution robustness.
gym.register(
    id="Unitree-Go2-Velocity-TXL-OOD",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEvalEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEvalEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# 2× OOD for TXL-Random (random trial schedule).
gym.register(
    id="Unitree-Go2-Velocity-TXL-Random-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomOOD2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomOOD2xEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# ExtCap20 variants: 2× OOD with ext_force capped at training range ±20 N.
gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-2x-ExtCap20",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD2xExtCap20EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD2xExtCap20EnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-OOD-2x-ExtCap20",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEval2xExtCap20EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEval2xExtCap20EnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-Random-OOD-2x-ExtCap20",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomOOD2xExtCap20EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomOOD2xExtCap20EnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# ── Rough-field eval — 2-5 cm bumps, training-distribution DR ────────────────
gym.register(
    id="Unitree-Go2-Velocity-Baseline-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-Random-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlRandomRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlPPORunnerCfg",
    },
)

# Extended training: TXL with 2×-equivalent DR + rough terrain + Phase-2 long
# trials.  This is the additional ablation referenced in the report's
# extra-experiment appendix.
gym.register(
    id="Unitree-Go2-Velocity-TXL-Hard",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlHardEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlHardPlayEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlHardPPORunnerCfg",
    },
)

# CPF (Continue Past Fall): TXL trained with bad_orientation / base_contact
# treated as trial-level failures, not episode terminations.  Policy learns to
# use failure-conditioned KV cache for in-context recovery.  Matches the
# eval-time --continue_past_fall mode for true train/eval consistency.
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfPlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)
