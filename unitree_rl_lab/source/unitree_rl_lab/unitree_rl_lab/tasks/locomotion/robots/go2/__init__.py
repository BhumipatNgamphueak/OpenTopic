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

# ── OOD-2x DR + rough field 0-5 cm — combined OOD eval ──────────────────────
gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-2x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD2xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD2xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point": "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-OOD-2x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEval2xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotOODEval2xRoughFieldEnvCfg",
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

# PG-TXL: CPF + privileged critic (CTS × TXL fusion).
# Critic sees a 16-D privileged DR vector via a teacher encoder (z_t into the
# value head — the privileged signal reaches the actor only through better
# advantages). A detached aux PROBE head regresses z_t from the actor's hidden
# state (L_rec) as a diagnostic; it does NOT backprop into the actor. Deployed
# actor is byte-for-byte plain TXL. See docs/PG_TXL_design.md.
gym.register(
    id="Unitree-Go2-Velocity-PG-TXL",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlPlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlPPORunnerCfg",
    },
)

# CPF-Random: continue-past-fall semantics + random tau sampling (combining
# RobotTxlRandomEnvCfg + RobotTxlCpfEnvCfg).  Short 7200-iter training for
# the schedule-distribution ablation.
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-Random",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfRandomEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfRandomPlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfRandomPPORunnerCfg",
    },
)

# CPF-P1: continue-past-fall semantics + Phase-1-only schedule frozen
# throughout (τ=5, U=45 for all 7200 iters).  Mirrors the existing TXL-P1
# ablation but with CPF failure handling.
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-P1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfP1EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfP1PlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfP1PPORunnerCfg",
    },
)

# CPF-N3 / CPF-N10: continue-past-fall semantics + fixed trial count per
# episode (3 or 10 trials, τ=15 s, no random u). Tests how trial-count
# affects in-context adaptation vs the random-schedule baseline.
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3PlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10EnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10PlayEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

# ── Baseline OOD-3x / OOD-4x (flat and rough) ────────────────────────────────
gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-3x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotBaselineOOD3xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD3xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-4x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotBaselineOOD4xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD4xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-3x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotBaselineOOD3xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD3xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-Baseline-OOD-4x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotBaselineOOD4xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotBaselineOOD4xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:BaselinePPORunnerCfg",
    },
)

# ── TXL-CPF / N3 / N10 — DR×1 rough field ───────────────────────────────────
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3RoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3RoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10RoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10RoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

# ── TXL-CPF OOD-2x / 3x / 4x (flat and rough) ───────────────────────────────
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD2xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-OOD-3x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD3xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD3xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-OOD-4x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD4xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD4xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-OOD-2x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD2xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD2xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-OOD-3x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD3xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD3xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-OOD-4x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD4xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfOOD4xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfPPORunnerCfg",
    },
)

# ── TXL-CPF-N3 OOD-2x / 3x / 4x (flat and rough) ────────────────────────────
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD2xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-OOD-3x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD3xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD3xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-OOD-4x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD4xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD4xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-OOD-2x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD2xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD2xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-OOD-3x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD3xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD3xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N3-OOD-4x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD4xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN3OOD4xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN3PPORunnerCfg",
    },
)

# ── TXL-CPF-N10 OOD-2x / 3x / 4x (flat and rough) ───────────────────────────
gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD2xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-OOD-3x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD3xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD3xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-OOD-4x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD4xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD4xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-OOD-2x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD2xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD2xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-OOD-3x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD3xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD3xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-TXL-CPF-N10-OOD-4x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD4xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotTxlCpfN10OOD4xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:TxlCpfN10PPORunnerCfg",
    },
)

# ── PG-TXL OOD-2x / 3x / 4x (flat and rough) ─────────────────────────────────
# Envs inherit RobotPgTxlEnvCfg (critic 66) so PG-TXL checkpoints load through
# eval_ood.py's strict OnPolicyRunner.load without key/shape mismatches.
gym.register(
    id="Unitree-Go2-Velocity-PG-TXL-OOD-2x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlOOD2xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlOOD2xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlEvalPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-PG-TXL-OOD-3x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlOOD3xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlOOD3xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlEvalPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-PG-TXL-OOD-4x",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlOOD4xEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlOOD4xEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlEvalPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-PG-TXL-OOD-2x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlOOD2xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlOOD2xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlEvalPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-PG-TXL-OOD-3x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlOOD3xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlOOD3xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlEvalPPORunnerCfg",
    },
)

gym.register(
    id="Unitree-Go2-Velocity-PG-TXL-OOD-4x-RoughField",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":      f"{__name__}.velocity_env_cfg:RobotPgTxlOOD4xRoughFieldEnvCfg",
        "play_env_cfg_entry_point": f"{__name__}.velocity_env_cfg:RobotPgTxlOOD4xRoughFieldEnvCfg",
        "rsl_rl_cfg_entry_point":   "unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg:PgTxlEvalPPORunnerCfg",
    },
)
