# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # MLP-optimal rollout length. TxlPPORunnerCfg overrides to 128 (seg_len requirement).
    # Total step budget matched to TXL: 213 334 iters × 12 steps = 20 000 iters × 128 steps.
    num_steps_per_env = 12
    max_iterations = 213_334
    save_interval = 500
    experiment_name = ""  # same as task name
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=0.5,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.02,
        num_learning_epochs=5,
        num_mini_batches=4,   # 512 envs × 12 steps / 4 = 1 536 samples per batch
        learning_rate=1.0e-4,
        schedule="fixed",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ActorCriticTxlCfg(RslRlPpoActorCriticCfg):
    """Policy config for the Transformer-XL actor-critic.

    RslRlPpoActorCriticCfg fields are carried over so the OnPolicyRunner can
    parse the runner dict, but actor_hidden_dims / critic_hidden_dims /
    activation are unused by ActorCriticTXL (kept as harmless defaults for
    schema compatibility).
    """

    class_name: str = "ActorCriticTXL"
    init_noise_std: float = 0.5
    actor_hidden_dims: list[int] = [256]
    critic_hidden_dims: list[int] = [256]
    activation: str = "relu"

    # Transformer-XL specific hyperparameters
    d_model: int = 256
    n_heads: int = 8
    d_ff: int = 1024
    n_layers: int = 4
    # seg_len MUST match num_steps_per_env. During rollout the KV cache
    # accumulates up to seg_len steps of context, but during PPO update
    # _actor_batch/_critic_batch recompute from scratch with only the
    # trajectory in the minibatch (at most num_steps_per_env steps).
    # A mismatch makes the recomputed log-probs diverge from rollout
    # log-probs, biasing the PPO importance ratio and causing either
    # stalled training or catastrophic policy collapse.
    seg_len: int = 128
    dropout: float = 0.0
    # LocoFormer Block C — the multi-trial episode schedule (trial length,
    # num trials) is sampled per-env per-episode on the environment side; see
    # ``locomotion/mdp/trials.py``. The patched PPO reads the env's
    # ``_trial_boundary_this_step`` flag directly, so no algorithm-side
    # trial-step configuration is needed here.


@configclass
class TxlPPORunnerCfg(BasePPORunnerCfg):
    """PPO runner configured to use the Transformer-XL actor-critic."""

    # Must match seg_len — see comment in ActorCriticTxlCfg.
    num_steps_per_env = 128
    max_iterations = 20_000
    save_interval = 200
    policy: ActorCriticTxlCfg = ActorCriticTxlCfg()

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None
        self.algorithm.learning_rate = 1.0e-4
        # Fixed schedule prevents the adaptive-KL LR runaway that destroyed
        # training in the previous run.  With adaptive + desired_kl=0.03:
        #   * when reward is sparse (robot not walking), kl_mean stays well
        #     below desired_kl/2=0.015, so rsl_rl does lr×1.5 each iteration
        #   * after ~27 such iterations LR reaches the 1e-2 ceiling
        #   * a single 1e-2-scale update then wipes the transformer weights
        # The evidence is in the reward curve: steady improvement until
        # ~iteration 7500, then a sudden jump to −150 and divergence to
        # −400 000 — exactly what happens when LR hits 1e-2.
        # With fixed LR=1e-4 the update size stays bounded throughout.
        self.algorithm.schedule = "fixed"
        self.algorithm.desired_kl = 0.01  # unused with fixed schedule; kept for logging
        self.algorithm.num_mini_batches = 16  # 512 envs × 128 steps / 16 = 4 096 per batch
        self.algorithm.num_learning_epochs = 5
        self.algorithm.clip_param = 0.2
        self.algorithm.entropy_coef = 0.02


@configclass
class TxlHardPPORunnerCfg(TxlPPORunnerCfg):
    """PPO runner for the TXL-Hard extended training variant.

    Inherits all TXL hyperparameters from TxlPPORunnerCfg.  Differences from
    TxlPPORunnerCfg:
    * ``experiment_name`` so checkpoints land in their own directory.
    * ``num_mini_batches`` raised from 16 to 32 to halve the per-minibatch GPU
      activation footprint.  Rough-terrain training has higher Isaac Sim
      memory cost, so the same per-iter budget must fit in less GPU memory.
    The training-environment changes (wider DR, rough terrain, longer Phase-2
    trials) are applied by RobotTxlHardEnvCfg in velocity_env_cfg.py.
    """

    experiment_name = "unitree_go2_velocity_txl_hard"

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.num_mini_batches = 32  # halve per-minibatch activations


@configclass
class BaselinePPORunnerCfg(BasePPORunnerCfg):
    """MLP baseline — same step budget as TXL: 20 000 iters × 128 steps/env."""

    num_steps_per_env = 128
    max_iterations = 20_000
    save_interval = 200
    experiment_name = "unitree_go2_velocity_baseline"


@configclass
class TxlCpfPPORunnerCfg(TxlPPORunnerCfg):
    """TXL with continue-past-fall training (bad_orientation / base_contact
    treated as trial-level failures, not episode terminations).

    Inherits all TXL hyperparameters; only ``experiment_name`` changes so the
    new checkpoint stream lives in its own directory.  Training schedule
    (Phase 1 → Phase 2 at iter 10 000) is unchanged.
    """

    experiment_name = "unitree_go2_velocity_txl_cpf"
