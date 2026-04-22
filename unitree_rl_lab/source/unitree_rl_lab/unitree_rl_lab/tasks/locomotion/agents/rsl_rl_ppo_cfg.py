# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BasePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 50000
    save_interval = 200
    experiment_name = ""  # same as task name
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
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
    policy: ActorCriticTxlCfg = ActorCriticTxlCfg()
    # Transformers prefer smaller learning rates and slightly wider clipping
    # than MLPs; tune once Block C lands and we can afford longer sequences.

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
        self.algorithm.num_mini_batches = 16
        self.algorithm.num_learning_epochs = 5
        self.algorithm.clip_param = 0.2
        # Bump entropy bonus to prevent action noise from collapsing.
        self.algorithm.entropy_coef = 0.02


@configclass
class BaselinePPORunnerCfg(BasePPORunnerCfg):
    """MLP baseline runner — total env-step budget matched to TXL max training.

    TXL budget:  50 000 iters × 4 096 envs × 128 steps/env = 26.2 B steps
    Baseline:   266 667 iters × 4 096 envs ×  24 steps/env = 26.2 B steps
    """

    num_steps_per_env = 24
    max_iterations = 266_667
    save_interval = 1000
    experiment_name = "unitree_go2_velocity_baseline"

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None
        self.algorithm.schedule = "fixed"
        self.algorithm.learning_rate = 1.0e-4
        self.algorithm.num_mini_batches = 16
        self.algorithm.entropy_coef = 0.02
        self.policy.init_noise_std = 0.5
