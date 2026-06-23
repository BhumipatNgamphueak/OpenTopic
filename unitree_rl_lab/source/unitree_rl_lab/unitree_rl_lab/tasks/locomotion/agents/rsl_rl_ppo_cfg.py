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
    # PG-TXL (privileged-grounded distillation) — ignored by plain ActorCriticTXL
    # (absorbed by **kwargs) until the teacher-encoder/aux-head surgery lands.
    # latent_dim = teacher latent z_t size; priv_dim = privileged DR vector size
    # (16-D internal block, see mdp/dr.py PRIVILEGED_DIM and docs/PG_TXL_design.md).
    latent_dim: int = 16
    priv_dim: int = 16
    # L_rec distillation schedule (only active when the env supplies a wider
    # critic obs, i.e. PG-TXL; ignored by plain TXL where use_privileged=False).
    # NOTE: 0.1, NOT CTS's 5.0 — in CTS L_rec trained a *decoupled* student
    # encoder, but here it backprops into the ACTOR backbone, so a large weight
    # makes the actor reconstruct dynamics instead of walking (reward collapsed
    # at lambda=5.0). Keep it a gentle auxiliary that grounds without dominating.
    pg_lambda_rec: float = 0.1
    pg_rec_warmup: int = 1000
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

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None
        # Match TXL minibatch size: 512 envs × 128 steps / 16 = 4 096 per batch.
        # BasePPORunnerCfg inherits num_mini_batches=4 from the old 12-step base;
        # that was correct for 512×12/4=1536 but wrong for the 128-step baseline.
        self.algorithm.num_mini_batches = 16


@configclass
class TxlCpfPPORunnerCfg(TxlPPORunnerCfg):
    """TXL with continue-past-fall training (bad_orientation / base_contact
    treated as trial-level failures, not episode terminations).

    Training: 7200 total iters, split 50/50 across Phase 1 + Phase 2 (3600
    each).  Phase-2 transition wired via ``phase2_start_steps`` override in
    ``RobotTxlCpfEnvCfg.__post_init__`` (3600 iters × 128 steps/iter = 460 800
    env steps).
    """

    experiment_name = "unitree_go2_velocity_txl_cpf"
    max_iterations = 7200


@configclass
class PgTxlPPORunnerCfg(TxlCpfPPORunnerCfg):
    """PG-TXL — CPF schedule + privileged-grounded distillation.

    Reuses the full TXL-CPF training recipe (7200 iters, 50/50 Phase 1/2,
    fixed LR). The auxiliary distillation loss L_rec is applied by the PPOAux
    algorithm (wired in Phase 2); the hyperparameters below are read by that
    algorithm. See docs/PG_TXL_design.md.
    """

    # L_rec schedule lives on the policy cfg (ActorCriticTxlCfg.pg_lambda_rec /
    # pg_rec_warmup) so it reaches the policy constructor; ported from CTS
    # (lambda_rec=5, warmup=1000).
    # pretrain_actor_ckpt: warm-start the actor/critic from a plain TXL-CPF
    # checkpoint (strict=False; new modules keep random init). Set to "" to
    # disable (train from scratch). Path must be absolute or relative to the
    # repo root. See algorithms/runner_patches.py.
    pretrain_actor_ckpt: str = ""  # from scratch — obs dim changed (53-D actor, 69-D critic)
    experiment_name = "unitree_go2_velocity_pg_txl_v2"
    max_iterations = 30000

    def __post_init__(self):
        super().__post_init__()
        # 512 envs × 128 steps / 16 mini-batches = 4096 samples per minibatch.
        self.algorithm.num_mini_batches = 16


@configclass
class PgTxlEvalPPORunnerCfg(PgTxlPPORunnerCfg):
    """PG-TXL eval/play runner — no warm-start.

    Used by the PG-TXL OOD eval tasks: eval_ood.py builds the runner (which
    would otherwise warm-start from the TXL-CPF checkpoint before the real
    ``runner.load`` overwrites it) and the pre-trained file may not exist on
    the eval machine. Everything else (policy dims, seg_len) stays identical
    so PG-TXL checkpoints load strict.
    """

    pretrain_actor_ckpt: str = ""


@configclass
class TxlCpfRandomPPORunnerCfg(TxlCpfPPORunnerCfg):
    """TXL-CPF-Random — same as TXL-CPF but with random tau sampling per
    episode (inherited from RobotTxlRandomEnvCfg → RobotTxlCpfRandomEnvCfg).

    Capped at 7200 iters for a short comparison run.  Save_interval kept at
    200 so we get ~36 checkpoints to choose from.
    """

    experiment_name = "unitree_go2_velocity_txl_cpf_random"
    max_iterations = 7200


@configclass
class TxlCpfP1PPORunnerCfg(TxlCpfPPORunnerCfg):
    """TXL-CPF-P1 — continue-past-fall + Phase-1 schedule frozen throughout
    (τ=5, U=45 for all 7200 iters, no Phase-2 transition).

    Mirrors the TXL-P1 ablation but with CPF failure semantics.
    """

    experiment_name = "unitree_go2_velocity_txl_cpf_p1"
    max_iterations = 7200


@configclass
class TxlCpfN3PPORunnerCfg(TxlCpfPPORunnerCfg):
    """TXL-CPF-N3 — fixed 3 trials per episode (τ=15 s, 45 s episodes)."""

    experiment_name = "unitree_go2_velocity_txl_cpf_n3"
    max_iterations = 7200


@configclass
class TxlCpfN10PPORunnerCfg(TxlCpfPPORunnerCfg):
    """TXL-CPF-N10 — fixed 10 trials per episode (τ=15 s, 150 s episodes)."""

    experiment_name = "unitree_go2_velocity_txl_cpf_n10"
    max_iterations = 7200


# ===========================================================================
# Unitree B1 runner configs
# ===========================================================================

@configclass
class B1BaselinePPORunnerCfg(BasePPORunnerCfg):
    """B1 MLP baseline — matched step budget to B1 TXL (10 000 × 128 steps)."""

    num_steps_per_env = 128
    max_iterations = 10_000
    save_interval = 200
    experiment_name = "unitree_b1_velocity_baseline"

    def __post_init__(self):
        super().__post_init__() if hasattr(super(), "__post_init__") else None
        self.algorithm.num_mini_batches = 16  # 512 × 128 / 16 = 4 096 per batch


@configclass
class B1TxlCpfPPORunnerCfg(TxlCpfPPORunnerCfg):
    """B1 TXL-CPF — plain in-context adaptation, flat floor, 10 000 iter."""

    experiment_name = "unitree_b1_velocity_txl_cpf"
    max_iterations = 10_000


@configclass
class B1CtsPPORunnerCfg(TxlCpfPPORunnerCfg):
    """B1 CTS+TXL (flat floor, 2-phase, 10 000 iter).

    Privileged critic (16-D DR) feeds the teacher encoder; aux head is
    distilled to z_t via L_rec with actor detached (no backbone corruption).
    Warm-started from a pre-trained B1 TXL-CPF flat checkpoint once available;
    set pretrain_actor_ckpt="" for from-scratch training.

    Algorithm: same as TXL-CPF (fixed LR 1e-4, 16 mini-batches, 5 epochs).
    Policy: ActorCriticTXL with use_privileged=True (auto-detected from
    num_critic_obs=66 > num_actor_obs=50).
    """

    experiment_name = "unitree_b1_velocity_cts"
    max_iterations = 10_000
    pretrain_actor_ckpt: str = ""  # fill in after B1 TXL-CPF converges

    def __post_init__(self):
        super().__post_init__()
        # pg_lambda_rec / pg_rec_warmup live on ActorCriticTxlCfg (already set to
        # 0.1 / 1000 in the shared ActorCriticTxlCfg — no override needed).
        pass


@configclass
class B1CtsTerrainPPORunnerCfg(B1CtsPPORunnerCfg):
    """B1 CTS+TXL terrain curriculum — 15 000 iter (second run).

    Warm-started from the best B1 CTS flat checkpoint (model_9999 from 10k flat run).
    """

    experiment_name = "unitree_b1_velocity_cts_terrain"
    max_iterations = 15_000
    pretrain_actor_ckpt: str = (
        "logs/rsl_rl/unitree_b1_velocity_cts/2026-06-07_10-02-29/model_9999.pt"
    )


@configclass
class B1CtsTerrainV2PPORunnerCfg(B1CtsTerrainPPORunnerCfg):
    """B1 CTS+TXL terrain V2 — 3rd run with stiffer PD + stronger contact penalty.

    Warm-started from V1 terrain checkpoint (model_14999).
    """

    experiment_name = "unitree_b1_velocity_cts_terrain_v2"
    max_iterations = 15_000
    pretrain_actor_ckpt: str = (
        "logs/rsl_rl/unitree_b1_velocity_cts_terrain/2026-06-08_13-13-36/model_14999.pt"
    )


@configclass
class B1CtsTerrainV3PPORunnerCfg(B1CtsTerrainPPORunnerCfg):
    """B1 CTS+TXL terrain V3 — 4th run with LocoFormer paper reward terms.

    Key fixes vs V2:
      * Rewards match LocoFormer/RSL paper: feet_air_time=1.0, orientation=-1.0,
        torques=-1e-5, action_rate=-0.01 (V2 values were 10-20× too harsh)
      * CPF-aware terrain curriculum (terrain_levels_vel_trial)
      * Warm-start from flat CTS model_9999.pt (before shuffle bias set in)
    """

    experiment_name = "unitree_b1_velocity_cts_terrain_v3"
    max_iterations = 15_000
    pretrain_actor_ckpt: str = (
        "logs/rsl_rl/unitree_b1_velocity_cts/2026-06-07_10-02-29/model_9999.pt"
    )


@configclass
class B1CtsV4PPORunnerCfg(B1CtsPPORunnerCfg):
    """B1 CTS V4 — paper rewards + stiffness-80 flat terrain (clean restart).

    Fixes vs V3:
      * Flat terrain (no curriculum confusion)
      * base_height weight -1.0 (not -5.0)
      * Warm-start from flat CTS model_9999.pt (stiffness=80 matches)
    """

    experiment_name = "unitree_b1_velocity_cts_v4"
    max_iterations = 15_000
    pretrain_actor_ckpt: str = (
        "logs/rsl_rl/unitree_b1_velocity_cts/2026-06-07_10-02-29/model_9999.pt"
    )

    def __post_init__(self):
        super().__post_init__()
        # V3/V4 diverged via entropy-driven log_std runaway (std 0.7 -> 1e6+,
        # reward collapse by iter ~600): the softened paper rewards leave the
        # surrogate too weak to counter entropy_coef=0.02 on log_std. Besides
        # the LOG_STD_MAX clamp in ActorCriticTXL, drop the entropy bonus so
        # std doesn't just pin at the clamp ceiling (healthy flat-CTS runs
        # converged to std ~0.7).
        self.algorithm.entropy_coef = 0.005
