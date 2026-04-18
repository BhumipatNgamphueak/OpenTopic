"""Mixed-precision (AMP) and ZeRO-style optimizer for the Transformer-XL policy.

LocoFormer notes (Section 4.1):
  "Since we use a Transformer backbone, techniques from LLM literature can be
   directly used to reduce compute requirement further, such as mixed precision,
   ZeRO memory optimization."

This module monkey-patches two rsl_rl entry points to add:

1. **Mixed precision (BF16/FP16)** — wraps ``PPO.update()`` with
   ``torch.cuda.amp.autocast`` so the transformer forward/backward runs in
   half precision while the optimizer step stays in FP32. A ``GradScaler``
   is used only for FP16; BF16 does not need one.

2. **ZeRO-style optimizer memory reduction** — replaces the stock ``Adam``
   with ``ZeroRedundancyOptimizer(Adam)`` when running multi-GPU, or with
   ``torch.optim.AdamW`` with ``fused=True`` on single-GPU for a lighter
   memory footprint via kernel fusion (PyTorch ≥ 2.0).

Both patches are no-ops on CPU or when CUDA is unavailable.

Monkey-patches:
  * ``PPO.__init__``  — swap optimizer
  * ``PPO.update``    — wrap with autocast + GradScaler
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.optim as optim

from rsl_rl.algorithms.ppo import PPO

# ── Detect hardware capabilities ──────────────────────────────────────────
_CUDA_AVAILABLE = torch.cuda.is_available()
_BF16_SUPPORTED = _CUDA_AVAILABLE and torch.cuda.is_bf16_supported()
# Prefer BF16 (no scaler needed, wider dynamic range) over FP16.
AMP_DTYPE = torch.bfloat16 if _BF16_SUPPORTED else torch.float16


# ═══════════════════════════════════════════════════════════════════════════
# 1. Optimizer patch — ZeRO Stage-1 (multi-GPU) or fused AdamW (single-GPU)
# ═══════════════════════════════════════════════════════════════════════════
_ORIG_PPO_INIT = PPO.__init__


def _patched_ppo_init(self, *args, **kwargs):
    _ORIG_PPO_INIT(self, *args, **kwargs)

    if not _CUDA_AVAILABLE:
        return

    lr = self.learning_rate
    params = list(self.policy.parameters())

    if self.is_multi_gpu:
        # ZeRO Stage-1: partition optimizer states across GPUs.
        # Each GPU only stores 1/N of the optimizer states (momentum, variance)
        # reducing per-GPU memory by ~60-70% for Adam.
        from torch.distributed.optim import ZeroRedundancyOptimizer
        self.optimizer = ZeroRedundancyOptimizer(
            params,
            optimizer_class=optim.AdamW,
            lr=lr,
            weight_decay=0.0,
        )
        print(f"[AMP] ZeRO Stage-1 optimizer (AdamW) — {self.gpu_world_size} GPUs")
    else:
        # Single-GPU: use fused AdamW for lower memory overhead.
        # fused=True merges the optimizer step into a single CUDA kernel,
        # reducing peak memory and improving throughput by ~5-15%.
        try:
            self.optimizer = optim.AdamW(
                params, lr=lr, weight_decay=0.0, fused=True,
            )
            print("[AMP] Fused AdamW optimizer (single-GPU)")
        except Exception:
            # fused not available on this PyTorch build — keep stock Adam.
            pass


PPO.__init__ = _patched_ppo_init


# ═══════════════════════════════════════════════════════════════════════════
# 2. Mixed-precision PPO.update() via autocast + optional GradScaler
# ═══════════════════════════════════════════════════════════════════════════
_ORIG_PPO_UPDATE = PPO.update


def _patched_ppo_update(self):
    """PPO.update() wrapped with AMP autocast.

    - Forward pass (actor + critic) and loss computation run in AMP_DTYPE.
    - Backward pass benefits from half-precision gradient storage.
    - Optimizer step runs in FP32 (master weights are always FP32).
    - GradScaler is used only for FP16 to prevent underflow.
    """
    if not _CUDA_AVAILABLE:
        return _ORIG_PPO_UPDATE(self)

    # Lazy-init the scaler on first call (FP16 only).
    if not hasattr(self, "_amp_scaler"):
        if AMP_DTYPE == torch.float16:
            self._amp_scaler = torch.amp.GradScaler("cuda")
        else:
            self._amp_scaler = None  # BF16 needs no scaler

    scaler = self._amp_scaler

    # ── Inline the update loop with autocast ──────────────────────────
    mean_value_loss = 0
    mean_surrogate_loss = 0
    mean_entropy = 0
    mean_rnd_loss = 0 if self.rnd else None
    mean_symmetry_loss = 0 if self.symmetry else None

    if self.policy.is_recurrent:
        generator = self.storage.recurrent_mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )
    else:
        generator = self.storage.mini_batch_generator(
            self.num_mini_batches, self.num_learning_epochs
        )

    for (
        obs_batch,
        critic_obs_batch,
        actions_batch,
        target_values_batch,
        advantages_batch,
        returns_batch,
        old_actions_log_prob_batch,
        old_mu_batch,
        old_sigma_batch,
        hid_states_batch,
        masks_batch,
        rnd_state_batch,
    ) in generator:
        num_aug = 1
        original_batch_size = obs_batch.shape[0]

        if self.normalize_advantage_per_mini_batch:
            with torch.no_grad():
                advantages_batch = (advantages_batch - advantages_batch.mean()) / (
                    advantages_batch.std() + 1e-8
                )

        # Symmetric augmentation (no AMP needed — pure data manipulation).
        if self.symmetry and self.symmetry["use_data_augmentation"]:
            data_augmentation_func = self.symmetry["data_augmentation_func"]
            obs_batch, actions_batch = data_augmentation_func(
                obs=obs_batch, actions=actions_batch,
                env=self.symmetry["_env"], obs_type="policy",
            )
            critic_obs_batch, _ = data_augmentation_func(
                obs=critic_obs_batch, actions=None,
                env=self.symmetry["_env"], obs_type="critic",
            )
            num_aug = int(obs_batch.shape[0] / original_batch_size)
            old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
            target_values_batch = target_values_batch.repeat(num_aug, 1)
            advantages_batch = advantages_batch.repeat(num_aug, 1)
            returns_batch = returns_batch.repeat(num_aug, 1)

        # ── AMP autocast: forward + loss ──────────────────────────────
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            # Actor forward
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # Critic forward
            value_batch = self.policy.evaluate(
                critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1]
            )

            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # Surrogate loss
            ratio = torch.exp(
                actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch)
            )
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (
                    value_batch - target_values_batch
                ).clamp(-self.clip_param, self.clip_param)
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = (
                surrogate_loss
                + self.value_loss_coef * value_loss
                - self.entropy_coef * entropy_batch.mean()
            )

            # Symmetry loss
            if self.symmetry:
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None,
                        env=self.symmetry["_env"], obs_type="policy",
                    )
                    num_aug = int(obs_batch.shape[0] / original_batch_size)
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig,
                    env=self.symmetry["_env"], obs_type="policy",
                )
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:],
                    actions_mean_symm_batch.detach()[original_batch_size:],
                )
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # RND loss
            if self.rnd:
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                rnd_loss = torch.nn.MSELoss()(predicted_embedding, target_embedding)

        # ── Adaptive KL schedule (FP32, no autocast) ──────────────────
        if self.desired_kl is not None and self.schedule == "adaptive":
            with torch.inference_mode():
                kl = torch.sum(
                    torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                    + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                    / (2.0 * torch.square(sigma_batch))
                    - 0.5,
                    axis=-1,
                )
                kl_mean = torch.mean(kl)

                if self.is_multi_gpu:
                    torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                    kl_mean /= self.gpu_world_size

                if self.gpu_global_rank == 0:
                    if kl_mean > self.desired_kl * 2.0:
                        self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                    elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                        self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                if self.is_multi_gpu:
                    lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                    torch.distributed.broadcast(lr_tensor, src=0)
                    self.learning_rate = lr_tensor.item()

                for param_group in self.optimizer.param_groups:
                    param_group["lr"] = self.learning_rate

        # ── Backward + optimizer step ─────────────────────────────────
        self.optimizer.zero_grad()

        if scaler is not None:
            # FP16 path: scale loss to prevent gradient underflow.
            scaler.scale(loss).backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                scaler.scale(rnd_loss).backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            scaler.unscale_(self.optimizer)
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            scaler.step(self.optimizer)
            if self.rnd_optimizer:
                scaler.step(self.rnd_optimizer)
            scaler.update()
        else:
            # BF16 path: no scaler needed.
            loss.backward()
            if self.rnd:
                self.rnd_optimizer.zero_grad()
                rnd_loss.backward()
            if self.is_multi_gpu:
                self.reduce_parameters()
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

        # ── Bookkeeping ───────────────────────────────────────────────
        mean_value_loss += value_loss.item()
        mean_surrogate_loss += surrogate_loss.item()
        mean_entropy += entropy_batch.mean().item()
        if mean_rnd_loss is not None:
            mean_rnd_loss += rnd_loss.item()
        if mean_symmetry_loss is not None:
            mean_symmetry_loss += symmetry_loss.item()

    num_updates = self.num_learning_epochs * self.num_mini_batches
    mean_value_loss /= num_updates
    mean_surrogate_loss /= num_updates
    mean_entropy /= num_updates
    if mean_rnd_loss is not None:
        mean_rnd_loss /= num_updates
    if mean_symmetry_loss is not None:
        mean_symmetry_loss /= num_updates

    # Clear the rollout storage (matches stock PPO.update behaviour).
    self.storage.clear()

    # Return a dict matching the rsl_rl runner's expected format.
    loss_dict = {
        "value_function": mean_value_loss,
        "surrogate": mean_surrogate_loss,
        "entropy": mean_entropy,
    }
    if self.rnd:
        loss_dict["rnd"] = mean_rnd_loss
    if self.symmetry:
        loss_dict["symmetry"] = mean_symmetry_loss

    return loss_dict


PPO.update = _patched_ppo_update

_dtype_str = "BF16" if AMP_DTYPE == torch.bfloat16 else "FP16"
print(
    f"[unitree_rl_lab] Patched PPO.__init__ and PPO.update for mixed-precision "
    f"({_dtype_str}) + ZeRO/fused-AdamW optimizer"
)
