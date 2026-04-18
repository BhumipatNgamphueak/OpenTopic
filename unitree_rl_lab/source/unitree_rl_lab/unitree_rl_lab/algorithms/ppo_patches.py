"""Trial-aware GAE cutting + cross-trial backprop for rsl_rl's PPO (LocoFormer).

LocoFormer's multi-trial episodes have a physical pose reset every trial
inside a single rsl_rl episode (``mdp/trials.py``). Stock rsl_rl doesn't
know about those mid-episode trial boundaries.

Two things have to happen for the LocoFormer recipe to work end-to-end:

1. **GAE must cut at trial boundaries.** Otherwise the value target
   propagates advantages across the discontinuity and corrupts learning
   around the reset.
2. **PPO update minibatches must NOT split at trial boundaries.** The
   transformer needs the full multi-trial sequence visible during backprop
   so the in-context-adaptation gradient (trial k attending to trial k-1)
   actually flows.

These two requirements pull in opposite directions on rsl_rl's single
``RolloutStorage.dones`` tensor — ``compute_returns`` and
``recurrent_mini_batch_generator`` both read it. The fix is a dual-dones
architecture:

- ``storage.dones`` keeps the **combined** dones (real ∪ trial boundary).
  ``compute_returns`` reads this, so GAE is correctly cut at trial
  boundaries (with a value bootstrap, mirroring Isaac Lab ``time_outs``).
- ``storage._real_dones`` is a parallel buffer holding **only real**
  episode terminations. The recurrent minibatch generator is wrapped to
  temporarily swap ``self.dones <- self._real_dones`` while
  ``split_and_pad_trajectories`` runs, so trajectories span multiple
  trials and gradients flow across them. The original combined dones are
  restored in a ``finally`` block.

This module monkey-patches three rsl_rl entry points:

1. :meth:`OnPolicyRunner.__init__` — stash unwrapped env on
   ``self.alg._trial_env`` so the rollout hook can read the
   per-env trial-boundary flag.
2. :meth:`PPO.process_env_step` — inject synthetic trial-boundary "dones"
   into the rollout buffer, bootstrap the reward with ``γ V(s)``, and
   record the *real* dones into ``storage._real_dones``. Calls
   ``policy.reset()`` with real dones only so the TXL KV cache keeps
   rolling across trial boundaries (this is what enables in-context
   adaptation).
3. :meth:`RolloutStorage.recurrent_mini_batch_generator` — swap
   ``self.dones`` to the real-dones buffer for the duration of trajectory
   splitting so the transformer sees full multi-trial sequences.

The trial-boundary signal is owned by the environment side
(``_trial_boundary_this_step``), not PPO, so the patches are no-ops on
any task whose env does not set that attribute.
"""

from __future__ import annotations

import torch

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from rsl_rl.storage.rollout_storage import RolloutStorage


# ---------------------------------------------------------------------------
# 1. Inject env ref on OnPolicyRunner init.
# ---------------------------------------------------------------------------
_ORIG_RUNNER_INIT = OnPolicyRunner.__init__


def _patched_runner_init(self, env, train_cfg, log_dir=None, device="cpu"):
    _ORIG_RUNNER_INIT(self, env, train_cfg, log_dir=log_dir, device=device)
    # Stash the unwrapped env so the PPO patch can read trial flags. The
    # unwrapped ManagerBasedRLEnv is where ``_trial_boundary_this_step`` and
    # friends live (set by ``mdp.trial_step_hook``).
    unwrapped = getattr(env, "unwrapped", env)
    setattr(self.alg, "_trial_env", unwrapped)


OnPolicyRunner.__init__ = _patched_runner_init


# ---------------------------------------------------------------------------
# 2. Trial-aware process_env_step + real-dones shadow buffer.
# ---------------------------------------------------------------------------
_ORIG_PROCESS_ENV_STEP = PPO.process_env_step


def _ensure_real_dones_buffer(storage: RolloutStorage) -> torch.Tensor:
    """Lazily allocate the real-dones shadow buffer matching ``storage.dones``."""
    buf = getattr(storage, "_real_dones", None)
    if buf is None or buf.shape != storage.dones.shape:
        buf = torch.zeros_like(storage.dones)
        storage._real_dones = buf
    return buf


def _patched_process_env_step(self: PPO, rewards, dones, infos):  # type: ignore[override]
    real_dones = dones.bool()

    trial_env = getattr(self, "_trial_env", None)
    trial_boundary = None
    if trial_env is not None:
        flag = getattr(trial_env, "_trial_boundary_this_step", None)
        if isinstance(flag, torch.Tensor) and flag.any():
            trial_boundary = flag.to(device=dones.device, dtype=torch.bool)
            # Don't double-count envs that also have a real done firing this step.
            trial_boundary = trial_boundary & ~real_dones
            if not bool(trial_boundary.any()):
                trial_boundary = None

    if trial_boundary is None:
        # No active trial boundary this step — delegate to stock PPO,
        # then record the real dones into the shadow buffer.
        step_idx = self.storage.step  # next slot before add_transitions
        _ORIG_PROCESS_ENV_STEP(self, rewards, dones, infos)
        real_dones_buf = _ensure_real_dones_buffer(self.storage)
        real_dones_buf[step_idx].copy_(real_dones.view(-1, 1))
        return

    combined_dones = real_dones | trial_boundary

    # --- mirrors stock PPO.process_env_step, with combined_dones + trial bootstrap ---
    self.transition.rewards = rewards.clone()
    self.transition.dones = combined_dones

    if self.rnd:
        rnd_state = infos["observations"]["rnd_state"]
        self.intrinsic_rewards, rnd_state = self.rnd.get_intrinsic_reward(rnd_state)
        self.transition.rewards += self.intrinsic_rewards
        self.transition.rnd_state = rnd_state.clone()

    # Real Isaac Lab time-outs: bootstrap V(s) so the value target is unbiased.
    if "time_outs" in infos:
        self.transition.rewards += self.gamma * torch.squeeze(
            self.transition.values * infos["time_outs"].unsqueeze(1).to(self.device),
            1,
        )

    # Trial-boundary bootstrap: identical mechanism — treat the synthetic done
    # as a "time out" so the value target sees ``r + γ V(s)`` rather than ``r``.
    self.transition.rewards += self.gamma * torch.squeeze(
        self.transition.values
        * trial_boundary.unsqueeze(1).to(self.transition.values.dtype),
        1,
    )

    step_idx = self.storage.step
    self.storage.add_transitions(self.transition)
    self.transition.clear()

    # Shadow buffer: record REAL dones at the same slot we just wrote to.
    real_dones_buf = _ensure_real_dones_buffer(self.storage)
    real_dones_buf[step_idx].copy_(real_dones.view(-1, 1))

    # Crucially: reset the policy context on REAL dones only. Trial boundaries
    # are hidden from the policy so the TXL KV cache keeps rolling across them.
    self.policy.reset(real_dones)


PPO.process_env_step = _patched_process_env_step


# ---------------------------------------------------------------------------
# 3. Recurrent minibatch generator: split trajectories on REAL dones only.
# ---------------------------------------------------------------------------
_ORIG_REC_GEN = RolloutStorage.recurrent_mini_batch_generator


def _patched_recurrent_mini_batch_generator(self: RolloutStorage, num_mini_batches, num_epochs=8):
    real_dones_buf = getattr(self, "_real_dones", None)
    if real_dones_buf is None or real_dones_buf.shape != self.dones.shape:
        # Nothing was recorded (task has no trial boundaries) — fall through.
        yield from _ORIG_REC_GEN(self, num_mini_batches, num_epochs=num_epochs)
        return

    combined_dones = self.dones
    self.dones = real_dones_buf
    try:
        yield from _ORIG_REC_GEN(self, num_mini_batches, num_epochs=num_epochs)
    finally:
        self.dones = combined_dones


RolloutStorage.recurrent_mini_batch_generator = _patched_recurrent_mini_batch_generator


print(
    "[unitree_rl_lab] Patched rsl_rl OnPolicyRunner.__init__, PPO.process_env_step, "
    "and RolloutStorage.recurrent_mini_batch_generator for LocoFormer "
    "trial-aware GAE cutting + cross-trial backprop"
)
