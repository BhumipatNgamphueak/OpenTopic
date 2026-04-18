"""LocoFormer-style random multi-trial episodes.

Each episode is a sequence of N trials. N and the trial length are sampled
uniformly per-episode per-env at reset time — matching the LocoFormer paper,
which trains under a *distribution* of trial structures so the policy can't
rely on a fixed within-episode cadence. Inside an episode:

* domain randomization stays fixed (startup + once-per-reset events)
* the robot pose is reset at each trial boundary, WITHOUT raising done
* the TXL KV cache keeps rolling so attention sees the prior trials

The module exposes three MDP terms:

* :func:`sample_trial_schedule` — reset-mode event that samples per-env
  ``_trial_length_steps`` and ``_num_trials_target`` and zeros the counters.
* :func:`trial_step_hook` — interval-mode event wired to fire every step (via
  ``interval_range_s=(0.0, 0.0)`` with ``is_global_time=False``). Increments
  the trial counter, performs the pose reset on a mid-episode trial boundary,
  and marks ``_trial_boundary_this_step`` / ``_episode_should_end`` flags for
  the PPO patch and the termination term to consume.
* :func:`trial_count_complete` — termination that fires when
  ``_episode_should_end`` is True. Tagged ``time_out=True`` so PPO bootstraps
  the value target at the real episode boundary.

All per-env state lives as plain attributes on ``env`` (no side storage) and
is lazy-initialized on first call so we don't need env-type surgery.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.events import reset_joints_by_scale, reset_root_state_uniform
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _ensure_state(env: "ManagerBasedRLEnv") -> None:
    """Lazy-init the trial-state tensors on ``env``."""
    if getattr(env, "_trial_state_ready", False):
        return
    num_envs = env.num_envs
    device = env.device
    env._trial_length_steps = torch.ones(num_envs, dtype=torch.long, device=device)
    env._num_trials_target = torch.ones(num_envs, dtype=torch.long, device=device)
    env._trial_counter = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._trials_done = torch.zeros(num_envs, dtype=torch.long, device=device)
    env._trial_boundary_this_step = torch.zeros(num_envs, dtype=torch.bool, device=device)
    env._episode_should_end = torch.zeros(num_envs, dtype=torch.bool, device=device)
    env._trial_state_ready = True


def sample_trial_schedule(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor | slice | None,
    trial_length_s_range: tuple[float, float] = (0.0, 15.0),
    num_trials_range: tuple[int, int] = (1, 10),
) -> None:
    """Sample a fresh trial schedule for the given envs at episode reset.

    Clamps below to 1 step / 1 trial — zero-length degenerate episodes are
    excluded. Loosen the lower bounds here if you want to legalize zeros.
    """
    _ensure_state(env)

    if env_ids is None or (isinstance(env_ids, slice) and env_ids == slice(None)):
        env_ids = torch.arange(env.num_envs, device=env.device)
    elif not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)

    n = env_ids.numel()
    if n == 0:
        return

    step_dt = float(env.step_dt)

    lo_s, hi_s = float(trial_length_s_range[0]), float(trial_length_s_range[1])
    length_s = torch.empty(n, device=env.device).uniform_(lo_s, hi_s)
    length_steps = (length_s / step_dt).round().to(torch.long).clamp_min_(1)

    lo_n, hi_n = int(num_trials_range[0]), int(num_trials_range[1])
    # randint upper is exclusive, so +1 to include hi_n.
    num_trials = torch.randint(
        max(lo_n, 1), max(hi_n, 1) + 1, (n,), device=env.device, dtype=torch.long
    )

    env._trial_length_steps[env_ids] = length_steps
    env._num_trials_target[env_ids] = num_trials
    env._trial_counter[env_ids] = 0
    env._trials_done[env_ids] = 0
    env._trial_boundary_this_step[env_ids] = False
    env._episode_should_end[env_ids] = False


# Reusable SceneEntityCfg for the pose-reset calls below.
_ROBOT_CFG = SceneEntityCfg("robot")


def trial_step_hook(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor | None,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    joint_position_range: tuple[float, float] = (1.0, 1.0),
    joint_velocity_range: tuple[float, float] = (-1.0, 1.0),
) -> None:
    """Tick the per-env trial counter; pose-reset on mid-episode boundaries.

    Wired as an interval event with ``interval_range_s=(0.0, 0.0)`` and
    ``is_global_time=False`` so Isaac Lab's event manager calls this once per
    env per step. Behavior:

    * increments ``_trial_counter`` by 1
    * clears the stale ``_trial_boundary_this_step`` flag from last step
    * on ``counter >= _trial_length_steps``:
        * increment ``_trials_done``
        * if still below ``_num_trials_target``: pose-reset those envs and
          flag ``_trial_boundary_this_step=True`` (the PPO patch will read
          this to cut GAE without touching the TXL KV cache)
        * else: flag ``_episode_should_end=True`` so :func:`trial_count_complete`
          terminates the episode on the usual done path (real policy reset,
          real GAE bootstrap)
    """
    _ensure_state(env)

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)

    if env_ids.numel() == 0:
        return

    # Clear stale boundary flag from last step for these envs first. The PPO
    # patch is expected to have already consumed the previous step's value.
    env._trial_boundary_this_step[env_ids] = False

    env._trial_counter[env_ids] += 1

    counter = env._trial_counter[env_ids]
    target = env._trial_length_steps[env_ids]
    boundary = counter >= target
    if not bool(boundary.any()):
        return

    # Relative indices of envs hitting a boundary this step.
    boundary_local = boundary.nonzero(as_tuple=False).flatten()
    boundary_global = env_ids[boundary_local]

    # Advance trials_done for these envs; reset the per-trial counter.
    env._trials_done[boundary_global] += 1
    env._trial_counter[boundary_global] = 0

    trials_done = env._trials_done[boundary_global]
    trials_target = env._num_trials_target[boundary_global]

    # Envs whose episode has now completed all its trials: mark end-of-episode.
    episode_end_local = trials_done >= trials_target
    if bool(episode_end_local.any()):
        end_global = boundary_global[episode_end_local]
        env._episode_should_end[end_global] = True

    # Envs that still have trials to run: physical pose reset, keep context.
    mid_trial_local = ~episode_end_local
    if bool(mid_trial_local.any()):
        mid_global = boundary_global[mid_trial_local]
        env._trial_boundary_this_step[mid_global] = True

        # Default pose / joint ranges match the reset events elsewhere in the
        # env config. Callers may override via kwargs on the EventTermCfg.
        if pose_range is None:
            pose_range = {
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "yaw": (-3.14, 3.14),
            }
        if velocity_range is None:
            velocity_range = {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            }

        reset_root_state_uniform(
            env,
            mid_global,
            pose_range=pose_range,
            velocity_range=velocity_range,
            asset_cfg=_ROBOT_CFG,
        )
        reset_joints_by_scale(
            env,
            mid_global,
            position_range=joint_position_range,
            velocity_range=joint_velocity_range,
            asset_cfg=_ROBOT_CFG,
        )


def trial_count_complete(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Termination: True once the per-env trial count has been exhausted.

    Marked ``time_out=True`` in the config so PPO bootstraps the value
    target at the episode boundary (otherwise this termination, which is
    not a failure, would be treated as a terminal zero-return state).
    """
    _ensure_state(env)
    return env._episode_should_end.clone()
