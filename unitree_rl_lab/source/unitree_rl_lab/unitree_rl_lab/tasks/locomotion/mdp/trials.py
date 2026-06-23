"""LocoFormer-style random multi-trial episodes (paper-accurate formulation).

Paper (sec. 3.1 + large-scale RL section):
  Episode = k trials where each trial has fixed length tau seconds.
  Modified formulation: sample adaptation time budget u ~ Uniform(0, U),
  run floor(u / tau) adaptation trials, then ONE final trial.
    total trials = floor(u / tau) + 1

Two-phase curriculum (paper):
  Phase 1 (early): shorter tau, smaller U  -> dense adaptation signal
  Phase 2 (later): longer tau, larger U    -> prepares for deployment

Phase transition is controlled by ``phase2_start_steps`` (env.common_step_counter).
With num_steps_per_env=128 and num_envs=4096: one PPO iter = 128 env.step() calls.
Phase 2 at iter 20,000 -> phase2_start_steps = 20_000 * 128 = 2_560_000.

Within an episode:
* domain randomization stays fixed (startup + once-per-reset events)
* robot pose is reset at each trial boundary WITHOUT raising done
* TXL KV cache rolls over so attention sees prior trials

MDP terms exposed:
* sample_trial_schedule  -- reset event: samples tau and u, sets counters
* trial_step_hook        -- interval event (every step): ticks counter, poses reset
* trial_count_complete   -- termination: fires when all trials exhausted
"""

from __future__ import annotations

import math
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
    # True iff THIS step's trial boundary was triggered by a fall predicate
    # (i.e. set by ``force_trial_boundary``).  ``trial_step_hook`` clears it at
    # the start of every step.  Lets eval scripts distinguish failed boundaries
    # (cfg-event ``failure_to_trial_boundary`` OR eval-script-side CPF) from
    # natural boundaries (counter reached ``_trial_length_steps``).
    env._trial_failed_this_step = torch.zeros(num_envs, dtype=torch.bool, device=device)
    env._episode_should_end = torch.zeros(num_envs, dtype=torch.bool, device=device)
    # Max displacement from env origin achieved in any trial of the current episode.
    # Updated at every trial boundary (before pose-reset) so CPF falls don't zero it.
    # Saved to _completed_episode_max_disp by sample_trial_schedule before zeroing,
    # so terrain_levels_vel_trial can read the just-completed episode's value.
    env._max_trial_displacement = torch.zeros(num_envs, dtype=torch.float, device=device)
    env._completed_episode_max_disp = torch.zeros(num_envs, dtype=torch.float, device=device)
    env._trial_state_ready = True


def sample_trial_schedule(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor | slice | None,
    # Phase 1 (early training) -- shorter trials, smaller adaptation budget
    trial_length_s: float = 5.0,
    adaptation_budget_s_max: float = 20.0,
    # Phase 2 (later training) -- longer trials, larger adaptation budget
    phase2_trial_length_s: float = 15.0,
    phase2_budget_s_max: float = 60.0,
    # Step at which to switch to phase 2 (env.common_step_counter).
    # 0 = stay in phase 1 forever (useful during initial experiments).
    # With num_steps_per_env=128: iter 20_000 -> 20_000 * 128 = 2_560_000
    phase2_start_steps: int = 2_560_000,
    # Config 4: fully random trial length per env per episode.
    # When set, tau ~ Uniform(range[0], range[1]) independently per env;
    # adaptation_budget_s_max is used as U_max and phase params are ignored.
    trial_length_s_range: tuple[float, float] | None = None,
    num_trials_fixed: int | None = None,
) -> None:
    """Sample a fresh trial schedule for the given envs at episode reset.

    Paper formulation:
        u ~ Uniform(0, U)
        num_trials = floor(u / tau) + 1   (floor adaptation trials + 1 final)

    u=0 gives 0 adaptation trials and 1 final trial (valid per paper).

    Two modes:
    * Phase-based (default): tau is fixed per phase, switches at phase2_start_steps.
    * Random (trial_length_s_range set): tau ~ Uniform(range) per env per episode,
      no phase transition. Used for Config 4.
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

    if trial_length_s_range is not None:
        # Config 4: sample tau per env per episode from a uniform range.
        tau_min, tau_max = trial_length_s_range
        tau_tensor = torch.empty(n, device=env.device).uniform_(tau_min, tau_max)
        trial_length_steps_tensor = (tau_tensor / step_dt).round().clamp(min=1).long()
        U = float(adaptation_budget_s_max)
        u = torch.empty(n, device=env.device).uniform_(0.0, U)
        num_adaptation = (u / tau_tensor).floor().to(torch.long)
    else:
        # Phase-based: select tau and U based on global step counter.
        step = getattr(env, "common_step_counter", 0)
        if phase2_start_steps > 0 and step >= phase2_start_steps:
            tau = float(phase2_trial_length_s)
            U = float(phase2_budget_s_max)
        else:
            tau = float(trial_length_s)
            U = float(adaptation_budget_s_max)
        trial_length_steps_tensor = torch.full(
            (n,), max(1, round(tau / step_dt)), device=env.device, dtype=torch.long
        )
        u = torch.empty(n, device=env.device).uniform_(0.0, U)
        num_adaptation = (u / tau).floor().to(torch.long)

    # total = adaptation trials + 1 final trial, minimum 1
    num_trials = (num_adaptation + 1).clamp_min_(1)

    # Optional override: when num_trials_fixed is set, every episode runs
    # exactly that many trials (independent of u / tau / phase).
    if num_trials_fixed is not None and num_trials_fixed > 0:
        num_trials = torch.full(
            (n,), int(num_trials_fixed), device=env.device, dtype=torch.long
        )

    env._trial_length_steps[env_ids] = trial_length_steps_tensor
    env._num_trials_target[env_ids] = num_trials
    env._trial_counter[env_ids] = 0
    env._trials_done[env_ids] = 0
    env._trial_boundary_this_step[env_ids] = False
    env._trial_failed_this_step[env_ids] = False
    env._episode_should_end[env_ids] = False
    # Save completed-episode max displacement for terrain curriculum before zeroing.
    # terrain_levels_vel_trial runs AFTER this event, so it reads _completed_episode_max_disp.
    env._completed_episode_max_disp[env_ids] = env._max_trial_displacement[env_ids]
    env._max_trial_displacement[env_ids] = 0.0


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

    # Clear stale boundary / failure flags from last step for these envs first.
    # IMPORTANT: ``failure_to_trial_boundary`` (the CPF cfg event) runs AFTER
    # ``trial_step_hook`` in the same env.step, so any True it sets on this
    # step will survive this clear and be visible to eval scripts.
    env._trial_boundary_this_step[env_ids] = False
    env._trial_failed_this_step[env_ids] = False

    env._trial_counter[env_ids] += 1

    counter = env._trial_counter[env_ids]
    target = env._trial_length_steps[env_ids]
    boundary = counter >= target
    if not bool(boundary.any()):
        return

    boundary_local = boundary.nonzero(as_tuple=False).flatten()
    boundary_global = env_ids[boundary_local]

    # Record max displacement before any pose-reset (for terrain curriculum).
    robot_asset = env.scene["robot"]
    pos_2d = robot_asset.data.root_pos_w[boundary_global, :2] - env.scene.env_origins[boundary_global, :2]
    disp = pos_2d.norm(dim=-1)
    env._max_trial_displacement[boundary_global] = torch.max(
        env._max_trial_displacement[boundary_global], disp
    )

    env._trials_done[boundary_global] += 1
    env._trial_counter[boundary_global] = 0

    trials_done = env._trials_done[boundary_global]
    trials_target = env._num_trials_target[boundary_global]

    episode_end_local = trials_done >= trials_target
    if bool(episode_end_local.any()):
        end_global = boundary_global[episode_end_local]
        env._episode_should_end[end_global] = True

    mid_trial_local = ~episode_end_local
    if bool(mid_trial_local.any()):
        mid_global = boundary_global[mid_trial_local]
        env._trial_boundary_this_step[mid_global] = True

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
    target at the episode boundary (not a failure terminal state).
    """
    _ensure_state(env)
    return env._episode_should_end.clone()


def detect_fall_and_force_boundary(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor | None,
    limit_angle: float = 1.2,
    contact_threshold: float = 100.0,
    contact_sensor_cfg: SceneEntityCfg | None = None,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    joint_position_range: tuple[float, float] = (1.0, 1.0),
    joint_velocity_range: tuple[float, float] = (-1.0, 1.0),
) -> None:
    """Per-step event: replace bad_orientation/base_contact terminations with
    trial-level failures that pose-reset but keep the episode (and KV cache) alive.

    Plumb this as a per-step EventTerm IN PLACE OF the bad_orientation /
    base_contact TerminationsCfg entries.  When either predicate fires for an
    env, ``force_trial_boundary`` is invoked: the trial counter advances, pose
    is reset, ``_trial_boundary_this_step`` flag is set (so PPO's GAE cut still
    works), and the RSL-RL recurrent state is NOT reset.  The policy therefore
    sees the failure-conditioned context in its KV cache when starting trial
    k+1, exactly as the LocoFormer paper intends.

    Predicates (matched to the original TerminationsCfg thresholds):
      * bad_orientation:  acos(-projected_gravity_b[2]) > limit_angle  (default 1.2 rad)
      * base_contact:     ||net force on base body||      > contact_threshold (default 100 N)

    ``contact_sensor_cfg`` is resolved on first call and then cached on env.
    """
    _ensure_state(env)

    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    # Resolve and cache the contact sensor cfg once.
    if contact_sensor_cfg is not None:
        cached = getattr(env, "_cpf_contact_cfg", None)
        if cached is None:
            contact_sensor_cfg.resolve(env.scene)
            env._cpf_contact_cfg = contact_sensor_cfg
            cached = contact_sensor_cfg

    # bad_orientation:  grav_z > -cos(limit_angle)
    robot = env.scene["robot"]
    grav_z = robot.data.projected_gravity_b[env_ids, 2]
    tilt_fail = grav_z > -math.cos(limit_angle)

    # base_contact: ||net force|| on base body > threshold
    if contact_sensor_cfg is not None:
        try:
            sensor = env.scene[contact_sensor_cfg.name]
            body_ids = contact_sensor_cfg.body_ids
            forces = sensor.data.net_forces_w_history[:, 0, body_ids, :]  # (N, B, 3)
            contact_norm = forces.norm(dim=-1).max(dim=-1).values          # (N,)
            contact_fail = contact_norm[env_ids] > contact_threshold
        except (KeyError, AttributeError, IndexError):
            contact_fail = torch.zeros_like(tilt_fail)
    else:
        contact_fail = torch.zeros_like(tilt_fail)

    fail = tilt_fail | contact_fail
    # Skip envs that already had a trial boundary or are ending the episode
    # this step — they were already handled by trial_step_hook / trial_count.
    already_boundary = env._trial_boundary_this_step[env_ids]
    already_end      = env._episode_should_end[env_ids]
    fail = fail & ~already_boundary & ~already_end

    fail_idx = fail.nonzero(as_tuple=False).flatten()
    if fail_idx.numel() == 0:
        return
    fail_global = env_ids[fail_idx]

    force_trial_boundary(
        env, fail_global,
        pose_range=pose_range,
        velocity_range=velocity_range,
        joint_position_range=joint_position_range,
        joint_velocity_range=joint_velocity_range,
    )


def force_trial_boundary(
    env: "ManagerBasedRLEnv",
    env_ids: torch.Tensor,
    pose_range: dict[str, tuple[float, float]] | None = None,
    velocity_range: dict[str, tuple[float, float]] | None = None,
    joint_position_range: tuple[float, float] = (1.0, 1.0),
    joint_velocity_range: tuple[float, float] = (-1.0, 1.0),
) -> None:
    """Manually trigger a trial boundary for the given envs.

    Used by eval scripts that want to end a trial early on failure
    (bad_orientation / base_contact) without ending the episode:
    pose is reset, ``_trial_counter`` is cleared, ``_trials_done`` is
    incremented, and ``_trial_boundary_this_step`` is set so the standard
    eval loop's boundary detection picks it up.  If the increment puts the
    env at its assigned trial-count target, ``_episode_should_end`` is set
    instead and ``trial_count_complete`` will fire on the next step.

    Critically, this function does **not** reset the RSL-RL recurrent
    state — the TXL KV cache carries the failed trial's experience
    forward into the next trial, matching the MuJoCo eval semantics.
    """
    _ensure_state(env)

    if env_ids is None:
        return
    if not isinstance(env_ids, torch.Tensor):
        env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    else:
        env_ids = env_ids.to(device=env.device, dtype=torch.long)
    if env_ids.numel() == 0:
        return

    # Record max displacement before pose-reset (for terrain curriculum).
    robot_asset = env.scene["robot"]
    pos_2d = robot_asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    disp = pos_2d.norm(dim=-1)
    env._max_trial_displacement[env_ids] = torch.max(
        env._max_trial_displacement[env_ids], disp
    )

    env._trials_done[env_ids] += 1
    env._trial_counter[env_ids] = 0
    # Mark these envs as "trial ended via fall this step" so the eval script
    # can log per-trial survived=False even when this path is triggered by the
    # cfg-level ``failure_to_trial_boundary`` event (inside env.step) rather
    # than by the eval loop's own CPF check.  Set for BOTH mid-trial and
    # episode-ending falls — eval reads this flag at boundary detection AND
    # at episode-end (done=True) detection.
    env._trial_failed_this_step[env_ids] = True

    trials_done = env._trials_done[env_ids]
    trials_target = env._num_trials_target[env_ids]

    episode_end_local = trials_done >= trials_target
    if bool(episode_end_local.any()):
        end_global = env_ids[episode_end_local]
        env._episode_should_end[end_global] = True

    mid_trial_local = ~episode_end_local
    if bool(mid_trial_local.any()):
        mid_global = env_ids[mid_trial_local]
        env._trial_boundary_this_step[mid_global] = True

        if pose_range is None:
            pose_range = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)}
        if velocity_range is None:
            velocity_range = {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            }

        reset_root_state_uniform(
            env, mid_global,
            pose_range=pose_range, velocity_range=velocity_range,
            asset_cfg=_ROBOT_CFG,
        )
        reset_joints_by_scale(
            env, mid_global,
            position_range=joint_position_range,
            velocity_range=joint_velocity_range,
            asset_cfg=_ROBOT_CFG,
        )
