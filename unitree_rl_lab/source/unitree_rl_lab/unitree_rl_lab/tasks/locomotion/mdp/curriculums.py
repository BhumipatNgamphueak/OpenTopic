from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainImporter

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_vel_trial(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Trial-aware terrain curriculum (PG-TXL fork of upstream terrain_levels_vel).

    The upstream version keys the move_down threshold on ``env.max_episode_length_s``,
    which for our multi-trial CPF episodes is the 155 s safety cap, not the 5–15 s
    sampled trial. That makes the demote bar (~23–77 m) unreachable for the
    single-trial displacement measured at episode reset (robot is pose-reset to
    within ±0.5 m of origin at every trial boundary), so difficulty only ever
    demotes (audit W4). Here we key the threshold on the per-env SAMPLED trial
    length so move_up (>half terrain size) and move_down (<half required distance)
    are balanced for the trial the displacement actually reflects.
    """
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")

    # Use max displacement achieved in any trial of the completed episode.
    # In CPF mode the robot is pose-reset at every trial boundary, so the
    # current position is near-origin (distance≈0) and would always trigger
    # move_down. _completed_episode_max_disp is saved by sample_trial_schedule
    # before it zeroes the running max, giving a fair per-episode measurement.
    if hasattr(env, "_completed_episode_max_disp"):
        distance = env._completed_episode_max_disp[env_ids]
    else:
        asset_obj: Articulation = env.scene[asset_cfg.name]
        distance = torch.norm(
            asset_obj.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
        )

    # Per-env trial length: use the just-completed episode's trial length
    # (_trial_length_steps was already overwritten by sample_trial_schedule
    # for the new episode, so it still matches since Phase stays the same).
    tl_steps = getattr(env, "_trial_length_steps", None)
    if tl_steps is not None:
        trial_len_s = tl_steps[env_ids].float() * env.step_dt
    else:
        trial_len_s = torch.tensor(env.max_episode_length_s, device=env.device)

    move_up = distance > terrain.cfg.terrain_generator.size[0] / 2
    move_down = distance < torch.norm(command[env_ids, :2], dim=1) * trial_len_s * 0.5
    move_down *= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    # Fire every 50 training iterations (6400 = 50 × 128 steps/iter).
    # The original guard used env.max_episode_length (7750); with 128-step
    # increments gcd(7750,128)=2 so the condition only aligned ~twice in
    # 10k iters — not enough for the curriculum to advance past 0.30 m/s.
    if env.common_step_counter % 6400 == 0 and len(env_ids) > 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % 6400 == 0 and len(env_ids) > 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)
