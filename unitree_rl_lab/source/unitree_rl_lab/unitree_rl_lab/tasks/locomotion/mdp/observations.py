from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.observations import joint_pos_rel as _raw_joint_pos_rel
from isaaclab.envs.mdp.observations import joint_vel_rel as _raw_joint_vel_rel
from isaaclab.envs.mdp.observations import last_action as _raw_last_action
from isaaclab.managers import SceneEntityCfg

from unitree_rl_lab.tasks.locomotion.unified_space import MAX_JOINTS, pad_joint_tensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def gait_phase(env: "ManagerBasedRLEnv", period: float) -> torch.Tensor:
    if not hasattr(env, "episode_length_buf"):
        env.episode_length_buf = torch.zeros(env.num_envs, device=env.device, dtype=torch.long)

    global_phase = (env.episode_length_buf * env.step_dt) % period / period

    phase = torch.zeros(env.num_envs, 2, device=env.device)
    phase[:, 0] = torch.sin(global_phase * torch.pi * 2.0)
    phase[:, 1] = torch.cos(global_phase * torch.pi * 2.0)
    return phase


# ---------------------------------------------------------------------------
# Unified (zero-padded) per-joint observations — LocoFormer Block B.
# ---------------------------------------------------------------------------
# These wrap the stock Isaac Lab observation terms and right-pad the joint
# dimension to MAX_JOINTS so the Transformer policy always sees the same 48-d
# vector regardless of which robot is in the scene. For GO2 (12 DoFs) these
# are exact no-ops; for a procedurally generated 8-DoF quadruped the trailing
# four slots are zero and the policy's action mask zeroes out the matching
# action tail before it reaches the environment.


def joint_pos_rel_unified(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return pad_joint_tensor(_raw_joint_pos_rel(env, asset_cfg=asset_cfg), MAX_JOINTS)


def joint_vel_rel_unified(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    return pad_joint_tensor(_raw_joint_vel_rel(env, asset_cfg=asset_cfg), MAX_JOINTS)


def last_action_unified(
    env: "ManagerBasedRLEnv",
    action_name: str | None = None,
) -> torch.Tensor:
    return pad_joint_tensor(_raw_last_action(env, action_name=action_name), MAX_JOINTS)


# ---------------------------------------------------------------------------
# Trial-phase observations — LocoFormer in-context adaptation signal.
# ---------------------------------------------------------------------------
# The transformer needs to detect trial boundaries so it can segment its
# attention into "prior trial" vs. "current trial" and extract dynamics
# information from the former. Without these, the pose-reset discontinuity
# is indistinguishable from sensor noise.


def trial_boundary_flag(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """1.0 on the step immediately after a mid-episode trial boundary, else 0."""
    flag = getattr(env, "_trial_boundary_this_step", None)
    if flag is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    return flag.float().unsqueeze(-1)


def trial_progress(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """Fraction of the current trial elapsed, in [0, 1].

    Lets the policy anticipate upcoming trial boundaries and plan
    accordingly — e.g. slowing down before a reset.
    """
    counter = getattr(env, "_trial_counter", None)
    length = getattr(env, "_trial_length_steps", None)
    if counter is None or length is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    progress = counter.float() / length.float().clamp_min(1)
    return progress.clamp(0.0, 1.0).unsqueeze(-1)
