"""Action term with per-environment random delay.

Wraps Isaac Lab's :class:`JointPositionAction` in a ring buffer so the action
the simulator actually executes at policy step ``t`` is the one the policy
emitted at step ``t - d``, with ``d`` sampled uniformly in
``[min_delay, max_delay]`` per environment at every reset. This models the
sim-to-real gap where motor commands arrive 1-2 control steps late.
"""

from __future__ import annotations

import torch
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class DelayedJointPositionAction(JointPositionAction):
    """Joint-position action with a per-env integer delay in policy steps."""

    cfg: "DelayedJointPositionActionCfg"

    def __init__(self, cfg: "DelayedJointPositionActionCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)

        self._min_delay = int(cfg.min_delay)
        self._max_delay = int(cfg.max_delay)
        if self._min_delay < 0 or self._max_delay < self._min_delay:
            raise ValueError(
                f"Invalid action-delay range [{self._min_delay}, {self._max_delay}]"
            )

        # Ring buffer of past raw actions: we need max_delay + 1 slots so the
        # oldest slot we ever read is still valid when the newest is being
        # written this step.
        self._buffer_len = self._max_delay + 1
        self._action_buffer = torch.zeros(
            self.num_envs,
            self._buffer_len,
            self.action_dim,
            device=self.device,
        )
        self._write_idx = 0

        # Per-env delay sample, refreshed at every reset.
        self._delay = torch.randint(
            self._min_delay,
            self._max_delay + 1,
            (self.num_envs,),
            device=self.device,
            dtype=torch.long,
        )

    def process_actions(self, actions: torch.Tensor):
        # Write the freshly proposed action into the ring buffer.
        self._action_buffer[:, self._write_idx, :] = actions

        # Per-env read index = (write_idx - delay) mod buffer_len.
        read_idx = (self._write_idx - self._delay) % self._buffer_len  # [num_envs]
        env_range = torch.arange(self.num_envs, device=self.device)
        delayed_actions = self._action_buffer[env_range, read_idx, :]

        # Advance the write head before handing off to the parent so the next
        # step lands in a fresh slot.
        self._write_idx = (self._write_idx + 1) % self._buffer_len

        # Reuse the parent's scale/offset/clip pipeline on the delayed action.
        super().process_actions(delayed_actions)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)

        if env_ids is None:
            self._action_buffer.zero_()
            self._delay = torch.randint(
                self._min_delay,
                self._max_delay + 1,
                (self.num_envs,),
                device=self.device,
                dtype=torch.long,
            )
            return

        if not isinstance(env_ids, torch.Tensor):
            env_ids = torch.tensor(env_ids, device=self.device, dtype=torch.long)
        else:
            env_ids = env_ids.to(self.device, dtype=torch.long)

        n = env_ids.numel()
        self._action_buffer[env_ids] = 0.0
        self._delay[env_ids] = torch.randint(
            self._min_delay,
            self._max_delay + 1,
            (n,),
            device=self.device,
            dtype=torch.long,
        )


@configclass
class DelayedJointPositionActionCfg(JointPositionActionCfg):
    """Config for :class:`DelayedJointPositionAction`."""

    class_type: type = DelayedJointPositionAction

    min_delay: int = 1
    """Minimum delay in policy steps (inclusive)."""

    max_delay: int = 2
    """Maximum delay in policy steps (inclusive)."""
