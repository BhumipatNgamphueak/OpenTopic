"""Unified observation and action space definition (LocoFormer Block B).

This module pins down the *canonical* layout that the Transformer-XL policy
consumes and emits. Every robot plugged into the locomotion tasks — GO2 today,
procedurally generated quadrupeds in Block D — must present observations in
this layout and accept actions carved out of it. Robots with fewer degrees of
freedom zero-pad the joint slots; the policy then masks out the unused action
dimensions so they contribute nothing to the environment step.

Canonical observation layout (``UNIFIED_OBS_DIM = 48``)::

    [ 0 :  3)  base_lin_vel       (m/s, body frame)
    [ 3 :  6)  base_ang_vel       (rad/s, body frame, scaled ×0.2)
    [ 6 :  9)  projected_gravity  (unit vector, body frame)
    [ 9 : 12)  velocity_commands  (vx, vy, wz target)
    [12 : 24)  joint_pos_rel      (MAX_JOINTS, relative to default, rad)
    [24 : 36)  joint_vel_rel      (MAX_JOINTS, relative to default, rad/s ×0.05)
    [36 : 48)  last_action        (MAX_JOINTS, policy action from previous step)

All slots after a robot's real joint count are filled with zeros. The policy
always sees exactly 48 floats and always produces exactly ``MAX_JOINTS``
actions; the environment's action term ignores any tail the robot doesn't
have (wired up via ``action_mask`` on :class:`ActorCriticTXL`).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

#: Maximum number of articulated joints supported by the unified space.
#: Quadrupeds in the Unitree / ANYmal family fit comfortably in 12; bump this
#: along with the obs slices below if Block D needs a wider budget.
MAX_JOINTS: int = 12

#: Number of proprioceptive slots before the joint block begins.
PROPRIO_DIM: int = 12  # 3 + 3 + 3 + 3

#: Total observation dimension seen by the policy.
UNIFIED_OBS_DIM: int = PROPRIO_DIM + 3 * MAX_JOINTS  # 48


@dataclass(frozen=True)
class ObsSlice:
    name: str
    start: int
    stop: int

    @property
    def dim(self) -> int:
        return self.stop - self.start


UNIFIED_OBS_LAYOUT: tuple[ObsSlice, ...] = (
    ObsSlice("base_lin_vel", 0, 3),
    ObsSlice("base_ang_vel", 3, 6),
    ObsSlice("projected_gravity", 6, 9),
    ObsSlice("velocity_commands", 9, 12),
    ObsSlice("joint_pos_rel", 12, 12 + MAX_JOINTS),
    ObsSlice("joint_vel_rel", 12 + MAX_JOINTS, 12 + 2 * MAX_JOINTS),
    ObsSlice("last_action", 12 + 2 * MAX_JOINTS, 12 + 3 * MAX_JOINTS),
)

assert UNIFIED_OBS_LAYOUT[-1].stop == UNIFIED_OBS_DIM, (
    "UNIFIED_OBS_LAYOUT total dim must match UNIFIED_OBS_DIM"
)


def pad_joint_tensor(tensor: torch.Tensor, max_joints: int = MAX_JOINTS) -> torch.Tensor:
    """Zero-pad the last dimension of a per-joint tensor up to ``max_joints``.

    Raises if the tensor already has more joints than the budget so we fail
    loudly instead of silently truncating.
    """
    num_joints = tensor.shape[-1]
    if num_joints == max_joints:
        return tensor
    if num_joints > max_joints:
        raise ValueError(
            f"Robot has {num_joints} joints but MAX_JOINTS is {max_joints}. "
            "Increase MAX_JOINTS in unified_space.py if you need more DoFs."
        )
    pad_shape = (*tensor.shape[:-1], max_joints - num_joints)
    pad = tensor.new_zeros(pad_shape)
    return torch.cat([tensor, pad], dim=-1)


def build_action_mask(num_real_joints: int, device=None, max_joints: int = MAX_JOINTS) -> torch.Tensor:
    """Return a ``[max_joints]`` bool tensor, ``True`` for valid action slots."""
    mask = torch.zeros(max_joints, dtype=torch.bool, device=device)
    mask[:num_real_joints] = True
    return mask
