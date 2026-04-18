"""Custom domain-randomization event terms.

These cover DR parameters that Isaac Lab's stock ``mdp.events`` doesn't expose
directly — in particular:

* per-body *center-of-mass* offset in the body frame, and
* per-body *inertia* scaling that is decoupled from mass randomization.

Everything else the user requested (mass, friction, joint damping, PD gains,
joint armature/limits, external forces) is already covered by upstream
``randomize_rigid_body_mass``, ``randomize_rigid_body_material``,
``randomize_actuator_gains``, ``randomize_joint_parameters``, and
``apply_external_force_torque``.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _resolve_body_ids(asset: Articulation | RigidObject, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    if isinstance(asset_cfg.body_ids, slice):
        return torch.arange(asset.num_bodies, dtype=torch.long, device="cpu")
    if isinstance(asset_cfg.body_ids, (list, tuple)):
        return torch.tensor(list(asset_cfg.body_ids), dtype=torch.long, device="cpu")
    return torch.tensor([asset_cfg.body_ids], dtype=torch.long, device="cpu")


def randomize_body_com_offset(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
    x_range: tuple[float, float] = (0.0, 0.0),
    y_range: tuple[float, float] = (0.0, 0.0),
    z_range: tuple[float, float] = (0.0, 0.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
):
    """Randomize the body-frame center-of-mass offset of the selected bodies.

    Samples a uniform offset per axis (in meters) and adds it to the body's
    *default* CoM position — the default is cached the first time this function
    runs so repeated calls (startup + reset mode) don't compound. Orientation
    (principal-axis quaternion) is left untouched.
    """
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]

    # Resolve env ids (CoM API is CPU-side).
    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    body_ids = _resolve_body_ids(asset, asset_cfg)

    # Cache the untouched default CoMs on first call so reset-mode invocations
    # don't accumulate offsets.
    if not hasattr(env, "_default_coms_cache"):
        env._default_coms_cache = {}
    cache_key = (asset_cfg.name, tuple(body_ids.tolist()))
    if cache_key not in env._default_coms_cache:
        env._default_coms_cache[cache_key] = asset.root_physx_view.get_coms().clone()
    default_coms = env._default_coms_cache[cache_key]

    # Work on a fresh snapshot so we overwrite position cleanly.
    coms = asset.root_physx_view.get_coms()

    n_envs = env_ids.shape[0]
    n_bodies = body_ids.shape[0]
    env_idx = env_ids.view(-1, 1).expand(n_envs, n_bodies)
    body_idx = body_ids.view(1, -1).expand(n_envs, n_bodies)

    for axis, (lo, hi) in enumerate((x_range, y_range, z_range)):
        if lo == 0.0 and hi == 0.0:
            continue
        offs = torch.empty(n_envs, n_bodies).uniform_(lo, hi)
        coms[env_idx, body_idx, axis] = default_coms[env_idx, body_idx, axis] + offs

    asset.root_physx_view.set_coms(coms, env_ids)


def randomize_rigid_body_inertia_scale(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
    scale_range: tuple[float, float] = (1.0, 1.0),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
):
    """Scale the inertia tensor of the selected bodies by a uniform factor.

    A single scalar factor is sampled per (env, body) and applied to all nine
    inertia components. This is *independent* of any mass randomization — call
    ``randomize_rigid_body_mass(..., recompute_inertia=False)`` alongside this
    event if you want the two to decouple.
    """
    asset: Articulation | RigidObject = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    body_ids = _resolve_body_ids(asset, asset_cfg)

    inertias = asset.root_physx_view.get_inertias()

    n_envs = env_ids.shape[0]
    n_bodies = body_ids.shape[0]
    scales = torch.empty(n_envs, n_bodies).uniform_(scale_range[0], scale_range[1])

    if isinstance(asset, Articulation):
        # Articulation inertia shape: (num_envs, num_bodies, 9)
        default = asset.data.default_inertia.cpu()
        env_idx = env_ids.view(-1, 1).expand(n_envs, n_bodies)
        body_idx = body_ids.view(1, -1).expand(n_envs, n_bodies)
        inertias[env_idx, body_idx] = default[env_idx, body_idx] * scales.unsqueeze(-1)
    else:
        # RigidObject inertia shape: (num_envs, 9)
        default = asset.data.default_inertia.cpu()
        inertias[env_ids] = default[env_ids] * scales[:, 0].unsqueeze(-1)

    asset.root_physx_view.set_inertias(inertias, env_ids)
