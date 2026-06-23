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


# ---------------------------------------------------------------------------
# Privileged DR read-back (PG-TXL).
# ---------------------------------------------------------------------------
# CTS exposes the sampled domain-randomization parameters as a privileged
# observation x_t so a teacher encoder can compress them into a latent z_t.
# OpenTopic's DR is applied by stock + custom event terms that don't record
# the sampled values, so we read the *applied* physical state back at reset and
# stash it on the env as ``env.privileged_dr`` for an observation term to surface.
#
# This event MUST run at ``mode="reset"`` AFTER all the randomize_* DR terms so
# it observes the post-randomization state (and so the CoM default cache in
# ``randomize_body_com_offset`` already exists).
#
# Layout — x^int (16-D, episode-constant internal body parameters):
#   [0]      friction        raw static friction coefficient
#   [1]      restitution     raw restitution coefficient
#   [2]      mass_dev        base mass scale deviation (m / m0 - 1)
#   [3:6]    kp_dev          Kp scale deviation per joint type (hip, thigh, calf)
#   [6:9]    kd_dev          Kd scale deviation per joint type
#   [9:12]   com_offset      base CoM offset (x, y, z) [m], body frame
#   [12:15]  inertia_dev     base inertia scale deviation (Ixx, Iyy, Izz / I0 - 1)
#   [15]     action_delay    per-env action delay normalised by max_delay -> [0, 1]

PRIVILEGED_DIM = 16

# One-time warning registry: a read-back field that throws would otherwise be
# silently zero forever (this already happened once — a CUDA/CPU index mismatch
# zeroed the mass field with no trace). Warn loudly, but only once per field.
_PRIV_WARNED: set[str] = set()


def _warn_priv_once(field: str, err: Exception) -> None:
    if field not in _PRIV_WARNED:
        _PRIV_WARNED.add(field)
        print(
            f"[dr.update_privileged_dr] WARNING: '{field}' read-back failed "
            f"({type(err).__name__}: {err}) — field stays 0 for all envs. "
            f"(warning shown once)"
        )


def _resolve_priv_indices(env: "ManagerBasedEnv", asset: Articulation) -> dict:
    """Cache base body index + hip/thigh/calf joint groups + action term once."""
    cache = getattr(env, "_priv_index_cache", None)
    if cache is not None:
        return cache

    base_ids, _ = asset.find_bodies("base")
    base_idx = int(base_ids[0]) if len(base_ids) else 0

    joint_names = asset.data.joint_names
    groups = []
    for key in ("hip", "thigh", "calf"):
        idx = [i for i, n in enumerate(joint_names) if key in n.lower()]
        groups.append(torch.tensor(idx, dtype=torch.long, device=asset.device))

    # Locate the delayed-action term (if present) so we can read its per-env delay.
    action_term = None
    max_delay = 1
    try:
        for name in env.action_manager.active_terms:
            term = env.action_manager.get_term(name)
            if hasattr(term, "_delay"):
                action_term = term
                max_delay = max(1, int(getattr(term, "_max_delay", 1)))
                break
    except Exception as e:
        _warn_priv_once("action_term_locate", e)

    cache = {
        "base_idx": base_idx,
        "joint_groups": groups,
        "action_term": action_term,
        "max_delay": max_delay,
    }
    env._priv_index_cache = cache
    return cache


def update_privileged_dr(
    env: "ManagerBasedEnv",
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names="base"),
):
    """Read applied DR back into ``env.privileged_dr`` [num_envs, 16] at reset."""
    asset: Articulation = env.scene[asset_cfg.name]
    device = env.device
    num_envs = env.scene.num_envs

    # Lazy-init the buffer (neutral = zeros: all deviations 0).
    if not hasattr(env, "privileged_dr"):
        env.privileged_dr = torch.zeros(num_envs, PRIVILEGED_DIM, device=device)

    if env_ids is None:
        env_ids = torch.arange(num_envs, device=device)
    env_ids = env_ids.to(device=device, dtype=torch.long)
    cpu_ids = env_ids.cpu()

    idx = _resolve_priv_indices(env, asset)
    base_idx = idx["base_idx"]
    groups = idx["joint_groups"]

    out = env.privileged_dr  # write in place

    # --- friction + restitution (physx material props, CPU) ---------------
    try:
        mat = asset.root_physx_view.get_material_properties()  # [N, n_shapes, 3]
        mat = mat[cpu_ids].to(device)
        out[env_ids, 0] = mat[..., 0].mean(dim=-1)  # static friction
        out[env_ids, 1] = mat[..., 2].mean(dim=-1)  # restitution
    except Exception as e:
        _warn_priv_once("friction/restitution", e)

    # --- base mass scale deviation (physx masses vs default) --------------
    # NOTE: get_masses() is CPU and asset.data.default_mass may be CPU; bring
    # both to `device` BEFORE indexing with the (CUDA) env_ids, else the
    # device-mismatched index raises and the field silently stays 0.
    try:
        masses = asset.root_physx_view.get_masses().to(device)  # [N, n_bodies]
        default_mass = asset.data.default_mass.to(device)       # [N, n_bodies]
        out[env_ids, 2] = (
            masses[env_ids, base_idx] / default_mass[env_ids, base_idx].clamp_min(1e-6) - 1.0
        )
    except Exception as e:
        _warn_priv_once("mass", e)

    # --- Kp / Kd scale deviation per joint type ---------------------------
    # The implicit GO2HV actuator does NOT populate asset.data.joint_stiffness
    # (stays 0); the live, randomized gains live on the actuator objects. Read
    # them and scatter into a global [N, num_joints] tensor by joint index.
    try:
        num_j = len(asset.data.joint_names)
        kp_glob = torch.zeros(num_envs, num_j, device=device)
        kd_glob = torch.zeros(num_envs, num_j, device=device)
        for ac in asset.actuators.values():
            ji = ac.joint_indices
            stiff = ac.stiffness.to(device)
            damp = ac.damping.to(device)
            if isinstance(ji, slice):
                kp_glob[:, ji] = stiff
                kd_glob[:, ji] = damp
            else:
                ji_t = torch.as_tensor(ji, device=device, dtype=torch.long).flatten()
                kp_glob[:, ji_t] = stiff
                kd_glob[:, ji_t] = damp
        kp0 = asset.data.default_joint_stiffness.to(device).clamp_min(1e-6)
        kd0 = asset.data.default_joint_damping.to(device).clamp_min(1e-6)
        kp_dev = kp_glob / kp0 - 1.0
        kd_dev = kd_glob / kd0 - 1.0
        for g, grp in enumerate(groups):
            if grp.numel() == 0:
                continue
            out[env_ids, 3 + g] = kp_dev[env_ids][:, grp].mean(dim=-1)
            out[env_ids, 6 + g] = kd_dev[env_ids][:, grp].mean(dim=-1)
    except Exception as e:
        _warn_priv_once("kp/kd", e)

    # --- base CoM offset (physx coms - cached default) --------------------
    try:
        coms = asset.root_physx_view.get_coms()[cpu_ids].to(device)  # [n, n_bodies, 7]
        cache = getattr(env, "_default_coms_cache", {})
        default_coms = None
        for (name, body_tuple), val in cache.items():
            if name == asset_cfg.name and base_idx in body_tuple:
                default_coms = val[cpu_ids].to(device)
                break
        if default_coms is not None:
            out[env_ids, 9:12] = coms[:, base_idx, 0:3] - default_coms[:, base_idx, 0:3]
        else:
            out[env_ids, 9:12] = 0.0
    except Exception as e:
        _warn_priv_once("com_offset", e)

    # --- base inertia scale deviation (physx inertias vs default) ---------
    try:
        inertias = asset.root_physx_view.get_inertias().to(device)  # [N, n_bodies, 9]
        default_I = asset.data.default_inertia.to(device)           # [N, n_bodies, 9]
        for k, d in enumerate((0, 4, 8)):
            out[env_ids, 12 + k] = (
                inertias[env_ids, base_idx, d] / default_I[env_ids, base_idx, d].clamp_min(1e-9) - 1.0
            )
    except Exception as e:
        _warn_priv_once("inertia", e)

    # --- action delay (per-env, normalised) -------------------------------
    try:
        term = idx["action_term"]
        if term is not None and hasattr(term, "_delay"):
            out[env_ids, 15] = term._delay[env_ids].float() / float(idx["max_delay"])
    except Exception as e:
        _warn_priv_once("action_delay", e)
