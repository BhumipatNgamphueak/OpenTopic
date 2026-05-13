"""Resume-fixing patches for OnPolicyRunner.

Stock rsl_rl checkpoints save model + optimizer + obs-norm only. For TXL
this drops several pieces of training state that the env+policy actually
depend on, producing a policy collapse on resume. This module patches
``OnPolicyRunner.save`` / ``load`` to also persist:

* ``env.common_step_counter`` — drives the Phase-1/Phase-2 trial schedule
  in ``mdp/trials.py``. Reset to 0 on every env creation.
* ``command_manager`` velocity ranges — mutated by ``lin_vel_cmd_levels``
  curriculum. Stored on the env config object, lost on resume.

NOT saved (intentional, for fair comparison with the MLP baseline that
trains continuously and resets nothing):

* Terrain curriculum levels — owned by terrain_generator state.
* KV cache — depends on num_envs and is regenerated each rollout step
  by the policy itself.

State is stored in a sidecar ``<ckpt>_extra.pt`` next to each checkpoint
so we don't change the checkpoint dict schema (keeps existing tooling
and downstream analysis scripts working unchanged).

For checkpoints that pre-date this patch (no sidecar found), ``load``
falls back to: curriculum set to ``limit_ranges`` and
``common_step_counter = current_learning_iteration * num_steps_per_env``.
This is the best guess that prevents the policy from being stuck at the
floor curriculum during a resume.
"""

from __future__ import annotations

import os

import torch

from rsl_rl.runners.on_policy_runner import OnPolicyRunner


_ORIG_SAVE = OnPolicyRunner.save
_ORIG_LOAD = OnPolicyRunner.load


def _sidecar_path(ckpt_path: str) -> str:
    base, _ = os.path.splitext(ckpt_path)
    return base + "_extra.pt"


def _get_unwrapped_env(runner: OnPolicyRunner):
    env = getattr(runner, "env", None)
    if env is None:
        return None
    return getattr(env, "unwrapped", env)


def _snapshot_command_ranges(env) -> dict | None:
    try:
        cmd = env.command_manager.get_term("base_velocity")
        r = cmd.cfg.ranges
        return {
            "lin_vel_x": list(r.lin_vel_x),
            "lin_vel_y": list(r.lin_vel_y),
            "ang_vel_z": list(r.ang_vel_z),
        }
    except Exception:
        return None


def _restore_command_ranges(env, snap: dict) -> None:
    cmd = env.command_manager.get_term("base_velocity")
    r = cmd.cfg.ranges
    if "lin_vel_x" in snap:
        r.lin_vel_x = list(snap["lin_vel_x"])
    if "lin_vel_y" in snap:
        r.lin_vel_y = list(snap["lin_vel_y"])
    if "ang_vel_z" in snap:
        r.ang_vel_z = list(snap["ang_vel_z"])


def _restore_to_limit_ranges(env) -> dict | None:
    """Fallback for checkpoints saved before this patch existed."""
    try:
        cmd = env.command_manager.get_term("base_velocity")
        lim = cmd.cfg.limit_ranges
        cmd.cfg.ranges.lin_vel_x = list(lim.lin_vel_x)
        cmd.cfg.ranges.lin_vel_y = list(lim.lin_vel_y)
        cmd.cfg.ranges.ang_vel_z = list(lim.ang_vel_z)
        return _snapshot_command_ranges(env)
    except Exception as e:
        print(f"[runner_patches] limit-range fallback failed: {e}")
        return None


def _patched_save(self, path: str, infos=None):
    _ORIG_SAVE(self, path, infos=infos)
    env = _get_unwrapped_env(self)
    if env is None:
        return
    extras = {
        "common_step_counter": int(getattr(env, "common_step_counter", 0)),
        "command_ranges": _snapshot_command_ranges(env),
    }
    torch.save(extras, _sidecar_path(path))


def _patched_load(self, path: str, load_optimizer: bool = True):
    result = _ORIG_LOAD(self, path, load_optimizer=load_optimizer)

    env = _get_unwrapped_env(self)
    if env is None:
        return result

    sidecar = _sidecar_path(path)
    if os.path.exists(sidecar):
        extras = torch.load(sidecar, weights_only=False)
        step = int(extras.get("common_step_counter", 0))
        env.common_step_counter = step
        ranges = extras.get("command_ranges")
        if ranges:
            _restore_command_ranges(env, ranges)
        print(
            f"[runner_patches] restored common_step_counter={step}, "
            f"command_ranges={ranges}"
        )
        return result

    # Pre-patch checkpoint: no sidecar. Fall back to a sane resume state so
    # the policy isn't suddenly facing a floor curriculum it wasn't trained on.
    iter_idx = int(getattr(self, "current_learning_iteration", 0))
    num_steps = int(getattr(self, "num_steps_per_env", 128))
    env.common_step_counter = iter_idx * num_steps
    fallback_ranges = _restore_to_limit_ranges(env)
    print(
        f"[runner_patches] no sidecar at {sidecar} — fallback: "
        f"common_step_counter={env.common_step_counter} (iter*num_steps), "
        f"command_ranges={fallback_ranges} (limit_ranges)"
    )
    return result


OnPolicyRunner.save = _patched_save
OnPolicyRunner.load = _patched_load

print(
    "[unitree_rl_lab] Patched OnPolicyRunner.save/load to preserve "
    "curriculum command ranges + env step counter across resume"
)
