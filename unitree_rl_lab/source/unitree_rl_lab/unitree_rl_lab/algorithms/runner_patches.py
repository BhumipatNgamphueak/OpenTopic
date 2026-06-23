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


# ---------------------------------------------------------------------------
# Warm-start patch: load a pre-trained actor/critic from a different checkpoint
# (e.g. plain TXL-CPF) into a PG-TXL policy via strict=False.
# ---------------------------------------------------------------------------
# Usage: add  pretrain_actor_ckpt: <path>  to the agent train_cfg dict.
# Only the keys that are present in BOTH checkpoints are loaded (strict=False);
# new modules (teacher_encoder, terrain_encoder, aux_head, z_mean/z_std) keep
# their random init and are trained from the first iteration. The optimizer is
# reset so new modules start with clean moment estimates (no stale Adam state
# from the pre-trained modules leaks into the new ones).

_ORIG_RUNNER_INIT_WS = OnPolicyRunner.__init__


def _patched_runner_init_warmstart(self, env, train_cfg, log_dir=None, device="cpu"):
    pretrain_ckpt = train_cfg.pop("pretrain_actor_ckpt", None)
    # Pre-create the log directory before __init__ initialises SummaryWriter.
    # EventFileWriter defers the actual file-open to an async thread; that thread
    # calls io.open(filename, 'ab') which requires the directory to exist.
    # If makedirs inside EventFileWriter runs AFTER the thread fires (race), the
    # open fails with FileNotFoundError. Creating the dir here avoids the race.
    if log_dir is not None:
        os.makedirs(log_dir, exist_ok=True)
    _ORIG_RUNNER_INIT_WS(self, env, train_cfg, log_dir=log_dir, device=device)

    if not pretrain_ckpt:
        return
    if not os.path.isfile(pretrain_ckpt) and not os.path.isabs(pretrain_ckpt):
        # Relative paths are documented as repo-root-relative; the CWD is only
        # the repo root when launched via train.sh, so fall back explicitly.
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
        alt = os.path.join(repo_root, pretrain_ckpt)
        if os.path.isfile(alt):
            pretrain_ckpt = alt
    if not os.path.isfile(pretrain_ckpt):
        # Hard fail: silently training from scratch is known not to work for
        # PG-TXL, and a quiet warning here cost nothing but a wasted run.
        raise FileNotFoundError(
            f"[runner_patches] pretrain_actor_ckpt not found: {pretrain_ckpt} "
            f"(set pretrain_actor_ckpt='' to deliberately train from scratch)"
        )

    print(f"[runner_patches] Warm-starting actor from: {pretrain_ckpt}")
    data = torch.load(pretrain_ckpt, map_location=device, weights_only=False)
    # rsl_rl checkpoints store the model under "model_state_dict".
    ckpt_sd = data.get("model_state_dict", data)
    current_sd = self.alg.policy.state_dict()

    # A shape mismatch in ANY key of a top-level submodule (e.g. the PG-TXL
    # critic_head whose first Linear widens 256 -> 272) disqualifies the WHOLE
    # submodule: loading the surviving keys (bias, later layers) around a
    # random-init weight gives a half-pretrained, half-random module.
    bad_groups = {
        k.split(".")[0]
        for k, v in ckpt_sd.items()
        if k in current_sd and current_sd[k].shape != v.shape
    }

    matched, skipped_missing, skipped_shape = [], [], []
    load_sd = {}
    for k, v in ckpt_sd.items():
        if k not in current_sd:
            skipped_missing.append(k)
        elif k.split(".")[0] in bad_groups:
            skipped_shape.append(f"{k}: ckpt{tuple(v.shape)} vs model{tuple(current_sd[k].shape)}")
        else:
            load_sd[k] = v
            matched.append(k)

    self.alg.policy.load_state_dict(load_sd, strict=False)

    # Reset optimizer so new-module params get clean Adam state.
    self.alg.optimizer.state.clear()

    print(f"[runner_patches] Warm-start loaded {len(matched)} / {len(ckpt_sd)} keys.")
    if skipped_missing:
        print(f"[runner_patches]   New modules (random init): {len(skipped_missing)} keys")
    if skipped_shape:
        print(f"[runner_patches]   Shape mismatch (skipped): {skipped_shape[:4]}")


OnPolicyRunner.__init__ = _patched_runner_init_warmstart

print(
    "[unitree_rl_lab] Patched OnPolicyRunner.save/load to preserve "
    "curriculum command ranges + env step counter across resume; "
    "warm-start hook active (pretrain_actor_ckpt)."
)
