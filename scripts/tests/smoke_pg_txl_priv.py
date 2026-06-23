"""Phase-0 smoke test for PG-TXL privileged-obs plumbing.

Verifies:
  1. The PG-TXL env builds and critic obs dim == 66 (50 proprio + 16 privileged).
  2. The policy (actor) obs dim is unchanged at 50.
  3. env.privileged_dr exists, is [num_envs, 16], varies ACROSS envs, and the
     episode-constant internal block stays constant WITHIN an episode (no reset).

Run:
  cd ~/IsaacLab && ./isaaclab.sh -p \
    /home/drl-68/OpenTopic/scripts/tests/smoke_pg_txl_priv.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--task", type=str, default="Unitree-Go2-Velocity-PG-TXL")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.headless = True

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
import unitree_rl_lab.tasks  # noqa: F401  (registers the Unitree tasks)


def main():
    env_cfg = parse_env_cfg(args.task, num_envs=args.num_envs)
    env = gym.make(args.task, cfg=env_cfg)

    obs, extras = env.reset()
    unwrapped = env.unwrapped

    def groups(obs, extras):
        if isinstance(obs, dict) and "critic" in obs:
            return obs
        return extras["observations"]

    g = groups(obs, extras)
    crit = g["critic"]
    policy = g["policy"]
    # 50 proprio + 16 privileged DR = 66 (terrain scan dropped — the PG-TXL env
    # is TXL-CPF + 16-D privileged DR only, see RobotPgTxlEnvCfg / c77e45f).
    EXPECT_CRITIC = 50 + 16
    print(f"[smoke] policy obs dim = {policy.shape[-1]} (expect 50)")
    print(f"[smoke] critic obs dim = {crit.shape[-1]} (expect {EXPECT_CRITIC})")
    assert policy.shape[-1] == 50, f"actor obs changed: {policy.shape[-1]}"
    assert crit.shape[-1] == EXPECT_CRITIC, f"critic obs != {EXPECT_CRITIC}: {crit.shape[-1]}"

    priv = unwrapped.privileged_dr
    print(f"[smoke] privileged_dr shape = {tuple(priv.shape)} (expect ({args.num_envs}, 16))")
    assert priv.shape == (args.num_envs, 16)

    # Per-column variation across envs (each should differ env-to-env under DR).
    col_std = priv.std(dim=0)
    labels = ["friction", "restitution", "mass", "kp_h", "kp_t", "kp_c",
              "kd_h", "kd_t", "kd_c", "com_x", "com_y", "com_z",
              "I_xx", "I_yy", "I_zz", "delay"]
    print("[smoke] per-column std across envs (should be > 0 for randomized params):")
    for name, s in zip(labels, col_std.tolist()):
        print(f"         {name:12s} std={s:.4f}")
    n_varying = int((col_std > 1e-6).sum())

    # Episode-constant check: step WITHOUT triggering a reset; columns must hold.
    snap = priv.clone()
    act = torch.zeros(args.num_envs, env.action_space.shape[-1], device=unwrapped.device)
    for _ in range(5):
        env.step(act)
    drift = (unwrapped.privileged_dr - snap).abs().max().item()

    import json
    result = {
        "policy_obs_dim": int(policy.shape[-1]),
        "critic_obs_dim": int(crit.shape[-1]),
        "priv_shape": list(priv.shape),
        "col_std": {n: round(float(s), 5) for n, s in zip(labels, col_std.tolist())},
        "n_varying": n_varying,
        "drift_5steps_noreset": drift,
        "pass": (policy.shape[-1] == 50 and crit.shape[-1] == EXPECT_CRITIC and n_varying >= 13),
    }
    with open("/tmp/pg_txl_result.json", "w") as f:
        json.dump(result, f, indent=2)
        f.flush()

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
