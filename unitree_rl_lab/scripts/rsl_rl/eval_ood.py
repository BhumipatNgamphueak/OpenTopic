"""OOD evaluation script — episode-level and per-trial metrics.

For TXL (multi-trial): reports per-trial survival and tracking to reveal
in-context adaptation across trials within one episode.  If TXL is working,
survival rate and tracking quality should *improve* from Trial 1 → Trial N
as the transformer accumulates context.

For MLP baseline (single-trial): reports standard episode-level metrics.

Usage:
    python scripts/rsl_rl/eval_ood.py \\
        --task Unitree-Go2-Velocity-TXL-OOD \\
        --checkpoint /path/to/model_XXXX.pt \\
        [--num_episodes 100] [--num_envs 50]
"""

"""Launch Isaac Sim first."""

import argparse
import json
import math
import os
import statistics

from isaaclab.app import AppLauncher
import cli_args  # isort: skip

parser = argparse.ArgumentParser(description="OOD evaluation for RSL-RL policy.")
parser.add_argument("--num_envs", type=int, default=50)
parser.add_argument("--num_episodes", type=int, default=100)
parser.add_argument("--task", type=str, default="Unitree-Go2-Velocity-TXL-OOD")
parser.add_argument(
    "--continue_past_fall", action="store_true",
    help="Keep training-equivalent termination *predicates* (bad_orientation "
         ">1.2 rad, base_contact >100 N) but treat them as TRIAL-level "
         "failures rather than EPISODE-level terminations. When a predicate "
         "fires mid-trial: record that trial as failed, pose-reset, advance "
         "to next trial, KV cache PERSISTS. Episode only ends when the "
         "assigned trial count is exhausted. Matches MuJoCo eval semantics.",
)
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--vel_x",   type=float, default=0.5,
                    help="Fixed forward velocity command [m/s] (default 0.5)")
parser.add_argument("--vel_y",   type=float, default=0.0,
                    help="Fixed lateral velocity command [m/s] (default 0.0)")
parser.add_argument("--vel_yaw", type=float, default=0.0,
                    help="Fixed yaw-rate command [rad/s] (default 0.0)")
parser.add_argument("--output_json", type=str, default=None,
                    help="Path to write structured JSON results. "
                         "If unset, falls back to <ckpt_dir>/ood_eval/results.json (gets overwritten on every run).")
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Everything below runs after the simulator is up."""

import gymnasium as gym
import torch

from rsl_rl.runners import OnPolicyRunner

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.parser_cfg import parse_env_cfg


def _tracking_exp(actual: torch.Tensor, cmd: torch.Tensor, std: float) -> torch.Tensor:
    return torch.exp(-torch.sum((actual - cmd) ** 2, dim=-1) / (std ** 2))


def _stats(lst):
    if not lst:
        return 0.0, 0.0
    return statistics.mean(lst), (statistics.stdev(lst) if len(lst) > 1 else 0.0)


def main():
    num_envs = args_cli.num_envs
    num_episodes_target = args_cli.num_episodes

    env_cfg = parse_env_cfg(
        args_cli.task,
        device=args_cli.device,
        num_envs=num_envs,
        use_fabric=not args_cli.disable_fabric,
        entry_point_key="play_env_cfg_entry_point",
    )
    agent_cfg: RslRlOnPolicyRunnerCfg = cli_args.parse_rsl_rl_cfg(args_cli.task, args_cli)

    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # Fix velocity command to a single point (degenerate range = constant command).
    # Matches MuJoCo eval which uses a fixed vx=0.5, vy=0, wz=0.
    vx, vy, vyaw = args_cli.vel_x, args_cli.vel_y, args_cli.vel_yaw
    env_cfg.commands.base_velocity.ranges.lin_vel_x = (vx,   vx)
    env_cfg.commands.base_velocity.ranges.lin_vel_y = (vy,   vy)
    env_cfg.commands.base_velocity.ranges.ang_vel_z = (vyaw, vyaw)

    # Continue-past-fall mode: bad_orientation / base_contact are kept as
    # predicates (we check them manually in the step loop) but disabled as
    # env-level terminations so they don't fire `dones` → no full env reset
    # → KV cache persists across trial failures. Only trial_count_complete
    # (=time_out) ends the episode now. See trials.force_trial_boundary.
    if args_cli.continue_past_fall:
        env_cfg.terminations.bad_orientation = None
        env_cfg.terminations.base_contact    = None
        print("[OOD-EVAL] continue_past_fall=True — termination predicates "
              "kept (1.2 rad / 100 N) but treated as trial-level failures.")

    print(f"[OOD-EVAL] Checkpoint : {resume_path}")
    print(f"[OOD-EVAL] Task       : {args_cli.task}")
    print(f"[OOD-EVAL] Envs       : {num_envs}  |  Target episodes: {num_episodes_target}")
    print(f"[OOD-EVAL] Vel cmd    : vx={vx:+.2f} m/s  vy={vy:+.2f} m/s  wz={vyaw:+.2f} rad/s")

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    runner.alg.policy.eval()
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    raw_env = env.unwrapped
    device  = raw_env.device

    # Detect multi-trial mode by checking termination terms.
    try:
        term_names = (
            raw_env.termination_manager.active_terms
            if hasattr(raw_env.termination_manager, "active_terms")
            else list(raw_env.termination_manager._terms.keys())
        )
        is_multi_trial = "trial_count_complete" in term_names
    except AttributeError:
        is_multi_trial = False

    mode_str = "Multi-trial / TXL" if is_multi_trial else "Single-trial / MLP baseline"
    print(f"[OOD-EVAL] Mode       : {mode_str}")
    print(f"\n[OOD-EVAL] Running evaluation …")
    print("-" * 65)

    # ── Episode-level accumulators ───────────────────────────────────────────
    episodes_done = 0
    success_count = 0
    fall_count    = 0

    ep_len_buf      = []
    lin_track_buf   = []
    ang_track_buf   = []
    track_error_buf = []

    ep_steps       = torch.zeros(num_envs, device=device)
    ep_lin_track   = torch.zeros(num_envs, device=device)
    ep_ang_track   = torch.zeros(num_envs, device=device)
    ep_track_error = torch.zeros(num_envs, device=device)

    # ── Per-trial accumulators (multi-trial mode only) ───────────────────────
    MAX_TRIALS = 15
    if is_multi_trial:
        # per_trial_completions[t] — list of (lin, ang, err, rew) for trials
        # that finished naturally at trial slot t (0-indexed).
        per_trial_completions = [[] for _ in range(MAX_TRIALS)]
        # per_trial_failures[t]   — number of falls that happened during trial t.
        per_trial_failures    = [0] * MAX_TRIALS

        ep_trial_idx         = torch.zeros(num_envs, dtype=torch.long, device=device)
        ep_trial_steps       = torch.zeros(num_envs, device=device)
        ep_trial_lin_track   = torch.zeros(num_envs, device=device)
        ep_trial_ang_track   = torch.zeros(num_envs, device=device)
        ep_trial_track_error = torch.zeros(num_envs, device=device)
        ep_trial_reward      = torch.zeros(num_envs, device=device)

    # Per-episode last-trial buffers (all modes — for Baseline = only trial)
    # reward/step normalises out the time difference: TXL trial≈15s, Baseline ep≈20s
    last_trial_reward_buf   = []
    last_trial_steps_buf    = []
    last_trial_survived_buf = []

    obs, _ = env.get_observations()

    ep_reward      = torch.zeros(num_envs, device=device)
    ep_reward_buf  = []

    # ── continue_past_fall: manual failure detection ─────────────────────────
    cpf_enabled = bool(args_cli.continue_past_fall) and is_multi_trial
    last_trial_failed = torch.zeros(num_envs, dtype=torch.bool, device=device)
    if cpf_enabled:
        from isaaclab.envs import mdp as _iso_mdp
        from isaaclab.managers import SceneEntityCfg as _SceneEntityCfg
        from unitree_rl_lab.tasks.locomotion.mdp.trials import force_trial_boundary
        _base_contact_cfg = _SceneEntityCfg("contact_forces", body_names="base")
        _base_contact_cfg.resolve(raw_env.scene)
        print("[OOD-EVAL] CPF: per-step predicates active "
              "(bad_orientation > 1.2 rad, base_contact > 100 N).")

    while episodes_done < num_episodes_target:
        with torch.no_grad():
            actions = policy(obs)
        obs, rewards, dones, infos = env.step(actions)
        ep_reward += rewards

        # ── Per-step metrics ─────────────────────────────────────────────────
        robot       = raw_env.scene["robot"]
        cmd         = raw_env.command_manager.get_command("base_velocity")
        v_xy_actual = robot.data.root_lin_vel_b[:, :2]
        wz_actual   = robot.data.root_ang_vel_b[:, 2:3]
        v_xy_cmd    = cmd[:, :2]
        wz_cmd      = cmd[:, 2:3]

        lin_track   = _tracking_exp(v_xy_actual, v_xy_cmd, std=math.sqrt(0.25))
        ang_track   = _tracking_exp(wz_actual,   wz_cmd,   std=math.sqrt(0.25))
        track_error = torch.norm(v_xy_actual - v_xy_cmd, dim=-1)

        ep_steps       += 1
        ep_lin_track   += lin_track
        ep_ang_track   += ang_track
        ep_track_error += track_error

        if is_multi_trial:
            ep_trial_steps       += 1
            ep_trial_lin_track   += lin_track
            ep_trial_ang_track   += ang_track
            ep_trial_track_error += track_error
            ep_trial_reward      += rewards

        # ── continue_past_fall: detect fall, force trial boundary ────────────
        # Mirrors MuJoCo's behavior: a trial that fails (bad_orientation or
        # base_contact) ends THAT TRIAL but not the episode. Pose-reset, then
        # next trial inherits the KV cache.
        if cpf_enabled:
            try:
                tilt_fail = _iso_mdp.bad_orientation(raw_env, limit_angle=1.2)
                contact_fail = _iso_mdp.illegal_contact(
                    raw_env, sensor_cfg=_base_contact_cfg, threshold=100.0,
                )
            except Exception:
                tilt_fail = torch.zeros(num_envs, dtype=torch.bool, device=device)
                contact_fail = torch.zeros_like(tilt_fail)
            fail_now = tilt_fail | contact_fail
            # Skip envs that already had a natural boundary this step (their
            # _trial_counter was just reset and pose-reset put them upright;
            # the predicates should be False anyway, but be defensive).
            already_boundary = raw_env._trial_boundary_this_step
            already_end      = raw_env._episode_should_end
            fail_now = fail_now & ~already_boundary & ~already_end
            fail_ids = fail_now.nonzero(as_tuple=False).flatten()
            if fail_ids.numel() > 0:
                # Record each failure into per_trial_failures BEFORE the
                # state is mutated by force_trial_boundary.
                for i in fail_ids.tolist():
                    t = min(int(ep_trial_idx[i].item()), MAX_TRIALS - 1)
                    per_trial_failures[t] += 1
                last_trial_failed[fail_ids] = True
                # Force the boundary: pose reset, trial_counter cleared,
                # _trials_done incremented, _trial_boundary_this_step set
                # (or _episode_should_end if this was the assigned final trial).
                force_trial_boundary(raw_env, fail_ids)

        # ── Trial boundary detection ─────────────────────────────────────────
        # _trial_boundary_this_step is True for envs that just completed a
        # mid-episode trial (robot is still alive, KV cache kept, pose reset).
        # This is NOT set for the final trial — that fires trial_count_complete
        # and is handled in the episode-completion block below.
        if is_multi_trial:
            try:
                boundary_ids = raw_env._trial_boundary_this_step.nonzero(
                    as_tuple=False
                ).flatten()
            except AttributeError:
                boundary_ids = torch.tensor([], dtype=torch.long, device=device)

            for i in boundary_ids.tolist():
                t     = min(int(ep_trial_idx[i].item()), MAX_TRIALS - 1)
                steps = max(int(ep_trial_steps[i].item()), 1)
                if cpf_enabled and bool(last_trial_failed[i]):
                    # This boundary was forced by a fall detected above.
                    # We've already incremented per_trial_failures[t]; do NOT
                    # also append a completion. Just advance trial state.
                    last_trial_failed[i] = False
                else:
                    per_trial_completions[t].append((
                        (ep_trial_lin_track[i]   / steps).item(),
                        (ep_trial_ang_track[i]   / steps).item(),
                        (ep_trial_track_error[i] / steps).item(),
                        ep_trial_reward[i].item(),
                        steps,
                    ))
                ep_trial_idx[i]          += 1
                ep_trial_steps[i]         = 0
                ep_trial_lin_track[i]     = 0
                ep_trial_ang_track[i]     = 0
                ep_trial_track_error[i]   = 0
                ep_trial_reward[i]        = 0

        # ── Episode completion ────────────────────────────────────────────────
        done_ids = dones.nonzero(as_tuple=False).flatten()
        if done_ids.numel() > 0 and episodes_done < num_episodes_target:
            time_outs = infos.get(
                "time_outs",
                torch.zeros(num_envs, dtype=torch.bool, device=device),
            )

            for i in done_ids.tolist():
                if episodes_done >= num_episodes_target:
                    break

                episodes_done += 1
                # Under CPF, bad_orientation / base_contact are disabled as
                # env-level terminations, so dones only fires for time_out /
                # trial_count_complete (both time_out=True).  Use the
                # ``last_trial_failed`` flag (set by force_trial_boundary
                # when the predicate fired in the last trial) instead.
                if cpf_enabled:
                    is_fall = bool(last_trial_failed[i])
                else:
                    is_fall = not bool(time_outs[i])

                if is_fall:
                    fall_count += 1
                    if is_multi_trial:
                        t          = min(int(ep_trial_idx[i].item()), MAX_TRIALS - 1)
                        trial_steps = max(int(ep_trial_steps[i].item()), 1)
                        # Skip increment under CPF — CPF already recorded
                        # this failure when force_trial_boundary fired above.
                        if not cpf_enabled:
                            per_trial_failures[t] += 1
                        last_trial_reward_buf.append(ep_trial_reward[i].item())
                        last_trial_steps_buf.append(trial_steps)
                        last_trial_survived_buf.append(False)
                    else:
                        ep_steps_i = max(int(ep_steps[i].item()), 1)
                        last_trial_reward_buf.append(ep_reward[i].item())
                        last_trial_steps_buf.append(ep_steps_i)
                        last_trial_survived_buf.append(False)
                else:
                    success_count += 1
                    if is_multi_trial:
                        # Capture the last trial's metrics at episode completion
                        # (final trial does not fire _trial_boundary_this_step).
                        t          = min(int(ep_trial_idx[i].item()), MAX_TRIALS - 1)
                        trial_steps = max(int(ep_trial_steps[i].item()), 1)
                        per_trial_completions[t].append((
                            (ep_trial_lin_track[i]   / trial_steps).item(),
                            (ep_trial_ang_track[i]   / trial_steps).item(),
                            (ep_trial_track_error[i] / trial_steps).item(),
                            ep_trial_reward[i].item(),
                            trial_steps,
                        ))
                        last_trial_reward_buf.append(ep_trial_reward[i].item())
                        last_trial_steps_buf.append(trial_steps)
                        last_trial_survived_buf.append(True)
                    else:
                        ep_steps_i = max(int(ep_steps[i].item()), 1)
                        last_trial_reward_buf.append(ep_reward[i].item())
                        last_trial_steps_buf.append(ep_steps_i)
                        last_trial_survived_buf.append(True)

                steps = int(ep_steps[i].item())
                ep_len_buf.append(steps)
                ep_reward_buf.append(ep_reward[i].item())
                lin_track_buf.append((ep_lin_track[i]   / max(steps, 1)).item())
                ang_track_buf.append((ep_ang_track[i]   / max(steps, 1)).item())
                track_error_buf.append((ep_track_error[i] / max(steps, 1)).item())

                if episodes_done % 10 == 0:
                    print(
                        f"  Episodes: {episodes_done:3d}/{num_episodes_target}"
                        f"  |  success: {success_count}/{episodes_done}"
                        f"  ({100*success_count/episodes_done:.1f}%)"
                    )

            # Reset accumulators for done envs
            ep_reward[done_ids]      = 0
            ep_steps[done_ids]       = 0
            ep_lin_track[done_ids]   = 0
            ep_ang_track[done_ids]   = 0
            ep_track_error[done_ids] = 0

            if is_multi_trial:
                ep_trial_idx[done_ids]         = 0
                ep_trial_steps[done_ids]        = 0
                ep_trial_lin_track[done_ids]    = 0
                ep_trial_ang_track[done_ids]    = 0
                ep_trial_track_error[done_ids]  = 0
                ep_trial_reward[done_ids]       = 0

            if cpf_enabled:
                last_trial_failed[done_ids] = False

    # ── Build output ─────────────────────────────────────────────────────────
    step_dt = raw_env.step_dt

    mean_ep_len, std_ep_len = _stats(ep_len_buf)
    mean_rew,    std_rew    = _stats(ep_reward_buf)
    mean_lin,    std_lin    = _stats(lin_track_buf)
    mean_ang,    std_ang    = _stats(ang_track_buf)
    mean_err,    std_err    = _stats(track_error_buf)
    mean_ep_s = mean_ep_len * step_dt
    std_ep_s  = std_ep_len  * step_dt

    lines = []
    lines.append("=" * 65)
    lines.append("  OOD EVALUATION RESULTS  (3× DR ranges)")
    lines.append("=" * 65)
    lines.append(f"  Checkpoint     : {os.path.basename(resume_path)}")
    lines.append(f"  Task           : {args_cli.task}")
    lines.append(f"  Mode           : {mode_str}")
    lines.append(f"  Vel command    : vx={vx:+.2f} m/s  vy={vy:+.2f} m/s  wz={vyaw:+.2f} rad/s")
    lines.append(f"  Total episodes : {num_episodes_target}")
    lines.append("-" * 65)
    lines.append(
        f"  Success rate   : {100*success_count/num_episodes_target:6.1f} %"
        f"  ({success_count}/{num_episodes_target} survived)"
    )
    lines.append(
        f"  Fall rate      : {100*fall_count/num_episodes_target:6.1f} %"
        f"  ({fall_count}/{num_episodes_target} fell)"
    )
    lines.append("-" * 65)
    lines.append(
        f"  Episode length : {mean_ep_s:6.2f} ± {std_ep_s:.2f} s"
        f"  ({mean_ep_len:.0f} ± {std_ep_len:.0f} steps)"
    )
    # ── Reward / step metrics ─────────────────────────────────────────────────
    # cum_rps  : total-episode reward / total-episode steps  (all 30 episodes)
    #            Normalises for episode-length differences (TXL multi-trial vs
    #            Baseline single-trial).  Fair "overall" comparison.
    # last_rps : last-trial reward / last-trial steps  (all 30, UNCONDITIONAL)
    #            WARNING: for failed episodes the "last trial" is the falling
    #            trial whose reward is near-zero or negative.  This drags the
    #            mean below cum_rps even when per-trial conditional survival looks
    #            good.  Use cond_last_rps for the true "after-adaptation" metric.
    # cond_last_rps : last-trial r/s for SURVIVING episodes only (conditional).
    #            This is the correct metric for "how well does TXL perform
    #            AFTER in-context adaptation?".  For Baseline = same as cum_rps
    #            (single trial, all survivors).
    cum_rps_buf  = [r / max(s, 1) for r, s in zip(ep_reward_buf, ep_len_buf)]
    last_rps_buf = [r / max(s, 1) for r, s in zip(last_trial_reward_buf,
                                                    last_trial_steps_buf)]
    cond_last_rps_buf = [r / max(s, 1) for r, s, ok in zip(
        last_trial_reward_buf, last_trial_steps_buf, last_trial_survived_buf) if ok]

    mean_cum_rps,  std_cum_rps  = _stats(cum_rps_buf)
    mean_last_rps, std_last_rps = _stats(last_rps_buf)
    mean_cond_rps, std_cond_rps = _stats(cond_last_rps_buf)
    mean_last,     std_last     = _stats(last_trial_reward_buf)
    n_surv = sum(last_trial_survived_buf)
    last_surv_pct = 100.0 * n_surv / len(last_trial_survived_buf) if last_trial_survived_buf else 0.0

    lines.append(f"  Cum. reward    : {mean_rew:+.1f} ± {std_rew:.1f}"
                 f"  ← use this as --isaac_*_1x / --isaac_*_2x")
    lines.append(f"  Cum. rew/step  : {mean_cum_rps:+.4f} ± {std_cum_rps:.4f}"
                 f"  ← normalized (fair cross-task compare)")
    lines.append(f"  Last-trial rew : {mean_last:+.1f} ± {std_last:.1f}"
                 f"  survival={last_surv_pct:.1f}%")
    lines.append(f"  Last-trial r/s : {mean_last_rps:+.4f} ± {std_last_rps:.4f}"
                 f"  ← UNCONDITIONAL all episodes (includes failed last trials)")
    lines.append(f"  Cond. last r/s : {mean_cond_rps:+.4f} ± {std_cond_rps:.4f}"
                 f"  ← survivors only N={n_surv} (true adapted performance)")
    lines.append(f"  Lin vel track  : {mean_lin:.4f} ± {std_lin:.4f}  (1.0 = perfect)")
    lines.append(f"  Ang vel track  : {mean_ang:.4f} ± {std_ang:.4f}  (1.0 = perfect)")
    lines.append(f"  Lin track err  : {mean_err:.4f} ± {std_err:.4f} m/s  (0.0 = perfect)")

    if is_multi_trial:
        lines.append("=" * 65)
        lines.append("  PER-TRIAL BREAKDOWN  (in-context adaptation test)")
        lines.append("  Survival↑ and TrackErr↓ across trials = TXL adapting")
        lines.append("-" * 65)
        lines.append(
            f"  {'Trial':>5}  {'Attempted':>9}  {'Completed':>9}  {'Survival%':>9}"
            f"  {'Rew/step':>9}  {'LinTrack':>8}  {'AngTrack':>8}  {'TrackErr':>8}"
        )
        lines.append("  " + "-" * 75)

        for t in range(MAX_TRIALS):
            n_comp      = len(per_trial_completions[t])
            n_fail      = per_trial_failures[t]
            n_attempted = n_comp + n_fail
            if n_attempted == 0:
                break

            survival_pct = 100.0 * n_comp / n_attempted
            if n_comp > 0:
                m_lin = statistics.mean(x[0] for x in per_trial_completions[t])
                m_ang = statistics.mean(x[1] for x in per_trial_completions[t])
                m_err = statistics.mean(x[2] for x in per_trial_completions[t])
                m_rps = statistics.mean(x[3] / max(x[4], 1) for x in per_trial_completions[t])
            else:
                m_lin = m_ang = m_err = m_rps = float("nan")

            lines.append(
                f"  {t+1:>5}  {n_attempted:>9}  {n_comp:>9}  {survival_pct:>8.1f}%"
                f"  {m_rps:>9.4f}  {m_lin:>8.4f}  {m_ang:>8.4f}  {m_err:>8.4f}"
            )

    lines.append("=" * 65)

    output = "\n".join(lines)
    print("\n" + output)

    # ── Save ─────────────────────────────────────────────────────────────────
    save_dir    = os.path.join(os.path.dirname(resume_path), "ood_eval")
    os.makedirs(save_dir, exist_ok=True)
    result_path = os.path.join(save_dir, "results.txt")
    with open(result_path, "w", encoding="utf-8") as f:
        f.write(output + "\n")
    print(f"\n[OOD-EVAL] Results saved to: {result_path}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    result_json = {
        "checkpoint":   os.path.basename(resume_path),
        "task":         args_cli.task,
        "mode":         mode_str,
        "is_multi_trial": is_multi_trial,
        "vel_cmd":      [vx, vy, vyaw],
        "num_episodes": num_episodes_target,
        "success_rate": success_count / num_episodes_target,
        "fall_rate":    fall_count    / num_episodes_target,
        "episode_length": {
            "mean_s": mean_ep_s, "std_s": std_ep_s,
            "mean_steps": mean_ep_len, "std_steps": std_ep_len,
        },
        "cum_reward":   {"mean": mean_rew,      "std": std_rew},
        "cum_rew_per_step": {"mean": mean_cum_rps, "std": std_cum_rps},
        "last_trial_reward": {
            "mean": mean_last, "std": std_last,
            "survival_pct": last_surv_pct,
        },
        "last_trial_rps_unconditional": {"mean": mean_last_rps, "std": std_last_rps},
        "last_trial_rps_conditional":   {
            "mean": mean_cond_rps, "std": std_cond_rps, "n_survivors": n_surv,
        },
        "lin_vel_track": {"mean": mean_lin, "std": std_lin},
        "ang_vel_track": {"mean": mean_ang, "std": std_ang},
        "lin_track_err": {"mean": mean_err, "std": std_err},
    }
    if is_multi_trial:
        trials_data = []
        for t in range(MAX_TRIALS):
            n_comp      = len(per_trial_completions[t])
            n_fail      = per_trial_failures[t]
            n_attempted = n_comp + n_fail
            if n_attempted == 0:
                break
            m_lin = m_ang = m_err = m_rps = None
            if n_comp > 0:
                m_lin = statistics.mean(x[0] for x in per_trial_completions[t])
                m_ang = statistics.mean(x[1] for x in per_trial_completions[t])
                m_err = statistics.mean(x[2] for x in per_trial_completions[t])
                m_rps = statistics.mean(x[3] / max(x[4], 1) for x in per_trial_completions[t])
            trials_data.append({
                "trial":         t + 1,
                "attempted":     n_attempted,
                "completed":     n_comp,
                "survival_rate": n_comp / n_attempted,
                "rew_per_step":  m_rps,
                "lin_track":     m_lin,
                "ang_track":     m_ang,
                "track_err":     m_err,
            })
        result_json["trials"] = trials_data

    # ── Raw per-episode arrays (preserved for downstream statistical analysis) ──
    # Lets us do bootstrap CIs, paired t-tests, histograms, etc. without re-running.
    result_json["raw"] = {
        "episode_reward":          ep_reward_buf,
        "episode_steps":           ep_len_buf,
        "episode_lin_track":       lin_track_buf,
        "episode_ang_track":       ang_track_buf,
        "episode_track_error":     track_error_buf,
        "last_trial_reward":       last_trial_reward_buf,
        "last_trial_steps":        last_trial_steps_buf,
        "last_trial_survived":     last_trial_survived_buf,
    }
    if is_multi_trial:
        # per_trial_completions[t] = list of (lin, ang, err, rew, steps) tuples for trials
        # that finished at slot t. Save as list-of-lists keyed by trial index.
        result_json["raw"]["per_trial_completions"] = [
            [list(x) for x in per_trial_completions[t]]
            for t in range(MAX_TRIALS) if per_trial_completions[t] or per_trial_failures[t]
        ]
        result_json["raw"]["per_trial_failures"] = [
            per_trial_failures[t]
            for t in range(MAX_TRIALS) if per_trial_completions[t] or per_trial_failures[t]
        ]

    if args_cli.output_json:
        json_path = args_cli.output_json
        os.makedirs(os.path.dirname(os.path.abspath(json_path)) or ".", exist_ok=True)
    else:
        json_path = os.path.join(save_dir, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result_json, f, indent=2)
    print(f"[OOD-EVAL] JSON saved to:    {json_path}")

    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
