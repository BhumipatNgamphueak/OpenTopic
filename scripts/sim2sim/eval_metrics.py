"""
eval_metrics.py — 4-Condition Sim2Sim Experiment (100 episodes per condition)

4 test conditions (slides 23-25):
  Cond 1 : 1× DR in Isaac Lab   — user provides reference reward from training logs
  Cond 2 : 2× DR in Isaac Lab   — user provides reference reward from OOD eval logs
  Cond 3 : 1× DR in MuJoCo     — this script runs 100 episodes at dr_scale=1.0
  Cond 4 : 2× DR in MuJoCo     — this script runs 100 episodes at dr_scale=2.0

Fair test design (same total episode time for Baseline and TXL):
  Baseline : N_trials × trial_length_s   (full reset between trials — no memory)
  TXL      : N_trials × trial_length_s   (pose reset only, KV cache persists)
  trial_length_s = 15 s  matches training Phase-2 tau (velocity_env_cfg.py).

  N_trials default = args.num_trials (e.g. 3).  When --random_trial_schedule
  is set, N_trials is resampled each episode to match Isaac training:
      u ~ Uniform(0, U_max);  N_trials = floor(u/tau) + 1
  With Phase-2 defaults (tau=15s, U_max=135s) this yields N_trials uniform on
  {1,…,9}.  The same draw is shared between baseline_1x and txl_1x (and 2× DR
  likewise) so the comparison stays paired.

TXL adaptation check (matching training):
  DR is held FIXED across all trials within one episode (same as training).
  KV cache persists across trials so the policy can adapt.
  Per-trial reward is reported → adaptation gain = (trial_N - trial_1) / trial_1.

Usage:
    python scripts/sim2sim/eval_metrics.py \\
        --baseline_ckpt logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt \\
        --txl_ckpt      logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt \\
        --num_episodes  100 \\
        --num_trials    3 \\
        --trial_length_s 15.0 \\
        --isaac_baseline_1x 3000.0 \\
        --isaac_baseline_2x 2400.0 \\
        --isaac_txl_1x      3200.0 \\
        --isaac_txl_2x      2800.0 \\
        --output report.txt --seed 42
"""

import argparse
import collections
import datetime
import json
import math
import os
import sys

import numpy as np
import torch
import mujoco

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import sim2sim_go2 as s2s

# ── Evaluation constants ──────────────────────────────────────────────────────
T_SUCCESS_S           = 10.0   # survival window, slide 23
FOOT_CLEARANCE_TARGET = 0.05   # m above ground (target swing foot height)
TROT_A = np.array([1., 0., 0., 1.])   # ideal trot phase A: FL + RR
TROT_B = np.array([0., 1., 1., 0.])   # ideal trot phase B: FR + RL


# ── Per-step metric helpers ───────────────────────────────────────────────────

def _foot_lin_vel(d):
    vels = np.zeros((4, 3))
    for fi in range(4):
        vels[fi] = d.cvel[s2s.LEG_BODY_IDS[fi][2], 3:6]
    return vels


def _gait_adherence(contacts):
    c = np.array(contacts, dtype=np.float64)
    err = min(np.sum((TROT_A - c) ** 2), np.sum((TROT_B - c) ** 2))
    return float(np.exp(-err))


def _clearance_error(d, contacts, foot_radius):
    target_z = foot_radius + FOOT_CLEARANCE_TARGET
    fv = _foot_lin_vel(d)
    total = 0.0
    for fi in range(4):
        if contacts[fi] < 0.5:
            fz  = float(d.geom_xpos[s2s.FOOT_GEOM_IDS[fi], 2])
            vxy = float(np.linalg.norm(fv[fi, :2]))
            total += (target_z - fz) ** 2 * vxy
    return total


def _slip(contacts, prev_contacts, d):
    fv = _foot_lin_vel(d)
    total = 0.0
    for fi in range(4):
        if contacts[fi] > 0.5 and prev_contacts[fi] < 0.5:
            total += float(np.linalg.norm(fv[fi]))
    return total


def _smoothness(action_dq):
    if len(action_dq) < 3:
        return 0.0
    a, b, c = list(action_dq)[0], list(action_dq)[1], list(action_dq)[2]
    return float(np.sum((a - 2.0 * b + c) ** 2))


def _contact_sym(contact_hist):
    if len(contact_hist) < 4:
        return 0.0
    c  = np.array(contact_hist)
    g1 = (c[:, 0] + c[:, 3]) > 0.5
    g2 = (c[:, 1] + c[:, 2]) > 0.5
    return float((g1 != g2).mean())


def _stride_var(events, cmd_dir):
    per_foot  = [[] for _ in range(4)]
    last_xy   = [None] * 4
    for fi, bxy in events:
        if last_xy[fi] is not None:
            per_foot[fi].append(abs(float(np.dot(bxy - last_xy[fi], cmd_dir))))
        last_xy[fi] = bxy
    all_s = [s for foot in per_foot for s in foot]
    return float(np.var(all_s)) if len(all_s) >= 2 else 0.0


# ── Single-trial episode inner loop with metric collection ───────────────────

def _run_trial_metrics(m, d, policy, method, device,
                       joint_perm, inv_joint_perm,
                       vel_cmd, trial_max_steps,
                       last_action, action_buf,
                       step_in_trial, trial_idx,
                       foot_radius, rs,
                       push_scheduler=None, global_step_offset=0):
    """Run one trial; collect per-step metrics. Returns (trial_result_dict, last_action).

    push_scheduler    : PushScheduler instance (or None); receives global step index.
    global_step_offset: total steps completed in prior trials this episode.
    """

    action_dq      = collections.deque(maxlen=3)
    contacts_hist  = []
    vel_rmse_list  = []
    base_z_list    = []
    gait_adh_list  = []
    clear_err_list = []
    smooth_list    = []
    torques_all    = []
    contact_events = []
    prev_contacts  = np.zeros(4)
    slip_total, slip_events = 0.0, 0
    cum_reward     = 0.0
    fwd_integrated = 0.0       # integrated body-frame forward velocity [m]
    done_reason    = "timeout"
    step           = 0

    with torch.no_grad():
        while True:
            if method == "txl":
                obs_np = s2s.get_obs_txl(d, vel_cmd, joint_perm, last_action,
                                         step, trial_max_steps,
                                         is_trial_boundary=(trial_idx > 0 and step == 0),
                                         apply_obs_noise=True)
            else:
                obs_np = s2s.get_obs_baseline(d, vel_cmd, joint_perm, last_action,
                                              apply_obs_noise=True)

            obs_t    = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            action_t = policy.act_inference(obs_t) if method == "txl" else policy(obs_t)
            action_np   = action_t.squeeze(0).cpu().numpy()
            last_action  = action_np.copy()
            action_buf.appendleft(action_np.copy())

            d.ctrl[:] = s2s.compute_target_q(action_buf[-1], inv_joint_perm)
            for _ in range(s2s.DECIMATION):
                s2s.update_torque_speed_limits(m, d)
                mujoco.mj_step(m, d)

            if push_scheduler is not None:
                push_scheduler.step(d, global_step_offset + step)

            tau    = d.actuator_force.copy()
            reward = s2s.compute_step_reward(m, d, vel_cmd, action_np, tau, rs)
            cum_reward += reward

            # ── metrics ──────────────────────────────────────────────────────
            contacts = s2s.get_foot_contacts(m, d)
            R        = d.xmat[s2s.BASE_BODY_ID].reshape(3, 3)
            lv_b     = R.T @ d.qvel[0:3]
            base_xy  = np.array([d.qpos[0], d.qpos[1]])

            fwd_integrated += lv_b[0] * s2s.POLICY_DT  # body-frame forward distance

            rmse = math.sqrt((vel_cmd[0] - lv_b[0])**2 + (vel_cmd[1] - lv_b[1])**2)
            vel_rmse_list.append(rmse)
            base_z_list.append(float(d.qpos[2]))
            gait_adh_list.append(_gait_adherence(contacts))
            clear_err_list.append(_clearance_error(d, contacts, foot_radius))
            contacts_hist.append(contacts.copy())
            torques_all.append(tau.copy())

            action_dq.appendleft(action_np.copy())
            if step >= 2:
                smooth_list.append(_smoothness(action_dq))

            sl = _slip(contacts, prev_contacts, d)
            if sl > 0:
                slip_total  += sl
                slip_events += 1
            for fi in range(4):
                if contacts[fi] > 0.5 and prev_contacts[fi] < 0.5:
                    contact_events.append((fi, base_xy.copy()))

            prev_contacts = contacts.copy()
            step += 1
            done, done_reason = s2s.is_done(m, d, step, trial_max_steps)
            if done:
                break

    tau_arr = np.array(torques_all)
    cmd_dir = np.array([vel_cmd[0], vel_cmd[1]])
    spd = float(np.linalg.norm(cmd_dir))
    cmd_dir = cmd_dir / spd if spd > 1e-6 else np.array([1.0, 0.0])

    survived = (done_reason == "timeout")

    return {
        "n_steps":    step,
        "survived":   survived,
        "reason":     done_reason,
        "reward":     cum_reward,
        "vel_rmse":   float(np.mean(vel_rmse_list))   if vel_rmse_list   else 9.99,
        "fwd_disp":   fwd_integrated,
        "gait_adh":   float(np.mean(gait_adh_list))   if gait_adh_list   else 0.0,
        "clear_err":  float(np.mean(clear_err_list))  if clear_err_list  else 0.0,
        "slip_rate":  slip_total / slip_events          if slip_events > 0 else 0.0,
        "smoothness": float(np.mean(smooth_list))      if smooth_list     else 0.0,
        "base_z_var": float(np.var(base_z_list))       if len(base_z_list) > 1 else 0.0,
        "contact_sym":_contact_sym(contacts_hist),
        "stride_var": _stride_var(contact_events, cmd_dir),
        "jtorque_var":float(np.mean(np.var(tau_arr, axis=0))) if len(tau_arr) > 1 else 0.0,
    }, last_action


# ── Full episode runner (1 or N trials) ──────────────────────────────────────

def run_episode(m, d, policy, method, device,
                joint_perm, inv_joint_perm,
                vel_cmd, trial_max_steps,
                spawn_h, dr, foot_radius,
                num_trials, T_success_steps):
    """Run one episode: num_trials rounds of trial_max_steps each.

    DR is sampled ONCE per episode and held fixed across all trials (same
    physics for every round — lets TXL demonstrate in-context adaptation).

    Baseline: full reset (action buffer + RewardState) between every round.
              Each round is a fresh start — no memory, no carry-over.
    TXL:      pose resets between rounds but KV cache persists.
              Accumulated context lets the policy adapt to the fixed DR.

    Both methods see the same DR for num_trials × trial_max_steps total,
    making per-trial rewards directly comparable.
    """
    params = dr.sample()
    dr.apply(params)
    dr.apply_forces(d, params)
    delay  = params["delay_steps"]
    push   = s2s.PushScheduler(params["push_vel_range"])
    mujoco.mj_forward(m, d)

    if method == "txl":
        policy.actor_backbone.reset_context(1, torch.device(device), torch.float32)

    null_action = np.zeros(12, dtype=np.float32)

    def _fresh_bufs():
        buf = collections.deque([null_action.copy()] * (delay + 1), maxlen=delay + 1)
        return buf, np.zeros(12, dtype=np.float32), s2s.RewardState()

    action_buf, last_action, rs = _fresh_bufs()

    per_trial   = []
    step_offset = 0

    for trial_idx in range(num_trials):
        # Baseline: full reset between every trial (no memory — fresh episode)
        # TXL: only pose resets; action_buf and last_action carry over (as in training)
        if method == "baseline" and trial_idx > 0:
            action_buf, last_action, rs = _fresh_bufs()

        # Isaac-aligned trial reset: ±1.0 rad/s joint-velocity noise on every
        # reset (mid-episode trial boundaries fire reset_joints_by_scale with
        # velocity_range=(-1.0, 1.0); episode-reset uses the same range).
        s2s._reset_pose(m, d, spawn_h, randomize=False,
                        joint_vel_range=(-1.0, 1.0))
        if method == "txl":
            rs.reset()   # TXL resets foot timers at pose reset (like trial_step_hook)
        mujoco.mj_forward(m, d)

        trial_res, last_action = _run_trial_metrics(
            m, d, policy, method, device,
            joint_perm, inv_joint_perm,
            vel_cmd, trial_max_steps,
            last_action, action_buf,
            step_offset, trial_idx,
            foot_radius, rs,
            push_scheduler=push, global_step_offset=step_offset,
        )
        per_trial.append(trial_res)
        step_offset += trial_res["n_steps"]
        # Always continue — all num_trials trials run regardless of falls so
        # every episode contributes to every trial's survival count (n = num_episodes).

    dr.clear_forces(d)

    # Aggregate across trials
    total_steps  = sum(t["n_steps"] for t in per_trial)
    total_reward = sum(t["reward"]  for t in per_trial)
    # Episode "survived" = survived the last trial (T5); same metric as fig5 last_surv.
    ep_survived  = per_trial[-1]["survived"]

    # Average behavior metrics over trials
    def _avg(key): return float(np.mean([t[key] for t in per_trial]))

    # Episode outcome
    surv_trials = sum(1 for t in per_trial if t["survived"])
    partial = (surv_trials > 0) and (not ep_survived)
    outcome = "success" if ep_survived else ("partial" if partial else "fail")

    return {
        "n_steps":    total_steps,
        "n_trials":   len(per_trial),
        "survived":   ep_survived,
        "outcome":    outcome,
        "reward":     total_reward,
        "vel_rmse":   _avg("vel_rmse"),
        "fwd_disp":   _avg("fwd_disp"),
        "gait_adh":   _avg("gait_adh"),
        "clear_err":  _avg("clear_err"),
        "slip_rate":  _avg("slip_rate"),
        "smoothness": _avg("smoothness"),
        "base_z_var": _avg("base_z_var"),
        "contact_sym":_avg("contact_sym"),
        "stride_var": _avg("stride_var"),
        "jtorque_var":_avg("jtorque_var"),
        # TXL adaptation: per-trial rewards / survival / step-counts (lists)
        # n_steps per trial captures alive-duration even when the trial failed
        # mid-way; lets us separate "fell at step 50" from "fell at step 700".
        "trial_rewards": [t["reward"] for t in per_trial],
        "trial_survived":[t["survived"] for t in per_trial],
        "trial_n_steps": [t["n_steps"] for t in per_trial],
    }


# ── Condition runner ──────────────────────────────────────────────────────────

def run_condition(m, d, policy, method, device,
                  joint_perm, inv_joint_perm, vel_cmd,
                  trial_max_steps, spawn_h, dr, foot_radius,
                  n_ep, T_success_steps, num_trials, label, seed,
                  random_schedule=False, budget_max_s=135.0,
                  trial_length_s=15.0, trial_length_s_range=None):
    """Run n_ep episodes for one condition. Returns list of episode result dicts.

    Trial-schedule semantics (must mirror training to keep the eval in-distribution):

    * ``random_schedule=False`` — fixed (num_trials, tau).  Legacy mode.
    * ``random_schedule=True, trial_length_s_range=None`` — Phase-1 / Phase-2
      style: tau is fixed at ``trial_length_s``; u ~ Uniform(0, budget_max_s);
      num_trials = floor(u/tau) + 1.
    * ``random_schedule=True, trial_length_s_range=(lo, hi)`` — TXL-Random style:
      tau ~ Uniform(lo, hi) PER episode AND u ~ Uniform(0, budget_max_s) PER
      episode; num_trials = floor(u/tau) + 1.  Each episode's trials all share
      the same sampled tau (matches ``mdp/trials.py``: trial_length_steps_tensor
      is per-env per-reset, then held constant inside the episode).

    Per-episode draws use a dedicated RNG seeded off ``seed``, so paired
    baseline/TXL conditions see the same sequence.  The global np.random
    stream used by DR is untouched.
    """
    np.random.seed(seed)
    trial_rng = np.random.RandomState(seed + 12345)
    if random_schedule:
        if trial_length_s_range is not None:
            lo, hi = trial_length_s_range
            tau_max_floor = int(np.floor(budget_max_s / lo)) + 1
            print(f"\n  [{label}]  {n_ep} episodes × random tau"
                  f"~Uniform({lo:.0f},{hi:.0f})s, U_max={budget_max_s:.0f}s "
                  f"(num_trials up to {tau_max_floor}) …", flush=True)
        else:
            max_trials = int(np.floor(budget_max_s / trial_length_s)) + 1
            print(f"\n  [{label}]  {n_ep} episodes × random num_trials "
                  f"(uniform on {{1,…,{max_trials}}}, tau={trial_length_s:.0f}s, "
                  f"U_max={budget_max_s:.0f}s) "
                  f"× {trial_max_steps} steps/trial …", flush=True)
    else:
        print(f"\n  [{label}]  {n_ep} episodes × {num_trials} trial(s) "
              f"× {trial_max_steps} steps/trial …", flush=True)
    results = []
    for ep in range(n_ep):
        if random_schedule:
            if trial_length_s_range is not None:
                tau_ep = float(trial_rng.uniform(*trial_length_s_range))
            else:
                tau_ep = float(trial_length_s)
            u = float(trial_rng.uniform(0.0, budget_max_s))
            ep_num_trials = int(np.floor(u / tau_ep)) + 1
            trial_max_steps_ep = max(1, int(round(tau_ep / s2s.POLICY_DT)))
        else:
            ep_num_trials = num_trials
            trial_max_steps_ep = trial_max_steps
            tau_ep = trial_max_steps_ep * s2s.POLICY_DT
        r = run_episode(m, d, policy, method, device,
                        joint_perm, inv_joint_perm, vel_cmd,
                        trial_max_steps_ep, spawn_h, dr, foot_radius,
                        ep_num_trials, T_success_steps)
        r["tau_s"] = tau_ep
        results.append(r)
        sr  = sum(x["survived"] for x in results) / len(results) * 100
        rmu = float(np.mean([x["reward"] for x in results]))
        if random_schedule:
            extra = (f" n_tr={ep_num_trials} tau={tau_ep:.1f}s"
                     if trial_length_s_range is not None
                     else f" n_tr={ep_num_trials}")
        else:
            extra = ""
        print(f"    ep {ep+1:3d}/{n_ep}{extra}  survival={sr:.0f}%  "
              f"reward={rmu:+.1f}  rmse={results[-1]['vel_rmse']:.3f}", flush=True)
    return results


def _agg(results, key):
    vals = [r[key] for r in results]
    return float(np.mean(vals)), float(np.std(vals))


# ── JSON writer ───────────────────────────────────────────────────────────────

def write_json(cond_results: dict, args, episode_length_s, out_path):
    """Write structured JSON alongside the .txt report for easy plotting."""

    _RAW_KEYS = ["reward", "vel_rmse", "fwd_disp", "gait_adh", "clear_err",
                 "slip_rate", "smoothness", "base_z_var", "contact_sym",
                 "stride_var", "jtorque_var"]

    def _cond_summary(results):
        n_trials = max(len(r["trial_rewards"]) for r in results)
        per_trial_survival, per_trial_reward = [], []
        for t in range(n_trials):
            eps = [r for r in results if len(r["trial_rewards"]) > t]
            per_trial_survival.append(sum(r["trial_survived"][t] for r in eps) / len(eps))
            per_trial_reward.append(float(np.mean([r["trial_rewards"][t] for r in eps])))
        metrics = {}
        for key in _RAW_KEYS:
            mu, sd = _agg(results, key)
            metrics[key] = {"mean": mu, "std": sd}
        # ── Raw per-episode arrays (for bootstrap CIs, t-tests, histograms) ───
        raw = {
            "episode_survived": [bool(r["survived"]) for r in results],
            "episode_outcome":  [r["outcome"]        for r in results],
            "episode_n_steps":  [r["n_steps"]        for r in results],
            "episode_n_trials": [int(r["n_trials"])  for r in results],
            "episode_tau_s":    [float(r.get("tau_s", 0.0)) for r in results],
            "trial_rewards":    [r["trial_rewards"]  for r in results],
            "trial_survived":   [r["trial_survived"] for r in results],
            "trial_n_steps":    [r.get("trial_n_steps", []) for r in results],
        }
        for key in _RAW_KEYS:
            raw[f"episode_{key}"] = [float(r[key]) for r in results]
        return {
            "n_episodes":           len(results),
            "survival_rate":        sum(r["survived"] for r in results) / len(results),
            "per_trial_survival":   per_trial_survival,
            "per_trial_reward_mean": per_trial_reward,
            **metrics,
            "raw":                   raw,
        }

    data = {
        "generated":       datetime.datetime.now().isoformat(),
        "vel_cmd":         [args.vel_x, args.vel_y, args.vel_yaw],
        "num_episodes":    args.num_episodes,
        "num_trials":      args.num_trials,
        "trial_length_s":  args.trial_length_s,
        "episode_length_s": episode_length_s,
        "random_trial_schedule":   bool(getattr(args, "random_trial_schedule", False)),
        "adaptation_budget_s_max": float(getattr(args, "adaptation_budget_s_max", 0.0)),
        "trial_length_s_range":    (list(args.trial_length_s_range)
                                    if getattr(args, "trial_length_s_range", None)
                                    else None),
        "seed":            args.seed,
        "conditions":      {k: _cond_summary(v) for k, v in cond_results.items()},
    }

    with open(out_path, "w") as f:
        json.dump(data, f, indent=2)
    print(f"[json]   → {os.path.abspath(out_path)}")


# ── Report writer ─────────────────────────────────────────────────────────────

def _pf(val, thr, above=True):
    ok = val >= thr if above else val <= thr
    return "PASS" if ok else "FAIL"


def write_report(cond_results: dict, args, episode_length_s, out_path):
    """Write the full .txt report covering slides 23, 24, 25."""
    W = 78
    lines = []

    def hdr(t=""):
        lines.append("=" * W)
        if t:
            lines.append(f"  {t}")
            lines.append("=" * W)

    def sec(t):
        lines.append("")
        lines.append("-" * W)
        lines.append(f"  {t}")
        lines.append("-" * W)

    # ── Condition keys and labels ─────────────────────────────────────────────
    # Slide 24 uses: cond3 (MuJoCo 1×) and cond4 (MuJoCo 2×)
    # Cond1/Cond2 are Isaac Lab references (user-provided scalars, no episodes).
    has_baseline = "baseline_1x" in cond_results
    has_txl = "txl_1x" in cond_results

    mujoco_conds = []
    if has_baseline:
        mujoco_conds += ["baseline_1x", "baseline_2x"]
    if has_txl:
        mujoco_conds += ["txl_1x", "txl_2x"]

    LABELS = {
        "baseline_1x": "Baseline 1×DR",
        "baseline_2x": "Baseline 2×DR",
        "txl_1x":      "TXL     1×DR",
        "txl_2x":      "TXL     2×DR",
    }

    # ── Header ────────────────────────────────────────────────────────────────
    hdr("Sim2Sim Evaluation Report — GO2 Locomotion  (OpenTopic)")
    lines.append(f"  Generated        : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append(f"  Episodes/cond    : {args.num_episodes}")
    lines.append(f"  T_success        : {T_SUCCESS_S:.0f} s  "
                 f"({int(T_SUCCESS_S/s2s.POLICY_DT)} steps/trial)")
    if getattr(args, "random_trial_schedule", False):
        max_tr = int(np.floor(args.adaptation_budget_s_max / args.trial_length_s)) + 1
        lines.append(f"  Episode length   : ≤ {episode_length_s:.0f} s  "
                     f"(random schedule: num_trials~Uniform{{1..{max_tr}}} × "
                     f"{args.trial_length_s:.0f}s each; tau={args.trial_length_s:.0f}s, "
                     f"U_max={args.adaptation_budget_s_max:.0f}s)")
    else:
        lines.append(f"  Episode length   : {episode_length_s:.0f} s  "
                     f"({args.num_trials} trials × {args.trial_length_s:.0f}s each)")
    lines.append(f"  Baseline resets  : full reset each trial (no memory — fair baseline)")
    lines.append(f"  TXL resets       : pose only — KV cache persists (in-context adaptation)")
    lines.append(f"  Vel command      : vx={args.vel_x:+.2f} m/s  vy={args.vel_y:+.2f}  wz={args.vel_yaw:+.2f}")
    lines.append(f"  Seed             : {args.seed}")
    lines.append("")
    lines.append("  4 TEST CONDITIONS:")
    lines.append("    Cond 1 — 1× DR in Isaac Lab   (reference, user-provided)")
    lines.append("    Cond 2 — 2× DR in Isaac Lab   (reference, user-provided)")
    lines.append("    Cond 3 — 1× DR in MuJoCo      (this script, dr_scale=1.0)")
    lines.append("    Cond 4 — 2× DR in MuJoCo      (this script, dr_scale=2.0)")
    lines.append("")
    lines.append("  Isaac Lab reference rewards:")
    for method in ["Baseline", "TXL"]:
        mk = method.lower()
        r1 = getattr(args, f"isaac_{mk}_1x", None)
        r2 = getattr(args, f"isaac_{mk}_2x", None)
        lines.append(f"    {method:<8}  Cond1 (1×DR)={r1 or 'N/A':>10}  "
                     f"Cond2 (2×DR)={r2 or 'N/A':>10}")
    lines.append("=" * W)

    # ── Slide 23: Task Success ─────────────────────────────────────────────────
    sec("SLIDE 23 — TASK SUCCESS CRITERIA")
    lines.append(f"  Survival window T = {T_SUCCESS_S:.0f} s  |  RMSE threshold < 0.30 m/s")
    lines.append(f"  Episode survival counts Cond 3 and 4 (MuJoCo) only.")
    lines.append("")

    col_w = 20
    cond_labels = [LABELS[k] for k in mujoco_conds]
    lines.append(f"  {'Metric':<{col_w}}" +
                 "".join(f"{lb:>18}" for lb in cond_labels))
    lines.append(f"  {'-'*col_w}" + "".join(["  " + "-"*16] * len(mujoco_conds)))

    # Survival rate
    sr_vals = []
    for k in mujoco_conds:
        res = cond_results[k]
        sr  = sum(r["survived"] for r in res) / len(res) * 100
        sr_vals.append(f"{sr:.1f}%  {_pf(sr,80)}")
    lines.append(f"  {'Survival (≥80%)':<{col_w}}" +
                 "".join(f"{v:>18}" for v in sr_vals))

    # Velocity tracking RMSE
    rmse_vals = []
    for k in mujoco_conds:
        mu, _ = _agg(cond_results[k], "vel_rmse")
        rmse_vals.append(f"{mu:.3f}  {_pf(mu,0.30,above=False)}")
    lines.append(f"  {'Vel RMSE (<0.30 m/s)':<{col_w}}" +
                 "".join(f"{v:>18}" for v in rmse_vals))

    # Episode outcomes
    lines.append("")
    lines.append("  Episode outcomes (Success / Partial / Fail):")
    for k in mujoco_conds:
        res  = cond_results[k]
        succ = sum(r["outcome"] == "success" for r in res)
        part = sum(r["outcome"] == "partial" for r in res)
        fail = sum(r["outcome"] == "fail"    for r in res)
        lines.append(f"    {LABELS[k]:<16}  "
                     f"Success={succ:3d}  Partial={part:3d}  Fail={fail:3d}")

    # ── Slide 24: Result Metrics ───────────────────────────────────────────────
    sec("SLIDE 24 — SIM2SIM RESULT METRICS  (Conds 1-4)")

    # Methods actually present in this run.
    methods_present = []
    if has_baseline: methods_present.append("Baseline")
    if has_txl:      methods_present.append("TXL")

    # ── Cumulative episode reward (all 4 conditions) ──────────────────────────
    lines.append("  Cumulative episode reward (mean ± std):")
    for method in methods_present:
        mk = method.lower()
        r1 = getattr(args, f"isaac_{mk}_1x", None)
        r2 = getattr(args, f"isaac_{mk}_2x", None)
        mu3, sd3 = _agg(cond_results[f"{mk}_1x"], "reward")
        mu4, sd4 = _agg(cond_results[f"{mk}_2x"], "reward")
        lines.append(f"    {method}")
        if r1: lines.append(f"      Cond 1  Isaac  1×DR : {r1:>10.1f}         (provided)")
        if r2: lines.append(f"      Cond 2  Isaac  2×DR : {r2:>10.1f}         (provided)")
        lines.append(f"      Cond 3  MuJoCo 1×DR : {mu3:>10.1f} ± {sd3:>7.1f}")
        lines.append(f"      Cond 4  MuJoCo 2×DR : {mu4:>10.1f} ± {sd4:>7.1f}")

    # ── Performance retention G(π) = MuJoCo_1x / Isaac_1x ───────────────────
    lines.append("")
    lines.append("  Performance retention G(π) = reward_MuJoCo_1× / reward_Isaac_1× × 100%"
                 "  [≥60%]")
    for method in methods_present:
        mk   = method.lower()
        r1   = getattr(args, f"isaac_{mk}_1x", None)
        mu3  = _agg(cond_results[f"{mk}_1x"], "reward")[0]
        if r1:
            g = mu3 / r1 * 100.0
            lines.append(f"    {method:<10} G(π) = {g:.1f}%  {_pf(g,60.0)}"
                         f"  (MuJoCo={mu3:.1f}, Isaac={r1:.1f})")
        else:
            lines.append(f"    {method:<10} G(π) = N/A  (no --isaac_{mk}_1x provided)")

    # ── OOD gap = Isaac_2x / Isaac_1x ────────────────────────────────────────
    lines.append("")
    lines.append("  OOD gap = reward_Isaac_2× / reward_Isaac_1× × 100%  [≥70%]")
    for method in methods_present:
        mk = method.lower()
        r1 = getattr(args, f"isaac_{mk}_1x", None)
        r2 = getattr(args, f"isaac_{mk}_2x", None)
        if r1 and r2:
            g = r2 / r1 * 100.0
            lines.append(f"    {method:<10} OOD gap = {g:.1f}%  {_pf(g,70.0)}"
                         f"  (Isaac_2×={r2:.1f}, Isaac_1×={r1:.1f})")
        else:
            lines.append(f"    {method:<10} OOD gap = N/A  "
                         f"(need both --isaac_{mk}_1x and --isaac_{mk}_2x)")

    # ── Combined gap = MuJoCo_2x / Isaac_1x ──────────────────────────────────
    lines.append("")
    lines.append("  Combined gap = reward_MuJoCo_2× / reward_Isaac_1× × 100%  [≥40%]")
    for method in methods_present:
        mk  = method.lower()
        r1  = getattr(args, f"isaac_{mk}_1x", None)
        mu4 = _agg(cond_results[f"{mk}_2x"], "reward")[0]
        if r1:
            g = mu4 / r1 * 100.0
            lines.append(f"    {method:<10} Combined = {g:.1f}%  {_pf(g,40.0)}"
                         f"  (MuJoCo_2×={mu4:.1f}, Isaac_1×={r1:.1f})")
        else:
            lines.append(f"    {method:<10} Combined = N/A  "
                         f"(no --isaac_{mk}_1x provided)")

    # ── Forward displacement ──────────────────────────────────────────────────
    lines.append("")
    lines.append("  Forward displacement — body-frame integrated vx × dt (mean ± std, m):")
    for k in mujoco_conds:
        mu, sd = _agg(cond_results[k], "fwd_disp")
        lines.append(f"    {LABELS[k]:<16}  {mu:.2f} ± {sd:.2f} m")

    # ── TXL adaptation across trials ──────────────────────────────────────────
    rand_sched = getattr(args, "random_trial_schedule", False)
    if has_txl and (rand_sched or args.num_trials > 1):
        sec("TXL ADAPTATION ACROSS TRIALS  (Conds 3 & 4 — MuJoCo only)")
        if rand_sched:
            max_tr = int(np.floor(args.adaptation_budget_s_max / args.trial_length_s)) + 1
            lines.append(f"  DR fixed per episode; KV cache persists across all trials.")
            lines.append(f"  Random schedule: num_trials~Uniform{{1..{max_tr}}} per episode "
                         f"(tau={args.trial_length_s:.0f}s, U_max={args.adaptation_budget_s_max:.0f}s).")
            lines.append(f"  Trial-k row is averaged over only the n episodes that reached trial k.")
        else:
            lines.append(f"  DR fixed per episode; KV cache persists across {args.num_trials} trials.")
            lines.append(f"  Per-trial reward shows in-context adaptation."
                         f"  Trial length = {args.trial_length_s:.0f} s each.")
        lines.append(f"  Training config: Phase-2 tau=15 s, budget=135 s (velocity_env_cfg.py).")
        lines.append("")

        for dr_key, dr_label in (("1x", "Cond 3 — 1×DR"), ("2x", "Cond 4 — 2×DR")):
            res = cond_results[f"txl_{dr_key}"]
            if rand_sched:
                mean_tr = float(np.mean([r["n_trials"] for r in res]))
                lines.append(f"  {dr_label}  ({len(res)} episodes, mean num_trials={mean_tr:.2f}):")
            else:
                lines.append(f"  {dr_label}  ({len(res)} episodes × {args.num_trials} trials):")
            lines.append(f"    {'Trial':<8} {'Mean reward':>14} {'Std':>10} "
                         f"{'Survival%':>12} {'vs Trial-1':>12}")
            lines.append(f"    {'-----':<8} {'-'*14} {'-'*10} {'-'*12} {'-'*12}")

            trial_means = []
            max_t = max(len(r["trial_rewards"]) for r in res)
            for ti in range(max_t):
                ep_with_ti = [r for r in res if len(r["trial_rewards"]) > ti]
                if not ep_with_ti:
                    break
                t_rewards = [r["trial_rewards"][ti]   for r in ep_with_ti]
                t_survived= [r["trial_survived"][ti]  for r in ep_with_ti]
                mu  = float(np.mean(t_rewards))
                sd  = float(np.std(t_rewards))
                sr  = sum(t_survived) / len(t_survived) * 100
                trial_means.append(mu)
                gain = ""
                if ti > 0 and trial_means[0] != 0:
                    pct  = (mu - trial_means[0]) / abs(trial_means[0]) * 100
                    gain = f"{pct:+.1f}%"
                lines.append(f"    Trial {ti+1:<3} {mu:>14.1f} {sd:>10.1f} "
                             f"{sr:>11.1f}%  {gain:>12}  (n={len(ep_with_ti)})")

            if len(trial_means) >= 2 and trial_means[0] != 0:
                total_gain = (trial_means[-1] - trial_means[0]) / abs(trial_means[0]) * 100
                lines.append(f"    Adaptation gain  trial {max_t} vs trial 1 : {total_gain:+.1f}%")
            lines.append("")

    # ── Last-trial analysis ───────────────────────────────────────────────────
    if has_txl and has_baseline:
        sec("LAST-TRIAL ANALYSIS — TXL (fully adapted) vs Baseline")
        lines.append("  For each episode: only the FINAL trial is scored.")
        lines.append("  TXL last trial = maximum KV context (most adapted).")
        lines.append("  Baseline last trial = Trial 5, fully reset (no memory, same DR params).")
        lines.append("  Survival here = survived that single final trial (15 s window).")
        lines.append("")

        col = 22
        lines.append(f"  {'Condition':<{col}} {'Last-trial#':>11} {'Reward':>12} {'Std':>10} "
                     f"{'Survival%':>12}")
        lines.append("  " + "-" * 70)

        for dr_key, dr_label in (("1x", "1×DR"), ("2x", "2×DR")):
            txl_res  = cond_results[f"txl_{dr_key}"]
            base_res = cond_results[f"baseline_{dr_key}"]

            # TXL: last trial index and metrics for each episode
            txl_last_ti = [len(r["trial_rewards"]) for r in txl_res]   # which trial# (1-based)
            txl_last_r  = [r["trial_rewards"][-1]  for r in txl_res]
            txl_last_s  = [r["trial_survived"][-1] for r in txl_res]
            txl_mu  = float(np.mean(txl_last_r))
            txl_sd  = float(np.std(txl_last_r))
            txl_sr  = sum(txl_last_s) / len(txl_last_s) * 100
            # distribution of which trial was last
            from collections import Counter
            ti_dist = Counter(txl_last_ti)
            ti_str  = "  ".join(f"T{t}:n={c}" for t, c in sorted(ti_dist.items()))

            # Baseline: last trial (always Trial 5, independently reset each trial)
            bas_last_r = [r["trial_rewards"][-1]  for r in base_res]
            bas_last_s = [r["trial_survived"][-1] for r in base_res]
            bas_mu = float(np.mean(bas_last_r))
            bas_sd = float(np.std(bas_last_r))
            bas_sr = sum(bas_last_s) / len(bas_last_s) * 100

            delta_r  = txl_mu - bas_mu
            pct_r    = (delta_r / abs(bas_mu)) * 100 if bas_mu != 0 else 0.0
            delta_sr = txl_sr - bas_sr
            winner   = "TXL" if delta_r > 0 else "Baseline"

            lines.append(f"  --- {dr_label} ---")
            lines.append(f"  {'TXL  last trial':<{col}} {ti_str}")
            lines.append(f"  {'  reward / survival':<{col}} {'':>11} {txl_mu:>12.1f} "
                         f"{txl_sd:>10.1f} {txl_sr:>11.1f}%  (n={len(txl_res)})")
            lines.append(f"  {'Baseline Trial-5':<{col}} {'T5:n='+str(len(base_res)):>11} "
                         f"{bas_mu:>12.1f} {bas_sd:>10.1f} {bas_sr:>11.1f}%  (n={len(base_res)})")
            lines.append(f"  {'  Δ (TXL − Baseline)':<{col}} {'':>11} {delta_r:>+12.1f} "
                         f"{'':>10} {delta_sr:>+11.1f}%  → {winner} {abs(pct_r):.1f}%")
            lines.append("")

    # ── Slide 25: Behavior Metrics ────────────────────────────────────────────
    sec("SLIDE 25 — BEHAVIOR METRICS  (Conds 3 & 4 — MuJoCo only)")

    BEH = [
        ("gait_adh",    "Gait pattern adherence",      True),
        ("clear_err",   "Foot clearance error",         False),
        ("slip_rate",   "Foot slip rate (m/s)",         False),
        ("smoothness",  "Torque smoothness",            False),
        ("base_z_var",  "Base height variance (m²)",    False),
        ("contact_sym", "Foot contact symmetry",        True),
        ("stride_var",  "Stride consistency var (m²)",  False),
        ("jtorque_var", "Joint torque var (N²m²)",      False),
    ]

    col_w2 = 30
    cond_hdr = [LABELS[k] for k in mujoco_conds]
    lines.append(f"  {'Metric':<{col_w2}}" +
                 "".join(f"{'Mean±Std':>20}" for _ in cond_hdr))
    lines.append(f"  {'':{'<'}{col_w2}}" +
                 "".join(f"{lb:>20}" for lb in cond_hdr))
    lines.append(f"  {'-'*col_w2}" + ("  " + "-"*18) * len(mujoco_conds))

    for key, label, higher_better in BEH:
        vals = []
        for k in mujoco_conds:
            mu, sd = _agg(cond_results[k], key)
            vals.append(f"{mu:.4f}±{sd:.4f}")
        lines.append(f"  {label:<{col_w2}}" +
                     "".join(f"{v:>20}" for v in vals))

    lines.append("")
    lines.append("  Metric definitions:")
    lines.append("    Gait adherence  : exp(-||m_stance-c_actual||²);  "
                 "m_stance = closest {FL+RR or FR+RL}")
    lines.append("    Foot clearance  : Σ_feet (z_target-z_foot)²×|v_xy|; "
                 "z_target=5cm; swing only")
    lines.append("    Foot slip rate  : mean ||v_foot|| at new contact events")
    lines.append("    Torque smooth   : ||a_t-2a_{t-1}+a_{t-2}||² (2nd difference)")
    lines.append("    Contact symmetry: fraction of steps FL/RR ≠ FR/RL (antiphase)")
    lines.append("    Stride consist  : Var(stride projected onto cmd dir)")
    lines.append("    Jt torque var   : mean Var(τ_j) over episode, across joints")

    # ── Baseline vs TXL comparison (MuJoCo 1× only) ──────────────────────────
    if has_txl and has_baseline:
        sec("COMPARISON SUMMARY — Baseline vs TXL at Cond 3 (MuJoCo 1×DR)")
        lines.append(f"  {'Metric':<28} {'Baseline 1×':>14} {'TXL 1×':>14} "
                     f"{'Δ(TXL-Base)':>14} {'Winner':>8}")
        lines.append("  " + "-" * 72)

        compare = [
            ("reward",      "Cum. reward",       True),
            ("vel_rmse",    "Vel RMSE",           False),
            ("fwd_disp",    "Fwd displacement",   True),
            ("gait_adh",    "Gait adherence",     True),
            ("clear_err",   "Clearance error",    False),
            ("slip_rate",   "Foot slip",          False),
            ("smoothness",  "Torque smooth",      False),
            ("base_z_var",  "Base height var",    False),
            ("contact_sym", "Contact symmetry",   True),
            ("jtorque_var", "Jt torque var",      False),
        ]
        for key, label, hb in compare:
            if key == "reward":
                v1 = _agg(cond_results["baseline_1x"], key)[0]
                v2 = _agg(cond_results["txl_1x"],      key)[0]
            else:
                v1 = _agg(cond_results["baseline_1x"], key)[0]
                v2 = _agg(cond_results["txl_1x"],      key)[0]
            d   = v2 - v1
            win = "TXL" if (d > 0) == hb else "Baseline"
            if abs(d) < 1e-6:
                win = "TIE"
            lines.append(f"  {label:<28} {v1:>14.4f} {v2:>14.4f} "
                         f"{d:>+14.4f} {win:>8}")

    hdr()
    lines.append(f"  Report saved to: {os.path.abspath(out_path)}")
    lines.append("=" * W)

    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[report] → {os.path.abspath(out_path)}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="4-condition sim2sim experiment (slides 23-25)")

    # Checkpoints
    parser.add_argument("--baseline_ckpt",   default=None)
    parser.add_argument("--txl_ckpt",        default=None)
    parser.add_argument("--scene_xml",       default=None)

    # Experiment design
    parser.add_argument("--num_episodes",    type=int,   default=100,
                        help="Episodes per condition (100 for final report)")
    parser.add_argument("--num_trials",      type=int,   default=3,
                        help="TXL trials per episode (training Phase-2 typical: 3-5). "
                             "Ignored when --random_trial_schedule is set.")
    parser.add_argument("--trial_length_s",  type=float, default=15.0,
                        help="Seconds per trial (15s = training Phase-2 tau)")
    parser.add_argument("--random_trial_schedule", action="store_true",
                        help="Sample num_trials per episode from the same uniform "
                             "schedule used by training: u~Uniform(0,U_max); "
                             "num_trials = floor(u/tau)+1. Mirrors Isaac stochasticity.")
    parser.add_argument("--adaptation_budget_s_max", type=float, default=135.0,
                        help="U_max for --random_trial_schedule (Phase-2 default 135s "
                             "→ num_trials uniform on {1,…,9} with tau=15s).")
    parser.add_argument("--trial_length_s_range", type=float, nargs=2, default=None,
                        metavar=("TAU_MIN", "TAU_MAX"),
                        help="If set with --random_trial_schedule, tau is also "
                             "resampled per episode from Uniform(TAU_MIN, TAU_MAX) — "
                             "matches the TXL-Random training schedule "
                             "(tau~Uniform(5,15), U_max=135). Overrides --trial_length_s.")
    parser.add_argument("--dr_scale_train",  type=float, default=1.0,
                        help="Cond 3 DR scale (training range)")
    parser.add_argument("--dr_scale_ood",    type=float, default=2.0,
                        help="Cond 4 DR scale (OOD)")
    parser.add_argument("--ext_force_cap_n", type=float, default=None,
                        help="Override ext_force to ±N for OOD condition only "
                             "(e.g. 20.0 → ±20N; isolates ext_force contribution)")
    parser.add_argument("--vel_x",           type=float, default=0.5)
    parser.add_argument("--vel_y",           type=float, default=0.0)
    parser.add_argument("--vel_yaw",         type=float, default=0.0)

    # Isaac Lab reference rewards (Conds 1 & 2)
    parser.add_argument("--isaac_baseline_1x", type=float, default=None,
                        help="Isaac reward — Baseline, 1×DR  (Cond 1 reference)")
    parser.add_argument("--isaac_baseline_2x", type=float, default=None,
                        help="Isaac reward — Baseline, 2×DR  (Cond 2 reference)")
    parser.add_argument("--isaac_txl_1x",      type=float, default=None,
                        help="Isaac reward — TXL, 1×DR       (Cond 1 reference)")
    parser.add_argument("--isaac_txl_2x",      type=float, default=None,
                        help="Isaac reward — TXL, 2×DR       (Cond 2 reference)")

    parser.add_argument("--output",  default="sim2sim_report.txt")
    parser.add_argument("--seed",    type=int, default=42)
    parser.add_argument("--device",  default="cuda")
    args = parser.parse_args()

    # episode_length_s: Baseline gets same total time as TXL.
    # With --random_trial_schedule we report the budget cap (max episode length);
    # actual per-episode lengths are recorded via episode_n_trials in the JSON.
    if args.random_trial_schedule:
        episode_length_s = args.adaptation_budget_s_max
    else:
        episode_length_s = args.num_trials * args.trial_length_s

    device = args.device if torch.cuda.is_available() else "cpu"
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    scene_xml = args.scene_xml or s2s.SCENE_XML
    if not os.path.exists(scene_xml):
        raise FileNotFoundError(f"Scene XML not found: {scene_xml}")

    print(f"\n{'='*60}")
    print(f"  Sim2Sim 4-Condition Experiment")
    if args.random_trial_schedule:
        if args.trial_length_s_range:
            lo, hi = args.trial_length_s_range
            print(f"  episodes={args.num_episodes}  trials=RANDOM (txlr-style: "
                  f"tau~U({lo:.0f},{hi:.0f})s, U_max={args.adaptation_budget_s_max:.0f}s)  "
                  f"ep_len<={episode_length_s:.0f}s")
        else:
            max_trials_dbg = int(np.floor(args.adaptation_budget_s_max / args.trial_length_s)) + 1
            print(f"  episodes={args.num_episodes}  trials=RANDOM (uniform on "
                  f"{{1,…,{max_trials_dbg}}})  trial_len={args.trial_length_s:.0f}s  "
                  f"ep_len<={episode_length_s:.0f}s")
    else:
        print(f"  episodes={args.num_episodes}  trials(TXL)={args.num_trials}"
              f"  trial_len={args.trial_length_s:.0f}s  ep_len={episode_length_s:.0f}s")
    print(f"  Cond1/2 = Isaac Lab reference (user-provided)")
    print(f"  Cond3   = MuJoCo dr_scale={args.dr_scale_train:.1f}×")
    print(f"  Cond4   = MuJoCo dr_scale={args.dr_scale_ood:.1f}×")
    print(f"{'='*60}\n")

    # ── Build MuJoCo model (shared) ───────────────────────────────────────────
    m = mujoco.MjModel.from_xml_path(scene_xml)
    d = mujoco.MjData(m)
    s2s.init_model_ids(m)
    s2s.fix_model_physics(m)
    spawn_h        = s2s.compute_spawn_height(m, d)
    joint_perm     = s2s.verify_joint_order(m)
    inv_joint_perm = np.argsort(joint_perm)
    foot_radius    = float(m.geom_size[s2s.FOOT_GEOM_IDS[0], 0])
    nominal_masses = m.body_mass.copy()
    vel_cmd        = np.array([args.vel_x, args.vel_y, args.vel_yaw], dtype=np.float32)

    # Steps per trial for each method
    baseline_trial_steps = int(episode_length_s / s2s.POLICY_DT)  # 1 trial
    txl_trial_steps      = int(args.trial_length_s / s2s.POLICY_DT)
    T_success_steps      = int(T_SUCCESS_S / s2s.POLICY_DT)

    if args.random_trial_schedule:
        print(f"Baseline : N_ep trials × {txl_trial_steps} steps (N_ep ~ Uniform per ep)")
        print(f"TXL      : N_ep trials × {txl_trial_steps} steps (N_ep ~ Uniform per ep)")
        print(f"           Same N_ep paired between baseline & TXL "
              f"(shared trial RNG, seed={args.seed}+12345).")
    else:
        print(f"Baseline : 1 trial × {baseline_trial_steps} steps = {episode_length_s:.0f}s")
        print(f"TXL      : {args.num_trials} trials × {txl_trial_steps} steps = {episode_length_s:.0f}s")
    print(f"T_success: {T_success_steps} steps = {T_SUCCESS_S:.0f}s per trial\n")

    # ── Which methods ─────────────────────────────────────────────────────────
    methods = {}
    if args.baseline_ckpt:
        methods["baseline"] = args.baseline_ckpt
    if args.txl_ckpt:
        methods["txl"] = args.txl_ckpt
    if not methods:
        raise SystemExit("Need at least one of --baseline_ckpt or --txl_ckpt")

    cond_results = {}

    for method, ckpt in methods.items():
        print(f"\n{'─'*60}  {method.upper()}")
        policy = s2s.load_policy(method, ckpt, device)

        # Both methods run num_trials × trial_length_s.
        # Baseline: full reset between each trial (no memory).
        # TXL: pose reset only, KV cache persists (in-context adaptation).
        n_trials      = args.num_trials
        t_steps_trial = txl_trial_steps

        for dr_scale, dr_key, cond_n in [
            (args.dr_scale_train, "1x", 3),
            (args.dr_scale_ood,   "2x", 4),
        ]:
            cap = args.ext_force_cap_n if dr_key == "2x" else None
            dr  = s2s.EpisodeDR(m, nominal_masses, dr_scale, ext_force_cap_n=cap)
            label = f"Cond {cond_n} — {method.upper()} MuJoCo {dr_key.replace('x','×')}DR"
            cond_results[f"{method}_{dr_key}"] = run_condition(
                m, d, policy, method, device,
                joint_perm, inv_joint_perm, vel_cmd,
                t_steps_trial, spawn_h, dr, foot_radius,
                n_ep=args.num_episodes,
                T_success_steps=T_success_steps,
                num_trials=n_trials,
                label=label,
                seed=args.seed,
                random_schedule=args.random_trial_schedule,
                budget_max_s=args.adaptation_budget_s_max,
                trial_length_s=args.trial_length_s,
                trial_length_s_range=(tuple(args.trial_length_s_range)
                                      if args.trial_length_s_range else None),
            )
            res = cond_results[f"{method}_{dr_key}"]
            sr  = sum(r["survived"] for r in res) / len(res) * 100
            mu_r, sd_r = _agg(res, "reward")
            print(f"  Result: reward={mu_r:+.1f}±{sd_r:.1f}  "
                  f"survival={sr:.0f}%  "
                  f"vel_rmse={_agg(res,'vel_rmse')[0]:.3f} m/s")

    # ── Write report ──────────────────────────────────────────────────────────
    write_report(cond_results, args, episode_length_s, args.output)
    json_path = os.path.splitext(args.output)[0] + ".json"
    write_json(cond_results, args, episode_length_s, json_path)


if __name__ == "__main__":
    main()
