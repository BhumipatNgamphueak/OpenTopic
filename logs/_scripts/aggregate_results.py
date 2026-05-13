"""
aggregate_results.py — One-row-per-cell results table from all eval JSONs.

Reads:
  logs/isaac/{main_tasks,ood_velocity}/*.json
  logs/mujoco/{main_tasks,ood_velocity}/*.json

Writes:
  logs/results.csv   — flat table, one row per (sim, model, vel, dr) cell
  logs/results.json  — same data as JSON (preserves per-trial nested fields)

Usage:
  python logs/aggregate_results.py
"""

from __future__ import annotations

import csv
import glob
import json
import os
import re
from typing import Any

# Script lives in logs/_scripts/ — LOGS_DIR is the parent (the logs/ dir itself).
LOGS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Training command ranges (from velocity_env_cfg.py limit_ranges).
TRAIN_RANGE = {"vx": (-1.0, 1.0), "vy": (-0.5, 0.5), "wz": (-1.0, 1.0)}


def task_category(vx: float, vy: float, wz: float) -> str:
    """in_dist if all components fit within training range, else ood."""
    in_x = TRAIN_RANGE["vx"][0] <= vx <= TRAIN_RANGE["vx"][1]
    in_y = TRAIN_RANGE["vy"][0] <= vy <= TRAIN_RANGE["vy"][1]
    in_w = TRAIN_RANGE["wz"][0] <= wz <= TRAIN_RANGE["wz"][1]
    return "in_dist" if (in_x and in_y and in_w) else "ood"


def vel_label(vx: float, vy: float, wz: float) -> str:
    """Short human-readable label for the velocity command."""
    if (vx, vy, wz) == (0.5, 0.0, 0.0):  return "orig"
    if (vx, vy, wz) == (1.0, 0.0, 0.0):  return "optA"
    if (vx, vy, wz) == (0.5, 0.0, 1.0):  return "optB"
    if (vx, vy, wz) == (1.5, 0.0, 0.0):  return "vx15"
    if (vx, vy, wz) == (-1.5, 0.0, 0.0): return "vxm15"
    if (vx, vy, wz) == (1.0, 0.0, 1.5):  return "wz15"
    if (vx, vy, wz) == (0.5, 1.0, 0.0):  return "vy10"
    return f"custom_{vx:+.2f}_{vy:+.2f}_{wz:+.2f}"


# ── Isaac record parser ──────────────────────────────────────────────────────

def parse_isaac_json(path: str) -> list[dict[str, Any]]:
    """One Isaac JSON = one (model, dr, vel) cell."""
    with open(path) as f:
        data = json.load(f)

    fname = os.path.basename(path)
    # Filename format: isaac_<model>_<dr>{_<vel>}.json
    # Order matters in alternation: longest prefixes first so "txl_p12" wins over "txl_p1" / "txl".
    m = re.match(r"isaac_(baseline|txl_p12|txl_p1|txlr|txl)_(1x|2x)(?:_(\w+))?\.json", fname)
    if not m:
        return []
    model, dr_str, vel_suffix = m.group(1), m.group(2), m.group(3) or "orig"
    dr_scale = 1 if dr_str == "1x" else 2

    vx, vy, wz = data["vel_cmd"]

    row = {
        "sim":            "isaac",
        "model":          model,
        "vel_label":      vel_label(vx, vy, wz),
        "vel_x":          vx,
        "vel_y":          vy,
        "vel_yaw":        wz,
        "task_category":  task_category(vx, vy, wz),
        "dr_scale":       dr_scale,
        "n_episodes":     data["num_episodes"],
        "survival":       data["success_rate"],
        "reward_mean":    data["cum_reward"]["mean"],
        "reward_std":     data["cum_reward"]["std"],
        "rps_mean":       data["cum_rew_per_step"]["mean"],
        "rps_std":        data["cum_rew_per_step"]["std"],
        "last_trial_reward_mean":     data["last_trial_reward"]["mean"],
        "last_trial_reward_std":      data["last_trial_reward"]["std"],
        "last_trial_survival":        data["last_trial_reward"]["survival_pct"] / 100.0,
        "last_trial_rps_uncond_mean": data["last_trial_rps_unconditional"]["mean"],
        "last_trial_rps_uncond_std":  data["last_trial_rps_unconditional"]["std"],
        "last_trial_rps_cond_mean":   data["last_trial_rps_conditional"]["mean"],
        "last_trial_rps_cond_std":    data["last_trial_rps_conditional"]["std"],
        "last_trial_rps_cond_n":      data["last_trial_rps_conditional"]["n_survivors"],
        "lin_track_mean":             data["lin_vel_track"]["mean"],
        "ang_track_mean":             data["ang_vel_track"]["mean"],
        "vel_rmse_mean":              data["lin_track_err"]["mean"],
        "vel_rmse_std":               data["lin_track_err"]["std"],
        # Per-trial nested data + raw per-episode arrays (kept for JSON output, not CSV)
        "_nested": {
            "trials": data.get("trials"),
            "raw":    data.get("raw"),
        },
        "_source_file": os.path.relpath(path, LOGS_DIR),
    }
    return [row]


# ── MuJoCo record parser ─────────────────────────────────────────────────────

def parse_mujoco_json(path: str) -> list[dict[str, Any]]:
    """One MuJoCo JSON contains 2 or 4 condition blocks (baseline_1x, txl_1x, …)."""
    with open(path) as f:
        data = json.load(f)

    fname = os.path.basename(path)
    # Filename: mujoco_report_<primary_model>{_<vel>}.json
    # Each file contains baseline_1x/baseline_2x; txl/txlr files additionally
    # contain the TXL model blocks. We only emit rows for the file's PRIMARY
    # model to avoid 3× duplication of baseline numbers.
    # Longest prefixes first so "txl_p12" wins over "txl_p1" / "txl".
    m_pm = re.match(r"mujoco_report_(baseline|txl_p12|txl_p1|txlr|txl)", fname)
    primary_model = m_pm.group(1) if m_pm else None
    vx, vy, wz = data["vel_cmd"]
    cat = task_category(vx, vy, wz)
    lab = vel_label(vx, vy, wz)
    n_eps = data["num_episodes"]

    rows = []
    for cond_key, cond in data["conditions"].items():
        # cond_key example: "baseline_1x", "txl_2x", "txlr_1x"
        m = re.match(r"(baseline|txl)_(1x|2x)", cond_key)
        if not m:
            continue
        cond_model, dr_str = m.group(1), m.group(2)
        # MuJoCo eval names the second loaded model "txl" regardless of whether
        # it's TXL-P1, TXL-P12, or TXL-Random — disambiguate via filename's primary model.
        if cond_model == "baseline":
            if primary_model is not None and primary_model != "baseline":
                continue  # baseline copy inside a non-baseline file → dedupe
            model = "baseline"
        else:
            # The "txl_*" condition inside txl_p1/txl_p12/txlr files is the file's primary model.
            if primary_model in ("txl_p1", "txl_p12", "txlr", "txl"):
                model = primary_model
            else:
                continue   # baseline file shouldn't have txl_* conditions
        dr_scale = 1 if dr_str == "1x" else 2

        # Per-trial survival → last-trial survival is the final element
        pts = cond.get("per_trial_survival") or []
        ptr = cond.get("per_trial_reward_mean") or []
        last_surv = pts[-1] if pts else None
        last_rew = ptr[-1] if ptr else None

        row = {
            "sim":            "mujoco",
            "model":          model,
            "vel_label":      lab,
            "vel_x":          vx,
            "vel_y":          vy,
            "vel_yaw":        wz,
            "task_category":  cat,
            "dr_scale":       dr_scale,
            "n_episodes":     cond.get("n_episodes", n_eps),
            "survival":       cond.get("survival_rate"),
            "reward_mean":    cond["reward"]["mean"]    if "reward"   in cond else None,
            "reward_std":     cond["reward"]["std"]     if "reward"   in cond else None,
            "rps_mean":       None,  # MuJoCo doesn't pre-compute this; do it in CSV
            "rps_std":        None,
            "last_trial_reward_mean": last_rew,
            "last_trial_reward_std":  None,
            "last_trial_survival":    last_surv,
            "last_trial_rps_uncond_mean": None,
            "last_trial_rps_uncond_std":  None,
            "last_trial_rps_cond_mean":   None,
            "last_trial_rps_cond_std":    None,
            "last_trial_rps_cond_n":      None,
            "lin_track_mean":             None,
            "ang_track_mean":             None,
            "vel_rmse_mean":              cond.get("vel_rmse", {}).get("mean"),
            "vel_rmse_std":               cond.get("vel_rmse", {}).get("std"),
            # Per-trial data + behavior metrics + raw per-episode arrays (JSON only)
            "_nested": {
                "per_trial_survival":    pts,
                "per_trial_reward_mean": ptr,
                "gait_adh":     cond.get("gait_adh"),
                "clear_err":    cond.get("clear_err"),
                "slip_rate":    cond.get("slip_rate"),
                "smoothness":   cond.get("smoothness"),
                "base_z_var":   cond.get("base_z_var"),
                "contact_sym":  cond.get("contact_sym"),
                "stride_var":   cond.get("stride_var"),
                "jtorque_var":  cond.get("jtorque_var"),
                "fwd_disp":     cond.get("fwd_disp"),
                "raw":          cond.get("raw"),
            },
            "_source_file": os.path.relpath(path, LOGS_DIR),
        }
        rows.append(row)
    return rows


# ── Driver ────────────────────────────────────────────────────────────────────

def collect() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # Limit to the 2×2 narrative paths: main_tasks/ and ood_velocity/.
    # Exclude _archive*, rough_field, rough_field_2to5cm (separate OOD axes).
    for sim in ("isaac", "mujoco"):
        for sub in ("main_tasks", "ood_velocity"):
            pattern = os.path.join(LOGS_DIR, sim, sub, "*.json")
            for path in sorted(glob.glob(pattern)):
                try:
                    if sim == "isaac":
                        rows.extend(parse_isaac_json(path))
                    else:
                        rows.extend(parse_mujoco_json(path))
                except (KeyError, ValueError) as e:
                    print(f"  skip {os.path.relpath(path, LOGS_DIR)}: {e}")
    return rows


# Sort key: sim → task_category → dr_scale → vel_label → model
_SORT_ORDER = {"isaac": 0, "mujoco": 1,
               "in_dist": 0, "ood": 1,
               "baseline": 0, "txl_p1": 1, "txl_p12": 2, "txl": 2, "txlr": 3}


def sort_key(row: dict[str, Any]):
    return (_SORT_ORDER.get(row["sim"], 99),
            _SORT_ORDER.get(row["task_category"], 99),
            row["dr_scale"],
            row["vel_label"],
            _SORT_ORDER.get(row["model"], 99))


CSV_COLUMNS = [
    "sim", "task_category", "dr_scale", "vel_label", "model",
    "vel_x", "vel_y", "vel_yaw", "n_episodes",
    "survival", "reward_mean", "reward_std",
    "rps_mean", "rps_std",
    "last_trial_survival",
    "last_trial_reward_mean", "last_trial_reward_std",
    "last_trial_rps_uncond_mean", "last_trial_rps_uncond_std",
    "last_trial_rps_cond_mean", "last_trial_rps_cond_std", "last_trial_rps_cond_n",
    "lin_track_mean", "ang_track_mean",
    "vel_rmse_mean", "vel_rmse_std",
    "_source_file",
]


def main():
    rows = collect()
    rows.sort(key=sort_key)
    print(f"[aggregate] {len(rows)} cells collected.")

    csv_path = os.path.join(LOGS_DIR, "results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in CSV_COLUMNS})
    print(f"[aggregate] CSV written: {os.path.relpath(csv_path, LOGS_DIR)}")

    # Full JSON (includes nested per-trial / behavior data)
    json_path = os.path.join(LOGS_DIR, "results.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"[aggregate] JSON written: {os.path.relpath(json_path, LOGS_DIR)}")

    # Quick 2×2 summary on cumulative reward (Cell 1 vs Cell 2 vs Cell 3 vs Cell 4)
    print()
    print("  ┌─────────── 2×2 mean cumulative reward by cell (across vels) ───────────┐")
    print(f"  {'sim':<8} {'task':<8} {'dr':<3} {'model':<10} {'reward_mean':>12} {'survival':>10}")
    by_cell: dict[tuple, list[float]] = {}
    surv_by_cell: dict[tuple, list[float]] = {}
    for r in rows:
        if r["reward_mean"] is None: continue
        key = (r["sim"], r["task_category"], r["dr_scale"], r["model"])
        by_cell.setdefault(key, []).append(r["reward_mean"])
        if r["survival"] is not None:
            surv_by_cell.setdefault(key, []).append(r["survival"])
    for key in sorted(by_cell.keys(), key=lambda k: (
            _SORT_ORDER.get(k[0], 99), _SORT_ORDER.get(k[1], 99),
            k[2], _SORT_ORDER.get(k[3], 99))):
        rewards = by_cell[key]
        survs = surv_by_cell.get(key, [])
        mean_r = sum(rewards) / len(rewards)
        mean_s = sum(survs) / len(survs) if survs else float("nan")
        print(f"  {key[0]:<8} {key[1]:<8} {key[2]}× {key[3]:<10}"
              f" {mean_r:>12.1f} {100*mean_s:>9.1f}%")


if __name__ == "__main__":
    main()
