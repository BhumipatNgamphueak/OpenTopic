"""
data_loader.py — Bridge between logs/results.json and plot_results.py's data shapes.

After running the eval scripts and `aggregate_results.py`, this module reads
`logs/results.json` and exposes builder functions that return dicts in the exact
shapes plot_results.py expects (_MUJ_*, _MTRL_*, _ISC_*, _ITRL_*).

Usage from plot_results.py:
    from data_loader import build_muj, build_mtrl, build_isc, build_itrl, build_beh
    _MUJ_ORIG  = build_muj("orig")
    _MTRL_ORIG = build_mtrl("orig")
    _ISC_ORIG  = build_isc("orig")
    _ITRL_ORIG = build_itrl("orig")
    _BEH_ORIG  = build_beh("orig")

For tasks that have no Isaac data (the 4 OOD velocity tasks), build_isc/itrl
return None — plot_results.py already handles this case in run_task.
"""

from __future__ import annotations

import json
import os
from typing import Any

_HERE = os.path.dirname(os.path.abspath(__file__))
_RESULTS_JSON = os.path.join(_HERE, "results.json")

# Steps per trial in MuJoCo eval (50 Hz × 15 s).
_MUJOCO_TRIAL_STEPS = 750

# Model → single-letter suffix mapping (matches plot_results.py dict keys).
#   baseline → B   txl_p1 → P   txl_p12 → T (canonical TXL)   txlr → R
# The legacy "txl" label (when present) is treated as the canonical TXL ⇒ "T".
_MODEL_KEY = {
    "baseline": "B",
    "txl_p1":   "P",
    "txl_p12":  "T",
    "txl":      "T",   # legacy alias — same key as txl_p12
    "txlr":     "R",
}


def _load_rows() -> list[dict[str, Any]]:
    if not os.path.exists(_RESULTS_JSON):
        raise FileNotFoundError(
            f"{_RESULTS_JSON} not found. Run `python logs/aggregate_results.py` first."
        )
    with open(_RESULTS_JSON) as f:
        return json.load(f)


def _filter(rows, *, sim: str, vel_label: str, model: str, dr_scale: int):
    """Return the single row matching the filter, or None."""
    for r in rows:
        if (r["sim"] == sim and r["vel_label"] == vel_label
                and r["model"] == model and r["dr_scale"] == dr_scale):
            return r
    return None


def build_muj(vel_label: str) -> dict[str, dict[str, float]] | None:
    """Build the _MUJ_* dict for plot_results.py:
        {"B1": dict(surv, cum, cum_s, last_rew, last_s, last_surv, vel_rmse), "B2": ..., "T1": ...}
    """
    rows = _load_rows()
    out: dict[str, dict[str, float]] = {}
    any_row = False
    for model, key_letter in _MODEL_KEY.items():
        for dr in (1, 2):
            r = _filter(rows, sim="mujoco", vel_label=vel_label,
                        model=model, dr_scale=dr)
            if r is None:
                continue
            any_row = True
            # MuJoCo last-trial reward = last element of per_trial_reward_mean × trial_steps
            # (the JSON stores reward MEAN over survivors of that trial; convert back to total)
            nested = r.get("_nested", {})
            per_trial_rew = nested.get("per_trial_reward_mean") or []
            last_rew = per_trial_rew[-1] if per_trial_rew else 0.0
            # Per-trial std isn't carried separately — approximate from reward_std for now.
            last_s = r.get("reward_std") or 0.0  # rough proxy; per-trial std not preserved
            last_surv = (r.get("last_trial_survival") or r.get("survival") or 0.0) * 100.0

            out[f"{key_letter}{dr}"] = dict(
                surv=(r.get("survival") or 0.0) * 100.0,
                cum=r.get("reward_mean") or 0.0,
                cum_s=r.get("reward_std") or 0.0,
                last_rew=last_rew,
                last_s=last_s,
                last_surv=last_surv,
                vel_rmse=r.get("vel_rmse_mean") or 0.0,
            )
    return out if any_row else None


def build_mtrl(vel_label: str) -> dict[str, list[tuple]] | None:
    """Build the _MTRL_* dict for plot_results.py:
        {"T1": [(trial_num, survival%, mean_reward, std), ...], "R1": ..., "T2": ..., "R2": ...}
    Only TXL and TXL_R have per-trial data (baseline is single-trial).
    """
    rows = _load_rows()
    out: dict[str, list[tuple]] = {}
    any_row = False
    for model, key_letter in _MODEL_KEY.items():
        if key_letter == "B":
            continue   # baseline has no per-trial breakdown
        for dr in (1, 2):
            r = _filter(rows, sim="mujoco", vel_label=vel_label,
                        model=model, dr_scale=dr)
            if r is None:
                continue
            nested = r.get("_nested", {})
            pts = nested.get("per_trial_survival") or []
            ptr = nested.get("per_trial_reward_mean") or []
            if not pts:
                continue
            any_row = True
            trials = []
            for t, (s, rew) in enumerate(zip(pts, ptr), start=1):
                trials.append((t, s * 100.0, rew, 0.0))  # std unavailable per-trial
            out[f"{key_letter}{dr}"] = trials
    return out if any_row else None


def build_isc(vel_label: str) -> dict[str, dict[str, float]] | None:
    """Build the _ISC_* dict for plot_results.py:
        {"B1": dict(surv, rps, rps_s, cond, cond_s), "B2": ..., "T1": ...}

    Returns None when the baseline (B1/B2) cells are missing — figures use
    the baseline as a reference line and break without it.
    """
    rows = _load_rows()
    out: dict[str, dict[str, float]] = {}
    for model, key_letter in _MODEL_KEY.items():
        for dr in (1, 2):
            r = _filter(rows, sim="isaac", vel_label=vel_label,
                        model=model, dr_scale=dr)
            if r is None:
                continue
            out[f"{key_letter}{dr}"] = dict(
                surv=(r.get("survival") or 0.0) * 100.0,
                rps=r.get("rps_mean") or 0.0,
                rps_s=r.get("rps_std") or 0.0,
                cond=r.get("last_trial_rps_cond_mean") or 0.0,
                cond_s=r.get("last_trial_rps_cond_std") or 0.0,
            )
    # Baseline reference is required by fig3 / fig4 / fig7 / fig8.
    if "B1" not in out or "B2" not in out:
        return None
    return out


def build_itrl(vel_label: str) -> dict[str, list[tuple]] | None:
    """Build the _ITRL_* dict for plot_results.py:
        {"T1": [(trial_num, survival%, rps), ...], "R1": ..., "T2": ..., "R2": ...}
    """
    rows = _load_rows()
    out: dict[str, list[tuple]] = {}
    any_row = False
    for model, key_letter in _MODEL_KEY.items():
        if key_letter == "B":
            continue
        for dr in (1, 2):
            r = _filter(rows, sim="isaac", vel_label=vel_label,
                        model=model, dr_scale=dr)
            if r is None:
                continue
            nested = r.get("_nested", {})
            trials = nested.get("trials") or []
            if not trials:
                continue
            any_row = True
            out[f"{key_letter}{dr}"] = [
                (t["trial"], t["survival_rate"] * 100.0, t["rew_per_step"] or 0.0)
                for t in trials if t.get("rew_per_step") is not None
            ]
    return out if any_row else None


def build_beh(vel_label: str) -> dict[str, dict] | None:
    """Build the _BEH_* dict for plot_results.py (8 behavior metrics × 6 cells).

    Reads MuJoCo `_nested` fields. Returns None if no behavior data is available
    for this vel (e.g. Isaac-only tasks).
    """
    rows = _load_rows()
    fields = [
        ("gait_adh",    "Gait Adherence\n(↑ better)",          True),
        ("clear_err",   "Foot Clearance\nError (↓ better)",    False),
        ("slip_rate",   "Foot Slip Rate\n(↓ better, m/s)",     False),
        ("smoothness",  "Torque Smoothness\n(↓ better)",       False),
        ("base_z_var",  "Base Height\nVariance (↓ better)",    False),
        ("contact_sym", "Foot Contact\nSymmetry (↑ better)",   True),
        ("stride_var",  "Stride Consistency\n(↓ better, m²)",  False),
        ("jtorque_var", "Joint Torque\nVariance (↓ better)",   False),
    ]
    # Collect data per cell
    cells: dict[str, dict[str, dict]] = {}  # cells[cell_key] = {"gait_adh": {"mean":x,"std":y}, ...}
    for model, key_letter in _MODEL_KEY.items():
        for dr in (1, 2):
            r = _filter(rows, sim="mujoco", vel_label=vel_label,
                        model=model, dr_scale=dr)
            if r is None:
                continue
            nested = r.get("_nested", {}) or {}
            cells[f"{key_letter}{dr}"] = {f: nested.get(f) for f, _, _ in fields}

    if not cells:
        return None

    out: dict[str, dict] = {}
    for key, label, up in fields:
        cell_data: dict[str, Any] = {"up": up}
        for cell_key, metrics in cells.items():
            m = metrics.get(key) or {}
            cell_data[cell_key] = (m.get("mean") or 0.0, m.get("std") or 0.0)
        out[label] = cell_data
    return out


# ── Convenience: build the full TASKS list from results.json ──────────────────

_TASK_META = [
    # (folder, vel_label, name, cmd, n_trials)
    ("task_original_vx0.5_wz0.0", "orig",
     "Original Task  (vx=0.5 m/s, vy=0.0, wz=0.0 rad/s — straight forward)",
     "vx=0.50 m/s · vy=0.00 · wz=0.00 rad/s", 5),
    ("task_optionA_vx1.0_wz0.0", "optA",
     "Option A Task  (vx=1.0 m/s, vy=0.0, wz=0.0 rad/s — faster straight)",
     "vx=1.00 m/s · vy=0.00 · wz=0.00 rad/s", 5),
    ("task_optionB_vx0.5_wz1.0", "optB",
     "Option B Task  (vx=0.5 m/s, vy=0.0, wz=1.0 rad/s — forward + max turn)",
     "vx=0.50 m/s · vy=0.00 · wz=1.00 rad/s", 5),
    ("task_vx15",   "vx15",
     "OOD Task  (vx=+1.5 m/s — faster forward, outside training range)",
     "vx=+1.50 m/s · vy=0.00 · wz=0.00 rad/s", 3),
    ("task_vxm15",  "vxm15",
     "OOD Task  (vx=−1.5 m/s — fast reverse, outside training range)",
     "vx=−1.50 m/s · vy=0.00 · wz=0.00 rad/s", 3),
    ("task_wz15",   "wz15",
     "OOD Task  (vx=+1.0, wz=+1.5 — sharp turn, outside training range)",
     "vx=+1.00 m/s · vy=0.00 · wz=+1.50 rad/s", 3),
    ("task_vy10",   "vy10",
     "OOD Task  (vy=+1.0 m/s — lateral motion, outside training range)",
     "vx=+0.50 m/s · vy=+1.00 · wz=0.00 rad/s", 3),
]


def build_tasks_list() -> list[dict[str, Any]]:
    """Construct the TASKS list that plot_results.py iterates over."""
    tasks = []
    for folder, lab, name, cmd, n_trials in _TASK_META:
        muj  = build_muj(lab)
        mtrl = build_mtrl(lab)
        isc  = build_isc(lab)
        itrl = build_itrl(lab)
        beh  = build_beh(lab)
        # Skip tasks with no MuJoCo data at all
        if muj is None and isc is None:
            continue
        tasks.append(dict(
            folder=folder, name=name, cmd=cmd, n_trials=n_trials,
            isc=isc, itrl=itrl, muj=muj, mtrl=mtrl, beh=beh,
        ))
    return tasks


if __name__ == "__main__":
    # CLI sanity check
    tasks = build_tasks_list()
    print(f"Loaded {len(tasks)} tasks from {_RESULTS_JSON}:")
    for t in tasks:
        muj_keys  = list(t["muj"].keys())  if t["muj"]  else []
        isc_keys  = list(t["isc"].keys())  if t["isc"]  else []
        mtrl_keys = list(t["mtrl"].keys()) if t["mtrl"] else []
        print(f"  {t['folder']:32s}  muj={muj_keys}  isc={isc_keys}  mtrl={mtrl_keys}")
