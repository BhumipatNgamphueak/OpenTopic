#!/usr/bin/env python3
"""Summarize TXL evaluation results into one comparison table.

Reads:
  logs/isaac/main_tasks/isaac_txl_*.txt
  logs/mujoco/main_tasks/mujoco_report_txl_*.txt

Writes:
  logs/txl_eval_summary.md   (human-readable)
  logs/txl_eval_summary.csv  (machine-readable)

Usage:
  python scripts/summarize_txl_eval.py
"""
from __future__ import annotations

import csv
import os
import re
from pathlib import Path

REPO = Path("/home/drl-68/OpenTopic")
ISAAC_DIR = REPO / "logs/isaac/main_tasks"
MUJOCO_DIR = REPO / "logs/mujoco/main_tasks"
ROUGH_DIR = REPO / "logs/isaac/rough_field"
ROUGH_MJ_DIR = REPO / "logs/mujoco/rough_field"
OUT_MD = REPO / "logs/txl_eval_summary.md"
OUT_CSV = REPO / "logs/txl_eval_summary.csv"

ROUGH_MODELS = [
    ("baseline", "MLP Baseline"),
    ("txl_old",  "TXL (older)"),
    ("txlr",     "TXL-Random"),
    ("txl_new",  "TXL (latest)"),
]


def parse_rough_field() -> list[dict]:
    rows = []
    for label, display in ROUGH_MODELS:
        path = ROUGH_DIR / f"isaac_rough_{label}.txt"
        if not path.exists():
            rows.append({"model": display, "survival": "-", "cum_reward": "-",
                         "rew_per_step": "-", "lin_track": "-"})
            continue
        text = path.read_text()
        rows.append({
            "model":        display,
            "survival":     grep_value(text, r"Success rate\s*:\s*([\d.]+)\s*%"),
            "cum_reward":   grep_value(text, r"Cum\. reward\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
            "rew_per_step": grep_value(text, r"Cum\. rew/step\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
            "lin_track":    grep_value(text, r"Lin vel track\s*:\s*([\d.]+\s*±\s*[\d.]+)"),
        })
    return rows


def parse_mujoco_rough() -> list[dict]:
    """Parse MuJoCo rough-field eval reports.

    The MuJoCo eval_metrics.py SLIDE 23 table format for TXL-only:
        Metric                    TXL     1×DR      TXL     2×DR
        Survival (≥80%)           100.0%  PASS       80.0%  PASS
        Vel RMSE (<0.30 m/s)       0.084  PASS       0.166  PASS

    With the rough scene XML, the "1×DR" and "2×DR" labels are still emitted
    but represent training-DR-on-rough vs 2×DR-on-rough. We pull both.
    """
    rows = []
    for terrain in ("low", "high"):
        for label, display in [
            ("baseline", "MLP Baseline"),
            ("txl_old",  "TXL (older)"),
            ("txlr",     "TXL-Random"),
            ("txl_new",  "TXL (latest)"),
        ]:
            path = ROUGH_MJ_DIR / f"mujoco_rough_{label}_{terrain}.txt"
            if not path.exists():
                continue
            text = path.read_text()
            surv_m = re.search(r"Survival \(≥80%\).*?\n", text)
            rmse_m = re.search(r"Vel RMSE.*?\n", text)
            surv_1x = surv_2x = rmse_1x = rmse_2x = "-"
            if surv_m:
                pcts = re.findall(r"(\d+\.\d+)%", surv_m.group(0))
                if len(pcts) >= 2:
                    surv_1x, surv_2x = f"{pcts[-2]}%", f"{pcts[-1]}%"
            if rmse_m:
                nums = re.findall(r"(\d+\.\d+)", rmse_m.group(0))
                if len(nums) >= 2:
                    rmse_1x, rmse_2x = nums[-2], nums[-1]
            r1 = grep_value(text, r"Cond 3\s+MuJoCo 1×DR\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)")
            r2 = grep_value(text, r"Cond 4\s+MuJoCo 2×DR\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)")
            rows.append({
                "terrain": "LOW (2-5cm)"  if terrain == "low" else "HIGH (5-10cm)",
                "model":   display,
                "surv_1x": surv_1x, "surv_2x": surv_2x,
                "rmse_1x": rmse_1x, "rmse_2x": rmse_2x,
                "rew_1x":  r1,      "rew_2x":  r2,
            })
    return rows


def parse_per_trial_survival(text: str) -> list[float]:
    """Parse the PER-TRIAL BREAKDOWN table's Survival% column."""
    # Slice out the table — between "PER-TRIAL BREAKDOWN" and the next === bar
    m = re.search(r"PER-TRIAL BREAKDOWN.*?\n=+\n", text, re.DOTALL)
    if not m:
        return []
    block = m.group(0)
    survs = []
    for line in block.splitlines():
        row = re.match(r"^\s+\d+\s+\d+\s+\d+\s+([\d.]+)%", line)
        if row:
            survs.append(float(row.group(1)))
    return survs


def parse_rough_survival_comparison() -> list[dict]:
    """Build the Trial-1 vs Per-trial-avg vs Full-episode survival table."""
    rows = []
    for label, display in ROUGH_MODELS:
        path = ROUGH_DIR / f"isaac_rough_{label}.txt"
        if not path.exists():
            rows.append({"model": display, "trial1": "-", "per_trial_avg": "-",
                         "last_trial": "-", "full_episode": "-"})
            continue
        text = path.read_text()
        full_episode = grep_value(text, r"Success rate\s*:\s*([\d.]+)\s*%")

        if label == "baseline":
            # MLP has no trials → all three columns collapse to the same number.
            rows.append({
                "model":         display,
                "trial1":        full_episode,
                "per_trial_avg": full_episode,
                "last_trial":    full_episode,
                "full_episode":  full_episode,
            })
            continue

        survs = parse_per_trial_survival(text)
        if survs:
            trial1 = f"{survs[0]:.1f}"
            avg    = f"{sum(survs) / len(survs):.1f}"
            last   = f"{survs[-1]:.1f}"
        else:
            trial1 = avg = last = "-"
        rows.append({
            "model":         display,
            "trial1":        trial1,
            "per_trial_avg": avg,
            "last_trial":    last,
            "full_episode":  full_episode,
        })
    return rows


def parse_adaptation_rough() -> list[dict]:
    """Per-trial adaptation table for the rough-field eval.

    For TXL models the multi-trial structure produces:
        Trial 1   — cold KV cache, no in-context info yet
        All-avg   — mean over all attempted trials of all episodes
        Last trial (cond) — last trial, survivors only (fully adapted)

    Adaptation gain = (last-trial r/s) − (trial-1 r/s).
    MLP baseline has no trials, so columns Trial-1 / Last collapse to the
    single rew/step value and the adaptation column is by definition 0.
    """
    rows = []
    for label, display in ROUGH_MODELS:
        path = ROUGH_DIR / f"isaac_rough_{label}.txt"
        if not path.exists():
            rows.append({"model": display, "trial1": "-", "all_avg": "-",
                         "last_cond": "-", "gain": "-"})
            continue
        text = path.read_text()

        # All-trial average + last-trial conditional are in the headline block.
        all_avg = grep_value(text, r"Cum\. rew/step\s*:\s*([+\-\d.]+)\s*±")
        last_cond = grep_value(text, r"Cond\. last r/s\s*:\s*([+\-\d.]+)\s*±")

        # Trial-1 rew/step is in the PER-TRIAL BREAKDOWN table.
        # Row format: "    1   48   36   75.0%  2.5052  0.9348 ..."
        trial1_m = re.search(
            r"^\s+1\s+\d+\s+\d+\s+[\d.]+%\s+([+\-\d.]+)",
            text, re.MULTILINE,
        )
        trial1 = trial1_m.group(1) if trial1_m else "-"

        # Baseline is single-trial: no per-trial table → use all_avg for both
        # Trial-1 and Last-cond columns so the row stays readable.
        if label == "baseline":
            trial1 = all_avg
            last_cond = all_avg
            gain = "0.000"
        else:
            try:
                gain = f"{float(last_cond) - float(trial1):+.4f}"
            except (ValueError, TypeError):
                gain = "-"

        rows.append({
            "model":     display,
            "trial1":    trial1,
            "all_avg":   all_avg,
            "last_cond": last_cond,
            "gain":      gain,
        })
    return rows

# Map label -> (DR condition, velocity command label)
CONDITIONS = [
    ("txl_1x",         "1×DR",     "vx=0.5 wz=0.0"),
    ("txl_1x_optA",    "1×DR",     "vx=1.0 wz=0.0"),
    ("txl_1x_optB",    "1×DR",     "vx=0.5 wz=1.0"),
    ("txl_2x",         "2×DR",     "vx=0.5 wz=0.0"),
    ("txl_2x_optA",    "2×DR",     "vx=1.0 wz=0.0"),
    ("txl_2x_optB",    "2×DR",     "vx=0.5 wz=1.0"),
    ("txl_2x_ec",      "2×DR+EC",  "vx=0.5 wz=0.0"),
    ("txl_2x_ec_optA", "2×DR+EC",  "vx=1.0 wz=0.0"),
    ("txl_2x_ec_optB", "2×DR+EC",  "vx=0.5 wz=1.0"),
]


def grep_value(text: str, pattern: str) -> str:
    """Return last match of pattern in text, or '-' if not found."""
    matches = re.findall(pattern, text)
    return matches[-1] if matches else "-"


def parse_isaac(label: str) -> dict:
    path = ISAAC_DIR / f"isaac_{label}.txt"
    if not path.exists():
        return {k: "MISSING" for k in
                ("survival", "cum_reward", "rew_per_step",
                 "last_rps_uncond", "last_rps_cond", "lin_track", "ang_track")}
    text = path.read_text()
    return {
        "survival":        grep_value(text, r"Success rate\s*:\s*([\d.]+)\s*%"),
        "cum_reward":      grep_value(text, r"Cum\. reward\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
        "rew_per_step":    grep_value(text, r"Cum\. rew/step\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
        "last_rps_uncond": grep_value(text, r"Last-trial r/s\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
        "last_rps_cond":   grep_value(text, r"Cond\. last r/s\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
        "lin_track":       grep_value(text, r"Lin vel track\s*:\s*([\d.]+\s*±\s*[\d.]+)"),
        "ang_track":       grep_value(text, r"Ang vel track\s*:\s*([\d.]+\s*±\s*[\d.]+)"),
    }


def parse_mujoco(label: str) -> dict:
    path = MUJOCO_DIR / f"mujoco_report_{label}.txt"
    if not path.exists():
        return {k: "MISSING" for k in
                ("mj_survival_1x", "mj_survival_2x",
                 "mj_rmse_1x", "mj_rmse_2x",
                 "mj_reward_1x", "mj_reward_2x")}
    text = path.read_text()
    # MuJoCo report has TXL 1×DR / 2×DR rows
    mj_surv_pat = r"TXL\s*\S*\s*1×DR.*?Survival.*?([\d.]+)\s*%"
    return {
        "mj_survival_1x":
            grep_value(text, r"TXL\s+1×DR\s+(?:Success|.+?Survival).*?([\d.]+)\s*%") or
            grep_value(text, r"Survival.*?TXL.*?1×.*?([\d.]+)\s*%"),
        "mj_survival_2x":
            grep_value(text, r"TXL\s+2×DR\s+(?:Success|.+?Survival).*?([\d.]+)\s*%"),
        "mj_rmse_1x":   grep_value(text, r"TXL\s+1×DR.*?RMSE.*?([\d.]+)"),
        "mj_rmse_2x":   grep_value(text, r"TXL\s+2×DR.*?RMSE.*?([\d.]+)"),
        "mj_reward_1x": grep_value(text, r"Cond 3\s+MuJoCo 1×DR\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
        "mj_reward_2x": grep_value(text, r"Cond 4\s+MuJoCo 2×DR\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)"),
    }


def parse_mujoco_simple(label: str) -> dict:
    """Simpler parse — extract survival% and RMSE from the SLIDE 23 table."""
    path = MUJOCO_DIR / f"mujoco_report_{label}.txt"
    if not path.exists():
        return {"mj_survival_1x": "-", "mj_survival_2x": "-",
                "mj_rmse_1x": "-", "mj_rmse_2x": "-",
                "mj_reward_1x": "-", "mj_reward_2x": "-"}
    text = path.read_text()
    # SLIDE 23 table has TXL 1× and TXL 2× columns only (baseline removed).
    # Pull all "NUMBER%  PASS|FAIL" pairs from the Survival line, and all
    # numeric values from the Vel RMSE line.
    surv_m = re.search(r"Survival \(≥80%\).*?\n", text)
    rmse_m = re.search(r"Vel RMSE.*?\n", text)
    out = {"mj_survival_1x": "-", "mj_survival_2x": "-",
           "mj_rmse_1x": "-", "mj_rmse_2x": "-"}
    if surv_m:
        pcts = re.findall(r"(\d+\.\d+)%", surv_m.group(0))
        if len(pcts) >= 2:
            out["mj_survival_1x"] = f"{pcts[-2]}%"
            out["mj_survival_2x"] = f"{pcts[-1]}%"
    if rmse_m:
        nums = re.findall(r"(\d+\.\d+)", rmse_m.group(0))
        if len(nums) >= 2:
            out["mj_rmse_1x"] = nums[-2]
            out["mj_rmse_2x"] = nums[-1]
    out["mj_reward_1x"] = grep_value(text, r"Cond 3\s+MuJoCo 1×DR\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)")
    out["mj_reward_2x"] = grep_value(text, r"Cond 4\s+MuJoCo 2×DR\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)")
    return out


def main():
    rows = []
    for label, dr_cond, vel_cmd in CONDITIONS:
        isaac = parse_isaac(label)
        mujoco = parse_mujoco_simple(label)
        rows.append({
            "label": label,
            "dr": dr_cond,
            "vel": vel_cmd,
            **isaac,
            **mujoco,
        })

    # ── Markdown report ──
    with open(OUT_MD, "w") as f:
        f.write("# TXL Evaluation Summary\n\n")
        f.write(f"Source: `{ISAAC_DIR}` + `{MUJOCO_DIR}`\n\n")

        f.write("## Isaac Lab — Per Condition\n\n")
        f.write("| Condition | Vel cmd | Survival | Cum. reward | Rew/step | Last r/s (cond.) | Lin track | Ang track |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for r in rows:
            f.write(f"| {r['dr']:8s} | {r['vel']:15s} | "
                    f"{r['survival']:>6}% | {r['cum_reward']:>20} | "
                    f"{r['rew_per_step']:>18} | {r['last_rps_cond']:>18} | "
                    f"{r['lin_track']:>14} | {r['ang_track']:>14} |\n")

        # MuJoCo eval reports both 1×DR and 2×DR internally per call; the only
        # axes that actually differ across the 9 saved files are velocity
        # command and ext-force-cap. Dedupe to 6 unique rows.
        seen = set()
        unique_mj = []
        for r in rows:
            key = (r["vel"], "EC" if "EC" in r["dr"] else "noEC")
            if key not in seen:
                seen.add(key)
                unique_mj.append(r)

        f.write("\n## MuJoCo (sim2sim) — Per Condition (deduped)\n\n")
        f.write("| Ext-force cap | Vel cmd | MJ surv 1×DR | MJ surv 2×DR | MJ RMSE 1×DR | MJ RMSE 2×DR | MJ reward 1×DR | MJ reward 2×DR |\n")
        f.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
        for r in unique_mj:
            cap = "EC=20N" if "EC" in r["dr"] else "off"
            f.write(f"| {cap:8s} | {r['vel']:15s} | "
                    f"{r['mj_survival_1x']:>10} | {r['mj_survival_2x']:>10} | "
                    f"{r['mj_rmse_1x']:>10} | {r['mj_rmse_2x']:>10} | "
                    f"{r['mj_reward_1x']:>20} | {r['mj_reward_2x']:>20} |\n")

        # ── Rough-field 4-model comparison ──
        rough_rows = parse_rough_field()
        if any(r["survival"] != "-" for r in rough_rows):
            f.write("\n## Rough Field (5×4 tiles, 2-5 cm bumps) — 4-Model Comparison\n\n")
            f.write("| Model | Survival | Cum. reward | Rew/step | Lin track |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            for r in rough_rows:
                f.write(f"| {r['model']:14s} | {r['survival']:>6}% | "
                        f"{r['cum_reward']:>20} | {r['rew_per_step']:>18} | "
                        f"{r['lin_track']:>14} |\n")

            # ── Survival comparison: Trial-1 vs per-trial avg vs last vs full episode ──
            f.write("\n### Survival: Trial-1 vs Per-trial avg vs Last-trial reached vs Full episode\n\n")
            f.write("Cold-start cost is in **Trial-1**.  Reliability *given the policy has adapted* is in **Per-trial avg** and **Last-trial reached**.  "
                    "**Full episode** requires surviving every trial in the run (TXL: ~5-13 trials, MLP: 1 trial of 20s).\n\n")
            f.write("| Model | Trial-1 survival | Per-trial avg | Last-trial reached | Full-episode success |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            surv_rows = parse_rough_survival_comparison()
            for r in surv_rows:
                f.write(f"| {r['model']:14s} | {r['trial1']:>13}% | "
                        f"{r['per_trial_avg']:>10}% | {r['last_trial']:>15}% | "
                        f"{r['full_episode']:>18}% |\n")

            # ── Last-trial only: head-to-head all 4 models ──
            f.write("\n### Last-Trial Performance (the fully-adapted state)\n\n")
            f.write("**Unconditional** = average across all 30 episodes (failed last trials = 0).  "
                    "**Conditional** = average only over survivors (true adapted performance).\n\n")
            f.write("| Model | Last-trial survival | Last-trial r/s (uncond.) | Last-trial r/s (cond.) | N survivors |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            for label, display in ROUGH_MODELS:
                path = ROUGH_DIR / f"isaac_rough_{label}.txt"
                if not path.exists():
                    continue
                text = path.read_text()
                surv  = grep_value(text, r"Last-trial rew\s*:.+?survival=([\d.]+)%")
                uncond = grep_value(text, r"Last-trial r/s\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)")
                cond   = grep_value(text, r"Cond\. last r/s\s*:\s*([+\-\d.]+\s*±\s*[\d.]+)")
                n_surv = grep_value(text, r"Cond\. last r/s.*?N=(\d+)")
                f.write(f"| {display:14s} | {surv:>8}% | "
                        f"{uncond:>20} | {cond:>20} | {n_surv:>10} |\n")

            # ── Adaptation comparison: Trial-1 vs All-avg vs Last-trial ──
            f.write("\n### Adaptation: Trial-1 vs All-trial avg vs Last-trial (rew/step)\n\n")
            f.write("If TXL adapts via KV cache, **Last** > **Trial-1**.  "
                    "If it generalizes well, **Last** approaches or beats the **MLP baseline** column.\n\n")
            f.write("| Model | Trial-1 r/s | All-trial avg r/s | Last-trial r/s (cond.) | Adapt. gain (Last − Trial1) |\n")
            f.write("|---|---:|---:|---:|---:|\n")
            adapt_rows = parse_adaptation_rough()
            for r in adapt_rows:
                f.write(f"| {r['model']:14s} | {r['trial1']:>10} | "
                        f"{r['all_avg']:>16} | {r['last_cond']:>20} | "
                        f"{r['gain']:>22} |\n")

        # ── MuJoCo rough field 4-model × 2-terrain comparison ──
        mj_rough = parse_mujoco_rough()
        if mj_rough:
            f.write("\n## MuJoCo Rough Field — 4 Models × 2 Terrain Levels\n\n")
            f.write("Each scene has a flat 1 m platform at origin (safe spawn) surrounded by uniform random bumps.  "
                    "1×DR and 2×DR refer to the domain-randomisation scale applied on top of the rough terrain.\n\n")
            f.write("| Terrain | Model | Surv 1×DR | Surv 2×DR | RMSE 1×DR | RMSE 2×DR | Reward 1×DR | Reward 2×DR |\n")
            f.write("|---|---|---:|---:|---:|---:|---:|---:|\n")
            for r in mj_rough:
                f.write(f"| {r['terrain']:14s} | {r['model']:14s} | "
                        f"{r['surv_1x']:>8} | {r['surv_2x']:>8} | "
                        f"{r['rmse_1x']:>8} | {r['rmse_2x']:>8} | "
                        f"{r['rew_1x']:>18} | {r['rew_2x']:>18} |\n")

        f.write("\n## Legend\n\n")
        f.write("- **1×DR** — training-distribution DR ranges\n")
        f.write("- **2×DR** — 2× amplified DR (OOD)\n")
        f.write("- **2×DR+EC** — 2× DR with ext-force capped at 20 N\n")
        f.write("- **vel** — commanded body velocities (vx [m/s], wz [rad/s])\n")
        f.write("- **Cond. last r/s** — last-trial reward/step on surviving episodes (true adapted performance)\n")
        f.write("- **MJ surv** — episode-survival% in MuJoCo at the given DR scale\n")

    # ── CSV for downstream tooling ──
    with open(OUT_CSV, "w", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    # ── Console preview ──
    print(f"\nWrote:\n  {OUT_MD}\n  {OUT_CSV}\n")
    print("─" * 110)
    print(f"{'Cond':10s}  {'Vel':16s}  {'IsaSurv':>8}  {'IsaCumRew':>22}  {'MjSurv1×':>10}  {'MjSurv2×':>10}  {'MjRMSE2×':>10}")
    print("─" * 110)
    for r in rows:
        print(f"{r['dr']:10s}  {r['vel']:16s}  "
              f"{r['survival']:>7}%  {r['cum_reward']:>22}  "
              f"{r['mj_survival_1x']:>10}  {r['mj_survival_2x']:>10}  "
              f"{r['mj_rmse_2x']:>10}")
    print("─" * 110)


if __name__ == "__main__":
    main()
