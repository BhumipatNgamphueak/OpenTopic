"""
Plot the fixed-9-trial adaptation curve from logs/mujoco_fixed9/.

This eval is the gold-standard methodology for adaptation analysis:
  * Fixed num_trials = 9 (no random schedule, no num_trials sampling)
  * Continue past fall (no survivor bias)
  * → N=30 at every trial slot for every model.
"""
from __future__ import annotations

import json
import os
import sys
from glob import glob

import matplotlib.pyplot as plt
import numpy as np

# Script lives in logs/_scripts/; data + figures sit one level up at logs/.
_LOGS_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXED9_DIR = os.path.join(_LOGS_DIR, "mujoco_fixed9")
OUT_DIR    = os.path.join(_LOGS_DIR, "figures", "fixed9")
os.makedirs(OUT_DIR, exist_ok=True)

C = {"base_1x": "#1976D2", "base_2x": "#90CAF9",
     "txl_1x":  "#D32F2F", "txl_2x":  "#FFAB91"}

TRIAL_STEPS = 750  # 15s × 50Hz


def plot_one(path: str):
    d = json.load(open(path))
    fname = os.path.basename(path).replace(".json", "")
    K = d["num_trials"]
    vx, vy, wz = d["vel_cmd"]
    cmd_str = f"vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}"

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.suptitle(
        f"Fixed-{K}-Trial Adaptation Curve  [{cmd_str}]\n"
        f"N=30 at every trial slot · continue past fall · no survivor bias",
        fontsize=10.5, fontweight="bold",
    )

    # ── LEFT: per-trial reward/step ─────────────────────────────────────────
    ax = axes[0]
    for cond_key, color, label in [
        ("baseline_1x", C["base_1x"], "Baseline 1×DR"),
        ("baseline_2x", C["base_2x"], "Baseline 2×DR"),
        ("txl_1x",      C["txl_1x"],  "TXL-P12 1×DR"),
        ("txl_2x",      C["txl_2x"],  "TXL-P12 2×DR"),
    ]:
        c = d["conditions"][cond_key]
        tr = c["raw"]["trial_rewards"]   # 30 × K
        arr = np.array(tr) / TRIAL_STEPS  # rps per episode per trial
        ks = list(range(1, K + 1))
        means = arr.mean(axis=0)
        se = arr.std(axis=0) / np.sqrt(arr.shape[0])
        ls = "-" if "1x" in cond_key else "--"
        mk = "s" if "baseline" in cond_key else "o"
        ax.fill_between(ks, means - se, means + se, color=color, alpha=0.18)
        ax.plot(ks, means, marker=mk, ms=6, linestyle=ls,
                color=color, lw=1.8, label=label)
    ax.set_xticks(range(1, K + 1))
    ax.set_xlim(0.5, K + 0.5)
    ax.set_xlabel(f"Trial Number (1 .. {K})")
    ax.set_ylabel("Reward / Step")
    ax.set_title(f"Reward / Step per Trial  (n=30 every slot)", fontsize=10)
    ax.axhline(0, color="k", lw=0.5, alpha=0.3)
    ax.legend(loc="best", fontsize=8.5, ncol=2, framealpha=0.95)
    ax.grid(alpha=0.25)

    # ── RIGHT: per-trial survival ───────────────────────────────────────────
    ax = axes[1]
    for cond_key, color, label in [
        ("baseline_1x", C["base_1x"], "Baseline 1×DR"),
        ("baseline_2x", C["base_2x"], "Baseline 2×DR"),
        ("txl_1x",      C["txl_1x"],  "TXL-P12 1×DR"),
        ("txl_2x",      C["txl_2x"],  "TXL-P12 2×DR"),
    ]:
        c = d["conditions"][cond_key]
        ts = c["raw"]["trial_survived"]  # 30 × K booleans
        arr = np.array(ts, dtype=float)
        ks = list(range(1, K + 1))
        means = arr.mean(axis=0) * 100.0
        # binomial SE
        n = arr.shape[0]
        p = means / 100.0
        se = 100.0 * np.sqrt(p * (1 - p) / n)
        ls = "-" if "1x" in cond_key else "--"
        mk = "s" if "baseline" in cond_key else "o"
        ax.fill_between(ks, means - se, means + se, color=color, alpha=0.18)
        ax.plot(ks, means, marker=mk, ms=6, linestyle=ls,
                color=color, lw=1.8, label=label)
    ax.axhline(80, color="crimson", ls=":", lw=1.0, alpha=0.7)
    ax.text(K + 0.05, 80.5, "80%", fontsize=7.5, color="crimson")
    ax.set_xticks(range(1, K + 1))
    ax.set_xlim(0.5, K + 0.5)
    ax.set_ylim(0, 105)
    ax.set_xlabel(f"Trial Number (1 .. {K})")
    ax.set_ylabel("Survival Rate (%)")
    ax.set_title(f"Per-Trial Survival  (n=30 every slot, binomial SE)", fontsize=10)
    ax.legend(loc="best", fontsize=8.5, ncol=2, framealpha=0.95)
    ax.grid(alpha=0.25)

    fig.text(0.5, -0.01,
             "Continue-past-fall semantics: every episode runs all "
             f"{K} trials regardless of failures.  No survivor selection bias.",
             ha="center", fontsize=8, color="darkblue")
    fig.tight_layout(rect=[0, 0.02, 1, 1])
    for ext in ("pdf", "png"):
        out = os.path.join(OUT_DIR, f"{fname}.{ext}")
        fig.savefig(out, bbox_inches="tight", dpi=150 if ext == "png" else None)
    plt.close(fig)
    print(f"  ✓  {fname}.{{pdf,png}}")


if __name__ == "__main__":
    paths = sorted(glob(os.path.join(FIXED9_DIR, "*.json")))
    if not paths:
        print(f"No JSONs found in {FIXED9_DIR}")
        sys.exit(0)
    print(f"Plotting {len(paths)} fixed-9 eval(s) → {OUT_DIR}/")
    for p in paths:
        plot_one(p)
    print("Done.")
