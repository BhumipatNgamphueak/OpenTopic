"""
Sim2Sim Transfer — Visualization Script (v3, academic edition)
Unitree Go2 Locomotion | Baseline vs TXL vs TXL_Random
IsaacSim → MuJoCo transfer evaluation

Every panel label follows the pattern:
  [Simulator · Trial Type · DR Condition]
  e.g. "[IsaacSim · All-Episode · 1×DR Training]"

Terminology used throughout:
  1×DR       = training-range domain randomization
  2×DR (OOD) = doubled DR ranges, out-of-distribution test
  ExtCap20   = extended-capacity 20-trial ablation — NOT shown in this script
  All-Episode  = cumulative over ALL trials (includes failed episodes)
  Last-Trial   = final trial window only, survivors only
  G(π)       = MuJoCo 1×DR rps / Isaac 1×DR rps × 100%  [target ≥60%]
  OOD gap    = Isaac 2×DR rps / Isaac 1×DR rps × 100%   [target ≥70%]
  Comb. gap  = MuJoCo 2×DR rps / Isaac 1×DR rps × 100%  [target ≥40%]

Normalization:
  Isaac  : reward/step = directly reported by eval script
  MuJoCo all-episode : cum_reward / 3750 steps (5 trials × 15 s × 50 Hz)
  MuJoCo last-trial  : last_reward / 750 steps (1 trial × 15 s × 50 Hz)

Data sources:
  logs/isaac_baseline_1x.txt / isaac_baseline_2x.txt
  logs/isaac_txl_1x.txt      / isaac_txl_2x.txt
  logs/isaac_txlr_1x.txt     / isaac_txlr_2x.txt
  logs/mujoco_report_txl.txt
  logs/mujoco_report_txlr.txt
  logs/isaac_eval_3models.txt
"""

import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STYLE
# ─────────────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":       "DejaVu Sans",
    "font.size":         10,
    "axes.titlesize":    11,
    "axes.labelsize":    10,
    "xtick.labelsize":   9,
    "ytick.labelsize":   9,
    "legend.fontsize":   9,
    "legend.framealpha": 0.85,
    "figure.dpi":        150,
    "axes.grid":         True,
    "grid.alpha":        0.30,
    "grid.linestyle":    "--",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})

C  = {"base": "#2196F3",   # blue
      "txl":  "#E53935",   # red
      "txlr": "#43A047"}   # green

A1 = 0.88   # alpha for 1×DR bars
A2 = 0.55   # alpha for 2×DR bars
H2 = "//"   # hatch for 2×DR

MUJOCO_FULL_STEPS  = 3750   # 5 trials × 15 s × 50 Hz
MUJOCO_TRIAL_STEPS = 750    # 1 trial  × 15 s × 50 Hz

# ─────────────────────────────────────────────────────────────────────────────
# DATA — Isaac Sim  (from log files, verbatim)
# ─────────────────────────────────────────────────────────────────────────────
ISC = {
    #           surv   rps_all  rps_all_std  cond_last cond_std  err    err_std
    "B1":  dict(surv=100.0, rps=2.7037, rps_s=0.0893, cond=2.7037, cond_s=0.0893,
                err=0.0977, err_s=0.0387),
    "B2":  dict(surv=46.7,  rps=1.2275, rps_s=1.6474, cond=2.2341, cond_s=0.3606,
                err=0.3306, err_s=0.2537),
    "T1":  dict(surv=80.0,  rps=2.2457, rps_s=0.9985, cond=2.7507, cond_s=0.2094,
                err=0.1496, err_s=0.1540),
    "T2":  dict(surv=30.0,  rps=0.9126, rps_s=1.4262, cond=2.6368, cond_s=0.1138,
                err=0.3771, err_s=0.2665),
    "R1":  dict(surv=93.3,  rps=2.6259, rps_s=0.5472, cond=2.7649, cond_s=0.0719,
                err=0.1246, err_s=0.1023),
    "R2":  dict(surv=6.7,   rps=1.2240, rps_s=1.2389, cond=2.4467, cond_s=0.1693,
                err=0.3497, err_s=0.2380),
}

# Isaac per-trial  (trial_num, survival%, rew/step, track_err)
# TXL 1×DR : 7 trials   TXL_R 1×DR : 15 trials
# TXL 2×DR : 3 trials   TXL_R 2×DR : 4 trials
ITRL = {
    "T1": [(1,86.0,2.6527,0.1018),(2,100.,2.7834,0.0759),(3,100.,2.7950,0.0791),
           (4,100.,2.7879,0.0804),(5,100.,2.7990,0.0778),(6,100.,2.8214,0.0786),
           (7,100.,2.8212,0.0800)],
    "T2": [(1,61.4,2.2936,0.1328),(2,81.0,2.5996,0.1253),(3,100.,2.6046,0.1281)],
    "R1": [(1,95.5,2.7315,0.1054),(2,100.,2.7847,0.0954),(3,100.,2.7682,0.0843),
           (4,100.,2.7886,0.0907),(5,100.,2.7952,0.0938),(6,100.,2.7785,0.0980),
           (7,100.,2.7614,0.0989),(8,100.,2.7609,0.1032),(9,100.,2.7343,0.1034),
           (10,100.,2.7332,0.1038),(11,100.,2.7052,0.1026),(12,100.,2.6247,0.0844),
           (13,100.,2.6996,0.0994),(14,100.,2.7321,0.1011),(15,100.,2.6914,0.1000)],
    "R2": [(1,53.5,2.4573,0.1470),(2,50.0,2.1615,0.1572),
           (3,100.,2.6603,0.1168),(4,100.,2.5647,0.1627)],
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA — MuJoCo  (from mujoco_report_txl.txt and mujoco_report_txlr.txt)
# ─────────────────────────────────────────────────────────────────────────────
MUJ = {
    "B1":  dict(surv=100.0, cum=9831.2,  cum_s=139.3,
                last_rew=1965.0, last_s=30.2,    last_surv=100.0,
                vel_rmse=0.065, fwd=6.93, fwd_s=0.19),
    "B2":  dict(surv=80.0,  cum=8638.8,  cum_s=1134.3,
                last_rew=1732.5, last_s=343.3,   last_surv=96.7,
                vel_rmse=0.113, fwd=6.65, fwd_s=0.58),
    "T1":  dict(surv=100.0, cum=10012.7, cum_s=127.5,
                last_rew=2003.3, last_s=25.7,    last_surv=100.0,
                vel_rmse=0.078, fwd=6.52, fwd_s=0.13),
    "T2":  dict(surv=63.3,  cum=7312.1,  cum_s=3744.5,
                last_rew=1231.3, last_s=1093.0,  last_surv=63.3,
                vel_rmse=0.143, fwd=5.77, fwd_s=1.53),
    "R1":  dict(surv=100.0, cum=10058.5, cum_s=88.6,
                last_rew=2012.6, last_s=18.3,    last_surv=100.0,
                vel_rmse=0.094, fwd=6.23, fwd_s=0.30),
    "R2":  dict(surv=53.3,  cum=7519.8,  cum_s=3002.7,
                last_rew=1477.1, last_s=649.2,   last_surv=60.0,
                vel_rmse=0.159, fwd=5.29, fwd_s=0.88),
}

# MuJoCo per-trial  (trial_num, survival%, mean_reward, std)
# Both TXL and TXL_R have 5 trials — x-axis is consistent
MTRL = {
    "T1": [(1,100.,1998.6,26.7), (2,100.,2004.1,26.1), (3,100.,2003.7,24.0),
           (4,100.,2003.1,26.9), (5,100.,2003.3,25.7)],
    "T2": [(1,93.3,1831.1,366.5),(2,90.0,1640.9,818.8),(3,92.6,1733.1,785.9),
           (4,92.0,1526.2,1057.7),(5,82.6,1315.4,1196.8)],
    "R1": [(1,100.,2010.3,17.0), (2,100.,2012.5,18.9), (3,100.,2011.3,17.8),
           (4,100.,2011.8,20.3), (5,100.,2012.6,18.3)],
    "R2": [(1,83.3,1699.2,498.8),(2,86.7,1709.4,495.1),(3,88.5,1748.5,470.9),
           (4,87.0,1807.2,400.8),(5,90.0,1815.6,389.2)],
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA — Behaviour metrics (MuJoCo, from mujoco_report_txl/txlr)
# ─────────────────────────────────────────────────────────────────────────────
BEH = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.4317,0.0508),"B2":(0.3823,0.0648),
         "T1":(0.3391,0.0567),"T2":(0.3213,0.0732),
         "R1":(0.3192,0.0561),"R2":(0.2926,0.0770),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0006,0.0001),"B2":(0.0010,0.0010),
         "T1":(0.0005,0.0001),"T2":(0.0015,0.0023),
         "R1":(0.0005,0.0001),"R2":(0.0013,0.0021),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(1.1015,0.1090),"B2":(1.3165,0.2194),
         "T1":(1.1902,0.1583),"T2":(1.2725,0.2803),
         "R1":(1.0599,0.1298),"R2":(1.2601,0.2456),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(0.2174,0.0303),"B2":(0.4050,0.2139),
         "T1":(0.1670,0.0313),"T2":(0.5750,1.0516),
         "R1":(0.2240,0.0523),"R2":(0.6045,0.7838),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0000,0.0000),"B2":(0.0001,0.0001),
         "T1":(0.0000,0.0000),"T2":(0.0002,0.0005),
         "R1":(0.0000,0.0000),"R2":(0.0002,0.0003),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.2776,0.0718),"B2":(0.1690,0.0948),
         "T1":(0.1658,0.0630),"T2":(0.1147,0.0840),
         "R1":(0.1490,0.0720),"R2":(0.0951,0.0811),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0025,0.0075),"B2":(0.0187,0.0233),
         "T1":(0.0256,0.0527),"T2":(0.0472,0.0765),
         "R1":(0.0191,0.0308),"R2":(0.0516,0.1121),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(11.13,0.92),"B2":(13.92,3.75),
         "T1":(11.30,0.87),"T2":(13.50,4.92),
         "R1":(11.69,0.86),"R2":(13.74,4.34),"up":False},
}

# ─────────────────────────────────────────────────────────────────────────────
# SHARED HELPERS
# ─────────────────────────────────────────────────────────────────────────────
def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓  {name}.pdf / .png")


def group_bars(ax, x, v1, e1, v2, e2, color, w=0.30, label1="1×DR Training", label2="2×DR (OOD)"):
    """Draw a pair of bars (1×DR solid | 2×DR hatched) centred on x."""
    ax.bar(x - w/2, v1, width=w, color=color, alpha=A1,
           edgecolor="white", linewidth=0.5, label=label1)
    ax.errorbar(x - w/2, v1, yerr=e1, fmt="none",
                ecolor="black", elinewidth=1.0, capsize=3, capthick=1.0)
    ax.bar(x + w/2, v2, width=w, color=color, alpha=A2,
           hatch=H2, edgecolor="white", linewidth=0.5, label=label2)
    ax.errorbar(x + w/2, v2, yerr=min(e2, v2 * 0.95 + 0.01), fmt="none",
                ecolor="black", elinewidth=1.0, capsize=3, capthick=1.0)


def legend_patches():
    """Shared legend elements used across reward-comparison figures."""
    import matplotlib.patches as mp
    return [
        mp.Patch(color=C["base"], alpha=A1, label="Baseline"),
        mp.Patch(color=C["txl"],  alpha=A1, label="TXL"),
        mp.Patch(color=C["txlr"], alpha=A1, label="TXL_Random"),
        mp.Patch(facecolor="white", edgecolor="gray",
                 hatch=H2, label="2×DR (OOD) — doubled domain ranges"),
    ]


def col(trl, i):
    return [t[i] for t in trl]


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 1  — IsaacSim reward comparison
#  Two panels: (A) All-episode  (B) Last-trial survivors only
# ══════════════════════════════════════════════════════════════════════════════
def fig1_isaac_reward():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        "Reward / Step — IsaacSim Evaluation  (N = 30 episodes per condition)\n"
        "1×DR = training distribution  |  2×DR (OOD) = doubled domain ranges  "
        "|  Note: ExtCap20 ablation not shown here",
        fontsize=10.5, fontweight="bold")

    xs = [0, 1, 2]
    lbl = ["Baseline", "TXL", "TXL_Random"]

    # ── (A): All-Episode — cumulative reward / step over whole episode ────────
    ax1.set_title("(A) All-Episode Reward / Step\n"
                  "[IsaacSim · All Trials · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        group_bars(ax1, x,
                   ISC[m1]["rps"], ISC[m1]["rps_s"],
                   ISC[m2]["rps"], ISC[m2]["rps_s"], c)
    ax1.set_xticks(xs); ax1.set_xticklabels(lbl)
    ax1.set_ylabel("Reward / Step  [mean ± std]")
    ax1.text(0.5, -0.19,
             "Cumulative reward over the entire episode, normalised by episode length.\n"
             "Includes all episodes — failed episodes penalise the average.",
             ha="center", transform=ax1.transAxes, fontsize=7.5, color="gray")

    # ── (B): Last-Trial — final trial only, survivors only ───────────────────
    ax2.set_title("(B) Last-Trial Reward / Step (Survivors Only)\n"
                  "[IsaacSim · Final Trial · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        group_bars(ax2, x,
                   ISC[m1]["cond"], ISC[m1]["cond_s"],
                   ISC[m2]["cond"], ISC[m2]["cond_s"], c)
    ax2.set_xticks(xs); ax2.set_xticklabels(lbl)
    ax2.set_ylabel("Reward / Step  [mean ± std, survivors only]")
    ax2.text(0.5, -0.19,
             "Reward in the final trial only — episodes that survived to the end.\n"
             "Shows true adapted performance; Baseline: no memory (single trial).",
             ha="center", transform=ax2.transAxes, fontsize=7.5, color="gray")

    top = 3.5
    ax1.set_ylim(0, top); ax2.set_ylim(0, top)

    handles = legend_patches()
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, "fig1_reward_comparison")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 2  — MuJoCo reward comparison
#  IDENTICAL structure to FIG 1 (IsaacSim) — y-axis also matched for comparison
# ══════════════════════════════════════════════════════════════════════════════
def fig2_mujoco_reward():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        "Reward / Step — MuJoCo Sim2Sim Evaluation  (N = 30 episodes per condition)\n"
        "5 trials × 15 s = 75 s total  |  TXL/TXL_R: KV-cache persists across trials  "
        "|  Baseline: memory fully reset each trial",
        fontsize=10, fontweight="bold")

    xs = [0, 1, 2]
    lbl = ["Baseline", "TXL", "TXL_Random"]

    def rps_all(k):   return MUJ[k]["cum"]      / MUJOCO_FULL_STEPS
    def rps_all_s(k): return MUJ[k]["cum_s"]    / MUJOCO_FULL_STEPS
    def rps_last(k):  return MUJ[k]["last_rew"] / MUJOCO_TRIAL_STEPS
    def rps_last_s(k):return MUJ[k]["last_s"]   / MUJOCO_TRIAL_STEPS

    # ── (A): All-Episode — cumulative reward / step ───────────────────────────
    ax1.set_title("(A) All-Episode Reward / Step\n"
                  "[MuJoCo Sim2Sim · All 5 Trials · 1×DR Training vs 2×DR OOD]",
                  fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        group_bars(ax1, x,
                   rps_all(m1), rps_all_s(m1),
                   rps_all(m2), rps_all_s(m2), c)
    ax1.set_xticks(xs); ax1.set_xticklabels(lbl)
    ax1.set_ylabel("Reward / Step  [mean ± std]")
    ax1.text(0.5, -0.19,
             "Sum of reward across all 5 trials per episode, normalised by episode length (3750 steps).\n"
             "Includes failed episodes — low survival pulls the mean down.",
             ha="center", transform=ax1.transAxes, fontsize=7.5, color="gray")

    # ── (B): Last-Trial — Trial 5 only, per-step reward ──────────────────────
    ax2.set_title("(B) Last-Trial Reward / Step (Trial 5 Only)\n"
                  "[MuJoCo Sim2Sim · Trial 5 · 1×DR Training vs 2×DR OOD]",
                  fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        group_bars(ax2, x,
                   rps_last(m1), rps_last_s(m1),
                   rps_last(m2), rps_last_s(m2), c)
    ax2.set_xticks(xs); ax2.set_xticklabels(lbl)
    ax2.set_ylabel("Reward / Step  [mean ± std]")
    ax2.text(0.5, -0.19,
             "Reward/step of Trial 5 only — measures performance after 4 prior trials of in-context adaptation.\n"
             "Baseline has no memory (full reset); TXL/TXL_R carry KV cache from Trials 1–4.",
             ha="center", transform=ax2.transAxes, fontsize=7.5, color="gray")

    top = 3.5
    ax1.set_ylim(0, top); ax2.set_ylim(0, top)

    handles = legend_patches()
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, "fig2_mujoco_reward_survival")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 3  — IsaacSim in-context adaptation curves (per trial)
#  TXL vs TXL_R overlapping on SAME x-axis for each DR condition
#  ✕ marker where the shorter series ends
#
#  IMPORTANT — Baseline reference for 2×DR (OOD) panels:
#    Uses ISC["B2"]["cond"] = 2.2341 (survivors-only conditional reward),
#    NOT ISC["B2"]["rps"] = 1.2275 (all-episode including failures).
#    This is the fair comparison: both TXL per-trial data and the baseline
#    reference reflect performance conditioned on survival.
# ══════════════════════════════════════════════════════════════════════════════
def fig3_isaac_adaptation():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "In-Context Adaptation Curves — TXL vs TXL_Random  [IsaacSim]\n"
        "Each point = conditional reward/survival in that trial  "
        "|  Dash-dot = Baseline reference (no memory)  |  ✕ = series end",
        fontsize=10, fontweight="bold")

    def plot_panel(ax, trls_t, trls_r, col_idx, baseline_val, ylabel, title,
                   ylim=None, threshold=None, baseline_label=None):
        ts_t = col(trls_t, 0); ys_t = col(trls_t, col_idx)
        ts_r = col(trls_r, 0); ys_r = col(trls_r, col_idx)
        xmax = max(ts_t[-1], ts_r[-1])

        ax.plot(ts_t, ys_t, "o-",  color=C["txl"],  lw=2.0, ms=6, label="TXL")
        ax.plot(ts_r, ys_r, "s--", color=C["txlr"], lw=2.0, ms=6, label="TXL_Random")

        if ts_t[-1] < ts_r[-1]:
            ax.plot(ts_t[-1], ys_t[-1], "x", color=C["txl"],  ms=11, mew=2.5,
                    label="TXL endpoint (✕)")
        elif ts_r[-1] < ts_t[-1]:
            ax.plot(ts_r[-1], ys_r[-1], "x", color=C["txlr"], ms=11, mew=2.5,
                    label="TXL_R endpoint (✕)")

        lbl = baseline_label if baseline_label else f"Baseline ({baseline_val:.3g})"
        ax.axhline(baseline_val, color=C["base"], ls="-.", lw=1.5, alpha=0.8, label=lbl)
        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.1, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel("Trial Number within Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_xticks(range(1, xmax + 1))
        if ylim: ax.set_ylim(*ylim)
        ax.legend(fontsize=8.5, loc="lower right")

    # ── Top row: Reward / Step ────────────────────────────────────────────────
    plot_panel(axes[0, 0], ITRL["T1"], ITRL["R1"], col_idx=2,
               baseline_val=ISC["B1"]["rps"],
               baseline_label=f"Baseline rps={ISC['B1']['rps']:.3f} (single trial, no memory)",
               ylabel="Reward / Step",
               title="Reward / Step per Trial\n[IsaacSim · 1×DR Training Distribution]",
               ylim=(2.0, 3.0))

    plot_panel(axes[0, 1], ITRL["T2"], ITRL["R2"], col_idx=2,
               baseline_val=ISC["B2"]["cond"],   # conditional on survival — fair comparison
               baseline_label=f"Baseline cond.={ISC['B2']['cond']:.3f} (survivors only, no memory)",
               ylabel="Reward / Step",
               title="Reward / Step per Trial\n[IsaacSim · 2×DR OOD — Out-of-Distribution]",
               ylim=(1.5, 3.0))

    # ── Bottom row: Survival % ────────────────────────────────────────────────
    plot_panel(axes[1, 0], ITRL["T1"], ITRL["R1"], col_idx=1,
               baseline_val=ISC["B1"]["surv"],
               baseline_label=f"Baseline surv.={ISC['B1']['surv']:.0f}%",
               ylabel="Survival Rate (%)",
               title="Survival Rate per Trial\n[IsaacSim · 1×DR Training Distribution]",
               ylim=(0, 115), threshold=80)

    plot_panel(axes[1, 1], ITRL["T2"], ITRL["R2"], col_idx=1,
               baseline_val=ISC["B2"]["surv"],
               baseline_label=f"Baseline surv.={ISC['B2']['surv']:.1f}% (all-ep, no memory)",
               ylabel="Survival Rate (%)",
               title="Survival Rate per Trial\n[IsaacSim · 2×DR OOD — Out-of-Distribution]",
               ylim=(0, 115), threshold=80)

    fig.text(0.5, 0.01,
             "Trial counts — 1×DR: TXL=7 trials, TXL_Random=15 trials (✕ marks where shorter series ends).  "
             "2×DR (OOD): TXL=3 trials, TXL_Random=4 trials.\n"
             "Reward/step reference for 2×DR uses Baseline conditional (survivors only) for a fair comparison.",
             ha="center", fontsize=8, color="dimgray",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, "fig3_txl_adaptation_curve")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 3b  — MuJoCo in-context adaptation curves (per trial)
#  Both TXL and TXL_R have 5 trials — x-axis is already consistent
# ══════════════════════════════════════════════════════════════════════════════
def fig3b_mujoco_adaptation():
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        "In-Context Adaptation Curves — TXL vs TXL_Random  [MuJoCo Sim2Sim]\n"
        "Each point = per-trial reward/survival  "
        "|  Shaded band = ±std  "
        "|  Dash-dot = Baseline Trial-5 reference (no memory, no adaptation)",
        fontsize=10, fontweight="bold")

    def plot_panel_muj(ax, trls_t, trls_r, col_idx,
                       baseline_val, ylabel, title, ylim=None, threshold=None,
                       baseline_label=None):
        ts_t  = col(trls_t, 0); ys_t  = col(trls_t, col_idx)
        ts_r  = col(trls_r, 0); ys_r  = col(trls_r, col_idx)

        if col_idx == 2:   # reward: draw std band
            std_t = col(trls_t, 3); std_r = col(trls_r, 3)
            lo_t = [max(0, y - min(s, 0.85*y)) for y, s in zip(ys_t, std_t)]
            hi_t = [y + min(s, 0.85*y)          for y, s in zip(ys_t, std_t)]
            lo_r = [max(0, y - min(s, 0.85*y)) for y, s in zip(ys_r, std_r)]
            hi_r = [y + min(s, 0.85*y)          for y, s in zip(ys_r, std_r)]
            ax.fill_between(ts_t, lo_t, hi_t, color=C["txl"],  alpha=0.15,
                            label="TXL ±std band")
            ax.fill_between(ts_r, lo_r, hi_r, color=C["txlr"], alpha=0.15,
                            label="TXL_R ±std band")

        ax.plot(ts_t, ys_t, "o-",  color=C["txl"],  lw=2.0, ms=6, label="TXL")
        ax.plot(ts_r, ys_r, "s--", color=C["txlr"], lw=2.0, ms=6, label="TXL_Random")

        lbl = baseline_label if baseline_label else f"Baseline T5 ({baseline_val:.3g})"
        ax.axhline(baseline_val, color=C["base"], ls="-.", lw=1.5, alpha=0.8, label=lbl)
        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.1, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel("Trial Number within Episode  (T1 = first trial, T5 = last trial)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        xmax = max(ts_t[-1], ts_r[-1])
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_xticks(range(1, xmax + 1))
        if ylim: ax.set_ylim(*ylim)
        ax.legend(fontsize=8, loc="lower right")

    # Baseline Trial-5 reward/step references (15 s trial = 750 steps)
    base_t5_1x = MUJ["B1"]["last_rew"] / MUJOCO_TRIAL_STEPS  # ≈ 2.620
    base_t5_2x = MUJ["B2"]["last_rew"] / MUJOCO_TRIAL_STEPS  # ≈ 2.310

    def to_rps(trls):
        return [(t[0], t[1], t[2]/MUJOCO_TRIAL_STEPS, t[3]/MUJOCO_TRIAL_STEPS)
                for t in trls]

    mt1_rps = to_rps(MTRL["T1"]); mr1_rps = to_rps(MTRL["R1"])
    mt2_rps = to_rps(MTRL["T2"]); mr2_rps = to_rps(MTRL["R2"])

    # ── Top row: Reward / Step ────────────────────────────────────────────────
    plot_panel_muj(axes[0, 0], mt1_rps, mr1_rps, col_idx=2,
                   baseline_val=base_t5_1x,
                   baseline_label=f"Baseline T5 rps={base_t5_1x:.3f} (no memory)",
                   ylabel="Reward / Step  (trial reward / 750 steps)",
                   title="Reward / Step per Trial\n[MuJoCo Sim2Sim · 1×DR Training Distribution]",
                   ylim=(2.50, 2.80))   # tight — near-ceiling for 1×DR (low variance)

    plot_panel_muj(axes[0, 1], mt2_rps, mr2_rps, col_idx=2,
                   baseline_val=base_t5_2x,
                   baseline_label=f"Baseline T5 rps={base_t5_2x:.3f} (no memory)",
                   ylabel="Reward / Step  (trial reward / 750 steps)",
                   title="Reward / Step per Trial\n[MuJoCo Sim2Sim · 2×DR OOD — Out-of-Distribution]",
                   ylim=(1.0, 3.5))    # wider — large std for 2×DR OOD

    # ── Bottom row: Survival % ────────────────────────────────────────────────
    plot_panel_muj(axes[1, 0], MTRL["T1"], MTRL["R1"], col_idx=1,
                   baseline_val=MUJ["B1"]["last_surv"],
                   baseline_label=f"Baseline T5 surv.={MUJ['B1']['last_surv']:.0f}%",
                   ylabel="Survival Rate (%)",
                   title="Survival Rate per Trial\n[MuJoCo Sim2Sim · 1×DR Training Distribution]",
                   ylim=(0, 115), threshold=80)

    plot_panel_muj(axes[1, 1], MTRL["T2"], MTRL["R2"], col_idx=1,
                   baseline_val=MUJ["B2"]["last_surv"],
                   baseline_label=f"Baseline T5 surv.={MUJ['B2']['last_surv']:.1f}%",
                   ylabel="Survival Rate (%)",
                   title="Survival Rate per Trial\n[MuJoCo Sim2Sim · 2×DR OOD — Out-of-Distribution]",
                   ylim=(0, 115), threshold=80)

    fig.text(0.5, 0.005,
             "Note: 1×DR y-axis (top-left) is intentionally narrow — all policies near ceiling.\n"
             "2×DR (OOD) y-axis (top-right) is wider to show the large spread from OOD failures.",
             ha="center", fontsize=8, color="dimgray",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, "fig3b_mujoco_adaptation_curve")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 8  — Three-model summary
#  Panels A & B = IsaacSim (all-ep, last-trial cond.)
#  Panel C = MuJoCo Sim2Sim (survival rate)
# ══════════════════════════════════════════════════════════════════════════════
def fig8_three_model_summary():
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        "Three-Model Summary — IsaacSim & MuJoCo Evaluation  (N = 30 episodes)\n"
        "Baseline = stateless MLP (no memory)  |  "
        "TXL / TXL_Random = Transformer-XL with KV-cache across trials",
        fontsize=10, fontweight="bold")

    xs = [0, 1, 2]
    lbl = ["Baseline", "TXL", "TXL_Random"]

    # ── (A): IsaacSim — All-Episode Reward / Step ────────────────────────────
    ax = axes[0]
    ax.set_title("(A) All-Episode Reward / Step\n[IsaacSim · All Trials · N=30]",
                 fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        group_bars(ax, x,
                   ISC[m1]["rps"], ISC[m1]["rps_s"],
                   ISC[m2]["rps"], ISC[m2]["rps_s"], c)
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Reward / Step  [mean ± std]")
    ax.set_ylim(0, 3.5)
    ax.text(0.5, -0.17,
            "Whole-episode cumulative reward / step — includes all episodes (failed penalise mean).",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── (B): IsaacSim — Last-Trial Conditional Reward / Step ─────────────────
    ax = axes[1]
    ax.set_title("(B) Last-Trial Reward / Step (Survivors Only)\n"
                 "[IsaacSim · Final Trial · Survivors Only]",
                 fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        group_bars(ax, x,
                   ISC[m1]["cond"], ISC[m1]["cond_s"],
                   ISC[m2]["cond"], ISC[m2]["cond_s"], c)
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Reward / Step  [mean ± std, survivors only]")
    ax.set_ylim(0, 3.5)
    ax.text(0.5, -0.17,
            "Conditional on survival: true adapted performance at the final trial.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── (C): MuJoCo Sim2Sim — Episode-Level Survival Rate ───────────────────
    ax = axes[2]
    ax.set_title("(C) Survival Rate\n[MuJoCo Sim2Sim · Episode-Level · ≥80% threshold]",
                 fontsize=10)
    w = 0.30
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, MUJ[m1]["surv"], width=w, color=c, alpha=A1,
               edgecolor="white", linewidth=0.5)
        ax.bar(x + w/2, MUJ[m2]["surv"], width=w, color=c, alpha=A2,
               hatch=H2, edgecolor="white", linewidth=0.5)
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85, label="80% threshold")
    ax.text(2.55, 81.5, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Survival Rate (%)"); ax.set_ylim(0, 115)
    ax.text(0.5, -0.17,
            "Episode survives if all 5 trials complete without fall.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    handles = legend_patches()
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save(fig, "fig8_three_model_summary")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 4  — Derived metrics: G(π), OOD gap, Combined gap
#  Note: ExtCap20 (extended 20-trial capacity ablation) is NOT shown here.
#        Only standard 1×DR and 2×DR (OOD) conditions are compared.
# ══════════════════════════════════════════════════════════════════════════════
def fig4_derived_metrics():
    S = MUJOCO_FULL_STEPS; T = MUJOCO_TRIAL_STEPS

    b_ref  = ISC["B1"]["rps"]    # 2.7037 — Baseline 1×DR reference
    t_ref  = ISC["T1"]["cond"]   # 2.7507 — TXL last-trial conditional (adapted)
    r_ref  = ISC["R1"]["cond"]   # 2.7649 — TXL_R last-trial conditional

    # G(π) = MuJoCo 1×DR rps / Isaac 1×DR rps × 100%
    gpi = {"Baseline": MUJ["B1"]["cum"]/S / b_ref * 100,
           "TXL":      MUJ["T1"]["cum"]/S / t_ref * 100,
           "TXL_R":    MUJ["R1"]["cum"]/S / r_ref * 100}

    # OOD gap: all-episode vs last-trial conditional
    ood_all  = {"Baseline": ISC["B2"]["rps"]  / b_ref * 100,
                "TXL":      ISC["T2"]["rps"]  / ISC["T1"]["rps"] * 100,
                "TXL_R":    ISC["R2"]["rps"]  / ISC["R1"]["rps"] * 100}
    ood_cond = {"Baseline": ISC["B2"]["cond"] / b_ref * 100,
                "TXL":      ISC["T2"]["cond"] / t_ref * 100,
                "TXL_R":    ISC["R2"]["cond"] / r_ref * 100}

    # Combined gap = MuJoCo 2×DR (OOD) rps / Isaac 1×DR rps × 100%
    comb = {"Baseline": MUJ["B2"]["cum"]/S / b_ref * 100,
            "TXL":      MUJ["T2"]["cum"]/S / t_ref * 100,
            "TXL_R":    MUJ["R2"]["cum"]/S / r_ref * 100}

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    fig.suptitle(
        "Derived Transfer Metrics — Sim2Sim Performance Gaps\n"
        "All values normalised to reward/step · 2×DR = OOD condition (doubled DR ranges)  "
        "|  ExtCap20 ablation excluded from this figure",
        fontsize=9.5, fontweight="bold")

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]
    cols = [C["base"], C["txl"], C["txlr"]]

    def bar_metric(ax, vals_all, vals_cond, title, threshold, ylabel, show_cond=True):
        w = 0.28
        for i, (va, vc, c) in enumerate(zip(vals_all.values(),
                                             vals_cond.values(), cols)):
            if show_cond:
                ax.bar(i - w/2, va, width=w, color=c, alpha=0.45,
                       edgecolor="white", label="All-episode" if i == 0 else None)
                ax.bar(i + w/2, vc, width=w, color=c, alpha=0.90,
                       edgecolor="white", label="Last-trial (adapted)" if i == 0 else None)
            else:
                ax.bar(i, va, width=0.5, color=c, alpha=0.88, edgecolor="white")
            ax.text(i - w/2 if show_cond else i, va + 1.5,
                    f"{va:.0f}%", ha="center", fontsize=7.5, color="dimgray")
            if show_cond:
                ax.text(i + w/2, vc + 1.5,
                        f"{vc:.0f}%", ha="center", fontsize=7.5, color=c)

        ax.axhline(threshold, color="crimson", ls="--", lw=1.3, alpha=0.85)
        ax.text(2.55, threshold + 1.5, f"Target ≥{threshold}%",
                fontsize=8, color="crimson", ha="right")
        ax.set_xticks(xs); ax.set_xticklabels(lbl)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=9.5)
        ax.set_ylim(0, 115)
        if show_cond:
            ax.legend(fontsize=8, loc="upper left")

    bar_metric(axes[0], gpi, gpi,
               "(A) Sim-to-Sim Retention G(π)\n"
               "= MuJoCo 1×DR / IsaacSim 1×DR × 100%\n"
               "[IsaacSim→MuJoCo · 1×DR Training · Target ≥60%]",
               60, "G(π) (%)", show_cond=False)

    bar_metric(axes[1], ood_all, ood_cond,
               "(B) OOD Robustness Gap\n"
               "= IsaacSim 2×DR / IsaacSim 1×DR × 100%\n"
               "[IsaacSim · 2×DR OOD vs 1×DR Training · Target ≥70%]",
               70, "OOD Gap (%)\nLight bar = all-episode  ·  Dark bar = last-trial (adapted)")

    bar_metric(axes[2], comb, comb,
               "(C) Combined Transfer + OOD Gap\n"
               "= MuJoCo 2×DR / IsaacSim 1×DR × 100%\n"
               "[IsaacSim→MuJoCo · 2×DR OOD · Target ≥40%]",
               40, "Combined Gap (%)", show_cond=False)

    fig.tight_layout()
    save(fig, "fig4_derived_metrics")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 5  — Task Success Criteria
#  Survival rate (IsaacSim + MuJoCo) and velocity tracking RMSE (MuJoCo)
# ══════════════════════════════════════════════════════════════════════════════
def fig5_task_success():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    fig.suptitle(
        "Task Success Criteria  (N = 30 episodes per condition)\n"
        "Survival: ≥80% of episodes complete without fall  |  "
        "Vel. RMSE: mean tracking error < 0.30 m/s\n"
        "Solid bars = 1×DR Training  |  Hatched bars = 2×DR (OOD) — doubled DR ranges",
        fontsize=10, fontweight="bold")

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]
    w = 0.28

    # ── (A): Survival Rate — IsaacSim ─────────────────────────────────────────
    ax = axes[0]
    ax.set_title("(A) Episode Survival Rate\n[IsaacSim · 1×DR Training vs 2×DR OOD · Threshold ≥80%]",
                 fontsize=9.5)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, ISC[m1]["surv"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, ISC[m2]["surv"], width=w, color=c, alpha=A2,
               hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85, label="80% threshold")
    ax.text(2.55, 82, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Survival Rate (%)"); ax.set_ylim(0, 115)

    # ── (B): Survival Rate — MuJoCo Sim2Sim ──────────────────────────────────
    ax = axes[1]
    ax.set_title("(B) Episode Survival Rate\n[MuJoCo Sim2Sim · 1×DR Training vs 2×DR OOD · Threshold ≥80%]",
                 fontsize=9.5)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, MUJ[m1]["surv"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["surv"], width=w, color=c, alpha=A2,
               hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85, label="80% threshold")
    ax.text(2.55, 82, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Survival Rate (%)"); ax.set_ylim(0, 115)

    # ── (C): Velocity Tracking RMSE — MuJoCo ─────────────────────────────────
    ax = axes[2]
    ax.set_title("(C) Velocity Tracking RMSE\n[MuJoCo Sim2Sim · 1×DR Training vs 2×DR OOD · Target <0.30 m/s]",
                 fontsize=9.5)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),
                                     ("T1","T2",C["txl"]),
                                     ("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, MUJ[m1]["vel_rmse"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["vel_rmse"], width=w, color=c, alpha=A2,
               hatch=H2, edgecolor="white")
    ax.axhline(0.30, color="crimson", ls="--", lw=1.3, alpha=0.85, label="0.30 m/s target")
    ax.text(2.55, 0.305, "0.30 m/s", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Velocity Tracking RMSE (m/s)")

    handles = legend_patches()
    fig.legend(handles=handles, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save(fig, "fig5_task_success")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 6  — Behavior Metrics (MuJoCo Sim2Sim)
#  8 locomotion quality metrics; gold border = best value per metric
# ══════════════════════════════════════════════════════════════════════════════
def fig6_behavior():
    metrics = list(BEH.keys())
    ncols = 4; nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 7))
    fig.suptitle(
        "Locomotion Behavior Metrics  [MuJoCo Sim2Sim · N = 30 episodes]\n"
        "Solid = 1×DR Training  |  Hatched = 2×DR (OOD)  |  Gold border = best value per metric",
        fontsize=11, fontweight="bold")

    keys_order = ["B1","B2","T1","T2","R1","R2"]
    xlbls = ["Base\n1×DR","Base\n2×DR","TXL\n1×DR","TXL\n2×DR","TXL_R\n1×DR","TXL_R\n2×DR"]
    bcolors = [C["base"],C["base"],C["txl"],C["txl"],C["txlr"],C["txlr"]]
    balphas = [A1, A2, A1, A2, A1, A2]
    bhatches = ["", H2, "", H2, "", H2]

    for idx, (metric, data) in enumerate(BEH.items()):
        ax = axes[idx // ncols][idx % ncols]
        vals = [data[k][0] for k in keys_order]
        stds = [data[k][1] for k in keys_order]
        up   = data["up"]

        rects = []
        for i, (v, s, c, a, h) in enumerate(zip(vals, stds, bcolors, balphas, bhatches)):
            r = ax.bar(i, v, width=0.68, color=c, alpha=a, hatch=h,
                       edgecolor="white", linewidth=0.5)
            rects.append(r[0])
            ax.errorbar(i, v, yerr=min(s, v * 0.9 + 1e-9), fmt="none",
                        ecolor="black", elinewidth=0.85, capsize=2.5, capthick=0.85)

        best_idx = int(np.argmax(vals)) if up else int(np.argmin(vals))
        rects[best_idx].set_edgecolor("goldenrod")
        rects[best_idx].set_linewidth(2.5)

        ax.set_xticks(range(6)); ax.set_xticklabels(xlbls, fontsize=7)
        ax.set_title(metric, fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4g"))
        for xv in [1.5, 3.5]:
            ax.axvline(xv, color="gray", ls=":", lw=0.7, alpha=0.5)

    import matplotlib.patches as mp
    handles = legend_patches() + [
        mp.Patch(facecolor="white", edgecolor="goldenrod",
                 linewidth=2.5, label="Best value per metric (gold border)")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.03), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, "fig6_behavior_metrics")


# ══════════════════════════════════════════════════════════════════════════════
#  FIG 7  — Complete results summary table
# ══════════════════════════════════════════════════════════════════════════════
def fig7_summary_table():
    S = MUJOCO_FULL_STEPS; T = MUJOCO_TRIAL_STEPS
    b_ref = ISC["B1"]["rps"]; t_ref = ISC["T1"]["cond"]; r_ref = ISC["R1"]["cond"]

    rows = [
        ["Baseline",
         ISC["B1"]["surv"], ISC["B2"]["surv"], MUJ["B1"]["surv"], MUJ["B2"]["surv"],
         ISC["B1"]["rps"], ISC["B2"]["rps"], ISC["B2"]["cond"],
         MUJ["B1"]["cum"]/S, MUJ["B2"]["cum"]/S,
         MUJ["B1"]["cum"]/S/b_ref*100, ISC["B2"]["rps"]/b_ref*100,
         ISC["B2"]["cond"]/b_ref*100, MUJ["B2"]["cum"]/S/b_ref*100],
        ["TXL",
         ISC["T1"]["surv"], ISC["T2"]["surv"], MUJ["T1"]["surv"], MUJ["T2"]["surv"],
         ISC["T1"]["rps"], ISC["T2"]["rps"], ISC["T2"]["cond"],
         MUJ["T1"]["cum"]/S, MUJ["T2"]["cum"]/S,
         MUJ["T1"]["cum"]/S/t_ref*100, ISC["T2"]["rps"]/ISC["T1"]["rps"]*100,
         ISC["T2"]["cond"]/t_ref*100, MUJ["T2"]["cum"]/S/t_ref*100],
        ["TXL_Random",
         ISC["R1"]["surv"], ISC["R2"]["surv"], MUJ["R1"]["surv"], MUJ["R2"]["surv"],
         ISC["R1"]["rps"], ISC["R2"]["rps"], ISC["R2"]["cond"],
         MUJ["R1"]["cum"]/S, MUJ["R2"]["cum"]/S,
         MUJ["R1"]["cum"]/S/r_ref*100, ISC["R2"]["rps"]/ISC["R1"]["rps"]*100,
         ISC["R2"]["cond"]/r_ref*100, MUJ["R2"]["cum"]/S/r_ref*100],
    ]

    col_labels = [
        "Model",
        "IsaacSim\nSurv 1×DR", "IsaacSim\nSurv 2×DR(OOD)",
        "MuJoCo\nSurv 1×DR",   "MuJoCo\nSurv 2×DR(OOD)",
        "IsaacSim\nRPS 1×DR",  "IsaacSim\nRPS 2×DR\n(all-ep)",
        "IsaacSim\nRPS 2×DR\n(adapted)",
        "MuJoCo\nRPS 1×DR",    "MuJoCo\nRPS 2×DR",
        "G(π)\n[≥60%]",
        "OOD gap\nall-ep [≥70%]",
        "OOD gap\nadapted [≥70%]",
        "Comb. gap\n[≥40%]",
    ]

    fig, ax = plt.subplots(figsize=(16, 3.5))
    ax.axis("off")
    fig.suptitle(
        "Complete Results Summary Table\n"
        "Survival in % · RPS = reward per step · G(π)/OOD/Combined in %  "
        "|  Green = passes threshold · Red = fails",
        fontsize=11, fontweight="bold")

    thresholds = {10: 60, 11: 70, 12: 70, 13: 40}

    cell_text = []
    cell_colors = []
    for row in rows:
        cells = [row[0]] + [f"{v:.1f}%" if i < 5 else
                             (f"{v:.3f}" if i < 10 else f"{v:.1f}%")
                             for i, v in enumerate(row[1:], 1)]
        cell_text.append(cells)
        row_colors = ["white"] * len(cells)
        for ci, thr in thresholds.items():
            val = row[ci]
            row_colors[ci] = "#c8e6c9" if val >= thr else "#ffcdd2"
        cell_colors.append(row_colors)

    tbl = ax.table(cellText=cell_text, colLabels=col_labels,
                   cellLoc="center", loc="center",
                   cellColours=cell_colors)
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 2.0)

    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor("#bbdefb")
        tbl[0, j].set_text_props(fontweight="bold")

    fig.tight_layout()
    save(fig, "fig7_ood_gap_heatmap")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Generating figures (v3 — academic edition) …")
    print(f"Output: {OUT_DIR}\n")
    print("Label convention in every panel:")
    print("  [Simulator · Trial Type · DR Condition]")
    print("  e.g. '[IsaacSim · All-Episode · 1×DR Training]'\n")
    print("Key definitions:")
    print("  1×DR     — training-range domain randomization")
    print("  2×DR OOD — doubled DR ranges, out-of-distribution test")
    print("  ExtCap20 — extended 20-trial capacity ablation (NOT in these figures)")
    print("  All-ep   — cumulative over ALL trials (includes failed episodes)")
    print("  Last-trial — final trial only, survivors only\n")

    fig1_isaac_reward()
    fig2_mujoco_reward()
    fig3_isaac_adaptation()
    fig3b_mujoco_adaptation()
    fig8_three_model_summary()
    fig4_derived_metrics()
    fig5_task_success()
    fig6_behavior()
    fig7_summary_table()

    print("\nOutput files:")
    print("  fig1_reward_comparison     — IsaacSim reward/step (all-ep vs last-trial)")
    print("  fig2_mujoco_reward_survival— MuJoCo reward/step  (all-ep vs last-trial)")
    print("  fig3_txl_adaptation_curve  — IsaacSim per-trial adaptation curves")
    print("  fig3b_mujoco_adaptation_curve — MuJoCo per-trial adaptation curves")
    print("  fig4_derived_metrics       — G(π), OOD gap, Combined gap")
    print("  fig5_task_success          — Survival rate + velocity RMSE")
    print("  fig6_behavior_metrics      — 8 locomotion behavior metrics (MuJoCo)")
    print("  fig7_ood_gap_heatmap       — Complete results summary table")
    print("  fig8_three_model_summary   — 3-model overview (IsaacSim + MuJoCo)")
