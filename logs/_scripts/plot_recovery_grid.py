"""
Per-episode trial-sequence grid — shows the "fail → fail → alive" pattern that
reveals in-context adaptation.

Each row is one episode (30 total per condition), each column is one trial
(1..9). Cell color: dark green = survived that trial, dark red = failed.
Episodes are sorted by total-survival then by first-fail timing so the
adaptation patterns cluster together.

Reads logs/mujoco_fixed9/*.json (the gold-standard fixed-9 unbiased eval)
and writes logs/figures/fixed9/<cell>_recovery_grid.{pdf,png}.
"""
from __future__ import annotations

import json
import os
from glob import glob

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# Script lives in logs/_scripts/; data + figures sit one level up at logs/.
_LOGS_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXED9_DIR = os.path.join(_LOGS_DIR, "mujoco_fixed9")
OUT_DIR    = os.path.join(_LOGS_DIR, "figures", "fixed9")
os.makedirs(OUT_DIR, exist_ok=True)

COLOR_SURV = "#2E7D32"   # dark green
COLOR_FAIL = "#C62828"   # dark red
COLOR_GRID = "white"

CONDS = [
    ("baseline_1x", "Baseline · 1×DR"),
    ("baseline_2x", "Baseline · 2×DR"),
    ("txl_1x",      "TXL-P12 · 1×DR"),
    ("txl_2x",      "TXL-P12 · 2×DR"),
]


def sort_episodes(seqs: np.ndarray) -> np.ndarray:
    """Sort by (total survival desc, first-fail trial desc, first-recovery trial asc).

    Puts persistent-survivors at top, persistent-failures at bottom, and
    interesting "fail then recover" episodes in the middle where they're easy
    to spot.
    """
    n, K = seqs.shape
    keys = []
    for i, ep in enumerate(seqs):
        n_surv = int(ep.sum())
        # First fail index (or K if never failed)
        first_fail = next((k for k, s in enumerate(ep) if not s), K)
        # First recovery (fail followed by survive)
        first_rec = K
        seen_fail = False
        for k, s in enumerate(ep):
            if not s:
                seen_fail = True
            elif seen_fail and s:
                first_rec = k
                break
        keys.append((-n_surv, -first_fail, first_rec, i))
    keys.sort()
    return np.array([k[3] for k in keys])


def label_recovery(ep: np.ndarray) -> str:
    """Classify an episode for the legend tally."""
    if all(ep):
        return "all-survive"
    if not any(ep):
        return "all-fail"
    # Has at least one fail and at least one survive
    seen_fail = False
    for s in ep:
        if not s:
            seen_fail = True
        elif seen_fail and s:
            return "recovery"
    return "early-only"   # survives some early trials then collapses


def plot_one(path: str):
    d = json.load(open(path))
    fname = os.path.basename(path).replace(".json", "")
    K = d["num_trials"]
    vx, vy, wz = d["vel_cmd"]
    cmd_str = f"vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f}"

    fig, axes = plt.subplots(1, 4, figsize=(15, 5.5), sharey=True)
    fig.suptitle(
        f"Per-Episode Trial Outcomes  [{cmd_str}]  ·  fixed {K} trials, "
        f"continue-past-fall, n=30\n"
        f"Each row = one episode · each column = one trial · "
        f"GREEN = survived · RED = failed · sorted by recovery pattern",
        fontsize=10.5, fontweight="bold",
    )

    for ax, (cond_key, title) in zip(axes, CONDS):
        c = d["conditions"][cond_key]
        seqs = np.array(c["raw"]["trial_survived"], dtype=bool)
        order = sort_episodes(seqs)
        seqs_sorted = seqs[order]

        # Render grid as imshow with custom colormap.
        grid = seqs_sorted.astype(int)  # 1 = surv, 0 = fail
        ax.imshow(grid, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1,
                  interpolation="nearest")
        # Draw thin white separators
        for x in range(K + 1):
            ax.axvline(x - 0.5, color=COLOR_GRID, lw=0.8)
        for y in range(seqs.shape[0] + 1):
            ax.axhline(y - 0.5, color=COLOR_GRID, lw=0.3)

        # Tally
        tally = {"all-survive": 0, "recovery": 0, "early-only": 0, "all-fail": 0}
        for ep in seqs:
            tally[label_recovery(ep)] += 1
        subt = (f"all-surv {tally['all-survive']}  ·  "
                f"recovery {tally['recovery']}  ·  "
                f"early-only {tally['early-only']}  ·  "
                f"all-fail {tally['all-fail']}")
        ax.set_title(f"{title}\n{subt}", fontsize=9)
        ax.set_xticks(range(K))
        ax.set_xticklabels([f"T{k+1}" for k in range(K)], fontsize=8)
        ax.set_xlabel("Trial")
        if cond_key == CONDS[0][0]:
            ax.set_ylabel("Episode (sorted)")
        ax.set_yticks([])
        # Highlight recovery transitions with small arrows
        for r_idx in range(grid.shape[0]):
            ep = seqs_sorted[r_idx]
            for c_idx in range(1, K):
                if not ep[c_idx - 1] and ep[c_idx]:
                    ax.plot(c_idx, r_idx, marker=">", ms=6,
                            color="gold", mec="black", mew=0.5)

    legend_h = [
        mpatches.Patch(color=COLOR_SURV, label="survived this trial"),
        mpatches.Patch(color=COLOR_FAIL, label="failed this trial"),
        plt.Line2D([0], [0], marker=">", color="gold", mec="black", mew=0.5,
                   linestyle="None", ms=8, label="fail → alive recovery"),
    ]
    fig.legend(handles=legend_h, loc="lower center", ncol=3,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{fname}_recovery_grid.{ext}"),
                    bbox_inches="tight", dpi=150 if ext == "png" else None)
    plt.close(fig)
    print(f"  ✓  {fname}_recovery_grid.{{pdf,png}}")


if __name__ == "__main__":
    paths = sorted(glob(os.path.join(FIXED9_DIR, "*.json")))
    if not paths:
        print(f"No JSONs in {FIXED9_DIR}")
        raise SystemExit(0)
    print(f"Rendering recovery grids → {OUT_DIR}/")
    for p in paths:
        plot_one(p)
    print("Done.")
