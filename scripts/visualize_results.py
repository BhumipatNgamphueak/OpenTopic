#!/usr/bin/env python3
"""
Academic presentation visualization script for GO2 locomotion experiments.
Usage (from /home/drl-68/OpenTopic):
    conda run -n env_isaaclab python scripts/visualize_results.py
Outputs: logs/figures/*.pdf  and  logs/figures/*.png
"""

import os, re, glob, struct, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

# ──────────────────────────────────────────────────────────────────────────────
# Style
# ──────────────────────────────────────────────────────────────────────────────

def setup_style():
    plt.rcParams.update({
        "font.family":        "DejaVu Sans",
        "font.size":          11,
        "axes.titlesize":     13,
        "axes.labelsize":     11,
        "axes.linewidth":     1.2,
        "xtick.labelsize":    10,
        "ytick.labelsize":    10,
        "legend.fontsize":    10,
        "legend.framealpha":  0.85,
        "figure.dpi":         150,
        "savefig.dpi":        200,
        "savefig.bbox":       "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top":    False,
        "axes.spines.right":  False,
        "axes.grid":          True,
        "axes.grid.axis":     "y",
        "grid.alpha":         0.35,
        "grid.linewidth":     0.7,
    })

COLORS = {
    "Baseline":    "#2166ac",   # blue
    "TXL":         "#d6604d",   # red-orange
    "TXL-Random":  "#4dac26",   # green
}
COND_HATCH = {"1x": "", "2x": "//", "2x_ec": ".."}
COND_ALPHA  = {"1x": 1.0, "2x": 0.75, "2x_ec": 0.9}


# ──────────────────────────────────────────────────────────────────────────────
# Parsers
# ──────────────────────────────────────────────────────────────────────────────

def parse_isaac_pertrial(path):
    """Parse the PER-TRIAL BREAKDOWN table from an Isaac eval output file.
    Returns list of dicts {trial, attempted, completed, survival, rew_step}."""
    trials = []
    if not os.path.exists(path):
        return trials
    in_table = False
    with open(path) as f:
        for line in f:
            if "Trial  Attempted" in line:
                in_table = True
                continue
            if in_table and re.match(r"\s*-{5,}", line):
                continue
            if in_table and "===" in line:
                break
            if in_table:
                m = re.match(r"\s+(\d+)\s+(\d+)\s+(\d+)\s+([\d.]+)%\s+([\d.nan]+)", line)
                if m:
                    rew_str = m.group(5)
                    if rew_str.lower() == "nan":
                        continue  # skip trials where 0 environments completed
                    trials.append({
                        "trial":     int(m.group(1)),
                        "attempted": int(m.group(2)),
                        "completed": int(m.group(3)),
                        "survival":  float(m.group(4)),
                        "rew_step":  float(rew_str),
                    })
    return trials


def parse_isaac_txt(path):
    """Return (rps_dict, last_dict, cond_dict) keyed by e.g. 'baseline_1x'.

    rps  : reward/step across ALL trials (whole-episode normalized).
           Fair overall comparison — normalises for episode-length differences.
    last : reward/step of the FINAL trial, UNCONDITIONAL (all episodes).
           WARNING: for failed episodes the last trial is the falling trial
           with near-zero/negative reward.  This biases the mean downward.
    cond : reward/step of the final trial, CONDITIONAL on episode survival.
           The correct 'after-adaptation' metric for TXL.
           Only present in results from the updated eval_ood.py.
    """
    rps, last, cond = {}, {}, {}
    if not os.path.exists(path):
        print(f"  [warn] Isaac results not found: {path}")
        return rps, last, cond
    with open(path) as f:
        for line in f:
            m = re.match(r"^(\w+)\s+RPS\s+:.*\+([\d.]+)\s+±\s+([\d.]+)", line)
            if m:
                rps[m.group(1)] = (float(m.group(2)), float(m.group(3)))
            m = re.match(r"^(\w+)\s+LAST\s+:.*\+([\d.]+)\s+±\s+([\d.]+)", line)
            if m:
                last[m.group(1)] = (float(m.group(2)), float(m.group(3)))
            m = re.match(r"^(\w+)\s+COND\s+:.*\+([\d.]+)\s+±\s+([\d.]+)", line)
            if m:
                cond[m.group(1)] = (float(m.group(2)), float(m.group(3)))
    return rps, last, cond


def parse_mujoco_report(path, primary_model=None):
    """Parse a MuJoCo eval report and return structured dict.

    primary_model: the model whose results are in this file (e.g. "TXL-Random").
    MuJoCo reports always label the evaluated model as "TXL" regardless of
    whether it is TXL or TXL-Random.  When primary_model="TXL-Random", we
    rename every "TXL" key in conditions → "TXL-Random" after parsing.
    """
    if not os.path.exists(path):
        return None

    with open(path) as f:
        text = f.read()

    result = {"path": path, "conditions": {}, "adaptation": {}, "behavior": {}}

    # ── Survival rates ────────────────────────────────────────────────────────
    for m in re.finditer(
        r"(Baseline|TXL[\-\s]?Random?|TXL)\s+([\d.]+×DR|[12]×DR)\s+"
        r"Success=\s*(\d+)\s+Partial=\s*(\d+)\s+Fail=\s*(\d+)",
        text,
    ):
        model  = m.group(1).strip()
        cond   = m.group(2).strip()
        total  = int(m.group(3)) + int(m.group(4)) + int(m.group(5))
        surv   = (int(m.group(3)) + 0.5 * int(m.group(4))) / max(total, 1) * 100
        result["conditions"].setdefault(model, {})[cond] = {"survival": surv}

    # Simpler pattern fallback
    for m in re.finditer(
        r"(Baseline|TXL[\s\-]?Random?|TXL)\s+([12]×DR)\s+"
        r"Success=\s*(\d+)\s+Partial=\s*(\d+)\s+Fail=\s*(\d+)",
        text,
    ):
        model = m.group(1).strip()
        cond  = m.group(2).strip()
        s, p, fl = int(m.group(3)), int(m.group(4)), int(m.group(5))
        total = s + p + fl
        result["conditions"].setdefault(model, {})[cond] = {
            "survival": (s + 0.5 * p) / max(total, 1) * 100
        }

    # ── Cumulative rewards ────────────────────────────────────────────────────
    for m in re.finditer(
        r"Cond\s*\d+\s+MuJoCo\s+([12])×DR\s*:\s*([\d.]+)\s*±\s*([\d.]+)",
        text,
    ):
        scale = m.group(1) + "x"   # "1x" or "2x"
        mean, std = float(m.group(2)), float(m.group(3))
        # Find which model owns this block
        pos = m.start()
        model_block = text[:pos].rfind("\n    ")
        snippet = text[max(0, pos - 400):pos]
        if "Baseline" in snippet and "TXL" not in snippet:
            mdl = "Baseline"
        elif "TXL-Random" in snippet or "TXL Random" in snippet:
            mdl = "TXL-Random"
        elif "TXL" in snippet:
            mdl = "TXL"
        else:
            continue
        result["conditions"].setdefault(mdl, {}).setdefault(scale + "DR", {})
        result["conditions"][mdl][scale + "DR"]["cum_reward"] = (mean, std)

    # Simpler block extraction
    # Extract cumulative rewards by scanning block by block
    _extract_cum_rewards(text, result, primary_model=primary_model)

    # ── Per-trial adaptation (TXL) ────────────────────────────────────────────
    # Find the TXL ADAPTATION section first
    adapt_section_m = re.search(
        r"TXL ADAPTATION ACROSS TRIALS.*?(?=LAST-TRIAL ANALYSIS|={30})", text, re.DOTALL
    )
    adapt_text = adapt_section_m.group() if adapt_section_m else text

    for cond_label, cond_re in [("1xDR", r"Cond 3[^\n]*\n"), ("2xDR", r"Cond 4[^\n]*\n")]:
        block_m = re.search(cond_re + r"(.*?)(?=\n\s*Cond \d|\Z)", adapt_text, re.DOTALL)
        if not block_m:
            continue
        block = block_m.group()
        trials = []
        for m in re.finditer(
            r"Trial\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%", block
        ):
            trials.append({
                "trial":    int(m.group(1)),
                "mean":     float(m.group(2)),
                "std":      float(m.group(3)),
                "survival": float(m.group(4)),
            })
        if trials:
            result["adaptation"][cond_label] = trials

    # ── Baseline last-trial reference (from LAST-TRIAL ANALYSIS section) ────────
    lt_section = re.search(r"LAST-TRIAL ANALYSIS.*?(?=SLIDE \d+|={20})", text, re.DOTALL)
    if lt_section:
        lt_text = lt_section.group()
        for cond_dr, cond_label in [("1×DR", "1xDR"), ("2×DR", "2xDR")]:
            blk_m = re.search(
                r"---\s*" + re.escape(cond_dr) + r"\s*---.*?(?=---\s+[12]×|\Z)",
                lt_text, re.DOTALL,
            )
            if not blk_m:
                continue
            blk = blk_m.group()
            bm = re.search(
                r"Baseline Trial-5\s+T5:n=\d+\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)%",
                blk,
            )
            if bm:
                result.setdefault("baseline_last", {})[cond_label] = {
                    "mean": float(bm.group(1)),
                    "std":  float(bm.group(2)),
                    "survival": float(bm.group(3)),
                }

    # ── Behavior metrics ─────────────────────────────────────────────────────
    metric_names = [
        "Gait pattern adherence",
        "Foot clearance error",
        "Foot slip rate",
        "Torque smoothness",
        "Base height variance",
        "Foot contact symmetry",
        "Stride consistency var",
        "Joint torque var",
    ]
    beh_block = re.search(r"BEHAVIOR METRICS.*?(?=COMPARISON SUMMARY|={10})", text, re.DOTALL)
    if beh_block:
        bblock = beh_block.group()
        # columns: Base1x, Base2x, TXL1x, TXL2x  (or just Base1x, Base2x)
        for mname in metric_names:
            row = re.search(re.escape(mname[:20]) + r".*?([\d.]+)±([\d.]+)\s+([\d.]+)±([\d.]+)(?:\s+([\d.]+)±([\d.]+)\s+([\d.]+)±([\d.]+))?", bblock)
            if row:
                entry = {
                    "Base_1x": (float(row.group(1)), float(row.group(2))),
                    "Base_2x": (float(row.group(3)), float(row.group(4))),
                }
                if row.group(5):
                    entry["TXL_1x"] = (float(row.group(5)), float(row.group(6)))
                    entry["TXL_2x"] = (float(row.group(7)), float(row.group(8)))
                result["behavior"][mname] = entry

    # ── Rename "TXL" → primary_model when evaluating TXL-Random ─────────────
    # The sim2sim script always writes "TXL" as the model label regardless of
    # whether TXL or TXL-Random was evaluated.  Fix up the conditions dict.
    if primary_model and primary_model != "TXL":
        if "TXL" in result["conditions"] and primary_model not in result["conditions"]:
            result["conditions"][primary_model] = result["conditions"].pop("TXL")

    return result


def _extract_cum_rewards(text, result, primary_model=None):
    """Secondary extraction pass for cumulative rewards."""
    # The evaluated model is always labelled "TXL" in the report text.
    # Use primary_model to determine the correct key to store under.
    txl_key = primary_model if (primary_model and primary_model != "Baseline") else "TXL"

    for mdl_pat, mdl_key in [
        (r"Baseline\s*\n", "Baseline"),
        (r"TXL\s*\n",      txl_key),     # handles both TXL and TXL-Random
    ]:
        for m in re.finditer(mdl_pat, text):
            start = m.end()
            chunk = text[start:start + 300]
            for sm in re.finditer(
                r"Cond\s*\d+\s+MuJoCo\s+([12])×DR\s*:\s*([\d.]+)\s*±\s*([\d.]+)",
                chunk,
            ):
                scale = sm.group(1) + "xDR"
                mean, std = float(sm.group(2)), float(sm.group(3))
                result["conditions"].setdefault(mdl_key, {}).setdefault(scale, {})
                result["conditions"][mdl_key][scale]["cum_reward"] = (mean, std)


# ──────────────────────────────────────────────────────────────────────────────
# TFEvents binary parser (pure Python, no tensorflow needed)
# ──────────────────────────────────────────────────────────────────────────────

def _read_varint(buf, pos):
    result, shift = 0, 0
    while pos < len(buf):
        b = buf[pos]; pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
    return result, pos


def _skip_field(buf, pos, wire):
    if wire == 0:
        _, pos = _read_varint(buf, pos)
    elif wire == 1:
        pos += 8
    elif wire == 2:
        length, pos = _read_varint(buf, pos)
        pos += length
    elif wire == 5:
        pos += 4
    return pos


def _parse_value_msg(buf):
    """Parse a tf.Summary.Value proto: returns (tag_str, simple_value_float) or None."""
    pos, n = 0, len(buf)
    tag_str = None; simple_val = None
    while pos < n:
        tw, pos = _read_varint(buf, pos)
        field, wire = tw >> 3, tw & 7
        if field == 1 and wire == 2:        # tag (string)
            length, pos = _read_varint(buf, pos)
            tag_str = buf[pos:pos + length].decode("utf-8", errors="ignore")
            pos += length
        elif field == 2 and wire == 5:      # simple_value (float32)
            simple_val = struct.unpack_from("<f", buf, pos)[0]
            pos += 4
        else:
            pos = _skip_field(buf, pos, wire)
    if tag_str is not None and simple_val is not None:
        return tag_str, simple_val
    return None


def _parse_summary_msg(buf, target_tag):
    """Parse a tf.Summary proto; return float value for target_tag or None."""
    pos, n = 0, len(buf)
    while pos < n:
        tw, pos = _read_varint(buf, pos)
        field, wire = tw >> 3, tw & 7
        if field == 1 and wire == 2:    # Value (repeated)
            length, pos = _read_varint(buf, pos)
            vmsg = buf[pos:pos + length]; pos += length
            r = _parse_value_msg(vmsg)
            if r and r[0] == target_tag:
                return r[1]
        else:
            pos = _skip_field(buf, pos, wire)
    return None


def _parse_event_proto(buf, target_tag):
    """Parse a tf.Event proto; return (step, value) or None."""
    pos, n = 0, len(buf)
    step = None; value = None
    while pos < n:
        tw, pos = _read_varint(buf, pos)
        field, wire = tw >> 3, tw & 7
        if field == 2 and wire == 0:    # step (tf.Event.step = field 2)
            step, pos = _read_varint(buf, pos)
        elif field == 5 and wire == 2:  # summary
            length, pos = _read_varint(buf, pos)
            smsg = buf[pos:pos + length]; pos += length
            value = _parse_summary_msg(smsg, target_tag)
        else:
            pos = _skip_field(buf, pos, wire)
    if step is not None and value is not None:
        return step, value
    return None


def read_tfevents(log_dir, tag="Episode_Reward/track_lin_vel_xy"):
    """Read all tfevents in log_dir (recursively) for a given tag."""
    files = sorted(
        glob.glob(os.path.join(log_dir, "**", "events.out.tfevents.*"), recursive=True)
        + glob.glob(os.path.join(log_dir, "events.out.tfevents.*"))
    )
    files = sorted(set(files))

    steps, values = [], []
    for fpath in files:
        try:
            with open(fpath, "rb") as f:
                raw = f.read()
        except Exception:
            continue
        pos = 0
        while pos + 12 <= len(raw):
            try:
                data_len = struct.unpack_from("<Q", raw, pos)[0]
                pos += 12                       # length (8) + crc (4)
                if pos + data_len + 4 > len(raw):
                    break
                data = raw[pos:pos + data_len]
                pos += data_len + 4             # data + crc
                r = _parse_event_proto(data, tag)
                if r is not None:
                    steps.append(r[0])
                    values.append(r[1])
            except Exception:
                break
    return np.array(steps), np.array(values)


def smooth(values, window=20):
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode="same")


def load_learning_curve(dirs, tag="Episode_Reward/track_lin_vel_xy"):
    """Merge multiple runs (continued training) by concatenating and sorting by step."""
    all_steps, all_vals = [], []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        s, v = read_tfevents(d, tag)
        if len(s):
            all_steps.extend(s.tolist())
            all_vals.extend(v.tolist())
    if not all_steps:
        return None, None
    pairs = sorted(zip(all_steps, all_vals))
    st = np.array([p[0] for p in pairs])
    vl = np.array([p[1] for p in pairs])
    return st, vl


# ──────────────────────────────────────────────────────────────────────────────
# Output directory
# ──────────────────────────────────────────────────────────────────────────────

OUTDIR = os.path.join(os.path.dirname(__file__), "..", "logs", "figures")
os.makedirs(OUTDIR, exist_ok=True)

def savefig(fig, name):
    for ext in ("pdf", "png"):
        p = os.path.join(OUTDIR, f"{name}.{ext}")
        fig.savefig(p)
        print(f"  saved → {p}")
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────────
# Figure 1 — Isaac Lab: reward/step  ×2 panels (across all trials | last trial)
# ──────────────────────────────────────────────────────────────────────────────

def fig1_reward_comparison(isaac_rps, isaac_last, isaac_cond):
    """
    Left panel  — Across all trials (RPS):
        Total-episode reward / total-episode steps (all 30 episodes).
        Normalized for episode-length: TXL multi-trial vs Baseline single-trial.
        Fair overall comparison of sustained performance.

    Right panel — Last trial, SURVIVORS ONLY (COND r/s):
        Reward/step of the final trial, averaged over SURVIVING episodes only.
        This is the true 'after-adaptation' metric: how well does TXL perform
        AFTER it has accumulated in-context experience?
        For Baseline = its single trial (no adaptation possible).

        Falls back to unconditional LAST (biased — includes falling trials with
        poor reward) when COND data is not available (needs eval re-run).
    """
    models      = ["Baseline", "TXL", "TXL-Random"]
    suffixes    = [("1x", "1× DR\n(train)"), ("2x", "2× OOD"), ("2x_ec", "2× OOD\n+ExtCap20")]
    prefix      = {"Baseline": "baseline", "TXL": "txl", "TXL-Random": "txlr"}
    cond_colors = ["#4393c3", "#d6604d", "#74c476"]

    n_conds  = len(suffixes)
    n_models = len(models)
    x        = np.arange(n_models)
    w        = 0.22
    offsets  = np.linspace(-(n_conds - 1) * w / 2, (n_conds - 1) * w / 2, n_conds)

    # Right panel: prefer COND (conditional) over LAST (unconditional)
    has_cond   = len(isaac_cond) > 0
    right_src  = isaac_cond if has_cond else isaac_last
    right_note = ("Survivors only — true adapted performance"
                  if has_cond else
                  "⚠ Unconditional (includes failed episodes)  — re-run eval for corrected COND metric")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    panel_cfg = [
        (isaac_rps, right_src),
        ("Across All Trials — Reward / Step",
         ("Last Trial Only (Survivors) — Reward / Step"
          if has_cond else "Last Trial — Reward / Step  [unconditional]")),
        ("Cumulative r/step over whole episode  (normalised for episode-length differences between models)",
         right_note),
    ]

    for axi, (src, title, subtitle) in enumerate([
        (isaac_rps, "Across All Trials — Reward / Step",
         "Cumulative r/step over whole episode  (normalised for episode-length differences)"),
        (right_src,
         "Last Trial (Survivors Only) — Reward / Step" if has_cond
         else "Last Trial — Reward / Step  [⚠ unconditional, re-run needed]",
         right_note),
    ]):
        ax = axes[axi]
        legend_patches = []
        for ci, (suf, label) in enumerate(suffixes):
            for mi, mdl in enumerate(models):
                key = f"{prefix[mdl]}_{suf}"
                if key not in src:
                    val, err, alpha = 0.0, 0.0, 0.15
                else:
                    val, err = src[key]
                    alpha = 1.0
                ax.bar(
                    x[mi] + offsets[ci], val, width=w,
                    color=cond_colors[ci], alpha=alpha,
                    yerr=err, capsize=3, error_kw={"linewidth": 1},
                    hatch=COND_HATCH[suf], edgecolor="white", linewidth=0.5,
                )
            legend_patches.append(mpatches.Patch(
                facecolor=cond_colors[ci], label=label, hatch=COND_HATCH[suf]))

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=11)
        ax.set_ylabel("Reward / step (mean ± std)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.text(0.5, -0.15, subtitle, transform=ax.transAxes,
                ha="center", fontsize=8,
                color="#555555" if has_cond or axi == 0 else "#c04000",
                style="italic")
        # Legend on upper-LEFT so it never overlaps the TXL-Random bars on the right
        ax.legend(handles=legend_patches, loc="upper left", title="Condition", fontsize=9)
        ax.set_ylim(bottom=0)

    fig.suptitle("Isaac Lab Evaluation — Reward / Step\n"
                 "vx = 0.5 m/s  |  30 episodes per condition  |  ExtCap20 = ext_force capped at ±20 N",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    savefig(fig, "fig1_reward_comparison")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 2 — MuJoCo: cumulative reward + survival side-by-side
# ──────────────────────────────────────────────────────────────────────────────

def fig2_mujoco_overview(mujoco_reports, txl_report=None):
    """
    2-panel MuJoCo comparison — clearly split into two parts:
      Part 1 (Left)  — Across All Trials: cumulative reward summed over all 5 trials
      Part 2 (Right) — Last Trial Only (Trial 5): reward/step after 4 trials of exposure

    Grouped by model (Baseline / TXL / TXL-Random) on the x-axis.
    Three bars per model, one per condition (1×DR, 2×OOD, 2×+ExtCap20).
    Color = model; hatch/alpha = condition — consistent with fig1 and fig8.
    """
    TRIAL_STEPS = 750   # 15 s × 50 Hz
    models     = ["Baseline", "TXL", "TXL-Random"]
    mdl_colors = [COLORS[m] for m in models]

    # (cond_key, display_label, bar_alpha, hatch)
    conds = [
        ("1×DR", "1× DR\n(training)",  1.00, ""),
        ("2×DR", "2× OOD",             0.65, "//"),
        ("2×EC", "2×+ExtCap20",        0.90, ".."),
    ]

    n_m = len(models)
    n_c = len(conds)
    w   = 0.23
    offsets = np.linspace(-(n_c - 1) * w / 2, (n_c - 1) * w / 2, n_c)
    x_pos = np.arange(n_m)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Baseline trial-5 reference from TXL report's LAST-TRIAL ANALYSIS section
    bl_ref = txl_report.get("baseline_last", {}) if txl_report else {}

    for axi, (panel_ylabel, panel_sublabel) in enumerate([
        ("Cumulative reward (mean ± std)",
         "Sum of reward across all 5 trials per episode  —  normalised for episode length"),
        ("Reward / step (mean ± std)",
         "Reward/step of Trial 5 only  —  performance after in-context adaptation"),
    ]):
        ax = axes[axi]

        for ci, (ckey, clabel, calpha, chatch) in enumerate(conds):
            for mi, (mdl, mcol) in enumerate(zip(models, mdl_colors)):
                rep = mujoco_reports.get((mdl, ckey))
                val, err = 0.0, 0.0

                if axi == 0:
                    # ── cumulative reward across all trials ──────────────────
                    if rep:
                        cmap2 = rep.get("conditions", {}).get(mdl, {})
                        for ck in (ckey, ckey.replace("×", "x") + "DR",
                                   "2xDR", "1xDR"):
                            if ck in cmap2 and "cum_reward" in cmap2.get(ck, {}):
                                val, err = cmap2[ck]["cum_reward"]
                                break
                else:
                    # ── last trial (trial 5) reward/step ─────────────────────
                    if rep:
                        adapt = rep.get("adaptation", {})
                        # 2×DR and 2×EC conditions stored under "2xDR" key
                        akey = "2xDR" if ckey in ("2×DR", "2×EC") else "1xDR"
                        if akey in adapt and adapt[akey]:
                            last = adapt[akey][-1]
                            val  = last["mean"] / TRIAL_STEPS
                            err  = last["std"]  / TRIAL_STEPS
                    # Baseline fallback — from LAST-TRIAL ANALYSIS in TXL report
                    if val == 0.0 and mdl == "Baseline" and bl_ref:
                        bk = "2xDR" if ckey in ("2×DR", "2×EC") else "1xDR"
                        if bk in bl_ref:
                            val = bl_ref[bk]["mean"] / TRIAL_STEPS
                            err = bl_ref[bk].get("std", 0.0) / TRIAL_STEPS

                alpha_use = calpha if val > 0 else 0.12
                ax.bar(x_pos[mi] + offsets[ci], val, width=w,
                       color=mcol, alpha=alpha_use,
                       hatch=chatch, edgecolor="white", linewidth=0.5,
                       yerr=err, capsize=2.5, error_kw={"linewidth": 0.9})

        ax.set_xticks(x_pos)
        ax.set_xticklabels(models, fontsize=12, fontweight="bold")
        ax.set_ylabel(panel_ylabel, fontsize=10)
        ax.set_ylim(bottom=0)

        # Vertical separators between model groups
        for xi in (0.5, 1.5):
            ax.axvline(xi, color="gray", linewidth=0.8, linestyle=":", alpha=0.55)

        # Sub-note below x-axis
        ax.text(0.5, -0.14, panel_sublabel, transform=ax.transAxes,
                ha="center", fontsize=8, color="#555555", style="italic")

        # Dual legend: model color + condition pattern
        # Left legend = model colors
        mdl_leg_handles = [
            mpatches.Patch(facecolor=COLORS["Baseline"],   label="Baseline"),
            mpatches.Patch(facecolor=COLORS["TXL"],        label="TXL"),
            mpatches.Patch(facecolor=COLORS["TXL-Random"], label="TXL-Random"),
        ]
        # Right legend = condition patterns (white fill, black edge, distinct hatch)
        cond_leg_handles = [
            mpatches.Patch(facecolor="white", edgecolor="#444", linewidth=0.8,
                           hatch=chatch, label=clabel)
            for _, clabel, calpha, chatch in conds
        ]
        leg1 = ax.legend(handles=mdl_leg_handles, title="Model",
                         fontsize=8, loc="upper left")
        ax.add_artist(leg1)
        ax.legend(handles=cond_leg_handles, title="Condition",
                  fontsize=8, loc="upper right")

    # Bold "Part N" section headers inside each panel
    part_labels = ["Part 1 — Across All Trials", "Part 2 — Last Trial Only (Trial 5)"]
    for ax, plabel in zip(axes, part_labels):
        ax.set_title(plabel, fontsize=12, fontweight="bold", pad=8)

    fig.suptitle(
        "MuJoCo Sim2Sim Evaluation — 3 Models × 3 Conditions\n"
        "vx = 0.5 m/s  |  30 episodes  |  5 trials × 15 s per episode  |  "
        "ExtCap20 = ext_force capped at ±20 N (training level)",
        fontsize=11,
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    savefig(fig, "fig2_mujoco_reward_survival")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3 — TXL & TXL-Random in-context adaptation curves
# ──────────────────────────────────────────────────────────────────────────────

def fig3_adaptation_curve(logs_dir, max_trials=5):
    """
    2×2 grid — Isaac Lab per-trial in-context adaptation:
      Row 0 — Reward / Step over trials  (1×DR | 2×OOD)
      Row 1 — Survival Rate over trials  (1×DR | 2×OOD)

    Uses isaac_txl_*.txt / isaac_txlr_*.txt per-trial breakdown tables.
    Capped at max_trials=5 (training distribution boundary).
    Beyond-trial-5 data lives in fig_extra_hallucination.
    """
    model_cfg = [
        ("TXL",        "txl",  COLORS["TXL"],        "o", "-"),
        ("TXL-Random", "txlr", COLORS["TXL-Random"], "s", "--"),
    ]
    cond_cfg = [
        ("1x", "1× DR  (training range)"),
        ("2x", "2× OOD  (out-of-distribution)"),
    ]

    # Load Isaac Lab per-trial data for each model × condition
    trial_data = {}
    any_data = False
    for mdl, prefix, *_ in model_cfg:
        for ckey, _ in cond_cfg:
            fpath = os.path.join(logs_dir, f"isaac_{prefix}_{ckey}.txt")
            trials = [t for t in parse_isaac_pertrial(fpath) if t["trial"] <= max_trials]
            trial_data[(mdl, ckey)] = trials
            if trials:
                any_data = True

    if not any_data:
        print("  [skip] fig3: no Isaac per-trial data found")
        return

    # Baseline references from Isaac baseline eval files (stateless, so no per-trial)
    def _parse_baseline_ref(fpath):
        if not os.path.exists(fpath):
            return None, None
        with open(fpath) as f:
            text = f.read()
        r = re.search(r"Cond\.\s*last\s*r/s\s*:\s*\+([\d.]+)", text)
        s = re.search(r"Success rate\s*:\s*([\d.]+)\s*%", text)
        return (float(r.group(1)) if r else None,
                float(s.group(1)) if s else None)

    baseline_rew_ref, baseline_surv_ref = {}, {}
    for ckey, _ in cond_cfg:
        rew, surv = _parse_baseline_ref(
            os.path.join(logs_dir, f"isaac_baseline_{ckey}.txt"))
        if rew  is not None: baseline_rew_ref[ckey]  = rew
        if surv is not None: baseline_surv_ref[ckey] = surv

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)

    for ci, (ckey, cond_label) in enumerate(cond_cfg):
        ax_rew  = axes[0, ci]
        ax_surv = axes[1, ci]
        has_any = False
        all_xs  = []

        for mi, (mdl, prefix, color, marker, ls) in enumerate(model_cfg):
            trials = trial_data.get((mdl, ckey), [])
            if not trials:
                continue
            xs   = [t["trial"]    for t in trials]
            ys   = [t["rew_step"] for t in trials]
            surv = [t["survival"] for t in trials]
            has_any = True
            if len(xs) > len(all_xs):
                all_xs = xs

            ax_rew.plot(xs, ys, marker=marker, color=color,
                        linewidth=2.2, markersize=7, linestyle=ls,
                        label=mdl, zorder=3)
            ax_surv.plot(xs, surv, marker=marker, color=color,
                         linewidth=2.2, markersize=7, linestyle=ls,
                         label=mdl, zorder=3)

            # Delta annotation (trial 1 → last available trial)
            if len(ys) >= 2:
                delta = (ys[-1] - ys[0]) / max(abs(ys[0]), 1e-9) * 100
                sign  = "+" if delta >= 0 else ""
                ax_rew.text(0.97, 0.08 + mi * 0.12,
                            f"{mdl}: {sign}{delta:.1f}%",
                            transform=ax_rew.transAxes,
                            ha="right", va="bottom", fontsize=8.5, color=color,
                            fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                      alpha=0.75, ec=color, lw=0.8))

        # Baseline reference lines
        if ckey in baseline_rew_ref and all_xs:
            bref = baseline_rew_ref[ckey]
            ax_rew.axhline(bref, color=COLORS["Baseline"], linewidth=1.5,
                           linestyle="-.", alpha=0.85, zorder=2,
                           label=f"Baseline ({bref:.3f} r/step)")
        if ckey in baseline_surv_ref and all_xs:
            bsurv = baseline_surv_ref[ckey]
            ax_surv.axhline(bsurv, color=COLORS["Baseline"], linewidth=1.5,
                            linestyle="-.", alpha=0.85, zorder=2,
                            label=f"Baseline ({bsurv:.1f}%)")

        if not has_any:
            for ax in (ax_rew, ax_surv):
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color="gray", fontsize=10)

        # Reward panel formatting
        ax_rew.set_ylabel("Reward / step\n(Isaac Lab per-trial)", fontsize=9)
        if all_xs:
            ax_rew.set_xticks(all_xs)
        ax_rew.legend(loc="lower right", fontsize=9, title="Model")

        # Survival panel formatting
        ax_surv.set_xlabel("Trial number  (1–5 = training range)", fontsize=9)
        ax_surv.set_ylabel("Survival rate (%)", fontsize=9)
        ax_surv.set_ylim(0, 115)
        ax_surv.axhline(80, color="red", linewidth=1.0, linestyle="--",
                        alpha=0.65, label="80% threshold")
        if all_xs:
            ax_surv.set_xticks(all_xs)
        ax_surv.legend(loc="lower right", fontsize=9, title="Model")

    # Panel titles with simulator label
    sim = "Isaac Lab"
    axes[0, 0].set_title(f"Part 1 — Reward / Step\n{cond_cfg[0][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")
    axes[0, 1].set_title(f"Part 1 — Reward / Step\n{cond_cfg[1][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")
    axes[1, 0].set_title(f"Part 2 — Survival Rate\n{cond_cfg[0][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")
    axes[1, 1].set_title(f"Part 2 — Survival Rate\n{cond_cfg[1][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")

    fig.suptitle(
        "In-Context Adaptation Per Trial — TXL vs TXL-Random  (Isaac Lab, trials 1–5)\n"
        "DR fixed per episode · KV cache persists across trials · no weight update  |  "
        "Blue dash-dot = Baseline reference",
        fontsize=10, y=1.01,
    )
    fig.tight_layout()
    savefig(fig, "fig3_txl_adaptation_curve")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 3b — MuJoCo sim2sim: same adaptation curve layout as fig3
# ──────────────────────────────────────────────────────────────────────────────

def fig3b_mujoco_adaptation_curve(txl_report, txlr_report, max_trials=5):
    """
    2×2 grid — MuJoCo sim2sim per-trial in-context adaptation:
      Row 0 — Reward / Step over trials  (1×DR | 2×OOD)
      Row 1 — Survival Rate over trials  (1×DR | 2×OOD)

    Data comes from the TXL ADAPTATION ACROSS TRIALS section in
    mujoco_report_txl.txt / mujoco_report_txlr.txt.
    """
    TRIAL_STEPS = 750

    model_cfg = [
        ("TXL",        txl_report,  COLORS["TXL"],        "o", "-"),
        ("TXL-Random", txlr_report, COLORS["TXL-Random"], "s", "--"),
    ]
    cond_cfg = [
        ("1xDR", "1× DR  (training range)"),
        ("2xDR", "2× OOD  (out-of-distribution)"),
    ]

    any_data = any(r is not None and r.get("adaptation") for _, r, *_ in model_cfg)
    if not any_data:
        print("  [skip] fig3b: no MuJoCo adaptation data")
        return

    # Baseline references from LAST-TRIAL ANALYSIS section
    baseline_rew_ref, baseline_surv_ref = {}, {}
    for rep in (txl_report, txlr_report):
        if rep is None:
            continue
        for ck, bl in rep.get("baseline_last", {}).items():
            if ck not in baseline_rew_ref:
                baseline_rew_ref[ck] = bl["mean"] / TRIAL_STEPS
            if ck not in baseline_surv_ref and "survival" in bl:
                baseline_surv_ref[ck] = bl["survival"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)

    for ci, (ckey, cond_label) in enumerate(cond_cfg):
        ax_rew  = axes[0, ci]
        ax_surv = axes[1, ci]
        has_any = False
        all_xs  = []

        for mi, (mdl, report, color, marker, ls) in enumerate(model_cfg):
            if report is None or not report.get("adaptation"):
                continue
            adapt = report["adaptation"]
            if ckey not in adapt:
                continue
            trials = [t for t in adapt[ckey] if t["trial"] <= max_trials]
            if not trials:
                continue
            xs   = [t["trial"]             for t in trials]
            ys   = [t["mean"] / TRIAL_STEPS for t in trials]
            errs = [t["std"]  / TRIAL_STEPS for t in trials]
            surv = [t["survival"]            for t in trials]
            has_any = True
            if len(xs) > len(all_xs):
                all_xs = xs

            ax_rew.errorbar(xs, ys, yerr=errs, marker=marker, color=color,
                            linewidth=2.2, markersize=7, capsize=3, linestyle=ls,
                            label=mdl, zorder=3)
            ax_surv.plot(xs, surv, marker=marker, color=color,
                         linewidth=2.2, markersize=7, linestyle=ls,
                         label=mdl, zorder=3)

            # Delta annotation (trial 1 → last)
            if len(ys) >= 2:
                delta = (ys[-1] - ys[0]) / max(abs(ys[0]), 1e-9) * 100
                sign  = "+" if delta >= 0 else ""
                ax_rew.text(0.97, 0.08 + mi * 0.12,
                            f"{mdl}: {sign}{delta:.1f}%",
                            transform=ax_rew.transAxes,
                            ha="right", va="bottom", fontsize=8.5, color=color,
                            fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                      alpha=0.75, ec=color, lw=0.8))

        # Baseline reference lines
        if ckey in baseline_rew_ref and all_xs:
            bref = baseline_rew_ref[ckey]
            ax_rew.axhline(bref, color=COLORS["Baseline"], linewidth=1.5,
                           linestyle="-.", alpha=0.85, zorder=2,
                           label=f"Baseline T5 ({bref:.3f} r/step)")
        if ckey in baseline_surv_ref and all_xs:
            bsurv = baseline_surv_ref[ckey]
            ax_surv.axhline(bsurv, color=COLORS["Baseline"], linewidth=1.5,
                            linestyle="-.", alpha=0.85, zorder=2,
                            label=f"Baseline T5 ({bsurv:.1f}%)")

        if not has_any:
            for ax in (ax_rew, ax_surv):
                ax.text(0.5, 0.5, "No data", ha="center", va="center",
                        transform=ax.transAxes, color="gray", fontsize=10)

        # Reward panel formatting
        ax_rew.set_ylabel("Reward / step\n(trial reward ÷ 750 steps)", fontsize=9)
        if all_xs:
            ax_rew.set_xticks(all_xs)
        ax_rew.legend(loc="lower right", fontsize=9, title="Model")

        # Survival panel formatting
        ax_surv.set_xlabel("Trial number  (1–5 = training range)", fontsize=9)
        ax_surv.set_ylabel("Survival rate (%)", fontsize=9)
        ax_surv.set_ylim(0, 115)
        ax_surv.axhline(80, color="red", linewidth=1.0, linestyle="--",
                        alpha=0.65, label="80% threshold")
        if all_xs:
            ax_surv.set_xticks(all_xs)
        ax_surv.legend(loc="lower right", fontsize=9, title="Model")

    sim = "MuJoCo sim2sim"
    axes[0, 0].set_title(f"Part 1 — Reward / Step\n{cond_cfg[0][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")
    axes[0, 1].set_title(f"Part 1 — Reward / Step\n{cond_cfg[1][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")
    axes[1, 0].set_title(f"Part 2 — Survival Rate\n{cond_cfg[0][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")
    axes[1, 1].set_title(f"Part 2 — Survival Rate\n{cond_cfg[1][1]}  [{sim}]",
                         fontsize=11, fontweight="bold")

    fig.suptitle(
        "In-Context Adaptation Per Trial — TXL vs TXL-Random  (MuJoCo sim2sim, trials 1–5)\n"
        "DR fixed per episode · KV cache persists across trials · no weight update  |  "
        "Blue dash-dot = Baseline Trial-5 reference",
        fontsize=10, y=1.01,
    )
    fig.tight_layout()
    savefig(fig, "fig3b_mujoco_adaptation_curve")


# ──────────────────────────────────────────────────────────────────────────────
# Figure Extra — TXL/TXL-Random: what happens beyond trial 5 (Isaac Lab)
# ──────────────────────────────────────────────────────────────────────────────

def fig_extra_hallucination(logs_dir):
    """
    Extra figure: TXL and TXL-Random performance BEYOND trial 5 (Isaac Lab).
    2×2 grid: Row 0 = Reward/step, Row 1 = Survival rate.
    Left col = 2×OOD+ExtCap20, Right col = 1×DR.

    KV-cache behaviour note: sliding-window attention — oldest tokens dropped
    when sequence exceeds 5 trials → distribution shift → degraded performance.
    """
    TRAIN_TRIALS = 5

    # (cond_label, baseline_suffix, model_list)
    datasets = [
        ("2× OOD+ExtCap20", "2x_ec", [
            ("TXL",        "txl_2x_ec",  COLORS["TXL"],        "o", "-"),
            ("TXL-Random", "txlr_2x_ec", COLORS["TXL-Random"], "s", "--"),
        ]),
        ("1× DR  (training range)", "1x", [
            ("TXL",        "txl_1x",  COLORS["TXL"],        "o", "-"),
            ("TXL-Random", "txlr_1x", COLORS["TXL-Random"], "s", "--"),
        ]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Parse baseline references (cond. last r/s and success rate)
    def _bl_ref(suffix):
        fpath = os.path.join(logs_dir, f"isaac_baseline_{suffix}.txt")
        if not os.path.exists(fpath):
            return None, None
        with open(fpath) as f:
            text = f.read()
        r = re.search(r"Cond\.\s*last\s*r/s\s*:\s*\+([\d.]+)", text)
        s = re.search(r"Success rate\s*:\s*([\d.]+)\s*%", text)
        return (float(r.group(1)) if r else None,
                float(s.group(1)) if s else None)

    for axi, (cond_label, bl_suffix, model_list) in enumerate(datasets):
        ax_rew  = axes[0, axi]
        ax_surv = axes[1, axi]
        has_any   = False
        max_trial = TRAIN_TRIALS
        y_min, y_max = 9e9, -9e9

        for mdl, prefix, color, marker, ls in model_list:
            fpath  = os.path.join(logs_dir, f"isaac_{prefix}.txt")
            trials = parse_isaac_pertrial(fpath)
            if not trials:
                continue
            has_any   = True
            max_trial = max(max_trial, max(t["trial"] for t in trials))

            xs   = [t["trial"]    for t in trials]
            ys   = [t["rew_step"] for t in trials]
            surv = [t["survival"] for t in trials]
            y_min = min(y_min, min(ys)); y_max = max(y_max, max(ys))

            xs_in    = [x for x in xs if x <= TRAIN_TRIALS]
            ys_in    = [y for x, y in zip(xs, ys)   if x <= TRAIN_TRIALS]
            surv_in  = [s for x, s in zip(xs, surv) if x <= TRAIN_TRIALS]
            xs_out   = [x for x in xs if x > TRAIN_TRIALS]
            ys_out   = [y for x, y in zip(xs, ys)   if x > TRAIN_TRIALS]
            surv_out = [s for x, s in zip(xs, surv) if x > TRAIN_TRIALS]

            # ── Reward: solid in training, dotted beyond ──
            if xs_in:
                ax_rew.plot(xs_in, ys_in, marker=marker, color=color,
                            linewidth=2.5, markersize=8, linestyle=ls,
                            label=f"{mdl} (trials 1–{TRAIN_TRIALS})", zorder=4)
            if xs_out:
                cx = ([xs_in[-1]] + xs_out) if xs_in else xs_out
                cy = ([ys_in[-1]] + ys_out) if xs_in else ys_out
                ax_rew.plot(cx, cy, marker=marker, color=color,
                            linewidth=1.5, markersize=6, linestyle=":",
                            alpha=0.70, zorder=3,
                            label=f"{mdl} (trial >5, window shifts)")

            # ── Survival: same structure ──
            if xs_in:
                ax_surv.plot(xs_in, surv_in, marker=marker, color=color,
                             linewidth=2.5, markersize=8, linestyle=ls,
                             label=f"{mdl} (trials 1–{TRAIN_TRIALS})", zorder=4)
            if xs_out:
                cx = ([xs_in[-1]] + xs_out) if xs_in else xs_out
                cs = ([surv_in[-1]] + surv_out) if xs_in else surv_out
                ax_surv.plot(cx, cs, marker=marker, color=color,
                             linewidth=1.5, markersize=6, linestyle=":",
                             alpha=0.70, zorder=3,
                             label=f"{mdl} (trial >5, window shifts)")

        # Training boundary shading + annotation
        if has_any and max_trial > TRAIN_TRIALS:
            y_range = max(y_max - y_min, 0.1)
            ylo = max(0, y_min - y_range * 0.25)
            yhi = y_max + y_range * 0.35
            ax_rew.set_ylim(ylo, yhi)

            for ax in (ax_rew, ax_surv):
                ax.axvspan(TRAIN_TRIALS + 0.5, max_trial + 0.5,
                           alpha=0.07, color="orangered")
                ax.axvline(TRAIN_TRIALS + 0.5, color="darkred", linewidth=2.0,
                           linestyle="--", alpha=0.80, zorder=2)
            ax_rew.text(TRAIN_TRIALS + 0.7, yhi * 0.97,
                        "Oldest context\ndropped here →\n(window shifts)",
                        fontsize=8, color="darkred", va="top", style="italic",
                        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow",
                                  ec="darkred", alpha=0.85, lw=0.8))

        # Baseline reference lines (parsed from Isaac baseline files)
        bl_rew, bl_surv = _bl_ref(bl_suffix)
        if bl_rew is not None:
            ax_rew.axhline(bl_rew, color=COLORS["Baseline"], linewidth=1.2,
                           linestyle="-.", alpha=0.65,
                           label=f"Baseline ({bl_rew:.2f} r/step)")
        if bl_surv is not None:
            ax_surv.axhline(bl_surv, color=COLORS["Baseline"], linewidth=1.2,
                            linestyle="-.", alpha=0.65,
                            label=f"Baseline ({bl_surv:.1f}%)")

        if not has_any:
            for ax in (ax_rew, ax_surv):
                ax.text(0.5, 0.5, "No per-trial data found", ha="center",
                        va="center", transform=ax.transAxes,
                        color="gray", fontsize=10)

        # Reward panel formatting
        ax_rew.set_ylabel("Reward / step (Isaac Lab)", fontsize=10)
        ax_rew.set_title(cond_label, fontsize=12, fontweight="bold")
        if max_trial > 0:
            ax_rew.set_xticks(range(1, max_trial + 1))
        if has_any:
            ax_rew.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

        # Survival panel formatting
        ax_surv.set_xlabel("Trial number", fontsize=10)
        ax_surv.set_ylabel("Survival rate (%)", fontsize=10)
        ax_surv.set_ylim(0, 115)
        ax_surv.axhline(80, color="red", linewidth=1.0, linestyle="--",
                        alpha=0.65, label="80% threshold")
        if max_trial > 0:
            ax_surv.set_xticks(range(1, max_trial + 1))
        if has_any:
            ax_surv.legend(loc="lower left", fontsize=8.5, framealpha=0.9)

    axes[0, 0].set_title("Part 1 — Reward / Step\n2× OOD+ExtCap20",
                          fontsize=11, fontweight="bold")
    axes[0, 1].set_title("Part 1 — Reward / Step\n1× DR  (training range)",
                          fontsize=11, fontweight="bold")
    axes[1, 0].set_title("Part 2 — Survival Rate\n2× OOD+ExtCap20",
                          fontsize=11, fontweight="bold")
    axes[1, 1].set_title("Part 2 — Survival Rate\n1× DR  (training range)",
                          fontsize=11, fontweight="bold")

    fig.suptitle(
        "TXL / TXL-Random — Performance Beyond the 5-Trial Training Window  (Isaac Lab)\n"
        "Solid: trials 1–5 (trained range)   Dotted: trials >5 (oldest tokens dropped — window shifts)\n"
        "Blue dash-dot = Baseline reference  |  Red dashed = 80% survival threshold",
        fontsize=9.5, y=1.01,
    )
    fig.tight_layout()
    savefig(fig, "fig_extra_hallucination")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 4 — ExtCap20 ablation  (Isaac + MuJoCo side by side)
# ──────────────────────────────────────────────────────────────────────────────

def fig4_extcap20_ablation(isaac, mujoco_reports):
    models   = ["Baseline", "TXL", "TXL-Random"]
    prefix   = {"Baseline": "baseline", "TXL": "txl", "TXL-Random": "txlr"}
    colors   = [COLORS[m] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    def _get_muj_rew(rep, mdl):
        if rep is None: return (0, 0)
        conds = rep.get("conditions", {}).get(mdl, {})
        for ck in ("2xDR", "1xDR", "2×DR", "1×DR"):
            if ck in conds and "cum_reward" in conds[ck]:
                return conds[ck]["cum_reward"]
        return (0, 0)

    for axi, (src, title, ylabel) in enumerate([
        ("isaac",  "Isaac Lab — Reward / Step",   "Reward / step"),
        ("mujoco", "MuJoCo — Cumulative Reward",  "Cumulative reward"),
    ]):
        ax = axes[axi]
        x  = np.arange(len(models))
        w  = 0.30

        bars_2x, bars_2x_ec = [], []
        errs_2x, errs_2x_ec = [], []

        for mdl in models:
            if src == "isaac":
                v2x    = isaac.get(f"{prefix[mdl]}_2x",    (0, 0))
                v2x_ec = isaac.get(f"{prefix[mdl]}_2x_ec", (0, 0))
            else:
                v2x    = _get_muj_rew(mujoco_reports.get((mdl, "2×DR")), mdl)
                v2x_ec = _get_muj_rew(mujoco_reports.get((mdl, "2×EC")), mdl)
            bars_2x.append(v2x[0]);    errs_2x.append(v2x[1])
            bars_2x_ec.append(v2x_ec[0]); errs_2x_ec.append(v2x_ec[1])

        for mi, col in enumerate(colors):
            ax.bar(x[mi] - w / 2, bars_2x[mi],    w, color=col, alpha=0.6,
                   yerr=errs_2x[mi],    capsize=4, error_kw={"lw": 1})
            ax.bar(x[mi] + w / 2, bars_2x_ec[mi], w, color=col, alpha=1.0,
                   yerr=errs_2x_ec[mi], capsize=4, error_kw={"lw": 1})

        # Recovery annotation
        for mi in range(len(models)):
            base = bars_2x[mi]; ec = bars_2x_ec[mi]
            if base > 0:
                recov = (ec - base) / max(base, 1) * 100
                sign  = "+" if recov >= 0 else ""
                top = ec + errs_2x_ec[mi] + max(base, ec) * 0.03
                ax.text(x[mi] + w / 2, top, f"{sign}{recov:.0f}%",
                        ha="center", fontsize=9, color="#2d7b2d" if recov >= 0 else "#c04000")

        ax.set_xticks(x)
        ax.set_xticklabels(models, fontsize=10)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0)

    # Shared legend
    from matplotlib.patches import Patch
    leg = [Patch(facecolor="gray", alpha=0.6, label="2× OOD  (ext_force ±40 N)"),
           Patch(facecolor="gray", alpha=1.0, label="2× +ExtCap20  (ext_force ±20 N)")]
    axes[0].legend(handles=leg, fontsize=9)

    fig.suptitle("ExtCap20 Ablation: Effect of External Force Cap on OOD Difficulty\n"
                 "Each model: faded = ±40 N (full OOD), solid = ±20 N (training level)  "
                 "| % = recovery", fontsize=11)
    fig.tight_layout()
    savefig(fig, "fig4_extcap20_ablation")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 5 — Behavior metrics comparison
# ──────────────────────────────────────────────────────────────────────────────

def fig5_behavior_metrics(txl_report):
    if txl_report is None or not txl_report.get("behavior"):
        print("  [skip] fig5: no behavior data")
        return

    beh = txl_report["behavior"]
    metrics = list(beh.keys())
    if not metrics:
        return

    # Short display names
    short = {
        "Gait pattern adherence":  "Gait\nadherence",
        "Foot clearance error":    "Foot\nclearance↓",
        "Foot slip rate":          "Foot slip↓\n(m/s)",
        "Torque smoothness":       "Torque\nsmooth↓",
        "Base height variance":    "Base ht\nvar↓ (m²)",
        "Foot contact symmetry":   "Contact\nsymmetry",
        "Stride consistency var":  "Stride\nconsist↓",
        "Joint torque var":        "Joint τ\nvar↓",
    }
    # Metrics where LOWER is better (mark with ↓ in short name)
    lower_better = {"Foot clearance error", "Foot slip rate", "Torque smoothness",
                    "Base height variance", "Stride consistency var", "Joint torque var"}

    groups = ["Base_1x", "Base_2x", "TXL_1x", "TXL_2x"]
    colors = ["#2166ac", "#6baed6", "#d6604d", "#fdae6b"]
    labels = ["Baseline 1×DR", "Baseline 2×DR", "TXL 1×DR", "TXL 2×DR"]

    n = len(metrics)
    x = np.arange(n)
    w = 0.18
    offsets = np.linspace(-1.5 * w, 1.5 * w, 4)

    fig, ax = plt.subplots(figsize=(13, 5))
    for gi, (grp, col, lbl) in enumerate(zip(groups, colors, labels)):
        vals = []
        errs = []
        for mname in metrics:
            entry = beh.get(mname, {})
            if grp in entry:
                vals.append(entry[grp][0])
                errs.append(entry[grp][1])
            else:
                vals.append(0); errs.append(0)
        # Normalize each metric relative to Baseline_1x for comparability
        norm_vals = []
        for mi, mname in enumerate(metrics):
            ref = beh.get(mname, {}).get("Base_1x", (1, 0))[0]
            ref = ref if abs(ref) > 1e-9 else 1.0
            norm_vals.append(vals[mi] / ref)
        ax.bar(x + offsets[gi], norm_vals, w,
               color=col, label=lbl, edgecolor="white", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels([short.get(m, m) for m in metrics], fontsize=8.5)
    ax.axhline(1.0, color="black", linewidth=0.8, linestyle="--", label="Baseline 1× ref")
    ax.set_ylabel("Value normalized to Baseline 1×DR")
    ax.set_title("Behavior Metrics Comparison — Normalized to Baseline 1×DR\n"
                 "(↓ = lower is better)", fontsize=12)
    ax.legend(loc="upper right", fontsize=9)
    # Clip y-axis so outliers (e.g. stride consistency ×18) don't crush other bars.
    # Any clipped bar gets a text annotation showing its actual value.
    YMAX = 4.5
    for bar_container in ax.containers:
        for bar in bar_container:
            h = bar.get_height()
            if h > YMAX:
                bx = bar.get_x() + bar.get_width() / 2
                ax.text(bx, YMAX * 0.97, f"×{h:.0f}", ha="center", va="top",
                        fontsize=7, color="black", rotation=90)
    ax.set_ylim(0, YMAX)
    ax.text(0.99, 0.99, f"Y-axis clipped at {YMAX}×  (bars exceeding shown as ×N)",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7, color="gray", style="italic")
    savefig(fig, "fig5_behavior_metrics")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 6 — Learning curves
# ──────────────────────────────────────────────────────────────────────────────

ISAAC_LOG_ROOT = "/home/drl-68/IsaacLab/logs/rsl_rl"

MODEL_DIRS = {
    "Baseline": [
        os.path.join(ISAAC_LOG_ROOT, "unitree_go2_velocity_baseline", d)
        for d in [
            "2026-04-22_17-00-07", "2026-04-22_17-02-13",
            "2026-04-29_18-22-57", "2026-04-29_18-24-42",
        ]
    ],
    "TXL": [
        os.path.join(ISAAC_LOG_ROOT, "unitree_go2_velocity_txl", d)
        for d in ["2026-04-28_22-44-22", "2026-04-28_22-45-58"]
    ],
    "TXL-Random": [
        os.path.join(ISAAC_LOG_ROOT, "unitree_go2_velocity_txl_random", d)
        for d in [
            "2026-04-22_20-09-42", "2026-04-22_20-27-53", "2026-04-22_20-32-00",
        ]
    ],
}


def fig6_learning_curves():
    SMOOTH_W = 30
    fig, ax = plt.subplots(figsize=(9, 4.5))

    found_any = False
    for mdl, dirs in MODEL_DIRS.items():
        steps, vals = load_learning_curve(dirs)
        if steps is None or len(steps) == 0:
            print(f"  [warn] no tfevents data for {mdl}")
            continue
        found_any = True
        # Convert steps to millions
        steps_M = steps / 1e6
        # Sort
        idx = np.argsort(steps_M)
        steps_M = steps_M[idx]; vals = vals[idx]
        # Smooth
        smoothed = smooth(vals, SMOOTH_W)
        col = COLORS[mdl]
        ax.plot(steps_M, vals, color=col, alpha=0.18, linewidth=0.7)
        ax.plot(steps_M, smoothed, color=col, linewidth=2.0, label=mdl)

    if not found_any:
        ax.text(0.5, 0.5, "No TFEvents data found", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray")
    else:
        ax.set_xlabel("Training iterations (×10⁶ env steps)")
        ax.set_ylabel("Mean episode reward")
        ax.set_title("Learning Curves — All Three Models\n"
                     "All trained for ~1.31 B total env steps (512 envs × 128 steps × 20 000 iters)",
                     fontsize=12)
        ax.legend(loc="lower right", fontsize=10)
    savefig(fig, "fig6_learning_curves")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 7 — Isaac Lab: OOD gap summary (table-style)
# ──────────────────────────────────────────────────────────────────────────────

def fig7_ood_gap_table(isaac):
    """Heatmap-style table of OOD retention = cond_2x / cond_1x × 100%."""
    models   = ["Baseline", "TXL", "TXL-Random"]
    prefix   = {"Baseline": "baseline", "TXL": "txl", "TXL-Random": "txlr"}
    conds    = [("2x", "2× OOD"), ("2x_ec", "2× +ExtCap20")]

    data   = np.full((len(models), len(conds)), np.nan)
    for mi, mdl in enumerate(models):
        v1x = isaac.get(f"{prefix[mdl]}_1x")
        for ci, (csuf, _) in enumerate(conds):
            v2 = isaac.get(f"{prefix[mdl]}_{csuf}")
            if v1x and v2 and v1x[0] > 0:
                data[mi, ci] = v2[0] / v1x[0] * 100

    fig, ax = plt.subplots(figsize=(6, 3.5))
    masked = np.ma.masked_invalid(data)
    cmap = plt.cm.RdYlGn
    cmap.set_bad(color="#eeeeee")
    im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=120, aspect="auto")
    plt.colorbar(im, ax=ax, label="Retention (%)")

    ax.set_xticks(range(len(conds)))
    ax.set_xticklabels([c[1] for c in conds])
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)

    for mi in range(len(models)):
        for ci in range(len(conds)):
            v = data[mi, ci]
            txt = f"{v:.0f}%" if not np.isnan(v) else "—"
            ax.text(ci, mi, txt, ha="center", va="center",
                    fontsize=12, fontweight="bold",
                    color="black" if 30 < v < 90 else "white" if not np.isnan(v) else "gray")

    ax.set_title("Isaac Lab: OOD Retention = R(2×) / R(1×) × 100%\n"
                 "(>70% = good; red = degraded)", fontsize=11)
    fig.tight_layout()
    savefig(fig, "fig7_ood_gap_heatmap")


# ──────────────────────────────────────────────────────────────────────────────
# Figure 8 — 3-model comparison summary radar
# ──────────────────────────────────────────────────────────────────────────────

def fig8_three_model_bars(isaac_rps, isaac_last, isaac_cond, mujoco_reports):
    """
    3-panel summary:
      Panel 1 — Isaac r/step ACROSS ALL TRIALS  (overall episode performance)
      Panel 2 — Isaac r/step LAST TRIAL ONLY    (performance after adaptation)
      Panel 3 — MuJoCo survival rate (episode-level)

    Showing both RPS and LAST highlights the adaptation benefit of TXL models:
    a gap between panel-1 and panel-2 for 2× OOD means the final trial is
    better/worse than the episode average → in-context adaptation signal.
    """
    models  = ["Baseline", "TXL", "TXL-Random"]
    prefix  = {"Baseline": "baseline", "TXL": "txl", "TXL-Random": "txlr"}
    n = len(models)

    muj_surv_1x, muj_surv_2x = [], []
    for mdl in models:
        r1 = mujoco_reports.get((mdl, "1×DR"))
        r2 = mujoco_reports.get((mdl, "2×DR"))
        def _surv(rep, mdl, ckey):
            if rep is None: return None
            conds = rep.get("conditions", {}).get(mdl, {})
            for ck in (ckey, ckey + "DR", ckey.replace("×", "x") + "DR"):
                if ck in conds and "survival" in conds[ck]:
                    return conds[ck]["survival"]
            return None
        muj_surv_1x.append(_surv(r1, mdl, "1×"))
        muj_surv_2x.append(_surv(r2, mdl, "2×"))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    x = np.arange(n)
    w = 0.35
    model_colors = [COLORS[m] for m in models]

    # Colored legend handles that match the actual bars (model color + condition hatch)
    def _leg_handles(col_list, models_list):
        hs = []
        for col, mdl in zip(col_list, models_list):
            hs.append(mpatches.Patch(facecolor=col, alpha=1.0,  label=f"{mdl} 1× DR"))
            hs.append(mpatches.Patch(facecolor=col, alpha=0.55,
                                     hatch="//", edgecolor="white", label=f"{mdl} 2× OOD"))
        return hs

    has_cond   = len(isaac_cond) > 0
    right_src  = isaac_cond if has_cond else isaac_last
    right_title = ("Last Trial (Survivors)\n(Reward / Step)"
                   if has_cond else "Last Trial [⚠ uncond.]\n(Reward / Step)")
    right_sub   = ("Conditional on survival: true\nadapted performance"
                   if has_cond else "⚠ Includes failed episodes;\nre-run eval for COND metric")

    # ── Panel 0: RPS (across all trials) ──────────────────────────────────
    for axi, (src, title, subtitle) in enumerate([
        (isaac_rps,  "Across All Trials\n(Reward / Step)",
         "Whole-episode r/step; normalized for\nepisode-length differences"),
        (right_src, right_title, right_sub),
    ]):
        ax = axes[axi]
        rps_1x = [src.get(f"{prefix[m]}_1x", (0, 0)) for m in models]
        rps_2x = [src.get(f"{prefix[m]}_2x", (0, 0)) for m in models]
        for mi, (col, v1, v2) in enumerate(zip(
                model_colors, rps_1x, rps_2x)):
            ax.bar(x[mi] - w / 2, v1[0], w, color=col,
                   alpha=1.0 if v1[0] > 0 else 0.2,
                   yerr=v1[1], capsize=3, error_kw={"lw": 1}, edgecolor="white")
            ax.bar(x[mi] + w / 2, v2[0], w, color=col,
                   alpha=0.55 if v2[0] > 0 else 0.1,
                   hatch="//", yerr=v2[1], capsize=3, error_kw={"lw": 1},
                   edgecolor="white")
        ax.set_xticks(x); ax.set_xticklabels(models, fontsize=10)
        ax.set_ylabel("Reward / step")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.text(0.5, -0.18, subtitle, transform=ax.transAxes,
                ha="center", fontsize=7.5, color="#555555", style="italic")
        # Colored legend — matches actual bar colors and hatches
        ax.legend(handles=_leg_handles(model_colors, models),
                  fontsize=7.5, ncols=2, loc="upper right")
        ax.set_ylim(bottom=0)

    # ── Panel 2: MuJoCo survival ───────────────────────────────────────────
    ax = axes[2]
    s1 = [v if v is not None else 0 for v in muj_surv_1x]
    s2 = [v if v is not None else 0 for v in muj_surv_2x]
    valid1 = [v is not None for v in muj_surv_1x]
    valid2 = [v is not None for v in muj_surv_2x]
    for mi, (col, v1, v2, ok1, ok2) in enumerate(
            zip(model_colors, s1, s2, valid1, valid2)):
        ax.bar(x[mi] - w / 2, v1, w, color=col,
               alpha=1.0 if ok1 else 0.15, edgecolor="white")
        ax.bar(x[mi] + w / 2, v2, w, color=col, hatch="//",
               alpha=0.55 if ok2 else 0.08, edgecolor="white")
    ax.axhline(80, color="red", linewidth=1.2, linestyle="--", label="80% threshold")
    ax.set_ylim(0, 115)
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=10)
    ax.set_ylabel("Survival rate (%)")
    ax.set_title("MuJoCo Sim2Sim\nSurvival Rate", fontsize=11, fontweight="bold")
    ax.text(0.5, -0.18, "Episode-level survival (all trials must pass)",
            transform=ax.transAxes, ha="center", fontsize=7.5,
            color="#555555", style="italic")
    surv_leg = _leg_handles(model_colors, models) + [
        mpatches.Patch(facecolor="red", alpha=0.0, edgecolor="red",
                       linestyle="--", label="80% threshold"),
    ]
    ax.legend(handles=surv_leg, fontsize=7.5, ncols=2, loc="lower right")

    # Bold "Part N" titles on Isaac panels
    axes[0].set_title("Part 1 — Across All Trials\n(Reward / Step)",
                      fontsize=11, fontweight="bold")
    axes[1].set_title("Part 2 — Last Trial Only (Survivors)\n(Reward / Step)",
                      fontsize=11, fontweight="bold")
    axes[2].set_title("MuJoCo Sim2Sim\nSurvival Rate", fontsize=11, fontweight="bold")

    # Vertical divider between Isaac panels and MuJoCo panel
    divider_x = (axes[1].get_position().x1 + axes[2].get_position().x0) / 2
    fig.add_artist(plt.Line2D(
        [divider_x, divider_x], [0.08, 0.96],
        transform=fig.transFigure, color="gray",
        linewidth=1.5, linestyle="--", alpha=0.55
    ))

    fig.suptitle("3-Model Summary — Isaac Lab (r/step) and MuJoCo Sim2Sim (survival)\n"
                 "vx = 0.5 m/s  |  30 episodes  |  Baseline = stateless MLP  |  "
                 "TXL/TXL-Random = transformer with KV cache",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    savefig(fig, "fig8_three_model_summary")


# ──────────────────────────────────────────────────────────────────────────────
# Additional visualization suggestions
# ──────────────────────────────────────────────────────────────────────────────

def print_suggestions():
    suggestions = """
╔══════════════════════════════════════════════════════════════════════════════╗
║         ADDITIONAL VISUALIZATION SUGGESTIONS (beyond scalar metrics)        ║
╚══════════════════════════════════════════════════════════════════════════════╝

① VIDEO CLIPS  ────────────────────────────────────────────────────────────────
   • Side-by-side MuJoCo rendering: Baseline 2×OOD vs TXL 2×OOD (same DR seed)
   • Shows concretely how TXL falls vs Baseline recovers (or vice versa)
   • Record with: sim2sim_go2.py --mode viewer --task ... then screen-capture
   • Annotate video: trial number, current reward, ext_force arrow overlaid

② ROBOT POSITION TRACE  ────────────────────────────────────────────────────────
   • X-Y trajectory in world frame for 30 episodes, colored by time
   • Reveals: straight-line tracking vs drift under OOD; compare models
   • Needs: log d.qpos[0:2] every step → scatter/line plot with alpha=0.3
   • Heat-map of endpoint positions shows distribution of outcomes

③ VELOCITY TRACKING TIME-SERIES  ─────────────────────────────────────────────
   • vx_actual vs vx_commanded (0.5 m/s) over one 75-second episode
   • Shows when/how TXL adapts (e.g., after which trial does tracking improve?)
   • Shade trial boundaries; overlay push-disturbance markers as vertical lines

④ JOINT TORQUE TIME-SERIES  ───────────────────────────────────────────────────
   • 12-joint torque over one episode for Baseline vs TXL
   • Reveals: TXL may show lower torque jitter after adaptation
   • Box plots across joints: 1×DR vs 2×OOD  →  metabolic cost proxy

⑤ PER-TRIAL BEHAVIOR HEAT-MAP  ────────────────────────────────────────────────
   • Row = trial (1-5), Col = metric (gait, slip, smooth, ...)
   • Color = normalized value; shows if TXL improves gait quality over time
   • Needs: run eval with per-trial logging enabled in eval_metrics.py

⑥ DR PARAMETER SCATTER  ───────────────────────────────────────────────────────
   • X = sampled friction / mass / ext_force magnitude per episode
   • Y = episode reward;  color = model
   • Reveals which DR parameter hurts most → targeted ablation design

⑦ FAILURE MODE ANALYSIS  ──────────────────────────────────────────────────────
   • For failed episodes (reward < threshold): plot last 3 s of base height
   • Classify: fall-forward, sideways fall, velocity divergence
   • Pie chart: failure modes per model × condition

⑧ CONTACT PATTERN OVER TRIALS  ────────────────────────────────────────────────
   • Binary contact map: 12 cols (feet × contacts), rows = time steps
   • Compare trial 1 vs trial 5 for TXL under 2×OOD
   • Gait footfall diagram (stance/swing phase per foot)

⑨ CUMULATIVE FALLEN TIME  ─────────────────────────────────────────────────────
   • CDF of "time until first fall" across 30 episodes per condition
   • Baseline vs TXL at 2×OOD: shows who falls earlier, who recovers

⑩ ENERGY EFFICIENCY CURVE  ────────────────────────────────────────────────────
   • Cost of Transport (CoT) = Σ|τ·ω| / (m·g·v) per trial
   • Does memory adaptation reduce energy cost over time?
"""
    print(suggestions)


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    setup_style()
    ROOT = os.path.join(os.path.dirname(__file__), "..")
    LOGS = os.path.join(ROOT, "logs")

    print("\n" + "=" * 70)
    print("  OpenTopic — Academic Presentation Visualization")
    print("=" * 70)

    # ── Isaac Lab results ─────────────────────────────────────────────────────
    print("\n[1/3] Parsing Isaac Lab results…")
    isaac_rps, isaac_last, isaac_cond = parse_isaac_txt(os.path.join(LOGS, "isaac_eval_3models.txt"))
    print(f"      RPS  keys : {list(isaac_rps.keys())}")
    print(f"      LAST keys : {list(isaac_last.keys())}")
    print(f"      COND keys : {list(isaac_cond.keys())} {'(re-run eval to populate)' if not isaac_cond else ''}")

    # ── MuJoCo results ───────────────────────────────────────────────────────
    print("\n[2/3] Parsing MuJoCo reports…")
    mujoco_reports = {}

    # (fname, primary_model) — primary_model tells parser which key to store
    # the evaluated model under (MuJoCo reports always label it "TXL").
    report_map = {
        ("Baseline",   "1×DR"):  ("mujoco_report_baseline.txt",        "Baseline"),
        ("Baseline",   "2×DR"):  ("mujoco_report_baseline.txt",        "Baseline"),
        ("Baseline",   "2×EC"):  ("mujoco_report_baseline_2x_ec.txt",  "Baseline"),
        ("TXL",        "1×DR"):  ("mujoco_report_txl.txt",             "TXL"),
        ("TXL",        "2×DR"):  ("mujoco_report_txl.txt",             "TXL"),
        ("TXL",        "2×EC"):  ("mujoco_report_txl_2x_ec.txt",       "TXL"),
        ("TXL-Random", "1×DR"):  ("mujoco_report_txlr.txt",            "TXL-Random"),
        ("TXL-Random", "2×DR"):  ("mujoco_report_txlr.txt",            "TXL-Random"),
        ("TXL-Random", "2×EC"):  ("mujoco_report_txlr_2x_ec.txt",      "TXL-Random"),
    }
    parsed_cache = {}
    for key, (fname, primary_model) in report_map.items():
        fpath = os.path.join(LOGS, fname)
        cache_key = (fpath, primary_model)
        if cache_key not in parsed_cache:
            parsed_cache[cache_key] = parse_mujoco_report(fpath, primary_model=primary_model)
        mujoco_reports[key] = parsed_cache[cache_key]
        status = "OK" if parsed_cache[cache_key] is not None else "MISSING"
        print(f"      {fname:45s} [{primary_model:12s}] → {status}")

    txl_report  = parsed_cache.get((os.path.join(LOGS, "mujoco_report_txl.txt"),  "TXL"))
    txlr_report = parsed_cache.get((os.path.join(LOGS, "mujoco_report_txlr.txt"), "TXL-Random"))

    # ── Figures ──────────────────────────────────────────────────────────────
    print("\n[3/3] Generating figures → logs/figures/\n")

    print("  Fig 1: Isaac reward/step — across all trials vs last trial (2 panels)…")
    fig1_reward_comparison(isaac_rps, isaac_last, isaac_cond)

    print("  Fig 2: MuJoCo reward (across all trials) + last trial (2 panels)…")
    fig2_mujoco_overview(mujoco_reports, txl_report=txl_report)

    print("  Fig 3: TXL + TXL-Random adaptation curves trials 1–5 (Isaac Lab per-trial data)…")
    fig3_adaptation_curve(LOGS, max_trials=5)

    print("  Fig 3b: TXL + TXL-Random adaptation curves trials 1–5 (MuJoCo sim2sim)…")
    fig3b_mujoco_adaptation_curve(txl_report, txlr_report, max_trials=5)

    print("  Fig Extra: TXL/TXL-Random beyond trial 5 — hallucination / degradation…")
    fig_extra_hallucination(LOGS)

    print("  Fig 4: ExtCap20 ablation…")
    fig4_extcap20_ablation(isaac_rps, mujoco_reports)

    print("  Fig 5: Behavior metrics normalized bar chart…")
    fig5_behavior_metrics(txl_report)

    print("  Fig 6: Learning curves from TFEvents…")
    fig6_learning_curves()

    print("  Fig 7: OOD gap heatmap…")
    fig7_ood_gap_table(isaac_rps)

    print("  Fig 8: 3-model summary (across all | last trial | survival)…")
    fig8_three_model_bars(isaac_rps, isaac_last, isaac_cond, mujoco_reports)

    print("\n" + "=" * 70)
    print(f"  All figures saved to: {os.path.abspath(OUTDIR)}")
    print("=" * 70)

    print_suggestions()


if __name__ == "__main__":
    main()
