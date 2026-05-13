"""
Sim2Sim Transfer — Visualization Script (v5, all-tasks edition)
Unitree Go2 Locomotion | Baseline vs TXL vs TXL_Random
IsaacSim → MuJoCo transfer evaluation

Output structure:
  logs/figures/
    task_original_vx0.5_wz0.0/   ← straight forward (vx=0.5, wz=0.0)
    task_optionA_vx1.0_wz0.0/    ← faster straight (vx=1.0, wz=0.0)
    task_optionB_vx0.5_wz1.0/    ← forward + max turn (vx=0.5, wz=1.0)

Label convention: [Simulator · Trial Type · DR Condition]
Normalization:
  Isaac  : reward/step = directly reported
  MuJoCo all-episode  : cum_reward / 3750 steps (5 × 15 s × 50 Hz)
  MuJoCo last-trial   : last_reward / 750 steps (1 × 15 s × 50 Hz)
"""

import math
import matplotlib
import matplotlib.patches
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os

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

C  = {"base": "#2196F3", "txl_p1": "#FB8C00", "txl": "#E53935", "txlr": "#43A047"}
A1 = 0.88; A2 = 0.55; H2 = "//"   # 2×DR hatch
HL = "\\\\"                        # last-trial (T5) hatch
MUJOCO_FULL_STEPS  = 3750
MUJOCO_TRIAL_STEPS = 750

# Cap how many trials we draw on the in-context-adaptation panels (fig3, fig3b, fig10).
# Each policy uses a different random schedule so the raw curves go to wildly
# different x-extents (TXL-P1 up to 8, TXL-P12 up to 9, TXL-Random up to ~23).
# Clipping to the first 8 keeps every model on a comparable x-axis and avoids
# the long sparse tails of TXL-Random that make the figure unreadable.
ADAPT_MAX_TRIALS_DISPLAY = 8

# 4-model layout. P = TXL phase-1-only (intermediate), T = canonical TXL (phase 1+2).
# Figures gracefully fall back to 3 models when P-cells aren't present in the data.
MODELS_LAYOUT_FULL = [
    ("B", "B1", "B2", "base",   "Baseline"),
    ("P", "P1", "P2", "txl_p1", "TXL P1"),
    ("T", "T1", "T2", "txl",    "TXL P12"),
    ("R", "R1", "R2", "txlr",   "TXL_Random"),
]


def models_present(data: dict) -> list[tuple]:
    """Filter MODELS_LAYOUT_FULL to entries whose 1×DR key exists in ``data``."""
    return [m for m in MODELS_LAYOUT_FULL if m[1] in data]

# ─────────────────────────────────────────────────────────────────────────────
# DATA — Original (vx=0.5, vy=0.0, wz=0.0)
# ─────────────────────────────────────────────────────────────────────────────
_ISC_ORIG = {
    "B1": dict(surv=100.0, rps=2.7096, rps_s=0.0581, cond=2.7096, cond_s=0.0581),
    "B2": dict(surv=43.3,  rps=1.7429, rps_s=0.9649, cond=2.4267, cond_s=0.2489),
    "T1": dict(surv=93.3,  rps=2.5624, rps_s=0.7378, cond=2.7416, cond_s=0.1362),
    "T2": dict(surv=13.3,  rps=0.1129, rps_s=1.4377, cond=2.2232, cond_s=0.3900),
    "R1": dict(surv=96.7,  rps=2.6738, rps_s=0.4828, cond=2.7751, cond_s=0.0514),
    "R2": dict(surv=20.0,  rps=0.9480, rps_s=1.3157, cond=2.3709, cond_s=0.2634),
}

# (trial_num, survival%, rps)  — nan trials filtered out
_ITRL_ORIG = {
    "T1": [(1,95.7,2.6845),(2,100.,2.7960),(3,100.,2.8031),(4,100.,2.8046),
           (5,100.,2.7836),(6,100.,2.8081),(7,100.,2.7912),(8,100.,2.8102),
           (9,100.,2.7152)],
    "T2": [(1,46.5,2.4089),(2,87.5,2.3571)],   # trial 3 had 0% survival / nan
    "R1": [(1,97.9,2.7297),(2,100.,2.7504),(3,100.,2.7730),(4,100.,2.7590),
           (5,100.,2.7613),(6,100.,2.7694),(7,100.,2.7672),(8,100.,2.7674),
           (9,100.,2.7584),(10,100.,2.7387),(11,100.,2.7096),(12,100.,2.6587),
           (13,100.,2.7268),(14,100.,2.7224),(15,100.,2.6987)],
    "R2": [(1,56.5,2.4205),(2,84.2,2.5771),(3,100.,2.5400),(4,66.7,2.5187)],
}

_MUJ_ORIG = {
    "B1": dict(surv=100.0, cum=9756.2,  cum_s=154.7,  last_rew=1945.7, last_s=39.1,   last_surv=100.0, vel_rmse=0.071),
    "B2": dict(surv=90.0,  cum=7782.0,  cum_s=2277.9, last_rew=1558.4, last_s=657.6,  last_surv=90.0,  vel_rmse=0.134),
    "T1": dict(surv=100.0, cum=9854.0,  cum_s=150.6,  last_rew=1976.1, last_s=30.0,   last_surv=100.0, vel_rmse=0.068),
    "T2": dict(surv=66.7,  cum=7194.9,  cum_s=3869.1, last_rew=1270.6, last_s=1082.7, last_surv=66.7,  vel_rmse=0.146),
    "R1": dict(surv=100.0, cum=9897.2,  cum_s=114.8,  last_rew=1982.1, last_s=20.0,   last_surv=100.0, vel_rmse=0.100),
    "R2": dict(surv=80.0,  cum=7922.8,  cum_s=1519.2, last_rew=1672.8, last_s=447.1,  last_surv=80.0,  vel_rmse=0.155),
}

# (trial_num, survival%, mean_reward, std)
_MTRL_ORIG = {
    "T1": [(1,100.0,1961.8,32.9),(2,100.0,1975.2,37.0),(3,100.0,1967.2,35.5),
           (4,100.0,1973.7,29.5),(5,100.0,1976.1,30.0)],
    "T2": [(1,76.7,1511.6,662.2),(2,80.0,1483.4,895.6),(3,76.7,1398.6,988.2),
           (4,86.7,1530.7,914.5),(5,66.7,1270.6,1082.7)],
    "R1": [(1,100.0,1975.5,25.4),(2,100.0,1979.9,24.1),(3,100.0,1978.3,36.2),
           (4,100.0,1981.4,21.5),(5,100.0,1982.1,20.0)],
    "R2": [(1,83.3,1641.7,494.6),(2,73.3,1504.3,632.8),(3,86.7,1678.7,461.7),
           (4,63.3,1425.3,650.6),(5,80.0,1672.8,447.1)],
}

_BEH_ORIG = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.4103,0.0486),"B2":(0.3704,0.0682),
         "T1":(0.2986,0.0612),"T2":(0.3011,0.0758),
         "R1":(0.2848,0.0504),"R2":(0.2793,0.0499),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0005,0.0001),"B2":(0.0017,0.0023),
         "T1":(0.0003,0.0001),"T2":(0.0027,0.0065),
         "R1":(0.0003,0.0001),"R2":(0.0019,0.0022),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(1.1279,0.0930),"B2":(1.4096,0.2332),
         "T1":(1.1977,0.1443),"T2":(1.4039,0.4171),
         "R1":(1.1167,0.1322),"R2":(1.3493,0.2666),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(0.2226,0.0271),"B2":(0.7832,0.9270),
         "T1":(0.2059,0.0496),"T2":(0.6547,0.8230),
         "R1":(0.2259,0.0567),"R2":(0.4705,0.2841),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0000,0.0000),"B2":(0.0001,0.0002),
         "T1":(0.0000,0.0000),"T2":(0.0003,0.0005),
         "R1":(0.0000,0.0000),"R2":(0.0001,0.0002),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.2396,0.0694),"B2":(0.1640,0.0905),
         "T1":(0.1129,0.0644),"T2":(0.1063,0.0912),
         "R1":(0.0950,0.0615),"R2":(0.0722,0.0444),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0115,0.0164),"B2":(0.0318,0.0409),
         "T1":(0.0367,0.0722),"T2":(0.0748,0.1904),
         "R1":(0.0238,0.0295),"R2":(0.0337,0.0440),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(11.2393,0.8821),"B2":(15.2793,5.8431),
         "T1":(11.4341,1.0415),"T2":(15.0349,7.2902),
         "R1":(12.2342,1.1482),"R2":(14.2767,2.7844),"up":False},
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA — Option A (vx=1.0, vy=0.0, wz=0.0)
# ─────────────────────────────────────────────────────────────────────────────
_ISC_OPTA = {
    "B1": dict(surv=100.0, rps=2.4046, rps_s=0.0812, cond=2.4046, cond_s=0.0812),
    "B2": dict(surv=30.0,  rps=0.8209, rps_s=1.4488, cond=1.8103, cond_s=0.4496),
    "T1": dict(surv=76.7,  rps=1.7915, rps_s=1.2035, cond=2.4374, cond_s=0.0880),
    "T2": dict(surv=20.0,  rps=0.2800, rps_s=1.4757, cond=2.1074, cond_s=0.2306),
    "R1": dict(surv=56.7,  rps=1.7317, rps_s=1.1327, cond=2.4607, cond_s=0.0849),
    "R2": dict(surv=3.3,   rps=-0.1511,rps_s=1.4044, cond=2.1780, cond_s=0.0000),
}

_ITRL_OPTA = {
    "T1": [(1,85.4,2.3333),(2,100.,2.4543),(3,100.,2.4577),(4,100.,2.4606),
           (5,100.,2.4776),(6,100.,2.4744),(7,100.,2.4653)],
    "T2": [(1,60.0,1.8612),(2,73.7,2.0352),(3,91.7,2.1537)],
    "R1": [(1,78.7,2.4140),(2,97.1,2.4735),(3,93.1,2.4888),(4,100.,2.4342),
           (5,100.,2.4514),(6,100.,2.4647),(7,100.,2.4307),(8,100.,2.4328),
           (9,100.,2.3574),(10,100.,2.3621),(11,100.,2.3422),(12,100.,2.3127),
           (13,100.,2.3201),(14,100.,2.3176),(15,100.,2.2787)],
    "R2": [(1,18.2,2.0208)],   # trial 2 had 0% survival / nan
}

_MUJ_OPTA = {
    "B1": dict(surv=100.0, cum=7765.9,  cum_s=362.5,  last_rew=1557.4, last_s=78.6,   last_surv=100.0, vel_rmse=0.097),
    "B2": dict(surv=60.0,  cum=3698.1,  cum_s=3374.6, last_rew=758.9,  last_s=726.5,  last_surv=60.0,  vel_rmse=0.323),
    "T1": dict(surv=100.0, cum=8470.1,  cum_s=167.2,  last_rew=1702.6, last_s=33.4,   last_surv=100.0, vel_rmse=0.100),
    "T2": dict(surv=56.7,  cum=3027.6,  cum_s=5049.7, last_rew=622.6,  last_s=1150.4, last_surv=56.7,  vel_rmse=0.389),
    "R1": dict(surv=96.7,  cum=8360.2,  cum_s=764.0,  last_rew=1661.8, last_s=228.8,  last_surv=96.7,  vel_rmse=0.165),
    "R2": dict(surv=56.7,  cum=4070.2,  cum_s=4779.0, last_rew=802.1,  last_s=1012.0, last_surv=56.7,  vel_rmse=0.339),
}

_MTRL_OPTA = {
    "T1": [(1,100.0,1682.5,43.2),(2,100.0,1697.9,35.7),(3,100.0,1694.9,37.9),
           (4,100.0,1692.1,40.0),(5,100.0,1702.6,33.4)],
    "T2": [(1,60.0,566.1,1013.6),(2,66.7,585.1,1180.6),(3,66.7,775.9,1030.2),
           (4,56.7,478.0,1299.8),(5,56.7,622.6,1150.4)],
    "R1": [(1,100.0,1696.1,39.0),(2,96.7,1642.8,316.4),(3,100.0,1697.7,38.2),
           (4,96.7,1661.9,192.7),(5,96.7,1661.8,228.8)],
    "R2": [(1,56.7,843.9,1069.3),(2,50.0,876.6,983.0),(3,56.7,759.3,1099.8),
           (4,53.3,788.3,956.8),(5,56.7,802.1,1012.0)],
}

_BEH_OPTA = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.6020,0.0477),"B2":(0.4672,0.0982),
         "T1":(0.6470,0.0366),"T2":(0.4655,0.1406),
         "R1":(0.5986,0.0497),"R2":(0.4683,0.1293),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0012,0.0002),"B2":(0.0188,0.0269),
         "T1":(0.0017,0.0002),"T2":(0.0068,0.0070),
         "R1":(0.0017,0.0004),"R2":(0.0057,0.0063),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(2.6214,0.2645),"B2":(2.6498,0.5766),
         "T1":(2.4837,0.2639),"T2":(2.3970,0.4279),
         "R1":(2.4175,0.3324),"R2":(2.5441,0.6643),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(0.5995,0.0751),"B2":(2.3716,2.5178),
         "T1":(0.4814,0.0427),"T2":(1.3501,0.7711),
         "R1":(0.4292,0.2284),"R2":(1.1064,0.8106),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0000,0.0000),"B2":(0.0005,0.0006),
         "T1":(0.0000,0.0000),"T2":(0.0011,0.0011),
         "R1":(0.0000,0.0001),"R2":(0.0004,0.0005),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.4722,0.0740),"B2":(0.3374,0.0920),
         "T1":(0.5321,0.0523),"T2":(0.3032,0.1681),
         "R1":(0.4891,0.0758),"R2":(0.3329,0.1374),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0316,0.0548),"B2":(0.0124,0.0181),
         "T1":(0.0013,0.0006),"T2":(0.0118,0.0131),
         "R1":(0.0024,0.0038),"R2":(0.0115,0.0198),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(16.6112,1.4033),"B2":(30.3656,15.5508),
         "T1":(16.6158,1.1494),"T2":(21.9376,7.0855),
         "R1":(16.6732,1.3596),"R2":(20.1201,4.0276),"up":False},
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA — Option B (vx=0.5, vy=0.0, wz=1.0)
# ─────────────────────────────────────────────────────────────────────────────
_ISC_OPTB = {
    "B1": dict(surv=100.0, rps=2.5918, rps_s=0.0582, cond=2.5918, cond_s=0.0582),
    "B2": dict(surv=60.0,  rps=1.2312, rps_s=1.3282, cond=1.9423, cond_s=0.5529),
    "T1": dict(surv=83.3,  rps=2.1571, rps_s=1.1160, cond=2.6523, cond_s=0.0833),
    "T2": dict(surv=26.7,  rps=0.8342, rps_s=1.4248, cond=2.4441, cond_s=0.2582),
    "R1": dict(surv=96.7,  rps=2.5471, rps_s=0.4348, cond=2.6197, cond_s=0.0722),
    "R2": dict(surv=3.3,   rps=0.7440, rps_s=1.2840, cond=2.0270, cond_s=0.0000),
}

_ITRL_OPTB = {
    "T1": [(1,88.6,2.5513),(2,100.,2.6856),(3,100.,2.6679),(4,100.,2.6719),
           (5,100.,2.6539),(6,100.,2.6983),(7,100.,2.6685),(8,100.,2.6603)],
    "T2": [(1,59.1,2.1572),(2,85.0,2.1538),(3,100.,2.4130)],  # trial 4 had nan
    "R1": [(1,97.7,2.5746),(2,100.,2.6107),(3,100.,2.6187),(4,100.,2.5958),
           (5,100.,2.6005),(6,100.,2.5993),(7,100.,2.5958),(8,100.,2.5959),
           (9,100.,2.6111),(10,100.,2.5718),(11,100.,2.5486),(12,100.,2.5006)],
    "R2": [(1,35.0,2.1936),(2,40.0,2.1894),(3,100.,2.4072)],
}

_MUJ_OPTB = {
    "B1": dict(surv=100.0, cum=8695.8,  cum_s=228.4,  last_rew=1732.3, last_s=51.5,   last_surv=100.0, vel_rmse=0.071),
    "B2": dict(surv=63.3,  cum=5608.8,  cum_s=2723.0, last_rew=1051.9, last_s=670.0,  last_surv=63.3,  vel_rmse=0.170),
    "T1": dict(surv=100.0, cum=9312.1,  cum_s=595.8,  last_rew=1872.8, last_s=77.5,   last_surv=100.0, vel_rmse=0.101),
    "T2": dict(surv=60.0,  cum=4528.9,  cum_s=5940.1, last_rew=859.6,  last_s=1340.6, last_surv=60.0,  vel_rmse=0.229),
    "R1": dict(surv=83.3,  cum=7564.9,  cum_s=1863.0, last_rew=1492.8, last_s=435.4,  last_surv=83.3,  vel_rmse=0.179),
    "R2": dict(surv=66.7,  cum=3478.0,  cum_s=4343.9, last_rew=729.2,  last_s=959.0,  last_surv=66.7,  vel_rmse=0.321),
}

_MTRL_OPTB = {
    "T1": [(1,100.0,1867.4,70.7),(2,96.7,1824.8,326.0),(3,100.0,1873.3,72.6),
           (4,100.0,1873.8,75.5),(5,100.0,1872.8,77.5)],
    "T2": [(1,60.0,1009.8,1238.7),(2,66.7,893.6,1286.3),(3,53.3,829.5,1254.2),
           (4,60.0,936.3,1184.6),(5,60.0,859.6,1340.6)],
    "R1": [(1,86.7,1575.4,341.2),(2,80.0,1486.6,449.3),(3,90.0,1539.8,417.4),
           (4,83.3,1470.3,492.2),(5,83.3,1492.8,435.4)],
    "R2": [(1,60.0,769.4,860.2),(2,60.0,573.9,967.9),(3,66.7,676.5,945.8),
           (4,63.3,728.9,893.6),(5,66.7,729.2,959.0)],
}

_BEH_OPTB = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.4445,0.0601),"B2":(0.3923,0.0668),
         "T1":(0.3873,0.0649),"T2":(0.3728,0.1138),
         "R1":(0.3359,0.0344),"R2":(0.3312,0.0570),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0006,0.0001),"B2":(0.0050,0.0080),
         "T1":(0.0007,0.0003),"T2":(0.0077,0.0118),
         "R1":(0.0016,0.0022),"R2":(0.0047,0.0055),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(1.2600,0.0960),"B2":(1.4976,0.2722),
         "T1":(1.4587,0.1353),"T2":(1.6296,0.3363),
         "R1":(1.5184,0.1586),"R2":(1.6996,0.2822),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(0.3317,0.0495),"B2":(1.2146,1.0280),
         "T1":(0.3609,0.2512),"T2":(0.8334,0.7915),
         "R1":(0.5999,0.3484),"R2":(0.8723,0.5913),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0000,0.0000),"B2":(0.0003,0.0003),
         "T1":(0.0000,0.0001),"T2":(0.0004,0.0006),
         "R1":(0.0001,0.0002),"R2":(0.0005,0.0006),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.2752,0.0867),"B2":(0.2019,0.0799),
         "T1":(0.1694,0.0842),"T2":(0.1807,0.1134),
         "R1":(0.1197,0.0405),"R2":(0.1107,0.0659),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0087,0.0051),"B2":(0.0102,0.0064),
         "T1":(0.0060,0.0027),"T2":(0.0080,0.0074),
         "R1":(0.0079,0.0047),"R2":(0.0082,0.0071),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(12.1336,1.1377),"B2":(18.6684,6.7264),
         "T1":(11.3239,0.9798),"T2":(15.3880,7.0810),
         "R1":(12.9359,1.6088),"R2":(15.0620,4.2763),"up":False},
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA — New OOD velocity tasks (MuJoCo only · 3 trials × 15 s each)
# ─────────────────────────────────────────────────────────────────────────────

_MUJ_VX15 = {
    "B1": dict(surv=86.7, cum=2805.8, cum_s=804.4,  last_rew=881.2,  last_s=475.2,  last_surv=86.7,  vel_rmse=0.207),
    "B2": dict(surv=53.3, cum=586.1,  cum_s=1485.7, last_rew=199.3,  last_s=684.1,  last_surv=53.3,  vel_rmse=0.500),
    "T1": dict(surv=100., cum=3432.1, cum_s=429.4,  last_rew=1204.6, last_s=76.7,   last_surv=100.0, vel_rmse=0.168),
    "T2": dict(surv=46.7, cum=1415.6, cum_s=1600.6, last_rew=501.3,  last_s=534.5,  last_surv=46.7,  vel_rmse=0.427),
    "R1": dict(surv=73.3, cum=2845.5, cum_s=1268.4, last_rew=919.6,  last_s=544.8,  last_surv=73.3,  vel_rmse=0.319),
    "R2": dict(surv=26.7, cum=620.5,  cum_s=1723.4, last_rew=105.5,  last_s=696.3,  last_surv=26.7,  vel_rmse=0.702),
}
_MTRL_VX15 = {
    "T1": [(1,93.3,1075.0,350.6),(2,96.7,1152.5,217.3),(3,100.0,1204.6,76.7)],
    "T2": [(1,56.7,524.0,530.5),(2,43.3,390.3,743.7),(3,46.7,501.3,534.5)],
    "R1": [(1,73.3,918.3,516.4),(2,80.0,1007.6,476.7),(3,73.3,919.6,544.8)],
    "R2": [(1,33.3,264.4,624.2),(2,26.7,250.6,632.3),(3,26.7,105.5,696.3)],
}
_BEH_VX15 = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.6354,0.0631),"B2":(0.4951,0.1372),
         "T1":(0.6859,0.0429),"T2":(0.5652,0.1425),
         "R1":(0.6111,0.1276),"R2":(0.4451,0.1768),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0028,0.0031),"B2":(0.0152,0.0146),
         "T1":(0.0028,0.0037),"T2":(0.0103,0.0128),
         "R1":(0.0071,0.0092),"R2":(0.0141,0.0100),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(3.9480,0.7133),"B2":(3.3683,1.1047),
         "T1":(3.9633,0.6127),"T2":(4.2192,1.2806),
         "R1":(3.5834,0.7245),"R2":(3.1423,1.0774),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(1.2958,0.3679),"B2":(2.8990,1.7805),
         "T1":(1.4258,0.3102),"T2":(2.1841,1.2830),
         "R1":(1.4484,0.9762),"R2":(1.9006,0.8757),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0001,0.0001),"B2":(0.0005,0.0006),
         "T1":(0.0001,0.0002),"T2":(0.0007,0.0008),
         "R1":(0.0001,0.0002),"R2":(0.0005,0.0005),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.5132,0.0795),"B2":(0.3936,0.1376),
         "T1":(0.5684,0.0500),"T2":(0.4599,0.1357),
         "R1":(0.4905,0.1306),"R2":(0.3375,0.1736),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0086,0.0163),"B2":(0.0148,0.0110),
         "T1":(0.0027,0.0016),"T2":(0.0100,0.0105),
         "R1":(0.0079,0.0104),"R2":(0.0078,0.0068),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(24.9241,4.5404),"B2":(34.7742,9.8230),
         "T1":(24.4024,2.4420),"T2":(28.8468,5.6383),
         "R1":(23.4934,2.0689),"R2":(23.8292,6.6078),"up":False},
}

_MUJ_VXM15 = {
    "B1": dict(surv=86.7, cum=2959.7, cum_s=1022.1, last_rew=967.0,  last_s=464.9,  last_surv=86.7,  vel_rmse=0.213),
    "B2": dict(surv=60.0, cum=410.1,  cum_s=2340.6, last_rew=77.2,   last_s=1041.3, last_surv=60.0,  vel_rmse=0.517),
    "T1": dict(surv=100., cum=3405.2, cum_s=631.6,  last_rew=1167.2, last_s=204.4,  last_surv=100.0, vel_rmse=0.257),
    "T2": dict(surv=70.0, cum=1610.1, cum_s=1565.2, last_rew=570.6,  last_s=596.1,  last_surv=70.0,  vel_rmse=0.663),
    "R1": dict(surv=93.3, cum=3620.5, cum_s=943.8,  last_rew=1206.4, last_s=362.8,  last_surv=93.3,  vel_rmse=0.277),
    "R2": dict(surv=73.3, cum=2100.8, cum_s=1456.8, last_rew=655.8,  last_s=561.1,  last_surv=73.3,  vel_rmse=0.476),
}
_MTRL_VXM15 = {
    "T1": [(1,96.7,1062.1,341.4),(2,100.0,1175.9,226.9),(3,100.0,1167.2,204.4)],
    "T2": [(1,73.3,412.8,587.0),(2,86.7,626.7,613.3),(3,70.0,570.6,596.1)],
    "R1": [(1,100.0,1218.7,288.1),(2,100.0,1195.3,319.5),(3,93.3,1206.4,362.8)],
    "R2": [(1,83.3,752.8,489.4),(2,76.7,692.1,539.8),(3,73.3,655.8,561.1)],
}
_BEH_VXM15 = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.6375,0.0994),"B2":(0.4503,0.1179),
         "T1":(0.6797,0.0898),"T2":(0.4547,0.1680),
         "R1":(0.6731,0.1069),"R2":(0.5455,0.1597),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0072,0.0101),"B2":(0.0192,0.0216),
         "T1":(0.0026,0.0007),"T2":(0.0039,0.0040),
         "R1":(0.0029,0.0011),"R2":(0.0041,0.0032),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(2.4247,0.5239),"B2":(2.9246,1.1801),
         "T1":(1.9897,0.3712),"T2":(2.4308,1.2374),
         "R1":(1.9816,0.4219),"R2":(2.5945,1.2710),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(1.4259,0.5130),"B2":(3.2895,1.5462),
         "T1":(0.8036,0.1122),"T2":(0.9655,0.4125),
         "R1":(0.9086,0.1901),"R2":(1.0500,0.2652),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0002,0.0003),"B2":(0.0007,0.0007),
         "T1":(0.0001,0.0001),"T2":(0.0004,0.0004),
         "R1":(0.0001,0.0001),"R2":(0.0004,0.0004),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.5260,0.1199),"B2":(0.3057,0.1474),
         "T1":(0.5703,0.1129),"T2":(0.3018,0.1906),
         "R1":(0.5358,0.1415),"R2":(0.3989,0.2036),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0109,0.0166),"B2":(0.0859,0.1605),
         "T1":(0.0077,0.0103),"T2":(0.0173,0.0163),
         "R1":(0.0202,0.0588),"R2":(0.0188,0.0172),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(23.1400,5.3712),"B2":(37.3352,15.9882),
         "T1":(21.7612,2.3466),"T2":(22.4273,7.5943),
         "R1":(20.9534,2.3107),"R2":(25.3188,7.5491),"up":False},
}

_MUJ_WZ15 = {
    "B1": dict(surv=96.7, cum=3410.6, cum_s=437.4,  last_rew=1151.4, last_s=216.2,  last_surv=96.7,  vel_rmse=0.136),
    "B2": dict(surv=26.7, cum=357.4,  cum_s=1530.7, last_rew=185.7,  last_s=530.3,  last_surv=26.7,  vel_rmse=0.486),
    "T1": dict(surv=96.7, cum=3906.5, cum_s=635.3,  last_rew=1307.3, last_s=271.2,  last_surv=96.7,  vel_rmse=0.144),
    "T2": dict(surv=56.7, cum=1811.1, cum_s=1999.8, last_rew=611.9,  last_s=989.3,  last_surv=56.7,  vel_rmse=0.333),
    "R1": dict(surv=13.3, cum=1417.1, cum_s=1036.1, last_rew=401.4,  last_s=397.3,  last_surv=13.3,  vel_rmse=0.268),
    "R2": dict(surv=10.0, cum=1059.3, cum_s=1195.8, last_rew=286.3,  last_s=402.1,  last_surv=10.0,  vel_rmse=0.381),
}
_MTRL_WZ15 = {
    "T1": [(1,93.3,1238.8,367.9),(2,100.0,1360.4,91.3),(3,96.7,1307.3,271.2)],
    "T2": [(1,43.3,607.4,640.8),(2,46.7,591.8,623.0),(3,56.7,611.9,989.3)],
    "R1": [(1,23.3,543.6,421.5),(2,23.3,472.1,419.4),(3,13.3,401.4,397.3)],
    "R2": [(1,20.0,341.5,456.5),(2,30.0,431.5,456.7),(3,10.0,286.3,402.1)],
}
_BEH_WZ15 = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.5522,0.0757),"B2":(0.4139,0.1085),
         "T1":(0.5458,0.0415),"T2":(0.4699,0.1284),
         "R1":(0.4394,0.0426),"R2":(0.4021,0.1020),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0018,0.0021),"B2":(0.0264,0.0341),
         "T1":(0.0013,0.0016),"T2":(0.0073,0.0121),
         "R1":(0.0087,0.0052),"R2":(0.0102,0.0071),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(2.4059,0.1798),"B2":(2.5732,0.4588),
         "T1":(2.4009,0.2008),"T2":(2.3370,0.3977),
         "R1":(2.5407,0.2659),"R2":(2.4083,0.3666),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(0.7782,0.1511),"B2":(3.3804,2.4298),
         "T1":(0.7876,0.2886),"T2":(1.6561,1.4553),
         "R1":(1.5225,0.4030),"R2":(1.5257,0.7866),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0001,0.0001),"B2":(0.0010,0.0008),
         "T1":(0.0001,0.0003),"T2":(0.0008,0.0009),
         "R1":(0.0002,0.0001),"R2":(0.0003,0.0003),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.3980,0.1098),"B2":(0.3222,0.0920),
         "T1":(0.3747,0.0522),"T2":(0.3132,0.1267),
         "R1":(0.2641,0.0501),"R2":(0.2450,0.0971),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0180,0.0069),"B2":(0.0134,0.0085),
         "T1":(0.0140,0.0081),"T2":(0.0141,0.0120),
         "R1":(0.0174,0.0049),"R2":(0.0125,0.0076),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(18.9439,2.1212),"B2":(39.8560,18.6539),
         "T1":(17.2009,2.1028),"T2":(22.8662,6.4935),
         "R1":(22.0304,1.7768),"R2":(22.1582,5.5227),"up":False},
}

_MUJ_VY10 = {
    "B1": dict(surv=56.7, cum=1753.1, cum_s=1065.9, last_rew=563.3,  last_s=553.5,  last_surv=56.7,  vel_rmse=0.258),
    "B2": dict(surv=30.0, cum=563.1,  cum_s=1367.0, last_rew=98.2,   last_s=454.8,  last_surv=30.0,  vel_rmse=0.444),
    "T1": dict(surv=93.3, cum=3816.2, cum_s=624.6,  last_rew=1260.4, last_s=301.1,  last_surv=93.3,  vel_rmse=0.170),
    "T2": dict(surv=60.0, cum=2444.3, cum_s=1460.9, last_rew=732.5,  last_s=610.3,  last_surv=60.0,  vel_rmse=0.319),
    "R1": dict(surv=96.7, cum=3385.5, cum_s=581.2,  last_rew=1141.5, last_s=167.0,  last_surv=96.7,  vel_rmse=0.360),
    "R2": dict(surv=50.0, cum=1937.8, cum_s=1380.4, last_rew=672.7,  last_s=481.2,  last_surv=50.0,  vel_rmse=0.419),
}
_MTRL_VY10 = {
    "T1": [(1,93.3,1231.8,326.1),(2,96.7,1324.0,257.0),(3,93.3,1260.4,301.1)],
    "T2": [(1,66.7,855.1,522.2),(2,73.3,856.7,585.2),(3,60.0,732.5,610.3)],
    "R1": [(1,93.3,1088.5,309.7),(2,93.3,1155.6,226.0),(3,96.7,1141.5,167.0)],
    "R2": [(1,56.7,674.0,537.0),(2,50.0,591.1,522.5),(3,50.0,672.7,481.2)],
}
_BEH_VY10 = {
    "Gait Adherence\n(↑ better)":
        {"B1":(0.4767,0.0615),"B2":(0.4067,0.0859),
         "T1":(0.6794,0.0537),"T2":(0.5398,0.1300),
         "R1":(0.5718,0.0817),"R2":(0.4623,0.1249),"up":True},
    "Foot Clearance\nError (↓ better)":
        {"B1":(0.0037,0.0024),"B2":(0.0124,0.0112),
         "T1":(0.0019,0.0013),"T2":(0.0036,0.0028),
         "R1":(0.0014,0.0006),"R2":(0.0048,0.0050),"up":False},
    "Foot Slip Rate\n(↓ better, m/s)":
        {"B1":(2.0263,0.2013),"B2":(2.2655,0.5213),
         "T1":(2.3277,0.2800),"T2":(2.3106,0.6001),
         "R1":(1.8126,0.2366),"R2":(2.1560,0.4542),"up":False},
    "Torque Smoothness\n(↓ better)":
        {"B1":(1.6651,0.5658),"B2":(2.1942,1.2712),
         "T1":(1.0122,0.1374),"T2":(1.1624,0.2586),
         "R1":(0.6930,0.0905),"R2":(1.0066,0.3104),"up":False},
    "Base Height\nVariance (↓ better)":
        {"B1":(0.0004,0.0004),"B2":(0.0008,0.0006),
         "T1":(0.0001,0.0001),"T2":(0.0003,0.0004),
         "R1":(0.0000,0.0000),"R2":(0.0002,0.0003),"up":False},
    "Foot Contact\nSymmetry (↑ better)":
        {"B1":(0.2989,0.0705),"B2":(0.2763,0.0980),
         "T1":(0.5742,0.0754),"T2":(0.3879,0.1592),
         "R1":(0.4154,0.1136),"R2":(0.2877,0.1396),"up":True},
    "Stride Consistency\n(↓ better, m²)":
        {"B1":(0.0206,0.0258),"B2":(0.0329,0.0507),
         "T1":(0.0075,0.0040),"T2":(0.0156,0.0257),
         "R1":(0.0160,0.0196),"R2":(0.0088,0.0116),"up":False},
    "Joint Torque\nVariance (↓ better)":
        {"B1":(26.6340,7.1215),"B2":(33.6887,12.0534),
         "T1":(17.6602,2.4427),"T2":(19.5601,5.0342),
         "R1":(16.3692,1.8286),"R2":(18.9187,4.1170),"up":False},
}

# ─────────────────────────────────────────────────────────────────────────────
# TASK REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
# Build the TASKS list dynamically from logs/results.json (4-model fresh data)
# when available; fall back to the hardcoded 3-model dicts above otherwise.
try:
    from data_loader import build_tasks_list
    TASKS = build_tasks_list()
    if TASKS:
        print(f"[plot] Using fresh data from logs/results.json ({len(TASKS)} tasks)")
    else:
        raise RuntimeError("data_loader returned empty TASKS")
except Exception as _e:
    print(f"[plot] data_loader unavailable ({_e}); falling back to hardcoded 3-model data.")
    TASKS = [
        dict(folder="task_original_vx0.5_wz0.0",
             name="Original Task  (vx=0.5 m/s, vy=0.0, wz=0.0 rad/s — straight forward)",
             cmd="vx=0.50 m/s · vy=0.00 · wz=0.00 rad/s", n_trials=5,
             isc=_ISC_ORIG, itrl=_ITRL_ORIG, muj=_MUJ_ORIG, mtrl=_MTRL_ORIG, beh=_BEH_ORIG),
        dict(folder="task_optionA_vx1.0_wz0.0",
             name="Option A Task  (vx=1.0 m/s, vy=0.0, wz=0.0 rad/s — faster straight)",
             cmd="vx=1.00 m/s · vy=0.00 · wz=0.00 rad/s", n_trials=5,
             isc=_ISC_OPTA, itrl=_ITRL_OPTA, muj=_MUJ_OPTA, mtrl=_MTRL_OPTA, beh=_BEH_OPTA),
        dict(folder="task_optionB_vx0.5_wz1.0",
             name="Option B Task  (vx=0.5 m/s, vy=0.0, wz=1.0 rad/s — forward + max turn)",
             cmd="vx=0.50 m/s · vy=0.00 · wz=1.00 rad/s", n_trials=5,
             isc=_ISC_OPTB, itrl=_ITRL_OPTB, muj=_MUJ_OPTB, mtrl=_MTRL_OPTB, beh=_BEH_OPTB),
        dict(folder="task_vx15", n_trials=3, isc=None, itrl=None,
             name="OOD Task  (vx=+1.5 m/s — faster forward, outside training range)",
             cmd="vx=+1.50 m/s · vy=0.00 · wz=0.00 rad/s",
             muj=_MUJ_VX15, mtrl=_MTRL_VX15, beh=_BEH_VX15),
        dict(folder="task_vxm15", n_trials=3, isc=None, itrl=None,
             name="OOD Task  (vx=−1.5 m/s — fast reverse, outside training range)",
             cmd="vx=−1.50 m/s · vy=0.00 · wz=0.00 rad/s",
             muj=_MUJ_VXM15, mtrl=_MTRL_VXM15, beh=_BEH_VXM15),
        dict(folder="task_wz15", n_trials=3, isc=None, itrl=None,
             name="OOD Task  (vx=+1.0, wz=+1.5 — sharp turn, outside training range)",
             cmd="vx=+1.00 m/s · vy=0.00 · wz=+1.50 rad/s",
             muj=_MUJ_WZ15, mtrl=_MTRL_WZ15, beh=_BEH_WZ15),
        dict(folder="task_vy10", n_trials=3, isc=None, itrl=None,
             name="OOD Task  (vy=+1.0 m/s — lateral motion, outside training range)",
             cmd="vx=+0.50 m/s · vy=+1.00 · wz=0.00 rad/s",
             muj=_MUJ_VY10, mtrl=_MTRL_VY10, beh=_BEH_VY10),
    ]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
# Script lives in logs/_scripts/ — figures dir is at logs/figures/ (one level up).
BASE_FIGURES = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures"
)


def make_out_dir(folder):
    path = os.path.join(BASE_FIGURES, folder)
    os.makedirs(path, exist_ok=True)
    return path


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓  {name}.pdf / .png")


def group_bars(ax, x, v1, e1, v2, e2, color, w=0.30,
               label1="1×DR Training", label2="2×DR (OOD)"):
    ax.bar(x - w/2, v1, width=w, color=color, alpha=A1,
           edgecolor="white", linewidth=0.5, label=label1)
    ax.errorbar(x - w/2, v1, yerr=max(0.0, e1), fmt="none",
                ecolor="black", elinewidth=1.0, capsize=3, capthick=1.0)
    ax.bar(x + w/2, v2, width=w, color=color, alpha=A2,
           hatch=H2, edgecolor="white", linewidth=0.5, label=label2)
    ax.errorbar(x + w/2, v2, yerr=max(0.0, e2), fmt="none",
                ecolor="black", elinewidth=1.0, capsize=3, capthick=1.0)


def legend_patches(data: dict | None = None):
    """Per-model legend. If ``data`` is given, only show models actually plotted."""
    import matplotlib.patches as mp
    layout = models_present(data) if data is not None else MODELS_LAYOUT_FULL
    patches = [mp.Patch(color=C[ckey], alpha=A1, label=lab)
               for (_, _, _, ckey, lab) in layout]
    patches.append(mp.Patch(facecolor="white", edgecolor="gray",
                            hatch=H2, label="2×DR (OOD) — doubled domain ranges"))
    return patches


def legend_patches_ep_lt(data: dict | None = None):
    """Legend for all-episode vs last-trial paired bar plots."""
    import matplotlib.patches as mp
    layout = models_present(data) if data is not None else MODELS_LAYOUT_FULL
    patches = [mp.Patch(color=C[ckey], alpha=A1, label=lab)
               for (_, _, _, ckey, lab) in layout]
    patches.extend([
        mp.Patch(facecolor="white", edgecolor="gray",
                 hatch=H2, label="2×DR (OOD) — doubled domain ranges"),
        mp.Patch(facecolor="gray", edgecolor="white", alpha=0.5,
                 label="All-Episode  (solid)"),
        mp.Patch(facecolor="gray", edgecolor="white", alpha=0.5, hatch=HL,
                 label="Last-Trial only  (backslash)"),
    ])
    return patches


def col(trl, i):
    return [t[i] for t in trl]


# ═════════════════════════════════════════════════════════════════════════════
# FIGURE FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def fig1_isaac_reward(out_dir, ISC, task_name, cmd):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        f"Reward / Step — IsaacSim Evaluation  [{cmd}]\n"
        f"N = 30 episodes · 1×DR = training distribution  |  2×DR (OOD) = doubled domain ranges",
        fontsize=10.5, fontweight="bold")

    layout = models_present(ISC)
    xs = list(range(len(layout)))
    lbl = [m[4] for m in layout]

    ax1.set_title("(A) All-Episode Reward / Step\n"
                  "[IsaacSim · All Trials · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        group_bars(ax1, x, ISC[m1]["rps"], ISC[m1]["rps_s"],
                          ISC[m2]["rps"], ISC[m2]["rps_s"], C[ckey])
    ax1.set_xticks(xs); ax1.set_xticklabels(lbl, fontsize=8)
    ax1.set_ylabel("Reward / Step  [mean ± std]")
    ax1.text(0.5, -0.19,
             "Cumulative reward over the entire episode, normalised by episode length.\n"
             "Includes all episodes — failed episodes penalise the average.",
             ha="center", transform=ax1.transAxes, fontsize=7.5, color="gray")

    ax2.set_title("(B) Last-Trial Reward / Step (Survivors Only)\n"
                  "[IsaacSim · Final Trial · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        group_bars(ax2, x, ISC[m1]["cond"], ISC[m1]["cond_s"],
                          ISC[m2]["cond"], ISC[m2]["cond_s"], C[ckey])
    ax2.set_xticks(xs); ax2.set_xticklabels(lbl, fontsize=8)
    ax2.set_ylabel("Reward / Step  [mean ± std, survivors only]")
    ax2.text(0.5, -0.19,
             "Reward in the final trial only — episodes that survived to the end.\n"
             "Shows true adapted performance; Baseline: no memory (single trial).",
             ha="center", transform=ax2.transAxes, fontsize=7.5, color="gray")

    ax1.set_ylim(bottom=min(0, ax1.get_ylim()[0])); ax2.set_ylim(bottom=0)
    fig.legend(handles=legend_patches(ISC), loc="lower center", ncol=len(layout) + 1,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, out_dir, "fig1_reward_comparison")


def fig2_mujoco_reward(out_dir, MUJ, task_name, cmd, n_trials=5):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        f"Reward / Step — MuJoCo Sim2Sim Evaluation  [{cmd}]\n"
        f"N = 30 episodes · {n_trials} trials × 15 s = {n_trials * 15} s total  |  "
        "TXL/TXL_R: KV-cache persists  |  Baseline: reset each trial",
        fontsize=10, fontweight="bold")

    layout = models_present(MUJ)
    xs = list(range(len(layout)))
    lbl = [m[4] for m in layout]
    S = n_trials * MUJOCO_TRIAL_STEPS; St = MUJOCO_TRIAL_STEPS

    ax1.set_title(f"(A) All-Episode Reward / Step\n"
                  f"[MuJoCo Sim2Sim · All {n_trials} Trials · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        group_bars(ax1, x, MUJ[m1]["cum"]/S, MUJ[m1]["cum_s"]/S,
                          MUJ[m2]["cum"]/S, MUJ[m2]["cum_s"]/S, C[ckey])
    ax1.set_xticks(xs); ax1.set_xticklabels(lbl, fontsize=8)
    ax1.set_ylabel("Reward / Step  [mean ± std]")
    ax1.text(0.5, -0.19,
             f"Sum of reward across all {n_trials} trials, normalised by episode length ({S} steps).\n"
             "Includes failed episodes — low survival pulls the mean down.",
             ha="center", transform=ax1.transAxes, fontsize=7.5, color="gray")

    ax2.set_title(f"(B) Last-Trial Reward / Step (Trial {n_trials} Only)\n"
                  f"[MuJoCo Sim2Sim · Trial {n_trials} · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        group_bars(ax2, x, MUJ[m1]["last_rew"]/St, MUJ[m1]["last_s"]/St,
                          MUJ[m2]["last_rew"]/St, MUJ[m2]["last_s"]/St, C[ckey])
    ax2.set_xticks(xs); ax2.set_xticklabels(lbl, fontsize=8)
    ax2.set_ylabel("Reward / Step  [mean ± std]")
    ax2.text(0.5, -0.19,
             f"Reward/step of Trial {n_trials} only — performance after {n_trials - 1} prior trials of in-context adaptation.\n"
             "Baseline fully resets; TXL variants carry KV cache from prior trials.",
             ha="center", transform=ax2.transAxes, fontsize=7.5, color="gray")

    ax1.set_ylim(bottom=0); ax2.set_ylim(bottom=0)
    fig.legend(handles=legend_patches(MUJ), loc="lower center", ncol=len(layout) + 1,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, out_dir, "fig2_mujoco_reward_survival")


def fig3_isaac_adaptation(out_dir, ISC, ITRL, task_name, cmd):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    fig.suptitle(
        f"In-Context Adaptation Curves — TXL variants  [IsaacSim · {cmd}]\n"
        f"First {ADAPT_MAX_TRIALS_DISPLAY} trials per model  |  "
        f"Marker size ∝ √n_attempted  |  Shaded = ±SE  |  "
        "Dash-dot = Baseline reference",
        fontsize=9.5, fontweight="bold")

    # Memory-using variants (skip baseline — it's the reference dash-dot line)
    mem_layout = [m for m in models_present(ITRL) if m[0] != "B"]
    # Style per model: (marker, linestyle)
    _STYLE = {"P": ("^", ":"), "T": ("o", "-"), "R": ("s", "--")}
    # Same scaling as fig3b for visual consistency.
    MS_MIN, MS_K = 3.0, 1.2

    def plot_panel(ax, series_keys, col_idx, baseline_val, ylabel, title,
                   ylim=None, threshold=None, baseline_label=None):
        xmax = 1
        for (mkey, m1, m2, ckey, lab) in mem_layout:
            sk = m1 if series_keys == "1x" else m2
            trls = ITRL.get(sk) or []
            if not trls:
                continue
            # Cap to ADAPT_MAX_TRIALS_DISPLAY so models with longer schedules
            # (TXL-Random) don't stretch the x-axis past readability.
            trls = [t for t in trls if t[0] <= ADAPT_MAX_TRIALS_DISPLAY]
            if not trls:
                continue
            ts = col(trls, 0); ys = col(trls, col_idx)
            xmax = max(xmax, ts[-1])
            mk, ls = _STYLE.get(mkey, ("o", "-"))

            # Extract n / std depending on which metric. ITRL tuple is
            # (k, surv%, rps, rps_std, n_attempted, n_completed).
            if len(trls[0]) >= 6:
                ns_att = col(trls, 4)
                ns_comp = col(trls, 5)
                if col_idx == 2:  # reward — conditional on survival → use n_completed
                    n_for_se = ns_comp
                    std = col(trls, 3)
                    se = [(s / (n ** 0.5)) if n > 0 else 0.0
                          for s, n in zip(std, n_for_se)]
                else:              # survival — binomial → use n_attempted
                    n_for_se = ns_att
                    se = []
                    for y, n in zip(ys, n_for_se):
                        if n > 0:
                            p = y / 100.0
                            se.append(100.0 * ((p * (1.0 - p) / n) ** 0.5))
                        else:
                            se.append(0.0)
                ax.fill_between(ts, [y - e for y, e in zip(ys, se)],
                                [y + e for y, e in zip(ys, se)],
                                color=C[ckey], alpha=0.15)
                ns_for_size = ns_att
            else:
                ns_for_size = [0] * len(trls)

            # Line then markers sized by √n.
            ax.plot(ts, ys, linestyle=ls, color=C[ckey], lw=1.8, label=lab)
            ms_list = [MS_MIN + MS_K * (n ** 0.5) if n > 0 else 6
                       for n in ns_for_size]
            for t_x, t_y, t_n, t_ms in zip(ts, ys, ns_for_size, ms_list):
                ax.plot(t_x, t_y, marker=mk, color=C[ckey],
                        ms=t_ms, mec="white", mew=0.5, linestyle="None")
                if t_n > 0:
                    ax.annotate(f"n={t_n}", xy=(t_x, t_y), xytext=(0, -10),
                                textcoords="offset points",
                                fontsize=6.5, color=C[ckey],
                                ha="center", va="top", alpha=0.75)

        ax.axhline(baseline_val, color=C["base"], ls="-.", lw=1.5, alpha=0.8,
                   label="Baseline (no memory)")
        # Annotate baseline value as text near the right edge to avoid legend clutter
        ax.annotate(f"Base = {baseline_val:.2f}", xy=(xmax + 0.4, baseline_val),
                    fontsize=7.5, color=C["base"], va="center", ha="right",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec=C["base"], lw=0.5, alpha=0.85))
        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.1, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel("Trial Number within Episode")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_xticks(range(1, xmax + 1))
        if ylim:
            ax.set_ylim(*ylim)
        # Per-panel legend disabled — a shared figure-level legend appears at the bottom.

    plot_panel(axes[0, 0], "1x", col_idx=2,
               baseline_val=ISC["B1"]["rps"],
               baseline_label=f"Baseline rps={ISC['B1']['rps']:.3f} (no memory)",
               ylabel="Reward / Step",
               title="Reward / Step per Trial\n[IsaacSim · 1×DR Training Distribution]")

    plot_panel(axes[0, 1], "2x", col_idx=2,
               baseline_val=ISC["B2"]["cond"],
               baseline_label=f"Baseline cond.={ISC['B2']['cond']:.3f} (survivors, no memory)",
               ylabel="Reward / Step",
               title="Reward / Step per Trial\n[IsaacSim · 2×DR OOD — Out-of-Distribution]")

    plot_panel(axes[1, 0], "1x", col_idx=1,
               baseline_val=ISC["B1"]["surv"],
               baseline_label=f"Baseline surv.={ISC['B1']['surv']:.0f}%",
               ylabel="Survival Rate (%)",
               title="Survival Rate per Trial\n[IsaacSim · 1×DR Training Distribution]",
               ylim=(0, 115), threshold=80)

    plot_panel(axes[1, 1], "2x", col_idx=1,
               baseline_val=ISC["B2"]["surv"],
               baseline_label=f"Baseline surv.={ISC['B2']['surv']:.1f}% (all-ep, no memory)",
               ylabel="Survival Rate (%)",
               title="Survival Rate per Trial\n[IsaacSim · 2×DR OOD — Out-of-Distribution]",
               ylim=(0, 115), threshold=80)

    # Shared figure-level legend at the bottom — avoids per-panel overlap.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    # Add threshold marker manually if any survival panel had it
    if (1, 0) in [(i, j) for i in range(2) for j in range(2)]:
        thr_h, thr_l = axes[1, 0].get_legend_handles_labels()
        for h, l in zip(thr_h, thr_l):
            if "Threshold" in l and l not in labels:
                handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=len(labels),
               bbox_to_anchor=(0.5, 0.03), frameon=True, fontsize=8.5)
    fig.text(0.5, 0.005,
             "2×DR baseline reference uses conditional (survivors only) for a fair comparison.",
             ha="center", fontsize=7.5, color="dimgray")
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    save(fig, out_dir, "fig3_txl_adaptation_curve")


def fig3b_mujoco_adaptation(out_dir, MUJ, MTRL, task_name, cmd, n_trials=5):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"In-Context Adaptation Curves — TXL variants  [MuJoCo Sim2Sim · {cmd}]\n"
        f"First {ADAPT_MAX_TRIALS_DISPLAY} trials per model  |  "
        f"Marker size ∝ √n_eps  |  Shaded = ±SE = ±std/√n  |  "
        f"Widening band at high k = shrinking sample, not adaptation failure",
        fontsize=9.5, fontweight="bold")

    mem_layout = [m for m in models_present(MTRL) if m[0] != "B"]
    _STYLE = {"P": ("^", ":"), "T": ("o", "-"), "R": ("s", "--")}

    # Marker size scaling.  n_eps starts at 30 (trial 1) and shrinks toward 1
    # as trial number grows under random scheduling.  ms = MS_MIN + k * √n
    # gives a visible difference between "lots of data" and "single episode".
    MS_MIN, MS_K = 3.0, 1.2

    def to_rps(trls):
        # Keep 5-tuple: (k, surv%, rps, rps_std, n_eps)
        return [(t[0], t[1], t[2]/MUJOCO_TRIAL_STEPS,
                 t[3]/MUJOCO_TRIAL_STEPS, t[4] if len(t) > 4 else 0)
                for t in trls]

    def plot_panel_muj(ax, series_keys, col_idx,
                       baseline_val, ylabel, title, ylim=None, threshold=None,
                       baseline_label=None):
        xmax = 1
        for (mkey, m1, m2, ckey, lab) in mem_layout:
            sk = m1 if series_keys == "1x" else m2
            raw = MTRL.get(sk) or []
            if not raw:
                continue
            # Cap to ADAPT_MAX_TRIALS_DISPLAY — see comment near constant.
            raw = [t for t in raw if t[0] <= ADAPT_MAX_TRIALS_DISPLAY]
            if not raw:
                continue
            trls = to_rps(raw) if col_idx == 2 else raw
            ts = col(trls, 0); ys = col(trls, col_idx)
            ns = col(trls, 4) if len(trls[0]) > 4 else [0] * len(trls)
            xmax = max(xmax, ts[-1])
            mk, ls = _STYLE.get(mkey, ("o", "-"))

            # ±SE band for reward panels (col_idx == 2).
            if col_idx == 2:
                std = col(trls, 3)
                se = [(s / (n ** 0.5)) if n > 0 else s for s, n in zip(std, ns)]
                lo = [max(0, y - e) for y, e in zip(ys, se)]
                hi = [y + e          for y, e in zip(ys, se)]
                ax.fill_between(ts, lo, hi, color=C[ckey], alpha=0.15)

            # Line first, then markers with size proportional to √n_eps.
            ax.plot(ts, ys, linestyle=ls, color=C[ckey],
                    lw=1.8, label=lab)
            ms_list = [MS_MIN + MS_K * (n ** 0.5) if n > 0 else 6
                       for n in ns]
            for t_x, t_y, t_n, t_ms in zip(ts, ys, ns, ms_list):
                ax.plot(t_x, t_y, marker=mk, color=C[ckey],
                        ms=t_ms, mec="white", mew=0.5, linestyle="None")
                # Annotate n_eps below the marker so technical viewers see exact n.
                if t_n > 0:
                    ax.annotate(f"n={t_n}", xy=(t_x, t_y), xytext=(0, -10),
                                textcoords="offset points",
                                fontsize=6.5, color=C[ckey],
                                ha="center", va="top", alpha=0.75)

        ax.axhline(baseline_val, color=C["base"], ls="-.", lw=1.5, alpha=0.8,
                   label=f"Baseline T{n_trials} (no memory)")
        # Annotate baseline value as in-axes text to keep per-panel context without legend clutter
        bv_text = f"Base T{n_trials} = {baseline_val:.2f}" if col_idx == 2 else \
                  f"Base T{n_trials} = {baseline_val:.0f}%"
        ax.annotate(bv_text, xy=(xmax + 0.4, baseline_val),
                    fontsize=7.5, color=C["base"], va="center", ha="right",
                    bbox=dict(boxstyle="round,pad=0.15", fc="white",
                              ec=C["base"], lw=0.5, alpha=0.85))
        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.1, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel(f"Trial Number within Episode  (T1 = first, T{n_trials} = last)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_xticks(range(1, xmax + 1))
        if ylim:
            ax.set_ylim(*ylim)
        # Per-panel legend disabled — shared figure-level legend appears at the bottom.

    base_tn_1x = MUJ["B1"]["last_rew"] / MUJOCO_TRIAL_STEPS
    base_tn_2x = MUJ["B2"]["last_rew"] / MUJOCO_TRIAL_STEPS

    plot_panel_muj(axes[0, 0], "1x", col_idx=2,
                   baseline_val=base_tn_1x,
                   baseline_label=f"Baseline T{n_trials} rps={base_tn_1x:.3f} (no memory)",
                   ylabel="Reward / Step  (trial reward / 750 steps)",
                   title="Reward / Step per Trial\n[MuJoCo Sim2Sim · 1×DR Training Distribution]")

    plot_panel_muj(axes[0, 1], "2x", col_idx=2,
                   baseline_val=base_tn_2x,
                   baseline_label=f"Baseline T{n_trials} rps={base_tn_2x:.3f} (no memory)",
                   ylabel="Reward / Step  (trial reward / 750 steps)",
                   title="Reward / Step per Trial\n[MuJoCo Sim2Sim · 2×DR OOD — Out-of-Distribution]",
                   ylim=(0, 3.5))

    plot_panel_muj(axes[1, 0], "1x", col_idx=1,
                   baseline_val=MUJ["B1"]["last_surv"],
                   baseline_label=f"Baseline T{n_trials} surv.={MUJ['B1']['last_surv']:.0f}%",
                   ylabel="Cumulative Survival (%, relative to n=30)",
                   title="Cumulative Survival per Trial  (same metric as Fig 5)\n"
                         "[MuJoCo Sim2Sim · 1×DR Training Distribution]",
                   ylim=(0, 115), threshold=80)

    plot_panel_muj(axes[1, 1], "2x", col_idx=1,
                   baseline_val=MUJ["B2"]["last_surv"],
                   baseline_label=f"Baseline T{n_trials} surv.={MUJ['B2']['last_surv']:.1f}%",
                   ylabel="Cumulative Survival (%, relative to n=30)",
                   title="Cumulative Survival per Trial  (same metric as Fig 5)\n"
                         "[MuJoCo Sim2Sim · 2×DR OOD — Out-of-Distribution]",
                   ylim=(0, 115), threshold=80)

    # Shared figure-level legend below all panels — avoids per-panel overlap with data.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    thr_h, thr_l = axes[1, 0].get_legend_handles_labels()
    for h, l in zip(thr_h, thr_l):
        if "Threshold" in l and l not in labels:
            handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
               bbox_to_anchor=(0.5, 0.04), frameon=True, fontsize=8.5)
    fig.text(0.5, 0.005,
             f"All 30 episodes run all {n_trials} trials — pose reset between trials, KV cache persists.  "
             f"T{n_trials} survival equals the Fig 5 Last-Trial bar exactly.",
             ha="center", fontsize=7.5, color="darkblue")
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save(fig, out_dir, "fig3b_mujoco_adaptation_curve")


def fig3c_conditional_adaptation(out_dir, MUJ, MTRL_RAW, task_name, cmd,
                                 k_min=ADAPT_MAX_TRIALS_DISPLAY):
    """Conditional adaptation curve — fixed-N analysis.

    Keep only episodes whose random schedule sampled num_trials >= k_min,
    then plot their per-trial mean/SE across the first k_min trials.  Every
    trial slot is averaged over the SAME N episodes, so selection bias
    across trials is eliminated — any rise/fall in the curve is real
    within-episode adaptation, not a survivor effect.
    """
    import numpy as np

    if not MTRL_RAW:
        return  # nothing to plot

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Conditional Adaptation Curves — eps with num_trials ≥ {k_min}  "
        f"[MuJoCo Sim2Sim · {cmd}]\n"
        f"Same N episodes contribute to every trial — no selection bias.  "
        f"Movement here is real in-context adaptation.",
        fontsize=9.5, fontweight="bold")

    mem_layout = [m for m in models_present(MTRL_RAW) if m[0] != "B"]
    _STYLE = {"P": ("^", ":"), "T": ("o", "-"), "R": ("s", "--")}

    def panel(ax, dr_suffix, metric, ylabel, title, ylim=None, threshold=None):
        # metric: "reward" → trial_rewards mean per trial
        #         "survival" → trial_survived mean per trial (×100)
        xmax = k_min
        for (mkey, m1, m2, ckey, lab) in mem_layout:
            sk = m1 if dr_suffix == "1x" else m2
            raw = MTRL_RAW.get(sk)
            if not raw:
                continue
            tr_rew = raw["trial_rewards"]
            tr_surv = raw["trial_survived"]
            # Filter: episodes with at least k_min trials.
            keep_idx = [i for i, ep in enumerate(tr_rew) if len(ep) >= k_min]
            n_fixed = len(keep_idx)
            if n_fixed == 0:
                continue
            xs = list(range(1, k_min + 1))
            if metric == "reward":
                # rps (reward / trial_steps) for comparability with fig3b
                ys, se = [], []
                for k in range(k_min):
                    vals = np.array([tr_rew[i][k] for i in keep_idx]) / MUJOCO_TRIAL_STEPS
                    ys.append(float(vals.mean()))
                    se.append(float(vals.std() / np.sqrt(n_fixed)))
            else:  # survival
                ys, se = [], []
                for k in range(k_min):
                    vals = np.array([1.0 if tr_surv[i][k] else 0.0 for i in keep_idx])
                    ys.append(float(vals.mean()) * 100.0)
                    se.append(float(vals.std() * 100.0 / np.sqrt(n_fixed)))
            mk, ls = _STYLE.get(mkey, ("o", "-"))
            ax.fill_between(xs, [y - e for y, e in zip(ys, se)],
                            [y + e for y, e in zip(ys, se)],
                            color=C[ckey], alpha=0.15)
            ax.plot(xs, ys, linestyle=ls, color=C[ckey], lw=1.8,
                    label=f"{lab}  (n={n_fixed})")
            ax.plot(xs, ys, marker=mk, color=C[ckey],
                    ms=7, mec="white", mew=0.5, linestyle="None")

        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.1, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel(f"Trial Number (T1 … T{k_min})  ·  fixed-N within each curve")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_xticks(range(1, xmax + 1))
        if ylim:
            ax.set_ylim(*ylim)

    panel(axes[0, 0], "1x", "reward",
          "Reward / Step",
          "Reward / Step per Trial\n[MuJoCo · 1×DR Training Distribution]")
    panel(axes[0, 1], "2x", "reward",
          "Reward / Step",
          "Reward / Step per Trial\n[MuJoCo · 2×DR OOD]")
    panel(axes[1, 0], "1x", "survival",
          "Survival Rate (%)",
          "Survival per Trial\n[MuJoCo · 1×DR Training Distribution]",
          ylim=(0, 115), threshold=80)
    panel(axes[1, 1], "2x", "survival",
          "Survival Rate (%)",
          "Survival per Trial\n[MuJoCo · 2×DR OOD]",
          ylim=(0, 115), threshold=80)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    thr_h, thr_l = axes[1, 0].get_legend_handles_labels()
    for h, l in zip(thr_h, thr_l):
        if "Threshold" in l and l not in labels:
            handles.append(h); labels.append(l)
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
               bbox_to_anchor=(0.5, 0.04), frameon=True, fontsize=8.5)
    fig.text(0.5, 0.005,
             f"Filter: only episodes whose random schedule sampled num_trials ≥ {k_min}.  "
             f"Trade-off: fixed-N at every trial (no selection bias) at the cost of smaller "
             f"sample (n in legend).",
             ha="center", fontsize=7.5, color="darkblue")
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save(fig, out_dir, "fig3c_conditional_adaptation")


def fig3d_per_episode_length(out_dir, MTRL_RAW, task_name, cmd,
                             k_max=ADAPT_MAX_TRIALS_DISPLAY,
                             model_key_letter="T"):
    """Decompose adaptation by episode length (num_trials bucket).

    Each line is a different num_trials value (e.g. "k=3, n=5"); within a line
    all data points are averaged over the SAME N episodes, so any rise/fall
    is real adaptation for episodes of that length. Different lines compare
    "did short episodes also adapt?" vs "is adaptation only visible in long
    episodes?".

    Defaults to TXL-P12 (key "T"); pass model_key_letter="P" / "R" for the
    other variants.  Plots one figure per model.
    """
    import numpy as np
    import matplotlib.cm as cm

    if not MTRL_RAW:
        return
    keys = [f"{model_key_letter}1", f"{model_key_letter}2"]
    if not any(k in MTRL_RAW for k in keys):
        return
    model_name = {"P": "TXL-P1", "T": "TXL-P12", "R": "TXL-Random"}.get(
        model_key_letter, model_key_letter)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"Per-Episode-Length Adaptation — {model_name}  [MuJoCo Sim2Sim · {cmd}]\n"
        f"One line per num_trials bucket k.  Within-line N is fixed across k → "
        f"no selection bias.  Color = bucket k (light short, dark long).",
        fontsize=9.5, fontweight="bold")

    def panel(ax, dr_suffix, metric, ylabel, title, ylim=None, threshold=None):
        sk = f"{model_key_letter}{1 if dr_suffix == '1x' else 2}"
        raw = MTRL_RAW.get(sk)
        if not raw:
            ax.text(0.5, 0.5, f"no data for {sk}",
                    ha="center", va="center", transform=ax.transAxes)
            return
        tr_rew = raw["trial_rewards"]
        tr_surv = raw["trial_survived"]
        # Bucket by num_trials.
        buckets: dict[int, list[int]] = {}
        for i, ep in enumerate(tr_rew):
            buckets.setdefault(len(ep), []).append(i)
        # Sort by k; color by position along the rainbow.
        sorted_ks = sorted(k for k in buckets if k <= k_max)
        if not sorted_ks:
            return
        cmap = cm.get_cmap("viridis")
        for j, k in enumerate(sorted_ks):
            idxs = buckets[k]
            n = len(idxs)
            xs = list(range(1, k + 1))
            if metric == "reward":
                ys, se = [], []
                for t in range(k):
                    vals = np.array([tr_rew[i][t] for i in idxs]) / MUJOCO_TRIAL_STEPS
                    ys.append(float(vals.mean()))
                    se.append(float(vals.std() / np.sqrt(n)) if n > 1 else 0.0)
            else:
                ys, se = [], []
                for t in range(k):
                    vals = np.array([1.0 if tr_surv[i][t] else 0.0 for i in idxs])
                    ys.append(float(vals.mean()) * 100.0)
                    se.append(float(vals.std() * 100.0 / np.sqrt(n)) if n > 1 else 0.0)
            color = cmap(j / max(len(sorted_ks) - 1, 1))
            label = f"k={k}  (n={n})"
            # ±SE band only if n>=3 to avoid drawing visually-misleading bands at n=1-2.
            if n >= 3:
                ax.fill_between(xs, [y - e for y, e in zip(ys, se)],
                                [y + e for y, e in zip(ys, se)],
                                color=color, alpha=0.12)
            ax.plot(xs, ys, marker="o", color=color, lw=1.8, ms=5,
                    mec="white", mew=0.4, label=label)

        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.0, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel(f"Trial Number within Episode (T1 … T{k_max})")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, k_max + 0.5)
        ax.set_xticks(range(1, k_max + 1))
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(loc="best", fontsize=7.5, ncol=2, framealpha=0.9)

    panel(axes[0, 0], "1x", "reward",
          "Reward / Step",
          f"Reward / Step per Trial  ·  {model_name}\n[MuJoCo · 1×DR Training Distribution]")
    panel(axes[0, 1], "2x", "reward",
          "Reward / Step",
          f"Reward / Step per Trial  ·  {model_name}\n[MuJoCo · 2×DR OOD]")
    panel(axes[1, 0], "1x", "survival",
          "Survival Rate (%)",
          f"Survival per Trial  ·  {model_name}\n[MuJoCo · 1×DR Training Distribution]",
          ylim=(0, 115), threshold=80)
    panel(axes[1, 1], "2x", "survival",
          "Survival Rate (%)",
          f"Survival per Trial  ·  {model_name}\n[MuJoCo · 2×DR OOD]",
          ylim=(0, 115), threshold=80)

    fig.text(0.5, 0.005,
             f"Each line = episodes that randomly drew num_trials = k.  "
             f"Same N (in legend) at every trial of that line → within-line slope is real adaptation.  "
             f"SE band shown for n ≥ 3.",
             ha="center", fontsize=7.5, color="darkblue")
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, out_dir, f"fig3d_per_episode_length_{model_key_letter.lower()}")


def fig4_derived_metrics(out_dir, ISC, MUJ, task_name, cmd):
    S = MUJOCO_FULL_STEPS; St = MUJOCO_TRIAL_STEPS

    def safe(n, d): return n / d * 100 if d != 0 else 0.0

    # Per-model reference (always relative to the SAME model's 1×DR baseline)
    layout = models_present(MUJ)   # has both isc/muj keys; MUJ keys mirror ISC

    def ref_rps(mkey):
        # baseline uses ISC["B1"]["rps"]; TXL variants use last-trial cond. ISC[key1]["cond"]
        if mkey == "B":
            return ISC["B1"]["rps"]
        return ISC[f"{mkey}1"]["cond"]

    # ── all-episode ──────────────────────────────────────────────────────────
    gpi_ep   = {lab: safe(MUJ[m1]["cum"]/S, ref_rps(mkey))      for (mkey,m1,m2,_,lab) in layout}
    ood_all  = {lab: safe(ISC[m2]["rps"], ISC[m1]["rps"])       for (mkey,m1,m2,_,lab) in layout}
    ood_cond = {lab: safe(ISC[m2]["cond"], ref_rps(mkey))       for (mkey,m1,m2,_,lab) in layout}
    comb_ep  = {lab: safe(MUJ[m2]["cum"]/S, ref_rps(mkey))      for (mkey,m1,m2,_,lab) in layout}

    # ── last-trial ──────────────────────────────────────────────────────────
    gpi_lt   = {lab: safe(MUJ[m1]["last_rew"]/St, ref_rps(mkey))  for (mkey,m1,m2,_,lab) in layout}
    comb_lt  = {lab: safe(MUJ[m2]["last_rew"]/St, ref_rps(mkey))  for (mkey,m1,m2,_,lab) in layout}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Derived Transfer Metrics  [{cmd}]\n"
        "Solid bar = All-Episode  |  Backslash (\\\\) bar = Last-Trial only  "
        "|  2×DR = OOD condition",
        fontsize=9.5, fontweight="bold")

    xs = list(range(len(layout)))
    lbl = [m[4] for m in layout]
    cols = [C[m[3]] for m in layout]
    w = 0.32 if len(layout) <= 3 else 0.22

    def paired_bars(ax, vals_ep, vals_lt, title, threshold, ylabel):
        """Side-by-side: all-episode (solid) vs last-trial (backslash hatch)."""
        all_vals = list(vals_ep.values()) + list(vals_lt.values())
        for i, (ve, vl, c) in enumerate(zip(vals_ep.values(), vals_lt.values(), cols)):
            ax.bar(i - w/2, ve, width=w, color=c, alpha=A1, edgecolor="white",
                   label="All-Episode" if i == 0 else None)
            ax.bar(i + w/2, vl, width=w, color=c, alpha=A1, hatch=HL, edgecolor="white",
                   label="Last-Trial" if i == 0 else None)
            ax.text(i - w/2, max(0, ve) + 1.5, f"{ve:.0f}%", ha="center", fontsize=7, color="dimgray")
            ax.text(i + w/2, max(0, vl) + 1.5, f"{vl:.0f}%", ha="center", fontsize=7, color=c)
        ax.axhline(threshold, color="crimson", ls="--", lw=1.3, alpha=0.85)
        ax.text(len(layout) - 0.45, threshold + 1.5, f"≥{threshold}%",
                fontsize=8, color="crimson", ha="right")
        ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9.5)
        lo = min(min(all_vals) - 5, -5)
        ax.set_ylim(lo, 125)
        ax.legend(fontsize=8, loc="upper left")

    def ep_vs_adapted(ax, vals_ep, vals_cond, title, threshold, ylabel):
        """Isaac OOD gap: all-episode (light) vs adapted/survivors (dark)."""
        for i, (va, vc, c) in enumerate(zip(vals_ep.values(), vals_cond.values(), cols)):
            ax.bar(i - w/2, va, width=w, color=c, alpha=0.45, edgecolor="white",
                   label="All-Episode" if i == 0 else None)
            ax.bar(i + w/2, vc, width=w, color=c, alpha=0.90, edgecolor="white",
                   label="Adapted / Survivors" if i == 0 else None)
            ax.text(i - w/2, max(0, va) + 1.5, f"{va:.0f}%", ha="center", fontsize=7, color="dimgray")
            ax.text(i + w/2, max(0, vc) + 1.5, f"{vc:.0f}%", ha="center", fontsize=7, color=c)
        ax.axhline(threshold, color="crimson", ls="--", lw=1.3, alpha=0.85)
        ax.text(len(layout) - 0.45, threshold + 1.5, f"≥{threshold}%",
                fontsize=8, color="crimson", ha="right")
        ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
        ax.set_ylabel(ylabel); ax.set_title(title, fontsize=9.5)
        all_v = list(vals_ep.values()) + list(vals_cond.values())
        ax.set_ylim(min(min(all_v) - 5, -5), 125)
        ax.legend(fontsize=8, loc="upper left")

    paired_bars(axes[0], gpi_ep, gpi_lt,
                "(A) Sim-to-Sim Retention G(π)\n"
                "= MuJoCo / IsaacSim 1×DR × 100%\n"
                "[IsaacSim→MuJoCo · 1×DR Training · Target ≥60%]",
                60, "G(π) (%)")

    ep_vs_adapted(axes[1], ood_all, ood_cond,
                  "(B) OOD Robustness Gap  [IsaacSim only]\n"
                  "= IsaacSim 2×DR / IsaacSim 1×DR × 100%\n"
                  "[Light = all-ep · Dark = adapted (survivors only) · Target ≥70%]",
                  70, "OOD Gap (%)")

    paired_bars(axes[2], comb_ep, comb_lt,
                "(C) Combined Transfer + OOD Gap\n"
                "= MuJoCo 2×DR / IsaacSim 1×DR × 100%\n"
                "[IsaacSim→MuJoCo · 2×DR OOD · Target ≥40%]",
                40, "Combined Gap (%)")

    fig.tight_layout()
    save(fig, out_dir, "fig4_derived_metrics")


def fig5_task_success(out_dir, ISC, MUJ, task_name, cmd, n_trials=5):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        f"Task Success Criteria  [{cmd}]  (N = 30 episodes per condition)\n"
        f"MuJoCo survival = Last-Trial (T{n_trials}) only — fully adapted performance  "
        "|  Solid = 1×DR  |  Hatched (//) = 2×DR OOD",
        fontsize=10, fontweight="bold")

    layout = models_present(MUJ)
    xs = list(range(len(layout)))
    lbl = [m[4] for m in layout]
    w = 0.32 if len(layout) <= 3 else 0.22
    n_right = len(layout) - 0.45

    # ── Panel A: Isaac episode survival ──────────────────────────────────────
    ax = axes[0]
    ax.set_title("(A) Episode Survival\n[IsaacSim · 1×DR vs 2×DR · ≥80%]", fontsize=9.5)
    if ISC is not None:
        for x, (_, m1, m2, ckey, _) in zip(xs, layout):
            ax.bar(x - w/2, ISC[m1]["surv"], width=w, color=C[ckey], alpha=A1, edgecolor="white")
            ax.bar(x + w/2, ISC[m2]["surv"], width=w, color=C[ckey], alpha=A2, hatch=H2, edgecolor="white")
        ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85)
        ax.text(n_right, 82, "80%", fontsize=8, color="crimson", ha="right")
    else:
        ax.text(0.5, 0.5, "N/A — No IsaacSim data\n(MuJoCo-only task)",
                ha="center", va="center", transform=ax.transAxes, fontsize=11, color="gray",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel("Survival Rate (%)"); ax.set_ylim(0, 115)

    # ── Panel B: MuJoCo last-trial survival ─────────────────────────────────
    ax = axes[1]
    ax.set_title(f"(B) Last-Trial Survival  (T{n_trials} Only)\n[MuJoCo · 1×DR vs 2×DR · ≥80%]", fontsize=9.5)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        ax.bar(x - w/2, MUJ[m1]["last_surv"], width=w, color=C[ckey], alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["last_surv"], width=w, color=C[ckey], alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(n_right, 82, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel(f"T{n_trials} Survival (%)"); ax.set_ylim(0, 115)
    ax.text(0.5, -0.16,
            f"TXL variants at T{n_trials} = max KV context (most adapted).  Baseline T{n_trials} = same as any trial (no memory).",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel C: MuJoCo velocity RMSE ────────────────────────────────────────
    ax = axes[2]
    ax.set_title("(C) Velocity Tracking RMSE\n[MuJoCo · 1×DR vs 2×DR · Target <0.30 m/s]", fontsize=9.5)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        ax.bar(x - w/2, MUJ[m1]["vel_rmse"], width=w, color=C[ckey], alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["vel_rmse"], width=w, color=C[ckey], alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(0.30, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(n_right, 0.305, "0.30 m/s", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel("Velocity Tracking RMSE (m/s)")
    ax.text(0.5, -0.16,
            "RMSE computed over entire episode.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    fig.legend(handles=legend_patches(MUJ), loc="lower center", ncol=len(layout) + 1,
               bbox_to_anchor=(0.5, -0.03), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, out_dir, "fig5_task_success")


def fig6_behavior(out_dir, BEH, task_name, cmd):
    ncols = 4; nrows = 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 7))
    fig.suptitle(
        f"Locomotion Behavior Metrics  [MuJoCo Sim2Sim · {cmd} · N = 30 episodes]\n"
        "Solid = 1×DR · Hatched = 2×DR (OOD) · Gold border = best  "
        "·  Note: episode-level averages — last-trial breakdown unavailable for behavior metrics",
        fontsize=10.5, fontweight="bold")

    # Detect which models have data in this BEH dict (use the first metric).
    first_metric = next(iter(BEH.values()))
    layout = [m for m in MODELS_LAYOUT_FULL if m[1] in first_metric]
    keys_order: list[str] = []
    xlbls: list[str] = []
    bcolors: list[str] = []
    balphas: list[float] = []
    bhatches: list[str] = []
    for (mkey, m1, m2, ckey, lab) in layout:
        short = lab.replace("TXL_Random", "TXL_R").replace("TXL P", "TXL_P")
        keys_order += [m1, m2]
        xlbls += [f"{short}\n1×DR", f"{short}\n2×DR"]
        bcolors += [C[ckey], C[ckey]]
        balphas += [A1, A2]
        bhatches += ["", H2]

    n_cells = len(keys_order)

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
            ax.errorbar(i, v, yerr=max(0.0, min(s, v * 0.9 + 1e-9)), fmt="none",
                        ecolor="black", elinewidth=0.85, capsize=2.5, capthick=0.85)

        best_idx = int(np.argmax(vals)) if up else int(np.argmin(vals))
        rects[best_idx].set_edgecolor("goldenrod")
        rects[best_idx].set_linewidth(2.5)

        ax.set_xticks(range(n_cells)); ax.set_xticklabels(xlbls, fontsize=6.5)
        ax.set_title(metric, fontsize=8)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4g"))
        for k in range(2, n_cells, 2):   # separator between models
            ax.axvline(k - 0.5, color="gray", ls=":", lw=0.7, alpha=0.5)

    import matplotlib.patches as mp
    handles = legend_patches(first_metric) + [
        mp.Patch(facecolor="white", edgecolor="goldenrod",
                 linewidth=2.5, label="Best value per metric (gold border)")
    ]
    fig.legend(handles=handles, loc="lower center", ncol=len(layout) + 2,
               bbox_to_anchor=(0.5, -0.03), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    save(fig, out_dir, "fig6_behavior_metrics")


def fig7_summary_table(out_dir, ISC, MUJ, task_name, cmd, n_trials=5):
    St = MUJOCO_TRIAL_STEPS
    layout = models_present(MUJ)

    if ISC is None:
        # MuJoCo-only simplified table — one row per model in the data.
        rows = []
        for (_, m1, m2, _, lab) in layout:
            rows.append([
                lab,
                MUJ[m1]["last_surv"], MUJ[m2]["last_surv"],
                MUJ[m1]["last_rew"]/St, MUJ[m2]["last_rew"]/St,
                MUJ[m1]["vel_rmse"], MUJ[m2]["vel_rmse"],
            ])
        cols = [
            "Model",
            f"MuJoCo\nT{n_trials} Surv 1×", f"MuJoCo\nT{n_trials} Surv 2×",
            f"MuJoCo\nT{n_trials} RPS 1×", f"MuJoCo\nT{n_trials} RPS 2×",
            "Vel RMSE\n1×DR", "Vel RMSE\n2×DR",
        ]
        surv_cols = {1, 2}
        thresholds = {1: 80, 2: 80}
        cell_text = []; cell_colors = []
        for row in rows:
            cells = [row[0]] + [
                f"{v:.1f}%" if i in surv_cols else f"{v:.3f}"
                for i, v in enumerate(row[1:], 1)
            ]
            cell_text.append(cells)
            row_colors = ["white"] * len(cells)
            for ci, thr in thresholds.items():
                row_colors[ci] = "#c8e6c9" if row[ci] >= thr else "#ffcdd2"
            cell_colors.append(row_colors)
        fig, ax = plt.subplots(figsize=(13, 3))
        fig.suptitle(
            f"Results Summary — Last-Trial (T{n_trials}) MuJoCo Metrics  [{cmd}]\n"
            "No IsaacSim data for this task  ·  Green = ≥80% survival threshold  ·  Red = fails",
            fontsize=11, fontweight="bold")
        ax.axis("off")
        tbl = ax.table(cellText=cell_text, colLabels=cols,
                       cellLoc="center", loc="center", cellColours=cell_colors)
        tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 2.2)
        for j in range(len(cols)):
            tbl[0, j].set_facecolor("#c8e6c9")
            tbl[0, j].set_text_props(fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.88])
        save(fig, out_dir, "fig7_ood_gap_heatmap")
        return

    def sp(n, d): return n / d * 100 if d != 0 else 0.0

    def per_model_ref(mkey):
        return ISC["B1"]["rps"] if mkey == "B" else ISC[f"{mkey}1"]["cond"]

    # ── Last-Trial metrics only — one row per model present ──────────────────
    rows = []
    for (mkey, m1, m2, _, lab) in layout:
        ref = per_model_ref(mkey)
        rows.append([
            lab,
            ISC[m1]["surv"],            ISC[m2]["surv"],
            MUJ[m1]["last_surv"],       MUJ[m2]["last_surv"],
            ISC[m1]["rps"],             ISC[m2]["rps"],
            ISC[m2]["cond"],
            MUJ[m1]["last_rew"]/St,     MUJ[m2]["last_rew"]/St,
            sp(MUJ[m1]["last_rew"]/St, ref),
            sp(ISC[m2]["rps"],  ISC[m1]["rps"]),
            sp(ISC[m2]["cond"], ref),
            sp(MUJ[m2]["last_rew"]/St, ref),
        ])
    cols = [
        "Model",
        "Isaac\nSurv 1×", "Isaac\nSurv 2×",
        f"MuJoCo\nT{n_trials} Surv 1×", f"MuJoCo\nT{n_trials} Surv 2×",
        "Isaac\nRPS 1×", "Isaac\nRPS 2×\n(all-ep)", "Isaac\nRPS 2×\n(adapted)",
        f"MuJoCo\nT{n_trials} RPS 1×", f"MuJoCo\nT{n_trials} RPS 2×",
        f"G(π) T{n_trials}\n[≥60%]", "OOD all-ep\n[≥70%]",
        "OOD adapt.\n[≥70%]", f"Comb. T{n_trials}\n[≥40%]",
    ]
    surv_cols = {1, 2, 3, 4}
    pct_cols  = set(range(10, 14))
    thresholds = {10: 60, 11: 70, 12: 70, 13: 40}

    cell_text = []; cell_colors = []
    for row in rows:
        cells = [row[0]] + [
            f"{v:.1f}%" if (i in surv_cols or i in pct_cols) else f"{v:.3f}"
            for i, v in enumerate(row[1:], 1)
        ]
        cell_text.append(cells)
        row_colors = ["white"] * len(cells)
        for ci, thr in thresholds.items():
            row_colors[ci] = "#c8e6c9" if row[ci] >= thr else "#ffcdd2"
        cell_colors.append(row_colors)

    fig, ax = plt.subplots(figsize=(20, 3))
    fig.suptitle(
        f"Results Summary — Last-Trial (T{n_trials}) Metrics  [{cmd}]\n"
        f"MuJoCo survival & RPS = Trial-{n_trials} only (max in-context adaptation)  "
        "·  Green = passes threshold  ·  Red = fails",
        fontsize=11, fontweight="bold")
    ax.axis("off")
    tbl = ax.table(cellText=cell_text, colLabels=cols,
                   cellLoc="center", loc="center", cellColours=cell_colors)
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 2.2)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#c8e6c9")
        tbl[0, j].set_text_props(fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.88])
    save(fig, out_dir, "fig7_ood_gap_heatmap")


def fig8_three_model_summary(out_dir, ISC, MUJ, task_name, cmd, n_trials=5):
    St = MUJOCO_TRIAL_STEPS
    layout = models_present(MUJ)
    n_models = len(layout)
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(
        f"{n_models}-Model Summary — IsaacSim & MuJoCo  [{cmd}]  (N = 30 episodes)\n"
        f"MuJoCo panels C & D = Last-Trial (T{n_trials}) only  "
        "|  Solid = 1×DR  |  Hatched (//) = 2×DR OOD  "
        "|  Baseline = stateless MLP  |  TXL variants = Transformer-XL with KV-cache",
        fontsize=10, fontweight="bold")

    xs = list(range(n_models))
    lbl = [m[4] for m in layout]
    w = 0.32 if n_models <= 3 else 0.22

    # ── Panel A: Isaac all-episode RPS ───────────────────────────────────────
    ax = axes[0]
    ax.set_title("(A) All-Episode RPS\n[IsaacSim · All Trials · N=30]", fontsize=10)
    if ISC is not None:
        for x, (_, m1, m2, ckey, _) in zip(xs, layout):
            group_bars(ax, x, ISC[m1]["rps"], ISC[m1]["rps_s"],
                              ISC[m2]["rps"], ISC[m2]["rps_s"], C[ckey])
        ax.set_ylabel("Reward / Step  [mean ± std]")
    else:
        ax.text(0.5, 0.5, "N/A\nNo IsaacSim data",
                ha="center", va="center", transform=ax.transAxes, fontsize=12, color="gray",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.text(0.5, -0.17, "Whole-episode RPS — failed episodes penalise the mean.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel B: Isaac last-trial (survivors only) ───────────────────────────
    ax = axes[1]
    ax.set_title("(B) Last-Trial RPS (Survivors Only)\n"
                 "[IsaacSim · Final Trial · Survivors Only]", fontsize=10)
    if ISC is not None:
        for x, (_, m1, m2, ckey, _) in zip(xs, layout):
            group_bars(ax, x, ISC[m1]["cond"], ISC[m1]["cond_s"],
                              ISC[m2]["cond"], ISC[m2]["cond_s"], C[ckey])
        ax.set_ylabel("Reward / Step  [survivors only]")
    else:
        ax.text(0.5, 0.5, "N/A\nNo IsaacSim data",
                ha="center", va="center", transform=ax.transAxes, fontsize=12, color="gray",
                bbox=dict(boxstyle="round", facecolor="lightyellow", alpha=0.8))
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.text(0.5, -0.17, "Conditional on survival: adapted performance at the final trial.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel C: MuJoCo last-trial survival ──────────────────────────────────
    ax = axes[2]
    ax.set_title(f"(C) Last-Trial Survival  (T{n_trials} Only)\n[MuJoCo · 1×DR vs 2×DR · ≥80%]", fontsize=10)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        ax.bar(x - w/2, MUJ[m1]["last_surv"], width=w, color=C[ckey], alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["last_surv"], width=w, color=C[ckey], alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(n_models - 0.45, 81.5, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel(f"T{n_trials} Survival (%)"); ax.set_ylim(0, 115)
    ax.text(0.5, -0.17,
            f"T{n_trials} = single last trial (most adapted for TXL variants, same as any trial for Baseline).",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel D: MuJoCo last-trial RPS ───────────────────────────────────────
    ax = axes[3]
    ax.set_title(f"(D) Last-Trial RPS  (T{n_trials} Only)\n[MuJoCo · 1×DR vs 2×DR]", fontsize=10)
    for x, (_, m1, m2, ckey, _) in zip(xs, layout):
        v1 = MUJ[m1]["last_rew"] / St; s1 = MUJ[m1]["last_s"] / St
        v2 = MUJ[m2]["last_rew"] / St; s2 = MUJ[m2]["last_s"] / St
        ax.bar(x - w/2, v1, width=w, color=C[ckey], alpha=A1, edgecolor="white")
        ax.errorbar(x - w/2, v1, yerr=max(0, s1), fmt="none",
                    ecolor="black", elinewidth=0.8, capsize=2)
        ax.bar(x + w/2, v2, width=w, color=C[ckey], alpha=A2, hatch=H2, edgecolor="white")
        ax.errorbar(x + w/2, v2, yerr=max(0, s2), fmt="none",
                    ecolor="black", elinewidth=0.8, capsize=2)
    ax.set_xticks(xs); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel("Reward / Step  [mean ± std]"); ax.set_ylim(bottom=0)
    ax.text(0.5, -0.17,
            f"Trial-{n_trials} reward / 750 steps — reflects fully adapted performance.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    fig.legend(handles=legend_patches(MUJ), loc="lower center", ncol=n_models + 1,
               bbox_to_anchor=(0.5, -0.03), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save(fig, out_dir, "fig8_three_model_summary")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
def run_task(task):
    folder = task["folder"]; name = task["name"]; cmd = task["cmd"]
    ISC = task["isc"]; ITRL = task["itrl"]
    MUJ = task["muj"]; MTRL = task["mtrl"]; BEH = task["beh"]
    MTRL_RAW = task.get("mtrl_raw")
    n_trials = task.get("n_trials", 5)

    out_dir = make_out_dir(folder)
    print(f"\n  [{folder}]  {name}")
    if ISC is not None:
        fig1_isaac_reward(out_dir, ISC, name, cmd)
    fig2_mujoco_reward(out_dir, MUJ, name, cmd, n_trials=n_trials)
    if ISC is not None:
        fig3_isaac_adaptation(out_dir, ISC, ITRL, name, cmd)
    fig3b_mujoco_adaptation(out_dir, MUJ, MTRL, name, cmd, n_trials=n_trials)
    if MTRL_RAW:
        fig3c_conditional_adaptation(out_dir, MUJ, MTRL_RAW, name, cmd)
        for mkey in ("P", "T", "R"):
            fig3d_per_episode_length(out_dir, MTRL_RAW, name, cmd,
                                     model_key_letter=mkey)
    if ISC is not None:
        fig4_derived_metrics(out_dir, ISC, MUJ, name, cmd)
    fig5_task_success(out_dir, ISC, MUJ, name, cmd, n_trials=n_trials)
    fig6_behavior(out_dir, BEH, name, cmd)
    fig7_summary_table(out_dir, ISC, MUJ, name, cmd, n_trials=n_trials)
    fig8_three_model_summary(out_dir, ISC, MUJ, name, cmd, n_trials=n_trials)


# ─────────────────────────────────────────────────────────────────────────────
# DATA — OOD Velocity Sweep (out-of-training-range velocity commands)
# Training limits: vx ±1.0, vy ±0.5, wz ±1.0
# ─────────────────────────────────────────────────────────────────────────────
_OOD_VEL_KEYS   = ["vx15", "vxm15", "wz15", "vy10"]
_OOD_VEL_LABELS = ["vx=+1.5\n(fast fwd)", "vx=−1.5\n(fast rev)",
                    "vx=+1.0\nwz=+1.5\n(sharp turn)", "vy=+1.0\n(lateral)"]

# Isaac Lab — episode survival rate only (per-trial data not captured in logs)
_OOD_VEL_ISC = {
    "vx15":  {"B1": 20.0, "B2":  0.0, "T1": 80.0, "T2": 10.0, "R1": 23.3, "R2":  0.0},
    "vxm15": {"B1": 66.7, "B2": 26.7, "T1": 86.7, "T2": 13.3, "R1": 60.0, "R2":  3.3},
    "wz15":  {"B1":100.0, "B2":  0.0, "T1": 76.7, "T2":  0.0, "R1": 60.0, "R2":  0.0},
    "vy10":  {"B1": 96.7, "B2":  0.0, "T1": 80.0, "T2":  6.7, "R1": 53.3, "R2":  0.0},
}

# Override _OOD_VEL_ISC with fresh 4-model data from results.json when available.
try:
    import json as _json
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results.json")) as _f:
        _rows = _json.load(_f)
    _fresh_isc = {vk: {} for vk in _OOD_VEL_KEYS}
    _MODEL_TO_KEY = {"baseline": "B", "txl_p1": "P", "txl_p12": "T", "txlr": "R", "txl": "T"}
    for _r in _rows:
        if _r["sim"] != "isaac" or _r["task_category"] != "ood":
            continue
        vk = _r["vel_label"]
        if vk not in _fresh_isc:
            continue
        kletter = _MODEL_TO_KEY.get(_r["model"])
        if kletter is None:
            continue
        _fresh_isc[vk][f"{kletter}{_r['dr_scale']}"] = (_r["survival"] or 0.0) * 100.0
    if all(_fresh_isc[vk] for vk in _OOD_VEL_KEYS):
        _OOD_VEL_ISC = _fresh_isc
        print(f"[plot] OOD-vel Isaac data refreshed from results.json ({sum(len(v) for v in _fresh_isc.values())} cells)")
except Exception as _e:
    print(f"[plot] OOD-vel Isaac refresh skipped ({_e}); using hardcoded values")

# MuJoCo — overall survival + per-trial (T1→T2→T3) survival %
# 3 trials × 15 s each; Baseline resets each trial, TXL/TXL-R carry KV cache
_OOD_VEL_MUJ = {
    "vx15": {
        "B1": dict(surv=86.7, trials=[93.3, 96.7, 86.7]),
        "B2": dict(surv=53.3, trials=[40.0, 40.0, 53.3]),
        "T1": dict(surv=100., trials=[93.3, 96.7,100.0]),
        "T2": dict(surv=46.7, trials=[56.7, 43.3, 46.7]),
        "R1": dict(surv=73.3, trials=[73.3, 80.0, 73.3]),
        "R2": dict(surv=26.7, trials=[33.3, 26.7, 26.7]),
    },
    "vxm15": {
        "B1": dict(surv=86.7, trials=[96.7, 80.0, 86.7]),
        "B2": dict(surv=60.0, trials=[50.0, 53.3, 60.0]),
        "T1": dict(surv=100., trials=[96.7,100.0,100.0]),
        "T2": dict(surv=70.0, trials=[73.3, 86.7, 70.0]),
        "R1": dict(surv=93.3, trials=[100.,100.0, 93.3]),
        "R2": dict(surv=73.3, trials=[83.3, 76.7, 73.3]),
    },
    "wz15": {
        "B1": dict(surv=96.7, trials=[100., 90.0, 96.7]),
        "B2": dict(surv=26.7, trials=[20.0, 20.0, 26.7]),
        "T1": dict(surv=96.7, trials=[93.3,100.0, 96.7]),
        "T2": dict(surv=56.7, trials=[43.3, 46.7, 56.7]),
        "R1": dict(surv=13.3, trials=[23.3, 23.3, 13.3]),
        "R2": dict(surv=10.0, trials=[20.0, 30.0, 10.0]),
    },
    "vy10": {
        "B1": dict(surv=56.7, trials=[46.7, 76.7, 56.7]),
        "B2": dict(surv=30.0, trials=[43.3, 33.3, 30.0]),
        "T1": dict(surv=93.3, trials=[93.3, 96.7, 93.3]),
        "T2": dict(surv=60.0, trials=[66.7, 73.3, 60.0]),
        "R1": dict(surv=96.7, trials=[93.3, 93.3, 96.7]),
        "R2": dict(surv=50.0, trials=[56.7, 50.0, 50.0]),
    },
}

# Override _OOD_VEL_MUJ with fresh 4-model data from results.json when available.
try:
    _fresh_muj = {vk: {} for vk in _OOD_VEL_KEYS}
    for _r in _rows:
        if _r["sim"] != "mujoco" or _r["task_category"] != "ood":
            continue
        vk = _r["vel_label"]
        if vk not in _fresh_muj:
            continue
        kletter = _MODEL_TO_KEY.get(_r["model"])
        if kletter is None:
            continue
        nested = _r.get("_nested") or {}
        pts = nested.get("per_trial_survival") or []
        # per_trial_survival values are fractions in [0,1] — convert to percent
        trials_pct = [round(p * 100.0, 1) for p in pts]
        _fresh_muj[vk][f"{kletter}{_r['dr_scale']}"] = dict(
            surv=(_r["survival"] or 0.0) * 100.0,
            trials=trials_pct,
        )
    if all(_fresh_muj[vk] for vk in _OOD_VEL_KEYS):
        _OOD_VEL_MUJ = _fresh_muj
        print(f"[plot] OOD-vel MuJoCo data refreshed from results.json ({sum(len(v) for v in _fresh_muj.values())} cells)")
except Exception as _e:
    print(f"[plot] OOD-vel MuJoCo refresh skipped ({_e}); using hardcoded values")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 9 — OOD Velocity Sweep: Isaac vs Mujoco Survival
# ─────────────────────────────────────────────────────────────────────────────
def fig9_ood_velocity_sweep(out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    fig.suptitle(
        "OOD Velocity Command Sweep — Survival Rate  (N = 30 episodes)\n"
        "Training range limits: vx ±1.0 m/s · vy ±0.5 m/s · wz ±1.0 rad/s  "
        "→  all commands below are OOD",
        fontsize=11, fontweight="bold")

    n_vel = len(_OOD_VEL_KEYS)
    xs = np.arange(n_vel)
    # Detect models present in the first velocity's data block.
    first_vk = _OOD_VEL_KEYS[0]
    layout_muj = [m for m in MODELS_LAYOUT_FULL if m[1] in _OOD_VEL_MUJ[first_vk]]
    layout_isc = [m for m in MODELS_LAYOUT_FULL if m[1] in _OOD_VEL_ISC[first_vk]]
    n_models_muj = len(layout_muj); n_models_isc = len(layout_isc)
    w_muj = 0.8 / max(n_models_muj, 1)
    w_isc = 0.8 / max(n_models_isc, 1)

    panel_specs = [
        (axes[0, 0], _OOD_VEL_ISC, layout_isc, w_isc, "1",
         "(A) Isaac Lab · 1×DR (Training Distribution)"),
        (axes[0, 1], _OOD_VEL_ISC, layout_isc, w_isc, "2",
         "(B) Isaac Lab · 2×DR (OOD Domain Randomisation)"),
        (axes[1, 0], _OOD_VEL_MUJ, layout_muj, w_muj, "1",
         "(C) MuJoCo Sim2Sim · 1×DR (Training Distribution)"),
        (axes[1, 1], _OOD_VEL_MUJ, layout_muj, w_muj, "2",
         "(D) MuJoCo Sim2Sim · 2×DR (OOD Domain Randomisation)"),
    ]

    for ax, data, layout, w, dr_idx, title in panel_specs:
        n_m = len(layout)
        # Center the group of bars around each xs position.
        for mi, (mkey, m1, m2, ckey, lab) in enumerate(layout):
            key = m1 if dr_idx == "1" else m2
            offset = (mi - (n_m - 1) / 2.0) * w
            vals = []
            for vk in _OOD_VEL_KEYS:
                cell = data[vk].get(key)
                if isinstance(cell, dict):
                    vals.append(cell["surv"])
                elif cell is None:
                    vals.append(0.0)
                else:
                    vals.append(cell)
            ax.bar(xs + offset, vals, width=w * 0.92, color=C[ckey],
                   alpha=A1 if dr_idx == "1" else A2,
                   hatch="" if dr_idx == "1" else H2,
                   edgecolor="white", linewidth=0.5, label=lab)
            for xi, v in zip(xs + offset, vals):
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", fontsize=6,
                        color="dimgray")

        ax.axhline(80, color="crimson", ls="--", lw=1.2, alpha=0.8)
        ax.text(n_vel - 0.1, 81.5, "80%", fontsize=8, color="crimson", ha="right")
        ax.set_xticks(xs)
        ax.set_xticklabels(_OOD_VEL_LABELS, fontsize=8.5)
        ax.set_ylabel("Survival Rate (%)")
        ax.set_ylim(0, 118)
        ax.set_title(title, fontsize=10)
        # Per-panel legend removed — shared figure-level legend appears at the bottom.

    # shared legend (use the MuJoCo layout — usually the broader one)
    import matplotlib.patches as mp
    handles = [mp.Patch(color=C[ckey], alpha=A1, label=lab)
               for (_, _, _, ckey, lab) in layout_muj]
    fig.legend(handles=handles, loc="lower center", ncol=len(layout_muj),
               bbox_to_anchor=(0.5, 0.0), frameon=True, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    save(fig, out_dir, "fig9_ood_velocity_sweep")


# ─────────────────────────────────────────────────────────────────────────────
# FIG 10 — OOD Velocity Sweep: MuJoCo Per-Trial Adaptation
# ─────────────────────────────────────────────────────────────────────────────
def fig10_ood_mujoco_adaptation(out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(
        "MuJoCo Sim2Sim — Per-Trial Adaptation Across OOD Velocity Commands\n"
        f"First {ADAPT_MAX_TRIALS_DISPLAY} trials per model · "
        "KV cache persists for TXL/TXL_R · Baseline fully resets\n"
        "Solid = 1×DR · Dashed = 2×DR · Dash-dot = Baseline reference",
        fontsize=10.5, fontweight="bold")

    _STYLE = {"P": ("^", ":"), "T": ("o", "-"), "R": ("s", "--")}

    for ax, vk, lbl in zip(axes.flat, _OOD_VEL_KEYS, _OOD_VEL_LABELS):
        d = _OOD_VEL_MUJ[vk]
        layout_mem = [m for m in MODELS_LAYOUT_FULL
                      if m[1] in d and m[0] != "B"]
        # Cap shown trials so TXL-Random's long tail doesn't blow out the x-axis.
        n_trials_raw = max(
            (len(d[m[1]]["trials"]) for m in layout_mem if "trials" in d[m[1]]),
            default=3)
        n_trials = min(n_trials_raw, ADAPT_MAX_TRIALS_DISPLAY)
        trials = list(range(1, n_trials + 1))

        for (mkey, m1, m2, ckey, lab) in layout_mem:
            mk, ls_1x = _STYLE.get(mkey, ("o", "-"))
            ls_2x = ls_1x if ls_1x != "-" else "--"
            tr1 = (d[m1].get("trials") or [])[:ADAPT_MAX_TRIALS_DISPLAY]
            tr2 = (d[m2].get("trials") or [])[:ADAPT_MAX_TRIALS_DISPLAY]
            if tr1:
                ax.plot(trials[:len(tr1)], tr1, marker=mk, linestyle=ls_1x,
                        color=C[ckey], lw=1.8, ms=5, label=f"{lab} 1×DR")
            if tr2:
                ax.plot(trials[:len(tr2)], tr2, marker=mk, linestyle=ls_2x,
                        color=C[ckey], lw=1.8, ms=5, alpha=0.55,
                        label=f"{lab} 2×DR")

        # Baseline reference lines (no per-trial — flat)
        if "B1" in d:
            ax.axhline(d["B1"]["surv"], color=C["base"], ls="-.", lw=1.5, alpha=0.9,
                       label=f"Base 1× ({d['B1']['surv']:.0f}%)")
        if "B2" in d:
            ax.axhline(d["B2"]["surv"], color=C["base"], ls=":",  lw=1.5, alpha=0.6,
                       label=f"Base 2× ({d['B2']['surv']:.0f}%)")
        ax.axhline(80, color="crimson", ls="--", lw=1.0, alpha=0.7)
        ax.text(n_trials + 0.05, 80.5, "80%", fontsize=7.5, color="crimson")

        ax.set_title(lbl.replace("\n", "  "), fontsize=10.5)
        ax.set_xlabel(f"Trial Number  (T1 = first, T{n_trials} = last)")
        ax.set_ylabel("Survival Rate (%)")
        ax.set_xticks(trials)
        ax.set_xlim(0.7, n_trials + 0.3)
        ax.set_ylim(0, 118)
        # Per-panel legend disabled; replaced by shared figure-level legend below.

    # Shared legend at the bottom — pulled from a representative axis.
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 4),
               bbox_to_anchor=(0.5, 0.02), frameon=True, fontsize=8)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    save(fig, out_dir, "fig10_ood_mujoco_adaptation")


if __name__ == "__main__":
    print("Generating figures (v5 — all tasks)")
    print(f"Output root: {BASE_FIGURES}/\n")
    for task in TASKS:
        run_task(task)
    ood_dir = make_out_dir("task_ood_velocity_sweep")
    print(f"\n  [task_ood_velocity_sweep]  OOD Velocity Command Sweep")
    fig9_ood_velocity_sweep(ood_dir)
    fig10_ood_mujoco_adaptation(ood_dir)
    print("\nDone.")
    print(f"  {BASE_FIGURES}/")
    for t in TASKS:
        print(f"    {t['folder']}/   ← fig1–fig8 (9 figures each)")
    print(f"    task_ood_velocity_sweep/   ← fig9–fig10 (2 figures)")
