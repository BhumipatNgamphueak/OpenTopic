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

C  = {"base": "#2196F3", "txl": "#E53935", "txlr": "#43A047"}
A1 = 0.88; A2 = 0.55; H2 = "//"   # 2×DR hatch
HL = "\\\\"                        # last-trial (T5) hatch
MUJOCO_FULL_STEPS  = 3750
MUJOCO_TRIAL_STEPS = 750

# Cap how many trials we draw on the in-context-adaptation panels (fig3, fig3b, fig10).
# Different policies sample different num_trials distributions (TXL-P1 up to ~8,
# TXL-P12 up to ~9, TXL-Random up to ~23), so the raw curves stretch x-axes
# inconsistently.  Clipping to the first 8 keeps every model on the same axis.
ADAPT_MAX_TRIALS_DISPLAY = 8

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
# TASK REGISTRY
# ─────────────────────────────────────────────────────────────────────────────
TASKS = [
    dict(folder="task_original_vx0.5_wz0.0",
         name="Original Task  (vx=0.5 m/s, vy=0.0, wz=0.0 rad/s — straight forward)",
         cmd="vx=0.50 m/s · vy=0.00 · wz=0.00 rad/s",
         isc=_ISC_ORIG, itrl=_ITRL_ORIG, muj=_MUJ_ORIG, mtrl=_MTRL_ORIG, beh=_BEH_ORIG),
    dict(folder="task_optionA_vx1.0_wz0.0",
         name="Option A Task  (vx=1.0 m/s, vy=0.0, wz=0.0 rad/s — faster straight)",
         cmd="vx=1.00 m/s · vy=0.00 · wz=0.00 rad/s",
         isc=_ISC_OPTA, itrl=_ITRL_OPTA, muj=_MUJ_OPTA, mtrl=_MTRL_OPTA, beh=_BEH_OPTA),
    dict(folder="task_optionB_vx0.5_wz1.0",
         name="Option B Task  (vx=0.5 m/s, vy=0.0, wz=1.0 rad/s — forward + max turn)",
         cmd="vx=0.50 m/s · vy=0.00 · wz=1.00 rad/s",
         isc=_ISC_OPTB, itrl=_ITRL_OPTB, muj=_MUJ_OPTB, mtrl=_MTRL_OPTB, beh=_BEH_OPTB),
]

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────
BASE_FIGURES = os.path.join(os.path.dirname(__file__), "figures")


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


def legend_patches():
    import matplotlib.patches as mp
    return [
        mp.Patch(color=C["base"], alpha=A1, label="Baseline"),
        mp.Patch(color=C["txl"],  alpha=A1, label="TXL"),
        mp.Patch(color=C["txlr"], alpha=A1, label="TXL_Random"),
        mp.Patch(facecolor="white", edgecolor="gray",
                 hatch=H2, label="2×DR (OOD) — doubled domain ranges"),
    ]


def legend_patches_ep_lt():
    """Legend for all-episode vs last-trial paired bar plots."""
    import matplotlib.patches as mp
    return [
        mp.Patch(color=C["base"], alpha=A1,                 label="Baseline"),
        mp.Patch(color=C["txl"],  alpha=A1,                 label="TXL"),
        mp.Patch(color=C["txlr"], alpha=A1,                 label="TXL_Random"),
        mp.Patch(facecolor="white", edgecolor="gray",
                 hatch=H2, label="2×DR (OOD) — doubled domain ranges"),
        mp.Patch(facecolor="gray",  edgecolor="white", alpha=0.5,
                 label="All-Episode  (solid)"),
        mp.Patch(facecolor="gray",  edgecolor="white", alpha=0.5, hatch=HL,
                 label="Last-Trial / T5 only  (backslash)"),
    ]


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

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]

    ax1.set_title("(A) All-Episode Reward / Step\n"
                  "[IsaacSim · All Trials · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        group_bars(ax1, x, ISC[m1]["rps"], ISC[m1]["rps_s"],
                          ISC[m2]["rps"], ISC[m2]["rps_s"], c)
    ax1.set_xticks(xs); ax1.set_xticklabels(lbl)
    ax1.set_ylabel("Reward / Step  [mean ± std]")
    ax1.text(0.5, -0.19,
             "Cumulative reward over the entire episode, normalised by episode length.\n"
             "Includes all episodes — failed episodes penalise the average.",
             ha="center", transform=ax1.transAxes, fontsize=7.5, color="gray")

    ax2.set_title("(B) Last-Trial Reward / Step (Survivors Only)\n"
                  "[IsaacSim · Final Trial · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        group_bars(ax2, x, ISC[m1]["cond"], ISC[m1]["cond_s"],
                          ISC[m2]["cond"], ISC[m2]["cond_s"], c)
    ax2.set_xticks(xs); ax2.set_xticklabels(lbl)
    ax2.set_ylabel("Reward / Step  [mean ± std, survivors only]")
    ax2.text(0.5, -0.19,
             "Reward in the final trial only — episodes that survived to the end.\n"
             "Shows true adapted performance; Baseline: no memory (single trial).",
             ha="center", transform=ax2.transAxes, fontsize=7.5, color="gray")

    ax1.set_ylim(bottom=min(0, ax1.get_ylim()[0])); ax2.set_ylim(bottom=0)
    fig.legend(handles=legend_patches(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, out_dir, "fig1_reward_comparison")


def fig2_mujoco_reward(out_dir, MUJ, task_name, cmd):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        f"Reward / Step — MuJoCo Sim2Sim Evaluation  [{cmd}]\n"
        "N = 30 episodes · 5 trials × 15 s = 75 s total  |  "
        "TXL/TXL_R: KV-cache persists  |  Baseline: reset each trial",
        fontsize=10, fontweight="bold")

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]
    S = MUJOCO_FULL_STEPS; St = MUJOCO_TRIAL_STEPS

    ax1.set_title("(A) All-Episode Reward / Step\n"
                  "[MuJoCo Sim2Sim · All 5 Trials · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        group_bars(ax1, x, MUJ[m1]["cum"]/S, MUJ[m1]["cum_s"]/S,
                          MUJ[m2]["cum"]/S, MUJ[m2]["cum_s"]/S, c)
    ax1.set_xticks(xs); ax1.set_xticklabels(lbl)
    ax1.set_ylabel("Reward / Step  [mean ± std]")
    ax1.text(0.5, -0.19,
             "Sum of reward across all 5 trials, normalised by episode length (3750 steps).\n"
             "Includes failed episodes — low survival pulls the mean down.",
             ha="center", transform=ax1.transAxes, fontsize=7.5, color="gray")

    ax2.set_title("(B) Last-Trial Reward / Step (Trial 5 Only)\n"
                  "[MuJoCo Sim2Sim · Trial 5 · 1×DR Training vs 2×DR OOD]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        group_bars(ax2, x, MUJ[m1]["last_rew"]/St, MUJ[m1]["last_s"]/St,
                          MUJ[m2]["last_rew"]/St, MUJ[m2]["last_s"]/St, c)
    ax2.set_xticks(xs); ax2.set_xticklabels(lbl)
    ax2.set_ylabel("Reward / Step  [mean ± std]")
    ax2.text(0.5, -0.19,
             "Reward/step of Trial 5 only — performance after 4 prior trials of in-context adaptation.\n"
             "Baseline fully resets; TXL/TXL_R carry KV cache from Trials 1–4.",
             ha="center", transform=ax2.transAxes, fontsize=7.5, color="gray")

    ax1.set_ylim(bottom=0); ax2.set_ylim(bottom=0)
    fig.legend(handles=legend_patches(), loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.02), frameon=True, fontsize=9)
    fig.tight_layout(rect=[0, 0.11, 1, 1])
    save(fig, out_dir, "fig2_mujoco_reward_survival")


def fig3_isaac_adaptation(out_dir, ISC, ITRL, task_name, cmd):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(
        f"In-Context Adaptation Curves — TXL vs TXL_Random  [IsaacSim · {cmd}]\n"
        f"First {ADAPT_MAX_TRIALS_DISPLAY} trials per model  |  "
        "Each point = conditional reward/survival in that trial  "
        "|  Dash-dot = Baseline reference (no memory)  |  ✕ = series end",
        fontsize=10, fontweight="bold")

    n_t1 = len(ITRL["T1"]); n_t2 = len(ITRL["T2"])
    n_r1 = len(ITRL["R1"]); n_r2 = len(ITRL["R2"])

    def plot_panel(ax, trls_t, trls_r, col_idx, baseline_val, ylabel, title,
                   ylim=None, threshold=None, baseline_label=None):
        # Cap displayed trials so TXL_Random's long tail doesn't blow the x-axis.
        trls_t = [t for t in trls_t if t[0] <= ADAPT_MAX_TRIALS_DISPLAY]
        trls_r = [t for t in trls_r if t[0] <= ADAPT_MAX_TRIALS_DISPLAY]
        ts_t = col(trls_t, 0); ys_t = col(trls_t, col_idx)
        ts_r = col(trls_r, 0); ys_r = col(trls_r, col_idx)
        xmax = max(ts_t[-1], ts_r[-1])

        ax.plot(ts_t, ys_t, "o-",  color=C["txl"],  lw=2.0, ms=6, label="TXL")
        ax.plot(ts_r, ys_r, "s--", color=C["txlr"], lw=2.0, ms=6, label="TXL_Random")

        if ts_t[-1] < ts_r[-1]:
            ax.plot(ts_t[-1], ys_t[-1], "x", color=C["txl"],  ms=11, mew=2.5, label="TXL endpoint (✕)")
        elif ts_r[-1] < ts_t[-1]:
            ax.plot(ts_r[-1], ys_r[-1], "x", color=C["txlr"], ms=11, mew=2.5, label="TXL_R endpoint (✕)")

        lbl = baseline_label or f"Baseline ({baseline_val:.3g})"
        ax.axhline(baseline_val, color=C["base"], ls="-.", lw=1.5, alpha=0.8, label=lbl)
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
        ax.legend(fontsize=8.5, loc="lower right")

    plot_panel(axes[0, 0], ITRL["T1"], ITRL["R1"], col_idx=2,
               baseline_val=ISC["B1"]["rps"],
               baseline_label=f"Baseline rps={ISC['B1']['rps']:.3f} (no memory)",
               ylabel="Reward / Step",
               title="Reward / Step per Trial\n[IsaacSim · 1×DR Training Distribution]")

    plot_panel(axes[0, 1], ITRL["T2"], ITRL["R2"], col_idx=2,
               baseline_val=ISC["B2"]["cond"],
               baseline_label=f"Baseline cond.={ISC['B2']['cond']:.3f} (survivors, no memory)",
               ylabel="Reward / Step",
               title="Reward / Step per Trial\n[IsaacSim · 2×DR OOD — Out-of-Distribution]")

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
             f"Trial counts — 1×DR: TXL={n_t1} trials, TXL_Random={n_r1} trials (✕ marks where shorter series ends).  "
             f"2×DR (OOD): TXL={n_t2} trials, TXL_Random={n_r2} trials.\n"
             "2×DR baseline reference uses conditional (survivors only) for a fair comparison.",
             ha="center", fontsize=8, color="dimgray",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.7))
    fig.tight_layout(rect=[0, 0.07, 1, 1])
    save(fig, out_dir, "fig3_txl_adaptation_curve")


def fig3b_mujoco_adaptation(out_dir, MUJ, MTRL, task_name, cmd):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(
        f"In-Context Adaptation Curves — TXL vs TXL_Random  [MuJoCo Sim2Sim · {cmd}]\n"
        f"First {ADAPT_MAX_TRIALS_DISPLAY} trials per model  |  "
        "Each curve averaged over the eps that reached that trial  "
        "|  Shaded = ±std  |  Dash-dot = Baseline reference",
        fontsize=10, fontweight="bold")

    def to_rps(trls):
        return [(t[0], t[1], t[2]/MUJOCO_TRIAL_STEPS, t[3]/MUJOCO_TRIAL_STEPS)
                for t in trls]

    def to_cumul_surv(trls):
        """Return trials unchanged — with the fixed eval script all trials use n=30."""
        return trls

    def plot_panel_muj(ax, trls_t, trls_r, col_idx,
                       baseline_val, ylabel, title, ylim=None, threshold=None,
                       baseline_label=None):
        # Cap displayed trials — see ADAPT_MAX_TRIALS_DISPLAY at top of file.
        trls_t = [t for t in trls_t if t[0] <= ADAPT_MAX_TRIALS_DISPLAY]
        trls_r = [t for t in trls_r if t[0] <= ADAPT_MAX_TRIALS_DISPLAY]
        ts_t = col(trls_t, 0); ys_t = col(trls_t, col_idx)
        ts_r = col(trls_r, 0); ys_r = col(trls_r, col_idx)
        xmax = max(ts_t[-1], ts_r[-1])

        if col_idx == 2:
            std_t = col(trls_t, 3); std_r = col(trls_r, 3)
            lo_t = [max(0, y - s) for y, s in zip(ys_t, std_t)]
            hi_t = [y + s          for y, s in zip(ys_t, std_t)]
            lo_r = [max(0, y - s) for y, s in zip(ys_r, std_r)]
            hi_r = [y + s          for y, s in zip(ys_r, std_r)]
            ax.fill_between(ts_t, lo_t, hi_t, color=C["txl"],  alpha=0.15, label="TXL ±std")
            ax.fill_between(ts_r, lo_r, hi_r, color=C["txlr"], alpha=0.15, label="TXL_R ±std")

        ax.plot(ts_t, ys_t, "o-",  color=C["txl"],  lw=2.0, ms=6, label="TXL")
        ax.plot(ts_r, ys_r, "s--", color=C["txlr"], lw=2.0, ms=6, label="TXL_R")

        lbl = baseline_label or f"Baseline T5 ({baseline_val:.3g})"
        ax.axhline(baseline_val, color=C["base"], ls="-.", lw=1.5, alpha=0.8, label=lbl)
        if threshold is not None:
            ax.axhline(threshold, color="crimson", ls=":", lw=1.1, alpha=0.7,
                       label=f"Threshold ({threshold}%)")

        ax.set_xlabel("Trial Number within Episode  (T1 = first, T5 = last)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0.5, xmax + 0.5)
        ax.set_xticks(range(1, xmax + 1))
        if ylim:
            ax.set_ylim(*ylim)
        ax.legend(fontsize=7.5, loc="lower right")

    base_t5_1x = MUJ["B1"]["last_rew"] / MUJOCO_TRIAL_STEPS
    base_t5_2x = MUJ["B2"]["last_rew"] / MUJOCO_TRIAL_STEPS

    mt1_rps = to_rps(MTRL["T1"]); mr1_rps = to_rps(MTRL["R1"])
    mt2_rps = to_rps(MTRL["T2"]); mr2_rps = to_rps(MTRL["R2"])

    plot_panel_muj(axes[0, 0], mt1_rps, mr1_rps, col_idx=2,
                   baseline_val=base_t5_1x,
                   baseline_label=f"Baseline T5 rps={base_t5_1x:.3f} (no memory)",
                   ylabel="Reward / Step  (trial reward / 750 steps)",
                   title="Reward / Step per Trial\n[MuJoCo Sim2Sim · 1×DR Training Distribution]")

    plot_panel_muj(axes[0, 1], mt2_rps, mr2_rps, col_idx=2,
                   baseline_val=base_t5_2x,
                   baseline_label=f"Baseline T5 rps={base_t5_2x:.3f} (no memory)",
                   ylabel="Reward / Step  (trial reward / 750 steps)",
                   title="Reward / Step per Trial\n[MuJoCo Sim2Sim · 2×DR OOD — Out-of-Distribution]",
                   ylim=(0, 3.5))

    # Survival panels — cumulative absolute survival (same metric as fig5 last_surv)
    cs_t1 = to_cumul_surv(MTRL["T1"]); cs_r1 = to_cumul_surv(MTRL["R1"])
    cs_t2 = to_cumul_surv(MTRL["T2"]); cs_r2 = to_cumul_surv(MTRL["R2"])

    plot_panel_muj(axes[1, 0], cs_t1, cs_r1, col_idx=1,
                   baseline_val=MUJ["B1"]["last_surv"],
                   baseline_label=f"Baseline T5 surv.={MUJ['B1']['last_surv']:.0f}%",
                   ylabel="Cumulative Survival (%, relative to n=30)",
                   title="Cumulative Survival per Trial  (same metric as Fig 5)\n"
                         "[MuJoCo Sim2Sim · 1×DR Training Distribution]",
                   ylim=(0, 115), threshold=80)

    plot_panel_muj(axes[1, 1], cs_t2, cs_r2, col_idx=1,
                   baseline_val=MUJ["B2"]["last_surv"],
                   baseline_label=f"Baseline T5 surv.={MUJ['B2']['last_surv']:.1f}%",
                   ylabel="Cumulative Survival (%, relative to n=30)",
                   title="Cumulative Survival per Trial  (same metric as Fig 5)\n"
                         "[MuJoCo Sim2Sim · 2×DR OOD — Out-of-Distribution]",
                   ylim=(0, 115), threshold=80)

    fig.text(0.5, 0.005,
             "KEY: All 30 episodes run all 5 trials — pose reset between trials, KV cache persists.\n"
             "Survival at each trial = n_survived / 30 (fixed denominator, same as Fig 5).\n"
             "T5 survival here equals the Fig 5 Last-Trial bar exactly.",
             ha="center", fontsize=8.5, color="darkblue",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#e3f2fd", alpha=0.9))
    fig.tight_layout(rect=[0, 0.09, 1, 1])
    save(fig, out_dir, "fig3b_mujoco_adaptation_curve")


def fig4_derived_metrics(out_dir, ISC, MUJ, task_name, cmd):
    S = MUJOCO_FULL_STEPS; St = MUJOCO_TRIAL_STEPS
    b_ref = ISC["B1"]["rps"]; t_ref = ISC["T1"]["cond"]; r_ref = ISC["R1"]["cond"]

    def safe(n, d): return n / d * 100 if d != 0 else 0.0

    # ── all-episode ──────────────────────────────────────────────────────────
    gpi_ep   = {"Baseline": safe(MUJ["B1"]["cum"]/S,  b_ref),
                "TXL":      safe(MUJ["T1"]["cum"]/S,  t_ref),
                "TXL_R":    safe(MUJ["R1"]["cum"]/S,  r_ref)}
    ood_all  = {"Baseline": safe(ISC["B2"]["rps"],  b_ref),
                "TXL":      safe(ISC["T2"]["rps"],  ISC["T1"]["rps"]),
                "TXL_R":    safe(ISC["R2"]["rps"],  ISC["R1"]["rps"])}
    ood_cond = {"Baseline": safe(ISC["B2"]["cond"], b_ref),
                "TXL":      safe(ISC["T2"]["cond"], t_ref),
                "TXL_R":    safe(ISC["R2"]["cond"], r_ref)}
    comb_ep  = {"Baseline": safe(MUJ["B2"]["cum"]/S,  b_ref),
                "TXL":      safe(MUJ["T2"]["cum"]/S,  t_ref),
                "TXL_R":    safe(MUJ["R2"]["cum"]/S,  r_ref)}

    # ── last-trial (T5) ──────────────────────────────────────────────────────
    gpi_lt   = {"Baseline": safe(MUJ["B1"]["last_rew"]/St, b_ref),
                "TXL":      safe(MUJ["T1"]["last_rew"]/St, t_ref),
                "TXL_R":    safe(MUJ["R1"]["last_rew"]/St, r_ref)}
    comb_lt  = {"Baseline": safe(MUJ["B2"]["last_rew"]/St, b_ref),
                "TXL":      safe(MUJ["T2"]["last_rew"]/St, t_ref),
                "TXL_R":    safe(MUJ["R2"]["last_rew"]/St, r_ref)}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        f"Derived Transfer Metrics  [{cmd}]\n"
        "Solid bar = All-Episode  |  Backslash (\\\\) bar = Last-Trial (T5 only)  "
        "|  2×DR = OOD condition",
        fontsize=9.5, fontweight="bold")

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]
    cols = [C["base"], C["txl"], C["txlr"]]
    w = 0.22   # narrower to fit 2 bars per model

    def paired_bars(ax, vals_ep, vals_lt, title, threshold, ylabel):
        """Side-by-side: all-episode (solid) vs last-trial (backslash hatch)."""
        all_vals = list(vals_ep.values()) + list(vals_lt.values())
        for i, (ve, vl, c) in enumerate(zip(vals_ep.values(), vals_lt.values(), cols)):
            ax.bar(i - w/2, ve, width=w, color=c, alpha=A1, edgecolor="white",
                   label="All-Episode" if i == 0 else None)
            ax.bar(i + w/2, vl, width=w, color=c, alpha=A1, hatch=HL, edgecolor="white",
                   label="Last-Trial (T5)" if i == 0 else None)
            ax.text(i - w/2, max(0, ve) + 1.5, f"{ve:.0f}%", ha="center", fontsize=7, color="dimgray")
            ax.text(i + w/2, max(0, vl) + 1.5, f"{vl:.0f}%", ha="center", fontsize=7, color=c)
        ax.axhline(threshold, color="crimson", ls="--", lw=1.3, alpha=0.85)
        ax.text(2.55, threshold + 1.5, f"≥{threshold}%", fontsize=8, color="crimson", ha="right")
        ax.set_xticks(xs); ax.set_xticklabels(lbl)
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
        ax.text(2.55, threshold + 1.5, f"≥{threshold}%", fontsize=8, color="crimson", ha="right")
        ax.set_xticks(xs); ax.set_xticklabels(lbl)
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


def fig5_task_success(out_dir, ISC, MUJ, task_name, cmd):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    fig.suptitle(
        f"Task Success Criteria  [{cmd}]  (N = 30 episodes per condition)\n"
        "MuJoCo survival = Last-Trial (T5) only — fully adapted performance  "
        "|  Solid = 1×DR  |  Hatched (//) = 2×DR OOD",
        fontsize=10, fontweight="bold")

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]; w = 0.22

    # ── Panel A: Isaac episode survival ──────────────────────────────────────
    ax = axes[0]
    ax.set_title("(A) Episode Survival\n[IsaacSim · 1×DR vs 2×DR · ≥80%]", fontsize=9.5)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, ISC[m1]["surv"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, ISC[m2]["surv"], width=w, color=c, alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(2.55, 82, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Survival Rate (%)"); ax.set_ylim(0, 115)

    # ── Panel B: MuJoCo last-trial (T5) survival ─────────────────────────────
    ax = axes[1]
    ax.set_title("(B) Last-Trial Survival  (T5 Only)\n[MuJoCo · 1×DR vs 2×DR · ≥80%]", fontsize=9.5)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, MUJ[m1]["last_surv"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["last_surv"], width=w, color=c, alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(2.55, 82, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("T5 Survival (%)"); ax.set_ylim(0, 115)
    ax.text(0.5, -0.16,
            "TXL/TXL_R T5 = max KV context (most adapted).  Baseline T5 = same as any trial (no memory).",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel C: MuJoCo velocity RMSE ────────────────────────────────────────
    ax = axes[2]
    ax.set_title("(C) Velocity Tracking RMSE\n[MuJoCo · 1×DR vs 2×DR · Target <0.30 m/s]", fontsize=9.5)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        ax.bar(x - w/2, MUJ[m1]["vel_rmse"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["vel_rmse"], width=w, color=c, alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(0.30, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(2.55, 0.305, "0.30 m/s", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Velocity Tracking RMSE (m/s)")
    ax.text(0.5, -0.16,
            "RMSE computed over entire episode.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    fig.legend(handles=legend_patches(), loc="lower center", ncol=4,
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

    keys_order = ["B1","B2","T1","T2","R1","R2"]
    xlbls   = ["Base\n1×DR","Base\n2×DR","TXL\n1×DR","TXL\n2×DR","TXL_R\n1×DR","TXL_R\n2×DR"]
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
            ax.errorbar(i, v, yerr=max(0.0, min(s, v * 0.9 + 1e-9)), fmt="none",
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
    save(fig, out_dir, "fig6_behavior_metrics")


def fig7_summary_table(out_dir, ISC, MUJ, task_name, cmd):
    St = MUJOCO_TRIAL_STEPS
    b_ref = ISC["B1"]["rps"]; t_ref = ISC["T1"]["cond"]; r_ref = ISC["R1"]["cond"]

    def sp(n, d): return n / d * 100 if d != 0 else 0.0

    # ── Last-Trial (T5) metrics only ─────────────────────────────────────────
    rows = [
        ["Baseline",
         ISC["B1"]["surv"],          ISC["B2"]["surv"],
         MUJ["B1"]["last_surv"],     MUJ["B2"]["last_surv"],
         ISC["B1"]["rps"],           ISC["B2"]["rps"],
         ISC["B2"]["cond"],
         MUJ["B1"]["last_rew"]/St,   MUJ["B2"]["last_rew"]/St,
         sp(MUJ["B1"]["last_rew"]/St, b_ref),
         sp(ISC["B2"]["rps"],  b_ref),
         sp(ISC["B2"]["cond"], b_ref),
         sp(MUJ["B2"]["last_rew"]/St, b_ref)],
        ["TXL",
         ISC["T1"]["surv"],          ISC["T2"]["surv"],
         MUJ["T1"]["last_surv"],     MUJ["T2"]["last_surv"],
         ISC["T1"]["rps"],           ISC["T2"]["rps"],
         ISC["T2"]["cond"],
         MUJ["T1"]["last_rew"]/St,   MUJ["T2"]["last_rew"]/St,
         sp(MUJ["T1"]["last_rew"]/St, t_ref),
         sp(ISC["T2"]["rps"],  ISC["T1"]["rps"]),
         sp(ISC["T2"]["cond"], t_ref),
         sp(MUJ["T2"]["last_rew"]/St, t_ref)],
        ["TXL_Random",
         ISC["R1"]["surv"],          ISC["R2"]["surv"],
         MUJ["R1"]["last_surv"],     MUJ["R2"]["last_surv"],
         ISC["R1"]["rps"],           ISC["R2"]["rps"],
         ISC["R2"]["cond"],
         MUJ["R1"]["last_rew"]/St,   MUJ["R2"]["last_rew"]/St,
         sp(MUJ["R1"]["last_rew"]/St, r_ref),
         sp(ISC["R2"]["rps"],  ISC["R1"]["rps"]),
         sp(ISC["R2"]["cond"], r_ref),
         sp(MUJ["R2"]["last_rew"]/St, r_ref)],
    ]
    cols = [
        "Model",
        "Isaac\nSurv 1×", "Isaac\nSurv 2×",
        "MuJoCo\nT5 Surv 1×", "MuJoCo\nT5 Surv 2×",
        "Isaac\nRPS 1×", "Isaac\nRPS 2×\n(all-ep)", "Isaac\nRPS 2×\n(adapted)",
        "MuJoCo\nT5 RPS 1×", "MuJoCo\nT5 RPS 2×",
        "G(π) T5\n[≥60%]", "OOD all-ep\n[≥70%]",
        "OOD adapt.\n[≥70%]", "Comb. T5\n[≥40%]",
    ]
    # column indices that are survival or % thresholds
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
        f"Results Summary — Last-Trial (T5) Metrics  [{cmd}]\n"
        "MuJoCo survival & RPS = Trial-5 only (max in-context adaptation)  "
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


def fig8_three_model_summary(out_dir, ISC, MUJ, task_name, cmd):
    St = MUJOCO_TRIAL_STEPS
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(
        f"Three-Model Summary — IsaacSim & MuJoCo  [{cmd}]  (N = 30 episodes)\n"
        "MuJoCo panels C & D = Last-Trial (T5) only  "
        "|  Solid = 1×DR  |  Hatched (//) = 2×DR OOD  "
        "|  Baseline = stateless MLP  |  TXL/TXL_R = Transformer-XL with KV-cache",
        fontsize=10, fontweight="bold")

    xs = [0, 1, 2]; lbl = ["Baseline", "TXL", "TXL_Random"]

    # ── Panel A: Isaac all-episode RPS ───────────────────────────────────────
    ax = axes[0]
    ax.set_title("(A) All-Episode RPS\n[IsaacSim · All Trials · N=30]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        group_bars(ax, x, ISC[m1]["rps"], ISC[m1]["rps_s"],
                          ISC[m2]["rps"], ISC[m2]["rps_s"], c)
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Reward / Step  [mean ± std]")
    ax.text(0.5, -0.17, "Whole-episode RPS — failed episodes penalise the mean.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel B: Isaac last-trial (survivors only) ───────────────────────────
    ax = axes[1]
    ax.set_title("(B) Last-Trial RPS (Survivors Only)\n"
                 "[IsaacSim · Final Trial · Survivors Only]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]):
        group_bars(ax, x, ISC[m1]["cond"], ISC[m1]["cond_s"],
                          ISC[m2]["cond"], ISC[m2]["cond_s"], c)
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Reward / Step  [survivors only]")
    ax.text(0.5, -0.17, "Conditional on survival: adapted performance at the final trial.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel C: MuJoCo last-trial (T5) survival ─────────────────────────────
    ax = axes[2]
    ax.set_title("(C) Last-Trial Survival  (T5 Only)\n[MuJoCo · 1×DR vs 2×DR · ≥80%]", fontsize=10)
    w = 0.22
    pairs = [("B1","B2",C["base"]),("T1","T2",C["txl"]),("R1","R2",C["txlr"])]
    for x, (m1, m2, c) in zip(xs, pairs):
        ax.bar(x - w/2, MUJ[m1]["last_surv"], width=w, color=c, alpha=A1, edgecolor="white")
        ax.bar(x + w/2, MUJ[m2]["last_surv"], width=w, color=c, alpha=A2, hatch=H2, edgecolor="white")
    ax.axhline(80, color="crimson", ls="--", lw=1.3, alpha=0.85)
    ax.text(2.55, 81.5, "80%", fontsize=8, color="crimson", ha="right")
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("T5 Survival (%)"); ax.set_ylim(0, 115)
    ax.text(0.5, -0.17,
            "T5 = single last trial (most adapted for TXL/TXL_R, same as any trial for Baseline).",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    # ── Panel D: MuJoCo last-trial (T5) RPS ─────────────────────────────────
    ax = axes[3]
    ax.set_title("(D) Last-Trial RPS  (T5 Only)\n[MuJoCo · 1×DR vs 2×DR]", fontsize=10)
    for x, (m1, m2, c) in zip(xs, pairs):
        v1 = MUJ[m1]["last_rew"] / St; s1 = MUJ[m1]["last_s"] / St
        v2 = MUJ[m2]["last_rew"] / St; s2 = MUJ[m2]["last_s"] / St
        ax.bar(x - w/2, v1, width=w, color=c, alpha=A1, edgecolor="white")
        ax.errorbar(x - w/2, v1, yerr=max(0, s1), fmt="none",
                    ecolor="black", elinewidth=0.8, capsize=2)
        ax.bar(x + w/2, v2, width=w, color=c, alpha=A2, hatch=H2, edgecolor="white")
        ax.errorbar(x + w/2, v2, yerr=max(0, s2), fmt="none",
                    ecolor="black", elinewidth=0.8, capsize=2)
    ax.set_xticks(xs); ax.set_xticklabels(lbl)
    ax.set_ylabel("Reward / Step  [mean ± std]"); ax.set_ylim(bottom=0)
    ax.text(0.5, -0.17,
            "Trial-5 reward / 750 steps — reflects fully adapted performance.",
            ha="center", transform=ax.transAxes, fontsize=7.5, color="gray")

    fig.legend(handles=legend_patches(), loc="lower center", ncol=4,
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

    out_dir = make_out_dir(folder)
    print(f"\n  [{folder}]  {name}")
    fig1_isaac_reward(out_dir, ISC, name, cmd)
    fig2_mujoco_reward(out_dir, MUJ, name, cmd)
    fig3_isaac_adaptation(out_dir, ISC, ITRL, name, cmd)
    fig3b_mujoco_adaptation(out_dir, MUJ, MTRL, name, cmd)
    fig4_derived_metrics(out_dir, ISC, MUJ, name, cmd)
    fig5_task_success(out_dir, ISC, MUJ, name, cmd)
    fig6_behavior(out_dir, BEH, name, cmd)
    fig7_summary_table(out_dir, ISC, MUJ, name, cmd)
    fig8_three_model_summary(out_dir, ISC, MUJ, name, cmd)


if __name__ == "__main__":
    print("Generating figures (v5 — all tasks)")
    print(f"Output root: {BASE_FIGURES}/\n")
    for task in TASKS:
        run_task(task)
    print("\nDone.")
    print(f"  {BASE_FIGURES}/")
    for t in TASKS:
        print(f"    {t['folder']}/   ← fig1–fig8 (9 figures each)")
