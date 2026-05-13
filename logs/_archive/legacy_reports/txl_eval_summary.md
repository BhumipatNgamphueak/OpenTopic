# TXL Evaluation Summary

Source: `/home/drl-68/OpenTopic/logs/isaac/main_tasks` + `/home/drl-68/OpenTopic/logs/mujoco/main_tasks`

## Isaac Lab — Per Condition

| Condition | Vel cmd | Survival | Cum. reward | Rew/step | Last r/s (cond.) | Lin track | Ang track |
|---|---|---:|---:|---:|---:|---:|---:|
| 1×DR     | vx=0.5 wz=0.0   |   86.7% |     +2419.2 ± 1724.9 |   +2.4223 ± 0.8620 |   +2.7618 ± 0.1037 | 0.9157 ± 0.1202 | 0.9548 ± 0.0798 |
| 1×DR     | vx=1.0 wz=0.0   |   86.7% |     +2441.5 ± 1714.4 |   +2.0058 ± 1.2657 |   +2.4916 ± 0.1351 | 0.8467 ± 0.2255 | 0.9145 ± 0.1599 |
| 1×DR     | vx=0.5 wz=1.0   |   90.0% |     +2740.6 ± 2049.5 |   +2.3543 ± 0.9720 |   +2.6872 ± 0.0622 | 0.9113 ± 0.1411 | 0.8619 ± 0.1994 |
| 2×DR     | vx=0.5 wz=0.0   |   23.3% |       +739.9 ± 956.9 |   +1.1936 ± 1.4284 |   +2.5938 ± 0.2116 | 0.6601 ± 0.3027 | 0.7601 ± 0.2293 |
| 2×DR     | vx=1.0 wz=0.0   |   40.0% |      +934.7 ± 1106.2 |   +0.7598 ± 1.4855 |   +2.1156 ± 0.4825 | 0.5686 ± 0.3208 | 0.7683 ± 0.2134 |
| 2×DR     | vx=0.5 wz=1.0   |   30.0% |       +530.7 ± 656.1 |   +0.7317 ± 1.5303 |   +2.2939 ± 0.3089 | 0.5865 ± 0.2881 | 0.6112 ± 0.2821 |
| 2×DR+EC  | vx=0.5 wz=0.0   |   46.7% |     +1342.7 ± 1388.2 |   +1.2951 ± 1.7695 |   +2.6040 ± 0.2318 | 0.7645 ± 0.2458 | 0.8321 ± 0.1772 |
| 2×DR+EC  | vx=1.0 wz=0.0   |   33.3% |       +679.2 ± 837.0 |   +0.7027 ± 1.8968 |   +2.2885 ± 0.2227 | 0.6183 ± 0.3314 | 0.7629 ± 0.2070 |
| 2×DR+EC  | vx=0.5 wz=1.0   |   36.7% |      +882.3 ± 1064.1 |   +1.3857 ± 1.4230 |   +2.5308 ± 0.2033 | 0.7678 ± 0.2178 | 0.6888 ± 0.2604 |

## MuJoCo (sim2sim) — Per Condition (deduped)

| Ext-force cap | Vel cmd | MJ surv 1×DR | MJ surv 2×DR | MJ RMSE 1×DR | MJ RMSE 2×DR | MJ reward 1×DR | MJ reward 2×DR |
|---|---|---:|---:|---:|---:|---:|---:|
| off      | vx=0.5 wz=0.0   |     100.0% |      80.0% |      0.084 |      0.166 |     9932.4 ±   119.7 |     7051.0 ±  3375.1 |
| off      | vx=1.0 wz=0.0   |     100.0% |      46.7% |      0.095 |      0.428 |     8392.6 ±   362.8 |     2373.1 ±  4868.9 |
| off      | vx=0.5 wz=1.0   |     100.0% |      63.3% |      0.100 |      0.175 |     9102.0 ±   444.1 |     5795.8 ±  4435.8 |
| EC=20N   | vx=0.5 wz=0.0   |     100.0% |      80.0% |      0.084 |      0.166 |     9932.4 ±   119.7 |     7051.0 ±  3375.1 |
| EC=20N   | vx=1.0 wz=0.0   |     100.0% |      46.7% |      0.095 |      0.428 |     8392.6 ±   362.8 |     2373.1 ±  4868.9 |
| EC=20N   | vx=0.5 wz=1.0   |     100.0% |      63.3% |      0.100 |      0.175 |     9102.0 ±   444.1 |     5795.8 ±  4435.8 |

## Rough Field (5×4 tiles, 2-5 cm bumps) — 4-Model Comparison

| Model | Survival | Cum. reward | Rew/step | Lin track |
|---|---:|---:|---:|---:|
| MLP Baseline   |   20.0% |      +1211.3 ± 727.9 |   +1.9374 ± 0.6462 | 0.8277 ± 0.1303 |
| TXL (older)    |   36.7% |       +840.8 ± 823.0 |   +1.6174 ± 1.0867 | 0.8070 ± 0.1667 |
| TXL-Random     |   13.3% |     +1203.2 ± 1035.0 |   +1.8341 ± 0.9869 | 0.8063 ± 0.2000 |
| TXL (latest)   |    6.7% |       +280.2 ± 394.8 |   +0.7539 ± 1.3666 | 0.7088 ± 0.2084 |

### Survival: Trial-1 vs Per-trial avg vs Last-trial reached vs Full episode

Cold-start cost is in **Trial-1**.  Reliability *given the policy has adapted* is in **Per-trial avg** and **Last-trial reached**.  **Full episode** requires surviving every trial in the run (TXL: ~5-13 trials, MLP: 1 trial of 20s).

| Model | Trial-1 survival | Per-trial avg | Last-trial reached | Full-episode success |
|---|---:|---:|---:|---:|
| MLP Baseline   |          20.0% |       20.0% |            20.0% |               20.0% |
| TXL (older)    |          76.6% |       85.7% |            88.9% |               36.7% |
| TXL-Random     |          52.4% |       79.8% |           100.0% |               13.3% |
| TXL (latest)   |          45.0% |       52.5% |            60.0% |                6.7% |

### Last-Trial Performance (the fully-adapted state)

**Unconditional** = average across all 30 episodes (failed last trials = 0).  **Conditional** = average only over survivors (true adapted performance).

| Model | Last-trial survival | Last-trial r/s (uncond.) | Last-trial r/s (cond.) | N survivors |
|---|---:|---:|---:|---:|
| MLP Baseline   |     20.0% |     +1.9374 ± 0.6462 |     +2.2552 ± 0.2920 |          6 |
| TXL (older)    |     36.7% |     +1.4040 ± 1.0473 |     +2.4012 ± 0.1952 |         11 |
| TXL-Random     |     13.3% |     +1.8164 ± 0.9784 |     +2.5031 ± 0.0906 |          4 |
| TXL (latest)   |      6.7% |     +0.5651 ± 1.2557 |     +2.4448 ± 0.0731 |          2 |

### Adaptation: Trial-1 vs All-trial avg vs Last-trial (rew/step)

If TXL adapts via KV cache, **Last** > **Trial-1**.  If it generalizes well, **Last** approaches or beats the **MLP baseline** column.

| Model | Trial-1 r/s | All-trial avg r/s | Last-trial r/s (cond.) | Adapt. gain (Last − Trial1) |
|---|---:|---:|---:|---:|
| MLP Baseline   |    +1.9374 |          +1.9374 |              +1.9374 |                  0.000 |
| TXL (older)    |     2.3582 |          +1.6174 |              +2.4012 |                +0.0430 |
| TXL-Random     |     2.3925 |          +1.8341 |              +2.5031 |                +0.1106 |
| TXL (latest)   |     2.3921 |          +0.7539 |              +2.4448 |                +0.0527 |

## MuJoCo Rough Field — 4 Models × 2 Terrain Levels

Each scene has a flat 1 m platform at origin (safe spawn) surrounded by uniform random bumps.  1×DR and 2×DR refer to the domain-randomisation scale applied on top of the rough terrain.

| Terrain | Model | Surv 1×DR | Surv 2×DR | RMSE 1×DR | RMSE 2×DR | Reward 1×DR | Reward 2×DR |
|---|---|---:|---:|---:|---:|---:|---:|
| LOW (2-5cm)    | MLP Baseline   |   100.0% |    96.7% |    0.094 |    0.209 |   9938.0 ±   245.6 |   7038.1 ±  2397.1 |
| LOW (2-5cm)    | TXL (older)    |    96.7% |    60.0% |    0.111 |    0.199 |   9481.7 ±  1803.2 |   6578.7 ±  3527.5 |
| LOW (2-5cm)    | TXL-Random     |    96.7% |    73.3% |    0.115 |    0.186 |   9865.4 ±   659.8 |   7089.4 ±  3099.9 |
| LOW (2-5cm)    | TXL (latest)   |    83.3% |    56.7% |    0.123 |    0.180 |   8797.2 ±  2418.5 |   6761.1 ±  2926.5 |
| HIGH (5-10cm)  | MLP Baseline   |    83.3% |    73.3% |    0.309 |    0.369 |   3554.4 ±  2425.1 |   2628.2 ±  2308.4 |
| HIGH (5-10cm)  | TXL (older)    |    10.0% |    33.3% |    0.309 |    0.339 |   1126.7 ±  1388.4 |    511.5 ±  1869.0 |
| HIGH (5-10cm)  | TXL-Random     |    26.7% |    30.0% |    0.340 |    0.352 |    978.1 ±  1201.0 |   1188.2 ±  1583.4 |
| HIGH (5-10cm)  | TXL (latest)   |    30.0% |    30.0% |    0.307 |    0.346 |    300.6 ±  1625.5 |    538.8 ±  2313.7 |

## Legend

- **1×DR** — training-distribution DR ranges
- **2×DR** — 2× amplified DR (OOD)
- **2×DR+EC** — 2× DR with ext-force capped at 20 N
- **vel** — commanded body velocities (vx [m/s], wz [rad/s])
- **Cond. last r/s** — last-trial reward/step on surviving episodes (true adapted performance)
- **MJ surv** — episode-survival% in MuJoCo at the given DR scale
