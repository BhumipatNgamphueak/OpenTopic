"""
Sim2Sim — Deploy Isaac Lab GO2 policy (OpenTopic) in MuJoCo with OOD DR evaluation.

Supports Baseline (MLP) and TXL (Transformer-XL) checkpoints.
Domain randomisation is applied per-episode at a configurable scale
(1.0 = training range, 2.0 = OOD×2) matching velocity_env_cfg.py.

Observation spaces:
  Baseline: 48-dim  [lin_vel(3) + ang_vel×0.2(3) + gravity(3) + cmd(3)
                     + jpos_rel(12) + jvel×0.05(12) + last_action(12)]
  TXL:      50-dim  [same 48 + trial_boundary(1) + trial_progress(1)]

Physics: MuJoCo at 200 Hz (dt=0.005), decimated ×4 to 50 Hz policy step (0.020 s),
exactly matching Isaac Lab sim.dt=0.005 × decimation=4.
Actuator: Go2HV torque-speed curve (Y1=20.2 N·m, Y2=23.4 N·m, X1=13.5 rad/s, X2=30 rad/s).

Usage:
    python scripts/sim2sim/sim2sim_go2.py \\
        --method baseline \\
        --checkpoint logs/rsl_rl/unitree_go2_velocity_baseline/model_19999.pt \\
        --dr_scale 1.0 --num_episodes 20 --seed 42

    python scripts/sim2sim/sim2sim_go2.py \\
        --method txl \\
        --checkpoint logs/rsl_rl/unitree_go2_velocity_txl/model_19999.pt \\
        --dr_scale 1.0 --num_episodes 20 --num_trials 5 --trial_length_s 15.0 --render
"""

import argparse
import collections
import os
import sys
import numpy as np
import torch
import mujoco
import mujoco.viewer

try:
    import imageio
    import cv2 as _cv
    HAS_VIDEO = True
except ImportError:
    HAS_VIDEO = False

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Default scene XML: look for a local mujoco_menagerie, fall back to CTS project.
_LOCAL_SCENE = os.path.join(PROJECT_ROOT, "mujoco_menagerie", "unitree_go2", "scene.xml")
_CTS_SCENE   = os.path.join(
    os.path.dirname(PROJECT_ROOT),
    "t_s_policy", "cts_rma_project", "mujoco_menagerie", "unitree_go2", "scene.xml",
)
SCENE_XML = _LOCAL_SCENE if os.path.exists(_LOCAL_SCENE) else _CTS_SCENE

# TXL module lives inside the unitree_rl_lab source tree.
sys.path.insert(0, os.path.join(PROJECT_ROOT, "unitree_rl_lab", "source", "unitree_rl_lab"))

# ── Robot constants ───────────────────────────────────────────────────────────
# Isaac Lab internal joint ordering confirmed from deploy.yaml joint_ids_map.
# Isaac Lab groups by joint TYPE, not by leg:
#   [all hips: FL FR RL RR] [all thighs: FL FR RL RR] [all calves: FL FR RL RR]
# This is the order the policy sees in observations and outputs actions.
ISAAC_JOINT_NAMES = [
    "FL_hip_joint",   "FR_hip_joint",   "RL_hip_joint",   "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint",  "FR_calf_joint",  "RL_calf_joint",  "RR_calf_joint",
]

# DEFAULT_JOINT_POS is in MuJoCo per-leg order (FL/FR/RL/RR, hip/thigh/calf per leg).
# Used as the reference subtracted from MuJoCo qpos before permuting to IL order.
DEFAULT_JOINT_POS = np.array([
     0.1,  0.8, -1.5,   # FL: hip, thigh, calf
    -0.1,  0.8, -1.5,   # FR: hip, thigh, calf
     0.1,  1.0, -1.5,   # RL: hip, thigh, calf
    -0.1,  1.0, -1.5,   # RR: hip, thigh, calf
], dtype=np.float64)

# PD gains — Isaac Lab DCMotorCfg: stiffness=25, damping=0.5
KP_NOM       = 25.0
KD_NOM       =  0.5
ACTION_SCALE =  0.25   # matches DelayedJointPositionActionCfg scale

# Go2HV torque-speed curve (UnitreeActuatorCfg_Go2HV).
# Torque limit is velocity-dependent: full torque below X1, linear drop to zero at X2.
# Y1 = same direction as velocity, Y2 = opposite direction (braking, higher limit).
GO2HV_Y1 = 20.2   # N·m  — peak torque (force same direction as velocity)
GO2HV_Y2 = 23.4   # N·m  — peak torque (force opposite to velocity / braking)
GO2HV_X1 = 13.5   # rad/s — knee: full torque below this speed
GO2HV_X2 = 30.0   # rad/s — no-load: torque drops to zero at this speed

# Physics: match Isaac Lab exactly — sim.dt=0.005 × decimation=4 = 0.020 s policy step.
PHYSICS_DT  = 0.005   # 200 Hz — matches Isaac Lab sim.dt
DECIMATION  = 4       # policy at 50 Hz (0.020 s / step)
POLICY_DT   = PHYSICS_DT * DECIMATION   # 0.020 s

MAX_EPISODE_S   = 20.0   # [s] default single-trial length

FLOOR_GEOM_ID:        int = -1
BASE_BODY_ID:         int = -1
FOOT_GEOM_IDS:        list[int] = []
ALL_COLLISION_GEOM_IDS: list[int] = []   # all robot collision geoms (group=3)
LEG_BODY_IDS: list[list[int]] = []


def init_model_ids(m: mujoco.MjModel):
    """Resolve body and geom IDs from the MuJoCo model by name."""
    global FLOOR_GEOM_ID, BASE_BODY_ID, FOOT_GEOM_IDS, ALL_COLLISION_GEOM_IDS, LEG_BODY_IDS

    FLOOR_GEOM_ID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    if FLOOR_GEOM_ID < 0:
        raise RuntimeError("Geom 'floor' not found in MuJoCo model.")

    BASE_BODY_ID = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
    if BASE_BODY_ID < 0:
        raise RuntimeError("Body 'base' not found in MuJoCo model.")

    FOOT_GEOM_IDS = []
    for name in ("FL", "FR", "RL", "RR"):
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
        if gid < 0:
            raise RuntimeError(f"Foot geom '{name}' not found in MuJoCo model.")
        FOOT_GEOM_IDS.append(gid)

    # All robot collision geoms: group=3 in go2.xml (excludes visual group=2 and floor group=0).
    # Isaac Lab randomizes friction on body_names=".*" (all bodies), so we match by
    # applying friction DR to every collision-class geom.
    ALL_COLLISION_GEOM_IDS = [i for i in range(m.ngeom) if int(m.geom_group[i]) == 3]

    LEG_BODY_IDS = []
    for prefix in ("FL", "FR", "RL", "RR"):
        ids = []
        for part in ("hip", "thigh", "calf"):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{prefix}_{part}")
            if bid < 0:
                raise RuntimeError(f"Body '{prefix}_{part}' not found in MuJoCo model.")
            ids.append(bid)
        LEG_BODY_IDS.append(ids)

    print(f"[ids] floor_geom={FLOOR_GEOM_ID}  base_body={BASE_BODY_ID}")
    print(f"[ids] foot geoms : FL={FOOT_GEOM_IDS[0]} FR={FOOT_GEOM_IDS[1]} "
          f"RL={FOOT_GEOM_IDS[2]} RR={FOOT_GEOM_IDS[3]}")
    print(f"[ids] collision geoms ({len(ALL_COLLISION_GEOM_IDS)} total, includes feet)")
    print(f"[ids] leg bodies : {LEG_BODY_IDS}")


# ── DR training ranges (from velocity_env_cfg.py) ────────────────────────────
# friction      : static_friction_range = (0.5, 1.5)  — lo_clip=0.10 matches Isaac Lab OOD configs
# mass_scale    : mass_distribution_params = (0.9, 1.1) [multiplicative scale on base]
# inertia_scale : scale_range = (0.8, 1.2) [independent of mass, base body only]
# kp_scale      : stiffness_distribution_params = (0.85, 1.15)
# kd_scale      : damping_distribution_params = (0.80, 1.20)
# com_offset_m  : ±0.05 m per axis on base COM
# delay_steps   : 0.5–2.5 policy steps — matches Isaac Lab delay_distribution_params=(0.5,2.5)
# ext_force_n   : ±20 N per axis on base, mode=reset (fixed per episode) — Isaac base_external_force_torque
# ext_torque_nm : ±1 Nm per axis on base, mode=reset
# push_vel_ms   : ±0.5 m/s added to base qvel, mode=interval 5–10 s — Isaac push_robot
_TRAIN = {
    "friction":       (0.50, 1.50),
    "mass_scale":     (0.90, 1.10),
    "inertia_scale":  (0.80, 1.20),
    "kp_scale":       (0.85, 1.15),
    "kd_scale":       (0.80, 1.20),
    "com_offset_m":   (-0.05, 0.05),
    "delay_steps":    (0.5,   2.5),    # was (1.0, 2.0); now matches Isaac Lab [0.5, 2.5]
    "ext_force_n":    (-20.0, 20.0),   # N/axis on base body, fixed per episode
    "ext_torque_nm":  (-1.0,  1.0),    # Nm/axis on base body, fixed per episode
    "push_vel_ms":    (-0.5,  0.5),    # m/s impulse per axis, applied at intervals
}


def _ood_range(lo, hi, s, lo_clip=None, hi_clip=None):
    c  = (lo + hi) / 2.0
    h  = (hi - lo) / 2.0 * s
    lo2 = c - h if lo_clip is None else max(c - h, lo_clip)
    hi2 = c + h if hi_clip is None else min(c + h, hi_clip)
    return (lo2, hi2)


def compute_dr_ranges(scale: float, ext_force_cap_n: float = None) -> dict:
    ranges = {
        "friction":      _ood_range(*_TRAIN["friction"],      scale, lo_clip=0.10),
        "mass_scale":    _ood_range(*_TRAIN["mass_scale"],    scale, lo_clip=0.10),
        "inertia_scale": _ood_range(*_TRAIN["inertia_scale"], scale, lo_clip=0.10),
        "kp_scale":      _ood_range(*_TRAIN["kp_scale"],      scale, lo_clip=0.10),
        "kd_scale":      _ood_range(*_TRAIN["kd_scale"],      scale, lo_clip=0.10),
        "com_offset_m":  _ood_range(*_TRAIN["com_offset_m"],  scale),
        # delay_steps is NOT scaled with DR — Isaac OOD configs leave
        # min_delay=1 / max_delay=2 unchanged from training, so the MuJoCo
        # OOD condition keeps the same {1, 2}-step delay distribution.
        "delay_steps":   _TRAIN["delay_steps"],
        "ext_force_n":   _ood_range(*_TRAIN["ext_force_n"],   scale),
        "ext_torque_nm": _ood_range(*_TRAIN["ext_torque_nm"], scale),
        "push_vel_ms":   _ood_range(*_TRAIN["push_vel_ms"],   scale),
    }
    if ext_force_cap_n is not None:
        ranges["ext_force_n"] = (-abs(ext_force_cap_n), abs(ext_force_cap_n))
    return ranges


def print_dr_table(scale: float):
    ranges = compute_dr_ranges(scale)
    print(f"\nDR ranges at scale={scale:.1f}x:")
    print(f"  {'Parameter':<18} {'Train range':<24} {'OOD range'}")
    print(f"  {'-'*18} {'-'*24} {'-'*22}")
    for k, (tlo, thi) in _TRAIN.items():
        olo, ohi = ranges[k]
        print(f"  {k:<18} [{tlo:>6.2f}, {thi:>6.2f}]         [{olo:>6.2f}, {ohi:>6.2f}]")
    print()


# ── Physics matching ─────────────────────────────────────────────────────────

def fix_model_physics(m: mujoco.MjModel):
    """
    Align MuJoCo physics with Isaac Lab / Unitree GO2 training config.

    Changes vs stock menagerie go2.xml:

    1. Physics timestep = 0.005 s (200 Hz) with DECIMATION=4 → 50 Hz policy.
       Exactly matches Isaac Lab sim.dt=0.005 × decimation=4 = 0.020 s.

    2. IMPLICITFAST integrator — couples PD and contact forces in the same
       constraint solve (same as PhysX's implicit PD). Needed so PD target
       forces and contact normal forces interact correctly.

    3. impratio=100 — already in go2.xml; confirmed here. Prevents foot slip.

    4. Joint passive damping = 0.0 — the PD damping (Kd=0.5) handles all
       joint resistance. The XML default damping=2 would double-damp the joints.

    5. Joint frictionloss = 0.01 — matches UNITREE_GO2_CFG actuator friction=0.01
       (maps to set_dof_friction_coefficients in PhysX → dof_frictionloss in MuJoCo).
       go2.xml default frictionloss=0.2 would be 20× too high.

    6. Joint armature = 0.01 kg·m² — matches Go2HV USD default; go2.xml already
       has this as default, confirmed/kept.

    7. Foot geoms: condim=6 kept (already in go2.xml). solimp/solref NOT overridden —
       go2.xml has tuned solimp="0.015 1 0.022" for near-rigid foot contacts.

    8. Actuators: implicit position PD, tau = Kp*(q_des-q) - Kd*qdot solved inside
       constraint solver. Torque limits are updated per-step via update_torque_speed_limits()
       to implement the Go2HV velocity-dependent torque-speed curve.
    """
    m.opt.timestep   = PHYSICS_DT
    m.opt.impratio   = 100
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # DOF layout: 0-5 = free joint (tx,ty,tz,rx,ry,rz), 6-17 = 12 leg joints
    m.dof_damping[6:18]      = 0.0    # PD Kd handles damping; kill passive joint damping
    m.dof_frictionloss[6:18] = 0.01  # matches friction=0.01 in UNITREE_GO2_CFG actuator
    m.dof_armature[6:18]     = 0.01  # matches Go2HV USD default

    # Keep go2.xml's tuned foot solimp/solref ("0.015 1 0.022" → near-rigid contacts).
    # Only ensure condim=6 for full 6D friction cone on feet.
    for fid in FOOT_GEOM_IDS:
        m.geom_condim[fid] = 6

    for i in range(m.nu):
        m.actuator_gaintype[i]    = mujoco.mjtGain.mjGAIN_FIXED
        m.actuator_gainprm[i, 0]  = KP_NOM
        m.actuator_biastype[i]    = mujoco.mjtBias.mjBIAS_AFFINE
        m.actuator_biasprm[i, 0]  = 0.0
        m.actuator_biasprm[i, 1]  = -KP_NOM
        m.actuator_biasprm[i, 2]  = -KD_NOM
        m.actuator_forcelimited[i] = True
        # Initial nominal forcerange; updated per-step by update_torque_speed_limits().
        m.actuator_forcerange[i]   = [-GO2HV_Y2, GO2HV_Y1]

    print(f"[physics] timestep={m.opt.timestep*1000:.1f}ms  integrator=IMPLICITFAST  "
          f"impratio={m.opt.impratio}  damping=0  armature=0.01  "
          f"actuators=go2hv_pd(Kp={KP_NOM},Kd={KD_NOM},Y1={GO2HV_Y1},Y2={GO2HV_Y2})")


# ── Torque-speed curve (Go2HV) ────────────────────────────────────────────────

def _go2hv_forcerange(vel: float) -> tuple[float, float]:
    """Return (lower, upper) force limits for one joint at velocity `vel`.

    Implements UnitreeActuatorCfg_Go2HV._clip_effort():
    - Full torque below X1 rad/s.
    - Linear drop from Yn to zero between X1 and X2.
    - Y1 caps force in the same direction as motion (accelerating).
    - Y2 caps force opposite to motion (braking) — Y2 > Y1.
    MuJoCo forcerange[lower, upper] allows asymmetric positive/negative limits.
    """
    abs_vel = abs(vel)
    if abs_vel >= GO2HV_X2:
        y1_eff = y2_eff = 0.0
    elif abs_vel >= GO2HV_X1:
        k = (abs_vel - GO2HV_X1) / (GO2HV_X2 - GO2HV_X1)
        y1_eff = GO2HV_Y1 * (1.0 - k)
        y2_eff = GO2HV_Y2 * (1.0 - k)
    else:
        y1_eff = GO2HV_Y1
        y2_eff = GO2HV_Y2

    # For positive velocity: same-dir = positive force (limit Y1), braking = negative (limit Y2).
    # For negative velocity: swap — same-dir = negative force (limit Y1), braking = positive (Y2).
    if vel >= 0.0:
        return (-y2_eff, y1_eff)
    else:
        return (-y1_eff, y2_eff)


def update_torque_speed_limits(m: mujoco.MjModel, d: mujoco.MjData):
    """Update actuator forcerange from current joint velocities (Go2HV torque-speed curve).

    Called every physics substep so the torque limit tracks velocity accurately.
    Actuator ordering matches DOF indices 6..17 (one actuator per leg joint).
    """
    for i in range(m.nu):
        vel = float(d.qvel[6 + i])
        lo, hi = _go2hv_forcerange(vel)
        m.actuator_forcerange[i, 0] = lo
        m.actuator_forcerange[i, 1] = hi


# ── Spawn height ──────────────────────────────────────────────────────────────

def compute_spawn_height(m: mujoco.MjModel, d: mujoco.MjData) -> float:
    """Set base z so the lowest foot sphere just touches the floor (no penetration)."""
    test_z = 1.0
    mujoco.mj_resetData(m, d)
    d.qpos[0:3]  = [0.0, 0.0, test_z]
    d.qpos[3]    = 1.0
    d.qpos[4:7]  = 0.0
    d.qpos[7:19] = DEFAULT_JOINT_POS
    mujoco.mj_kinematics(m, d)
    foot_zs    = [d.geom_xpos[fid, 2] for fid in FOOT_GEOM_IDS]
    foot_z_min = min(foot_zs)
    foot_z_max = max(foot_zs)
    foot_radius = float(m.geom_size[FOOT_GEOM_IDS[0], 0])
    height = float(test_z - foot_z_min + foot_radius)
    print(f"[spawn] foot_z: min={foot_z_min:.4f} max={foot_z_max:.4f}  "
          f"radius={foot_radius:.4f}  SPAWN_HEIGHT={height:.4f} m")
    return height


# ── Joint order verification ──────────────────────────────────────────────────

def verify_joint_order(m: mujoco.MjModel) -> np.ndarray:
    """Return permutation mapping Isaac Lab joint order → MuJoCo actuator order."""
    mj_names = [
        mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        for i in range(m.nu)
    ]
    mj_stripped = [n + "_joint" for n in mj_names]

    print("Joint order verification (Isaac Lab → MuJoCo):")
    print(f"  {'Idx':<4} {'Isaac Lab joint':<22} {'MuJoCo actuator':<20} Match")
    print(f"  {'-'*4} {'-'*22} {'-'*20} -----")
    perm, ok = [], True
    for il_idx, il_name in enumerate(ISAAC_JOINT_NAMES):
        try:
            mj_idx = mj_stripped.index(il_name)
        except ValueError:
            print(f"  ERROR: Isaac Lab joint '{il_name}' not found in MuJoCo model!")
            ok = False
            mj_idx = il_idx
        perm.append(mj_idx)
        match = "✓" if mj_idx == il_idx else "REORDER"
        print(f"  {il_idx:<4} {il_name:<22} {mj_names[mj_idx]:<20} {match}")

    perm = np.array(perm, dtype=int)
    is_id = np.all(perm == np.arange(len(perm)))
    print(f"\n  Joint order: {'IDENTICAL' if is_id else 'REORDERING REQUIRED perm=' + str(perm)}\n")
    if not ok:
        raise RuntimeError("Joint name mismatch between Isaac Lab and MuJoCo model.")
    return perm


# ── DR application ────────────────────────────────────────────────────────────

class EpisodeDR:
    """Samples and applies one episode's DR parameters.

    Matches velocity_env_cfg.py EventCfg:
      - friction: applied to ALL collision geoms (body_names=".*" in Isaac Lab),
                  not just feet. Isaac Lab uses friction_combine_mode="multiply"
                  with floor static_friction=1.0, so effective range = DR value.
      - mass_scale: multiplicative scale on base body mass only (recompute_inertia=False)
      - inertia_scale: independent multiplicative scale on base body inertia
      - kp_scale / kd_scale: independent draws for stiffness / damping
      - com_offset: base COM shift in body frame (x,y,z each ±0.05 m)
      - delay_steps: integer action lag (1-2 policy steps at training scale)
    """

    def __init__(self, m: mujoco.MjModel, nominal_masses: np.ndarray, scale: float,
                 ext_force_cap_n: float = None):
        self.m = m
        self.nominal_masses   = nominal_masses.copy()
        self.nominal_inertia  = m.body_inertia.copy()
        self.nominal_ipos     = m.body_ipos.copy()
        # Store nominal friction for all collision geoms so we can restore them.
        self.nominal_geom_friction = {gid: float(m.geom_friction[gid, 0])
                                       for gid in ALL_COLLISION_GEOM_IDS}
        self.ranges = compute_dr_ranges(scale, ext_force_cap_n=ext_force_cap_n)

    def sample(self) -> dict:
        def uni(lo, hi): return float(np.random.uniform(lo, hi))
        r = self.ranges
        f_lo, f_hi = r["ext_force_n"]
        t_lo, t_hi = r["ext_torque_nm"]
        return {
            "friction":        uni(*r["friction"]),
            "mass_scale":      uni(*r["mass_scale"]),
            "inertia_scale":   uni(*r["inertia_scale"]),
            "kp_scale":        uni(*r["kp_scale"]),
            "kd_scale":        uni(*r["kd_scale"]),
            "com_offset":      np.array([uni(*r["com_offset_m"]) for _ in range(3)]),
            "delay_steps":     max(0, round(uni(*r["delay_steps"]))),
            "ext_force":       np.array([uni(f_lo, f_hi) for _ in range(3)]),
            "ext_torque":      np.array([uni(t_lo, t_hi) for _ in range(3)]),
            "push_vel_range":  r["push_vel_ms"],   # (lo, hi) tuple for PushScheduler
        }

    def apply(self, params: dict):
        m = self.m

        # Apply friction DR to all robot collision geoms (matches Isaac Lab body_names=".*").
        for gid in ALL_COLLISION_GEOM_IDS:
            m.geom_friction[gid, 0] = params["friction"]

        base_new = self.nominal_masses[BASE_BODY_ID] * params["mass_scale"]
        m.body_mass[BASE_BODY_ID]    = base_new
        # Inertia scaled independently (recompute_inertia=False in Isaac Lab)
        m.body_inertia[BASE_BODY_ID] = self.nominal_inertia[BASE_BODY_ID] * params["inertia_scale"]

        m.body_ipos[BASE_BODY_ID] = self.nominal_ipos[BASE_BODY_ID] + params["com_offset"]

        kp_eff = KP_NOM * params["kp_scale"]
        kd_eff = KD_NOM * params["kd_scale"]
        for i in range(m.nu):
            m.actuator_gainprm[i, 0] = kp_eff
            m.actuator_biasprm[i, 1] = -kp_eff
            m.actuator_biasprm[i, 2] = -kd_eff

    def reset_to_nominal(self):
        for i, mass in enumerate(self.nominal_masses):
            self.m.body_mass[i]    = mass
            self.m.body_inertia[i] = self.nominal_inertia[i]
        self.m.body_ipos[:] = self.nominal_ipos
        for gid, f0 in self.nominal_geom_friction.items():
            self.m.geom_friction[gid, 0] = f0
        for i in range(self.m.nu):
            self.m.actuator_gainprm[i, 0] = KP_NOM
            self.m.actuator_biasprm[i, 1] = -KP_NOM
            self.m.actuator_biasprm[i, 2] = -KD_NOM

    def apply_forces(self, d: mujoco.MjData, params: dict):
        """Apply constant external force/torque to the base (Isaac Lab mode='reset')."""
        d.xfrc_applied[BASE_BODY_ID, :3] = params["ext_force"]
        d.xfrc_applied[BASE_BODY_ID, 3:] = params["ext_torque"]

    def clear_forces(self, d: mujoco.MjData):
        """Zero out all external forces on the base body."""
        d.xfrc_applied[BASE_BODY_ID, :] = 0.0


# ── Push scheduler ────────────────────────────────────────────────────────────

PUSH_INTERVAL_S = (5.0, 10.0)   # seconds between push events (matches Isaac Lab push_robot)


class PushScheduler:
    """Random velocity impulses at random intervals matching Isaac Lab push_robot EventTerm.

    mode='interval': a random (x, y) velocity is added to the base qvel at intervals
    drawn uniformly from PUSH_INTERVAL_S. The per-push magnitude is drawn from vel_range.
    The scheduler tracks a global step count so it fires correctly across trials.
    """

    def __init__(self, vel_range: tuple):
        self.vel_range   = vel_range
        self._next_step  = self._sample_interval()

    def _sample_interval(self) -> int:
        lo = int(PUSH_INTERVAL_S[0] / POLICY_DT)
        hi = int(PUSH_INTERVAL_S[1] / POLICY_DT)
        return int(np.random.randint(lo, hi + 1))

    def step(self, d: mujoco.MjData, global_step: int):
        if global_step >= self._next_step:
            lo, hi = self.vel_range
            d.qvel[0] += float(np.random.uniform(lo, hi))
            d.qvel[1] += float(np.random.uniform(lo, hi))
            self._next_step = global_step + self._sample_interval()

    def reset_timer(self):
        self._next_step = self._sample_interval()


# ── Observation ───────────────────────────────────────────────────────────────

def get_foot_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """Binary contact flag per foot (FL, FR, RL, RR) via geom z-position."""
    contacts = np.zeros(4, dtype=np.float32)
    for fi, fgid in enumerate(FOOT_GEOM_IDS):
        foot_radius = float(m.geom_size[fgid, 0])
        if d.geom_xpos[fgid, 2] <= foot_radius + 0.003:
            contacts[fi] = 1.0
    return contacts


# ── Observation noise (matches Isaac Lab ObsTerm noise levels) ────────────────
# Applied in the raw (pre-scale) frame, mirroring Isaac Lab's
# ObservationManager.compute() order: func → noise → clip → scale → history.
# Values from velocity_env_cfg.py ObservationsCfg.PolicyCfg:
#   base_lin_vel       Unoise(±0.1)         applied to raw m/s
#   base_ang_vel       Unoise(±0.2)         applied to raw rad/s (then ×0.2)
#   projected_gravity  Unoise(±0.05)        applied to raw unit-vec
#   joint_pos_rel      Gnoise(σ=0.01)       applied to raw rad
#   joint_vel_rel      Unoise(±1.5)         applied to raw rad/s (then ×0.05)
OBS_NOISE_LIN_VEL_UNIFORM = 0.1
OBS_NOISE_ANG_VEL_UNIFORM = 0.2
OBS_NOISE_GRAVITY_UNIFORM = 0.05
OBS_NOISE_JPOS_GAUSSIAN_STD = 0.01
OBS_NOISE_JVEL_UNIFORM = 1.5


def get_obs_baseline(d: mujoco.MjData, vel_cmd: np.ndarray,
                     joint_perm: np.ndarray,
                     last_action: np.ndarray,
                     apply_obs_noise: bool = False) -> np.ndarray:
    """
    48-dim baseline observation (no trial signals):
      [0:3)   base_lin_vel       (body frame, m/s)
      [3:6)   base_ang_vel × 0.2 (body frame, rad/s scaled)
      [6:9)   projected_gravity  (unit vector, body frame)
      [9:12)  velocity_commands  (vx, vy, wz)
      [12:24) joint_pos_rel      (12, relative to DEFAULT_JOINT_POS, rad)
      [24:36) joint_vel × 0.05   (12, rad/s scaled)
      [36:48) last_action        (12, previous policy output)

    ``apply_obs_noise=True`` injects the same Unoise / Gnoise that Isaac
    Lab applies at every step (also at eval — RobotPlayEnvCfg does not
    disable observation noise).  Add noise in the RAW frame so it scales
    consistently with the scaled obs (ang_vel × 0.2, joint_vel × 0.05).
    """
    R = d.xmat[BASE_BODY_ID].reshape(3, 3)

    q_joints    = d.qpos[7:19]
    qdot_joints = d.qvel[6:18]

<<<<<<< HEAD
    lin_vel_b_raw = R.T @ d.qvel[0:3]
    ang_vel_b_raw = R.T @ d.qvel[3:6]
    gravity_b     = R.T @ np.array([0.0, 0.0, -1.0])
    joint_pos_r   = (q_joints - DEFAULT_JOINT_POS)[joint_perm]
    joint_vel_raw = qdot_joints[joint_perm]

    if apply_obs_noise:
        lin_vel_b_raw = lin_vel_b_raw + np.random.uniform(
            -OBS_NOISE_LIN_VEL_UNIFORM, OBS_NOISE_LIN_VEL_UNIFORM, 3)
        ang_vel_b_raw = ang_vel_b_raw + np.random.uniform(
            -OBS_NOISE_ANG_VEL_UNIFORM, OBS_NOISE_ANG_VEL_UNIFORM, 3)
        gravity_b     = gravity_b + np.random.uniform(
            -OBS_NOISE_GRAVITY_UNIFORM, OBS_NOISE_GRAVITY_UNIFORM, 3)
        joint_pos_r   = joint_pos_r + np.random.normal(
            0.0, OBS_NOISE_JPOS_GAUSSIAN_STD, 12)
        joint_vel_raw = joint_vel_raw + np.random.uniform(
            -OBS_NOISE_JVEL_UNIFORM, OBS_NOISE_JVEL_UNIFORM, 12)

    ang_vel_b   = 0.2  * ang_vel_b_raw
    joint_vel_r = 0.05 * joint_vel_raw
=======
    lin_vel_b   = R.T @ d.qvel[0:3]
    ang_vel_b   = 0.2 * d.qvel[3:6]
    gravity_b   = R.T @ np.array([0.0, 0.0, -1.0])
    joint_pos_r = (q_joints - DEFAULT_JOINT_POS)[joint_perm]
    joint_vel_r = 0.05 * qdot_joints[joint_perm]
>>>>>>> parent of 771ca2b (update)

    return np.concatenate([
        lin_vel_b_raw, ang_vel_b, gravity_b, vel_cmd,
        joint_pos_r, joint_vel_r, last_action,
    ]).astype(np.float32)


def get_obs_txl(d: mujoco.MjData, vel_cmd: np.ndarray,
                joint_perm: np.ndarray,
                last_action: np.ndarray,
                step_in_trial: int, trial_max_steps: int,
                is_trial_boundary: bool = False,
                apply_obs_noise: bool = False) -> np.ndarray:
    """
    50-dim TXL observation (48 baseline + 2 trial signals):
      [0:48)  same as get_obs_baseline
      [48]    trial_boundary  (1.0 at first step of each new trial, else 0.0)
      [49]    trial_progress  (step_in_trial / trial_max_steps, 0..1)

    See ``get_obs_baseline`` for ``apply_obs_noise`` semantics.  Trial
    flags are not noised (Isaac clip=(0, 1) with no Unoise/Gnoise).
    """
    obs48 = get_obs_baseline(d, vel_cmd, joint_perm, last_action,
                             apply_obs_noise=apply_obs_noise)
    trial_boundary = 1.0 if is_trial_boundary else 0.0
    trial_progress = float(step_in_trial) / float(max(trial_max_steps, 1))
    return np.concatenate([obs48, [trial_boundary, trial_progress]]).astype(np.float32)


# ── Control ───────────────────────────────────────────────────────────────────

def compute_target_q(action: np.ndarray, inv_joint_perm: np.ndarray) -> np.ndarray:
    """Convert policy action → joint position target for implicit PD actuators.

    action         : policy output in Isaac Lab joint order (IL order).
    inv_joint_perm : inv_joint_perm[mj_idx] = il_idx  (MuJoCo → IL mapping).
                     Computed as np.argsort(joint_perm) from verify_joint_order.

    Result is in MuJoCo actuator order, ready for d.ctrl[:].
    """
    return DEFAULT_JOINT_POS + action[inv_joint_perm] * ACTION_SCALE


# ── Reward ────────────────────────────────────────────────────────────────────

class RewardState:
    def __init__(self):
        self.prev_action   = np.zeros(12, dtype=np.float64)
        self.foot_air_time = np.zeros(4,  dtype=np.float64)
        self.foot_con_time = np.zeros(4,  dtype=np.float64)
        self.in_contact    = np.zeros(4,  dtype=bool)

    def reset(self):
        self.prev_action[:]   = 0.0
        self.foot_air_time[:] = 0.0
        self.foot_con_time[:] = 0.0
        self.in_contact[:]    = False


def compute_step_reward(
    m: mujoco.MjModel, d: mujoco.MjData,
    vel_cmd: np.ndarray,
    action_np: np.ndarray,
    tau: np.ndarray,
    rs: RewardState,
) -> float:
    """
    Per-step reward matching velocity_env_cfg.py RewardsCfg.

    Term                   | Weight   | Notes
    -----------------------|----------|----------------------------------
    alive                  | +1.0     | constant per surviving step
    track_lin_vel_xy       | +1.5     | exponential tracking
    track_ang_vel_z        | +0.75    | exponential tracking
    feet_air_time          | +0.1     | threshold=0.5 s
    base_linear_velocity   | -2.0     | lin_vel_z_l2
    base_angular_velocity  | -0.05    | ang_vel_xy_l2
    joint_vel              | -0.001   | joint_vel_l2
    joint_acc              | -2.5e-7  | joint_acc_l2
    joint_torques          | -2e-4    | joint_torques_l2
    action_rate            | -0.1     | action_rate_l2
    dof_pos_limits         | -10.0    | soft limits 5% inset
    energy                 | -2e-5    | |tau × qdot|
    flat_orientation_l2    | -2.5     | gravity xy in body frame
    joint_pos              | -0.7     | stand_still_scale=5, threshold=0.3
    feet_slide             | -0.1     | foot body vel when in contact
    air_time_variance      | -1.0     | variance of air/contact timers
    undesired_contacts     | -1.0     | hip + thigh body contact
    """
    R         = d.xmat[BASE_BODY_ID].reshape(3, 3)
    lin_vel_b = R.T @ d.qvel[0:3]
    ang_vel_b = d.qvel[3:6]
    gravity_b = R.T @ np.array([0.0, 0.0, -1.0])
    joint_pos = d.qpos[7:19]
    joint_vel = d.qvel[6:18]
    joint_acc = d.qacc[6:18]
    contact   = get_foot_contacts(m, d)

    # ── alive ─────────────────────────────────────────────────────────────────
    r_alive = 1.0

    # ── tracking ──────────────────────────────────────────────────────────────
    r_lin = 1.5  * np.exp(-((lin_vel_b[0] - vel_cmd[0])**2
                             + (lin_vel_b[1] - vel_cmd[1])**2) / 0.25)
    r_ang = 0.75 * np.exp(-(ang_vel_b[2] - vel_cmd[2])**2 / 0.25)

    # ── feet_air_time (+0.1, threshold=0.5 s) ─────────────────────────────────
    r_air  = 0.0
    cmd_xy = float(np.linalg.norm(vel_cmd[:2]))
    for fi in range(4):
        now = contact[fi] > 0.5
        was = rs.in_contact[fi]
        if now:
            if not was and cmd_xy > 0.1:
                r_air += (rs.foot_air_time[fi] - 0.5)
            rs.foot_air_time[fi]  = 0.0
            rs.foot_con_time[fi] += POLICY_DT
        else:
            if was:
                rs.foot_con_time[fi] = 0.0
            rs.foot_air_time[fi] += POLICY_DT
        rs.in_contact[fi] = now
    r_air *= 0.1

    # ── base penalties ────────────────────────────────────────────────────────
    r_vz  = -2.0  * float(lin_vel_b[2]**2)
    r_wxy = -0.05 * float(ang_vel_b[0]**2 + ang_vel_b[1]**2)

    # ── joint penalties ───────────────────────────────────────────────────────
    r_jvel = -0.001  * float(np.sum(joint_vel**2))
    r_jacc = -2.5e-7 * float(np.sum(joint_acc**2))
    r_tau  = -2e-4   * float(np.sum(tau**2))
    r_act  = -0.1    * float(np.sum((action_np - rs.prev_action)**2))
    rs.prev_action[:] = action_np

    # ── dof_pos_limits (-10.0) — 5% soft inset from hard limits ───────────────
    jlo = m.jnt_range[1:13, 0]
    jhi = m.jnt_range[1:13, 1]
    mg  = 0.05 * (jhi - jlo)
    out = np.maximum(0.0, (jlo + mg) - joint_pos) + np.maximum(0.0, joint_pos - (jhi - mg))
    r_lim = -10.0 * float(np.sum(out))

    # ── energy (-2e-5, |tau × qdot|) ──────────────────────────────────────────
    r_eng = -2e-5 * float(np.sum(np.abs(tau) * np.abs(joint_vel)))

    # ── flat_orientation_l2 (-2.5) ────────────────────────────────────────────
    r_flat = -2.5 * float(np.sum(gravity_b[:2]**2))

    # ── joint_pos penalty (-0.7, stand_still_scale=5, velocity_threshold=0.3) ─
    cmd_n    = float(np.linalg.norm(vel_cmd))
    body_vxy = float(np.linalg.norm(lin_vel_b[:2]))
    jdev     = float(np.linalg.norm(joint_pos - DEFAULT_JOINT_POS))
    scale    = 1.0 if (cmd_n > 0.0 or body_vxy > 0.3) else 5.0
    r_jpos   = -0.7 * scale * jdev

    # ── feet_slide (-0.1) ─────────────────────────────────────────────────────
    r_slide = 0.0
    for fi in range(4):
        if contact[fi] > 0.5:
            bid = LEG_BODY_IDS[fi][2]   # calf body
            r_slide -= 0.1 * float(np.linalg.norm(d.cvel[bid, 3:5]))

    # ── air_time_variance (-1.0) ──────────────────────────────────────────────
    ca    = np.clip(rs.foot_air_time, 0, 0.5)
    cc    = np.clip(rs.foot_con_time, 0, 0.5)
    r_var = -1.0 * (float(np.var(ca)) + float(np.var(cc)))

    # ── undesired_contacts (-1.0, hip+thigh only) ─────────────────────────────
    r_unc = 0.0
    for fi in range(4):
        for part in range(2):   # 0=hip, 1=thigh
            bid = LEG_BODY_IDS[fi][part]
            if float(np.linalg.norm(d.cfrc_ext[bid, 3:6])) > 1.0:
                r_unc -= 1.0

    return float(r_alive + r_lin + r_ang + r_air
                 + r_vz + r_wxy + r_jvel + r_jacc + r_tau + r_act
                 + r_lim + r_eng + r_flat + r_jpos + r_slide + r_var + r_unc)


# ── Termination ───────────────────────────────────────────────────────────────

BAD_ORIENTATION_LIMIT = 1.2   # rad (~69°) — matches Isaac Lab TerminationsCfg.bad_orientation
BASE_CONTACT_THRESHOLD = 100.0  # N — matches Isaac Lab TerminationsCfg.base_contact (illegal_contact threshold=100.0)

def is_done(m: mujoco.MjModel, d: mujoco.MjData,
            step: int, max_steps: int) -> tuple[bool, str]:
    """Termination predicates aligned with Isaac Lab TerminationsCfg.

    Exactly the predicates Isaac Lab uses — no extra MuJoCo-side checks:
      time_out         : step counter reaches the trial budget
      bad_orientation  : tilt from upright > 1.2 rad (~69°)  [Isaac:limit_angle=1.2]
      base_contact     : net contact force on the base body > 100 N
                         [Isaac: illegal_contact threshold=100.0]
    """
    if step >= max_steps:
        return True, "timeout"

    # ── bad_orientation: tilt > 1.2 rad ─────────────────────────────────────
    # Matches Isaac Lab: acos(-projected_gravity_b[2]) > limit_angle
    #   → projected_gravity_b[2] > -cos(1.2) ≈ -0.362
    # Upright robot: gravity_b[2] = -1 (well below -0.362) → safe.
    R = d.xmat[BASE_BODY_ID].reshape(3, 3)
    gravity_b_z = float((R.T @ np.array([0.0, 0.0, -1.0]))[2])
    if gravity_b_z > -np.cos(BAD_ORIENTATION_LIMIT):
        return True, "bad_orientation"

    # ── base_contact: net contact force on base body > 100 N ───────────────
    # Matches Isaac Lab illegal_contact predicate.  Sums the magnitudes of all
    # contact forces involving any geom on the base body (foot contacts excluded
    # by virtue of being on foot bodies, not the base body).
    base_force_norm = 0.0
    for i in range(d.ncon):
        c = d.contact[i]
        g1, g2 = c.geom1, c.geom2
        base_involved = (m.geom_bodyid[g1] == BASE_BODY_ID) or \
                        (m.geom_bodyid[g2] == BASE_BODY_ID)
        if not base_involved:
            continue
        force_buf = np.zeros(6, dtype=np.float64)
        mujoco.mj_contactForce(m, d, i, force_buf)
        base_force_norm += float(np.linalg.norm(force_buf[:3]))
    if base_force_norm > BASE_CONTACT_THRESHOLD:
        return True, "base_contact"

    return False, ""


# ── Video helpers ─────────────────────────────────────────────────────────────

def _overlay(frame: np.ndarray, method: str, trial: int, num_trials: int,
             step: int, max_steps: int, vx: float, cmd_vx: float,
             reward: float, dr_scale: float) -> np.ndarray:
    """Burn text info into a rendered frame (BGR→RGB handled by caller)."""
    img = frame.copy()
    label = method.upper()
    trial_str = f"Trial {trial}/{num_trials}" if num_trials > 1 else "Single Trial"
    progress  = int(20 * step / max(max_steps, 1))
    bar       = "█" * progress + "░" * (20 - progress)

    lines = [
        f"{label}  |  DR×{dr_scale:.1f}",
        f"{trial_str}  step {step}/{max_steps}",
        f"[{bar}]",
        f"vx {vx:+.2f} m/s  (cmd {cmd_vx:+.2f})",
        f"reward {reward:+.1f}",
    ]
    y = 26
    for line in lines:
        _cv.putText(img, line, (10, y), _cv.FONT_HERSHEY_SIMPLEX,
                    0.52, (0, 0, 0), 3, _cv.LINE_AA)
        _cv.putText(img, line, (10, y), _cv.FONT_HERSHEY_SIMPLEX,
                    0.52, (255, 255, 255), 1, _cv.LINE_AA)
        y += 22
    return img


def record_video_episode(m, d, policy, method, device, dr,
                          joint_perm, inv_joint_perm, vel_cmd,
                          spawn_height, num_trials, trial_length_s,
                          dr_scale, renderer, video_fps,
                          random_init=False):
    """Run one episode with offscreen rendering; returns list of RGB frames."""
    policy_steps_per_frame = max(1, int(round(1.0 / (video_fps * POLICY_DT))))
    max_steps       = int(MAX_EPISODE_S / POLICY_DT)
    trial_max_steps = int(trial_length_s / POLICY_DT) if trial_length_s else max_steps

    params = dr.sample()
    dr.apply(params)
    dr.apply_forces(d, params)
    delay = params["delay_steps"]
    push  = PushScheduler(params["push_vel_range"])
    mujoco.mj_forward(m, d)

    if method == "txl":
        policy.actor_backbone.reset_context(1, torch.device(device), torch.float32)

    null_action    = np.zeros(12, dtype=np.float32)
    action_buf     = collections.deque([null_action.copy()] * (delay + 1), maxlen=delay + 1)
    last_action_np = np.zeros(12, dtype=np.float32)

    # tracking camera follows the base body
    cam = mujoco.MjvCamera()
    cam.type        = mujoco.mjtCamera.mjCAMERA_TRACKING
    cam.trackbodyid = BASE_BODY_ID
    cam.distance    = 2.5
    cam.elevation   = -20
    cam.azimuth     = 135

    frames      = []
    rs          = RewardState()
    total_r     = 0.0
    global_step = 0

    for trial_idx in range(num_trials):
        _reset_pose(m, d, spawn_height, randomize=random_init)
        rs.reset()
        step_in_trial = 0

        with torch.no_grad():
            while True:
                is_boundary = (step_in_trial == 0 and trial_idx > 0)

                if method == "txl":
                    obs_np = get_obs_txl(d, vel_cmd, joint_perm, last_action_np,
                                         step_in_trial, trial_max_steps,
                                         is_trial_boundary=is_boundary)
                else:
                    obs_np = get_obs_baseline(d, vel_cmd, joint_perm, last_action_np)

                obs_t    = torch.from_numpy(obs_np).unsqueeze(0).to(device)
                action_t = policy.act_inference(obs_t) if method == "txl" else policy(obs_t)

                action_np      = action_t.squeeze(0).cpu().numpy()
                last_action_np = action_np.copy()
                action_buf.appendleft(action_np.copy())
                d.ctrl[:] = compute_target_q(action_buf[-1], inv_joint_perm)

                for _ in range(DECIMATION):
                    update_torque_speed_limits(m, d)
                    mujoco.mj_step(m, d)

                push.step(d, global_step + step_in_trial)
                tau_applied = d.actuator_force.copy()
                step_r = compute_step_reward(m, d, vel_cmd, action_np, tau_applied, rs)
                total_r += step_r

                # capture frame at video_fps rate
                if step_in_trial % policy_steps_per_frame == 0:
                    renderer.update_scene(d, camera=cam)
                    px = renderer.render().copy()   # H×W×3 uint8 RGB
                    R_b  = d.xmat[BASE_BODY_ID].reshape(3, 3)
                    vx_b = float((R_b.T @ d.qvel[0:3])[0])
                    px = _overlay(px, method, trial_idx + 1, num_trials,
                                  step_in_trial, trial_max_steps,
                                  vx_b, float(vel_cmd[0]), total_r, dr_scale)
                    frames.append(px)

                step_in_trial += 1
                done, reason = is_done(m, d, step_in_trial, trial_max_steps)
                if done:
                    break

        global_step += step_in_trial
        print(f"  [trial {trial_idx+1}/{num_trials}] steps={step_in_trial}  reason={reason}")
        if reason not in ("timeout",) and num_trials > 1:
            break

    dr.clear_forces(d)
    return frames


# ── Policy loaders ────────────────────────────────────────────────────────────

class BaselineMLP(torch.nn.Module):
    """48-dim → [512,256,128] → 12 with ELU, matching BasePPORunnerCfg."""
    def __init__(self, sd):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(48, 512), torch.nn.ELU(),
            torch.nn.Linear(512, 256), torch.nn.ELU(),
            torch.nn.Linear(256, 128), torch.nn.ELU(),
            torch.nn.Linear(128, 12),
        )
        mapping = {
            "net.0.weight": "actor.0.weight", "net.0.bias": "actor.0.bias",
            "net.2.weight": "actor.2.weight", "net.2.bias": "actor.2.bias",
            "net.4.weight": "actor.4.weight", "net.4.bias": "actor.4.bias",
            "net.6.weight": "actor.6.weight", "net.6.bias": "actor.6.bias",
        }
        new_sd = {k: sd[v] for k, v in mapping.items()}
        self.load_state_dict(new_sd)

    def forward(self, obs):
        return self.net(obs)


def load_policy(method: str, checkpoint: str, device: str):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    sd   = ckpt.get("model_state_dict", ckpt.get("actor_critic", ckpt))
    print(f"[policy] checkpoint iter={ckpt.get('iter', '?')}")

    if method == "baseline":
        policy = BaselineMLP(sd).to(device)
        policy.eval()
        return policy

    elif method == "txl":
        from unitree_rl_lab.modules.actor_critic_txl import ActorCriticTXL

        enc_w   = sd["actor_encoder.net.0.weight"]   # [d_model, obs_dim]
        d_model = enc_w.shape[0]
        obs_dim = enc_w.shape[1]                      # 50
        n_layers = sum(1 for k in sd
                       if k.startswith("actor_backbone.layers.")
                       and k.endswith(".attn.qkv.weight"))
        n_heads = 8    # TxlPPORunnerCfg default
        seg_len = 128  # must match num_steps_per_env

        policy = ActorCriticTXL(
            num_actor_obs=obs_dim,
            num_critic_obs=obs_dim,
            num_actions=12,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            seg_len=seg_len,
        ).to(device)
        policy.load_state_dict(sd, strict=True)
        policy.eval()
        print(f"[policy] TXL: obs={obs_dim} d_model={d_model} "
              f"heads={n_heads} layers={n_layers} seg_len={seg_len}")
        return policy

    else:
        raise ValueError(f"Unknown method: {method}")


# ── Pose reset ────────────────────────────────────────────────────────────────

def _reset_pose(m: mujoco.MjModel, d: mujoco.MjData, spawn_height: float,
                randomize: bool = False,
                joint_vel_range: tuple[float, float] | None = None):
    """Reset robot to spawn pose.

    Random XY position and yaw are always applied to match Isaac Lab's
    reset_base EventTerm (pose_range x=±0.5m, y=±0.5m, yaw=±π).

    ``joint_vel_range`` (default None) matches Isaac's reset_robot_joints
    velocity_range: when set to e.g. (-1.0, 1.0), each joint qvel is drawn
    independently from that uniform range at reset.  Pass this from the
    eval loop to align trial-boundary resets with Isaac.

    ``randomize=True`` is a legacy debug branch (used by older standalone
    rollout scripts) that adds ±0.15 rad joint-position noise on top of the
    velocity-range draw.  Isaac uses position_range=(1.0, 1.0), i.e. no
    joint-position noise, so DO NOT set randomize=True for parity runs.
    """
    mujoco.mj_resetData(m, d)

    # Random XY and yaw always (matches Isaac Lab reset_base pose_range).
    x   = float(np.random.uniform(-0.5, 0.5))
    y   = float(np.random.uniform(-0.5, 0.5))
    yaw = float(np.random.uniform(-np.pi, np.pi))
    cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)

    d.qpos[0:3]  = [x, y, spawn_height]
    d.qpos[3]    = cy   # w
    d.qpos[4]    = 0.0  # x
    d.qpos[5]    = 0.0  # y
    d.qpos[6]    = sy   # z  (rotation about world Z = yaw)
    d.qpos[7:19] = DEFAULT_JOINT_POS
    d.qvel[:]    = 0.0

    # Isaac-aligned joint-velocity noise at every reset (training default
    # velocity_range=(-1.0, 1.0); reset_robot_joints fires both on episode
    # reset AND on mid-episode trial-boundary resets via trial_step_hook).
    if joint_vel_range is not None:
        lo, hi = joint_vel_range
        d.qvel[6:18] = np.random.uniform(lo, hi, 12)

    if randomize:
        # Legacy: joint-position noise (NOT used by Isaac; kept for legacy
        # standalone rollout tooling).  When joint_vel_range is also None,
        # this branch falls back to its original ±1.0 rad/s qvel draw.
        d.qpos[7:19] += np.random.uniform(-0.15, 0.15, 12)
        if joint_vel_range is None:
            d.qvel[6:18] = np.random.uniform(-1.0, 1.0, 12)

    mujoco.mj_forward(m, d)


# ── Single-trial inner loop ───────────────────────────────────────────────────

def _run_trial(m, d, policy, method, device,
               delay, joint_perm, inv_joint_perm, vel_cmd,
               trial_max_steps, trial_idx,
               last_action_np, action_buf,
               rs: RewardState,
               no_terminate=False,
               push_scheduler=None, global_step_offset=0):
    """Run one trial; returns (reward, steps, done_reason, last_action_np).

    joint_perm     : perm[il_idx] = mj_idx  — used for observations (IL order out).
    inv_joint_perm : inv[mj_idx]  = il_idx  — used for actions (MuJoCo ctrl in).
    push_scheduler : PushScheduler instance (or None); receives global step index.
    global_step_offset : total steps completed in prior trials this episode.
    """
    total_reward  = 0.0
    step_in_trial = 0

    with torch.no_grad():
        while True:
            is_boundary = (step_in_trial == 0 and trial_idx > 0)

            if method == "txl":
                obs_np = get_obs_txl(d, vel_cmd, joint_perm, last_action_np,
                                     step_in_trial, trial_max_steps,
                                     is_trial_boundary=is_boundary)
            else:
                obs_np = get_obs_baseline(d, vel_cmd, joint_perm, last_action_np)

            obs_t    = torch.from_numpy(obs_np).unsqueeze(0).to(device)
            action_t = policy.act_inference(obs_t) if method == "txl" else policy(obs_t)

            action_np      = action_t.squeeze(0).cpu().numpy()
            last_action_np = action_np.copy()
            action_buf.appendleft(action_np.copy())
            delayed_action = action_buf[-1]

            d.ctrl[:] = compute_target_q(delayed_action, inv_joint_perm)
            for _ in range(DECIMATION):
                update_torque_speed_limits(m, d)   # Go2HV velocity-dependent torque limits
                mujoco.mj_step(m, d)

            if push_scheduler is not None:
                push_scheduler.step(d, global_step_offset + step_in_trial)

            tau_applied = d.actuator_force.copy()

            total_reward += compute_step_reward(m, d, vel_cmd, action_np, tau_applied, rs)

            step_in_trial += 1
            done, reason = (False, "running") if no_terminate else \
                           is_done(m, d, step_in_trial, trial_max_steps)
            if done:
                return total_reward, step_in_trial, reason, last_action_np


# ── Episode (1 or N trials) ───────────────────────────────────────────────────

def run_episode(m, d, policy, method, device, dr: EpisodeDR,
                joint_perm, inv_joint_perm, vel_cmd, max_steps, spawn_height,
                num_trials=1, trial_length_s=None,
                no_dr: bool = False, random_init: bool = False):
    """Run one episode. Returns (total_reward, total_steps, done_reason, per_trial_steps)."""
    trial_max_steps = int(trial_length_s / POLICY_DT) if trial_length_s else max_steps

    if no_dr:
        dr.reset_to_nominal()
        dr.clear_forces(d)
        delay = 1
        push  = None
    else:
        params = dr.sample()
        dr.apply(params)
        dr.apply_forces(d, params)
        delay = params["delay_steps"]
        push  = PushScheduler(params["push_vel_range"])
    mujoco.mj_forward(m, d)

    if method == "txl":
        policy.actor_backbone.reset_context(1, torch.device(device), torch.float32)

    null_action    = np.zeros(12, dtype=np.float32)
    action_buf     = collections.deque([null_action.copy()] * (delay + 1), maxlen=delay + 1)
    last_action_np = np.zeros(12, dtype=np.float32)

    total_reward, total_steps = 0.0, 0
    per_trial_steps = []
    rs = RewardState()
    global_step = 0

    for trial_idx in range(num_trials):
        _reset_pose(m, d, spawn_height, randomize=random_init)
        rs.reset()
        print(f"  [trial {trial_idx+1}/{num_trials}] base_z={d.qpos[2]:.4f}  "
              f"ncon={d.ncon}  {'[BOUNDARY]' if trial_idx > 0 else '[START]'}")

        rew, steps, reason, last_action_np = _run_trial(
            m, d, policy, method, device,
            delay, joint_perm, inv_joint_perm, vel_cmd,
            trial_max_steps, trial_idx,
            last_action_np, action_buf, rs,
            push_scheduler=push, global_step_offset=global_step,
        )
        global_step  += steps
        total_reward += rew
        total_steps  += steps
        per_trial_steps.append(steps)
        print(f"  [trial {trial_idx+1}] done  steps={steps}  reason={reason}")

        if reason not in ("timeout",) and num_trials > 1:
            break

    dr.clear_forces(d)
    return total_reward, total_steps, reason, per_trial_steps


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method",         type=str, required=True,
                        choices=["baseline", "txl"])
    parser.add_argument("--checkpoint",     type=str, required=True)
    parser.add_argument("--scene_xml",      type=str, default=None,
                        help="Path to MuJoCo scene XML (default: auto-detect)")
    parser.add_argument("--dr_scale",       type=float, default=2.0,
                        help="DR multiplier (1.0=training range, 2.0=OOD×2)")
    parser.add_argument("--ext_force_cap_n", type=float, default=None,
                        help="Override ext_force range to ±N regardless of dr_scale "
                             "(e.g. 20.0 → ±20N at training level even during OOD eval)")
    parser.add_argument("--no_dr",          action="store_true",
                        help="Disable all DR; use nominal gains and no perturbations")
    parser.add_argument("--random_init",    action="store_true",
                        help="Apply Isaac Lab-style random initial conditions at each reset")
    parser.add_argument("--num_episodes",   type=int, default=50)
    parser.add_argument("--num_trials",     type=int, default=1,
                        help="TXL only: trials per episode with shared DR and persistent "
                             "KV cache (default=1)")
    parser.add_argument("--trial_length_s", type=float, default=None,
                        help="Seconds per trial (default=MAX_EPISODE_S / num_trials)")
    parser.add_argument("--render",         action="store_true",
                        help="Open MuJoCo viewer on first episode")
    parser.add_argument("--no_terminate",   action="store_true",
                        help="Disable termination checks (viewer only)")
    parser.add_argument("--vel_x",          type=float, default=0.5,
                        help="Commanded forward velocity [m/s]")
    parser.add_argument("--vel_y",          type=float, default=0.0,
                        help="Commanded lateral velocity [m/s]")
    parser.add_argument("--vel_yaw",        type=float, default=0.0,
                        help="Commanded yaw rate [rad/s]")
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--device",         type=str, default="cuda")
    parser.add_argument("--video",          type=str, default=None,
                        help="Save video to this path, e.g. videos/txl_ood2x.mp4")
    parser.add_argument("--video_episodes", type=int, default=1,
                        help="Number of episodes to record (concatenated into one video)")
    parser.add_argument("--video_height",   type=int, default=480)
    parser.add_argument("--video_width",    type=int, default=640)
    parser.add_argument("--video_fps",      type=int, default=30)
    args = parser.parse_args()

    if args.video and not HAS_VIDEO:
        parser.error("--video requires imageio and cv2: pip install imageio[ffmpeg] opencv-python")
    if args.no_terminate and not args.render:
        parser.error("--no_terminate requires --render")
    if args.no_terminate:
        args.num_episodes = 1
    if args.num_trials > 1 and args.method != "txl":
        parser.error("--num_trials > 1 is only supported for --method txl")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    scene_xml = args.scene_xml or SCENE_XML
    if not os.path.exists(scene_xml):
        raise FileNotFoundError(
            f"MuJoCo scene XML not found: {scene_xml}\n"
            "Install mujoco_menagerie (unitree_go2) or pass --scene_xml."
        )

    print(f"\n{'='*60}")
    print(f"  GO2 Sim2Sim — OpenTopic")
    print(f"  method={args.method}  dr_scale={args.dr_scale:.1f}x  episodes={args.num_episodes}")
    print(f"  scene={scene_xml}")
    print(f"{'='*60}\n")

    m = mujoco.MjModel.from_xml_path(scene_xml)
    d = mujoco.MjData(m)
    print(f"MuJoCo model: nq={m.nq}  nv={m.nv}  nu={m.nu}  nbody={m.nbody}")

    init_model_ids(m)
    fix_model_physics(m)
    spawn_h = compute_spawn_height(m, d)
    joint_perm     = verify_joint_order(m)
    inv_joint_perm = np.argsort(joint_perm)  # inv[mj_idx] = il_idx, used in compute_target_q
    print(f"[perm] joint_perm    : {joint_perm.tolist()}")
    print(f"[perm] inv_joint_perm: {inv_joint_perm.tolist()}\n")

    print_dr_table(args.dr_scale)
    if args.ext_force_cap_n is not None:
        print(f"[dr] ext_force_n overridden to ±{args.ext_force_cap_n:.1f} N "
              f"(cap applied at dr_scale={args.dr_scale:.1f})")
    nominal_masses = m.body_mass.copy()
    dr = EpisodeDR(m, nominal_masses, args.dr_scale, ext_force_cap_n=args.ext_force_cap_n)

    policy = load_policy(args.method, args.checkpoint, device)
    print(f"[policy] loaded {args.method} | device={device}\n")

    max_steps = int(MAX_EPISODE_S / POLICY_DT)
    if args.trial_length_s is not None:
        trial_length_s = args.trial_length_s
    elif args.num_trials > 1:
        trial_length_s = MAX_EPISODE_S / args.num_trials
    else:
        trial_length_s = None
    trial_max_steps = int(trial_length_s / POLICY_DT) if trial_length_s else max_steps
    success_thr = int(0.8 * trial_max_steps)
    vel_cmd = np.array([args.vel_x, args.vel_y, args.vel_yaw], dtype=np.float32)

    # ── Video recording path ──────────────────────────────────────────────────
    if args.video:
        os.makedirs(os.path.dirname(os.path.abspath(args.video)), exist_ok=True)
        renderer = mujoco.Renderer(m, height=args.video_height, width=args.video_width)
        all_frames: list[np.ndarray] = []
        for ep in range(args.video_episodes):
            print(f"\n[video] recording episode {ep+1}/{args.video_episodes} ...")
            frames = record_video_episode(
                m, d, policy, args.method, device, dr,
                joint_perm, inv_joint_perm, vel_cmd,
                spawn_h, args.num_trials, trial_length_s,
                args.dr_scale, renderer, args.video_fps,
                random_init=args.random_init,
            )
            all_frames.extend(frames)
        renderer.close()
        print(f"\n[video] saving {len(all_frames)} frames → {args.video}")
        ext = os.path.splitext(args.video)[1].lower()
        if ext == ".webm":
            video_kwargs = dict(codec="libvpx-vp9",
                                output_params=["-b:v", "0", "-crf", "33"])
        else:
            video_kwargs = dict(codec="libx264", quality=8,
                                output_params=["-pix_fmt", "yuv420p"])
        with imageio.get_writer(args.video, fps=args.video_fps, **video_kwargs) as writer:
            for f in all_frames:
                writer.append_data(f)
        print(f"[video] saved: {args.video}  ({len(all_frames)/args.video_fps:.1f}s)")
        dr.reset_to_nominal()
        return

    ep_rewards, ep_lengths, ep_reasons = [], [], []
    all_trial_steps: list[list[int]] = []
    multi_trial = (args.num_trials > 1 and args.method == "txl")

    print(f"Running {args.num_episodes} episodes  "
          f"({'×'+str(args.num_trials)+' trials @ '+str(trial_length_s)+'s' if multi_trial else 'single trial'})"
          f"  success = survive ≥ {success_thr} steps/trial\n")

    if args.render:
        with mujoco.viewer.launch_passive(m, d) as v:
            v.cam.distance  = 2.5
            v.cam.elevation = -15
            v.cam.azimuth   = 135

            for ep in range(args.num_episodes):
                if args.no_dr:
                    dr.reset_to_nominal()
                    dr.clear_forces(d)
                    delay = 1
                    push  = None
                else:
                    params = dr.sample()
                    dr.apply(params)
                    dr.apply_forces(d, params)
                    delay = params["delay_steps"]
                    push  = PushScheduler(params["push_vel_range"])
                mujoco.mj_forward(m, d)

                if args.method == "txl":
                    policy.actor_backbone.reset_context(1, torch.device(device), torch.float32)

                null_action    = np.zeros(12, dtype=np.float32)
                action_buf     = collections.deque([null_action.copy()] * (delay + 1),
                                                   maxlen=delay + 1)
                last_action_np = np.zeros(12, dtype=np.float32)
                total_r, ep_steps = 0.0, 0
                ep_trials: list[int] = []
                rs = RewardState()

                for trial_idx in range(args.num_trials):
                    _reset_pose(m, d, spawn_h, randomize=args.random_init)
                    rs.reset()
                    v.sync()
                    print(f"  ep {ep+1} trial {trial_idx+1}/{args.num_trials}  "
                          f"base_z={d.qpos[2]:.4f}  "
                          f"{'[BOUNDARY]' if trial_idx > 0 else '[START]'}")

                    step_in_trial, done = 0, False
                    with torch.no_grad():
                        while not done and v.is_running():
                            is_boundary = (step_in_trial == 0 and trial_idx > 0)

                            if args.method == "txl":
                                obs_np = get_obs_txl(d, vel_cmd, joint_perm, last_action_np,
                                                     step_in_trial, trial_max_steps,
                                                     is_trial_boundary=is_boundary)
                            else:
                                obs_np = get_obs_baseline(d, vel_cmd, joint_perm, last_action_np)

                            obs_t    = torch.from_numpy(obs_np).unsqueeze(0).to(device)
                            action_t = policy.act_inference(obs_t) if args.method == "txl" \
                                       else policy(obs_t)

                            action_np      = action_t.squeeze(0).cpu().numpy()
                            last_action_np = action_np.copy()
                            action_buf.appendleft(action_np.copy())
                            delayed = action_buf[-1]

                            d.ctrl[:] = compute_target_q(delayed, inv_joint_perm)
                            for _ in range(DECIMATION):
                                update_torque_speed_limits(m, d)   # Go2HV velocity-dependent torque limits
                                mujoco.mj_step(m, d)
                                v.sync()

                            if push is not None:
                                push.step(d, ep_steps + step_in_trial)

                            tau_applied = d.actuator_force.copy()

                            step_r  = compute_step_reward(m, d, vel_cmd, action_np,
                                                          tau_applied, rs)
                            total_r += step_r

                            if step_in_trial % 50 == 0:
                                R_b  = d.xmat[BASE_BODY_ID].reshape(3, 3)
                                lv_b = R_b.T @ d.qvel[0:3]
                                vx   = lv_b[0]; vy = lv_b[1]; wz = d.qvel[5]
                                print(f"  step={step_in_trial:4d}  "
                                      f"vx={vx:+.3f}  vy={vy:+.3f}  wz={wz:+.3f}  "
                                      f"cmd=[{vel_cmd[0]:+.2f},{vel_cmd[1]:+.2f},{vel_cmd[2]:+.2f}]  "
                                      f"base_z={d.qpos[2]:.3f}  r={step_r:+.3f}",
                                      flush=True)

                            step_in_trial += 1
                            done, reason = (False, "running") if args.no_terminate else \
                                           is_done(m, d, step_in_trial, trial_max_steps)

                    ep_trials.append(step_in_trial)
                    ep_steps += step_in_trial
                    if reason not in ("timeout",) and args.num_trials > 1:
                        break

                ep_rewards.append(total_r)
                ep_lengths.append(ep_steps)
                ep_reasons.append(reason)
                all_trial_steps.append(ep_trials)
                trial_str = " | ".join(f"t{i+1}={s}" for i, s in enumerate(ep_trials))
                print(f"  ep {ep+1:3d}/{args.num_episodes}  steps={ep_steps:5d}  "
                      f"reward={total_r:8.1f}  {reason}  [{trial_str}]")

    else:
        for ep in range(args.num_episodes):
            rew, steps, reason, trial_steps = run_episode(
                m, d, policy, args.method, device, dr,
                joint_perm, inv_joint_perm, vel_cmd, max_steps, spawn_h,
                num_trials=args.num_trials,
                trial_length_s=trial_length_s,
                no_dr=args.no_dr,
                random_init=args.random_init,
            )
            ep_rewards.append(rew)
            ep_lengths.append(steps)
            ep_reasons.append(reason)
            all_trial_steps.append(trial_steps)
            trial_str = " | ".join(f"t{i+1}={s}" for i, s in enumerate(trial_steps))
            print(f"  ep {ep+1:3d}/{args.num_episodes}  steps={steps:5d}  "
                  f"reward={rew:8.1f}  {reason}  [{trial_str}]")

    # ── Summary ───────────────────────────────────────────────────────────────
    dr.reset_to_nominal()

    mean_r = float(np.mean(ep_rewards))
    std_r  = float(np.std(ep_rewards))
    mean_l = float(np.mean(ep_lengths))
    std_l  = float(np.std(ep_lengths))
    succ   = sum(l >= success_thr for l in ep_lengths) / len(ep_lengths) * 100.0
    reason_counts = {r: ep_reasons.count(r) for r in set(ep_reasons)}

    print(f"\n{'='*60}")
    print(f"  Results — {args.method.upper()} | DR×{args.dr_scale:.1f} | {len(ep_rewards)} episodes")
    print(f"{'='*60}")
    print(f"  Mean reward : {mean_r:+.2f} ± {std_r:.2f}")
    print(f"  Mean steps  : {mean_l:.1f} ± {std_l:.1f}  (max={max_steps})")
    print(f"  Success rate: {succ:.1f}%  (≥{success_thr} steps = 80% episode)")
    print(f"  End reasons : {reason_counts}")

    if multi_trial and args.num_trials > 1 and any(len(ts) > 1 for ts in all_trial_steps):
        print(f"\n  Per-trial adaptation ({args.num_trials} trials × "
              f"{trial_length_s:.1f}s = {trial_max_steps} steps/trial):")
        print(f"  {'Trial':<8} {'Mean steps':>12} {'Std':>8} {'Success%':>10}  "
              f"{'vs Trial-1':>10}")
        trial_means = []
        for t in range(args.num_trials):
            t_steps = [ts[t] for ts in all_trial_steps if len(ts) > t]
            if not t_steps:
                break
            mu  = float(np.mean(t_steps))
            sig = float(np.std(t_steps))
            sr  = sum(s >= success_thr for s in t_steps) / len(t_steps) * 100.0
            n   = len(t_steps)
            trial_means.append(mu)
            gain_str = ""
            if t > 0 and trial_means[0] > 0:
                delta_pct = (mu - trial_means[0]) / trial_means[0] * 100.0
                sign = "+" if delta_pct >= 0 else ""
                gain_str = f"{sign}{delta_pct:.1f}%"
            print(f"  Trial {t+1:<3} {mu:>12.1f} {sig:>8.1f} {sr:>9.1f}%  "
                  f"{gain_str:>10}  (n={n})")

        if len(trial_means) >= 2 and trial_means[0] > 0:
            total_gain = (trial_means[-1] - trial_means[0]) / trial_means[0] * 100.0
            sign = "+" if total_gain >= 0 else ""
            print(f"\n  Adaptation gain (trial {args.num_trials} vs trial 1): "
                  f"{sign}{total_gain:.1f}%")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
