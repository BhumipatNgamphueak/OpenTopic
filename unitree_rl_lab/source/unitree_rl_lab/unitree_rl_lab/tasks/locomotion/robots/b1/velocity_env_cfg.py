"""Velocity-tracking environment configurations for the Unitree B1.

Four training configs:
  RobotB1BaselineEnvCfg     — MLP, single-trial, DR-matched baseline (48-D obs)
  RobotB1TxlCpfEnvCfg      — TXL continue-past-fall, flat, 2-phase, 10 000 iter
  RobotB1CtsEnvCfg          — CTS+TXL: privileged critic + detached aux distillation
  RobotB1CtsTerrainEnvCfg   — CTS+TXL + terrain curriculum, 15 000 iter (second run)

Phase schedule (CPF / CTS variants, split 50/50 across 10 000-iter run):
  Phase 1 (iter    0–5 000): tau=5 s,  U=45 s  → 1–10 trials
  Phase 2 (iter 5 000–10 000): tau=15 s, U=135 s → 1–10 trials

B1 differences vs Go2:
  * USD: ${UNITREE_MODEL_DIR}/B1/b1.usd  (convert from URDF first)
  * Init height: 0.55 m  (Go2: 0.38 m)
  * Motors: IdealPD 60/120/120 Nm, Kp 80, Kd 2  (Go2: 23.5 Nm, Kp 25)
  * All reward/obs/termination names are identical (same FL/FR/RL/RR joints)
"""

import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_B1_CFG as ROBOT_CFG
from unitree_rl_lab.assets.robots.unitree import UNITREE_B1_V2_CFG as ROBOT_V2_CFG
from unitree_rl_lab.tasks.locomotion import mdp

# ---------------------------------------------------------------------------
# Phase / trial schedule
# ---------------------------------------------------------------------------
TRIAL_PHASE1_LENGTH_S: float = 5.0
TRIAL_PHASE1_BUDGET_S: float = 45.0
TRIAL_PHASE2_LENGTH_S: float = 15.0
TRIAL_PHASE2_BUDGET_S: float = 135.0
# Phase-2 starts at iter 5 000: 5000 * 128 = 640 000
TRIAL_PHASE2_START_STEPS: int = 640_000
EPISODE_LENGTH_S_MAX: float = TRIAL_PHASE2_LENGTH_S * 10 + 5.0  # 155 s

# ---------------------------------------------------------------------------
# Terrain configs (flat for run-1; rough for run-2 terrain variant)
# ---------------------------------------------------------------------------
ROUGH_FIELD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.3),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.4, noise_range=(0.0, 0.08), noise_step=0.01, border_width=0.25
        ),
        "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.05, 0.20), step_width=0.3,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
        "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
            proportion=0.15, step_height_range=(0.05, 0.20), step_width=0.3,
            platform_width=3.0, border_width=1.0, holes=False,
        ),
    },
)


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------
@configclass
class RobotB1SceneCfg(InteractiveSceneCfg):
    """Flat-plane scene."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True
    )
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class RobotB1TerrainSceneCfg(RobotB1SceneCfg):
    """Rough-terrain scene for curriculum variant."""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_FIELD_CFG,
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------
@configclass
class ActionsCfgB1:
    """1–2 step delayed joint-position targets (same relative-position scheme as Go2)."""

    JointPositionAction = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        min_delay=1,
        max_delay=2,
    )


# ---------------------------------------------------------------------------
# Events (DR) — base set, no privileged readback
# ---------------------------------------------------------------------------
@configclass
class EventCfgB1:
    """Domain randomisation for B1 (1× training ranges, identical to Go2)."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.5, 1.5),
            "dynamic_friction_range": (0.5, 1.5),
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )
    randomize_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (0.9, 1.1),
            "operation": "scale",
            "recompute_inertia": False,
        },
    )
    randomize_base_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "scale_range": (0.8, 1.2),
        },
    )
    randomize_base_com = EventTerm(
        func=mdp.randomize_body_com_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "x_range": (-0.05, 0.05),
            "y_range": (-0.05, 0.05),
            "z_range": (-0.05, 0.05),
        },
    )
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.80, 1.20),
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (-20.0, 20.0),
            "torque_range": (-1.0, 1.0),
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0),
            },
        },
    )
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={"position_range": (1.0, 1.0), "velocity_range": (-1.0, 1.0)},
    )
    sample_trial_schedule = EventTerm(
        func=mdp.sample_trial_schedule,
        mode="reset",
        params={
            "trial_length_s": TRIAL_PHASE1_LENGTH_S,
            "adaptation_budget_s_max": TRIAL_PHASE1_BUDGET_S,
            "phase2_trial_length_s": TRIAL_PHASE2_LENGTH_S,
            "phase2_budget_s_max": TRIAL_PHASE2_BUDGET_S,
            "phase2_start_steps": TRIAL_PHASE2_START_STEPS,
        },
    )
    # Fires every step: (0.0, 0.0) + per-env timers, same idiom as the Go2 cfg.
    # (The previous (0.02, 0.02) only worked because it happened to equal
    # step_dt — fragile under any dt/decimation change.)
    trial_step_hook = EventTerm(
        func=mdp.trial_step_hook,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=False,
        params={},
    )


@configclass
class EventCfgB1WithPriv(EventCfgB1):
    """EventCfg that also reads applied DR into env.privileged_dr (CTS variant)."""

    update_privileged_dr = EventTerm(
        func=mdp.update_privileged_dr,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base")},
    )


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------
@configclass
class PolicyObsCfgB1(ObsGroup):
    """Actor observations: 50-D (48 proprio + trial_boundary + trial_progress)."""

    base_lin_vel   = ObsTerm(func=mdp.base_lin_vel,       clip=(-100, 100), noise=Unoise(n_min=-0.1,  n_max=0.1))
    base_ang_vel   = ObsTerm(func=mdp.base_ang_vel,       scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2,  n_max=0.2))
    projected_grav = ObsTerm(func=mdp.projected_gravity,  clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
    vel_commands   = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
    joint_pos      = ObsTerm(func=mdp.joint_pos_rel,      clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel      = ObsTerm(func=mdp.joint_vel_rel,      scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action    = ObsTerm(func=mdp.last_action,        clip=(-100, 100))
    # TXL in-context signals
    trial_boundary = ObsTerm(func=mdp.trial_boundary_flag, clip=(0, 1))
    trial_progress = ObsTerm(func=mdp.trial_progress,      clip=(0, 1))

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class PolicyObsCfgB1Baseline(ObsGroup):
    """Actor observations for MLP baseline: 48-D (no trial context)."""

    base_lin_vel   = ObsTerm(func=mdp.base_lin_vel,       clip=(-100, 100), noise=Unoise(n_min=-0.1,  n_max=0.1))
    base_ang_vel   = ObsTerm(func=mdp.base_ang_vel,       scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2,  n_max=0.2))
    projected_grav = ObsTerm(func=mdp.projected_gravity,  clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
    vel_commands   = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
    joint_pos      = ObsTerm(func=mdp.joint_pos_rel,      clip=(-100, 100), noise=Unoise(n_min=-0.01, n_max=0.01))
    joint_vel      = ObsTerm(func=mdp.joint_vel_rel,      scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5))
    last_action    = ObsTerm(func=mdp.last_action,        clip=(-100, 100))

    def __post_init__(self):
        self.enable_corruption = True
        self.concatenate_terms = True


@configclass
class CriticObsCfgB1Plain(ObsGroup):
    """Critic (symmetric) observations: 50-D, same as policy, no noise."""

    base_lin_vel   = ObsTerm(func=mdp.base_lin_vel,       clip=(-100, 100))
    base_ang_vel   = ObsTerm(func=mdp.base_ang_vel,       scale=0.2, clip=(-100, 100))
    projected_grav = ObsTerm(func=mdp.projected_gravity,  clip=(-100, 100))
    vel_commands   = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
    joint_pos      = ObsTerm(func=mdp.joint_pos_rel,      clip=(-100, 100))
    joint_vel      = ObsTerm(func=mdp.joint_vel_rel,      scale=0.05, clip=(-100, 100))
    last_action    = ObsTerm(func=mdp.last_action,        clip=(-100, 100))
    trial_boundary = ObsTerm(func=mdp.trial_boundary_flag, clip=(0, 1))
    trial_progress = ObsTerm(func=mdp.trial_progress,      clip=(0, 1))

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class CriticObsCfgB1Privileged(ObsGroup):
    """Critic (asymmetric) observations: 66-D = 50 proprio + 16 privileged DR."""

    base_lin_vel   = ObsTerm(func=mdp.base_lin_vel,       clip=(-100, 100))
    base_ang_vel   = ObsTerm(func=mdp.base_ang_vel,       scale=0.2, clip=(-100, 100))
    projected_grav = ObsTerm(func=mdp.projected_gravity,  clip=(-100, 100))
    vel_commands   = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
    joint_pos      = ObsTerm(func=mdp.joint_pos_rel,      clip=(-100, 100))
    joint_vel      = ObsTerm(func=mdp.joint_vel_rel,      scale=0.05, clip=(-100, 100))
    last_action    = ObsTerm(func=mdp.last_action,        clip=(-100, 100))
    trial_boundary = ObsTerm(func=mdp.trial_boundary_flag, clip=(0, 1))
    trial_progress = ObsTerm(func=mdp.trial_progress,      clip=(0, 1))
    privileged     = ObsTerm(func=mdp.privileged_dr,       clip=(-100.0, 100.0))

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class CriticObsCfgB1Baseline(ObsGroup):
    """Critic observations for baseline: 48-D, no trial context, no noise."""

    base_lin_vel   = ObsTerm(func=mdp.base_lin_vel,       clip=(-100, 100))
    base_ang_vel   = ObsTerm(func=mdp.base_ang_vel,       scale=0.2, clip=(-100, 100))
    projected_grav = ObsTerm(func=mdp.projected_gravity,  clip=(-100, 100))
    vel_commands   = ObsTerm(func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"})
    joint_pos      = ObsTerm(func=mdp.joint_pos_rel,      clip=(-100, 100))
    joint_vel      = ObsTerm(func=mdp.joint_vel_rel,      scale=0.05, clip=(-100, 100))
    last_action    = ObsTerm(func=mdp.last_action,        clip=(-100, 100))

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class ObservationsCfgB1TxlPlain:
    policy: PolicyObsCfgB1      = PolicyObsCfgB1()
    critic: CriticObsCfgB1Plain = CriticObsCfgB1Plain()


@configclass
class ObservationsCfgB1Cts:
    policy: PolicyObsCfgB1           = PolicyObsCfgB1()
    critic: CriticObsCfgB1Privileged = CriticObsCfgB1Privileged()


@configclass
class ObservationsCfgB1Baseline:
    policy: PolicyObsCfgB1Baseline   = PolicyObsCfgB1Baseline()
    critic: CriticObsCfgB1Baseline   = CriticObsCfgB1Baseline()


# ---------------------------------------------------------------------------
# Rewards  — reward term named "track_lin_vel_xy" so lin_vel_cmd_levels finds it
# ---------------------------------------------------------------------------
@configclass
class RewardsCfgB1:
    is_alive              = RewTerm(func=mdp.is_alive, weight=1.0)
    track_lin_vel_xy      = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z       = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.75,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    base_linear_velocity  = RewTerm(func=mdp.lin_vel_z_l2,      weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2,     weight=-0.05)
    joint_acc_l2          = RewTerm(func=mdp.joint_acc_l2,      weight=-2.5e-7)
    joint_torques_l2      = RewTerm(func=mdp.joint_torques_l2,  weight=-2e-4)
    action_rate_l2        = RewTerm(func=mdp.action_rate_l2,    weight=-0.1)
    joint_pos_limits      = RewTerm(func=mdp.joint_pos_limits,  weight=-10.0)
    energy                = RewTerm(func=mdp.energy,             weight=-2e-5)
    flat_orientation_l2   = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)
    feet_air_time = RewTerm(
        func=mdp.feet_air_time, weight=0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    air_time_variance_penalty = RewTerm(
        func=mdp.air_time_variance_penalty, weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide, weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts, weight=-1.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip", ".*_thigh", ".*_calf"]),
            "threshold": 1.0,
        },
    )


# ---------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------
@configclass
class TerminationsCfgB1:
    time_out             = DoneTerm(func=mdp.time_out, time_out=True)
    trial_count_complete = DoneTerm(func=mdp.trial_count_complete, time_out=True)
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})
    base_contact    = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"),
            "threshold": 100.0,
        },
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------
@configclass
class CommandsCfgB1:
    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.10,
        debug_vis=True,
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.3), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-0.5, 0.5),
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0),
        ),
    )


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------
@configclass
class CurriculumCfgB1:
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


@configclass
class CurriculumCfgB1Terrain(CurriculumCfgB1):
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


# ---------------------------------------------------------------------------
# MLP Baseline
# ---------------------------------------------------------------------------
@configclass
class RobotB1BaselineEnvCfg(ManagerBasedRLEnvCfg):
    """B1 MLP baseline: 48-D obs, single-trial, flat floor."""

    scene:        RobotB1SceneCfg       = RobotB1SceneCfg(num_envs=512, env_spacing=2.5)
    observations: ObservationsCfgB1Baseline = ObservationsCfgB1Baseline()
    actions:      ActionsCfgB1          = ActionsCfgB1()
    events:       EventCfgB1            = EventCfgB1()
    rewards:      RewardsCfgB1          = RewardsCfgB1()
    terminations: TerminationsCfgB1     = TerminationsCfgB1()
    commands:     CommandsCfgB1         = CommandsCfgB1()
    curriculum:   CurriculumCfgB1       = CurriculumCfgB1()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = EPISODE_LENGTH_S_MAX
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )


# ---------------------------------------------------------------------------
# TXL-CPF (plain in-context, no CTS)
# ---------------------------------------------------------------------------
@configclass
class RobotB1TxlCpfEnvCfg(ManagerBasedRLEnvCfg):
    """B1 TXL-CPF: 50-D obs, continue-past-fall, flat floor, 2-phase, 10 000 iter."""

    scene:        RobotB1SceneCfg        = RobotB1SceneCfg(num_envs=512, env_spacing=2.5)
    observations: ObservationsCfgB1TxlPlain = ObservationsCfgB1TxlPlain()
    actions:      ActionsCfgB1           = ActionsCfgB1()
    events:       EventCfgB1             = EventCfgB1()
    rewards:      RewardsCfgB1           = RewardsCfgB1()
    terminations: TerminationsCfgB1      = TerminationsCfgB1()
    commands:     CommandsCfgB1          = CommandsCfgB1()
    curriculum:   CurriculumCfgB1        = CurriculumCfgB1()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = EPISODE_LENGTH_S_MAX
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )
        # CPF: bad_orientation / base_contact are trial-level failures, not episode ends
        self.terminations.bad_orientation = None
        self.terminations.base_contact    = None


# ---------------------------------------------------------------------------
# CTS+TXL (privileged critic + detached aux distillation)
# ---------------------------------------------------------------------------
@configclass
class RobotB1CtsEnvCfg(ManagerBasedRLEnvCfg):
    """B1 CTS+TXL: actor=50-D, critic=66-D (50+16 privileged DR).

    Teacher encoder E^t(DR[16]) → z_t feeds critic value head (trains via
    value loss).  Aux head g(h_actor.detach()) distilled to z_t via L_rec
    (lambda=0.1, warmup=1000).  Detach prevents L_rec from corrupting the
    actor backbone — key fix vs Go2 PG-TXL experiment.
    """

    scene:        RobotB1SceneCfg       = RobotB1SceneCfg(num_envs=512, env_spacing=2.5)
    observations: ObservationsCfgB1Cts  = ObservationsCfgB1Cts()
    actions:      ActionsCfgB1          = ActionsCfgB1()
    events:       EventCfgB1WithPriv    = EventCfgB1WithPriv()
    rewards:      RewardsCfgB1          = RewardsCfgB1()
    terminations: TerminationsCfgB1     = TerminationsCfgB1()
    commands:     CommandsCfgB1         = CommandsCfgB1()
    curriculum:   CurriculumCfgB1       = CurriculumCfgB1()

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = EPISODE_LENGTH_S_MAX
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        )
        # CPF semantics
        self.terminations.bad_orientation = None
        self.terminations.base_contact    = None


# ---------------------------------------------------------------------------
# CTS+TXL + terrain curriculum (second 15 000-iter run)
# ---------------------------------------------------------------------------
@configclass
class RobotB1CtsTerrainEnvCfg(RobotB1CtsEnvCfg):
    """B1 CTS+TXL with rough-terrain curriculum (second run, 15 000 iter).

    Phase-2 starts at iter 7 500: 7500 * 128 = 960 000 steps.
    Warm-started from best B1 CTS flat checkpoint.
    """

    scene:      RobotB1TerrainSceneCfg  = RobotB1TerrainSceneCfg(num_envs=512, env_spacing=2.5)
    curriculum: CurriculumCfgB1Terrain  = CurriculumCfgB1Terrain()

    def __post_init__(self):
        super().__post_init__()
        # Terrain run: Phase-2 starts later (iter 7500 * 128 = 960 000 steps)
        self.events.sample_trial_schedule.params["phase2_start_steps"] = 960_000
        self.events.sample_trial_schedule.params["phase2_trial_length_s"] = TRIAL_PHASE2_LENGTH_S
        self.events.sample_trial_schedule.params["phase2_budget_s_max"] = TRIAL_PHASE2_BUDGET_S


# ---------------------------------------------------------------------------
# Improved reward: stronger contact penalty
# ---------------------------------------------------------------------------
@configclass
class RewardsCfgB1V2(RewardsCfgB1):
    """Same rewards as RewardsCfgB1 but with doubled contact penalty (-2.0).

    The -1.0 weight was insufficient for B1's 62 kg body — thigh/calf contacts
    persisted at -4.3/step across all 25 000 training iterations.  Doubling
    makes body contact more costly than a full velocity-tracking step (+1.5),
    so the policy must develop a proper lifted gait to maximise total reward.
    """
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts, weight=-2.0,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip", ".*_thigh", ".*_calf"]),
            "threshold": 1.0,
        },
    )


# ---------------------------------------------------------------------------
# LocoFormer-paper reward terms (4th run)
# ---------------------------------------------------------------------------
@configclass
class RewardsCfgB1LocoFormer:
    """Exact LocoFormer paper reward terms (8 terms from paper Table).

    Paper:
      1. Linear velocity tracking     exp(−‖v_xy − cmd‖²/s1)
      2. Angular velocity tracking     exp(−‖w_z  − cmd‖²/s2)
      3. Base linear velocity penalty  ‖v_z‖²
      4. Base angular velocity penalty ‖w_xy‖²
      5. Base height penalty           ‖x_z − x_nominal‖²
      6. Joint acceleration penalty    ‖q̈‖²
      7. Torque penalty               −‖τ‖²
      8. Alive reward                  1

    joint_pos_limits added as a safety-only term (weight tiny relative to others;
    barely fires on a healthy gait — keeps joints from being exploited).
    """
    is_alive              = RewTerm(func=mdp.is_alive,             weight=1.0)
    track_lin_vel_xy      = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.0,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    track_ang_vel_z       = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.5,
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)},
    )
    base_linear_velocity  = RewTerm(func=mdp.lin_vel_z_l2,        weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2,       weight=-0.05)
    base_height           = RewTerm(
        func=mdp.base_height_l2, weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot"), "target_height": 0.55},
    )
    joint_acc_l2          = RewTerm(func=mdp.joint_acc_l2,        weight=-2.5e-7)
    joint_torques_l2      = RewTerm(func=mdp.joint_torques_l2,    weight=-1e-5)
    joint_pos_limits      = RewTerm(func=mdp.joint_pos_limits,    weight=-10.0)


# ---------------------------------------------------------------------------
# Terrain curriculum that handles CPF pose-resets correctly
# ---------------------------------------------------------------------------
@configclass
class CurriculumCfgB1TerrainCpf(CurriculumCfgB1):
    """Uses terrain_levels_vel_trial which reads _completed_episode_max_disp.

    Standard terrain_levels_vel measures current robot position at episode end;
    with CPF the robot is always pose-reset to origin, so distance≈0 and the
    curriculum always demotes.  terrain_levels_vel_trial tracks max displacement
    across all trials of the episode instead, giving a fair progress signal.
    """
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel_trial)


# ---------------------------------------------------------------------------
# CTS+TXL + terrain V2: stiffer PD + stronger contact penalty (3rd run)
# ---------------------------------------------------------------------------
@configclass
class RobotB1CtsTerrainV2EnvCfg(RobotB1CtsTerrainEnvCfg):
    """B1 CTS+TXL terrain run V2 — improved gait quality.

    Changes vs V1 (RobotB1CtsTerrainEnvCfg):
      * UNITREE_B1_V2_CFG: stiffness 80→160, damping 2→4  (stiffer legs)
      * RewardsCfgB1V2: undesired_contacts weight -1.0→-2.0 (penalise shuffling)
      * Terrain curriculum bug fixed (max-trial displacement tracking in trials.py)
      * Warm-started from model_14999.pt (V1 terrain checkpoint)
    """
    rewards: RewardsCfgB1V2 = RewardsCfgB1V2()

    def __post_init__(self):
        super().__post_init__()
        self.scene.robot = ROBOT_V2_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")


# ---------------------------------------------------------------------------
# Play / visualisation configs (small num_envs, full velocity range)
# ---------------------------------------------------------------------------
@configclass
class RobotB1BaselinePlayEnvCfg(RobotB1BaselineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class RobotB1TxlCpfPlayEnvCfg(RobotB1TxlCpfEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class RobotB1CtsPlayEnvCfg(RobotB1CtsEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        # Flat run trained to 0.3 m/s — use moderate commands for play
        self.commands.base_velocity.ranges.lin_vel_x = (-0.3, 0.5)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.2, 0.2)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.5, 0.5)


@configclass
class RobotB1CtsTerrainPlayEnvCfg(RobotB1CtsTerrainEnvCfg):
    """Play config for terrain CTS run — flat scene, flat curriculum, moderate commands.

    The model trained on flat terrain (terrain_levels=0 throughout due to CPF
    displacement bug), so we use the flat scene + flat curriculum for play.
    """
    scene:      RobotB1SceneCfg  = RobotB1SceneCfg(num_envs=32, env_spacing=2.5)
    curriculum: CurriculumCfgB1  = CurriculumCfgB1()   # no terrain_levels term

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)


@configclass
class RobotB1CtsTerrainV2PlayEnvCfg(RobotB1CtsTerrainV2EnvCfg):
    """Play config for terrain V2 run — flat scene, flat curriculum, moderate commands."""
    scene:      RobotB1SceneCfg  = RobotB1SceneCfg(num_envs=32, env_spacing=2.5)
    curriculum: CurriculumCfgB1  = CurriculumCfgB1()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 0.8)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.3, 0.3)
        self.commands.base_velocity.ranges.ang_vel_z = (-0.8, 0.8)


# ---------------------------------------------------------------------------
# CTS+TXL terrain V3: LocoFormer paper rewards + CPF terrain curriculum (4th run)
# ---------------------------------------------------------------------------
@configclass
class RobotB1CtsTerrainV3EnvCfg(RobotB1CtsTerrainV2EnvCfg):
    """B1 CTS+TXL terrain V3 — LocoFormer paper reward terms.

    Changes vs V2 (RobotB1CtsTerrainV2EnvCfg):
      * RewardsCfgB1LocoFormer: paper-matched weights that incentivise walking
        (flat_orientation -1.0, feet_air_time +1.0, action_rate -0.01, torques -1e-5)
      * CurriculumCfgB1TerrainCpf: CPF-aware terrain curriculum (trial max disp)
      * Warm-started from flat CTS model_9999.pt (clean prior without shuffle bias)

    Robot hardware: UNITREE_B1_V2_CFG (stiffness=160, damping=4) — inherited from V2.
    """
    rewards:    RewardsCfgB1LocoFormer   = RewardsCfgB1LocoFormer()
    curriculum: CurriculumCfgB1TerrainCpf = CurriculumCfgB1TerrainCpf()

    def __post_init__(self):
        super().__post_init__()
        # terrain_levels_vel_trial needs the terrain scene (already set by V2 → V1 chain)


@configclass
class RobotB1CtsTerrainV3PlayEnvCfg(RobotB1CtsTerrainV3EnvCfg):
    """Play config for V3 terrain run — flat scene, flat curriculum, full commands."""
    scene:      RobotB1SceneCfg  = RobotB1SceneCfg(num_envs=32, env_spacing=2.5)
    curriculum: CurriculumCfgB1  = CurriculumCfgB1()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.4)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)


# ---------------------------------------------------------------------------
# CTS V4: paper rewards + stiffness-80 + flat terrain (clean restart)
# ---------------------------------------------------------------------------
@configclass
class RobotB1CtsV4EnvCfg(RobotB1CtsEnvCfg):
    """B1 CTS V4 — LocoFormer paper rewards on flat terrain, stiffness=80.

    Fixes vs V3:
      * Flat terrain (no terrain curriculum) — robot learns to walk first
      * Stiffness=80 (ROBOT_CFG) matching the warm-start checkpoint
      * base_height weight -1.0 (paper-typical, not -5.0 which caused divergence)
      * No other reward terms beyond the 8 paper terms + joint_pos_limits
    """
    rewards: RewardsCfgB1LocoFormer = RewardsCfgB1LocoFormer()


@configclass
class RobotB1CtsV4PlayEnvCfg(RobotB1CtsV4EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.commands.base_velocity.ranges.lin_vel_x = (-0.8, 1.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-0.4, 0.4)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)
