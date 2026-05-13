import math

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain_gen

# ----------------------------------------------------------------------------
# Multi-trial episode structure (LocoFormer Block C).
# ----------------------------------------------------------------------------
# One *episode* = N back-to-back *trials*, with N AND the per-trial length
# sampled uniformly per episode per env at reset time (LocoFormer paper sec.
# 3.1). Within an episode:
#   * domain randomization stays fixed (startup + once-per-reset events)
#   * robot pose is reset at each trial boundary via the interval EventTerm
#     wired through ``mdp.trial_step_hook``
#   * the done flag is NOT raised at mid-episode trial boundaries, so the TXL
#     policy's rolling KV cache carries over and lets attention see prior
#     trials
# At the true episode boundary (trials exhausted) ``mdp.trial_count_complete``
# fires with ``time_out=True``, rsl_rl marks done, and the policy's context +
# random dynamics are both refreshed.
#
# LocoFormer paper time-budget formulation (sec. 3.1):
#   u ~ Uniform(0, U);  num_trials = floor(u / tau) + 1
#   u=0 → 1 trial (final only); u=U → floor(U/tau)+1 trials max.
#
# Two-phase curriculum:
#   Phase 1 (iter 0  ..20k): tau=5s,  U=45s  -> 1–10 trials, episode 5–50s
#   Phase 2 (iter 20k..50k): tau=15s, U=135s -> 1–10 trials, episode 15–150s
#   Both phases share the same max trial count (10) as the original code.
#
# Phase transition at env.common_step_counter = 20_000 * 128 = 2_560_000
# (128 steps/env/iter with num_steps_per_env=128).
#
# EPISODE_LENGTH_S_MAX is the hard Isaac Lab safety cap — set to the phase 2
# worst case so the cap never fires before trial_count_complete does.
TRIAL_PHASE1_LENGTH_S: float = 5.0    # tau phase 1: short trials
TRIAL_PHASE1_BUDGET_S: float = 45.0  # U phase 1:  floor(45/5)+1 = 10 trials max
TRIAL_PHASE2_LENGTH_S: float = 15.0  # tau phase 2: deployment-length trials
TRIAL_PHASE2_BUDGET_S: float = 135.0 # U phase 2:  floor(135/15)+1 = 10 trials max
TRIAL_PHASE2_START_STEPS: int = 1_280_000  # iter 10_000 * 128 steps/iter — 50/50 split of 20k-iter budget
# Both phases cap at 10 trials; max episode = 10 * 15s = 150s (matches original)
EPISODE_LENGTH_S_MAX: float = TRIAL_PHASE2_LENGTH_S * 10 + 5.0  # 155 s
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
from isaaclab.utils.noise import AdditiveGaussianNoiseCfg as Gnoise
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

from unitree_rl_lab.assets.robots.unitree import UNITREE_GO2_CFG as ROBOT_CFG  # UnitreeActuatorCfg_Go2HV: torque-speed curve + delay
from unitree_rl_lab.tasks.locomotion import mdp

# Medium rough field — 5-10 cm random bumps, no curriculum. Used by the
# *-RoughField eval tasks for cross-architecture terrain robustness comparison.
ROUGH_FIELD_CFG = terrain_gen.TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=20.0,
    num_rows=5,
    num_cols=4,
    horizontal_scale=0.1,
    vertical_scale=0.005,
    slope_threshold=0.75,
    difficulty_range=(0.0, 1.0),
    use_cache=False,
    sub_terrains={
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=1.0,
            noise_range=(0.05, 0.10),  # 5–10 cm bumps
            noise_step=0.01,
            border_width=0.25,
        ),
    },
)


COBBLESTONE_ROAD_CFG = terrain_gen.TerrainGeneratorCfg(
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
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.1),
        # "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
        #     proportion=0.1, noise_range=(0.01, 0.06), noise_step=0.01, border_width=0.25
        # ),
        # "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
        #     proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        # ),
        # "hf_pyramid_slope_inv": terrain_gen.HfInvertedPyramidSlopedTerrainCfg(
        #     proportion=0.1, slope_range=(0.0, 0.4), platform_width=2.0, border_width=0.25
        # ),
        # "boxes": terrain_gen.MeshRandomGridTerrainCfg(
        #     proportion=0.2, grid_width=0.45, grid_height_range=(0.05, 0.2), platform_width=2.0
        # ),
        # "pyramid_stairs": terrain_gen.MeshPyramidStairsTerrainCfg(
        #     proportion=0.2,
        #     step_height_range=(0.05, 0.23),
        #     step_width=0.3,
        #     platform_width=3.0,
        #     border_width=1.0,
        #     holes=False,
        # ),
        # "pyramid_stairs_inv": terrain_gen.MeshInvertedPyramidStairsTerrainCfg(
        #     proportion=0.2,
        #     step_height_range=(0.05, 0.23),
        #     step_width=0.3,
        #     platform_width=3.0,
        #     border_width=1.0,
        #     holes=False,
        # ),
    },
)


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",  # "plane", "generator"
        terrain_generator=COBBLESTONE_ROAD_CFG,  # None, ROUGH_TERRAINS_CFG
        max_init_terrain_level=1,
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),
        debug_vis=False,
    )
    # robots
    robot: ArticulationCfg = ROBOT_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # sensors
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base",
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        attach_yaw_only=True,  # Replaces ray_alignment="yaw" for Isaac Lab 4.5
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=3, track_air_time=True)
    # lights
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class EventCfg:
    """Configuration for events.

    Domain-randomization ranges target the nominal spec:

    * base mass            ±10%   (scale)
    * ground friction      [0.5, 1.5]
    * joint damping        ±20%   (scale on actuator damping gains)
    * PD gain scaling      ±15%   (scale on actuator stiffness gains)
    * inertia              ±20%   (independent of mass, see ``dr.py``)
    * CoM offset           ±0.05 m per axis on the base body
    * observation noise    σ = 0.01 rad on joint positions (Gaussian)
    * action delay         1-2 policy steps, resampled per env per reset
    * external push        ±20 N on the base body (as external force)
    """

    # ---- reset: DR re-sampled once per episode, held fixed within ----
    # All stock Isaac Lab randomize_* helpers below reset to the *default*
    # (unrandomized) value before applying the new sample, so calling them in
    # ``reset`` mode does not compound across episodes. Our custom
    # ``randomize_body_com_offset`` / ``randomize_rigid_body_inertia_scale``
    # cache the defaults on first call for the same reason.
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

    # Base mass ±10%. ``recompute_inertia=False`` because the inertia DR below
    # scales inertia independently — we want the two parameters decoupled.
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

    # Inertia ±20% on the base body, independent of mass.
    randomize_base_inertia = EventTerm(
        func=mdp.randomize_rigid_body_inertia_scale,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "scale_range": (0.8, 1.2),
        },
    )

    # CoM offset ±0.05 m per axis on the base body.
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

    # PD gains ±15% (stiffness) / ±20% (damping) on every joint.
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

    # ---- reset: episode-scoped state (pose, trial schedule) ----
    # External push modelled as a continuous ±20 N force on the base until
    # the next reset. Torque range kept modest so the disturbance is mostly
    # translational.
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
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (1.0, 1.0),
            "velocity_range": (-1.0, 1.0),
        },
    )

    # LocoFormer Block C: draw a fresh (trial_length, num_trials) schedule for
    # each env at episode reset. Runs AFTER reset_base / reset_robot_joints in
    # this class because Python dict insertion order is preserved.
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

    # interval
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},
    )

    # Trial-boundary step hook (LocoFormer Block C). Wired with
    # ``interval_range_s=(0.0, 0.0)`` + ``is_global_time=False`` so Isaac Lab
    # fires this for every env every step. It increments the per-env trial
    # counter, re-poses the robot on mid-episode trial boundaries (without
    # raising done → TXL KV cache persists), and sets ``_episode_should_end``
    # once the sampled trial count is exhausted. See ``mdp/trials.py``.
    trial_step_hook = EventTerm(
        func=mdp.trial_step_hook,
        mode="interval",
        interval_range_s=(0.0, 0.0),
        is_global_time=False,  # per-env timers — default, kept explicit
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
            "joint_position_range": (1.0, 1.0),
            "joint_velocity_range": (-1.0, 1.0),
        },
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        # Increase standing fraction: more "easy" zero-velocity envs give the
        # robot a clear positive-reward signal in early training when walking
        # commands are too hard to track yet.
        rel_standing_envs=0.10,
        debug_vis=True,
        # Start with small commands so the exponential tracking reward
        # (std=0.5) is achievable for an imperfect walker.  The curriculum
        # (lin_vel_cmd_levels) will expand ranges toward limit_ranges once
        # the policy achieves >80 % of the max tracking reward.
        # Starting at ±1.0 m/s meant exp(-1.0²/0.25)=0.018 ≈ 0 reward for a
        # stationary robot, so penalties always dominated and the curriculum
        # never triggered.
        ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.3), lin_vel_y=(-0.2, 0.2), ang_vel_z=(-0.5, 0.5)
        ),
        limit_ranges=mdp.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    # 1-2 policy-step action delay, resampled per env per reset. See
    # ``locomotion/mdp/actions.py`` for the ring-buffer implementation.
    JointPositionAction = mdp.DelayedJointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        min_delay=1,
        max_delay=2,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """50-dim policy observation (LocoFormer Block B + trial signals).

        Layout: base_lin_vel(3) + base_ang_vel(3) + projected_gravity(3)
        + velocity_commands(3) + joint_pos(12) + joint_vel(12) + last_action(12)
        + trial_boundary(1) + trial_progress(1).

        Joint slots are zero-padded to MAX_JOINTS, so the same policy can drive
        any quadruped with <=12 DoFs without reshaping. The two trial signals
        let the transformer detect mid-episode pose resets (critical for
        in-context adaptation across trials).
        """

        # observation terms (order preserved — must match UNIFIED_OBS_LAYOUT)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100), noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100), noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100), noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        # σ = 0.01 rad Gaussian noise on joint positions per the DR spec.
        joint_pos_rel = ObsTerm(
            func=mdp.joint_pos_rel_unified, clip=(-100, 100), noise=Gnoise(mean=0.0, std=0.01)
        )
        joint_vel_rel = ObsTerm(
            func=mdp.joint_vel_rel_unified, scale=0.05, clip=(-100, 100), noise=Unoise(n_min=-1.5, n_max=1.5)
        )
        last_action = ObsTerm(func=mdp.last_action_unified, clip=(-100, 100))
        # Trial-phase signals for in-context adaptation.
        trial_boundary = ObsTerm(func=mdp.trial_boundary_flag, clip=(0, 1))
        trial_progress = ObsTerm(func=mdp.trial_progress, clip=(0, 1))

        def __post_init__(self):
            # self.history_length = 5
            self.enable_corruption = True
            self.concatenate_terms = True

    # observation groups
    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Critic mirrors the policy layout so both see the same 50-dim vector."""

        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100, 100))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.2, clip=(-100, 100))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100, 100))
        velocity_commands = ObsTerm(
            func=mdp.generated_commands, clip=(-100, 100), params={"command_name": "base_velocity"}
        )
        joint_pos_rel = ObsTerm(func=mdp.joint_pos_rel_unified, clip=(-100, 100))
        joint_vel_rel = ObsTerm(func=mdp.joint_vel_rel_unified, scale=0.05, clip=(-100, 100))
        last_action = ObsTerm(func=mdp.last_action_unified, clip=(-100, 100))
        trial_boundary = ObsTerm(func=mdp.trial_boundary_flag, clip=(0, 1))
        trial_progress = ObsTerm(func=mdp.trial_progress, clip=(0, 1))
        # height_scanner = ObsTerm(func=mdp.height_scan,
        #     params={"sensor_cfg": SceneEntityCfg("height_scanner")},
        #     clip=(-1.0, 5.0),
        # )

        # def __post_init__(self):
        #     self.history_length = 5

    # privileged observations
    critic: CriticCfg = CriticCfg()


@configclass
class RewardsCfg:
    """Reward terms for the MDP.

    Structure follows the LocoFormer unified reward design (paper Section 3):
      Shared terms: velocity tracking (×2), base vel penalty (×2), base height,
                    joint acceleration, torque, alive bonus.
    The alive bonus is the critical addition vs. the original config: without it
    the penalty-dominated reward is always negative, the policy has no gradient
    for survival, and early training diverges.
    """

    # LocoFormer: alive reward — constant positive per step the robot is upright.
    # Without this every reward is ≤ 0 (penalties dominate tracking when the robot
    # barely moves), so the policy has no incentive to stay alive.
    alive = RewTerm(func=mdp.is_alive, weight=1.0)

    # -- task (tracking — LocoFormer shared)
    track_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp, weight=1.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    track_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp, weight=0.75, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )

    # -- base (LocoFormer shared penalties)
    base_linear_velocity = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)
    base_angular_velocity = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05)
    joint_vel = RewTerm(func=mdp.joint_vel_l2, weight=-0.001)
    joint_acc = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)
    joint_torques = RewTerm(func=mdp.joint_torques_l2, weight=-2e-4)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.1)
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=-10.0)
    energy = RewTerm(func=mdp.energy, weight=-2e-5)

    # -- robot
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=-2.5)

    joint_pos = RewTerm(
        func=mdp.joint_position_penalty,
        weight=-0.7,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.3,
        },
    )

    # -- feet
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,
        weight=0.1,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
    )
    air_time_variance = RewTerm(
        func=mdp.air_time_variance_penalty,
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot")},
    )
    feet_slide = RewTerm(
        func=mdp.feet_slide,
        weight=-0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*_foot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
        },
    )
    # feet_contact_forces = RewTerm(
    #     func=mdp.contact_forces,
    #     weight=-0.02,
    #     params={
    #         "threshold": 100.0,
    #         "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*_foot"),
    #     },
    # )

    # -- other
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-1,
        params={
            "threshold": 1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=[".*_hip", ".*_thigh", ".*_calf"]),
        },
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    # Per-env trial-budget termination (LocoFormer Block C). ``time_out=True``
    # so PPO bootstraps the value target at the boundary instead of treating
    # it as a failure-terminal state.
    trial_count_complete = DoneTerm(func=mdp.trial_count_complete, time_out=True)
    base_contact = DoneTerm(
        func=mdp.illegal_contact,
        # Raised from 1.0 N to 100.0 N — the previous threshold terminated
        # episodes on any minor base touch, killing 97% of episodes before
        # the robot could learn to stand. 100 N still catches hard crashes.
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 100.0},
    )
    # Relaxed from 0.8 rad (~46°) to 1.2 rad (~69°) — gives the robot more
    # room to recover from tilts during early training.
    bad_orientation = DoneTerm(func=mdp.bad_orientation, params={"limit_angle": 1.2})


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)
    lin_vel_cmd_levels = CurrTerm(mdp.lin_vel_cmd_levels)


@configclass
class RobotEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Scene settings
    scene: RobotSceneCfg = RobotSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general settings
        self.decimation = 4
        # Hard ceiling only — the real per-episode end is driven by
        # ``trial_count_complete`` using the sampled trial schedule.
        self.episode_length_s = EPISODE_LENGTH_S_MAX
        # simulation settings
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15

        # update sensor update periods
        # we tick all the sensors based on the smallest update period (physics update period)
        self.scene.contact_forces.update_period = self.sim.dt
        self.scene.height_scanner.update_period = self.decimation * self.sim.dt

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class BaselineRewardsCfg(RewardsCfg):
    """Rewards for MLP baseline — identical to TXL reward structure."""

    pass


@configclass
class RobotBaselineEnvCfg(RobotEnvCfg):
    """MLP baseline: same DR as TXL, standard single-trial 20-second episodes.

    Strips the LocoFormer multi-trial structure (events, termination, obs
    signals) so the MLP sees a plain single-episode environment while keeping
    every DR range and reward term identical to the TXL training env.
    """

    rewards: BaselineRewardsCfg = BaselineRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        # Standard fixed-length episodes — no trial budget
        self.episode_length_s = 20.0
        # Remove trial-specific events
        self.events.sample_trial_schedule = None
        self.events.trial_step_hook = None
        # Remove trial-budget termination (time_out handles episode end)
        self.terminations.trial_count_complete = None
        # Drop trial-phase signals — MLP has no memory to utilise them
        self.observations.policy.trial_boundary = None
        self.observations.policy.trial_progress = None
        self.observations.critic.trial_boundary = None
        self.observations.critic.trial_progress = None


@configclass
class RobotBaselinePlayEnvCfg(RobotBaselineEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


@configclass
class RobotBaselineOODEnvCfg(RobotBaselineEnvCfg):
    """OOD eval for the MLP baseline: 3× DR perturbation, no trial structure, 48-dim obs."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]
        self.events.physics_material.params["static_friction_range"] = (0.1, 2.5)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 2.5)
        self.events.randomize_base_mass.params["mass_distribution_params"] = (0.7, 1.3)
        self.events.randomize_base_inertia.params["scale_range"] = (0.4, 1.6)
        self.events.randomize_base_com.params["x_range"] = (-0.15, 0.15)
        self.events.randomize_base_com.params["y_range"] = (-0.15, 0.15)
        self.events.randomize_base_com.params["z_range"] = (-0.15, 0.15)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.55, 1.45)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.40, 1.60)
        self.events.base_external_force_torque.params["force_range"] = (-60.0, 60.0)
        self.events.base_external_force_torque.params["torque_range"] = (-3.0, 3.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-1.5, 1.5), "y": (-1.5, 1.5)}


@configclass
class RobotOODEvalEnvCfg(RobotEnvCfg):
    """OOD evaluation config: 3× every DR range vs. training.

    Used to test policy generalisation beyond the training distribution.
    The command ranges are set to the full limit_ranges so the robot is
    evaluated at maximum commanded speeds.  Curriculum is disabled so the
    command range never changes during eval.

    Training DR → OOD DR (×3 perturbation around nominal):
      friction       [0.5, 1.5]  →  [0.1, 2.5]
      mass scale     [0.9, 1.1]  →  [0.7, 1.3]
      inertia scale  [0.8, 1.2]  →  [0.4, 1.6]
      CoM offset     ±0.05 m     →  ±0.15 m
      stiffness      [0.85,1.15] →  [0.55, 1.45]
      damping        [0.80,1.20] →  [0.40, 1.60]
      ext. force     ±20 N       →  ±60 N
      ext. torque    ±1.0 Nm     →  ±3.0 Nm
      push vel       ±0.5 m/s    →  ±1.5 m/s
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4

        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]

        self.events.physics_material.params["static_friction_range"] = (0.1, 2.5)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 2.5)
        self.events.randomize_base_mass.params["mass_distribution_params"] = (0.7, 1.3)
        self.events.randomize_base_inertia.params["scale_range"] = (0.4, 1.6)
        self.events.randomize_base_com.params["x_range"] = (-0.15, 0.15)
        self.events.randomize_base_com.params["y_range"] = (-0.15, 0.15)
        self.events.randomize_base_com.params["z_range"] = (-0.15, 0.15)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.55, 1.45)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.40, 1.60)
        self.events.base_external_force_torque.params["force_range"] = (-60.0, 60.0)
        self.events.base_external_force_torque.params["torque_range"] = (-3.0, 3.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-1.5, 1.5), "y": (-1.5, 1.5)}


@configclass
class RobotBaselineOOD2xEnvCfg(RobotBaselineEnvCfg):
    """OOD eval for the MLP baseline: 2x DR perturbation, no trial structure.

    Training DR -> OOD DR (x2 perturbation around nominal):
      friction       [0.5, 1.5]  ->  [0.1, 2.0]
      mass scale     [0.9, 1.1]  ->  [0.8, 1.2]
      inertia scale  [0.8, 1.2]  ->  [0.6, 1.4]
      CoM offset     +-0.05 m    ->  +-0.10 m
      stiffness      [0.85,1.15] ->  [0.70, 1.30]
      damping        [0.80,1.20] ->  [0.60, 1.40]
      ext. force     +-20 N      ->  +-40 N
      ext. torque    +-1.0 Nm    ->  +-2.0 Nm
      push vel       +-0.5 m/s   ->  +-1.0 m/s
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]
        self.events.physics_material.params["static_friction_range"] = (0.1, 2.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 2.0)
        self.events.randomize_base_mass.params["mass_distribution_params"] = (0.8, 1.2)
        self.events.randomize_base_inertia.params["scale_range"] = (0.6, 1.4)
        self.events.randomize_base_com.params["x_range"] = (-0.10, 0.10)
        self.events.randomize_base_com.params["y_range"] = (-0.10, 0.10)
        self.events.randomize_base_com.params["z_range"] = (-0.10, 0.10)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.70, 1.30)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.60, 1.40)
        self.events.base_external_force_torque.params["force_range"] = (-40.0, 40.0)
        self.events.base_external_force_torque.params["torque_range"] = (-2.0, 2.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}


@configclass
class RobotOODEval2xEnvCfg(RobotEnvCfg):
    """OOD evaluation config for TXL: 2x every DR range vs. training, multi-trial.

    Training DR -> OOD DR (x2 perturbation around nominal):
      friction       [0.5, 1.5]  ->  [0.1, 2.0]
      mass scale     [0.9, 1.1]  ->  [0.8, 1.2]
      inertia scale  [0.8, 1.2]  ->  [0.6, 1.4]
      CoM offset     +-0.05 m    ->  +-0.10 m
      stiffness      [0.85,1.15] ->  [0.70, 1.30]
      damping        [0.80,1.20] ->  [0.60, 1.40]
      ext. force     +-20 N      ->  +-40 N
      ext. torque    +-1.0 Nm    ->  +-2.0 Nm
      push vel       +-0.5 m/s   ->  +-1.0 m/s
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]
        self.events.physics_material.params["static_friction_range"] = (0.1, 2.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 2.0)
        self.events.randomize_base_mass.params["mass_distribution_params"] = (0.8, 1.2)
        self.events.randomize_base_inertia.params["scale_range"] = (0.6, 1.4)
        self.events.randomize_base_com.params["x_range"] = (-0.10, 0.10)
        self.events.randomize_base_com.params["y_range"] = (-0.10, 0.10)
        self.events.randomize_base_com.params["z_range"] = (-0.10, 0.10)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.70, 1.30)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.60, 1.40)
        self.events.base_external_force_torque.params["force_range"] = (-40.0, 40.0)
        self.events.base_external_force_torque.params["torque_range"] = (-2.0, 2.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}


@configclass
class RobotTxlRandomEnvCfg(RobotEnvCfg):
    """Config 4 — TXL with fully random trial length and episode length.

    Unlike Config 3 (2-phase: tau switches 5s → 15s at iter 20k), this config
    samples both tau and the adaptation budget u independently per env per
    episode throughout all of training — no phase transition:

        tau ~ Uniform(5 s, 15 s)   per env per episode
        u   ~ Uniform(0,  135 s)   per env per episode
        num_trials = floor(u / tau) + 1

    Max episode: tau=5 s, u=135 s → 28 trials × 5 s = 140 s < EPISODE_LENGTH_S_MAX.
    """

    def __post_init__(self):
        super().__post_init__()
        self.events.sample_trial_schedule.params = {
            "trial_length_s_range": (5.0, 15.0),
            "adaptation_budget_s_max": 135.0,
        }


@configclass
class RobotTxlRandomOOD2xEnvCfg(RobotTxlRandomEnvCfg):
    """2× OOD evaluation for TXL-Random: full 2× DR ranges + random trial schedule."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]
        self.events.physics_material.params["static_friction_range"] = (0.1, 2.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 2.0)
        self.events.randomize_base_mass.params["mass_distribution_params"] = (0.8, 1.2)
        self.events.randomize_base_inertia.params["scale_range"] = (0.6, 1.4)
        self.events.randomize_base_com.params["x_range"] = (-0.10, 0.10)
        self.events.randomize_base_com.params["y_range"] = (-0.10, 0.10)
        self.events.randomize_base_com.params["z_range"] = (-0.10, 0.10)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.70, 1.30)
        self.events.randomize_actuator_gains.params["damping_distribution_params"] = (0.60, 1.40)
        self.events.base_external_force_torque.params["force_range"] = (-40.0, 40.0)
        self.events.base_external_force_torque.params["torque_range"] = (-2.0, 2.0)
        self.events.push_robot.params["velocity_range"] = {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}


# ── ExtCap20 variants: 2× OOD but ext_force capped at training range ±20 N ────

@configclass
class RobotBaselineOOD2xExtCap20EnvCfg(RobotBaselineOOD2xEnvCfg):
    """2× OOD for Baseline — ext_force held at training range ±20 N (all other DR at 2×)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.base_external_force_torque.params["force_range"] = (-20.0, 20.0)


@configclass
class RobotOODEval2xExtCap20EnvCfg(RobotOODEval2xEnvCfg):
    """2× OOD for TXL — ext_force held at training range ±20 N (all other DR at 2×)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.base_external_force_torque.params["force_range"] = (-20.0, 20.0)


@configclass
class RobotTxlRandomOOD2xExtCap20EnvCfg(RobotTxlRandomOOD2xEnvCfg):
    """2× OOD for TXL-Random — ext_force held at training range ±20 N (all other DR at 2×)."""

    def __post_init__(self):
        super().__post_init__()
        self.events.base_external_force_torque.params["force_range"] = (-20.0, 20.0)


# ── Rough-field eval — 2-5 cm bumps, training-distribution DR ─────────────────
#
# Same DR as training (1× scale). Only difference vs the in-distribution eval
# tasks is the terrain: rough heightfield instead of cobblestone. Tests
# terrain robustness in isolation.


@configclass
class RobotRoughFieldEnvCfg(RobotEnvCfg):
    """TXL on rough field (2-5 cm bumps). Training-distribution DR."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator = ROUGH_FIELD_CFG
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.terrain_levels = None  # type: ignore[assignment]
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]


@configclass
class RobotBaselineRoughFieldEnvCfg(RobotBaselineEnvCfg):
    """MLP baseline on rough field. Training-distribution DR, single-trial."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator = ROUGH_FIELD_CFG
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.terrain_levels = None  # type: ignore[assignment]
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]


@configclass
class RobotTxlRandomRoughFieldEnvCfg(RobotTxlRandomEnvCfg):
    """TXL-Random on rough field. Training-distribution DR, random trial schedule."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 100
        self.scene.terrain.terrain_generator = ROUGH_FIELD_CFG
        self.scene.terrain.terrain_generator.num_rows = 5
        self.scene.terrain.terrain_generator.num_cols = 4
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
        self.curriculum = CurriculumCfg()
        self.curriculum.terrain_levels = None  # type: ignore[assignment]
        self.curriculum.lin_vel_cmd_levels = None  # type: ignore[assignment]


# ─────────────────────────────────────────────────────────────────────────────
# TXL-Hard — extended-DR + rough-terrain + longer trial budget training variant.
# ─────────────────────────────────────────────────────────────────────────────
# Combines four extensions vs. TXL-P12:
#   (1) Wider DR — every physical-parameter range matches the current 2× OOD eval
#       (friction [0.1, 2.0], mass [0.8, 1.2], inertia [0.6, 1.4], CoM ±0.10,
#        stiffness [0.70, 1.30], damping [0.60, 1.40], ext_force ±40 N,
#        ext_torque ±2.0 N·m, push velocity ±1.0 m/s in x, y AND z).
#   (2) Rough terrain — three sub-terrains (flat / random_rough / boxes), with
#       terrain_levels_vel curriculum enabled.
#   (3) Additional DR axes — push velocity z (new), increased restitution
#       range (was [0.0, 0.15] → [0.0, 0.30]), increased action delay range
#       (was 1–2 → 1–3 policy steps).
#   (4) Longer trial budget — Phase 2 τ = 20 s, U_max = 300 s, max 15 trials.
#       Episode length cap raised from 155 s to 310 s.
TXL_HARD_PHASE2_LENGTH_S: float = 20.0
TXL_HARD_PHASE2_BUDGET_S: float = 300.0
TXL_HARD_EPISODE_MAX_S: float = TXL_HARD_PHASE2_LENGTH_S * 15 + 10.0  # 310 s


TXL_HARD_TERRAIN_CFG = terrain_gen.TerrainGeneratorCfg(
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
        "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.30),
        "random_rough": terrain_gen.HfRandomUniformTerrainCfg(
            proportion=0.30,
            noise_range=(0.01, 0.06),
            noise_step=0.01,
            border_width=0.25,
        ),
        "boxes": terrain_gen.MeshRandomGridTerrainCfg(
            proportion=0.20,
            grid_width=0.45,
            grid_height_range=(0.05, 0.20),
            platform_width=2.0,
        ),
        "hf_pyramid_slope": terrain_gen.HfPyramidSlopedTerrainCfg(
            proportion=0.20,
            slope_range=(0.0, 0.4),
            platform_width=2.0,
            border_width=0.25,
        ),
    },
)


@configclass
class RobotTxlHardEnvCfg(RobotEnvCfg):
    """TXL training under extended (2×-equivalent) DR and a longer trial
    budget.  This is the 'extra' training variant referenced in the report
    appendix.  Differences vs. RobotEnvCfg (TXL-P12 training):

    DR widened to match the 2× OOD eval ranges:
        friction       [0.5, 1.5]  →  [0.1, 2.0]
        mass scale     [0.9, 1.1]  →  [0.8, 1.2]
        inertia scale  [0.8, 1.2]  →  [0.6, 1.4]
        CoM offset     ±0.05 m     →  ±0.10 m
        stiffness      [0.85,1.15] →  [0.70, 1.30]
        damping        [0.80,1.20] →  [0.60, 1.40]
        ext. force     ±20 N       →  ±40 N
        ext. torque    ±1.0 N·m    →  ±2.0 N·m
        push vel       ±0.5 m/s    →  ±1.0 m/s  (x, y, z — z is new)

    Additional axes:
        restitution    [0.0, 0.15] →  [0.0, 0.30]
        action delay   1–2 steps   →  1–3 steps

    Terrain: rough (4 sub-terrains: flat 30 % / random_rough 30 % / boxes
    20 % / hf_pyramid_slope 20 %).  Rough-terrain physics is ≈ 12–18×
    slower per iteration than flat — pair this config with --num_envs 512
    to keep per-iter time tractable.

    Trial schedule:
        Phase 1 (iter 0–10 000):   τ = 5  s, U_max = 45  s
        Phase 2 (iter 10 000+ ):  τ = 20 s, U_max = 300 s, max 15 trials
        Episode length cap:       310 s
    """

    def __post_init__(self):
        super().__post_init__()

        # ── (1) Wider DR — physical parameters at 2× eval ranges ────────────
        self.events.physics_material.params["static_friction_range"]  = (0.1, 2.0)
        self.events.physics_material.params["dynamic_friction_range"] = (0.1, 2.0)
        self.events.physics_material.params["restitution_range"]      = (0.0, 0.30)
        self.events.randomize_base_mass.params["mass_distribution_params"]      = (0.8, 1.2)
        self.events.randomize_base_inertia.params["scale_range"]                = (0.6, 1.4)
        self.events.randomize_base_com.params["x_range"]                        = (-0.10, 0.10)
        self.events.randomize_base_com.params["y_range"]                        = (-0.10, 0.10)
        self.events.randomize_base_com.params["z_range"]                        = (-0.10, 0.10)
        self.events.randomize_actuator_gains.params["stiffness_distribution_params"] = (0.70, 1.30)
        self.events.randomize_actuator_gains.params["damping_distribution_params"]   = (0.60, 1.40)
        self.events.base_external_force_torque.params["force_range"]   = (-40.0, 40.0)
        self.events.base_external_force_torque.params["torque_range"]  = (-2.0, 2.0)
        # (3) New axis — push velocity in z, in addition to x and y at 2× range
        self.events.push_robot.params["velocity_range"] = {
            "x": (-1.0, 1.0),
            "y": (-1.0, 1.0),
            "z": (-0.3, 0.3),
        }

        # ── (3) Extended action-delay range — 1–3 policy steps ──────────────
        self.actions.JointPositionAction.min_delay = 1
        self.actions.JointPositionAction.max_delay = 3

        # ── (2) Rough terrain — ENABLED (4 sub-terrains: flat / random_rough
        # / boxes / hf_pyramid_slope, defined in TXL_HARD_TERRAIN_CFG at the
        # top of this file).  Rough-terrain physics is ~12-18× slower per
        # iteration than flat — pair this with --num_envs 512 to keep the
        # per-iter time tractable.
        self.scene.terrain.terrain_generator = TXL_HARD_TERRAIN_CFG

        # ── (4) Longer trial budget — Phase 2 extended to τ = 20 s, U = 300 s
        self.events.sample_trial_schedule.params = {
            "trial_length_s":          TRIAL_PHASE1_LENGTH_S,    # Phase 1 unchanged at 5 s
            "adaptation_budget_s_max": TRIAL_PHASE1_BUDGET_S,    # Phase 1 unchanged at 45 s
            "phase2_trial_length_s":   TXL_HARD_PHASE2_LENGTH_S, # 20 s (was 15 s)
            "phase2_budget_s_max":     TXL_HARD_PHASE2_BUDGET_S, # 300 s (was 135 s)
            "phase2_start_steps":      TRIAL_PHASE2_START_STEPS, # iter 10 000 (unchanged)
        }
        # Raise the Isaac Lab hard episode-length cap to accommodate longer Phase 2.
        self.episode_length_s = TXL_HARD_EPISODE_MAX_S


@configclass
class RobotTxlHardPlayEnvCfg(RobotTxlHardEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges


# ──────────────────────────────────────────────────────────────────────────────
# CPF (Continue Past Fall) variant — bad_orientation / base_contact treated as
# trial-level failures instead of episode-level terminations.  Pose-resets on
# fall, KV cache persists into next trial within the same episode.  Trained
# policy learns to use failure-conditioned context for in-context recovery.
# ──────────────────────────────────────────────────────────────────────────────

@configclass
class RobotTxlCpfEnvCfg(RobotEnvCfg):
    """TXL with continue-past-fall training semantics.

    Same DR / trial schedule / reward structure as the canonical TXL env,
    but ``bad_orientation`` and ``base_contact`` are stripped from
    ``TerminationsCfg`` and re-installed as a per-step EventTerm that calls
    ``detect_fall_and_force_boundary``.  The episode now ends only via
    ``trial_count_complete`` (assigned trial count exhausted), so the KV
    cache persists across falls within an episode.  Matches the eval-time
    ``--continue_past_fall`` semantics in eval_ood.py.
    """

    def __post_init__(self):
        super().__post_init__()

        # 1) Remove bad_orientation and base_contact from terminations.
        self.terminations.bad_orientation = None
        self.terminations.base_contact    = None

        # 2) Add a per-step event that detects the same predicates and forces
        #    a trial boundary instead of episode termination.  interval_range_s
        #    (0.0, 0.0) ⇒ fires every step (same idiom as trial_step_hook).
        self.events.failure_to_trial_boundary = EventTerm(
            func=mdp.detect_fall_and_force_boundary,
            mode="interval",
            interval_range_s=(0.0, 0.0),
            is_global_time=False,
            params={
                "limit_angle":        1.2,
                "contact_threshold":  100.0,
                "contact_sensor_cfg": SceneEntityCfg(
                    "contact_forces", body_names="base"
                ),
            },
        )


@configclass
class RobotTxlCpfPlayEnvCfg(RobotTxlCpfEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.scene.terrain.terrain_generator.num_rows = 2
        self.scene.terrain.terrain_generator.num_cols = 1
        self.commands.base_velocity.ranges = self.commands.base_velocity.limit_ranges
