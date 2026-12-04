"""Environment configurations for the custom desktop tasks.

All three tasks build on the official Unitree G1 flat-terrain velocity task:
- walk: forward-only velocity commands
- backward: negative (reverse) velocity commands
- dance: zero commands plus a sinusoidal choreography reward
"""

import math

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.custom.mdp import (
  ankles_flat,
  arms_near_body,
  dance_phase,
  dance_rhythm,
  feet_close,
  feet_under_base,
  pelvis_height,
  pelvis_height_obs,
  pull_up_force,
  shank_vertical,
  torso_height,
  torso_upright,
)
from mjlab.tasks.custom.mdp.actions import SlewLimitedJointPositionActionCfg
from mjlab.tasks.custom.mdp.events import floor_clearance_reset
from mjlab.tasks.custom.mdp.rewards import (
  dance_beat_alignment,
  dance_contact_tracking,
  dance_steps,
  dance_support_shift,
  dance_swing_joint_tracking,
  getup_launch_cost,
  getup_recovery_constraint,
  getup_supported_progress,
  supported_standing_bonus,
)
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg


def walk_env_cfg(play: bool = False):
  """Forward walking: velocity commands sampled in [0.4, 1.2] m/s."""
  cfg = unitree_g1_flat_env_cfg(play=play)

  cfg.events["foot_friction"].params["ranges"] = (0.9, 1.4)

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.4, 1.2)
  twist.ranges.lin_vel_y = (-0.2, 0.2)
  twist.ranges.ang_vel_z = (-0.3, 0.3)
  twist.rel_standing_envs = 0.05

  cfg.curriculum = {}
  return cfg


def backward_env_cfg(play: bool = False):
  """Backward walking: velocity commands sampled in [-1.0, -0.4] m/s."""
  cfg = unitree_g1_flat_env_cfg(play=play)

  cfg.events["foot_friction"].params["ranges"] = (0.9, 1.4)

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-1.0, -0.4)
  twist.ranges.lin_vel_y = (-0.2, 0.2)
  twist.ranges.ang_vel_z = (-0.3, 0.3)
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_standing_envs = 0.05
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0

  cfg.curriculum = {}
  return cfg


def run_env_cfg(play: bool = False):
  """Running: velocity curriculum from walking to running speeds."""
  cfg = unitree_g1_flat_env_cfg(play=play)

  cfg.events["foot_friction"].params["ranges"] = (0.9, 1.4)

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.8, 1.5)
  twist.ranges.lin_vel_y = (-0.2, 0.2)
  twist.ranges.ang_vel_z = (-0.5, 0.5)
  twist.rel_standing_envs = 0.02

  # Wider tracking kernel so the gradient reaches at large errors.
  cfg.rewards["track_linear_velocity"].params["std"] = math.sqrt(1.0)

  # Velocity curriculum: walk -> jog -> run (steps are env steps; 1 iteration
  # with 4096 envs is 98304 steps).
  cfg.curriculum["command_vel"] = CurriculumTermCfg(
    func=mdp.commands_vel,
    params={
      "command_name": "twist",
      "velocity_stages": [
        {"step": 0, "lin_vel_x": (0.8, 1.5), "ang_vel_z": (-0.5, 0.5)},
        {"step": 300 * 98304, "lin_vel_x": (1.2, 2.0)},
        {"step": 900 * 98304, "lin_vel_x": (1.5, 2.5)},
      ],
    },
  )
  return cfg


def getup_env_cfg(play: bool = False):
  """Fall recovery: spawn lying on the ground, must stand up and stay up.

  Root-state reset offsets are relative to the default standing pose
  (pelvis z=0.793), so z offset -0.65..-0.50 places the pelvis near the
  floor and random roll/pitch deltas knock the robot over.
  """
  cfg = unitree_g1_flat_env_cfg(play=play)

  cfg.events["foot_friction"].params["ranges"] = (0.9, 1.4)

  # Spawn fully-lying (reliable v2 recipe). The two anti-squat gradients are
  # the 0.5/0.5 height mixture (std 0.12, w 3.5) and the loosened pose term
  # (std 0.25, w 2.0) — the earlier half-squat plateau had neither.
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.5, 0.5),
    "y": (-0.5, 0.5),
    "z": (-0.65, -0.50),
    "roll": (-math.pi, math.pi),
    "pitch": (-math.pi / 2, math.pi / 2),
    "yaw": (-math.pi, math.pi),
  }
  cfg.events["reset_base"].params["velocity_range"] = {}

  # No pushes while learning to get up.
  cfg.events.pop("push_robot", None)

  # Stand-in-place commands.
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.0, 0.0)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_standing_envs = 1.0
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0

  # Termination: episodes only end by timeout (robot starts fallen).
  cfg.terminations.pop("fell_over", None)

  # Get-up rewards v3, ported from HoST (Sage-PhysicalAI/HoST, RSS 2025
  # Best Systems Paper Finalist; G1-specific config) with mjlab adaptations:
  #   - assistive pull-up force event (annealed 100N -> 0)
  #   - task: torso orientation + torso height + pelvis height (all dense)
  #   - style (gated at pelvis z>0.45): shank vertical, feet under base,
  #     ankles flat — shape the sit-up -> pivot -> stand phases
  cfg.rewards["getup_height"] = RewardTermCfg(
    func=pelvis_height,
    weight=3.5,
    params={
      "asset_cfg": SceneEntityCfg("robot"),
      "target_height": 0.75,
      "std": 0.12,
    },
  )
  cfg.rewards["torso_upright"] = RewardTermCfg(
    func=torso_upright,
    weight=2.0,
    params={"asset_cfg": SceneEntityCfg("robot"), "std": 0.7},
  )
  cfg.rewards["torso_height"] = RewardTermCfg(
    func=torso_height,
    weight=2.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "target_height": 1.0,
      "std": 0.25,
    },
  )
  cfg.rewards["feet_under_base"] = RewardTermCfg(
    func=feet_under_base,
    weight=2.5,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
      ),
      "base_cfg": SceneEntityCfg("robot"),
      "sigma": 2.0,
      "max_foot_z": 0.3,
      "min_pelvis_z": 0.45,
    },
  )
  cfg.rewards["shank_vertical"] = RewardTermCfg(
    func=shank_vertical,
    weight=4.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", body_names=("left_knee_link", "right_knee_link")
      ),
      "base_cfg": SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
      ),
      "std": 0.2,
      "min_pelvis_z": 0.45,
    },
  )
  cfg.rewards["ankles_flat"] = RewardTermCfg(
    func=ankles_flat,
    weight=4.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", joint_names=(".*_ankle_pitch_joint", ".*_ankle_roll_joint")
      ),
      "std": 0.15,
      "min_pelvis_z": 0.45,
    },
  )

  cfg.rewards["upright"].weight = 0.0  # replaced by torso_upright.
  cfg.rewards["pose"].weight = 1.0
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.25}
  cfg.rewards["track_linear_velocity"].weight = 0.5
  cfg.rewards["track_angular_velocity"].weight = 0.5

  # Assistive pull-up force while not upright, annealed over training
  # (HoST pull_force curriculum; runs every step and clears itself at 0).
  cfg.events["pull_up_force"] = EventTermCfg(
    func=pull_up_force,
    mode="step",
    params={
      "asset_cfg": SceneEntityCfg("robot", body_names=("torso_link",)),
      "force_start": 150.0,
      "force_hold_steps": 2000 * 24,
      "force_end_steps": 4200 * 24,
    },
  )

  # Height observation so the policy knows how high the pelvis is.
  height_obs = ObservationTermCfg(
    func=pelvis_height_obs,
    params={"asset_cfg": SceneEntityCfg("robot"), "scale": 0.8},
  )
  cfg.observations["actor"].terms["pelvis_height"] = height_obs
  cfg.observations["critic"].terms["pelvis_height"] = height_obs

  # Evaluation/play mode: no assistive force.
  if play:
    cfg.events.pop("pull_up_force", None)
  cfg.curriculum = {}
  return cfg


def getup_finetune_env_cfg(play: bool = False):
  """Posture-refinement fine-tune of the get-up skill (no assist force).

  Warm-started from the v3 checkpoint; removes force-hoisting artifacts and
  tightens standing style: symmetric feet at nominal width, arms near the
  body, stricter pose std, stronger stand-still tracking.
  """
  cfg = getup_env_cfg(play=play)

  cfg.events.pop("pull_up_force", None)

  cfg.rewards["feet_close"] = RewardTermCfg(
    func=feet_close,
    weight=2.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
      ),
      "base_cfg": SceneEntityCfg("robot"),
      "max_distance": 0.35,
      "sigma": 0.15,
      "min_pelvis_z": 0.6,
    },
  )
  cfg.rewards["arms_near_body"] = RewardTermCfg(
    func=arms_near_body,
    weight=2.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*_shoulder.*", ".*_elbow.*")),
      "std": 0.25,
      "min_pelvis_z": 0.6,
    },
  )
  cfg.rewards["pose"].params["std_standing"] = {".*": 0.18}
  cfg.rewards["track_linear_velocity"].weight = 1.0
  cfg.rewards["track_angular_velocity"].weight = 1.0
  return cfg


DANCE_AMPLITUDE = {
  # Alternating arm swing.
  "left_shoulder_pitch_joint": 0.6,
  "right_shoulder_pitch_joint": 0.6,
  "left_elbow_joint": 0.35,
  "right_elbow_joint": 0.35,
  "left_shoulder_roll_joint": 0.25,
  "right_shoulder_roll_joint": 0.25,
  "left_shoulder_yaw_joint": 0.2,
  "right_shoulder_yaw_joint": 0.2,
  "left_wrist_roll_joint": 0.25,
  "right_wrist_roll_joint": 0.25,
  "left_wrist_pitch_joint": 0.2,
  "right_wrist_pitch_joint": 0.2,
  "left_wrist_yaw_joint": 0.2,
  "right_wrist_yaw_joint": 0.2,
  # Waist twist and sway.
  "waist_yaw_joint": 0.3,
  "waist_roll_joint": 0.1,
  "waist_pitch_joint": 0.1,
  # Subtle weight shifts; ankles stay quiet for balance.
  "left_hip_pitch_joint": 0.1,
  "right_hip_pitch_joint": 0.1,
  "left_hip_roll_joint": 0.05,
  "right_hip_roll_joint": 0.05,
  "left_hip_yaw_joint": 0.05,
  "right_hip_yaw_joint": 0.05,
  "left_knee_joint": 0.15,
  "right_knee_joint": 0.15,
  "left_ankle_pitch_joint": 0.0,
  "right_ankle_pitch_joint": 0.0,
  "left_ankle_roll_joint": 0.0,
  "right_ankle_roll_joint": 0.0,
}

DANCE_PHASE = {
  "left_shoulder_pitch_joint": 0.0,
  "right_shoulder_pitch_joint": math.pi,
  "left_elbow_joint": math.pi / 4,
  "right_elbow_joint": math.pi + math.pi / 4,
  "left_shoulder_roll_joint": math.pi / 2,
  "right_shoulder_roll_joint": -math.pi / 2,
  "left_shoulder_yaw_joint": 0.0,
  "right_shoulder_yaw_joint": math.pi,
  "left_wrist_roll_joint": 0.0,
  "right_wrist_roll_joint": math.pi,
  "left_wrist_pitch_joint": math.pi / 3,
  "right_wrist_pitch_joint": math.pi + math.pi / 3,
  "left_wrist_yaw_joint": 2 * math.pi / 3,
  "right_wrist_yaw_joint": math.pi + 2 * math.pi / 3,
  "waist_yaw_joint": math.pi / 2,
  "waist_roll_joint": 0.0,
  "waist_pitch_joint": math.pi,
  "left_hip_pitch_joint": math.pi / 2,
  "right_hip_pitch_joint": 3 * math.pi / 2,
  "left_hip_roll_joint": 0.0,
  "right_hip_roll_joint": math.pi,
  "left_hip_yaw_joint": math.pi / 4,
  "right_hip_yaw_joint": math.pi + math.pi / 4,
  "left_knee_joint": math.pi / 2,
  "right_knee_joint": 3 * math.pi / 2,
  "left_ankle_pitch_joint": 0.0,
  "right_ankle_pitch_joint": 0.0,
  "left_ankle_roll_joint": 0.0,
  "right_ankle_roll_joint": 0.0,
}

DANCE_PERIOD_S = 1.6


def dance_env_cfg(play: bool = False):
  """Dancing: stand in place while tracking a sinusoidal choreography."""
  cfg = unitree_g1_flat_env_cfg(play=play)

  cfg.events["foot_friction"].params["ranges"] = (0.9, 1.4)

  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (0.0, 0.0)
  twist.ranges.lin_vel_y = (0.0, 0.0)
  twist.ranges.ang_vel_z = (0.0, 0.0)
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_standing_envs = 1.0
  twist.rel_heading_envs = 0.0
  twist.rel_forward_envs = 0.0

  # Phase clock so the policy can anticipate the rhythm.
  phase_term = ObservationTermCfg(
    func=dance_phase,
    params={"period": DANCE_PERIOD_S},
  )
  cfg.observations["actor"].terms["dance_phase"] = phase_term
  cfg.observations["critic"].terms["dance_phase"] = phase_term

  # Replace the nominal-pose posture reward with the choreography reward.
  del cfg.rewards["pose"]
  cfg.rewards["dance_rhythm"] = RewardTermCfg(
    func=dance_rhythm,
    weight=4.0,
    params={
      "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
      "amplitude": DANCE_AMPLITUDE,
      "phase": DANCE_PHASE,
      "std": 0.35,
      "period": DANCE_PERIOD_S,
    },
  )

  cfg.curriculum = {}
  return cfg


def stepping_dance_env_cfg(play: bool = False):
  """Dance with alternating 8 cm steps, preserving the v1 observation layout."""
  cfg = dance_env_cfg(play=play)
  rhythm = cfg.rewards["dance_rhythm"]
  rhythm.params["amplitude"] = {
    **DANCE_AMPLITUDE,
    **{f"{side}_knee_joint": 0.32 for side in ("left", "right")},
    **{f"{side}_ankle_pitch_joint": 0.14 for side in ("left", "right")},
  }
  cfg.rewards["dance_steps"] = RewardTermCfg(
    func=dance_steps,
    weight=5.0,
    params={"period": DANCE_PERIOD_S, "height": 0.08},
  )
  cfg.rewards["foot_clearance"].weight = 0.0
  return cfg


def grounded_getup_env_cfg(play: bool = False):
  """Recover without assistance, preserving the v3 observation layout."""
  cfg = getup_finetune_env_cfg(play=play)
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    ContactSensorCfg(
      name="getup_floor_contact",
      primary=ContactMatch(mode="subtree", pattern="pelvis", entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found",),
      reduce="netforce",
      num_slots=1,
    ),
  )
  cfg.rewards["getup_launch"] = RewardTermCfg(
    func=getup_launch_cost,
    weight=-6.0,
    params={"max_rise_speed": 0.9},
  )
  return cfg


def balanced_stepping_dance_env_cfg(play: bool = False):
  """Give actual swing clearance and opposite-foot support their own reward."""
  cfg = stepping_dance_env_cfg(play=play)
  cfg.rewards["dance_steps"].func = dance_contact_tracking
  cfg.rewards["dance_steps"].weight = 8.0
  cfg.rewards["dance_rhythm"].weight = 2.0
  cfg.events.pop("push_robot", None)
  return cfg


def floor_grounded_getup_env_cfg(play: bool = False):
  """Recover from plane-aligned reset poses without a depenetration impulse."""
  cfg = grounded_getup_env_cfg(play=play)
  cfg.events["reset_base"] = EventTermCfg(
    func=floor_clearance_reset,
    mode="reset",
    params={"asset_cfg": SceneEntityCfg("robot")},
  )
  cfg.rewards["getup_launch"].params["max_rise_speed"] = 0.7
  cfg.rewards["getup_launch"].weight = -8.0
  return cfg


def constrained_getup_env_cfg(play: bool = False):
  """Penalize unsupported recovery throughout the rollout after a violation."""
  cfg = floor_grounded_getup_env_cfg(play=play)
  cfg.rewards["getup_launch"].func = getup_recovery_constraint
  return cfg


def aligned_dance_env_cfg(play: bool = False):
  """Strengthen the task-specific reward for synchronized foot contact."""
  cfg = balanced_stepping_dance_env_cfg(play=play)
  cfg.rewards["dance_steps"].func = dance_beat_alignment
  cfg.rewards["dance_steps"].weight = 8.0
  return cfg


def supported_getup_env_cfg(play: bool = False):
  """Balance the ascent constraint with dense reward for supported progress."""
  cfg = floor_grounded_getup_env_cfg(play=play)
  cfg.rewards["getup_launch"].weight = -16.0
  cfg.rewards["getup_supported_progress"] = RewardTermCfg(
    func=getup_supported_progress,
    weight=4.0,
  )
  return cfg


def reference_dance_env_cfg(play: bool = False):
  """Use an alternating swing-leg reference to reinforce the foot choreography."""
  cfg = aligned_dance_env_cfg(play=play)
  cfg.rewards["swing_joint_reference"] = RewardTermCfg(
    func=dance_swing_joint_tracking,
    weight=4.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot",
        joint_names=tuple(
          f"{side}_{joint}_joint"
          for side in ("left", "right")
          for joint in ("hip_pitch", "knee", "ankle_pitch")
        ),
        preserve_order=True,
      ),
      "period": DANCE_PERIOD_S,
    },
  )
  cfg.rewards["support_shift"] = RewardTermCfg(
    func=dance_support_shift,
    weight=1.0,
    params={
      "asset_cfg": SceneEntityCfg(
        "robot", site_names=("left_foot", "right_foot"), preserve_order=True
      ),
      "period": DANCE_PERIOD_S,
    },
  )
  return cfg


def smooth_supported_getup_env_cfg(play: bool = False):
  """Train the recovery with motor targets changing at a bounded rate."""
  cfg = supported_getup_env_cfg(play=play)
  old = cfg.actions["joint_pos"]
  cfg.actions["joint_pos"] = SlewLimitedJointPositionActionCfg(
    entity_name=old.entity_name,
    actuator_names=old.actuator_names,
    scale=old.scale,
    offset=old.offset,
    preserve_order=old.preserve_order,
    use_default_offset=old.use_default_offset,
    action_units_per_second=20.0,
  )
  cfg.rewards["getup_launch"].weight = -8.0
  return cfg


def rewarded_supported_getup_env_cfg(play: bool = False):
  """Reward verified supported recovery without penalizing standing after misses."""
  cfg = floor_grounded_getup_env_cfg(play=play)
  cfg.rewards["supported_standing_bonus"] = RewardTermCfg(
    func=supported_standing_bonus,
    weight=6.0,
  )
  return cfg
