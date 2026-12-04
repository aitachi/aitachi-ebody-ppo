"""Reward and observation terms for the dance task."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def pelvis_height(
  env: ManagerBasedRlEnv,
  asset_cfg,
  target_height: float,
  std: float = 0.12,
) -> torch.Tensor:
  """Dense reward for raising the pelvis toward nominal standing height.

  Linear in height (gradient everywhere, unlike an exp kernel which is
  flat when lying) plus a bonus term near the target. Mixture 0.5/0.5:
  the linear term bootstraps from lying, the equal-weight exp term makes
  a full stand clearly better than a half-squat.
  """
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2]
  linear = torch.clamp(height / target_height, min=0.0, max=1.0)
  bonus = torch.exp(-torch.square((height - target_height) / std))
  return 0.5 * linear + 0.5 * bonus


def pelvis_height_obs(env: ManagerBasedRlEnv, asset_cfg, scale: float = 1.0):
  """Normalized pelvis world height observation."""
  asset: Entity = env.scene[asset_cfg.name]
  return (asset.data.root_link_pos_w[:, 2:3]) / scale


##
# Get-up task rewards ported from HoST (Sage-PhysicalAI/HoST, RSS 2025).
##


def torso_upright(
  env: ManagerBasedRlEnv,
  asset_cfg,
  std: float = 0.7,
) -> torch.Tensor:
  """Smooth torso-uprightness reward on projected gravity z.

  exp kernel with std 0.7 keeps a gradient while lying (0.13), unlike the
  default upright term which is ~0 off-vertical.
  """
  asset: Entity = env.scene[asset_cfg.name]
  gz = asset.data.projected_gravity_b[:, 2]
  return torch.exp(-torch.square((-gz - 1.0) / std))


def torso_height(
  env: ManagerBasedRlEnv,
  asset_cfg,
  target_height: float = 1.0,
  std: float = 0.25,
) -> torch.Tensor:
  """Dense torso height reward (hybrid linear + exp, HoST head-height analog)."""
  asset: Entity = env.scene[asset_cfg.name]
  z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2].squeeze(-1)
  linear = torch.clamp(z / target_height, min=0.0, max=1.0)
  bonus = torch.exp(-torch.square((z - target_height) / std))
  return 0.5 * linear + 0.5 * bonus


def feet_under_base(
  env: ManagerBasedRlEnv,
  asset_cfg,
  base_cfg,
  sigma: float = 2.0,
  max_foot_z: float = 0.3,
  min_pelvis_z: float = 0.45,
) -> torch.Tensor:
  """Reward feet pulling underneath the base while getting up (HoST style)."""
  asset: Entity = env.scene[asset_cfg.name]
  feet_xy = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
  feet_z = asset.data.body_link_pos_w[:, asset_cfg.body_ids, 2]
  base_xy = env.scene[base_cfg.name].data.root_link_pos_w[:, None, :2]
  pelvis_z = env.scene[base_cfg.name].data.root_link_pos_w[:, 2:3]
  d2 = torch.square(feet_xy - base_xy).sum(dim=-1)
  reward = torch.exp(-sigma * d2)
  gate = (feet_z < max_foot_z).float() * (pelvis_z > min_pelvis_z).float()
  return (reward * gate).mean(dim=-1)


def shank_vertical(
  env: ManagerBasedRlEnv,
  asset_cfg,
  base_cfg,
  std: float = 0.2,
  min_pelvis_z: float = 0.45,
) -> torch.Tensor:
  """Reward vertical shanks (knee above ankle) once the pelvis is up.

  knee bodies come from asset_cfg, ankle bodies from base_cfg.
  """
  asset: Entity = env.scene[asset_cfg.name]
  knee_pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  ankle = env.scene[base_cfg.name]
  ankle_ids = base_cfg.body_ids
  ankle_pos = ankle.data.body_link_pos_w[:, ankle_ids, :]
  shank = knee_pos - ankle_pos
  vertical = shank[:, :, 2] / shank.norm(dim=-1).clamp(min=1e-6)
  reward = torch.exp(-torch.square((vertical - 1.0) / std)).mean(dim=-1)
  pelvis_z = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
  return reward * (pelvis_z > min_pelvis_z).float()


def ankles_flat(
  env: ManagerBasedRlEnv,
  asset_cfg,
  std: float = 0.15,
  min_pelvis_z: float = 0.45,
) -> torch.Tensor:
  """Reward flat feet (ankle pitch/roll near zero) once the pelvis is up."""
  asset: Entity = env.scene[asset_cfg.name]
  ankle_pos = asset.data.joint_pos[:, asset_cfg.joint_ids].abs().mean(dim=-1)
  reward = torch.exp(-torch.square(ankle_pos / std))
  pelvis_z = asset.data.root_link_pos_w[:, 2]
  return reward * (pelvis_z > min_pelvis_z).float()


def dance_phase(env: ManagerBasedRlEnv, period: float) -> torch.Tensor:
  """Phase clock observation for the dance rhythm: [sin, cos] of 2*pi*t/T."""
  t = env.episode_length_buf * env.step_dt
  phase = 2.0 * torch.pi * t / period
  return torch.stack([torch.sin(phase), torch.cos(phase)], dim=1)


class dance_rhythm:
  """Reward tracking a sinusoidal joint-position dance choreography.

  The target for joint j is default_pos[j] + amp[j] * sin(2*pi*t/T + phase[j]),
  where amp and phase are set per joint via regex groups. Reward is
  exp(-mean(((q - q_target) / std)^2)), following `variable_posture`.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    asset: Entity = env.scene[cfg.params["asset_cfg"].name]
    default_joint_pos = asset.data.default_joint_pos
    assert default_joint_pos is not None
    self.default_joint_pos = default_joint_pos

    asset_cfg = cfg.params["asset_cfg"]
    _, joint_names = asset.find_joints(
      asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order
    )

    _, _, amplitudes = resolve_matching_names_values(
      data=cfg.params["amplitude"], list_of_strings=joint_names
    )
    self.amplitude = torch.tensor(
      amplitudes, device=env.device, dtype=torch.float32
    ).unsqueeze(0)

    _, _, phases = resolve_matching_names_values(
      data=cfg.params["phase"], list_of_strings=joint_names
    )
    self.phase = torch.tensor(phases, device=env.device, dtype=torch.float32).unsqueeze(
      0
    )

  def reset(self, env_ids: torch.Tensor) -> None:
    pass

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    asset_cfg,
    amplitude: dict,
    phase: dict,
    std: float,
    period: float,
  ) -> torch.Tensor:
    del amplitude, phase  # Unused.

    asset: Entity = env.scene[asset_cfg.name]
    t = env.episode_length_buf * env.step_dt
    phase_t = 2.0 * torch.pi * t / period
    target = self.default_joint_pos[
      :, asset_cfg.joint_ids
    ] + self.amplitude * torch.sin(phase_t.unsqueeze(1) + self.phase)
    current = asset.data.joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current - target)
    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))


def feet_close(
  env: ManagerBasedRlEnv,
  asset_cfg,
  base_cfg,
  sigma: float = 0.3,
  max_distance: float = 0.45,
  min_pelvis_z: float = 0.6,
) -> torch.Tensor:
  """Reward feet at shoulder-ish width (HoST style_feet_distance analog)."""
  asset: Entity = env.scene[asset_cfg.name]
  feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
  d = (feet[:, 0, :2] - feet[:, 1, :2]).norm(dim=-1)
  reward = torch.exp(-torch.square((d - max_distance) / sigma).clamp(min=0.0))
  pelvis_z = env.scene[base_cfg.name].data.root_link_pos_w[:, 2]
  return reward * (pelvis_z > min_pelvis_z).float()


def arms_near_body(
  env: ManagerBasedRlEnv,
  asset_cfg,
  std: float = 0.25,
  min_pelvis_z: float = 0.6,
) -> torch.Tensor:
  """Reward shoulder/elbow joints near default once standing (no flared arms)."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.joint_pos[:, asset_cfg.joint_ids]
  default = asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  err = (q - default).abs().mean(dim=-1)
  reward = torch.exp(-torch.square(err / std))
  pelvis_z = asset.data.root_link_pos_w[:, 2]
  return reward * (pelvis_z > min_pelvis_z).float()


def dance_steps(
  env: ManagerBasedRlEnv,
  period: float,
  height: float,
) -> torch.Tensor:
  """Alternate a lifted swing foot and a loaded stance foot to the rhythm."""
  phase = dance_phase(env, period)[:, 0]
  swing = torch.stack((phase, -phase), dim=-1).clamp_min(0.0)
  swing = ((swing - 0.15) / 0.85).clamp(0.0, 1.0)
  heights = env.scene["foot_height_scan"].data.heights
  contact = env.scene["feet_ground_contact"].data.found > 0
  clearance = torch.exp(-((heights - height * swing) / 0.035).square())
  support = torch.where(contact, 1.0 - swing, swing)
  return (0.5 * clearance + 0.5 * support).mean(dim=-1)


def getup_launch_cost(
  env: ManagerBasedRlEnv,
  max_rise_speed: float,
) -> torch.Tensor:
  """Discourage ballistic pelvis motion and rising without floor support."""
  robot = env.scene["robot"]
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  rise = robot.data.root_link_lin_vel_w[:, 2].clamp_min(0.0)
  supported = (env.scene["getup_floor_contact"].data.found > 0).any(dim=-1)
  airborne = (~supported) & (z > 0.28)
  return (rise - max_rise_speed).clamp_min(0.0).square() + airborne.float()


def dance_contact_tracking(
  env: ManagerBasedRlEnv,
  period: float,
  height: float,
) -> torch.Tensor:
  """Pay for swing elevation only when the opposite foot supports the body."""
  phase = dance_phase(env, period)[:, 0]
  swing = torch.stack((phase, -phase), dim=-1).clamp_min(0.0)
  swing = ((swing - 0.10) / 0.90).clamp(0.0, 1.0)
  foot_height = env.scene["foot_height_scan"].data.heights
  contact = env.scene["feet_ground_contact"].data.found > 0
  clearance = ((foot_height - 0.005) / height).clamp(0.0, 1.0)
  target_error = (clearance - swing).abs()
  supported_lift = swing * clearance * contact.flip(dims=(-1,))
  stance = (1.0 - swing) * contact * (1.0 - clearance)
  return (1.2 * supported_lift + 0.4 * stance - 0.35 * target_error).mean(dim=-1)


class getup_recovery_constraint:
  """Carry the cost of a ballistic ascent through the rest of the rollout."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.air_time = torch.zeros(env.num_envs, device=env.device)
    self.violation = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | slice | None = None):
    if env_ids is None:
      env_ids = slice(None)
    self.air_time[env_ids] = 0.0
    self.violation[env_ids] = False

  def __call__(self, env: ManagerBasedRlEnv, max_rise_speed: float) -> torch.Tensor:
    robot = env.scene["robot"]
    z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    rise = robot.data.root_link_lin_vel_w[:, 2]
    supported = (env.scene["getup_floor_contact"].data.found > 0).any(dim=-1)
    air = (~supported) & (z > 0.28)
    self.air_time.copy_(torch.where(air, self.air_time + env.step_dt, 0.0))
    self.violation |= (rise > 1.45) | (self.air_time > 0.10)
    return (
      (rise - max_rise_speed).clamp_min(0.0).square()
      + air.float()
      + self.violation.float()
    )


def dance_beat_alignment(
  env: ManagerBasedRlEnv,
  period: float,
  height: float,
) -> torch.Tensor:
  """Reward the requested supported swing and double-support beat phases."""
  phase = dance_phase(env, period)[:, 0]
  swing = torch.stack((phase, -phase), dim=-1).clamp_min(0.0)
  expected = swing > 0.5
  foot_height = env.scene["foot_height_scan"].data.heights
  contact = env.scene["feet_ground_contact"].data.found > 0
  clearance = ((foot_height - 0.01) / (height - 0.01)).clamp(0.0, 1.0)
  effective_lift = (~contact) & (foot_height > 0.035) & contact.flip(dims=(-1,))
  stance = contact & (~expected)
  swing_score = torch.where(expected, 0.6 * clearance + 0.4 * effective_lift, 0.0)
  beat_match = (effective_lift == expected).all(dim=-1) & (contact.sum(dim=-1) >= 1)
  return swing_score.sum(dim=-1) + 0.4 * stance.float().mean(dim=-1) + 0.8 * beat_match


def getup_supported_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
  """Reward controlled lifting while the robot has support from the floor."""
  robot = env.scene["robot"]
  z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  rise = robot.data.root_link_lin_vel_w[:, 2].clamp_min(0.0)
  contact = (env.scene["getup_floor_contact"].data.found > 0).any(dim=-1)
  transition = ((z - 0.28) / 0.38).clamp(0.0, 1.0)
  slow_rise = torch.exp(-(rise / 0.75).square())
  return transition * slow_rise * contact


def dance_swing_joint_tracking(
  env: ManagerBasedRlEnv,
  asset_cfg,
  period: float,
) -> torch.Tensor:
  """Give the swing leg a bend-and-lift reference synchronized to the beat."""
  robot = env.scene[asset_cfg.name]
  phase = dance_phase(env, period)[:, 0]
  swing = torch.stack((phase, -phase), dim=-1).clamp_min(0.0)
  default = robot.data.default_joint_pos[:, asset_cfg.joint_ids].reshape(-1, 2, 3)
  actual = robot.data.joint_pos[:, asset_cfg.joint_ids].reshape(-1, 2, 3)
  bend = actual.new_tensor([-0.32, 0.60, -0.17])
  target = default + swing.unsqueeze(-1) * bend
  return torch.exp(-((actual - target) / 0.22).square().mean(dim=(-1, -2)))


def dance_support_shift(
  env: ManagerBasedRlEnv, asset_cfg, period: float
) -> torch.Tensor:
  """Reward shifting pelvis weight toward the foot that should support the step."""
  robot = env.scene[asset_cfg.name]
  phase = dance_phase(env, period)[:, 0]
  # Use the signed separation of the actual feet along the base lateral axis.
  feet = robot.data.site_pos_w[:, asset_cfg.site_ids, :2]
  stance_axis = torch.nn.functional.normalize(feet[:, 0] - feet[:, 1], dim=-1)
  pelvis_offset = robot.data.root_link_pos_w[:, :2] - feet.mean(dim=1)
  lateral_offset = (pelvis_offset * stance_axis).sum(dim=-1)
  return torch.exp(-((lateral_offset + 0.045 * phase) / 0.08).square())


class supported_standing_bonus:
  """Pay for standing after a controlled floor-supported ascent."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    del cfg
    self.air_time = torch.zeros(env.num_envs, device=env.device)
    self.stable_time = torch.zeros_like(self.air_time)
    self.violated = torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)

  def reset(self, env_ids: torch.Tensor | slice | None = None):
    ids = slice(None) if env_ids is None else env_ids
    self.air_time[ids] = 0.0
    self.stable_time[ids] = 0.0
    self.violated[ids] = False

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    robot = env.scene["robot"]
    z = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    velocity = robot.data.root_link_lin_vel_w
    supported = (env.scene["getup_floor_contact"].data.found > 0).any(dim=-1)
    feet = (env.scene["feet_ground_contact"].data.found > 0).all(dim=-1)
    air = (~supported) & (z > 0.28)
    self.air_time.copy_(torch.where(air, self.air_time + env.step_dt, 0.0))
    self.violated |= (self.air_time > 0.12) | (velocity[:, 2] > 1.5)
    stable = (
      (z >= 0.68)
      & feet
      & (robot.data.projected_gravity_b[:, 2] < -0.90)
      & (velocity.norm(dim=-1) < 0.3)
    )
    self.stable_time.copy_(torch.where(stable, self.stable_time + env.step_dt, 0.0))
    return (self.stable_time >= 1.0).float() * (~self.violated)
