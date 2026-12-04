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
  std: float = 0.15,
) -> torch.Tensor:
  """Dense reward for raising the pelvis toward nominal standing height.

  Linear in height (gradient everywhere, unlike an exp kernel which is
  flat when lying) plus a bonus term near the target.
  """
  asset: Entity = env.scene[asset_cfg.name]
  height = asset.data.root_link_pos_w[:, 2]
  linear = torch.clamp(height / target_height, min=0.0, max=1.0)
  bonus = torch.exp(-torch.square((height - target_height) / std))
  return 0.7 * linear + 0.3 * bonus


def pelvis_height_obs(env: ManagerBasedRlEnv, asset_cfg, scale: float = 1.0):
  """Normalized pelvis world height observation."""
  asset: Entity = env.scene[asset_cfg.name]
  return (asset.data.root_link_pos_w[:, 2:3]) / scale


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
    self.phase = torch.tensor(
      phases, device=env.device, dtype=torch.float32
    ).unsqueeze(0)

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
    target = self.default_joint_pos[:, asset_cfg.joint_ids] + self.amplitude * torch.sin(
      phase_t.unsqueeze(1) + self.phase
    )
    current = asset.data.joint_pos[:, asset_cfg.joint_ids]
    error_squared = torch.square(current - target)
    return torch.exp(-torch.mean(error_squared / (std**2), dim=1))
