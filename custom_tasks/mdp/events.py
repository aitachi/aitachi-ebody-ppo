"""Events for the custom tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def pull_up_force(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  force_start: float = 150.0,
  force_hold_steps: int = 48_000,
  force_end_steps: int = 100_000,
  upright_gz_threshold: float = -0.8,
  standing_pelvis_z: float = 0.6,
) -> None:
  """Assistive upward force curriculum (ported from HoST, RSS 2025).

  Applies a constant world-frame +Z force to the given bodies while the robot
  is NOT upright (projected_gravity_z above the threshold), so early training
  regularly experiences standing. HoST anneals per-env on success; this port
  uses a hold-then-anneal schedule: constant ``force_start`` for
  ``force_hold_steps`` decision steps, then linear to zero at
  ``force_end_steps``. Runs at mode="step": the wrench is rewritten every
  step, which also clears it once the robot is upright or annealed.
  """
  del env_ids  # step mode: applied to all envs.

  asset: Entity = env.scene[asset_cfg.name]
  body_ids = asset_cfg.body_ids
  num_bodies = len(body_ids) if isinstance(body_ids, list) else asset.num_bodies

  step = env.common_step_counter
  if step <= force_hold_steps:
    force_mag = force_start
  else:
    progress = min(
      1.0,
      max(0.0, (step - force_hold_steps) / max(force_end_steps - force_hold_steps, 1)),
    )
    force_mag = force_start * (1.0 - progress)

  asset_z = asset.data.root_link_pos_w[:, 2]
  needs_help = (asset.data.projected_gravity_b[:, 2] > upright_gz_threshold) | (
    asset_z < standing_pelvis_z
  )

  forces = torch.zeros(env.num_envs, num_bodies, 3, device=env.device)
  forces[:, :, 2] = (force_mag * needs_help.float()).unsqueeze(-1)
  torques = torch.zeros_like(forces)
  asset.write_external_wrench_to_sim(forces, torques, body_ids=body_ids)
