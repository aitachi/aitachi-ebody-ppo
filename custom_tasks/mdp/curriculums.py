"""Curriculum terms for the custom tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def getup_spawn_curriculum(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  event_name: str,
  stages: list[dict],
) -> dict[str, torch.Tensor]:
  """Reverse spawn curriculum for the get-up task.

  Starts episodes near standing (small z/roll/pitch offsets) so the policy
  first learns what full standing feels like, then progressively deepens the
  spawn toward fully-lying. Mutates the reset event's pose_range in place,
  following the same pattern as mjlab's commands_vel curriculum.
  """
  del env_ids

  cfg = env.event_manager.get_term_cfg(event_name)
  active = None
  for stage in stages:
    if env.common_step_counter >= stage["step"]:
      active = stage
  if active is not None:
    for key, value in active.items():
      if key != "step":
        cfg.params["pose_range"][key] = tuple(value)

  z_range = cfg.params["pose_range"].get("z", (0.0, 0.0))
  return {
    "spawn_z_min": torch.tensor(z_range[0]),
    "spawn_z_max": torch.tensor(z_range[1]),
  }
