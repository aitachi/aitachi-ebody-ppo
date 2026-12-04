"""Joint position targets with a bounded rate for supported recovery."""

from dataclasses import dataclass

import torch
from mjlab.envs.mdp.actions.actions import JointPositionAction, JointPositionActionCfg


@dataclass(kw_only=True)
class SlewLimitedJointPositionActionCfg(JointPositionActionCfg):
  action_units_per_second: float = 20.0

  def build(self, env):
    return SlewLimitedJointPositionAction(self, env)


class SlewLimitedJointPositionAction(JointPositionAction):
  def __init__(self, cfg: SlewLimitedJointPositionActionCfg, env):
    super().__init__(cfg, env)
    self._filtered = torch.zeros_like(self.raw_action)
    self._max_delta = cfg.action_units_per_second * env.step_dt

  def process_actions(self, actions: torch.Tensor):
    self._filtered.add_(
      (actions - self._filtered).clamp(-self._max_delta, self._max_delta)
    )
    super().process_actions(self._filtered)

  def reset(self, env_ids=None):
    self._filtered[slice(None) if env_ids is None else env_ids] = 0.0
    super().reset(env_ids)
