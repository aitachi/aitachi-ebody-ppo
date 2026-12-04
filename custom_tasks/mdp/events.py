"""Events for the custom tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import mujoco
import numpy as np
import torch
from mjlab.entity import Entity
from mjlab.managers.event_manager import EventTermCfg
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


class floor_clearance_reset:
  """Place the fallen robot just above the plane using precomputed contacts."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    robot: Entity = env.scene[cfg.params["asset_cfg"].name]
    model = env.sim.mj_model
    data = mujoco.MjData(model)
    root = robot.indexing.free_joint_q_adr.cpu().numpy()
    joints = robot.indexing.joint_q_adr.cpu().numpy()
    assert robot.data.default_joint_pos is not None
    data.qpos[joints] = robot.data.default_joint_pos[0].cpu().numpy()

    robot_geoms = set(robot.indexing.geom_ids.cpu().tolist())
    ground_geoms = set(np.flatnonzero(model.geom_type == mujoco.mjtGeom.mjGEOM_PLANE))
    rng = np.random.default_rng(42)
    poses = []
    directions = ((0, np.pi / 2), (0, -np.pi / 2), (np.pi / 2, 0), (-np.pi / 2, 0))
    for roll, pitch in directions:
      for _ in range(16):
        quat = np.empty(4)
        euler = np.array([roll, pitch, 0.0]) + rng.uniform(
          [-0.12, -0.12, -np.pi], [0.12, 0.12, np.pi]
        )
        mujoco.mju_euler2Quat(quat, euler, "xyz")
        data.qpos[root[:3]] = 0.0
        data.qpos[root[3:]] = quat
        mujoco.mj_forward(model, data)
        distances = [
          contact.dist
          for contact in data.contact
          if (contact.geom1 in ground_geoms and contact.geom2 in robot_geoms)
          or (contact.geom2 in ground_geoms and contact.geom1 in robot_geoms)
        ]
        if not distances:
          raise RuntimeError("No floor contact found for the fallen pose template")
        poses.append([max(0.0, -min(distances)) + 0.003, *quat])
    self.poses = torch.tensor(poses, dtype=torch.float32, device=env.device)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor, asset_cfg) -> None:
    robot = env.scene[asset_cfg.name]
    indices = torch.randint(len(self.poses), (len(env_ids),), device=env.device)
    poses = self.poses[indices]
    root_state = torch.zeros((len(env_ids), 13), device=env.device)
    root_state[:, :3] = env.scene.env_origins[env_ids]
    root_state[:, :2] += torch.rand((len(env_ids), 2), device=env.device) - 0.5
    root_state[:, 2] += poses[:, 0]
    root_state[:, 3:7] = poses[:, 1:]
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)
