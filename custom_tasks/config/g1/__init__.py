"""Register the custom desktop tasks."""

from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .env_cfgs import (
  aligned_dance_env_cfg,
  backward_env_cfg,
  balanced_stepping_dance_env_cfg,
  constrained_getup_env_cfg,
  dance_env_cfg,
  floor_grounded_getup_env_cfg,
  getup_env_cfg,
  getup_finetune_env_cfg,
  grounded_getup_env_cfg,
  reference_dance_env_cfg,
  rewarded_supported_getup_env_cfg,
  run_env_cfg,
  smooth_supported_getup_env_cfg,
  stepping_dance_env_cfg,
  supported_getup_env_cfg,
  walk_env_cfg,
)
from .rl_cfg import custom_ppo_runner_cfg

register_mjlab_task(
  task_id="Custom-Walk-Flat-Unitree-G1",
  env_cfg=walk_env_cfg(),
  play_env_cfg=walk_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_walk"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-Backward-Flat-Unitree-G1",
  env_cfg=backward_env_cfg(),
  play_env_cfg=backward_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_backward"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-Dance-Flat-Unitree-G1",
  env_cfg=dance_env_cfg(),
  play_env_cfg=dance_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_dance"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-Run-Flat-Unitree-G1",
  env_cfg=run_env_cfg(),
  play_env_cfg=run_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_run"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-Getup-Flat-Unitree-G1",
  env_cfg=getup_env_cfg(),
  play_env_cfg=getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupFT-Flat-Unitree-G1",
  env_cfg=getup_finetune_env_cfg(),
  play_env_cfg=getup_finetune_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_ft"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-DanceStep-Flat-Unitree-G1",
  env_cfg=stepping_dance_env_cfg(),
  play_env_cfg=stepping_dance_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_dance_step"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGrounded-Flat-Unitree-G1",
  env_cfg=grounded_getup_env_cfg(),
  play_env_cfg=grounded_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-DanceStepV2-Flat-Unitree-G1",
  env_cfg=balanced_stepping_dance_env_cfg(),
  play_env_cfg=balanced_stepping_dance_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_dance_step_v2"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGroundedV2-Flat-Unitree-G1",
  env_cfg=floor_grounded_getup_env_cfg(),
  play_env_cfg=floor_grounded_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded_v2"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGroundedV3-Flat-Unitree-G1",
  env_cfg=constrained_getup_env_cfg(),
  play_env_cfg=constrained_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded_v3"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-DanceStepV3-Flat-Unitree-G1",
  env_cfg=aligned_dance_env_cfg(),
  play_env_cfg=aligned_dance_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_dance_step_v3"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGroundedV4-Flat-Unitree-G1",
  env_cfg=supported_getup_env_cfg(),
  play_env_cfg=supported_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded_v4"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-DanceStepV4-Flat-Unitree-G1",
  env_cfg=reference_dance_env_cfg(),
  play_env_cfg=reference_dance_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_dance_step_v4"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGroundedV5-Flat-Unitree-G1",
  env_cfg=smooth_supported_getup_env_cfg(),
  play_env_cfg=smooth_supported_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded_v5"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGroundedV6-Flat-Unitree-G1",
  env_cfg=rewarded_supported_getup_env_cfg(),
  play_env_cfg=rewarded_supported_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded_v6"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Custom-GetupGroundedV7-Flat-Unitree-G1",
  env_cfg=floor_grounded_getup_env_cfg(),
  play_env_cfg=floor_grounded_getup_env_cfg(play=True),
  rl_cfg=custom_ppo_runner_cfg("custom_getup_grounded_v7"),
  runner_cls=VelocityOnPolicyRunner,
)
