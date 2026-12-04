"""Evaluate G1 checkpoints with fixed seeds and per-task acceptance metrics."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import imageio_ffmpeg
import torch
from g1_offpolicy_experiment import ActorSAC, ActorTD3, ObsNorm, g1_action_bound, mlp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg


def load_policy(args, env, observations):
  if args.algo == "ppo":
    runner = MjlabOnPolicyRunner(env, asdict(load_rl_cfg(args.task)), device="cuda:0")
    runner.load(str(args.checkpoint), load_cfg={"actor": True})
    return runner.get_inference_policy(device="cuda:0")
  actor_type = ActorSAC if args.algo == "sac" else ActorTD3
  actor = actor_type(observations["actor"].shape[-1], env.num_actions).cuda().eval()
  state = torch.load(args.checkpoint, map_location="cuda:0", weights_only=True)
  residual = state.get("teacher_residual", 0)
  if residual:
    reference = mlp([observations["actor"].shape[-1], 512, 256, 128, env.num_actions])
    actor.set_reference(
      reference.cuda().requires_grad_(False), g1_action_bound(args.task), residual
    )
  actor.load_state_dict(state["actor"])
  obs_norm: torch.nn.Module = torch.nn.Identity()
  if "obs_norm" in state:
    obs_norm = ObsNorm(observations["actor"].shape[-1], "cuda:0").eval()
    obs_norm.load_state_dict(state["obs_norm"])
    obs_norm.exact_teacher_scale = bool(residual)
  if isinstance(actor, ActorSAC):
    return lambda observations: (
      actor.sample(obs_norm(observations["actor"]), deterministic=True)[0]
      * g1_action_bound(args.task)
    )
  return lambda observations: (
    actor(obs_norm(observations["actor"])) * g1_action_bound(args.task)
  )


@torch.inference_mode()
def evaluate(args):
  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.episodes
  cfg.seed = args.seed
  cfg.is_finite_horizon = True
  cfg.auto_reset = False
  cfg.observations["actor"].enable_corruption = False
  cfg.events.pop("push_robot", None)
  if args.video:
    cfg.viewer.env_idx = args.video_env
    cfg.viewer.max_extra_envs = 0
    cfg.viewer.width = 640
    cfg.viewer.height = 480
  torch.manual_seed(args.seed)
  sim = ManagerBasedRlEnv(
    cfg, device="cuda:0", render_mode="rgb_array" if args.video else None
  )
  env = RslRlVecEnvWrapper(sim, clip_actions=args.action_limit)
  observations, _ = env.reset()
  policy = load_policy(args, env, observations)
  robot = sim.scene["robot"]
  task = args.task.split("-")[1].lower()
  n = args.episodes
  active = torch.ones(n, dtype=torch.bool, device="cuda:0")
  returns = torch.zeros(n, device="cuda:0")
  lengths = torch.zeros_like(returns)
  vx_err = torch.zeros_like(returns)
  stable_time = torch.zeros_like(returns)
  first_stand = torch.zeros_like(returns)
  max_up = torch.zeros_like(returns)
  max_up_time = torch.zeros_like(returns)
  max_unsupported_rise = torch.zeros_like(returns)
  airborne_time = torch.zeros_like(returns)
  longest_air = torch.zeros_like(returns)
  lifts = torch.zeros((n, 2), device="cuda:0")
  previous_lift = torch.zeros_like(lifts, dtype=torch.bool)
  matches = torch.zeros_like(returns)
  raw_matches = torch.zeros_like(returns)
  upright_frames = torch.zeros_like(returns)
  max_steps = env.max_episode_length

  writer = None
  for step in range(max_steps):
    command = sim.command_manager.get_command("twist")
    assert command is not None
    command_vx = command[:, 0].clone()
    observations, rewards, done, _ = env.step(policy(observations) * args.action_gain)
    returns += rewards * active
    lengths += active
    feet = sim.scene["feet_ground_contact"].data.found > 0
    if task in {"walk", "backward"}:
      vx_err += (robot.data.root_link_lin_vel_b[:, 0] - command_vx).abs() * active
    elif task.startswith("dancestep"):
      phase = torch.sin(2 * torch.pi * sim.episode_length_buf * sim.step_dt / 1.6)
      heights = sim.scene["foot_height_scan"].data.heights
      lifted = (heights > 0.035) & ~feet
      alternating = lifted & feet.flip(dims=(-1,))
      height = robot.data.root_link_pos_w[:, 2] - sim.scene.env_origins[:, 2]
      upright = (height >= 0.62) & (robot.data.projected_gravity_b[:, 2] < -0.85)
      upright_frames += upright * active
      supported_steps = alternating & upright[:, None]
      lifts += (supported_steps & ~previous_lift) * active[:, None]
      previous_lift = supported_steps
      expected = torch.stack((phase > 0.5, phase < -0.5), dim=-1)
      match = (alternating == expected).all(dim=-1)
      raw_matches += match * active
      matches += match * upright * active
    elif task.startswith("getupgrounded"):
      z = robot.data.root_link_pos_w[:, 2] - sim.scene.env_origins[:, 2]
      rise = robot.data.root_link_lin_vel_w[:, 2]
      supported = (sim.scene["getup_floor_contact"].data.found > 0).any(dim=-1)
      air = (~supported) & (z > 0.28) & active
      max_unsupported_rise = torch.maximum(max_unsupported_rise, rise * air)
      airborne_time = torch.where(air, airborne_time + sim.step_dt, 0.0)
      longest_air = torch.maximum(longest_air, airborne_time)
      peak_now = active & (rise > max_up)
      max_up_time = torch.where(peak_now, lengths * sim.step_dt, max_up_time)
      max_up = torch.maximum(max_up, rise * active)
      stable = (
        (z >= 0.68)
        & (robot.data.projected_gravity_b[:, 2] < -0.90)
        & feet.all(dim=-1)
        & (robot.data.root_link_lin_vel_w.norm(dim=-1) < 0.30)
      )
      stable_time = torch.where(stable & active, stable_time + sim.step_dt, 0.0)
      first_stand = torch.where(
        (first_stand == 0) & (stable_time >= 1.0),
        lengths * sim.step_dt - 1.0,
        first_stand,
      )

    if args.video and (step + 1) * sim.step_dt <= 10.0 and step % 2 == 0:
      frame = sim.render()
      assert frame is not None
      if writer is None:
        # One frame per two 50 Hz control steps.
        writer = imageio_ffmpeg.write_frames(
          str(args.video),
          (frame.shape[1], frame.shape[0]),
          fps=1 / (2 * sim.step_dt),
          macro_block_size=2,
        )
        writer.send(None)
      writer.send(frame.tobytes())

    active &= ~done.bool()
    if not active.any():
      break
    if done.any():
      obs_dict, _ = sim.reset(env_ids=done.nonzero(as_tuple=True)[0])
      observations = env._to_tensordict(obs_dict)

  if writer is not None:
    writer.close()
  alive = lengths >= max_steps
  summary = {
    "task": args.task,
    "algorithm": args.algo,
    "seed": args.seed,
    "episodes": n,
    "action_limit": args.action_limit,
    "action_gain": args.action_gain,
    "mean_return": returns.mean().item(),
    "return_std": returns.std(unbiased=False).item(),
    "mean_episode_s": (lengths * sim.step_dt).mean().item(),
  }
  if task in {"walk", "backward"}:
    summary["mean_abs_vx_error_m_s"] = (vx_err / lengths).mean().item()
    summary["full_length_rate"] = alive.float().mean().item()
    successful = alive & (vx_err / lengths <= 0.30)
    passing = successful.nonzero(as_tuple=True)[0]
    summary["success_rate"] = successful.float().mean().item()
    summary["first_passing_env"] = passing[0].item() if passing.numel() else None
  elif task.startswith("dancestep"):
    upright_fraction = upright_frames / lengths
    success = (
      alive
      & (lifts >= 3).all(dim=-1)
      & (matches / lengths >= 0.60)
      & (upright_fraction >= 0.90)
    )
    summary["mean_lifts_per_foot"] = lifts.mean(dim=0).tolist()
    summary["contact_phase_agreement"] = (matches / lengths).mean().item()
    summary["raw_contact_phase_agreement"] = (raw_matches / lengths).mean().item()
    summary["upright_fraction"] = upright_fraction.mean().item()
    summary["success_rate"] = success.float().mean().item()
    passing = success.nonzero(as_tuple=True)[0]
    summary["first_passing_env"] = passing[0].item() if passing.numel() else None
  elif task.startswith("getupgrounded"):
    grounded = (max_up <= 1.5) & (longest_air <= 0.12)
    success = alive & (first_stand > 0) & (stable_time >= 1.0) & grounded
    summary["success_rate"] = success.float().mean().item()
    passing = success.nonzero(as_tuple=True)[0]
    summary["first_passing_env"] = passing[0].item() if passing.numel() else None
    summary["grounded_rate"] = grounded.float().mean().item()
    stable_standing = alive & (first_stand > 0) & (stable_time >= 1.0)
    supported_standing = (
      stable_standing & (longest_air <= 0.12) & (max_unsupported_rise <= 1.5)
    )
    summary["stable_standing_rate"] = stable_standing.float().mean().item()
    summary["stable_and_supported_rate"] = supported_standing.float().mean().item()
    summary["mean_peak_unsupported_upward_speed_m_s"] = (
      max_unsupported_rise.mean().item()
    )
    summary["mean_peak_upward_speed_m_s"] = max_up.mean().item()
    summary["peak_upward_speed_within_first_200ms_rate"] = (
      (max_up_time < 0.2).float().mean().item()
    )
    summary["mean_longest_airborne_s"] = longest_air.mean().item()
    summary["mean_time_to_stand_s"] = (
      first_stand[success].mean().item() if success.any() else None
    )
  env.close()
  return summary


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", required=True)
  parser.add_argument("--algo", required=True, choices=["ppo", "sac", "td3"])
  parser.add_argument("--checkpoint", type=Path, required=True)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--video", type=Path)
  parser.add_argument("--video-env", type=int, default=0)
  parser.add_argument("--episodes", type=int, default=64)
  parser.add_argument("--action-limit", type=float)
  parser.add_argument("--action-gain", type=float, default=1.0)
  parser.add_argument("--seed", type=int, default=2026)
  args = parser.parse_args()
  if args.action_limit is None:
    args.action_limit = g1_action_bound(args.task)
  if not 0 <= args.video_env < args.episodes:
    parser.error("--video-env must refer to one of the evaluation environments")
  if args.video:
    args.video.parent.mkdir(parents=True, exist_ok=True)
  result = evaluate(args)
  args.output.parent.mkdir(parents=True, exist_ok=True)
  args.output.write_text(json.dumps(result, indent=2) + "\n")
  print(json.dumps(result), flush=True)


if __name__ == "__main__":
  main()
