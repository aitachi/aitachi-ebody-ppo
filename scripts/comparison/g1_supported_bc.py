"""Distill supported get-up trajectories that pass the independent motion gate."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from g1_offpolicy_experiment import G1_ACTION_BOUND
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from tensordict import TensorDict


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", required=True)
  parser.add_argument("--teacher", required=True, type=Path)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--num-envs", type=int, default=2048)
  parser.add_argument("--iterations", type=int, default=600)
  parser.add_argument("--seed", type=int, default=73)
  args = parser.parse_args()
  args.output.mkdir(parents=True, exist_ok=True)
  torch.manual_seed(args.seed)
  cfg = load_env_cfg(args.task)
  cfg.scene.num_envs = args.num_envs
  cfg.seed = args.seed
  cfg.observations["actor"].enable_corruption = False
  cfg.events.pop("push_robot", None)
  sim = ManagerBasedRlEnv(cfg, device="cuda:0")
  env = RslRlVecEnvWrapper(sim, clip_actions=G1_ACTION_BOUND)
  runner = MjlabOnPolicyRunner(
    env, asdict(load_rl_cfg(args.task)), str(args.output), device="cuda:0"
  )
  runner.load(str(args.teacher), load_cfg={"actor": True, "critic": True})
  actor = runner.get_inference_policy(device="cuda:0")
  obs, _ = env.reset()
  steps = 300
  n = args.num_envs
  observations = torch.empty((steps, n, obs["actor"].shape[-1]), device="cuda:0")
  targets = torch.empty((steps, n, env.num_actions), device="cuda:0")
  peak = torch.zeros(n, device="cuda:0")
  air_time = torch.zeros_like(peak)
  longest_air = torch.zeros_like(peak)
  stable_time = torch.zeros_like(peak)
  robot = sim.scene["robot"]
  offsets = torch.randn((n, env.num_actions), device="cuda:0") * 0.035
  with torch.no_grad():
    for step in range(steps):
      actor_observation = obs["actor"]
      assert isinstance(actor_observation, torch.Tensor)
      observations[step].copy_(actor_observation)
      action = (actor(obs) + offsets).clamp(-G1_ACTION_BOUND, G1_ACTION_BOUND)
      targets[step].copy_(action)
      obs, _, _, _ = env.step(action)
      z = robot.data.root_link_pos_w[:, 2] - sim.scene.env_origins[:, 2]
      velocity = robot.data.root_link_lin_vel_w
      supported = (sim.scene["getup_floor_contact"].data.found > 0).any(dim=-1)
      feet = (sim.scene["feet_ground_contact"].data.found > 0).all(dim=-1)
      air = (~supported) & (z > 0.28)
      air_time = torch.where(air, air_time + sim.step_dt, 0.0)
      longest_air = torch.maximum(longest_air, air_time)
      peak = torch.maximum(peak, velocity[:, 2])
      stable = (
        (z >= 0.68)
        & feet
        & (robot.data.projected_gravity_b[:, 2] < -0.90)
        & (velocity.norm(dim=-1) < 0.3)
      )
      stable_time = torch.where(stable, stable_time + sim.step_dt, 0.0)

  eligible = (peak <= 1.5) & (longest_air <= 0.12) & (stable_time >= 1.0)
  count = int(eligible.sum().item())
  if count < 10:
    raise RuntimeError(f"Insufficient accepted training trajectories: {count}/{n}")
  obs_data = observations[:, eligible].flatten(0, 1)
  target_data = targets[:, eligible].flatten(0, 1)
  print(
    f"Accepted {count}/{n} training trajectories, {len(obs_data)} transitions",
    flush=True,
  )
  optimizer = torch.optim.Adam(actor.parameters(), lr=3e-5)
  progress = []
  for iteration in range(args.iterations):
    index = torch.randint(len(obs_data), (1024,), device="cuda:0")
    obs_batch = TensorDict({"actor": obs_data[index]}, batch_size=[len(index)])
    prediction = actor(obs_batch)
    loss = (prediction - target_data[index]).square().mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    if iteration % 100 == 0 or iteration + 1 == args.iterations:
      progress.append({"update": iteration + 1, "mse": loss.detach().item()})
      print(progress[-1], flush=True)
  runner.save(str(args.output / "final.pt"))
  (args.output / "distillation.json").write_text(
    json.dumps(
      {
        "teacher": str(args.teacher),
        "sampled_trajectories": n,
        "accepted_trajectories": count,
        "transitions": len(obs_data),
        "seed": args.seed,
        "loss": progress,
      },
      indent=2,
    )
    + "\n"
  )
  env.close()


if __name__ == "__main__":
  main()
