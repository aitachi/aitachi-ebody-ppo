"""Train matched-budget PPO or refine a checkpoint on a revised G1 task."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from g1_offpolicy_experiment import g1_action_bound
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends
from rsl_rl.modules.distribution import GaussianDistribution
from rsl_rl.modules.normalization import EmpiricalNormalization


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--task", required=True)
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--num-envs", type=int, default=4096)
  parser.add_argument("--iterations", type=int, default=611)
  parser.add_argument("--warm-start", type=Path)
  parser.add_argument("--learning-rate", type=float)
  parser.add_argument("--policy-std", type=float)
  parser.add_argument("--freeze-observation-stats", action="store_true")
  parser.add_argument("--save-interval", type=int)
  parser.add_argument("--seed", type=int, default=42)
  args = parser.parse_args()
  configure_torch_backends()
  torch.manual_seed(args.seed)

  cfg = load_env_cfg(args.task)
  cfg.seed = args.seed
  cfg.scene.num_envs = args.num_envs
  cfg.is_finite_horizon = True
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=g1_action_bound(args.task)
  )
  agent = load_rl_cfg(args.task)
  assert isinstance(agent, RslRlOnPolicyRunnerCfg)
  agent.seed = args.seed
  agent.save_interval = args.save_interval or (200 if args.warm_start else 150)
  agent.max_iterations = args.iterations
  if args.learning_rate is not None:
    agent.algorithm.learning_rate = args.learning_rate
    agent.algorithm.schedule = "fixed"
  args.output.mkdir(parents=True, exist_ok=True)
  runner = MjlabOnPolicyRunner(env, asdict(agent), str(args.output), device="cuda:0")
  if args.warm_start:
    runner.load(str(args.warm_start), load_cfg={"actor": True, "critic": True})
  if args.policy_std is not None:
    if args.policy_std <= 0:
      parser.error("--policy-std must be positive")
    distribution = runner.alg.get_policy().distribution
    assert isinstance(distribution, GaussianDistribution)
    std_parameter = distribution.std_param
    assert isinstance(std_parameter, torch.Tensor)
    with torch.no_grad():
      std_parameter.fill_(args.policy_std)
  if args.freeze_observation_stats:
    if not args.warm_start:
      parser.error("--freeze-observation-stats requires --warm-start")
    for model in (runner.alg.get_policy(), runner.alg.critic):
      normalizer = model.obs_normalizer
      assert isinstance(normalizer, EmpiricalNormalization)
      count = normalizer.count
      assert isinstance(count, torch.Tensor)
      normalizer.until = int(count.item())
  runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
  runner.save(str(args.output / "final.pt"))
  env.close()


if __name__ == "__main__":
  main()
