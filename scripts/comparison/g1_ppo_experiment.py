"""Train matched-budget PPO or refine a checkpoint on a revised G1 task."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from g1_offpolicy_experiment import G1_ACTION_BOUND
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.rl.runner import MjlabOnPolicyRunner
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from mjlab.utils.torch import configure_torch_backends


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=611)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    configure_torch_backends()
    torch.manual_seed(args.seed)

    cfg = load_env_cfg(args.task)
    cfg.seed = args.seed
    cfg.scene.num_envs = args.num_envs
    cfg.is_finite_horizon = True
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(cfg, device="cuda:0"), clip_actions=G1_ACTION_BOUND
    )
    agent = load_rl_cfg(args.task)
    agent.seed = args.seed
    agent.save_interval = 200 if args.warm_start else 150
    agent.max_iterations = args.iterations
    args.output.mkdir(parents=True, exist_ok=True)
    runner = MjlabOnPolicyRunner(env, asdict(agent), str(args.output), device="cuda:0")
    if args.warm_start:
        runner.load(str(args.warm_start), load_cfg={"actor": True, "critic": True})
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
    runner.save(str(args.output / "final.pt"))
    env.close()


if __name__ == "__main__":
    main()
