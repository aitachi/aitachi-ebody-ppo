#!/usr/bin/env bash
# 倒退行走 PPO 训练: 250 envs × 24 steps × 5 iterations = 30000 步
cd "$(dirname "$0")/mjlab"
uv run train Custom-Backward-Flat-Unitree-G1 \
  --env.scene.num-envs 250 \
  --agent.max-iterations 5 \
  --log-root ../logs
