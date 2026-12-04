#!/usr/bin/env bash
# 走路优先流水线:
# 1) 走路: 断点续训到官方全额 30000 迭代 (约 29.5 亿步)
# 2) 倒退: 3000 迭代
# 3) 跳舞: 3000 迭代
set -u
cd "$(dirname "$0")/mjlab"
mkdir -p ../logs
LOG=../logs/train_long.log
exec >> "$LOG" 2>&1
echo "======== 走路优先流水线启动: $(date) ========"

echo "-------- [$(date '+%H:%M:%S')] 走路: 续训至 30000 迭代 (官方全额) --------"
uv run train Custom-Walk-Flat-Unitree-G1 \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 30000 \
  --agent.resume True \
  --log-root ../logs
echo "-------- [$(date '+%H:%M:%S')] 走路完成 (exit=$?) --------"

echo "-------- [$(date '+%H:%M:%S')] 倒退: 3000 迭代 --------"
uv run train Custom-Backward-Flat-Unitree-G1 \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 3000 \
  --log-root ../logs
echo "-------- [$(date '+%H:%M:%S')] 倒退完成 (exit=$?) --------"

echo "-------- [$(date '+%H:%M:%S')] 跳舞: 3000 迭代 --------"
uv run train Custom-Dance-Flat-Unitree-G1 \
  --env.scene.num-envs 4096 \
  --agent.max-iterations 3000 \
  --log-root ../logs
echo "-------- [$(date '+%H:%M:%S')] 跳舞完成 (exit=$?) --------"
echo "======== 全部完成: $(date) ========"
