#!/usr/bin/env bash
# 队列 3: 修复后的最后两个任务。
# 1) 摔倒站起 (稠密高度奖励+高度观测): 3000 迭代
# 2) 跑步 (速度课程 0.8-1.5 → 1.2-2.0 → 1.5-2.5 m/s): 4500 迭代
set -u
cd "$(dirname "$0")/mjlab"
mkdir -p ../logs
LOG=../logs/train_long.log
exec >> "$LOG" 2>&1
echo "======== 队列3启动: $(date) ========"

run_task() {
  local task=$1
  local iters=$2
  echo "-------- [$(date '+%H:%M:%S')] 开始 $task ($iters 迭代) --------"
  uv run train "$task" \
    --env.scene.num-envs 4096 \
    --agent.max-iterations "$iters" \
    --log-root ../logs
  echo "-------- [$(date '+%H:%M:%S')] 结束 $task (exit=$?) --------"
}

run_task Custom-Getup-Flat-Unitree-G1 3000
run_task Custom-Run-Flat-Unitree-G1 4500
echo "======== 队列3全部完成: $(date) ========"
