#!/usr/bin/env bash
# 队列 2: 走路已完成(10200 迭代)。依次训练: 倒退 → 跳舞 → 跑步 → 摔倒站起。
# 每任务 3000 迭代 × 4096 环境 × 24 步 ≈ 3 亿步,约 36 分钟/任务。
set -u
cd "$(dirname "$0")/mjlab"
mkdir -p ../logs
LOG=../logs/train_long.log
exec >> "$LOG" 2>&1
echo "======== 队列2启动: $(date) ========"

run_task() {
  local task=$1
  echo "-------- [$(date '+%H:%M:%S')] 开始 $task --------"
  uv run train "$task" \
    --env.scene.num-envs 4096 \
    --agent.max-iterations 3000 \
    --log-root ../logs
  echo "-------- [$(date '+%H:%M:%S')] 结束 $task (exit=$?) --------"
}

run_task Custom-Backward-Flat-Unitree-G1
run_task Custom-Dance-Flat-Unitree-G1
run_task Custom-Run-Flat-Unitree-G1
run_task Custom-Getup-Flat-Unitree-G1
echo "======== 队列2全部完成: $(date) ========"
