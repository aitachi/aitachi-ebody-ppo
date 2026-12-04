#!/usr/bin/env bash
# 渲染队列2/3四个任务的最终 400 帧视频。
set -u
cd "$(dirname "$0")/mjlab"
export MUJOCO_GL=egl
mkdir -p ../videos

render() {
  local task=$1
  local exp=$2
  local name=$3
  local ckpt
  ckpt=$(ls -t ../logs/"$exp"/*/model_*.pt | head -1)
  echo "=== [$(date '+%H:%M:%S')] 渲染 $name: $ckpt ==="
  timeout 1500 uv run play "$task" \
    --checkpoint-file "$ckpt" \
    --num-envs 1 \
    --video True \
    --video-length 400 \
    --video-width 960 \
    --video-height 540 \
    --log-root ../logs > "/tmp/render_${name}.log" 2>&1
  local vid
  vid=$(ls -t ../logs/"$exp"/*/videos/play/*.mp4 2>/dev/null | head -1)
  if [ -n "$vid" ]; then
    cp "$vid" "../videos/${name}_final.mp4"
    echo "=== 已保存 videos/${name}_final.mp4 ($(stat -c%s "../videos/${name}_final.mp4") bytes) ==="
  else
    echo "=== 警告: $name 视频未找到 ==="
  fi
}

render Custom-Backward-Flat-Unitree-G1 custom_backward backward
render Custom-Dance-Flat-Unitree-G1 custom_dance dance
render Custom-Run-Flat-Unitree-G1 custom_run run
render Custom-Getup-Flat-Unitree-G1 custom_getup getup
echo "=== 全部渲染完成: $(date) ==="
