#!/usr/bin/env bash
# 用各任务最新 checkpoint 渲染回放视频到 videos/
set -e
cd "$(dirname "$0")/mjlab"
export MUJOCO_GL=egl

render() {
  local task=$1
  local exp=$2
  local name=$3
  local ckpt
  ckpt=$(ls -t ../logs/"$exp"/*/model_*.pt | head -1)
  echo "=== 渲染 $name: $ckpt ==="
  uv run play "$task" \
    --checkpoint-file "$ckpt" \
    --num-envs 1 \
    --video True \
    --video-length 400 \
    --video-width 960 \
    --video-height 540 \
    --log-root ../logs
  local vid
  vid=$(ls -t ../logs/"$exp"/*/videos/play/*.mp4 2>/dev/null | head -1)
  if [ -n "$vid" ]; then
    mkdir -p ../videos
    cp "$vid" "../videos/${name}.mp4"
    echo "已保存 videos/${name}.mp4"
  else
    echo "警告: 未找到 $name 的视频"
  fi
}

render Custom-Walk-Flat-Unitree-G1 custom_walk walk
render Custom-Backward-Flat-Unitree-G1 custom_backward backward
render Custom-Dance-Flat-Unitree-G1 custom_dance dance
echo "完成"
