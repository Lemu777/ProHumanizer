#!/bin/bash
# 一键环境安装（v2：零第三方 Python 依赖）。
# 全链路 llama.cpp：检测器 GGUF(Q8_0 mmap) 与改写器 GGUF(Q4_K_M mmap) 共用同一
# 预编译运行时。setup 只做两件事：拉运行时 + 探测档位。不装 torch（v1 检测器的
# torch/ONNX 路径已废弃；模型下载用 scripts/download_models.sh）。
# 用法: bash scripts/setup.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL="$(cd "$HERE/.." && pwd)"

# llama.cpp 运行时（llama-completion + llama-perplexity + so，~20MB，REPACK=OFF 构建）
bash "$HERE/download_models.sh" --runtime-only || \
  echo "[warn] 运行时拉取失败：可执行 bash scripts/build_llamacpp.sh 自编译（需 cmake+g++）"

python3 "$HERE/env_probe.py" "$SKILL/models" && echo "SETUP_OK"
