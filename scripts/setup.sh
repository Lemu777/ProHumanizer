#!/bin/bash
# 一键环境安装。
# 1) llama.cpp 运行时：优先从 GitHub Release 拉预编译二进制（18MB，秒级）；
#    不可达时提示 build_llamacpp.sh 自编译。绝不源码编译 llama-cpp-python
#    （低配机器编译 30 分钟+，且误配 GGML_CPU_REPACK 会把量化权重解包成等量
#    anonymous 内存，mmap 防 OOM 机制全废）。
# 2) Python 依赖：torch(CPU) + transformers/peft/onnxruntime 等。
# 用法: bash scripts/setup.sh [--cuda]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL="$(cd "$HERE/.." && pwd)"
VENV="$SKILL/.venv"
CUDA=0; [ "${1:-}" = "--cuda" ] && CUDA=1

# ---- 1. llama.cpp 运行时（不依赖 python）----
bash "$HERE/download_models.sh" --runtime-only || true

# ---- 2. python venv + 依赖 ----
[ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
PY="$VENV/bin/python"
$PY -m pip install -q --upgrade pip
if [ "$CUDA" = "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
  $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cu121
else
  $PY -m pip install -q torch --index-url https://download.pytorch.org/whl/cpu || $PY -m pip install -q torch
fi
$PY -m pip install -q numpy transformers peft safetensors onnx onnxruntime huggingface_hub

"$PY" "$HERE/env_probe.py" "$SKILL/../models" && echo "SETUP_OK venv=$VENV"
