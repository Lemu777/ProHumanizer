#!/bin/bash
# 编译最新 llama.cpp（当 GGUF 架构比 pip 版 llama-cpp-python 更新时必需，如 gemma4）。
# 产物复制到 <skill>/thirdparty/bin/，rewriter.py 自动发现。
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL="$(cd "$HERE/.." && pwd)"
SRC="${LLAMA_SRC:-/workspace/.wip/aigc-skill/llama.cpp}"
if [ ! -d "$SRC" ]; then
  mkdir -p "$(dirname "$SRC")"
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$SRC"
fi
cd "$SRC"
# GGML_CPU_REPACK=OFF 必需：默认 ON 会在加载时把量化权重解包成等量 anonymous
# 内存（不再走 mmap），低配机器直接 OOM。实测 3.9GB RAM 机器加载 7.6GB GGUF，
# REPACK=ON 分配 5GB 失败；OFF 后纯 mmap 成功，RSS≈3GB。
[ -d build ] || cmake -B build -DGGML_CUDA=OFF -DBUILD_SHARED_LIBS=ON \
  -DGGML_CPU_REPACK=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF \
  -DCMAKE_BUILD_TYPE=Release
# 已有 build 目录但缺 server 时重配一次
[ -f build/bin/llama-server ] || [ -d build ] && cmake -B build -DGGML_CUDA=OFF \
  -DBUILD_SHARED_LIBS=ON -DGGML_CPU_REPACK=OFF -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build build --target llama-completion llama-perplexity llama-server llama -j"${JOBS:-2}"
mkdir -p "$SKILL/thirdparty/bin" "$SKILL/thirdparty/lib"
cp -f build/bin/llama-completion "$SKILL/thirdparty/bin/" 2>/dev/null || \
  cp -f build/bin/llama-cli "$SKILL/thirdparty/bin/llama-completion"
[ -f build/bin/llama-perplexity ] && cp -f build/bin/llama-perplexity "$SKILL/thirdparty/bin/"
[ -f build/bin/llama-server ] && cp -f build/bin/llama-server "$SKILL/thirdparty/bin/"
cp -f build/bin/libllama*.so* build/bin/libggml*.so* "$SKILL/thirdparty/bin/" 2>/dev/null || true
# llama-nll：段级 NLL 打分工具（我们自己的源码，随本仓库分发）
g++ -O3 -std=c++17 -I "$SRC/include" -I "$SRC/ggml/include" \
  "$HERE/nll.cpp" -L "$SRC/build/bin" -lllama \
  -Wl,-rpath,'$ORIGIN' -o "$SKILL/thirdparty/bin/llama-nll"
echo BINARY_OK "$SKILL/thirdparty/bin/llama-completion"
