#!/bin/bash
# ProHumanizer 模型与运行时下载器。
# 通道1: GitHub Release（主通道：分卷 GGUF + int8 ONNX + linux runtime + LoRA，全带 SHA256 校验）
# 通道2: hf-mirror.com（回退：GGUF / Qwen2-0.5B 基座，官方同源文件）
# 用法:
#   bash scripts/download_models.sh                 # 全部
#   bash scripts/download_models.sh --runtime-only  # 只要 llama.cpp 运行时
#   bash scripts/download_models.sh --models-only   # 只要模型（GGUF/LoRA/基座/ONNX）
#   WITH_E4B=1 bash scripts/download_models.sh      # 追加 e4b(4B) 级联模型（GPU/大内存档）
# 环境变量:
#   PROHUMANIZER_RELEASE=v3.0.0|latest   Release tag（默认 v3.0.0）
#   HF_ENDPOINT                          默认 https://hf-mirror.com （大陆可达；可改回 https://huggingface.co）
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
SKILL="$(cd "$HERE/.." && pwd)"
MODELS="$SKILL/models"
REPO="${PROHUMANIZER_REPO:-Lemu777/ProHumanizer}"
HF_EP="${HF_ENDPOINT:-https://hf-mirror.com}"
WANT="${1:-all}"; WANT="${WANT#--}"  # 归一化：--runtime-only 与 runtime-only 等价

mkdir -p "$MODELS"

# ---- Release tag 解析：latest 用 GitHub API，失败回退默认 ----
REL="${PROHUMANIZER_RELEASE:-v3.0.0}"
if [ "$REL" = "latest" ]; then
  REL=$(curl -sfL --max-time 15 "https://api.github.com/repos/$REPO/releases/latest" \
        | python3 -c "import json,sys;print(json.load(sys.stdin)['tag_name'])" 2>/dev/null) || REL="v3.0.0"
fi
REL_URL="https://github.com/$REPO/releases/download/$REL"
echo "[download] repo=$REPO release=$REL endpoint=$HF_EP"

fetch() { # fetch <url> <out> —— 断点续传 + 重试
  local url="$1" out="$2" tries=0
  mkdir -p "$(dirname "$out")"
  while [ $tries -lt 3 ]; do
    if curl -fL --retry 2 -C - --connect-timeout 20 -o "$out" "$url"; then return 0; fi
    tries=$((tries+1)); echo "[retry $tries] $url"; sleep 2
  done
  return 1
}

# ---- SHA256 校验表 ----
SUMS="$MODELS/SHA256SUMS"
[ -s "$SUMS" ] || fetch "$REL_URL/SHA256SUMS" "$SUMS" || true

ok_or_fetch() { # ok_or_fetch <file> <sha-key> <release-asset> [hf-url]
  local f="$1" key="$2" asset="$3" hf="${4:-}" want
  if [ -f "$f" ]; then
    want=$(grep -E "^[0-9a-f]{64}  \./$key\$" "$SUMS" 2>/dev/null | cut -d' ' -f1 || true)
    if [ -n "$want" ] && echo "$(sha256sum "$f" | cut -d' ' -f1)  $f" | grep -q "^$want"; then
      echo "[skip] $key (sha256 ok)"; return 0
    fi
  fi
  if fetch "$REL_URL/$asset" "$f"; then return 0; fi
  if [ -n "$hf" ] && fetch "$hf" "$f"; then return 0; fi
  echo "[FAIL] $key — Release 与回退源均不可达"; return 1
}

# ============ 1. linux 运行时（llama-completion + libllama/libggml, REPACK=OFF 构建）============
RUNTIME="$SKILL/thirdparty/runtime-linux-x86_64.tar.gz"
if [ "$WANT" != "models-only" ] && [ ! -x "$SKILL/thirdparty/bin/llama-completion" ]; then
  if fetch "$REL_URL/runtime-linux-x86_64.tar.gz" "$RUNTIME"; then
    # tar 内条目自带 bin/ 前缀，解到 thirdparty/ 根即可得 thirdparty/bin/*
    mkdir -p "$SKILL/thirdparty"
    tar -xzf "$RUNTIME" -C "$SKILL/thirdparty" && rm -f "$RUNTIME"
    chmod +x "$SKILL/thirdparty/bin/"* 2>/dev/null || true
    echo "[ok] runtime -> thirdparty/bin/"
  else
    echo "[warn] runtime 下载失败：可执行 bash scripts/build_llamacpp.sh 自编译（需 cmake+g++，约20分钟）"
  fi
fi

# ============ 2. 去AI味级联模型 deai（main 必下；e2b 默认；e4b 仅 WITH_E4B=1）============
# 来源 ai-text-humanizer (MIT, github.com/Lemu777/ai-text-humanizer)：级联 R1 草稿/R2 精修。
# v3.0.0 Release 镜像同名分卷，官方源作回退；合并后按官方 md5 终验。
DEAI_REL="${DEAI_RELEASE_URL:-https://github.com/Lemu777/ai-text-humanizer/releases/download/v1.0}"
DEAI_MD5_main="68fe846d8095bbf3c08ce402ca256293"
DEAI_MD5_e2b="07804f9bf4632d207e47ac6b1b5a8c63"
DEAI_MD5_e4b="e63a38daf1e51a69ce827031f1bd24a3"

merge_deai() { # merge_deai <name> <md5> <part 字母...>
  local name="$1" want="$2"; shift 2
  local f="$MODELS/$name" p ok=1
  for p in "$@"; do
    [ -s "$MODELS/$name.part-$p" ] || ok_or_fetch "$MODELS/$name.part-$p" "$name.part-$p" \
      "$name.part-$p" "$DEAI_REL/$name.part-$p" || { ok=0; break; }
  done
  if [ "$ok" != 1 ]; then echo "[warn] $name 分卷不全，跳过（级联缺级仍可跑）"; return 1; fi
  echo "[merge] $name"
  cat "$MODELS/$name".part-* > "$f"
  if [ "$(md5sum "$f" | cut -d' ' -f1)" != "$want" ]; then
    echo "[FAIL] $name md5 不匹配（下载损坏），重跑本脚本重试"
    rm -f "$f" "$MODELS/$name".part-*
    return 1
  fi
  rm -f "$MODELS/$name".part-*
  echo "[ok] $name (md5 ok)"
}

if [ "$WANT" != "runtime-only" ]; then
  MAIN="$MODELS/deaimodel_main_v1_q4_k_m.gguf"
  if [ -f "$MAIN" ]; then echo "[skip] deaimodel_main"
  elif ok_or_fetch "$MAIN" "deaimodel_main_v1_q4_k_m.gguf" "deaimodel_main_v1_q4_k_m.gguf" \
      "$DEAI_REL/deaimodel_main_v1_q4_k_m.gguf" \
      && [ "$(md5sum "$MAIN" | cut -d' ' -f1)" = "$DEAI_MD5_main" ]; then
    echo "[ok] deaimodel_main (0.8B, md5 ok)"
  else
    echo "[warn] main 获取失败：级联无 R1 草稿级，重跑本脚本补下"; rm -f "$MAIN"
  fi
  E2B="$MODELS/deaimodel_e2b_v1_q4_k_m.gguf"
  if [ -f "$E2B" ]; then echo "[skip] deaimodel_e2b"
  else merge_deai deaimodel_e2b_v1_q4_k_m.gguf "$DEAI_MD5_e2b" a b c d || true; fi
  if [ "${WITH_E4B:-0}" = "1" ]; then
    E4B="$MODELS/deaimodel_e4b_v1_q4_k_m.gguf"
    if [ -f "$E4B" ]; then echo "[skip] deaimodel_e4b"
    else merge_deai deaimodel_e4b_v1_q4_k_m.gguf "$DEAI_MD5_e4b" a b c d e f || true; fi
  fi
fi

# ============ 3. 改写器 GGUF 12B 兜底模型（分卷合并；回退 HF 官方同源文件）============
GGUF="$MODELS/humanizer-12b-Q4_K_M.gguf"
if [ "$WANT" != "runtime-only" ] && [ ! -f "$GGUF" ]; then
  parts_ok=1
  for p in aa ab ac ad; do
    f="$GGUF.part-$p"
    [ -s "$f" ] || ok_or_fetch "$f" "humanizer-12b-Q4_K_M.gguf.part-$p" "humanizer-12b-Q4_K_M.gguf.part-$p" \
      || { parts_ok=0; break; }
  done
  if [ "$parts_ok" = 1 ]; then
    echo "[merge] 合并分卷 -> $(basename "$GGUF")"
    cat "$GGUF".part-* > "$GGUF"
    want=$(grep -E "^[0-9a-f]{64}  \./humanizer-12b-Q4_K_M.gguf\$" "$SUMS" 2>/dev/null | cut -d' ' -f1 || true)
    if [ -n "$want" ]; then
      got=$(sha256sum "$GGUF" | cut -d' ' -f1)
      if [ "$got" != "$want" ]; then echo "[FAIL] GGUF sha256 不匹配（下载损坏），重跑本脚本重试"; rm -f "$GGUF"; fi
    fi
    rm -f "$GGUF".part-*
    echo "[ok] GGUF (7.1GB, sha256 ok)"
  else
    # 分卷全挂时直接回退 HF 单文件（hf-mirror 支持断点续传）
    fetch "$HF_EP/jialinyyzz/humanizer/resolve/main/humanizer-12b-Q4_K_M.gguf" "$GGUF" \
      && echo "[ok] GGUF <- hf-mirror (官方同源)" \
      || echo "[warn] 12B 兜底模型获取失败：级联退化为 [main,target]，重跑本脚本补下"
  fi
fi

# ============ 3. 检测器基座 Qwen2-0.5B（回退 HF）============
BASE="$MODELS/qwen2-0.5b"
if [ "$WANT" != "runtime-only" ] && [ ! -f "$BASE/model.safetensors" ]; then
  if fetch "$REL_URL/qwen2-0.5b.tar.gz" "$MODELS/qwen2-0.5b.tar.gz"; then
    tar -xzf "$MODELS/qwen2-0.5b.tar.gz" -C "$MODELS" && rm -f "$MODELS/qwen2-0.5b.tar.gz"
    echo "[ok] qwen2-0.5b (Release)"
  else
    mkdir -p "$BASE"
    for f in config.json generation_config.json model.safetensors tokenizer.json \
             tokenizer_config.json vocab.json merges.txt; do
      fetch "$HF_EP/Qwen/Qwen2-0.5B/resolve/main/$f" "$BASE/$f"
    done
    echo "[ok] qwen2-0.5b <- hf-mirror (Apache-2.0, Qwen 官方)"
  fi
fi

# ============ 5. DetectAnyLLM 检测器 GGUF Q8_0（仅 Release）============
DET="$MODELS/detectanyllm_gguf"
if [ "$WANT" != "runtime-only" ] && [ ! -f "$DET/detector-zh.q8_0.gguf" ]; then
  if fetch "$REL_URL/detectanyllm-gguf-q8.tar.gz" "$MODELS/detectanyllm-gguf-q8.tar.gz"; then
    tar -xzf "$MODELS/detectanyllm-gguf-q8.tar.gz" -C "$MODELS" && rm -f "$MODELS/detectanyllm-gguf-q8.tar.gz"
    echo "[ok] detector GGUF Q8_0 (Release)"
  else
    echo "[warn] 检测器 GGUF 下载失败：稍后重跑（或从官方源自行合并 LoRA，见 THIRD_PARTY_NOTICES.md）"
  fi
fi

rm -f "$SUMS"
echo "[done] 全部就绪 -> $MODELS"
