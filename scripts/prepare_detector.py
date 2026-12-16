#!/usr/bin/env python3
"""可选工具：从官方权重本地构建 DetectAnyLLM 检测器 GGUF（LoRA 合并 → Q8_0）。
正常用户无需运行 —— scripts/download_models.sh 已从 Release 拉取构建好的 GGUF。
适用场景：Release 不可达、或想在 DetectAnyLLM 官方仓库出新 LoRA 时自行更新。

依赖：python3 + torch + transformers + peft + safetensors（pip 装），
以及 llama.cpp 源码（--src，默认尝试 thirdparty/llama.cpp，缺了会自动 clone）。
用法：python3 scripts/prepare_detector.py --base models/qwen2-0.5b --adapters models/detectanyllm
"""
import argparse, json, os, shutil, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="models/qwen2-0.5b", help="Qwen2-0.5B HF 格式权重目录")
ap.add_argument("--adapters", default="models/detectanyllm", help="含 zh/ en/ 子目录的 LoRA 目录")
ap.add_argument("--out", default="models/detectanyllm_gguf", help="GGUF 输出目录")
ap.add_argument("--src", default=None, help="llama.cpp 源码目录（含 convert_hf_to_gguf.py）")
ap.add_argument("--langs", default="zh,en")
ap.add_argument("--f16", default=None, help="保留合并后 fp16 中间产物的目录（调试用）")
a = ap.parse_args()

SRC = a.src or os.path.join("thirdparty", "llama.cpp")
if not os.path.exists(os.path.join(SRC, "convert_hf_to_gguf.py")):
    d = os.path.dirname(SRC) or "."
    os.makedirs(d, exist_ok=True)
    print(f"[clone] llama.cpp -> {SRC}")
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/ggml-org/llama.cpp", SRC], check=True)

tmp_root = a.f16 or os.path.join(a.out, "_merged")
os.makedirs(a.out, exist_ok=True)
res = {}
for lang in [x.strip() for x in a.langs.split(",") if x.strip()]:
    tmp = os.path.join(tmp_root, lang)
    gguf = os.path.join(a.out, f"detector-{lang}.q8_0.gguf")
    if os.path.exists(gguf) and os.path.getsize(gguf) > 400 * 1024 * 1024:
        print(f"[skip] {gguf} exists"); res[lang] = gguf; continue
    if not os.path.exists(os.path.join(tmp, "model.safetensors")):
        import torch
        from transformers import AutoModelForCausalLM
        from peft import PeftModel
        model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float16,
                                                     low_cpu_mem_usage=True)
        model = PeftModel.from_pretrained(model, os.path.join(a.adapters, lang))
        merged = model.merge_and_unload().eval()
        os.makedirs(tmp, exist_ok=True)
        merged.save_pretrained(tmp, safe_serialization=True)
        for f in ["tokenizer.json", "tokenizer_config.json", "vocab.json",
                  "merges.txt", "special_tokens_map.json", "added_tokens.json",
                  "generation_config.json"]:
            src = os.path.join(a.adapters, lang, f)
            if os.path.exists(src):
                shutil.copy(src, tmp)
        del model, merged
    print(f"[convert] {lang} -> q8_0")
    subprocess.run([sys.executable, os.path.join(SRC, "convert_hf_to_gguf.py"), tmp,
                    "--outfile", gguf, "--outtype", "q8_0"], check=True)
    if not a.f16:
        shutil.rmtree(tmp_root, ignore_errors=True)
    res[lang] = gguf
    print(json.dumps({lang: gguf}))
print(json.dumps({"done": True, "files": res}))
