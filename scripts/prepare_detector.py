#!/usr/bin/env python3
"""一次性准备（可选，极端低配档必需）：
1. 下载 Qwen/Qwen2-0.5B 基座（支持 HF_ENDPOINT=hf-mirror.com）
2. 合并 zh/en LoRA → ONNX int8 → models/detectanyllm_onnx/{zh,en}/model_int8.onnx
   int8 权重 ≈ 250MB/语言，由 onnxruntime 直接 mmap 硬盘文件推理，
   RAM 峰值 <400MB —— 2GB 内存设备亦可零 OOM 运行检测器。
用法: python3 prepare_detector.py [--skip-download-if-cached]
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
_cand = [os.path.normpath(os.path.join(HERE, "..", "models")), "/workspace/models"]
MODELS = next((c for c in _cand if os.path.isdir(c)), _cand[0])
DET_DIR = os.path.join(MODELS, "detectanyllm")
ONNX_DIR = os.path.join(MODELS, "detectanyllm_onnx")
BASE = os.path.join(MODELS, "qwen2-0.5b")


def ensure_base():
    if os.path.isdir(BASE):
        return BASE
    from huggingface_hub import snapshot_download
    p = snapshot_download("Qwen/Qwen2-0.5B",
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*"],
                          local_dir=BASE)
    return p


def export_lang(lang, base):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(os.path.join(DET_DIR, lang))
    # fp16 权重：0.5B 只占 1GB（fp32 是 2GB），低配机器导出全程不触发 OOM
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16,
                                                 low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, os.path.join(DET_DIR, lang))
    model = model.merge_and_unload().eval()
    out = os.path.join(ONNX_DIR, lang)
    os.makedirs(out, exist_ok=True)
    tok.save_pretrained(out)
    dummy = tok("这是一段用于导出ONNX的示例文本。", return_tensors="pt").input_ids
    # dynamo=False：走经典 TorchScript 导出路径（新版 dynamo exporter 内存峰值大，
    # 3.9GB RAM 机器会被 OOM killer 杀掉）
    torch.onnx.export(
        model, (dummy,), os.path.join(out, "model_raw.onnx"),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"},
                      "logits": {0: "batch", 1: "seq"}},
        opset_version=17, do_constant_folding=True, dynamo=False)
    # int8 动态量化
    from onnxruntime.quantization import quantize_dynamic, QuantType
    quantize_dynamic(os.path.join(out, "model_raw.onnx"),
                     os.path.join(out, "model_int8.onnx"),
                     weight_type=QuantType.QInt8)
    os.remove(os.path.join(out, "model_raw.onnx"))
    print(json.dumps({"ok": lang, "onnx": os.path.join(out, "model_int8.onnx")}))


def main():
    base = ensure_base()
    for lang in ["zh", "en"]:
        export_lang(lang, base)
    print(json.dumps({"done": True}))


if __name__ == "__main__":
    main()
