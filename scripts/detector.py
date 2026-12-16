#!/usr/bin/env python3
"""DetectAnyLLM 检测器打分。
原理：LoRA 适配器（q_proj/v_proj, r=8）叠在 Qwen2-0.5B 上，DDBSE 能量本质 =
文本在检测器下的逐 token NLL；机器文本能量低、人写能量高，边界阈值经校准确定。
后端自动选择：
  onnx : int8 ONNX Runtime（cpu_ultra 档，权重 mmap 常驻硬盘，RAM 峰值 <400MB，零 OOM）
  torch: transformers+peft（GPU fp16 / CPU），low_cpu_mem_usage
用法:
  python3 detector.py --lang zh --text-file t.txt            # 整段打分
  python3 detector.py --lang zh --segments-file segs.json    # 段列表批量(串行)打分
输出 JSON: [{id, score(0~1, 越高越像AI), nll}] + 阈值
"""
import argparse, json, os, sys, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_cand = [os.path.normpath(os.path.join(HERE, "..", "models")), "/workspace/models"]
MODELS = next((c for c in _cand if os.path.isdir(c)), _cand[0])
DET_DIR = os.path.join(MODELS, "detectanyllm")
ONNX_DIR = os.path.join(MODELS, "detectanyllm_onnx")

# 2026-12-15 在 cpu_ultra 真机（Qwen2-0.5B+LoRA）锚定：zh AI样本6.49 vs 人写7.93；en AI 7.01 vs 人写 7.27。
# 取使两类样本都正确的中间值。强烈建议用 --calib-* 用你自己的语料重新校准。
DEFAULT_THRESHOLD = {"zh": 6.70, "en": 7.14}


def load_calib(lang):
    p = os.path.join(MODELS, "calib.json")
    if os.path.exists(p):
        with open(p) as f:
            c = json.load(f)
        if lang in c:
            return c[lang]
    return DEFAULT_THRESHOLD[lang]


def score_segments_torch(segments, lang, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    base = os.path.join(MODELS, "qwen2-0.5b")
    src = base if os.path.isdir(base) else "Qwen/Qwen2-0.5B"
    tok = AutoTokenizer.from_pretrained(os.path.join(DET_DIR, lang))
    dt = torch.float16 if device != "cpu" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(src, dtype=dt, low_cpu_mem_usage=True)
    except TypeError:  # transformers<5
        model = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dt, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, os.path.join(DET_DIR, lang))
    model.to(device).eval()
    out = []
    for seg in segments:
        ids = tok(seg["text"], return_tensors="pt", truncation=True, max_length=1024).input_ids.to(device)
        with torch.no_grad():
            logits = model(ids).logits
        lg = logits[:, :-1, :].float()
        tgt = ids[:, 1:]
        nll = -torch.log_softmax(lg, -1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        out.append(float(nll.mean()))
    del model
    import gc; gc.collect()
    if device != "cpu":
        torch.cuda.empty_cache()
    return out


def score_segments_onnx(segments, lang):
    """int8 ONNX：权重由 ORT 直接 mmap 硬盘文件，RAM 不承载权重副本。"""
    import onnxruntime as ort
    from transformers import AutoTokenizer
    d = os.path.join(ONNX_DIR, lang)
    tok = AutoTokenizer.from_pretrained(d)
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(os.path.join(d, "model_int8.onnx"), so,
                                providers=["CPUExecutionProvider"])
    out = []
    for seg in segments:
        enc = tok(seg["text"], return_tensors="np", truncation=True, max_length=1024)
        logits = sess.run(None, {"input_ids": enc["input_ids"].astype(np.int64)})[0]
        lg = logits[:, :-1, :].astype(np.float32)
        tgt = enc["input_ids"][:, 1:]
        m = lg.max(-1, keepdims=True)
        logp = lg - m - np.log(np.exp(lg - m).sum(-1, keepdims=True))
        nll = -logp[np.arange(tgt.shape[1]), tgt[0]]
        out.append(float(nll.mean()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    ap.add_argument("--text-file")
    ap.add_argument("--segments-file")  # [{"id":..,"text":..}]
    ap.add_argument("--threshold", type=float, default=None)
    a = ap.parse_args()

    if a.segments_file:
        with open(a.segments_file) as f:
            segments = json.load(f)
    elif a.text_file:
        with open(a.text_file, encoding="utf-8") as f:
            t = f.read()
        segments = [{"id": 0, "text": t}]
    else:
        sys.exit("need --text-file or --segments-file")

    thr = a.threshold if a.threshold is not None else load_calib(a.lang)
    use_onnx = os.path.exists(os.path.join(ONNX_DIR, a.lang, "model_int8.onnx"))
    if use_onnx:
        nlls = score_segments_onnx(segments, a.lang)
        backend = "onnx_int8_mmap"
    else:
        dev = "cpu"
        try:
            import torch
            dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        except Exception:
            pass
        nlls = score_segments_torch(segments, a.lang, dev)
        backend = f"torch_{dev}"

    # 能量→概率的 logistic 映射：阈值处 0.5，斜率 1.2/NLL
    res = [{"id": s["id"], "nll": round(n, 4),
            "score": round(1 / (1 + np.exp((n - thr) * 1.2)), 4),
            "is_ai": n < thr}
           for s, n in zip(segments, nlls)]
    rates = sum(r["is_ai"] for r in res) / max(1, len(res))
    print(json.dumps({"backend": backend, "threshold_nll": thr,
                      "ai_rate": round(rates, 4), "segments": res},
                     ensure_ascii=False))

if __name__ == "__main__":
    main()
