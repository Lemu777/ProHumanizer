#!/usr/bin/env python3
"""DetectAnyLLM 检测器打分（v2: GGUF 后端，零第三方依赖）。
原理：LoRA 适配器合并进 Qwen2-0.5B 后转 Q8_0 GGUF（约 0.5GB），由 llama.cpp 的
llama-perplexity 以纯 mmap 方式推理 —— 与改写器共用同一运行时，权重属 file-backed
page cache，RAM 不足时内核自动把冷页换出到硬盘（代价=慢，不是 OOM）。
打分口径 = 段文本在检测器下的逐 token 平均 NLL（与原 torch 实现数学等价）：
机器文本能量低（NLL 小）、人写能量高（NLL 大），阈值经校准样本锚定。
零第三方 Python 依赖：仅标准库，进程逐段串行，激活峰值=单段。
用法:
  python3 detector.py --lang zh --text-file t.txt            # 整段打分
  python3 detector.py --lang zh --segments-file segs.json    # 段列表批量(串行)打分
输出 JSON: {"backend", "threshold_nll", "ai_rate", "segments":[{id,score,nll,is_ai}]}
"""
import argparse, json, math, os, shutil, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.normpath(os.path.join(HERE, ".."))
_cand = [os.path.normpath(os.path.join(SKILL, "models")), "/workspace/models"]
MODELS = next((c for c in _cand if os.path.isdir(c)), _cand[0])
GGUF_DIR = os.path.join(MODELS, "detectanyllm_gguf")

# 阈值锚定（detector-{lang}.q8_0.gguf 实测，见 THIRD_PARTY_NOTICES/README 性能表）。
# 量化后 NLL 与 torch fp32 有微小偏移，故 GGUF 专锚；强烈建议用 --calib-* 自校准。
DEFAULT_THRESHOLD = {"zh": 6.63, "en": 5.71}


def load_calib(lang):
    p = os.path.join(MODELS, "calib.json")
    if os.path.exists(p):
        with open(p) as f:
            c = json.load(f)
        if lang in c:
            return c[lang]
    return DEFAULT_THRESHOLD[lang]


def find_pplx():
    env = os.environ.get("AIGC_LLAMA_NLL")
    if env and os.path.exists(env):
        return env
    p = os.path.join(SKILL, "thirdparty", "bin", "llama-nll")
    if os.path.exists(p):
        return p
    return shutil.which("llama-nll")


def score_segments_pplx(segments, lang, profile):
    """每段独立进程：mmap 0.5GB Q8_0，加载<1s，逐段串行保证内存纪律。
    llama-nll 输出 {"n_tokens": N, "mean_nll": X}（全序列平均 NLL，与 torch 口径一致）。"""
    nll = find_pplx()
    if not nll:
        raise RuntimeError("llama-nll not found — run scripts/setup.sh first")
    gguf = os.path.join(GGUF_DIR, f"detector-{lang}.q8_0.gguf")
    if not os.path.exists(gguf):
        raise RuntimeError(f"detector GGUF missing: {gguf} — run scripts/download_models.sh")
    ngl = profile.get("n_gpu_layers", 0)
    threads = profile.get("threads", 2)
    ctx = profile.get("detector_ctx", 2048)
    out = []
    for seg in segments:
        f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8")
        f.write(seg["text"]); f.close()
        try:
            cmd = [nll, "-m", gguf, "-f", f.name, "-t", str(threads),
                   "-ngl", str(ngl), "-c", str(ctx)]
            env = dict(os.environ)
            env["LD_LIBRARY_PATH"] = os.path.dirname(nll) + ":" + env.get("LD_LIBRARY_PATH", "")
            r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
            m = None
            for line in (r.stdout + r.stderr).splitlines():
                line = line.strip()
                if line.startswith("{") and "mean_nll" in line:
                    try:
                        m = float(json.loads(line)["mean_nll"]); break
                    except (ValueError, KeyError):
                        pass
            if m is None:
                raise RuntimeError(f"llama-nll parse failed: {(r.stderr or r.stdout)[-200:]}")
            out.append(m)
        finally:
            os.unlink(f.name)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["zh", "en"], default="zh")
    ap.add_argument("--text-file")
    ap.add_argument("--segments-file")  # [{"id":..,"text":..}]
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--profile-file", default=None)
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
    pf = a.profile_file or os.path.join(SKILL, "profile.json")
    profile = json.load(open(pf)) if os.path.exists(pf) else {}
    nlls = score_segments_pplx(segments, a.lang, profile)

    # 能量→概率的 logistic 映射：阈值处 0.5，斜率 1.2/NLL
    res = [{"id": s["id"], "nll": round(n, 4),
            "score": round(1 / (1 + math.exp((n - thr) * 1.2)), 4),
            "is_ai": n < thr}
           for s, n in zip(segments, nlls)]
    rates = sum(r["is_ai"] for r in res) / max(1, len(res))
    print(json.dumps({"backend": "gguf_q8_mmap", "threshold_nll": thr,
                      "ai_rate": round(rates, 4), "segments": res},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
