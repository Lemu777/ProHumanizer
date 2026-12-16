#!/usr/bin/env python3
"""段级改写引擎（v3 三级级联：main(0.8B) 草稿 → target(按硬件) 精修 → 12B 无条件兜底）。
三族调用协议（实测标定，勿凭感觉改）：
  - deaimodel_main  (qwen3.5-0.8B)：qwen chat 标记 + 原文 user 消息，temp0.78+0.06i/rp1.08
  - deaimodel_e2b/e4b (gemma3n)：legacy 补全 prompt（instr+draft+sep），temp1.0/top_p0.95/rp1.0/top_k0
  - humanizer-12b   (gemma3)：同 legacy（官方逐字节规范，指纹自校验），completion 而非 chat
  - 中英翻转与跑题由 quality.judge 语言守卫 + 相关度门拦截
- --model 由 autopilot 按段失败次数在 model_chain 上逐级升级传入
- 采样选优：n 采样温度递增 → 保真/长度/相关度/AI词密度打分 → 最高分；全不过门 → 原文+规则层兜底
- 防 OOM：llama.cpp mmap 权重、batch=1、ctx 按 profile；永不 mlock。
  推理主路径 llama-completion CLI（gemma3n 走 server 有 peg 校验 bug 会丢结果）
用法: python3 rewriter.py --text "..." [--model path] [--temperature 0.8]
输出: JSON {"rewritten", "backend", "quality"}
"""
import argparse, hashlib, json, os, subprocess, sys, shutil

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from quality import cnt, lang_of, judge, rules_post, postfix, ai_density

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.normpath(os.path.join(HERE, ".."))
_cand = [os.path.join(SKILL, "models"), "/workspace/models"]
MODELS = next((c for c in _cand if os.path.isdir(c)), _cand[0])
GGUF = os.path.join(MODELS, "humanizer-12b-Q4_K_M.gguf")

# ---- legacy 补全协议（humanizer 官方逐字节规范，sha256 指纹自校验）----
INSTR = ("Rewrite the text below so it reads like a person wrote it, not a language model.\n"
         "\nReorganize it as you see fit. Vary sentence length on purpose. Cut hedging,\n"
         "throat-clearing, and any sentence that only announces what comes next.\n"
         "Prefer the concrete word over the abstract one. It is fine to sound uneven.\n"
         "\nEvery fact, number, unit, date, name and quotation must survive unchanged.")
SEP = "\n\n### Rewritten:\n\n"


def _legacy_prompt(text):
    return INSTR + "\n\n" + text.strip() + SEP


_FINGERPRINT = hashlib.sha256(_legacy_prompt("X").encode("utf-8")).hexdigest()[:16]
assert _FINGERPRINT == "cc51d66b4c593fbe", f"legacy prompt fingerprint broken: {_FINGERPRINT}"

# ---- 族路由与采样参数 ----
FAMILY = {
    "main":   {"temp0": 0.78, "top_p": "0.92", "rp": "1.08"},          # humanizer 仓库采样
    "legacy": {"temp0": 1.0,  "top_p": "0.95", "rp": "1.0",            # 官方 12B 采样
               "top_k": "0", "min_p": "0.0"},
}


def family_of(model):
    b = os.path.basename(model)
    return "main" if b.startswith("deaimodel_main") else "legacy"


def prompt_for(model, text):
    if family_of(model) == "main":  # qwen3.5 chat 标记（GGUF 无内置模板，--jinja 失效会跑题）
        return "<|im_start|>user\n" + text + "<|im_end|>\n<|im_start|>assistant\n"
    return _legacy_prompt(text)     # gemma3n / gemma3 全走 legacy 补全（chat 模板包一层就劣化）


def find_cli():
    env = os.environ.get("AIGC_LLAMA_BIN")
    if env and os.path.exists(env):
        return env
    for base in (os.path.join(SKILL, "thirdparty", "bin"),
                 os.path.join(MODELS, "..", ".wip", "aigc-skill", "llama.cpp", "build", "bin")):
        p = os.path.join(base, "llama-completion")
        if os.path.exists(p):
            return p
    return shutil.which("llama-completion") or shutil.which("llama-cli")


def find_server():
    p = os.path.join(SKILL, "thirdparty", "bin", "llama-server")
    return p if os.path.exists(p) else shutil.which("llama-server")


def maxtok_for(text):
    lang = lang_of(text)
    return min(2048, max(256, int(cnt(text, lang) * 2.5)))


def _trim(out):
    out = out.replace("[end of text]", "").replace("[end_of_text]", "")
    if "<think>" in out:  # qwen3.5 推理前缀：只留 </think> 之后正文
        out = out.rsplit("</think>", 1)[-1]
    return postfix(out.strip())


def gen_cli(cli, model, text, temp, profile):
    fam = FAMILY[family_of(model)]
    cmd = [cli, "-m", model,
           "-p", prompt_for(model, text), "-e",
           "-n", str(maxtok_for(text)), "--temp", str(temp),
           "--top-p", fam["top_p"], "--repeat-penalty", fam["rp"]]
    if "top_k" in fam:  # 官方采样：关掉 llama.cpp 默认 top-k40/min-p0.05
        cmd += ["--top-k", fam["top_k"], "--min-p", fam["min_p"]]
    cmd += ["-c", str(profile.get("ctx", 2048)), "-t", str(profile.get("threads", 2)),
            "-ngl", str(profile.get("n_gpu_layers", 0)),
            "--no-display-prompt", "--simple-io", "--no-warmup", "-fa", "off", "-no-cnv"]
    env = dict(os.environ)
    libdir = os.path.join(os.path.dirname(cli), "..")
    if os.path.isdir(libdir):
        env["LD_LIBRARY_PATH"] = libdir + ":" + env.get("LD_LIBRARY_PATH", "")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env,
                       timeout=7200)  # 低配档允许极慢；超时=7天里的一小步，绝不 OOM
    if r.returncode != 0:
        raise RuntimeError(f"llama-completion exit {r.returncode}: {r.stderr[-200:]}")
    return _trim(r.stdout)


def post_completion(base, prompt, maxtok, temperature, fam):
    import urllib.request
    body = {"prompt": prompt, "n_predict": maxtok, "temperature": temperature,
            "top_p": float(fam["top_p"]), "repeat_penalty": float(fam["rp"]),
            "cache_prompt": True}
    if "top_k" in fam:
        body.update({"top_k": int(fam["top_k"]), "min_p": float(fam["min_p"])})
    req = urllib.request.Request(f"{base}/completion", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.loads(r.read())["content"].strip()
    return _trim(out)


def start_draft_server(server, model, profile):
    """投机解码 server（会话级常驻，draft 与 target 必须同词表=Gemma 262144）。
    仅 RAM≥权重 档位（cpu/gpu）有收益：mmap 换页态每步仍读 target 全部权重，
    draft 徒增盘读是负优化。KV cache q8_0 减半匿名内存，余量给 page cache。"""
    import socket
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    cmd = [server, "-m", model, "--port", str(port),
           "-c", str(profile.get("ctx", 2048)), "-t", str(profile.get("threads", 2)),
           "-ngl", str(profile.get("n_gpu_layers", 0)),
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "--no-webui"]  # 权重默认走 mmap（防 OOM 第一原则），永不 --no-mlock
    if profile.get("draft_model") and os.path.exists(profile["draft_model"]):
        cmd += ["-md", profile["draft_model"],
                "--draft-max", str(profile.get("draft_max", 16)),
                "--draft-min", str(profile.get("draft_min", 4)),
                "-ngld", str(profile.get("n_gpu_layers", 0))]
    env = dict(os.environ)
    libdir = os.path.join(os.path.dirname(server), "..")
    if os.path.isdir(libdir):
        env["LD_LIBRARY_PATH"] = libdir + ":" + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        import time, urllib.request
        base = f"http://127.0.0.1:{port}"
        ok = False
        for _ in range(360):  # ≤6 分钟加载窗口；mmap 秒级，慢盘也给足
            time.sleep(1)
            try:
                with urllib.request.urlopen(f"{base}/health", timeout=2) as r:
                    if b"ok" in r.read():
                        ok = True; break
            except Exception:
                if proc.poll() is not None:
                    raise RuntimeError("llama-server exited during startup")
        if not ok:
            raise RuntimeError("llama-server health timeout")
        return proc, base
    except Exception:
        proc.terminate()
        raise


def sample_select(gen_fn, src, lang, n_samples, r2=True, temp0=0.78):
    """R1 采样 n 次（温度递增）取最高分；合格且 AI 词残留时 R2 以最优稿再采 2 次。
    长度/保真/相关度/语言门全程盯原文。返回 judge dict + rounds，或 None（全不过门）。"""
    pool = []
    for i in range(n_samples):
        try:
            c = judge(src, gen_fn(src, temp0 + 0.06 * i), lang)
        except Exception:
            continue
        if c:
            pool.append(c)
    if not pool:
        return None
    best = max(pool, key=lambda c: c["score"])
    rounds = 1
    if r2 and best["ok"] and best["dens"] > 0:
        pool2 = []
        for i in range(2):
            try:
                c = judge(src, gen_fn(best["text"], temp0 + 0.10 + 0.06 * i), lang)
            except Exception:
                continue
            if c:
                pool2.append(c)
        if pool2:
            b2 = max(pool2, key=lambda c: c["score"])
            if b2["ok"] and b2["score"] > best["score"] + 0.02:
                best, rounds = b2, 2
    best["rounds"] = rounds
    return best if best["ok"] else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--instruction", choices=["light", "medium", "strong"], default="medium")
    ap.add_argument("--temperature", type=float, default=None,
                    help="覆盖族默认基温（一般不用）")
    ap.add_argument("--model", default=None, help="GGUF 路径（autopilot 按级联传入）")
    ap.add_argument("--profile-file", default=None)
    a = ap.parse_args()

    profile = {}
    pf = a.profile_file or os.path.join(SKILL, "profile.json")
    if os.path.exists(pf):
        profile = json.load(open(pf))
    model = a.model or profile.get("gguf")
    if not model and profile.get("model_chain"):
        model = profile["model_chain"][-1]
    if not model and os.path.exists(GGUF):
        model = GGUF
    if not model or not os.path.exists(model):
        sys.exit(json.dumps({"error": f"GGUF not found: {model}"}))

    fam = FAMILY[family_of(model)]
    temp0 = a.temperature if a.temperature is not None else fam["temp0"]
    lang = lang_of(a.text)
    n_samples = int(profile.get("n_samples", 3))
    cleanup = None
    try:
        ext = os.environ.get("AIGC_LLAMA_SERVER")
        want_draft = (profile.get("draft_model") and os.path.exists(profile["draft_model"])
                      and model == profile.get("gguf"))
        if ext:  # autopilot 会话级常驻 server（可带 draft）：直接复用，绝不自起自停
            gen_fn = lambda t, tp: post_completion(
                ext, prompt_for(model, t), maxtok_for(t), tp, fam)
            backend = f"server:{os.path.basename(model)}+draft"
        elif want_draft and find_server():
            proc, base = start_draft_server(find_server(), model, profile)
            cleanup = lambda: (proc.terminate(), proc.wait(timeout=10))
            gen_fn = lambda t, tp: post_completion(
                base, prompt_for(model, t), maxtok_for(t), tp, fam)
            backend = f"server:{os.path.basename(model)}+draft"
        else:
            cli = find_cli()
            if not cli:
                sys.exit(json.dumps({"error": "llama-completion not found — run scripts/setup.sh"}))
            gen_fn = lambda t, tp: gen_cli(cli, model, t, tp, profile)
            backend = f"cli:{os.path.basename(model)}"

        best = sample_select(gen_fn, a.text, lang, n_samples,
                             r2=(n_samples >= 3), temp0=float(temp0))
        dens_before = round(ai_density(a.text, lang), 2)
        if best:
            out = rules_post(best["text"])
            q = {"action": "rewritten", "ratio": round(best["ratio"], 3),
                 "fid": round(best["fid"], 3), "rel": best.get("rel"),
                 "dens_before": dens_before, "dens_after": round(best["dens"], 2),
                 "rounds": best["rounds"], "model": os.path.basename(model)}
        else:  # 全不过门：原文 + 规则层兜底（本模型没救回来 → 级联下一级处理）
            out = rules_post(a.text)
            q = {"action": "fallback", "dens_before": dens_before,
                 "dens_after": dens_before, "rounds": 0, "model": os.path.basename(model)}
        print(json.dumps({"rewritten": out, "backend": backend, "quality": q},
                         ensure_ascii=False))
    except Exception as e:
        sys.exit(json.dumps({"error": str(e)[:300]}, ensure_ascii=False))
    finally:
        if cleanup:
            try:
                cleanup()
            except Exception:
                pass


if __name__ == "__main__":
    main()
