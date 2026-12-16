#!/usr/bin/env python3
"""Humanizer-12B (Gemma4, GGUF Q4_K_M) 段级改写。
防 OOM 核心：llama.cpp 以 mmap 方式访问 GGUF —— 权重属 file-backed page cache，
RAM 紧张时内核自动把冷页换出到硬盘（代价=慢），anonymous 内存几乎不增长，
OOM killer 不会触发。永远禁 mlock、batch=1、ctx 受 env_probe 控制。
推理通道：llama-completion CLI（thirdparty/bin/，setup.sh 自动从 Release 拉取）
用法: python3 rewriter.py --text "..." --instruction medium --temperature 0.8
输出: JSON {"rewritten": "...", "backend": "cli:llama-completion"}
"""
import argparse, json, os, subprocess, sys, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SKILL = os.path.normpath(os.path.join(HERE, ".."))
_cand = [os.path.join(SKILL, "models"), "/workspace/models"]
MODELS = next((c for c in _cand if os.path.isdir(c)), _cand[0])
GGUF = os.path.join(MODELS, "humanizer-12b-Q4_K_M.gguf")

PROMPTS = {
    "light": (
        "Rewrite the following text to sound more natural and human-written. "
        "Keep the original meaning, structure and length. Change word choice, "
        "sentence rhythm and small phrasing only. Output ONLY the rewritten text.\n\nTEXT:\n{text}"),
    "medium": (
        "Rewrite the following text as a human expert would: vary sentence lengths, "
        "replace typical AI phrasing (e.g. 'In conclusion', 'It is important to note', "
        "'此外，综上所述，值得注意的是', '深入探讨') with plain natural wording, merge or "
        "split sentences freely. Preserve all facts, terms and citations. "
        "Output ONLY the rewritten text.\n\nTEXT:\n{text}"),
    "strong": (
        "You are rewriting AI-drafted text so that it reads as authentic human academic "
        "writing. Deeply restructure: new sentence order, active voice, concrete verbs, "
        "personal rhythm, occasional short punchy sentences, remove formulaic transitions. "
        "Never invent facts. Preserve technical accuracy and citations. "
        "Output ONLY the rewritten text.\n\nTEXT:\n{text}"),
}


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


def rewrite_cli(cli, text, level, temperature, profile):
    """普通路径：llama-completion 单次进程，最简内存形态。"""
    prompt = PROMPTS[level].format(text=text)
    maxtok = max(256, int(len(text) * 2.2))
    cmd = [cli, "-m", GGUF,
           "-p", prompt, "-e",
           "-n", str(maxtok), "--temp", str(temperature), "--top-p", "0.92",
           "-c", str(profile.get("ctx", 2048)), "-t", str(profile.get("threads", 2)),
           "-ngl", str(profile.get("n_gpu_layers", 0)),
           "--no-display-prompt", "--simple-io", "--no-warmup", "-fa", "off",
           "--jinja", "-no-cnv"]
    env = dict(os.environ)
    libdir = os.path.join(os.path.dirname(cli), "..")
    if os.path.isdir(libdir):
        env["LD_LIBRARY_PATH"] = libdir + ":" + env.get("LD_LIBRARY_PATH", "")
    r = subprocess.run(cmd, capture_output=True, text=True, env=env,
                       timeout=7200)  # 低配档允许极慢；超时=7天里的一小步，绝不 OOM
    if r.returncode != 0:
        raise RuntimeError(f"llama-completion exit {r.returncode}: {r.stderr[-200:]}")
    out = r.stdout.strip()
    for stop in ("TEXT:", "###"):
        if stop in out:
            out = out.split(stop)[0]
    return out.strip()


def post_completion(base, prompt, maxtok, temperature):
    import urllib.request
    body = json.dumps({"prompt": prompt, "n_predict": maxtok,
                       "temperature": temperature, "top_p": 0.92,
                       "cache_prompt": True}).encode()
    req = urllib.request.Request(f"{base}/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=7200) as r:
        out = json.loads(r.read())["content"].strip()
    for stop in ("TEXT:", "###"):
        if stop in out:
            out = out.split(stop)[0]
    return out.strip()


def rewrite_server(server, text, level, temperature, profile):
    """投机解码路径：draft 与 target 必须同词表（Gemma 家族小模型）。
    仅建议 RAM≥权重的档位（cpu/gpu）：mmap 换页场景每步仍读 target 全部权重，
    draft 徒增盘读是负优化（实测：cpu_ultra 贴盘读理论下限，投机解码无益）。
    server 常驻 KV cache + -fa on + KV q8_0（匿名内存减半，余量给 page cache）。"""
    import socket, time, urllib.request
    prompt = PROMPTS[level].format(text=text)
    maxtok = max(256, int(len(text) * 2.2))
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    cmd = [server, "-m", GGUF, "--port", str(port),
           "-c", str(profile.get("ctx", 2048)), "-t", str(profile.get("threads", 2)),
           "-ngl", str(profile.get("n_gpu_layers", 0)),
           "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
           "--no-webui"]  # 权重默认走 mmap（防 OOM 第一原则），永不 --no-mlock/--no-mmap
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
        return post_completion(base, prompt, maxtok, temperature)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--instruction", choices=["light", "medium", "strong"], default="medium")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--profile-file", default=None)
    a = ap.parse_args()

    profile = {}
    pf = a.profile_file or os.path.join(SKILL, "profile.json")
    if os.path.exists(pf):
        profile = json.load(open(pf))
    if not profile and os.path.exists(GGUF):
        profile = json.loads(subprocess.run(
            [sys.executable, os.path.join(HERE, "env_probe.py"), MODELS],
            capture_output=True, text=True).stdout)

    ext = os.environ.get("AIGC_LLAMA_SERVER")
    if ext:  # autopilot 会话级常驻 server（可带 draft）：直接复用，绝不自起自停
        maxtok = max(256, int(len(a.text) * 2.2))
        try:
            out = post_completion(ext, PROMPTS[a.instruction].format(text=a.text),
                                  maxtok, a.temperature)
            print(json.dumps({"rewritten": out, "backend": f"server:{ext}"},
                             ensure_ascii=False))
        except Exception as e:
            sys.exit(json.dumps({"error": str(e)[:300]}, ensure_ascii=False))
        return

    if not os.path.exists(GGUF):
        sys.exit(json.dumps({"error": f"GGUF not found: {GGUF}"}))

    cli = find_cli()
    if not cli:
        sys.exit(json.dumps({"error": "llama-completion not found — run scripts/setup.sh"}))
    want_draft = profile.get("draft_model") and os.path.exists(profile["draft_model"])
    server = find_server() if want_draft else None
    try:
        if want_draft and server:
            out = rewrite_server(server, a.text, a.instruction, a.temperature, profile)
            backend = f"server:{os.path.basename(server)}+draft"
        else:
            out = rewrite_cli(cli, a.text, a.instruction, a.temperature, profile)
            backend = f"cli:{os.path.basename(cli)}"
        print(json.dumps({"rewritten": out, "backend": backend}, ensure_ascii=False))
    except Exception as e:
        sys.exit(json.dumps({"error": str(e)[:300]}, ensure_ascii=False))

if __name__ == "__main__":
    main()
