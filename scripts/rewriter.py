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


def rewrite_cli(cli, text, level, temperature, profile):
    prompt = PROMPTS[level].format(text=text)
    maxtok = max(256, int(len(text) * 2.2))
    cmd = [cli, "-m", GGUF,
           "-p", prompt, "-e",
           "-n", str(maxtok), "--temp", str(temperature), "--top-p", "0.92",
           "-c", str(profile.get("ctx", 2048)), "-t", str(profile.get("threads", 2)),
           "-ngl", str(profile.get("n_gpu_layers", 0)),
           "--no-display-prompt", "--simple-io", "--no-warmup", "-fa", "off",
           "--jinja", "-no-cnv"]
    if profile.get("draft_model") and os.path.exists(profile["draft_model"]):
        # 投机解码（v2.0）：0.5B draft 起草、12B 批验证，CPU 档实测提速见 README。
        # draft 同样 mmap，anonymous 内存增量可忽略，防 OOM 纪律不变。
        cmd += ["-md", profile["draft_model"],
                "--draft-max", str(profile.get("draft_max", 16)),
                "--draft-min", str(profile.get("draft_min", 4))]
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

    if not os.path.exists(GGUF):
        sys.exit(json.dumps({"error": f"GGUF not found: {GGUF}"}))

    cli = find_cli()
    if not cli:
        sys.exit(json.dumps({"error": "llama-completion not found — run scripts/setup.sh"}))
    try:
        print(json.dumps({"rewritten": rewrite_cli(cli, a.text, a.instruction,
                                                   a.temperature, profile),
                          "backend": f"cli:{os.path.basename(cli)}"}, ensure_ascii=False))
    except Exception as e:
        sys.exit(json.dumps({"error": str(e)[:300]}, ensure_ascii=False))

if __name__ == "__main__":
    main()
