#!/usr/bin/env python3
"""环境探测：决定推理档位 + 三级级联模型链。输出 JSON profile。
档位:
  gpu      - 显存 >= 8GB：改写器全 GPU offload
  gpu_l    - GPU 显存 < 8GB：部分 offload
  cpu      - RAM >= 8GB：CPU 推理，mmap 权重，多线程
  cpu_ultra- RAM < 8GB：CPU + mmap + 单/双线程 + 最小 ctx，靠 page cache 换页防 OOM

v3 三级级联: model_chain = [main(0.8B), target(按硬件), 12B 兜底]
  - R1 全部段用 main 快速草稿；R2 升 target；R3+ 仍攻不下的段无条件上 12B（mmap 换页态可跑）
  - target: VRAM>=8G→12B(在则)/e4b；RAM>=16G→12B(在则)/e4b；RAM>=8G→e2b；RAM<8G→e2b(mmap)
  - 无 e2b 时 target 缺席，chain=[main, 12B(在则)]，main 硬扛 + 规则层加强
  - draft(投机解码)=e2b：仅 target=12B 且 RAM≥权重 档位（cpu/gpu）启用，同 Gemma 262144 词表
"""
import json, os, subprocess, sys

DEAI = {
    "main": "deaimodel_main_v1_q4_k_m.gguf",   # 534MB, qwen3.5-0.8B 架构
    "e2b": "deaimodel_e2b_v1_q4_k_m.gguf",     # 3.4GB, gemma4-2B (Out_E2B_Merged)
    "e4b": "deaimodel_e4b_v1_q4_k_m.gguf",     # 5.3GB, gemma4-4B
}
GGUF12 = "humanizer-12b-Q4_K_M.gguf"           # 7.2GB, gemma3-12B


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def mem_gb():
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal"):
                    return int(line.split()[1]) * 1024 / (1024**3)
    except Exception:
        pass
    return 0.0


def disk_free_gb(path):
    import shutil
    try:
        return shutil.disk_usage(path).free / (1024**3)
    except Exception:
        return 0.0


def gpu_info():
    out = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits")
    if out:
        name, mtotal = out.splitlines()[0].split(",")
        return {"type": "cuda", "name": name.strip(), "vram_gb": float(mtotal) / 1024}
    if sh("rocm-smi --showproduct"):
        return {"type": "rocm", "name": sh("rocm-smi --showproduct"), "vram_gb": 16.0}
    if sys.platform == "darwin":
        chip = sh("sysctl -n machdep.cpu.brand_string")
        if "Apple" in chip:
            ram = mem_gb()
            return {"type": "mps", "name": chip, "vram_gb": ram * 0.65}  # 统一内存可用约65%
    return None


def main():
    models_dir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "models")
    gpu = gpu_info()
    ram = mem_gb()
    free = disk_free_gb(models_dir)
    ncpu = os.cpu_count() or 2

    m = {k: os.path.join(models_dir, v) for k, v in DEAI.items()}
    m12 = os.path.join(models_dir, GGUF12)
    models = {k: p for k, p in m.items() if os.path.exists(p)}
    has_12b = os.path.exists(m12)
    any_model = has_12b or bool(models)

    if gpu and gpu["vram_gb"] >= 8 and any_model:
        profile = "gpu"; ngpu = 999; det_dev = gpu["type"]
    elif gpu and any_model:
        profile = "gpu_l"; ngpu = max(4, int(gpu["vram_gb"] / 7.5 * 48)); det_dev = gpu["type"]
    elif ram >= 8 and any_model:
        profile = "cpu"; ngpu = 0; det_dev = "cpu"
    else:
        profile = "cpu_ultra"; ngpu = 0; det_dev = "cpu"

    # ---- target 选择（级联第二级）----
    if profile == "gpu":
        target = m12 if has_12b else models.get("e4b")
    elif ram >= 16:
        target = m12 if has_12b else models.get("e4b")
    elif models.get("e2b"):
        target = m["e2b"]  # RAM>=8G 或低配均 e2b（低配靠 mmap 换页）
    else:
        target = None      # 无 e2b：main 硬扛

    chain = []
    if models.get("main"):
        chain.append(m["main"])
    if target and target not in chain:
        chain.append(target)
    if has_12b and m12 not in chain:
        chain.append(m12)

    # ---- 投机解码 draft：仅 target=12B 且 RAM≥权重 档位 ----
    draft = m["e2b"] if (models.get("e2b") and has_12b and target == m12
                         and profile in ("cpu", "gpu")) else None

    p = {
        "profile": profile, "gpu": gpu, "ram_gb": round(ram, 1),
        "disk_free_gb": round(free, 1), "cpu_cores": ncpu,
        "n_gpu_layers": ngpu, "detector_device": det_dev,
        "threads": ncpu if profile == "cpu" else min(2, ncpu),
        "ctx": 4096 if profile != "cpu_ultra" else 2048,
        "detector_ctx": 2048 if profile != "cpu_ultra" else 1024,
        "models": models,
        "model_chain": chain,
        "gguf_ok": has_12b,
        "gguf": m12 if has_12b else None,
        "n_samples": 1 if profile == "cpu_ultra" else 3,
        "draft_model": draft,
        "draft_max": 16, "draft_min": 4,
        "batch": "seq",  # 永远逐段串行，这是防 OOM 的第一原则
    }
    print(json.dumps(p, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
