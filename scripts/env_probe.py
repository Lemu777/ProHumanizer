#!/usr/bin/env python3
"""环境探测：决定推理档位。输出 JSON profile。
档位:
  gpu      - 有可用 CUDA/ROCm/MPS GPU 且显存 >= 8GB：检测器+改写器全 GPU
  gpu_l    - GPU 显存 < 8GB：改写器部分 offload（n-gpu-layers 自动试），检测器 GPU
  cpu      - RAM >= 8GB：CPU 推理，mmap 权重（默认 llama.cpp 行为），多线程
  cpu_ultra- RAM < 8GB：CPU + mmap + 单/双线程 + 最小 ctx + 逐段处理，靠 page cache 换页防 OOM
"""
import json, os, subprocess, sys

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
    gguf = os.path.join(models_dir, "humanizer-12b-Q4_K_M.gguf")
    has_gguf = os.path.exists(gguf)

    if gpu and gpu["vram_gb"] >= 8 and has_gguf:
        profile = "gpu"; ngpu = 999; det_dev = gpu["type"]
    elif gpu and has_gguf:
        profile = "gpu_l"; ngpu = max(4, int(gpu["vram_gb"] / 7.5 * 48)); det_dev = gpu["type"]
    elif ram >= 8 and has_gguf:
        profile = "cpu"; ngpu = 0; det_dev = "cpu"
    else:
        profile = "cpu_ultra"; ngpu = 0; det_dev = "cpu"

    draft = os.path.join(models_dir, "gemma-3-1b-it-Q4_K_M.gguf")
    p = {
        "profile": profile, "gpu": gpu, "ram_gb": round(ram, 1),
        "disk_free_gb": round(free, 1), "cpu_cores": ncpu,
        "n_gpu_layers": ngpu, "detector_device": det_dev,
        "threads": ncpu if profile == "cpu" else min(2, ncpu),
        "ctx": 4096 if profile != "cpu_ultra" else 2048,
        "detector_ctx": 2048 if profile != "cpu_ultra" else 1024,
        "gguf_ok": has_gguf,
        "gguf": gguf if has_gguf else None,
        # 投机解码仅在 RAM≥权重 档位有收益；draft 与 target 必须同词表（Gemma 家族）
        "draft_model": draft if (has_gguf and os.path.exists(draft)
                                 and profile in ("cpu", "gpu")) else None,
        "draft_max": 16, "draft_min": 4,
        "batch": "seq",  # 永远逐段串行，这是防 OOM 的第一原则
    }
    print(json.dumps(p, ensure_ascii=False, indent=1))

if __name__ == "__main__":
    main()
