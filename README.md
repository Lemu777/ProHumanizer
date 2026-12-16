# ProHumanizer — AIGC Autopilot（自动驾驶降 AI 率）

> **Detect → Rewrite → Re-check → Repeat, until it passes.**
> 双 SOTA 模型 + 全自动循环 + 全 GGUF 单运行时 + mmap 防OOM设计：
> 8GB 内存笔记本能跑，4GB 极端设备也不会 OOM——慢，但一定算得完。

**English TL;DR** — ProHumanizer is an autonomous pipeline that detects AI-generated
text, rewrites it with a 12B humanizer model, re-checks with an SOTA AI-text
detector, and escalates rewriting strategies until the AI rate drops below your
target. Everything runs as GGUF on a single llama.cpp runtime with pure mmap
weight streaming: no OOM on low-RAM machines (slow instead), zero third-party
Python dependencies, crash-resumable state machine. Noncommercial license.

---

## 它做什么

给定一篇论文/文章（txt），skill 自动完成：

```
分段 → DetectAnyLLM 检测每段 NLL → AI 段落 → Humanizer-12B 三档改写
  ↑                                              ↓
  └── 升级手段（light→medium→strong→多次循环）← 复检仍高
```

- **逐段闭环**：只有被判 AI 的段落才改写，通过段落永不重写（原文保真）
- **状态外置**：每段落盘 `state.json`，断电/OOM-kill/中断后 `--resume` 零丢失
- **无人值守**：一条命令跑到终态（pass / exhausted），无需人工干预
- 产物：`final.txt`（终稿）+ `report.json`（每段得分、每轮 ai_rate、完整审计链）

## 双模型（均已在 Release 提供转好的 GGUF，自动下载 + SHA256 校验）

| 角色 | 模型 | 出处 | 许可 |
|---|---|---|---|
| 改写器 | Humanizer-12B（Gemma-4-12B 基座微调，GGUF Q4_K_M 7.6GB） | [jialinyyzz/humanizer](https://huggingface.co/jialinyyzz/humanizer)（作者 **sgaofen / Stephen Yu**，配套项目 [sgaofen/humanizer-local-model](https://github.com/sgaofen/humanizer-local-model)）；基座 Gemma-4-12B © **Google**（[Gemma Terms](https://ai.google.dev/gemma/terms)） | Apache-2.0（模型权重；基座受 Gemma Terms 约束） |
| 检测器 | DetectAnyLLM（Qwen2-0.5B+LoRA 合并，GGUF Q8_0 ≈520MB×2） | [fjc2005/DetectAnyLLM](https://github.com/fjc2005/DetectAnyLLM) · [HF](https://huggingface.co/fjc2005/DetectAnyLLM)（作者 **Jiachen Fu**，通讯 **Chun-Le Guo**，南开大学 VCIP，ACM MM 2025，[arXiv:2509.14268](https://arxiv.org/abs/2509.14268)，MIRAGE 基准 93.8K 样本） | Pi-Lab License 1.0（学术/研究用途；商用需联系 lichongyi@nankai.edu.cn） |
| 检测器基座 | Qwen2-0.5B | [Qwen/Qwen2-0.5B](https://huggingface.co/Qwen/Qwen2-0.5B)（阿里通义） | Apache-2.0 |

致谢与完整声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) 与 [licenses/](licenses/)。
**我们只提供编排脚本与运行时；模型权重归属原作者。检测分数阈值基于官方机制
（逐 token NLL 能量边界）在量化模型上重新锚定，欢迎用自己领域的样本校准。**

## 快速开始

```bash
# 1. 环境（拉预编译 llama.cpp 运行时 + 探测设备档位；零 pip 依赖）
bash scripts/setup.sh

# 2. 模型（GitHub Release 优先，失败自动回退 HF 镜像；分卷自动合并 + sha256 校验）
bash scripts/download_models.sh

# 3. 起跑（无人值守）
python3 scripts/autopilot.py --input 论文.txt --workdir run1 --target 0.10 --max-rounds 8

# 任何中断后续跑
python3 scripts/autopilot.py --workdir run1 --resume

# 只检测不改写
python3 scripts/detector.py --input 论文.txt --lang zh
```

Windows/macOS：本项目仅在 Linux x86_64 实测过；其他平台需自行编译 llama.cpp
（`scripts/build_llamacpp.sh`，**务必保持 GGML_CPU_REPACK=OFF**）。

## 设备档位（env_probe 自动判定）

| 档位 | 条件 | 行为 | 实测预期 |
|---|---|---|---|
| gpu | VRAM ≥ 8GB | 双模型全量 offload | 检测毫秒级；改写 ~15-25 tok/s |
| gpu_l | 0 < VRAM < 8GB | 自动试层，部分 offload | 与可用 VRAM 线性 |
| cpu | RAM ≥ 8GB | CPU + mmap 多线程 | 数秒/段检测，改写 ~1-3 tok/s（2核） |
| cpu_ultra | RAM < 8GB | CPU + mmap 双线程 ctx2048 | **~60s/token 已贴盘读理论下限，零 OOM**（2核/3.9GB RAM 慢盘实测；一段改写数小时，但能完成） |

> cpu_ultra 的设计哲学：**速度换存活**。权重全 mmap，RAM 紧张时内核把冷权重页
> 换出到盘——代价是每 token 都要读盘（实测 70-120MB/s 持续读、RSS 恒定 ~3GB），
> 但 anonymous 内存恒定很小，OOM killer 永远没有理由动手。给足时间，它一定算完。

## 防 OOM 机制（设计核心）

1. **REPACK=OFF 编译**：llama.cpp 默认会把量化权重解包成等量 anonymous 内存
   （低配直接 OOM）。我们编译时关闭，权重保持 file-backed mmap——这套二进制
   随 Release 分发，`build_llamacpp.sh` 也已内置。
2. **禁 mlock**：永不钉死权重。
3. **逐段串行**：内存峰值 = 单段激活。
4. **小上下文**：cpu_ultra 档 ctx=2048、threads≤2。
5. **检测器 GGUF 化**：520MB Q8_0 mmap，与改写器共用同一运行时，加载 <1s。
6. **状态外置**：`state.json` 原子落盘。

## 检测口径与校准

分数 = 段文本在 DetectAnyLLM（Qwen2-0.5B + LoRA 合并）下的逐 token 平均 NLL。
AI 文能量低（NLL 小）、人写能量高（NLL 大），低于阈值判 AI。
默认阈值（GGUF Q8_0 上锚定）：zh=6.63 / en=5.71。
**强烈建议**用你领域的真实样本校准一次（各 300+ 字）：

```bash
python3 scripts/detector.py --input 人写样本.txt --calib-human ... --calib-ai ...
```

## 仓库结构与许可

```
scripts/   全部编排脚本（setup/download/env_probe/autopilot/detector/rewriter）
licenses/  第三方许可全文
LICENSE    本仓库代码：PolyForm Noncommercial 1.0.0（非商业使用/再分发）
```

- 本仓库**代码**（scripts、SKILL.md、文档）© 2026 Lemu777，PolyForm Noncommercial 1.0.0。
- 第三方模型权重各自许可（见上表）；本项目分发的 GGUF 均为原权重的格式转换，
  权利义务随原许可。
- llama.cpp（MIT）为外部运行时，随 Release 分发的预编译二进制遵循其原许可。

## 引用 DetectAnyLLM

```bibtex
@inproceedings{fu2025detectanyllm,
  title     = {DetectAnyLLM: Towards Generalized and Robust Detection of Machine-Generated Text},
  author    = {Fu, Jiachen and Guo, Chun-Le and Li, Chongyi and others},
  booktitle = {ACM Multimedia},
  year      = {2025},
  eprint    = {arXiv:2509.14268}
}
```
