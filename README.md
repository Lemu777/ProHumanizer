# ProHumanizer

**Autonomous AIGC-rate reduction pipeline** — detect AI-generated text → rewrite it to sound human → re-detect → escalate until it passes. Runs unattended; never OOMs even on low-RAM machines.

一个**自动驾驶降 AIGC 率管线**：自动检测文本 AI 率 → 用 12B 改写模型逐段改写 → 复检 → 升级手段循环，直到低于目标阈值。全程无人值守、断点续跑，**在小内存 CPU 设备上靠权重硬盘化（mmap）做到永不 OOM**——哪怕一周改完一篇论文，它也会自动跑完。

> ⚠️ **Noncommercial license** — 本项目代码与再分发的权重**仅限非商业用途**，见 [License](#license-许可)。

---

## 为什么是这个形态

市面上"降AI率"工具是黑盒网页服务：你的论文被上传到别人服务器，按字收费，且不知道用了什么模型。本项目把整条管线开源在你自己的机器上：

| | 本项目 | 黑盒服务 |
|---|---|---|
| 模型权重 | 开源可审计（来源与许可见致谢） | 未知 |
| 数据隐私 | 全程本地，零上传 | 论文上传第三方服务器 |
| 费用 | 电费 | 按字数收费 |
| 可控性 | 阈值/档位/改写强度全可调 | 不可调 |
| 低配设备 | 2GB 内存可用（慢但不 OOM） | 不支持 |

诚实声明：改写器不保证 100% 通关所有检测器（不同检测器口径不同），但管线会自动升级手段（light→medium→strong→拆段重写），并在 `report.json` 里给你完整的每轮 AI 率历史。

## 工作原理

```
论文.txt
   │  切段（zh 300字 / en 1800字符/段）
   ▼
┌─────────────┐   AI段    ┌──────────────┐
│ DetectAnyLLM │──────────▶│ Humanizer-12B │──▶ 改写段落盘(state.json)
│  检测器      │◀──────────│  改写器       │      │
└─────────────┘  复检全部  └──────────────┘      │
   │  ai_rate ≤ target?                         │
   │  否 → 升级改写强度 / 拆小段落 → 再循环      │
   ▼  是                                        ▼
final.txt + report.json ◀────────────── 断点可 --resume
```

- **检测器**: DetectAnyLLM（ACM MM 2025，南开 VCIP）Qwen2-0.5B 基座 + zh/en LoRA。打分口径 = 段文本逐 token 平均 NLL，低于阈值判 AI（默认 zh=6.70 / en=7.14，可用你自己的样本校准）。
- **改写器**: Humanizer-12B（Gemma-4-12B 基座微调，HF `jialinyyzz/humanizer`，Apache-2.0），GGUF Q4_K_M 量化，llama.cpp 推理。三档改写强度 + 温度递增 + 拆段兜底。

## 快速开始

```bash
git clone https://github.com/Lemu777/ProHumanizer.git
cd ProHumanizer

# 1) 装依赖 + 拉预编译运行时（18MB，含 llama.cpp；不可达时脚本会提示自编译）
bash scripts/setup.sh            # 有 NVIDIA GPU: bash scripts/setup.sh --cuda

# 2) 拉模型（自动从 GitHub Release 下载，失败自动回退 hf-mirror.com；~7.7GB）
bash scripts/download_models.sh

# 3) 起跑（无人值守，跑到通关或手段用尽才停）
python3 scripts/autopilot.py --input 论文.txt --workdir run1 --target 0.10
```

产物：`run1/final.txt`（改写后全文）+ `run1/report.json`（每轮 ai_rate 历史）。
中断后 `python3 scripts/autopilot.py --workdir run1 --resume` 零丢失续跑。

Agent/CLI 自动化时遵守 [SKILL.md](SKILL.md) 的自动驾驶协议（一条命令到终态，不看中途输出）。

## 硬件档位与性能预期（实测）

`scripts/env_probe.py` 自动判定档位，无需配置：

| profile | 条件 | 检测器形态 | 改写器 | 实测速度 |
|---|---|---|---|---|
| gpu | VRAM≥8GB | torch fp16 GPU | 全层 GPU offload | 秒级/段 |
| gpu_l | 0<VRAM<8GB | torch fp16 GPU | 自动试层部分 offload | — |
| cpu | RAM≥8GB | torch fp32 CPU | CPU+mmap 多线程 | ~10s/token 级 |
| cpu_ultra | RAM<8GB | **int8 ONNX mmap（<400MB 峰值）** | CPU+mmap 2线程 ctx2048 | ~100s/token（2核3.9GB慢盘实测） |

> cpu_ultra 的 ~100s/token 不是故障：RAM 装不下 7.6GB 权重时，每 token 都触发 page fault 从盘重读冷权重页（实测 70-120MB/s 持续读盘、RSS 恒定 3GB 零 OOM）。进程健康看 `/proc/<pid>/io` 的 `read_bytes` 持续增长 + `autopilot.log` 推进。**这是设计形态：慢，但一篇论文也能一周内自动跑完，且永不 OOM。**

## 防 OOM 设计（核心工程，勿破坏）

1. **权重硬盘化**：GGUF/ONNX 权重全部 mmap（file-backed page cache）。RAM 紧张时内核把冷权重页换出到硬盘——代价是慢，不是 OOM。anonymous 内存恒定且小。
2. **REPACK=OFF 编译**：llama.cpp 默认会把量化权重解包成**等量 anonymous 内存**（mmap 机制全废，低配直接 OOM）。预编译运行时与 `build_llamacpp.sh` 均已带 `-DGGML_CPU_REPACK=OFF`。**不要**自己 `pip install llama-cpp-python` 裸编译来跑 12B。
3. **禁 mlock**：永不把权重钉死在 RAM。
4. **逐段串行**：激活内存峰值 = 单段。
5. **状态外置**：每段改写完原子落盘 `state.json`；崩溃/断电/OOM-kill 后 `--resume` 零丢失。
6. **改写保护**：改写后长度塌缩 >40% 视为失败回滚原文，防止模型摆烂缩写。

## 命令参考

```bash
# 只检测不改写
python3 scripts/detector.py --lang zh --text-file paper.txt

# 只改写一段（三种强度）
python3 scripts/rewriter.py --text "..." --instruction medium --temperature 0.8

# 主循环
python3 scripts/autopilot.py --input paper.txt --workdir run1 \
    --target 0.10 --max-rounds 8
# 可选：用你自己的样本校准阈值（各喂 300+ 字，人写 vs AI 各一）
python3 scripts/autopilot.py --workdir run1 --calib-human human.txt --calib-ai ai.txt
```

模型布局（`download_models.sh` 自动落位）：

```
models/
├── humanizer-12b-Q4_K_M.gguf      # 7.1GB 改写器（Release 分卷，自动合并+sha256校验）
├── detectanyllm/{zh,en}/          # LoRA 适配器 35MB
├── qwen2-0.5b/                    # 检测器基座 954MB
└── detectanyllm_onnx/{zh,en}/     # int8 ONNX（低配检测器，可选）
```

## 致谢与模型出处（Attribution）

本项目的两个核心模型均为第三方开源作品，我们只贡献了调用编排、阈值校准、自动驾驶循环与低配防 OOM 工程。完整声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)：

| 组件 | 原作者 | 许可 | 链接 |
|---|---|---|---|
| **Humanizer-12B**（改写） | [jialinyyzz](https://huggingface.co/jialinyyzz)（sgaofen / Stephen Yu），基座 Google gemma-4-12B | Apache-2.0 | [HF 模型](https://huggingface.co/jialinyyzz/humanizer) · [工具仓库](https://github.com/sgaofen/humanizer-local-model) |
| **DetectAnyLLM**（检测） | Jiachen Fu, Chun-Le Guo, Chongyi Li（南开大学 VCIP） | Pi-Lab 1.0（非商业） | [代码](https://github.com/fjc2005/DetectAnyLLM) · [权重](https://huggingface.co/fjc2005/DetectAnyLLM) |
| **Qwen2-0.5B**（检测基座） | 阿里通义千问团队 | Apache-2.0 | [HF 模型](https://huggingface.co/Qwen/Qwen2-0.5B) |
| **llama.cpp**（推理运行时） | ggml-org 等贡献者 | MIT | [仓库](https://github.com/ggml-org/llama.cpp) |

## License（许可）

- **本仓库代码**（scripts/ 编排层）：[PolyForm Noncommercial 1.0.0](LICENSE) —— 允许个人与研究等**非商业**使用与再分发；商用需另行授权。
- **再分发的模型权重**：各自适用原许可（见上表），Humanizer/Qwen2 为 Apache-2.0，DetectAnyLLM 为 Pi-Lab 1.0（非商业，商用联系 lichongyi@nankai.edu.cn）。

## 引用

如果你在研究中使用了本项目，请引用检测模型原论文：

```bibtex
@article{fu2025detectanyllm,
  title={DetectAnyLLM: Towards Generalizable and Robust Detection of Machine-Generated Text Across Domains and Models},
  author={Fu, Jiachen and Guo, Chun-Le and Li, Chongyi},
  journal={arXiv preprint arXiv:2509.14268},
  year={2025}
}
```

## 免责声明

本工具用于改善 AI 辅助写作的文本表达自然度。请遵守你所在机构/期刊/平台的 AIGC 使用政策——许多场合要求**披露** AI 辅助而非隐藏它。因不当使用（学术不端、欺诈等）产生的后果由使用者自行承担。
