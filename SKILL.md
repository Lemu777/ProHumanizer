---
name: aigc-autopilot
description: |
  AIGC 率自主检测+自动改写+循环通关的自动驾驶管线。基于双模型：
  DetectAnyLLM 检测器（Qwen2-0.5B+LoRA, zh/en）与 Humanizer-12B（Gemma4 GGUF Q4_K_M）。
  触发场景：降 AIGC 率、论文降AI味、AIGC检测改写、AI率通关、自动改写直到通过检测、
  aigc autopilot、humanize text、降AI检测率。高配设备 GPU 推理；极端低配设备
  权重 mmap 硬盘化 + CPU 推理，永不 OOM——哪怕一周产出一篇论文也能自动完成。
  检测→改写→复检→升级手段全状态外置落盘，断点续跑，无人值守。
---

# AIGC Autopilot（自动驾驶降AI率）

## 何时用
用户要：检测文本/论文的 AIGC 率并自动改写直到低于目标阈值；或只测不改（`detector.py` 单独用）。

## 组件
| 文件 | 作用 |
|---|---|
| scripts/env_probe.py | 环境探测 → 输出 profile（gpu / gpu_l / cpu / cpu_ultra）|
| scripts/setup.sh | 装依赖（CPU 默认；`--cuda` 启用 GPU）|
| scripts/prepare_detector.py | 一次性：合并 LoRA → ONNX int8（极端低配必需）|
| scripts/detector.py | 打分：输出每段 NLL/AI概率/是否AI |
| scripts/rewriter.py | Humanizer-12B 段级改写（light/medium/strong 三档）|
| scripts/autopilot.py | 主循环状态机（自动检测→改写→复检→升级→通关）|
| models/ | 两个模型 + detectanyllm_loRA + 可选 onnx_int8 |

## 模型布局（models/ 相对 skill 根目录）
```
models/humanizer-12b-Q4_K_M.gguf        # 7.1GB 改写器（Gemma4 12B）
models/detectanyllm/{zh,en}/            # LoRA 适配器 + tokenizer
models/qwen2-0.5b/                      # 检测器基座（prepare 时下载）
models/detectanyllm_onnx/{zh,en}/model_int8.onnx  # 低配档检测器（~250MB, mmap）
models/calib.json                       # 可选：本地校准后的 NLL 阈值
```

## 标准流程
1. **装依赖**：`bash scripts/setup.sh`（有 NVIDIA GPU 加 `--cuda`）
2. **可选低配准备**：RAM<8GB 时 `python3 scripts/prepare_detector.py`（导出 int8 mmap 版检测器）
3. **起跑**（无人值守）：
   ```
   python3 scripts/autopilot.py --input 论文.txt --workdir run1 --target 0.10 --max-rounds 8
   ```
4. **断点续跑**：任何中断后 `python3 scripts/autopilot.py --workdir run1 --resume`
5. **可选校准**：`--calib-human 人写样本.txt --calib-ai AI样本.txt` 自动定阈值
6. 产物：`workdir/final.txt` + `workdir/report.json`（含每轮 ai_rate 历史）

## 自动驾驶协议（Agent 执行时遵守）
- 一条命令跑到终态；不要在中途问用户。慢=正常（cpu_ultra 档可能极慢），看 `.wip/autopilot.log` 确认在推进即可。
- 终态三判：`report.json` 的 `status`=pass（通关）/ exhausted（手段用尽）/ running（继续 resume）。
- exhausted 时升级选项（按序）：调低 `--target` 不变、`--max-rounds` 加大、先跑 `prepare_detector.py` 校准阈值、人工换段落。
- 绝不删 `state.json`；它是断点。

## 防 OOM 机制（设计核心，勿破坏）
1. **权重硬盘化**：GGUF/ONNX 权重全部 mmap（file-backed page cache）。RAM 紧张时内核把冷权重页换出到硬盘——代价是慢，不是 OOM。anonymous 内存（会触发 OOM killer 的那种）恒定且小。编译 llama.cpp 必须带 `-DGGML_CPU_REPACK=OFF`（默认 ON 会把量化权重解包成等量 anonymous 内存，mmap 机制全废，低配直接 OOM——`build_llamacpp.sh` 已内置；二进制分发见 `thirdparty/bin/`）。
2. **禁 mlock**：llama.cpp `use_mlock=False`，永不把权重钉死在 RAM。
3. **逐段串行**：`batch=seq` 永不并行多段；激活内存峰值 = 单段。
4. **小上下文**：cpu_ultra 档 ctx=2048、threads≤2、n_batch=128。
5. **检测器低配形态**：int8 ONNX（~250MB mmap）替代 torch（anonymous ~1-2GB）。
6. **状态外置**：每段改写完原子落盘 `state.json`；崩溃/断电/OOM-kill 后 `--resume` 零丢失。
7. **速度换存活**：低配档明确接受极慢，规则是「永不让 anonymous 内存超过 RAM 的 60%」。
8. **性能预期（实测校准，勿误判故障）**：RAM 仅勉强容纳部分权重时，每 token 都要经 page fault 从盘重读冷权重页（沙箱实测 2核/3.9GB RAM/慢盘 ≈ 70-120MB/s 持续读盘、~100s/token、RSS 恒定 3GB 零 OOM）。判断进程健康看 `/proc/<pid>/io` 的 `read_bytes` 是否持续增长 + `autopilot.log` 是否推进，而非 CPU 占用或 stdout 字节（管道全缓冲会隐藏输出）。此档位一段改写可达数小时——这正是「一周一篇也不 OOM」的设计形态。极端档可换更小量化（如 Q2_K）提速，机制不变。

## 档位（env_probe 自动判定）
| profile | 条件 | 检测器 | 改写器 |
|---|---|---|---|
| gpu | VRAM≥8GB | torch fp16 GPU | 全量 GPU offload |
| gpu_l | 0<VRAM<8GB | torch fp16 GPU | 部分 offload（自动试层）|
| cpu | RAM≥8GB | torch fp32 CPU | CPU+mmap 多线程 |
| cpu_ultra | RAM<8GB | int8 ONNX mmap | CPU+mmap 双线程 ctx2048 |

## 打分口径
检测分数 = 段文本在检测器下的平均逐 token NLL（DDBSE 能量边界）。NLL 低于阈值 → 判 AI。
默认阈值 zh=6.70 / en=7.14（Qwen2-0.5B 基座实测：zh 样本 NLL AI味 6.49 / 轻人味 6.93 / 重人味 7.93；en AI 7.01 / 人 7.27）。
不同基座/量化档阈值会漂移，**强烈建议**用 `--calib-human/--calib-ai` 各喂 300+ 字真实样本校准一次（写入 models/calib.json 自动生效）；
`ai_rate` = 被判 AI 的段落占比。整篇通关条件：`ai_rate ≤ target`。
