---
name: aigc-autopilot
description: |
  AIGC 率自主检测+自动改写+循环通关的自动驾驶管线。全模型 GGUF、共用一个
  llama.cpp 运行时、全 mmap 零第三方 Python 依赖。检测器=DetectAnyLLM
  （Qwen2-0.5B+LoRA 合并, Q8_0, zh/en）。改写器=三级级联：R1 deai-main(0.8B)
  快速草稿 → R2 硬件适配档(e2b/e4b/12B) → R3+ humanizer-12B 无条件兜底
  （不管什么硬件，极端低配=慢而不弃）。每级过质量门（长度比/数字保真/相关性/
  语言守卫），不过自动升级，全不过回原文+规则层兜底。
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
| scripts/setup.sh | 拉预编译运行时 + 探测档位（零 pip 依赖）|
| scripts/download_models.sh | 模型/运行时下载（Release 优先 → hf-mirror 回退，全 SHA256 校验）|
| scripts/build_llamacpp.sh | 可选：自编译 llama.cpp（REPACK=OFF，Release 不可达时）|
| scripts/prepare_detector.py | 可选：从官方 HF 权重本地构建检测器 GGUF（需 torch）|
| scripts/detector.py | 打分：llama-nll 段级 NLL（GGUF 后端），输出每段 NLL/AI概率/是否AI |
| scripts/rewriter.py | 段级改写（多采样选优+质量门，按 model_chain 自动升级）|
| scripts/quality.py | 质量门与规则层：AI词密度/数字保真/相关性/语言守卫/rules_post |
| scripts/autopilot.py | 主循环状态机（自动检测→改写→复检→升级→通关）|

## 模型布局（models/ 相对 skill 根目录）
```
models/deaimodel_main_v1_q4_k_m.gguf    # 534MB 级联 R1 草稿级（0.8B）
models/deaimodel_e2b_v1_q4_k_m.gguf     # 3.4GB 级联 R2 档（2B；兼作 12B 投机解码 draft）
models/deaimodel_e4b_v1_q4_k_m.gguf     # 5.3GB 级联 R2 档（4B，WITH_E4B=1 选装）
models/humanizer-12b-Q4_K_M.gguf        # 7.2GB 级联 R3+ 无条件兜底（Gemma 12B）
models/detectanyllm_gguf/detector-{zh,en}.q8_0.gguf  # 检测器（LoRA 已合并, ~520MB each, mmap）
models/calib.json                       # 可选：本地校准后的 NLL 阈值
```

## 标准流程
1. **安装**：`bash scripts/setup.sh && bash scripts/download_models.sh`
2. **起跑**（无人值守）：
   ```
   python3 scripts/autopilot.py --input 论文.txt --workdir run1 --target 0.10 --max-rounds 8
   ```
3. **断点续跑**：任何中断后 `python3 scripts/autopilot.py --workdir run1 --resume`
4. **可选校准**：`--calib-human 人写样本.txt --calib-ai AI样本.txt` 自动定阈值
5. 产物：`workdir/final.txt` + `workdir/report.json`（含每轮 ai_rate 历史）

## 自动驾驶协议（Agent 执行时遵守）
- 一条命令跑到终态；不要在中途问用户。慢=正常（cpu_ultra 档可能极慢），看 `.wip/autopilot.log` 确认在推进即可。
- 终态三判：`report.json` 的 `status`=pass（通关）/ exhausted（手段用尽）/ running（继续 resume）。
- exhausted 时升级选项（按序）：`--max-rounds` 加大、先跑阈值校准、人工换段落、（最后）调高 `--target`。
- 绝不删 `state.json`；它是断点。

## 防 OOM 机制（设计核心，勿破坏）
1. **权重硬盘化**：GGUF 权重全部 mmap（file-backed page cache）。RAM 紧张时内核把冷权重页换出到硬盘——代价是慢，不是 OOM。anonymous 内存（会触发 OOM killer 的那种）恒定且小。编译 llama.cpp 必须带 `-DGGML_CPU_REPACK=OFF`（默认 ON 会把量化权重解包成等量 anonymous 内存，mmap 机制全废，低配直接 OOM——`build_llamacpp.sh` 已内置；预编译二进制随 Release 分发）。
2. **禁 mlock**：永不把权重钉死在 RAM。
3. **逐段串行**：永不并行多段；激活内存峰值 = 单段。
4. **小上下文**：cpu_ultra 档 ctx=2048、threads≤2、n_batch=128。
5. **状态外置**：每段改写完原子落盘 `state.json`；崩溃/断电/OOM-kill 后 `--resume` 零丢失。
6. **速度换存活**：低配档明确接受极慢，规则是「永不让 anonymous 内存超过 RAM 的 60%」。
7. **性能预期（实测校准，勿误判故障）**：RAM 装不下 7.6GB 权重时，每 token 都要经 page fault 从盘重读冷权重页（沙箱实测 2核/3.9GB RAM/慢盘 ≈ 70-120MB/s 持续读盘、RSS 恒定 ~3GB 零 OOM）。判断进程健康看 `/proc/<pid>/io` 的 `read_bytes` 是否持续增长 + `autopilot.log` 是否推进，而非 CPU 占用或 stdout 字节（管道全缓冲会隐藏输出）。此档位一段改写可达数小时——这正是「一周一篇也不 OOM」的设计形态。改写质量优先，**不换更低量化**（Q4_K_M 是质量底线）。

## 档位与三级级联（env_probe 自动判定）
| profile | 条件 | 检测器 | R2 档（target）|
|---|---|---|---|
| gpu | VRAM≥8GB | GGUF `-ngl 999`（0.5B 全进 VRAM）| 12B(在则)→e4b |
| gpu_l | 0<VRAM<8GB | GGUF `-ngl 999` | RAM≥16G: 12B(在则)→e4b；否则 e2b |
| cpu | RAM≥8GB | GGUF CPU | RAM≥16G: 12B(在则)→e4b；否则 e2b |
| cpu_ultra | RAM<8GB | GGUF CPU mmap（~520MB）| e2b（mmap 换页态硬跑）|

级联顺序 `model_chain=[main, target, 12B]`：被标记段落先用 main 快草稿（~10 tok/s），
门不过升 target，再不过**无条件上 12B**（不管什么硬件——极端低配只是慢，不是弃）。
每级过质量门（长度比 0.72-1.45 ∧ 数字保真≥0.85 ∧ 相关性≥0.45 ∧ 语言守卫）；
全级失败 → 原文+rules_post 确定性兜底（削AI词/长句62字切分/段落参差），永不产出跑题文本。
e2b/e4b 缺席时 chain 自动降为 [main, 12B]；e4b 需 `WITH_E4B=1` 下载。

## 打分口径
检测分数 = 段文本在检测器（DetectAnyLLM=Qwen2-0.5B+LoRA 合并）下的平均逐 token NLL（DDL 能量边界）。
NLL 低于阈值 → 判 AI。默认阈值 zh=6.63 / en=5.71（GGUF Q8_0 锚定值见 models/calib.json 缺省）。
量化/基座不同阈值会漂移，**强烈建议**用 `--calib-human/--calib-ai` 各喂 300+ 字真实样本校准一次（写入 models/calib.json 自动生效）；
`ai_rate` = 被判 AI 的段落占比。整篇通关条件：`ai_rate ≤ target`。

## 投机解码（target=12B 且 cpu/gpu 档自动启用）
draft 必须与 target **同词表**：实测唯一可行组合 = deaimodel_e2b(2B) 做 humanizer-12B
的 draft（同 Gemma 262144 词表；速度收益待目标硬件实测）。main(qwen35, 248320 词表)
词表不兼容，已否决。
llama-completion 不支持 draft，走 llama-server HTTP 路径（-fa on + KV q8_0，KV 匿名内存减半）。
生命周期：autopilot.py 在会话开头启动常驻 server（双模型加载一次），
经 `AIGC_LLAMA_SERVER` 环境变量传给 rewriter 子进程复用，结束/退出时停止——
绝不逐段自起自停（每段多 3 分钟加载）。env_probe 只在 target=12B 且档位∈(cpu,gpu) 时设置 draft_model。
**仅 RAM≥权重的档位**：mmap 换页场景每步仍要读 target 全部权重，draft 徒增盘读是负优化
（cpu_ultra 档实测已贴盘读理论下限 ~60s/token，投机解码无收益，已被门控排除）。

## 模型致谢与许可
- 改写器 humanizer-12B 与 deaimodel_main/e2b/e4b：来自 ai-text-humanizer
  （github.com/Lemu777/ai-text-humanizer，MIT；Wikipedia 人工平行语料 SFT，
  基座 Gemma，Gemma 使用许可见 licenses/）。main=0.8B 草稿级、e2b/e4b=2B/4B 精修档、
  12B=兜底。实测口径：e2b 中文压缩过猛时质量门拒收并自动升级 12B，其核心价值是
  12B 投机解码 draft。
- 检测器：DetectAnyLLM（arXiv 2509.14268, ACM MM 2025, 南开 VCIP；基座 Qwen2-0.5B,
  Apache-2.0）。检测权重 Pi-Lab License 1.0（不再分发，商用联系作者），
  详见 THIRD_PARTY_NOTICES.md。
