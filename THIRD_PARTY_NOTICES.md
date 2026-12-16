# 第三方组件与模型声明（THIRD PARTY NOTICES）

本项目（ProHumanizer）是编排胶水层：检测（判断 AIGC 率）与改写（降 AIGC 率）两个核心能力
来自下列第三方模型。我们只贡献了调用、阈值校准、自动驾驶循环与低配防 OOM 工程。
使用本项目前请阅读并遵守各原作品的许可。

---

## 1. 改写模型 — Humanizer-12B（把 AI 味文本改写得更像人写）

- **原作者 / 发布者**: HF 用户 [jialinyyzz](https://huggingface.co/jialinyyzz)（sgaofen / Stephen Yu），
  配套工具仓库 [sgaofen/humanizer-local-model](https://github.com/sgaofen/humanizer-local-model)
- **模型主页**: https://huggingface.co/jialinyyzz/humanizer
- **基座模型**: Google [gemma-4-12B](https://huggingface.co/google/gemma-4-12B)（基座适用 Google 的 Gemma 使用条款）
- **许可**: Apache License 2.0（允许再分发；本仓库 Release 中的 `humanizer-12b-Q4_K_M.gguf`
  分卷即官方 `humanizer-12b-Q4_K_M.gguf`（7,625,160,864 字节）的原样分卷，未做任何修改）
- 本地许可副本: [licenses/Humanizer-APACHE-2.0.txt](licenses/Humanizer-APACHE-2.0.txt)

## 2. 检测模型 — DetectAnyLLM（判断文本是否 AI 生成）

- **论文**: Jiachen Fu, Chun-Le Guo, Chongyi Li. *DetectAnyLLM: Towards Generalizable and
  Robust Detection of Machine-Generated Text Across Domains and Models.* ACM MM 2025 (Dublin).
  [arXiv:2509.14268](https://arxiv.org/abs/2509.14268)
- **作者机构**: VCIP, CS, Nankai University（南开大学）；通讯作者 Chun-Le Guo，项目负责人 Chongyi Li
- **官方代码**: https://github.com/fjc2005/DetectAnyLLM
- **官方权重**: https://huggingface.co/fjc2005/DetectAnyLLM
- **许可**: Pi-Lab License 1.0 —— 允许非商业目的的源码与二进制再分发（含修改），
  但须保留版权声明与免责声明；**禁止商业用途**（商用须联系原作者 lichongyi@nankai.edu.cn）。
  本仓库 Release 中分发的检测器权重（LoRA 适配器 / int8 ONNX 转换件）为非商业再分发，
  并按其条款完整保留声明，见 [licenses/DetectAnyLLM-PiLab-1.0.txt](licenses/DetectAnyLLM-PiLab-1.0.txt)。
- **本仓库对权重的改动说明**:
  - LoRA 适配器（zh/en）：原样再分发（来自官方发布）；
  - `detectanyllm_onnx/*/model_int8.onnx`：由官方 LoRA 合并进基座后经 ONNX 导出 + int8 动态量化
    得到的**转换派生物**（便于低配设备 mmap 推理），数学功能与原权重一致。

## 3. 检测器基座 — Qwen2-0.5B

- **原作者**: 阿里云通义千问团队，https://huggingface.co/Qwen/Qwen2-0.5B
- **许可**: Apache License 2.0

## 4. 推理运行时 — llama.cpp（本仓库 Release 附预编译二进制）

- **项目**: https://github.com/ggml-org/llama.cpp ，**许可**: MIT License
- 本仓库 Release 的 `runtime-linux-x86_64.tar.gz` 为自编译产物（Linux x86_64，CPU 版，
  编译开关 `GGML_CPU_REPACK=OFF` 以保证低内存设备纯 mmap 加载）。补丁/改动：无功能修改，
  仅编译配置差异；亦可用 `scripts/build_llamacpp.sh` 自行编译。

## 5. 检测基准（论文引用）

DetectAnyLLM 的评测基准 MIRAGE（93.8K 样本，5 域 10 语料 17 个源 LLM）由原论文作者构建，
本项目未再分发 MIRAGE 数据，仅在 README 的机制说明中引用其思路。

---

### 再分发许可摘要表

| 组件 | 原作者 | 许可 | 允许非商业再分发 | 允许商用 |
|---|---|---|---|---|
| Humanizer-12B 权重/GGUF | jialinyyzz (sgaofen) | Apache-2.0 | ✓ | ✓ |
| DetectAnyLLM 检测权重 | Jiachen Fu, Chun-Le Guo, Chongyi Li (南开) | Pi-Lab 1.0 | ✓ | ✗（需联系作者） |
| Qwen2-0.5B 基座 | 阿里通义千问 | Apache-2.0 | ✓ | ✓ |
| llama.cpp 运行时 | ggml-org 等 | MIT | ✓ | ✓ |
| 本仓库胶水代码 | Lemu777 | [PolyForm Noncommercial 1.0.0](LICENSE) | ✓ | ✗（需另行授权） |

> 若你计划将本项目用于商业用途：检测器权重（Pi-Lab）需先获得原作者商业授权
> （lichongyi@nankai.edu.cn，或自行替换为其他许可的检测模型，`scripts/detector.py`
> 接口不变）；本仓库代码为 PolyForm Noncommercial，商用授权请联系仓库作者。
