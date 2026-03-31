# AI 对话玩具 — 边缘端模型量化调研报告

## 一、项目目标

在边缘端芯片上部署一个小型 AI 对话模型，用于 AI 对话玩具。要求：
- 模型足够小（< 2GB 内存）
- 对话质量可接受（能进行日常闲聊）
- 支持中文
- 两步压缩：**权重量化（INT4）** + **KV Cache 压缩（TurboQuant）**

---

## 二、TurboQuant 技术总结

### 2.1 论文信息
- **论文**: [TurboQuant: Redefining AI Efficiency with Extreme Compression](https://arxiv.org/abs/2504.19874)
- **发表**: ICLR 2026
- **作者**: Amir Zandieh, Vahab Mirrokni 等 (Google Research)
- **博客**: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/

### 2.2 核心思想
TurboQuant 解决的是 **LLM 推理时 KV Cache 的内存瓶颈**。

模型有两种内存开销：
1. **模型权重**（静态）：模型参数本身，下载后大小固定 → 用 INT4/INT8 权重量化压缩
2. **KV Cache**（动态）：推理时产生的临时数据，随对话长度线性增长 → TurboQuant 压缩这个

### 2.3 技术细节
TurboQuant 结合两个互补技术：

**PolarQuant（极坐标量化）**：
- 将向量从笛卡尔坐标转换为极坐标
- 消除内存开销，将数据映射到固定的、可预测的网格上
- 使用递归极坐标变换，将数据提炼为最终半径和描述性角度
- 在 Needle-in-a-Haystack 任务上"几乎无损"

**QJL（量化 Johnson-Lindenstrauss）**：
- 使用 JL 变换降低维度，同时保持关键关系
- 将每个数字缩减为单个符号位（+1/-1），零内存开销
- 用特殊估计器保持精度

**组合流程**: PolarQuant 做高质量压缩（捕获主要信息）→ QJL 对残差做 1-bit 纠错

### 2.4 关键结果
- KV Cache 压缩到 **3-bit**，无需训练/微调
- 内存减少 **6 倍**
- 4-bit TurboQuant 在 H100 上实现 **最高 8 倍加速**
- 测试模型：Llama-3.1-8B-Instruct、Gemma、Mistral
- 评估基准：LongBench、Needle In A Haystack、ZeroSCROLLS、RULER、L-Eval

### 2.5 社区发现
多个社区实现发现 **QJL 阶段在实际使用中反而会降低效果**——它消除偏差但放大方差，
而对于 attention 来说方差比偏差更有害。去掉 QJL 的 V3 版本反而获得了更好的压缩率和精度。

---

## 三、开源代码资源

### 3.1 Google 官方
**没有发布官方代码**，预计 2026 Q2 发布。

### 3.2 社区实现

| 项目 | 特点 | 链接 |
|------|------|------|
| tonbistudio/turboquant-pytorch | PyTorch 从头实现，改进版 V3（去掉 QJL） | https://github.com/tonbistudio/turboquant-pytorch |
| hackimov/turboquant-kv | 支持 Llama/Mistral/Qwen/Gemma/Phi 等 | https://github.com/hackimov/turboquant-kv |
| 0xSero/turboquant | Triton kernels + vLLM 集成 | https://github.com/0xSero/turboquant |
| back2matching/turboquant | `pip install turboquant`，HuggingFace 即插即用 | https://github.com/back2matching/turboquant |
| llama.cpp 集成 | C 实现，测试通过 | https://github.com/ggml-org/llama.cpp/discussions/20969 |

### 3.3 推荐使用
- **快速验证**: `back2matching/turboquant`（pip 安装，HuggingFace 兼容）
- **生产部署**: `hackimov/turboquant-kv`（多架构支持，CUDA + Triton）
- **C/C++ 部署**: llama.cpp 集成（适合嵌入式）

---

## 四、适合 AI 对话玩具的小模型

### 4.1 推荐模型（按优先级排序）

#### 第一梯队：Google Gemma 系列（最佳生态）

| 模型 | 参数量 | INT4 大小 | 特点 |
|------|--------|-----------|------|
| **Gemma 3n E2B** | 2B (动态内存 ~1GB) | ~1GB | 专为手机设计，与高通/联发科/三星合作优化 |
| **Gemma 3 1B** | 1B | **529MB** | 2585 tok/s 预填充，官方 QAT 量化版 |
| **Gemma 3 270M** | 270M | 极小 | 超紧凑，Pixel 9 上 25 次对话仅耗 0.75% 电量 |

优势：Google 提供官方 QAT（量化感知训练）模型 + Google AI Edge 部署框架。

#### 第二梯队：中文能力强

| 模型 | 参数量 | 特点 |
|------|--------|------|
| **Qwen2.5-0.5B** | 0.5B | 中文最强的超小模型 |
| **Qwen2.5-1.5B** | 1.5B | 中文能力优秀，平衡性好 |

#### 第三梯队：通用方案

| 模型 | 参数量 | 特点 |
|------|--------|------|
| **SmolLM3-3B** | 3B | 超越 Llama 3.2 3B，完全开源 |
| **Llama 3.2 1B/3B** | 1B/3B | 生态最成熟，Q4 仅 2GB |
| **TinyLlama 1.1B** | 1.1B | 极轻量 |
| **MobileLLaMA 1.4B** | 1.4B | 专为移动端优化，比 TinyLlama 快 40% |

### 4.2 针对 AI 对话玩具的选型建议

**如果目标芯片内存 ≤ 1GB**：Gemma 3 270M 或 Qwen2.5-0.5B
**如果目标芯片内存 1-2GB**：Gemma 3 1B 或 Qwen2.5-1.5B（推荐）
**如果目标芯片内存 2-4GB**：Gemma 3n E2B 或 SmolLM3-3B

**中文对话优先选 Qwen 系列**，生态和工具链优先选 Gemma 系列。

---

## 五、量化方案

### 5.1 两步压缩流程

```
原始模型 (FP16/BF16)
    ↓ 第一步：权重量化
INT4 量化模型 (体积缩小 ~4x)
    ↓ 第二步：推理时 KV Cache 压缩
TurboQuant 3-bit KV Cache (推理内存再减 ~6x)
```

### 5.2 权重量化方案

| 方案 | 说明 | 推荐场景 |
|------|------|---------|
| **QAT (量化感知训练)** | 训练时就考虑量化，精度最高 | Gemma 官方提供 QAT 版本 |
| **GPTQ** | 训后量化，精度较好 | 通用方案 |
| **AWQ** | 保护重要权重的训后量化 | 通用方案 |
| **llama.cpp GGUF** | 支持多种量化格式 (Q4_K_M 等) | C/C++ 部署 |

### 5.3 KV Cache 压缩方案

| 方案 | 说明 |
|------|------|
| **TurboQuant (PolarQuant + QJL)** | Google 原版，3-bit |
| **TurboQuant V3 (PolarQuant only)** | 社区改进，去掉 QJL，实际效果更好 |
| **KIVI** | 之前的 SOTA，TurboQuant 的对比基线 |

---

## 六、测试计划

### Phase 1: 模型选型测试
1. 下载 Gemma 3 1B QAT INT4 和 Qwen2.5-1.5B
2. 用 transformers 加载，测试基础对话质量
3. 测量内存占用和推理速度

### Phase 2: 权重量化测试
1. 对选定模型做 INT4 量化（GPTQ/AWQ）
2. 对比量化前后的对话质量
3. 测量量化后的内存和速度

### Phase 3: TurboQuant KV Cache 压缩
1. 集成 turboquant 库
2. 测试 3-bit KV Cache 下的对话质量
3. 测量长对话场景下的内存节省

### Phase 4: 综合测试
1. 权重量化 + KV Cache 压缩同时启用
2. 模拟边缘端环境（限制内存）测试
3. 最终选定模型和方案
