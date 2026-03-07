---
name: karpathy-autoresearch
description: 深度学习训练实验方法论。适用于让 AI 自主迭代优化神经网络模型的场景。当用户需要自动跑深度学习实验、调优模型、对比训练结果时使用此 Skill。不依赖特定项目，是一套可复用的 DL 训练流程。
---

# Karpathy Autoresearch Skill

深度学习训练实验方法论。让 AI 自主修改模型代码、运行训练、评估结果、保留有效改动并迭代优化。

## Core Philosophy

> **"有效就留，无效就扔，通过推进分支来迭代"**

这是一个通用的研究流程，可应用于：
- 机器学习模型优化
- 算法调优
- 超参数搜索
- 代码性能优化
- 任何需要迭代实验的场景

## When to Use

- 用户说 "帮我优化这个模型"
- 用户说 "自动跑实验"
- 用户说 "迭代改进"
- 需要对比多个方案并保留最好的
- 有时间预算限制（如固定训练时间）

## Prerequisites

- 一个可运行的基准代码（baseline）
- 明确的评估指标（越小越好或越大越好）
- Git 版本控制
- 可重复运行的实验环境

## Generic Workflow

### 1. 准备阶段

**AI 应该：**
1. 阅读项目文档，理解目标
2. 确认基准代码可运行
3. 记录基线指标
4. 创建结果记录文件（如 `results.tsv`）
5. 创建实验分支：`git checkout -b autoresearch/<name>`

### 2. 实验循环（无限循环直到用户中断）

```
while True:
    1. 查看当前 git 状态
    2. 分析已有实验结果，提出新想法
    3. 修改代码（只改允许改的文件）
    4. git commit 提交
    5. 运行实验（重定向输出到日志文件）
    6. 读取关键指标
    7. 记录到结果表
    8. 如果指标改善 → 保留提交（keep）
    9. 如果指标变差 → git reset 回退（discard）
```

### 3. 结果记录格式

推荐使用 TSV（Tab 分隔）：

```
commit	metric	memory_gb	status	description
a1b2c3d	0.9979	44.0	keep	baseline
b2c3d4e	0.9932	44.2	keep	increase LR to 0.04
c3d4e5f	1.0050	44.0	discard	switch to GeLU
d4e5f6g	0.0000	0.0	crash	OOM
```

状态值：
- `keep` - 保留，有改进
- `discard` - 丢弃，无改进
- `crash` - 崩溃/失败

## Key Principles

### 1. 简洁原则 (Simplicity)
- 其他条件相同时，越简单越好
- 微小提升但代码变复杂？可能不值
- 删代码还能保持效果？必须留

### 2. 固定预算 (Fixed Budget)
- 每个实验有固定资源限制（时间/迭代次数）
- 确保实验之间可直接对比
- 不用担心资源分配，专注改进质量

### 3. 单一指标 (Single Metric)
- 只优化一个核心指标
- 指标要公平可比（不受无关因素影响）
- 明确指标方向（越小越好还是越大越好）

### 4. 自主迭代 (Autonomous Iteration)
- 实验循环开始后不主动询问用户
- 没想法了就重新读代码、读论文、组合之前的尝试
- 可以回退，但应该非常谨慎

### 5. 约束边界 (Constraints)
- 明确哪些文件可改，哪些只读
- 明确可用资源（包、工具等）
- 明确评估方法不可修改

## Common Patterns

### 修改范围控制
```
可修改：
- 模型架构参数（层数、宽度、注意力头数）
- 优化器设置（学习率、调度器）
- 训练流程（批次大小、数据增强）
- 超参数

不可修改：
- 评估方法（必须公平可比）
- 数据加载（确保数据一致）
- 固定常量（序列长度、时间预算等）
- 依赖包（只能用已有的）
```

### 超时处理
- 设定最大运行时间（如 10 分钟）
- 超过则杀掉进程，记为失败
- 训练时间固定（如 5 分钟），确保可比性

### 显存管理
- 显存是软性限制
- 明显提升时可接受多用
- 但不能暴涨导致 OOM

## Example: LLM Pretraining

**场景：** 优化 GPT 模型的验证集 BPB（bits per byte）

**可修改：** `train.py`（模型、优化器、训练循环）
**不可修改：** `constants.py`, `prepare.py`（评估方法、数据加载）

**基线：**
```
val_bpb: 0.9979
peak_vram_mb: 45060
```

**实验思路：**
1. 调整学习率
2. 修改模型深度/宽度
3. 更换激活函数
4. 调整批次大小
5. 尝试不同的注意力模式

**典型改进方向：**
- 使用 Muon 优化器替代 AdamW
- 添加 Value Embeddings (ResFormer)
- 使用滑动窗口注意力
- 调整初始化策略

## Best Practices

1. **一次只改一处** - 便于定位有效改动
2. **记录详细描述** - 方便后续分析
3. **定期回顾结果** - 寻找模式和趋势
4. **敢于尝试激进想法** - 卡住时换大方向
5. **保持代码整洁** - 方便自己和他人阅读

## Quick Commands Template

```bash
# 运行实验并重定向输出
python train.py > run.log 2>&1

# 提取关键指标
grep "^val_bpb:" run.log

# 提交实验
git add <files> && git commit -m "experiment: description"

# 回退到上一个实验
git reset --hard HEAD~1

# 查看实验历史
git log --oneline
```

## Notes

- 这是方法论，不是具体实现
- 根据实际项目调整细节
- 核心是「迭代 + 评估 + 选择」的循环
- 适用于任何需要自动优化的场景

## Credits

- Original: [karpathy/autoresearch](https://github.com/karpathy/autoresearch)
- Methodology extracted and generalized
