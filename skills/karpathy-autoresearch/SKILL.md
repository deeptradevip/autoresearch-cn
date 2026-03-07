---
name: karpathy-autoresearch
description: >-
  当用户需要自动跑深度学习实验、迭代优化神经网络模型时使用。
  触发条件：用户说"帮我优化模型"、"自动跑实验"、"迭代改进"、
  "做实验"、"训练模型"、"调优"等关键词。
  适用场景：有明确评估指标的模型训练，需要对比多个方案并保留最优结果。
---

# Karpathy Autoresearch 实验流程

## 核心原则

> **有效就留，无效就扔，通过推进分支来迭代**

## 执行流程（严格按顺序）

### 阶段 1：初始化（只做一次）

1. **创建实验分支**
   ```bash
   git checkout -b autoresearch/$(date +%b%d | tr '[:upper:]' '[:lower:]')
   ```

2. **阅读项目文件**
   - `constants.py` — 只读，记录 MAX_SEQ_LEN、TIME_BUDGET、EVAL_TOKENS
   - `prepare.py` — 只读，理解数据加载和评估逻辑
   - `train.py` — 可修改，理解当前模型结构

3. **创建结果记录表** `results.tsv`：
   ```
   commit	val_bpb	memory_gb	status	description
   ```

4. **记录基线**（无需运行，直接记录）：
   ```
   baseline	0.9979	44.0	keep	baseline
   ```

### 阶段 2：实验循环（无限循环直到用户中断）

每轮实验必须执行：

```
1. git status                    # 确认当前分支和提交
2. 分析 results.tsv             # 找出最佳结果和趋势
3. 提出新想法 → 修改 train.py   # 一次只改一处
4. git add train.py && git commit -m "exp: <描述>"
5. timeout 600 uv run train.py > run.log 2>&1
6. 提取指标: grep "^val_bpb:\|^peak_vram_mb:" run.log
7. 记录到 results.tsv
8. 判断:
   - val_bpb 降低 → 保留（keep），继续下一轮
   - val_bpb 升高或崩溃 → git reset --hard HEAD~1，继续下一轮
```

## 修改边界

**可修改（train.py）：**
- 模型架构（层数、宽度、注意力头数）
- 优化器（类型、学习率、调度器）
- 训练流程（批次大小、数据增强）
- 超参数

**不可修改：**
- constants.py、prepare.py（评估方法必须公平可比）
- 评估逻辑（evaluate_bpb 是标准）
- 训练时间（固定 5 分钟）
- 依赖包（只能用 pyproject.toml 中已有的）

## 结果记录格式

TSV 文件，5 列，Tab 分隔：

```
commit	val_bpb	memory_gb	status	description
a1b2c3d	0.9932	44.2	keep	increase LR to 0.04
c3d4e5f	1.0050	44.0	discard	switch to GeLU
d4e5f6g	0.0000	0.0	crash	OOM
```

- **commit**: 7 字符短哈希
- **val_bpb**: 验证集 BPB，越小越好（崩溃填 0.0）
- **memory_gb**: 峰值显存 GB，保留 1 位小数（崩溃填 0.0）
- **status**: `keep` / `discard` / `crash`
- **description**: 简短描述改动（英文，< 50 字符）

## 决策规则

### 保留条件（满足任一即 keep）
- val_bpb < 上一轮最佳值
- val_bpb 相同但代码更简洁
- val_bpb 相同但显存更低

### 丢弃条件（满足任一即 discard）
- val_bpb > 上一轮最佳值
- 训练崩溃 / OOM / 超时
- 代码变复杂但 val_bpb 无改善

### 显存规则
- 软性限制：可接受适度增加换取明显改善
- 硬性限制：不能 OOM，不能超过硬件上限

## 实验思路库

卡住时按优先级尝试：

1. **学习率调优** — 0.001, 0.003, 0.01, 0.03, 0.1
2. **优化器更换** — AdamW → Muon（如果可用）
3. **模型深度** — ±2 层
4. **模型宽度** — ±25% 隐藏层维度
5. **注意力变体** — 滑动窗口、多头调整
6. **激活函数** — GeLU, SwiGLU, SiLU
7. **初始化策略** — Xavier, Kaiming
8. **组合尝试** — 将之前接近成功的改动组合

## 关键命令

```bash
# 运行实验（600秒超时）
timeout 600 uv run train.py > run.log 2>&1

# 提取指标
grep "^val_bpb:" run.log
grep "^peak_vram_mb:" run.log

# 回退到上一个实验
git reset --hard HEAD~1

# 查看实验历史
git log --oneline
```

## 注意事项

- **永不询问用户**：循环开始后自主决策，用户可能在睡觉
- **一次只改一处**：便于定位有效改动
- **超时处理**：超过 10 分钟视为失败，记为 crash
- **崩溃处理**：简单 bug 修复重跑，设计问题直接 discard
- **简洁优先**：相同效果选代码更少的方案
