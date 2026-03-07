# autoresearch-cn

> **致谢**
> 本项目翻译自 [autoresearch](https://github.com/karpathy/autoresearch)
> 感谢 [Andrej Karpathy](https://github.com/karpathy) 的开源贡献
> 原项目采用 MIT 许可证

---

## 这是什么

睡前给 AI 一个训练环境，让它自己做实验。它会改代码、跑训练、看效果，好的留下，不好的扔掉，然后继续试新想法。早上醒来，你就能看到一晚上的实验记录和（hopefully）更好的模型。

这个项目很简单，但能看出怎么扩展。训练代码来自 [nanochat](https://github.com/karpathy/nanochat)，改成了单卡版本。更多背景看这条[推文](https://x.com/karpathy/status/2029701092347630069)。

## 怎么工作的

项目只有几个文件：

- **`constants.py`** — 固定设置，不动
- **`prepare.py`** — 数据准备工具，不动
- **`train.py`** — AI 唯一能改的文件，包含模型、优化器、训练循环
- **`program.md`** — AI 的工作手册

每次训练固定 **5 分钟**（不含启动）。评估指标是 **val_bpb**（验证集每字节比特数），越小越好，不受词表大小影响。

## 快速开始

**需要：**
- 一张 NVIDIA GPU（H100 测试过）
- Python 3.10+
- [uv](https://docs.astral.sh/uv/)

```bash
# 1. 装依赖
uv sync

# 2. 下载数据和分词器（一次性，约 5 分钟）
uv run prepare.py

# 3. 跑一次试试（5 分钟训练 + 启动）
uv run train.py
```

## 让 AI 自己跑

在项目目录启动 Claude 或其他 AI，对它说：

```
看看 program.md，开始新实验吧，先做准备。
```

`program.md` 就是 AI 的工作手册。

## 项目结构

```
constants.py    — 固定设置
prepare.py      — 数据工具
train.py        — AI 改这个
program.md      — AI 手册
pyproject.toml  — 依赖列表
```

## 设计思路

- **只改一个文件** — AI 只能动 `train.py`，改动可控
- **固定时间** — 都跑 5 分钟，结果能直接比
- **BPB 指标** — 不受词表大小影响，公平
- **简单** — 只要 PyTorch 和几个小包，单卡单文件

## 开源协议

MIT

---

**再次感谢 [Andrej Karpathy](https://github.com/karpathy) 的精彩工作！**
