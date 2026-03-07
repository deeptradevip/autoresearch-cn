# autoresearch-cn

> **致谢**
> 本项目翻译自 [autoresearch](https://github.com/karpathy/autoresearch)
> 感谢 [Andrej Karpathy](https://github.com/karpathy) 的开源贡献
> 原项目采用 MIT 许可证

---

让 AI 自己训练 AI 的实验项目。

**这是什么？**

想象一下：你晚上睡觉前，给 AI 助手一个小型语言模型训练环境，让它自己做实验。它会：
- 修改训练代码
- 训练 5 分钟
- 看看效果有没有变好
- 好的就保留，不好的就丢弃
- 然后继续尝试新想法

第二天早上醒来，你就能看到一晚上的实验记录，还有（希望是）一个更好的模型。

**为什么有意思？**

这个项目故意做得很简单，但你可以看到如何扩展它。比如修改 `program.md` 文件，让 AI 在训练的同时做更多研究。

训练代码改编自 [nanochat](https://github.com/karpathy/nanochat)，简化成了单 GPU 版本。

更多背景可以看这条[推文](https://x.com/karpathy/status/2029701092347630069)。

## 工作原理

项目很小，只有几个文件：

- **`constants.py`** — 一些固定的设置（序列长度、训练时间等），不会被改动
- **`prepare.py`** — 准备训练数据和工具函数，不会被改动
- **`train.py`** — AI 唯一会修改的文件，包含模型结构、优化器、训练流程等
- **`program.md`** — 给 AI 的工作指南

每次训练固定跑 **5 分钟**（不包括启动时间）。

评估指标是 **val_bpb**（验证集上每字节的比特数）— 数字越小越好。这个指标不受词表大小影响，所以可以公平比较不同的模型改动。

## 快速开始

**需要准备：**
- 一张 NVIDIA GPU（在 H100 上测试过）
- Python 3.10 或更高版本
- [uv](https://docs.astral.sh/uv/)（Python 包管理工具）

```bash
# 1. 安装依赖包
uv sync

# 2. 下载数据并准备分词器（只需运行一次，大约 5 分钟）
uv run prepare.py

# 3. 跑一次训练试试（5 分钟训练 + 启动时间）
uv run train.py
```

## 如何让 AI 自己跑实验

在这个项目目录里启动你的 Claude 或其他 AI 助手，然后对它说：

```
你好，请看看 program.md 文件，我们来开始一个新实验吧！先做准备工作。
```

`program.md` 文件就像是给 AI 的工作手册。

## 项目结构

```
constants.py    — 固定设置（不改）
prepare.py      — 数据准备工具（不改）
train.py        — 模型和训练代码（AI 会改这个）
program.md      — AI 的工作指南
pyproject.toml  — 依赖包列表
```

## 为什么这样设计

- **只改一个文件** — AI 只能修改 `train.py`，这样改动范围可控，容易查看
- **固定训练时间** — 每次都跑 5 分钟，这样不管 AI 怎么改（模型大小、批次大小等），实验结果都能直接对比
- **用 BPB 指标** — 每字节比特数不受词表大小影响，即使 AI 改了词表大小，也能公平比较
- **简单独立** — 除了 PyTorch 和几个小工具包，没有其他依赖。不需要多卡训练，不需要复杂配置。一张卡，一个文件，一个指标

## 开源协议

MIT

---

**再次感谢 [Andrej Karpathy](https://github.com/karpathy) 的精彩工作！**
