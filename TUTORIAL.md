# Autoresearch 教程：从零开始训练语言模型

欢迎！这份教程会带你从零开始，理解如何训练一个语言模型。即使你完全没有机器学习背景，也能跟着这份教程理解每一个概念。

## 📚 学习路线图

学完这份教程，你将掌握以下知识点：

### 基础概念
1. **语言模型的本质** - 理解语言模型如何预测下一个词
2. **Transformer 架构** - 现代语言模型的核心架构
3. **训练循环** - 模型如何从数据中学习

### 数据处理
4. **分词（Tokenization）** - 如何把文本转换成数字
5. **BPE 算法** - 字节对编码的工作原理
6. **数据加载器** - 如何高效地喂数据给模型
7. **BOS 对齐打包** - 最大化数据利用率的技巧

### 模型架构
8. **注意力机制（Attention）** - 让模型关注重要信息
9. **Query、Key、Value** - 注意力的三个核心组件
10. **因果注意力** - 语言模型的关键约束
11. **多头注意力** - 从多个角度理解文本
12. **RoPE 位置编码** - 用旋转编码位置信息
13. **前馈网络（MLP）** - 增强表示能力
14. **残差连接** - 让深层网络更容易训练
15. **层归一化** - 稳定训练过程
16. **滑动窗口注意力** - 节省计算资源
17. **Value Embedding** - 增加模型表达能力

### 训练技术
18. **优化器（Optimizer）** - 如何更新模型参数
19. **AdamW** - 自适应学习率优化器
20. **Muon** - 专为矩阵设计的优化器
21. **梯度累积** - 用小显存训练大 batch
22. **学习率调度** - 动态调整学习率
23. **权重衰减** - 防止过拟合

### 评估与实验
24. **BPB（Bits Per Byte）** - 词表无关的评估指标
25. **MFU（模型 FLOPs 利用率）** - 衡量 GPU 使用效率
26. **超参数调优** - 如何系统地改进模型
27. **实验方法论** - 科学地进行实验

---

我们会用最简单的语言，把复杂的概念拆解成一个个小问题，一步步解答。

## 第一章：认识 nanochat

### 1.1 什么是 nanochat

**先理解"语言模型"是什么**

你用过 ChatGPT 吗？你输入一句话，它能接着往下写。这背后就是语言模型在工作。

语言模型的本质是：**给定前面的文字，预测下一个词是什么。**

比如你输入"今天天气"，模型可能预测下一个词是"很好"或"不错"。它不是真的"理解"天气，而是从大量文本中学到了这种模式。

**nanochat 是什么**

nanochat 是 Andrej Karpathy（特斯拉前 AI 总监）创建的一个教学项目。它的目标是：**用最简单的方式，展示如何从零训练一个语言模型。**

想象你要学做菜：
- 复杂的方式：给你一本 500 页的烹饪百科，里面有各种理论、技巧、变体
- 简单的方式：给你一个 2 页的菜谱，从买菜到上桌，每一步都清清楚楚

nanochat 就是那个 2 页的菜谱。它不追求功能齐全，而是追求**让你看懂每一步在做什么**。

**为什么叫"nano"**

"nano" 是"纳米"的意思，表示"极小"。nanochat 的代码量很小，核心逻辑都在一个文件里，你可以在一天内读完并理解。

### 1.2 为什么需要 nanochat

**现有框架的问题**

你可能听说过 Hugging Face Transformers、PyTorch Lightning 这些框架。它们很强大，但也很复杂：

- **文件太多**：一个功能的代码分散在几十个文件里
- **抽象太多**：为了通用性，加了很多抽象层，反而看不清本质
- **配置复杂**：需要写很多配置文件，才能跑起来

这就像你想学开车，但教练给你一本飞机维修手册。虽然飞机也是交通工具，但对初学者来说太复杂了。

**nanochat 的价值**

nanochat 的设计理念是：

1. **单文件设计**：所有核心逻辑都在一个文件里
   - 想看模型怎么定义的？在这个文件里
   - 想看训练循环怎么写的？也在这个文件里
   - 不用在几十个文件之间跳来跳去

2. **最小依赖**：只依赖最必要的库
   - PyTorch：深度学习框架
   - 几个数据处理库：处理文本数据
   - 没有其他花哨的依赖

3. **直接可运行**：不需要复杂的配置
   - 改几个参数（比如模型大小）
   - 运行一个命令
   - 就开始训练了

### 1.3 nanochat 的核心设计

**训练语言模型的三个核心问题**

不管多复杂的语言模型，训练时都要解决这三个问题：

**问题 1：数据怎么喂给模型？**

模型不能直接读文本文件。我们需要：
- 把文本转换成数字（分词）
- 把数字组织成批次（batching）
- 按顺序喂给模型

这就是**数据加载器（DataLoader）**的工作。

**问题 2：模型长什么样？**

模型就是一个数学函数：
- 输入：一串数字（代表前面的文字）
- 输出：下一个数字的概率分布（代表下一个词的可能性）

这个函数有很多参数（可能几百万个），这些参数就是模型要"学习"的东西。

这就是**模型架构（Model Architecture）**，我们用的是 GPT 架构。

**问题 3：怎么让模型变聪明？**

一开始，模型的参数是随机的，预测结果也是乱的。我们需要：
- 让模型预测下一个词
- 看看预测对不对（计算损失）
- 调整参数，让下次预测更准确

这就是**优化器（Optimizer）**的工作。

**完整的训练流程**

把这三个部分串起来，就是完整的训练流程：

```
1. 数据加载器准备一批数据
2. 模型根据输入预测下一个词
3. 计算预测和真实答案的差距（损失）
4. 优化器根据损失调整模型参数
5. 回到步骤 1，重复这个过程
```

每重复一次，模型就变聪明一点点。重复几百万次后，模型就能生成像样的文本了。

---

**第一章小结**

这一章我们理解了语言模型的本质（预测下一个词）、nanochat 的价值（单文件、最小依赖、直接可运行），以及训练的三个核心问题：数据怎么喂给模型、模型长什么样、怎么让模型变聪明。下一章我们会看 autoresearch 项目的具体设计。

---
## 第二章：autoresearch 项目概览

### 2.1 项目目标

**autoresearch 是什么**

autoresearch 是基于 nanochat 的一个实验项目。它有一个特殊的约束：**只能训练 5 分钟。**

为什么要这个约束？因为：

1. **快速实验**：5 分钟就能看到结果，可以快速尝试不同的想法
2. **公平比较**：大家都用 5 分钟，比较谁的方法更好
3. **资源友好**：不需要昂贵的 GPU 训练几天几夜

这就像给你 5 分钟做一道菜，你需要精心设计每一步：
- 哪些步骤可以并行？
- 哪些食材最重要？
- 怎么在有限时间内做出最好的味道？

**项目的挑战**

在 5 分钟内训练语言模型，面临很多挑战：

1. **模型不能太大**：太大的模型，5 分钟连一轮都跑不完
2. **数据要高效**：读取数据不能太慢，否则浪费训练时间
3. **每一步都要优化**：代码效率要高，充分利用 GPU

这就是为什么 autoresearch 的代码写得很精细，每一行都有明确的目的。

### 2.2 核心设计理念

**理念 1：简单 > 复杂**

很多研究论文会提出复杂的技巧，但 autoresearch 的哲学是：**先把简单的东西做好。**

举个例子：
- 复杂的做法：用 10 种不同的注意力机制，每种都有特殊的参数
- 简单的做法：用标准的注意力机制，但把参数调到最优

经验表明，简单方法调好了，往往比复杂方法效果更好。

**理念 2：可读 > 可扩展**

这个项目的目标不是构建一个通用框架，而是**让你理解训练的每一个细节**。

所以代码的写法是：
- 宁愿重复一些代码，也要保持逻辑清晰
- 不做过度抽象，直接写出具体的实现
- 变量名清晰明了，一看就知道是什么

比如，我们不会写一个通用的 `Attention` 类支持 100 种配置，而是直接写出我们用的那一种注意力机制。

**理念 3：实验 > 工程**

这是一个研究项目，目标是：
- 快速尝试新想法
- 看看什么方法有效
- 分享实验结果

所以代码的组织方式是：
- 超参数直接写在代码里，不用配置文件
- 想改什么，直接改代码
- 不需要考虑向后兼容性

### 2.3 文件结构说明

项目只有三个核心文件，我们逐个详细解释。

**constants.py - 固定常量**

这个文件定义了比赛规则，**不能修改**：

```python
MAX_SEQ_LEN = 2048       # 上下文长度
TIME_BUDGET = 300        # 训练时间预算（5分钟 = 300秒）
EVAL_TOKENS = 40 * 524288  # 评估用的 token 数量
```

让我们理解每一个常量：

**MAX_SEQ_LEN = 2048**
- 这是模型一次能看到的最大文本长度
- 2048 个 token 大约相当于 1500 个英文单词
- 为什么是 2048？因为这是 GPU 内存和计算效率的平衡点
- 更长的上下文需要更多内存，计算也更慢

**TIME_BUDGET = 300**
- 训练时间限制：300 秒 = 5 分钟
- 这是"净训练时间"，不包括数据准备和模型初始化
- 代码会在训练循环中计时，超过 300 秒就停止

**EVAL_TOKENS = 40 * 524288**
- 评估时使用的 token 总数：约 2100 万个 token
- 为什么要固定？为了公平比较不同模型
- 如果每个人用不同的评估数据量，结果就没法比较了

**prepare.py - 数据准备**

这个文件负责两件事：

**第一件事：下载数据**
- 从 Hugging Face 下载文本数据集
- 数据集叫 `climbmix-400b-shuffle`，是一个高质量的文本集合
- 数据分成 6543 个小文件（叫做 shard，分片）
- 每个文件约 300MB，用 Parquet 格式存储

为什么要分成这么多小文件？
- 方便并行下载，多个文件同时下载更快
- 可以只下载一部分用于测试
- 读取时可以按需加载，不用一次性读入内存

**第二件事：训练分词器**
- 分词器的作用是把文本转换成数字
- 我们训练一个 BPE 分词器，词表大小 8192
- 训练好后保存起来，训练模型时直接加载

这个文件还包含了：
- `Tokenizer` 类：封装分词器的使用
- `make_dataloader` 函数：创建数据加载器
- `evaluate_bpb` 函数：评估模型性能

**train.py - 训练脚本**

这是最核心的文件，包含：

**模型定义**（第 30-293 行）
- `GPTConfig`：模型配置
- `CausalSelfAttention`：注意力层
- `MLP`：前馈网络
- `Block`：Transformer 块
- `GPT`：完整的模型

**优化器**（第 295-428 行）
- `MuonAdamW`：混合优化器
- 结合了 AdamW 和 Muon 两种优化算法

**超参数**（第 430-453 行）
- 模型大小、学习率等可调参数
- 想做实验，就改这里的值

**训练循环**（第 455-632 行）
- 初始化模型和优化器
- 循环训练 5 分钟
- 评估并输出结果

**为什么这样组织文件？**

这种组织方式的好处是：

1. **职责清晰**：每个文件做一件事
   - `constants.py`：定义规则
   - `prepare.py`：准备数据
   - `train.py`：训练模型

2. **依赖关系简单**：
   - `train.py` 依赖 `constants.py` 和 `prepare.py`
   - `prepare.py` 依赖 `constants.py`
   - 没有循环依赖

3. **容易定位问题**：
   - 数据有问题？看 `prepare.py`
   - 模型有问题？看 `train.py`
   - 不用在几十个文件里找

---

**第二章小结**

这一章我们了解了 autoresearch 的目标（5 分钟训练约束）、三个设计理念（简单、可读、实验导向），以及三个核心文件的分工：constants.py 定义规则、prepare.py 准备数据、train.py 是核心训练脚本。下一章我们会深入数据准备的细节。

---
## 第三章：数据准备

### 3.1 数据集选择

**为什么需要数据？**

语言模型是从数据中学习的。就像小孩学说话，需要听大人说很多话，模型也需要"读"很多文本。

数据的质量直接影响模型的质量：
- 垃圾数据 → 垃圾模型
- 高质量数据 → 高质量模型

**我们用的数据集：climbmix-400b-shuffle**

这是一个精心准备的数据集：

**名字的含义**
- `climb`：这是数据集的系列名
- `400b`：包含 4000 亿个 token（b = billion = 十亿）
- `shuffle`：数据已经打乱顺序

**数据从哪来？**
- 网页文本（维基百科、新闻、博客等）
- 书籍
- 代码（GitHub 等）
- 经过清洗，去掉了低质量内容

**数据有多大？**
- 总共 6543 个文件（shard）
- 每个文件约 300MB
- 全部下载需要约 2TB 空间
- 但我们只下载 8 个文件用于实验（约 2.4GB）

**为什么用 Parquet 格式？**

数据以 Parquet 格式存储。这是什么？

Parquet 是一种列式存储格式，专门为大数据设计：

**优点 1：压缩效率高**
- 文本数据有很多重复，Parquet 能高效压缩
- 同样的数据，Parquet 比纯文本小 3-5 倍

**优点 2：读取速度快**
- Parquet 支持列式读取，只读需要的列
- 我们只需要 `text` 列，不需要其他元数据

**优点 3：支持流式读取**
- 不需要一次性加载整个文件到内存
- 可以一块一块地读取（row group）

**数据的结构**

每个 Parquet 文件包含一个表格：

```
| text                                    |
|-----------------------------------------|
| "The quick brown fox jumps over..."    |
| "Machine learning is a subset of..."   |
| "In 1969, humans first landed on..."   |
| ...                                     |
```

每一行是一个文档（document），可能是一篇文章、一个网页、或一段代码。

### 3.2 分词器训练

**什么是分词？为什么需要分词？**

计算机只认识数字，不认识文字。我们需要把文字转换成数字，这个过程叫**分词（Tokenization）**。

**最简单的分词方法：字符级**

把每个字符映射成一个数字：

```
"Hello" → [72, 101, 108, 108, 111]
```

问题：
- 词表太小（只有 256 个 ASCII 字符），模型学不到词的概念
- 序列太长，"Hello" 需要 5 个 token

**另一个极端：词级**

把每个词映射成一个数字：

```
"Hello world" → [1234, 5678]
```

问题：
- 词表太大（英语有几十万个词），模型参数太多
- 遇到新词就不认识了（比如 "ChatGPT" 这个新词）

**最佳方案：BPE（Byte Pair Encoding）**

BPE 是一个折中方案，它的思想是：
- 常见的词用一个 token 表示（比如 "the" → 一个 token）
- 罕见的词拆成几个 token（比如 "ChatGPT" → "Chat" + "GPT"）

**BPE 算法详解**

让我们用一个简单的例子理解 BPE：

**步骤 1：从字符开始**

假设我们的训练数据是：
```
"low" 出现 5 次
"lower" 出现 2 次
"newest" 出现 6 次
"widest" 出现 3 次
```

初始词表：`['l', 'o', 'w', 'e', 'r', 'n', 's', 't', 'i', 'd']`

**步骤 2：统计字符对频率**

看看哪些字符对出现最频繁：
```
"lo" 出现 7 次（5次在low，2次在lower）
"ow" 出现 7 次
"es" 出现 9 次（6次在newest，3次在widest）
"st" 出现 9 次
...
```

**步骤 3：合并最频繁的字符对**

"es" 和 "st" 出现最多（9次），我们合并 "es"：

词表变成：`['l', 'o', 'w', 'e', 'r', 'n', 's', 't', 'i', 'd', 'es']`

现在 "newest" 可以表示为：`['n', 'e', 'w', 'es', 't']`

**步骤 4：重复这个过程**

继续统计、合并，直到词表达到目标大小（比如 8192）。

最终，常见的词会被合并成一个 token，罕见的词会被拆成几个 token。

**我们的 BPE 配置**

```python
VOCAB_SIZE = 8192  # 词表大小
SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
```

**VOCAB_SIZE = 8192**
- 词表包含 8192 个 token
- 为什么是 8192？这是 2 的 13 次方，对计算机友好
- 更大的词表能表示更多词，但模型参数也更多

**SPLIT_PATTERN**
- 这是一个正则表达式，定义了如何切分文本
- 它告诉 BPE 算法：哪些地方可以切分，哪些地方不能切分
- 比如 "don't" 不会被切成 "don" 和 "t"，而是保持为一个整体

**训练分词器的代码**

```python
tokenizer = rustbpe.Tokenizer()
tokenizer.train_from_iterator(text_iterator(), vocab_size, pattern=SPLIT_PATTERN)
```

这段代码做了什么？

1. `text_iterator()` 从数据文件中逐个读取文档
2. `train_from_iterator()` 运行 BPE 算法，统计字符对频率并合并
3. 训练完成后，得到一个词表和合并规则

**为什么用 rustbpe？**

`rustbpe` 是用 Rust 语言写的 BPE 实现，比 Python 快很多：
- Python 版本：训练需要 30 分钟
- Rust 版本：训练只需要 2 分钟

速度快 15 倍！

**保存分词器**

训练好的分词器保存为两个文件：

1. `tokenizer.pkl`：分词器本身（词表 + 合并规则）
2. `token_bytes.pt`：每个 token 对应多少字节（用于评估）

为什么需要 `token_bytes.pt`？后面评估模型时会用到。

### 3.3 数据加载器实现

**数据加载器的作用**

训练时，我们需要不断地给模型喂数据。数据加载器就是负责：
1. 从文件中读取文本
2. 用分词器转换成数字
3. 组织成批次（batch）
4. 喂给模型

**关键设计：BOS 对齐**

BOS 是 "Beginning of Sequence" 的缩写，表示"序列开始"。

我们的设计是：**每一行的第一个 token 都是 BOS。**

为什么这样设计？

**问题：文档边界**

假设我们有两个文档：
```
文档1: "The cat sat on the mat."
文档2: "Machine learning is fun."
```

如果直接拼接：
```
"The cat sat on the mat. Machine learning is fun."
```

模型会认为 "mat." 后面应该接 "Machine"，但这是错误的——它们是两个不相关的文档。

**解决方案：BOS 标记**

在每个文档前加 BOS：
```
<BOS> "The cat sat on the mat."
<BOS> "Machine learning is fun."
```

这样模型就知道：看到 BOS，说明新文档开始了，前面的内容不相关。

**关键设计：最佳适配打包**

我们需要把多个文档打包到一行中，怎么打包最高效？

**目标**：一行有 2049 个位置（2048 + 1），要塞尽可能多的完整文档。

**算法**：

```
1. 维护一个文档缓冲区（buffer）
2. 对于当前行的剩余空间：
   - 找到能完整放入的最大文档
   - 如果找到了，放进去
   - 如果找不到（所有文档都太大），裁剪最短的文档填满
3. 重复直到这一行填满
```

**举个例子**

假设一行有 10 个位置，文档缓冲区有：
```
文档A: 3 个token
文档B: 5 个token
文档C: 8 个token
文档D: 2 个token
```

打包过程：
```
位置 0-2: 放文档B (5个token) → 剩余5个位置
位置 5-7: 放文档A (3个token) → 剩余2个位置
位置 8-9: 放文档D (2个token) → 填满！
```

文档C太大放不下，留在缓冲区等下一行。

**为什么这样设计？**

1. **100% 利用率**：没有浪费的位置，每个 token 都是真实数据
2. **尽量保持文档完整**：优先放完整文档，实在不行才裁剪
3. **高效**：用贪心算法，不需要复杂的优化

**代码实现**（`prepare.py:260-321`）

核心逻辑：

```python
for row_idx in range(B):  # B 是 batch size
    pos = 0
    while pos < row_capacity:  # row_capacity = 2049
        # 找到能完整放入的最大文档
        best_idx = -1
        best_len = 0
        for i, doc in enumerate(doc_buffer):
            if len(doc) <= remaining and len(doc) > best_len:
                best_idx = i
                best_len = len(doc)

        if best_idx >= 0:
            # 找到了，放进去
            doc = doc_buffer.pop(best_idx)
            row_buffer[row_idx, pos:pos+len(doc)] = torch.tensor(doc)
            pos += len(doc)
        else:
            # 找不到，裁剪最短的文档填满
            shortest_idx = min(range(len(doc_buffer)), key=lambda i: len(doc_buffer[i]))
            doc = doc_buffer.pop(shortest_idx)
            row_buffer[row_idx, pos:pos+remaining] = torch.tensor(doc[:remaining])
            pos += remaining
```

这段代码实现了我们刚才描述的算法。

---

**第三章小结**

这一章我们学习了数据准备的全过程：使用 climbmix 数据集（Parquet 格式高效存储）、训练 BPE 分词器（从字符开始统计合并，常见词用一个 token）、设计数据加载器（BOS 对齐标记文档开始，最佳适配打包实现 100% 利用率）。下一章我们会深入模型架构的细节。

---
## 第四章：模型架构

### 4.1 GPT 模型基础

**什么是 GPT？**

GPT 是 "Generative Pre-trained Transformer" 的缩写：
- **Generative（生成式）**：能生成文本
- **Pre-trained（预训练）**：在大量数据上训练过
- **Transformer**：使用 Transformer 架构

**Transformer 是什么？**

Transformer 是 2017 年提出的一种神经网络架构。在此之前，处理文本主要用 RNN（循环神经网络），但 RNN 有个问题：**必须按顺序处理，很慢。**

Transformer 的创新是：**可以并行处理所有位置。**

想象你在读一篇文章：
- RNN 的方式：从第一个词开始，一个一个往后读
- Transformer 的方式：同时看所有词，然后让它们互相"交流"

**GPT 的整体结构**

GPT 就像一个流水线，数据从头流到尾：

```
输入文本
   ↓
[1] Token Embedding（把数字转成向量）
   ↓
[2] Block 1（第一层 Transformer）
   ↓
[3] Block 2（第二层 Transformer）
   ↓
   ...
   ↓
[N] Block N（第 N 层 Transformer）
   ↓
[N+1] 输出层（预测下一个词）
   ↓
输出概率分布
```

每个 Block 都做同样的事情：
1. 注意力层：让 token 之间交换信息
2. 前馈网络：对每个 token 做非线性变换

**为什么要堆叠多层？**

一层 Transformer 只能学到简单的模式，多层可以学到复杂的模式：

- **第 1-2 层**：学习语法（主谓宾、时态等）
- **第 3-5 层**：学习语义（词的意思、上下文关系）
- **第 6-8 层**：学习推理（因果关系、逻辑推理）

就像盖房子，一层一层往上搭，越高越复杂。

**代码中的模型定义**

```python
class GPT(nn.Module):
    def __init__(self, config):
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(vocab_size, n_embd),  # Token embedding
            "h": nn.ModuleList([Block(config, i) for i in range(n_layer)]),  # N 个 Block
        })
        self.lm_head = nn.Linear(n_embd, vocab_size)  # 输出层
```

- `wte`：Word Token Embedding，把 token ID 转成向量
- `h`：Hidden layers，N 个 Transformer Block
- `lm_head`：Language Model head，输出层，预测下一个词

### 4.2 注意力机制详解

**什么是注意力？**

注意力机制是 Transformer 的核心。让我们用一个例子理解：

句子："The animal didn't cross the street because **it** was too tired."

问题："it" 指代什么？

人类一眼就能看出 "it" 指代 "animal"，而不是 "street"。为什么？因为我们会**注意**到 "tired" 这个词，而动物会累，街道不会累。

注意力机制就是让模型做同样的事情：**在处理一个词时，关注其他相关的词。**

**注意力的三个角色：Q、K、V**

注意力机制用三个向量来工作：

**Query（查询）**：我在找什么？
- 当前词想要什么信息
- 比如 "it" 的 Query 是"我想知道我指代谁"

**Key（键）**：我是什么？
- 每个词的特征标签
- 比如 "animal" 的 Key 是"我是一个生物"

**Value（值）**：我的内容是什么？
- 每个词的实际信息
- 比如 "animal" 的 Value 包含"动物"的语义信息

**注意力的计算过程**

```
步骤 1：计算相似度
Query · Key = 相似度分数
"it" 的 Query 和 "animal" 的 Key 点积 → 高分
"it" 的 Query 和 "street" 的 Key 点积 → 低分

步骤 2：归一化（Softmax）
把分数转换成概率（加起来等于 1）
animal: 0.7
street: 0.1
tired: 0.2

步骤 3：加权求和
用概率作为权重，对 Value 加权求和
输出 = 0.7 × animal的Value + 0.1 × street的Value + 0.2 × tired的Value
```

这样，"it" 的新表示就融合了 "animal" 的信息（权重最高）。

**代码实现**（`train.py:62-97`）

```python
def forward(self, x):
    q = self.c_q(x)  # Query：我在找什么？
    k = self.c_k(x)  # Key：每个位置是什么？
    v = self.c_v(x)  # Value：每个位置的内容

    # Flash Attention 3：高效计算注意力
    y = fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size)

    y = self.c_proj(y)  # 投影回原始维度
    return y
```

**什么是 Causal Attention（因果注意力）？**

`causal=True` 表示使用因果注意力，这是语言模型的关键约束：

**规则：每个词只能看到它前面的词，不能看到后面的词。**

为什么？因为我们在预测下一个词，如果能看到后面的词，那就是作弊了。

想象你在做完形填空：
- 错误的方式：看到后面的答案再填空
- 正确的方式：只根据前面的内容填空

**多头注意力（Multi-Head Attention）**

我们不是只算一次注意力，而是算多次（多个"头"）：

```python
n_head = 6  # 6 个注意力头
```

为什么要多个头？因为不同的头可以关注不同的信息：
- 头 1：关注语法关系（主谓宾）
- 头 2：关注语义关系（同义词、反义词）
- 头 3：关注位置关系（远近）
- ...

就像你用不同的角度看同一个问题，能得到更全面的理解。

**分组查询注意力（Grouped Query Attention）**

我们用了一个优化技巧：

```python
n_head = 6      # Query 有 6 个头
n_kv_head = 6   # Key 和 Value 也有 6 个头
```

如果 `n_kv_head < n_head`，就是分组查询注意力。比如：
- 6 个 Query 头
- 2 个 Key/Value 头
- 每 3 个 Query 头共享 1 个 Key/Value 头

好处：减少内存使用，加快计算速度，效果几乎不变。

**RoPE 位置编码**

模型需要知道 token 的位置信息。为什么？

因为 "狗咬人" 和 "人咬狗" 意思完全不同，但如果不考虑位置，模型看到的只是 {狗, 咬, 人} 这三个词，无法区分顺序。

**传统方法：绝对位置编码**

给每个位置加一个固定的向量：
```
位置 0: [0.1, 0.2, 0.3, ...]
位置 1: [0.4, 0.5, 0.6, ...]
位置 2: [0.7, 0.8, 0.9, ...]
```

问题：位置 100 和位置 101 的向量可能完全不相关，模型学不到"相邻"的概念。

**RoPE：旋转位置编码**

RoPE 的思想是：**用旋转角度来编码位置。**

想象一个时钟：
- 位置 0：指针指向 12 点
- 位置 1：指针旋转 30 度
- 位置 2：指针旋转 60 度
- ...

相邻位置的旋转角度相近，自然地编码了"相邻"的概念。

**代码实现**（`train.py:53-59`）

```python
def apply_rotary_emb(x, cos, sin):
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:]  # 把向量分成两半
    y1 = x1 * cos + x2 * sin         # 旋转公式（第一部分）
    y2 = x1 * (-sin) + x2 * cos      # 旋转公式（第二部分）
    return torch.cat([y1, y2], 3)    # 拼接回去
```

这是二维旋转的公式：
```
x' = x * cos(θ) - y * sin(θ)
y' = x * sin(θ) + y * cos(θ)
```

其中 θ（theta）是旋转角度，由位置决定。

**RoPE 的优势**

1. **相对位置自然编码**：两个位置的点积自动包含了它们的相对距离
2. **外推性好**：训练时见过位置 0-2048，推理时也能处理位置 2049-4096
3. **计算高效**：只需要乘法，不需要额外的参数

### 4.3 模型组件实现

**前馈网络（MLP）**

每个 Transformer Block 除了注意力层，还有一个前馈网络（`train.py:100-110`）：

```python
class MLP(nn.Module):
    def __init__(self, config):
        self.c_fc = nn.Linear(n_embd, 4 * n_embd)      # 扩展 4 倍
        self.c_proj = nn.Linear(4 * n_embd, n_embd)    # 压缩回去

    def forward(self, x):
        x = self.c_fc(x)           # 扩展
        x = F.relu(x).square()     # 激活函数：ReLU²
        x = self.c_proj(x)         # 压缩
        return x
```

**为什么需要 MLP？**

注意力层让 token 之间交换信息，但不改变每个 token 的"表达能力"。MLP 的作用是：**增强每个 token 的表示。**

想象注意力层是"开会讨论"，MLP 是"独立思考"。两者结合，效果更好。

**为什么扩展 4 倍？**

```python
n_embd = 768        # 输入维度
4 * n_embd = 3072   # 中间维度
```

扩展到更高维度，模型有更大的"思考空间"，能学到更复杂的模式。然后再压缩回去，保持维度一致。

**为什么用 ReLU²？**

```python
x = F.relu(x).square()  # 先 ReLU，再平方
```

这是一个创新的激活函数。传统的激活函数是 ReLU 或 GELU，但 ReLU² 有一些优势：
- 更平滑的梯度
- 更好的训练稳定性
- 计算简单（只需要一次平方）

**Value Embedding（值嵌入）**

这是 autoresearch 的一个创新设计（`train.py:85-88`）：

```python
if ve is not None:
    ve = ve.view(B, T, self.n_kv_head, self.head_dim)
    gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
    v = v + gate.unsqueeze(-1) * ve
```

**什么是 Value Embedding？**

除了标准的 token embedding（把 token ID 转成向量），我们还为某些层添加了 value embedding。

**为什么需要它？**

标准的 token embedding 是共享的，所有层都用同一个。但不同层可能需要不同的信息：
- 浅层：关注语法、拼写
- 深层：关注语义、推理

Value embedding 让每一层有自己的"记忆库"，可以存储该层特定的信息。

**Gate 机制**

```python
gate = 2 * torch.sigmoid(self.ve_gate(x[..., :self.ve_gate_channels]))
```

Gate 是一个 0-2 之间的数，控制混合多少 value embedding：
- gate = 0：不用 value embedding
- gate = 1：均匀混合
- gate = 2：更多 value embedding

这个 gate 是**输入相关的**，不同的输入会有不同的 gate 值。模型会学习什么时候需要 value embedding。

**为什么只在部分层使用？**

```python
def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2
```

这个函数决定哪些层有 value embedding。规则是：**隔一层用一次，最后一层一定用。**

比如 8 层模型：
```
层 0: 无
层 1: 有
层 2: 无
层 3: 有
层 4: 无
层 5: 有
层 6: 无
层 7: 有（最后一层）
```

为什么不是每层都用？因为：
1. 节省参数：value embedding 也需要参数
2. 避免冗余：相邻层的功能类似，不需要都有

**滑动窗口注意力**

为了节省计算，我们使用滑动窗口注意力（`train.py:196-207`）：

```python
WINDOW_PATTERN = "SSSL"  # S=短窗口, L=长窗口
```

**什么是滑动窗口？**

标准注意力：每个 token 看到所有历史 token
- 位置 100 可以看到位置 0-99（100 个 token）
- 位置 2000 可以看到位置 0-1999（2000 个 token）

问题：计算量是 O(n²)，序列越长越慢。

滑动窗口注意力：每个 token 只看最近的一个窗口
- 窗口大小 = 1024
- 位置 100 可以看到位置 0-99（100 个 token）
- 位置 2000 可以看到位置 976-1999（1024 个 token）

好处：计算量是 O(n)，快很多。

**窗口模式**

```python
WINDOW_PATTERN = "SSSL"
```

这个字符串定义了每一层的窗口大小：
- S（Short）：短窗口 = 1024
- L（Long）：长窗口 = 2048（全上下文）

对于 8 层模型，模式是：
```
层 0: S (1024)
层 1: S (1024)
层 2: S (1024)
层 3: L (2048)
层 4: S (1024)  ← 循环回到开头
层 5: S (1024)
层 6: S (1024)
层 7: L (2048)  ← 最后一层总是 L
```

**为什么这样设计？**

1. **浅层用短窗口**：浅层主要学习局部模式（语法、拼写），不需要看太远
2. **深层用长窗口**：深层学习全局模式（推理、一致性），需要看更远
3. **最后一层用长窗口**：确保输出时能看到全部上下文

**残差连接和层归一化**

每个 Block 的完整结构（`train.py:113-122`）：

```python
class Block(nn.Module):
    def forward(self, x, ve, cos_sin, window_size):
        x = x + self.attn(norm(x), ve, cos_sin, window_size)  # 残差连接
        x = x + self.mlp(norm(x))                              # 残差连接
        return x
```

**什么是残差连接？**

```python
x = x + self.attn(...)  # 不是 x = self.attn(...)
```

这个 `+` 号很重要，它是残差连接（Residual Connection）。

**为什么需要残差连接？**

想象你在爬楼梯：
- 没有残差连接：每一层都要从头开始学
- 有残差连接：每一层只需要学"增量"，在前一层的基础上改进

好处：
1. 梯度流动更顺畅，训练更稳定
2. 深层网络更容易训练
3. 如果某一层学不到有用的东西，可以直接跳过（输出 0）

**什么是层归一化？**

```python
def norm(x):
    return F.rms_norm(x, (x.size(-1),))
```

归一化的作用是：**把数值稳定在一个合理的范围。**

为什么需要？因为经过多层计算，数值可能变得很大或很小，导致训练不稳定。

RMS Norm（Root Mean Square Normalization）的公式：
```
x_norm = x / sqrt(mean(x²))
```

它把向量的"长度"归一化到 1 左右，但保持方向不变。

---

**第四章小结**

这一章我们深入理解了 GPT 模型架构：Transformer 可以并行处理、多层堆叠学习复杂模式，注意力机制让 token 交换信息（Q/K/V 三个角色、因果约束、多头设计、RoPE 位置编码），还有各种关键组件（MLP 增强表示、Value Embedding 增加记忆、滑动窗口节省计算、残差连接稳定训练、层归一化稳定数值）。下一章我们会学习训练流程和优化技术。

---
## 第五章：训练流程

### 5.1 优化器选择

**什么是优化器？**

优化器的工作是：**根据损失，调整模型参数，让模型变得更好。**

想象你在爬山，目标是到达山顶（最小损失）：
- 你站在某个位置（当前参数）
- 你看看周围哪个方向是上坡（计算梯度）
- 你朝那个方向走一步（更新参数）
- 重复这个过程，直到到达山顶

**为什么需要不同的优化器？**

模型有不同类型的参数：
- Embedding（嵌入层）：稀疏更新，每次只更新用到的 token
- 矩阵（注意力、MLP）：密集更新，每次更新所有参数
- 标量（层归一化的缩放因子）：只有几个数

不同类型的参数，适合不同的优化策略。

**我们的混合优化器策略**

```python
class MuonAdamW(torch.optim.Optimizer):
    """混合优化器：Muon 用于矩阵，AdamW 用于其他"""
```

我们用两种优化器：

**AdamW：用于 embeddings 和标量**

AdamW 是 Adam 的改进版，特点是：
- **自适应学习率**：每个参数有自己的学习率
- **动量**：记住之前的梯度方向，避免震荡
- **权重衰减**：防止参数过大，避免过拟合

为什么适合 embedding？
- Embedding 是稀疏的，每次只更新几个 token
- 自适应学习率能处理这种不均匀的更新

**Muon：用于矩阵参数**

Muon 是一个新的优化器，专门为大矩阵设计。特点是：
- **正交化**：保持梯度方向的稳定性
- **归一化**：自动调整步长
- **快速收敛**：对大矩阵特别有效

为什么适合矩阵？
- 注意力层和 MLP 的参数都是大矩阵
- Muon 能更好地利用矩阵的结构

**学习率设置**

不同参数组有不同的学习率（`train.py:237-267`）：

```python
# Embedding 学习率
embedding_lr = 0.6

# Unembedding（输出层）学习率
unembedding_lr = 0.004

# 矩阵参数学习率
matrix_lr = 0.04

# 标量参数学习率
scalar_lr = 0.5
```

**为什么 embedding_lr 最大？**

Embedding 更新很稀疏，每次只更新几个 token，所以可以用更大的学习率。

**为什么 unembedding_lr 最小？**

输出层直接影响预测结果，需要小心调整，所以用最小的学习率。

**学习率缩放**

```python
dmodel_lr_scale = (model_dim / 768) ** -0.5
```

这是一个重要的技巧：**学习率与模型维度成反比。**

为什么？因为：
- 大模型（高维度）：参数多，梯度累积效应强，需要小学习率
- 小模型（低维度）：参数少，梯度累积效应弱，需要大学习率

公式：`lr ∝ 1/√d_model`

这个缩放规则是在 768 维度上调优的，其他维度按比例缩放。

### 5.2 训练循环设计

**梯度累积**

GPU 显存有限，我们不能一次性处理太大的 batch。解决方案是**梯度累积（Gradient Accumulation）**。

**问题：显存不够**

假设我们想要的 batch size 是 524,288 个 token，但 GPU 显存只能容纳 128 × 2048 = 262,144 个 token。

怎么办？

**解决方案：分批累积**

```python
TOTAL_BATCH_SIZE = 524288      # 目标 batch size
DEVICE_BATCH_SIZE = 128        # GPU 能处理的 batch size
tokens_per_step = 128 * 2048 = 262144
grad_accum_steps = 524288 / 262144 = 2  # 需要累积 2 次
```

**代码实现**（`train.py:547-553`）

```python
for micro_step in range(grad_accum_steps):  # 循环 2 次
    loss = model(x, y)                      # 前向传播
    loss = loss / grad_accum_steps          # 缩放损失（重要！）
    loss.backward()                         # 反向传播，累积梯度
    x, y, epoch = next(train_loader)        # 加载下一批数据

optimizer.step()                            # 一次性更新参数
model.zero_grad()                           # 清空梯度
```

**为什么要缩放损失？**

```python
loss = loss / grad_accum_steps
```

这一行很关键。如果不缩放：
- 第 1 次：梯度 = g
- 第 2 次：梯度 = g + g = 2g
- 更新参数时，步长是 2g，太大了！

缩放后：
- 第 1 次：梯度 = g/2
- 第 2 次：梯度 = g/2 + g/2 = g
- 更新参数时，步长是 g，正好！

**效果**

梯度累积让我们用小显存训练大 batch：
- 实际 batch size：524,288 token
- GPU 显存需求：只需要容纳 262,144 token
- 训练效果：和真正的大 batch 一样

**学习率调度**

学习率不是固定的，而是随训练进度变化。这叫**学习率调度（Learning Rate Scheduling）**。

**为什么需要调度？**

想象你在找一个山谷的最低点：
- **开始时**：你不知道方向，需要小心探索 → 小学习率
- **中间时**：你知道大致方向了，可以大步前进 → 大学习率
- **结束时**：你快到最低点了，需要精细调整 → 小学习率

**我们的调度策略**（`train.py:519-526`）

```python
def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        # 阶段 1：Warmup（预热）
        return progress / WARMUP_RATIO
    elif progress < 1.0 - WARMDOWN_RATIO:
        # 阶段 2：稳定期
        return 1.0
    else:
        # 阶段 3：Warmdown（降温）
        cooldown = (1.0 - progress) / WARMDOWN_RATIO
        return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC
```

**阶段 1：Warmup（预热）**

```
进度 0% → 学习率 = 0
进度 5% → 学习率 = 0.5 × 初始学习率
进度 10% → 学习率 = 1.0 × 初始学习率
```

为什么需要预热？
- 开始时，模型参数是随机的，梯度可能很大
- 如果直接用大学习率，可能导致参数爆炸
- 慢慢增加学习率，让模型稳定下来

**阶段 2：稳定期**

```
进度 10%-50% → 学习率 = 1.0 × 初始学习率
```

这是主要的训练阶段，用恒定的学习率。

**阶段 3：Warmdown（降温）**

```
进度 50% → 学习率 = 1.0 × 初始学习率
进度 75% → 学习率 = 0.5 × 初始学习率
进度 100% → 学习率 = 0.0 × 初始学习率
```

为什么需要降温？
- 接近训练结束时，模型已经接近最优
- 大学习率可能导致震荡，跳不到最优点
- 逐渐降低学习率，让模型精细调整

**超参数配置**

```python
WARMUP_RATIO = 0.0      # 预热占 0% 时间
WARMDOWN_RATIO = 0.5    # 降温占 50% 时间
FINAL_LR_FRAC = 0.0     # 最终学习率 = 0
```

我们的配置是：
- 不预热（因为训练时间短，5 分钟）
- 后 50% 时间降温
- 最终学习率降到 0

**权重衰减调度**

除了学习率，权重衰减也会调度（`train.py:532-533`）：

```python
def get_weight_decay(progress):
    return WEIGHT_DECAY * (1 - progress)
```

权重衰减随训练进度线性减小：
- 进度 0%：权重衰减 = 0.2
- 进度 50%：权重衰减 = 0.1
- 进度 100%：权重衰减 = 0.0

为什么？
- 训练初期：需要正则化，防止过拟合
- 训练后期：让模型充分拟合数据，不需要太多正则化

### 5.3 评估指标

**什么是评估指标？**

训练时，我们需要一个数字来衡量模型的好坏。这个数字就是**评估指标（Evaluation Metric）**。

**常见的指标：Perplexity（困惑度）**

Perplexity 是语言模型最常用的指标，公式是：

```
Perplexity = exp(交叉熵损失)
```

含义：模型平均在多少个词中"困惑"。

比如 Perplexity = 100，意思是模型平均在 100 个词中选择，不确定哪个是正确答案。

**问题：Perplexity 依赖词表大小**

- 词表 8192：Perplexity = 50
- 词表 32768：Perplexity = 60

哪个模型更好？无法比较！因为词表大小不同。

**我们的指标：BPB（Bits Per Byte）**

BPB 是一个**词表无关**的指标，衡量的是：**平均每个字节需要多少比特来编码。**

**为什么叫 Bits Per Byte？**

计算机存储文本时，每个字符用 1 个字节（8 bits）。

如果模型完美预测，理论上可以压缩文本：
- 原始文本：1 字节 = 8 bits
- 完美压缩：可能只需要 1-2 bits

BPB 衡量的就是这个压缩率。

**BPB 的计算**（`prepare.py:327-349`）

```python
def evaluate_bpb(model, tokenizer, batch_size):
    total_nats = 0.0      # 总损失（单位：nats）
    total_bytes = 0       # 总字节数

    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, reduction='none').view(-1)  # 每个 token 的损失
        y_flat = y.view(-1)
        nbytes = token_bytes[y_flat]  # 每个 token 对应多少字节
        mask = nbytes > 0             # 排除特殊 token
        total_nats += (loss_flat * mask).sum().item()
        total_bytes += nbytes.sum().item()

    return total_nats / (math.log(2) * total_bytes)  # 转换成 bits per byte
```

**步骤详解**

**步骤 1：计算每个 token 的损失**

```python
loss_flat = model(x, y, reduction='none')
```

`reduction='none'` 表示不求平均，返回每个 token 的损失。

损失是交叉熵，单位是 **nats**（自然对数）。

**步骤 2：获取每个 token 的字节数**

```python
nbytes = token_bytes[y_flat]
```

`token_bytes` 是一个查找表，存储每个 token 对应多少字节。

比如：
- token "the" → 3 字节
- token "a" → 1 字节
- token "<BOS>" → 0 字节（特殊 token）

**步骤 3：排除特殊 token**

```python
mask = nbytes > 0
```

特殊 token（如 BOS）不对应实际文本，不应该计入评估。

**步骤 4：累加损失和字节数**

```python
total_nats += (loss_flat * mask).sum()
total_bytes += nbytes.sum()
```

**步骤 5：转换成 bits per byte**

```python
return total_nats / (math.log(2) * total_bytes)
```

- `total_nats / total_bytes`：每字节的 nats
- `/ math.log(2)`：转换成 bits（因为 1 bit = log(2) nats）

**BPB 的含义**

- **BPB = 1.0**：非常好！接近理论最优（英文文本的熵约为 1.0-1.5 bits/byte）
- **BPB = 2.0**：还不错，模型学到了一些模式
- **BPB = 4.0**：较差，模型基本在瞎猜

**为什么 BPB 更好？**

1. **词表无关**：不管词表多大，BPB 都可以比较
2. **直观**：直接对应压缩率
3. **公平**：评估的是模型对原始文本的理解，而不是对 token 的记忆

---

**第五章小结**

这一章我们学习了训练的核心技术：混合优化器策略（AdamW 处理稀疏更新、Muon 处理大矩阵、学习率按模型维度缩放），训练循环设计（梯度累积用小显存训练大 batch、学习率调度分三阶段、权重衰减随进度减小），以及 BPB 评估指标（计算每字节比特数、词表无关、公平比较）。下一章我们会学习如何运行实验和调优。

---
## 第六章：运行实验

### 6.1 环境准备

**系统要求**

运行 autoresearch 需要：
- **GPU**：NVIDIA GPU，至少 24GB 显存（推荐 H100 或 A100）
- **操作系统**：Linux 或 macOS（Windows 需要 WSL）
- **Python**：3.10 或更高版本
- **CUDA**：11.8 或更高版本

**为什么需要 GPU？**

训练语言模型涉及大量矩阵运算，GPU 比 CPU 快 100 倍以上：
- CPU：每秒几十亿次运算
- GPU：每秒几万亿次运算

没有 GPU，训练 5 分钟的任务可能需要 8 小时。

**安装 uv 包管理器**

我们使用 `uv` 作为 Python 包管理器。它比 `pip` 快很多：
- `pip`：安装依赖需要 2-3 分钟
- `uv`：安装依赖只需要 10-20 秒

**macOS/Linux 安装**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

这个命令会：
1. 下载 uv 安装脚本
2. 安装 uv 到 `~/.cargo/bin/`
3. 自动添加到 PATH

**验证安装**

```bash
uv --version
```

如果看到版本号（比如 `uv 0.1.0`），说明安装成功。

**克隆项目**

```bash
git clone https://github.com/karpathy/autoresearch.git
cd autoresearch
```

这会下载项目代码到本地。

**项目结构**

```
autoresearch/
├── constants.py      # 固定常量
├── prepare.py        # 数据准备
├── train.py          # 训练脚本
├── kernels.py        # CUDA 内核（Flash Attention）
├── pyproject.toml    # 项目配置和依赖
└── README.md         # 项目说明
```

**准备数据**

运行数据准备脚本：

```bash
uv run prepare.py
```

**这个命令做了什么？**

1. `uv run`：uv 会自动创建虚拟环境，安装依赖，然后运行脚本
2. `prepare.py`：执行数据准备

**第一次运行会比较慢**

第一次运行时，uv 需要：
1. 创建虚拟环境（5 秒）
2. 安装依赖包（20 秒）
   - PyTorch
   - tiktoken
   - rustbpe
   - pyarrow
   - 等等
3. 下载数据（2-5 分钟，取决于网速）
4. 训练分词器（2 分钟）

总共约 5-10 分钟。

**输出示例**

```
Cache directory: /home/user/.cache/autoresearch

Data: downloading 8 shards (0 already exist)...
  Downloaded shard_00000.parquet
  Downloaded shard_00001.parquet
  ...
Data: 8/8 shards ready at /home/user/.cache/autoresearch/data

Tokenizer: training BPE tokenizer...
Tokenizer: trained in 123.4s, saved to /home/user/.cache/autoresearch/tokenizer/tokenizer.pkl
Tokenizer: building token_bytes lookup...
Tokenizer: saved token_bytes to /home/user/.cache/autoresearch/tokenizer/token_bytes.pt
Tokenizer: sanity check passed (vocab_size=8192)

Done! Ready to train.
```

**数据存储位置**

所有数据存储在 `~/.cache/autoresearch/`：

```
~/.cache/autoresearch/
├── data/
│   ├── shard_00000.parquet  (约 300MB)
│   ├── shard_00001.parquet
│   └── ...
└── tokenizer/
    ├── tokenizer.pkl         (分词器)
    └── token_bytes.pt        (字节查找表)
```

**只下载部分数据**

如果你想快速测试，可以只下载少量数据：

```bash
uv run prepare.py --num-shards 2
```

这只下载 2 个分片（约 600MB），几分钟就能完成。

注意：数据越少，训练效果越差，但可以用来测试代码是否正常运行。

### 6.2 运行训练

**开始训练**

准备好数据后，运行训练脚本：

```bash
uv run train.py
```

**训练会运行 5 分钟**

训练时间由 `constants.py` 中的 `TIME_BUDGET = 300` 控制（300 秒 = 5 分钟）。

**实时输出**

训练时，你会看到实时更新的进度：

```
step 00000 (0.0%) | loss: 8.234567 | lrm: 0.00 | dt: 1234ms | tok/sec: 425,984 | mfu: 12.3% | epoch: 1 | remaining: 300s
step 00001 (0.3%) | loss: 7.123456 | lrm: 0.10 | dt: 456ms | tok/sec: 1,148,416 | mfu: 33.2% | epoch: 1 | remaining: 299s
step 00002 (0.7%) | loss: 6.234567 | lrm: 0.20 | dt: 234ms | tok/sec: 2,234,567 | mfu: 45.3% | epoch: 1 | remaining: 298s
...
step 00300 (100.0%) | loss: 2.456789 | lrm: 0.00 | dt: 234ms | tok/sec: 2,234,567 | mfu: 45.3% | epoch: 3 | remaining: 0s
```

**各项指标详解**

**step 00123**
- 当前训练步数
- 每一步处理一个 batch（524,288 个 token）

**loss: 2.456789**
- 训练损失（交叉熵）
- 越低越好
- 通常从 8-10 开始，逐渐降到 2-3

**lrm: 1.00**
- 学习率倍数（Learning Rate Multiplier）
- 1.00 = 使用完整学习率
- 0.50 = 使用 50% 学习率
- 0.00 = 学习率降到 0（训练结束）

**dt: 234ms**
- 每步耗时（delta time）
- 包括前向传播、反向传播、参数更新
- 越短越好，说明代码效率高

**tok/sec: 2,234,567**
- 每秒处理的 token 数
- 衡量训练速度
- H100 GPU 通常能达到 200-300 万 token/秒

**mfu: 45.3%**
- 模型 FLOPs 利用率（Model FLOPs Utilization）
- 衡量 GPU 使用效率
- 理论峰值：H100 BF16 = 989.5 TFLOPS
- 45% 意味着实际达到 445 TFLOPS
- 越高越好，说明 GPU 没有闲置

**epoch: 1**
- 数据遍历轮数
- epoch 1 = 第一遍数据
- epoch 2 = 第二遍数据
- 如果训练时间够长，会多次遍历数据

**remaining: 164s**
- 剩余训练时间（秒）
- 倒计时到 0 时训练结束

**训练过程中的现象**

**前几步很慢**

```
step 00000 | dt: 1234ms | mfu: 12.3%
step 00001 | dt: 456ms  | mfu: 33.2%
step 00002 | dt: 234ms  | mfu: 45.3%
```

这是正常的！前几步慢是因为：
1. PyTorch 在编译模型（`torch.compile`）
2. CUDA 在预热 GPU
3. 数据加载器在填充缓冲区

从第 10 步开始，速度会稳定下来。

**损失逐渐下降**

```
step 00000 | loss: 8.234567
step 00050 | loss: 4.123456
step 00100 | loss: 3.234567
step 00200 | loss: 2.567890
step 00300 | loss: 2.456789
```

这说明模型在学习！损失下降意味着预测越来越准确。

**学习率先升后降**

```
step 00000 | lrm: 0.00  (预热开始)
step 00050 | lrm: 1.00  (稳定期)
step 00150 | lrm: 1.00  (稳定期)
step 00200 | lrm: 0.67  (降温开始)
step 00300 | lrm: 0.00  (降温结束)
```

这是学习率调度在工作。

**训练结束后的输出**

训练完成后，会输出最终评估结果：

```
---
val_bpb:          1.234567
training_seconds: 300.0
total_seconds:    315.2
peak_vram_mb:     45678.9
mfu_percent:      45.23
total_tokens_M:   157.3
num_steps:        300
num_params_M:     45.6
depth:            8
```

### 6.3 结果分析

**关键指标解读**

**val_bpb: 1.234567**
- 验证集上的 BPB（Bits Per Byte）
- **这是最重要的指标**，衡量模型质量
- 越低越好
- 典型值：1.0-2.0（1.0 接近理论最优）

**training_seconds: 300.0**
- 实际训练时间（秒）
- 应该接近 300 秒（5 分钟）
- 如果少于 300，说明提前结束了（可能出错）

**total_seconds: 315.2**
- 总运行时间（包括初始化、评估）
- 比训练时间多 15 秒左右是正常的

**peak_vram_mb: 45678.9**
- GPU 显存峰值使用量（MB）
- 如果接近 GPU 显存上限，可能需要减小 `DEVICE_BATCH_SIZE`
- H100（80GB）：可以用到 70-75GB
- A100（40GB）：可以用到 35-38GB

**mfu_percent: 45.23**
- 平均 GPU 利用率
- 40-50% 是很好的水平
- 低于 30% 说明有优化空间（可能是数据加载瓶颈）

**total_tokens_M: 157.3**
- 训练了多少百万 token
- 更多 token = 模型见过更多数据
- 典型值：100-200M（取决于模型大小）

**num_steps: 300**
- 训练步数
- 每步处理 524,288 个 token
- 总 token = num_steps × 524,288

**num_params_M: 45.6**
- 模型参数量（百万）
- 越大的模型通常效果越好，但训练越慢
- 典型值：30-100M（在 5 分钟约束下）

**depth: 8**
- 模型层数
- 这是你设置的 `DEPTH` 参数

**如何判断结果好坏？**

**优秀结果**
- val_bpb < 1.3
- mfu_percent > 40%
- 训练稳定，没有损失爆炸

**一般结果**
- val_bpb 在 1.3-1.5 之间
- mfu_percent 在 30-40%
- 训练基本稳定

**较差结果**
- val_bpb > 1.5
- mfu_percent < 30%
- 训练不稳定，损失震荡

**调整超参数**

想改进结果？可以调整这些超参数（`train.py:430-453`）：

**模型大小**

```python
DEPTH = 8               # 模型层数
ASPECT_RATIO = 64       # 模型维度 = DEPTH × ASPECT_RATIO
HEAD_DIM = 128          # 注意力头维度
```

**增加 DEPTH**
- `DEPTH = 12`：更深的模型，效果可能更好
- 缺点：训练更慢，可能训练不完

**调整 ASPECT_RATIO**
- `ASPECT_RATIO = 96`：更宽的模型
- 缺点：参数更多，显存占用更大

**学习率**

```python
EMBEDDING_LR = 0.6      # Embedding 学习率
UNEMBEDDING_LR = 0.004  # 输出层学习率
MATRIX_LR = 0.04        # 矩阵参数学习率
SCALAR_LR = 0.5         # 标量参数学习率
```

**如果损失震荡**
- 降低学习率：`MATRIX_LR = 0.02`
- 增加预热：`WARMUP_RATIO = 0.1`

**如果收敛太慢**
- 提高学习率：`MATRIX_LR = 0.06`
- 但要小心，太大可能导致不稳定

**批次大小**

```python
TOTAL_BATCH_SIZE = 2**19  # 约 524K token
DEVICE_BATCH_SIZE = 128   # 每次处理的 batch
```

**如果显存不够（OOM 错误）**
- 减小 `DEVICE_BATCH_SIZE = 64`
- 梯度累积步数会自动增加

**如果显存有余**
- 增大 `DEVICE_BATCH_SIZE = 256`
- 训练可能更快（减少梯度累积开销）

**窗口模式**

```python
WINDOW_PATTERN = "SSSL"  # S=短窗口(1024), L=长窗口(2048)
```

**全用长窗口**
- `WINDOW_PATTERN = "LLLL"`
- 效果可能更好，但计算更慢

**全用短窗口**
- `WINDOW_PATTERN = "SSSS"`
- 计算更快，但效果可能差一些

**实验技巧**

**1. 先用小模型测试**

```python
DEPTH = 4               # 小模型
DEVICE_BATCH_SIZE = 64  # 小 batch
```

快速验证代码能否正常运行，然后再用大模型。

**2. 记录实验结果**

创建一个表格记录每次实验：

```
| DEPTH | MATRIX_LR | val_bpb | mfu_percent | 备注 |
|-------|-----------|---------|-------------|------|
| 8     | 0.04      | 1.234   | 45.2%       | 基线 |
| 12    | 0.04      | 1.189   | 38.7%       | 更深 |
| 8     | 0.06      | 1.267   | 45.3%       | LR太大 |
```

这样可以系统地比较不同配置。

**3. 一次只改一个参数**

不要同时改多个参数，否则无法知道哪个改动有效。

**4. 关注 MFU**

如果 MFU 很低（< 30%），说明 GPU 没有充分利用，可能是：
- 数据加载太慢
- 模型太小，GPU 算得太快
- 批次太小，GPU 没有饱和

**常见问题**

**Q: 训练时出现 "CUDA out of memory" 错误**

A: 显存不够，减小 `DEVICE_BATCH_SIZE`：

```python
DEVICE_BATCH_SIZE = 64  # 或更小
```

**Q: 损失变成 NaN 或 Inf**

A: 训练不稳定，可能是学习率太大：

```python
MATRIX_LR = 0.02        # 降低学习率
WARMUP_RATIO = 0.1      # 增加预热
```

**Q: 训练很慢，MFU 很低**

A: 可能是数据加载瓶颈，检查：
- 数据是否在 SSD 上（不要用机械硬盘）
- 是否有足够的 CPU 核心

**Q: 想在 CPU 上运行（没有 GPU）**

A: 不推荐，会非常慢。如果一定要试：
- 修改 `train.py`，把 `device = "cuda"` 改成 `device = "cpu"`
- 减小模型：`DEPTH = 2`, `DEVICE_BATCH_SIZE = 4`
- 预计需要几小时而不是 5 分钟

---

## 总结

恭喜你读完整个教程！现在你应该理解了：

**数据流**
- 文本 → 分词（BPE）→ 打包（BOS 对齐）→ 模型

**模型结构**
- Token Embedding → N 层 Transformer Block → 输出层
- 每个 Block：注意力层 + MLP
- 关键技术：RoPE、滑动窗口、Value Embedding

**训练过程**
- 前向传播 → 计算损失 → 反向传播 → 优化器更新参数
- 梯度累积、学习率调度、混合优化器

**评估指标**
- BPB（Bits Per Byte）：词表无关的压缩率指标

**autoresearch 的美在于它的简洁**

所有核心逻辑都在三个文件里：
- `constants.py`：规则
- `prepare.py`：数据
- `train.py`：模型和训练

没有隐藏的魔法，没有复杂的抽象。当你想尝试新想法时，直接改代码就行。

**下一步建议**

1. **动手实践**
   - 运行一次完整的训练
   - 尝试修改超参数，观察效果
   - 记录实验结果

2. **深入阅读代码**
   - 逐行阅读 `train.py`，理解每一行的作用
   - 尝试添加注释，用自己的话解释代码
   - 画出数据流图和模型结构图

3. **实现自己的改进**
   - 尝试不同的注意力机制
   - 实验不同的激活函数
   - 设计新的学习率调度策略

4. **分享你的发现**
   - 在 GitHub 上分享你的实验结果
   - 写博客记录你的学习过程
   - 和社区讨论你的想法

**学习资源**

- **原项目**：https://github.com/karpathy/autoresearch
- **Andrej Karpathy 的视频**：YouTube 搜索 "Karpathy GPT"
- **Transformer 论文**：Attention Is All You Need
- **GPT 论文**：Language Models are Unsupervised Multitask Learners

祝你训练愉快！🚀

记住：最好的学习方式是动手实践。不要只是读代码，要运行它，修改它，打破它，然后修复它。这样你才能真正理解它是如何工作的。

---

**第六章小结**

这一章我们学习了如何实际运行和优化实验：准备环境（GPU、uv、数据下载）、理解训练输出的各项指标（loss、mfu、tok/sec 等）、分析结果好坏（val_bpb 是关键）、调整超参数（模型大小、学习率、批次大小、窗口模式）、掌握实验技巧（先小模型测试、记录结果、一次改一个参数、关注 MFU）。

---

**全教程总结**

恭喜完成整个教程！你现在已经掌握了从零训练语言模型的完整流程，包括 27 个核心知识点。记住 autoresearch 的核心价值：简洁、透明、可实验。所有逻辑都在眼前，没有隐藏的魔法。现在，开始你自己的实验之旅吧！🚀
