# 在不同长度的上下文之间做扩散

[项目首页](../../README.md) 提出过一个问题，保留 CGL 能不能把 WikiText-103 上的困惑度降到 100 以下？在这个**混合模型**里可以。用 GPT-2 分词，三个种子的平均验证集困惑度是 **49.22**，测试集是 **44.83**。不过，光用固定的计数模型也能到 79.57 和 75.42。把非线性反应项去掉几乎不影响结果。

这个实验把 [HormonicBlock 的反应、扩散、再反应步骤](../../src/v1/hormonic_v6_fix/models/hormonicformer_v3.py#L384-L428)移到了一个新位置。模型在每个预测时刻决定，该给不同长度的历史各分配多少概率。它重新设计了输入和预测头，没有重新训练原 12 层模型，也没有复用外部预训练权重。原项目报告的约 805 和这里的数字不能当作同条件对照。

## 对照结果

困惑度越小越好。滑窗最多使用 1,024 个已见词元。分块版本每预测 1,024 步清空局部历史，仅保留上一块的末词作为下一块的输入。两种设置覆盖完全相同的目标，验证集 247,288 个，测试集 283,286 个。

| 模型 | 滑窗验证 | 滑窗测试 | 分块验证 | 分块测试 |
|:--|--:|--:|--:|--:|
| 固定插值，参考 Kneser–Ney | 79.57 | 75.42 | 79.78 | 75.59 |
| 固定插值 + 12% 近期词频 | 67.64 | 62.92 | 69.03 | 64.24 |
| 学习分配，去掉局部记忆 | 70.38 | 66.64 | 70.55 | 66.80 |
| 学习分配，各长度独立 | 49.43 | 45.04 | 53.13 | 48.40 |
| 学习分配，仅扩散 | 49.21 | 44.84 | 52.86 | 48.16 |
| 学习分配，反应与扩散 | **49.22** | **44.83** | **52.89** | **48.17** |

后四行均为三次独立初始化的困惑度算术平均值。每个种子各跑四轮，取末轮，无集成。完整模型滑窗验证集的样本标准差为 0.096，测试集为 0.070。各次的概率损失总和、样本数和复算误差见 [result.json](result.json)。

**把原因拆开看**。在滑窗测试集上，去掉临近文本的两种概率分布和相应统计量再训练，困惑度从 44.83 升到 66.64。保留局部记忆，仅使用扩散得到 44.84，验证集上甚至略低于完整模型。这次实验没有证明非线性反应有稳定收益，也无法判断原实验的硬件或批量大小是否限制了表现。

## 预测一个词时发生了什么

给定一个前缀，取它的最后 0 到 7 个词元，组成八种历史。例如对 `the city of`，可以分别查询空历史、` of`、` city of` 和更长的已见后缀。实际边界由分词器决定。

1. 先从冻结的训练索引中找出每种历史后面的词，以及每个候选前面有多少种不同的左邻。统计原始计数与不同左邻数，各自保留原分布和折扣后重新归一化的分布，合计四种。折扣在计数为 1、2、至少 3 时采用 0.70、1.00、1.25。计数为 0 时始终为 0。
2. 另从当前前缀的最近 1,024 个词元里找相同历史的后继，一种等权，一种每隔 64 步权重减半。前缀内一次匹配只能使用已经出现的后继。空分布不参与分配。
3. 每个长度提供 18 个统计量，例如分支数、最高频率、熵和最近一次匹配的距离。将它们和长度的独热编码映射到 12 个复通道。模型看不到目标词，也看不到候选在目标词上的概率。
4. 设 `s = |z|²`。一次半反应为 `z ← z × (1 + 0.2s × (1.3 − s + 0.7i))`。两次半反应中间，沿八个长度做一次系数为 0.17 的相邻扩散，边界处不向外流出。扩散不跨时间，也不混合批内样本。
5. 用实部、虚部和模方为每种分布计算一个对数权重修正。固定先验由插值计数、近期词频和所有可用分布的等权混合组成。全局 softmax 后加权求和，最后混入百万分之一的全词表均匀概率。

训练时只取各分布的目标列计算损失。`predict.cpp` 接受的输入只有前缀，会生成全部 50,257 列。`next_token.py --check` 会检查每个非空分布的概率和，并和快速路径逐列核对已知目标。

## 数据和隔离

- [WikiText-103 raw v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1) 的三个官方划分分别按行原样拼接，保留原有空白，行间不额外加字。使用 [GPT-2 词表](https://huggingface.co/openai-community/gpt2/blob/607a30d783dfa663caf39e06633721c8d4cfcd7e/tokenizer.json)，不添加起止符。可用 tiktoken 和 tokenizers 交叉检查全部词元，另检查分块接缝和字节还原。
- 训练集共 117,920,140 个词元。前 116,674,954 个建立只读后缀索引，接下来 1,048,577 个拟合网络，最后 196,609 个用于内部检查。三段互不相交，各自重新开始。索引符号为 16 位，后缀位置为 32 位，索引和对应训练词元合计约 668 MiB。**870 个可训练标量不代表整个模型的存储量。**
- 官方验证和测试不进入训练索引或参数更新。每个划分只有第一个词元用作起点，短尾保留。困惑度按 `exp(−sum(log p)/N)` 计算，每个词元权重相同。使用 GPT-2 子词，不能直接和按单词计算的榜单比较。
- 三个种子 173、509、911，CPU 单线程，PyTorch，AdamW，批量 2,048。所有消融实验都从相同的种子重新训练。同一设备的结果也可能受依赖版本影响。

## 复现

这里有独立的 C++17 和 Python 3.12 入口，不改原有训练命令。在 Apple M2 Pro 上做了验证。需要小端平台、C++17 编译器和 Bash，建议为数据和计算结果预留 4 GiB，Python 依赖另计。新建工作目录放在仓库之外。

```bash
cd experiments/order_field
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
work=$(mktemp -d)
bash reproduce.sh "$work" --download
python next_token.py "$work/corpus" "$work/runs/cgl-173" \
  --bin "$work/bin/predict" --prompt "The capital of France is"
```

上面的提示词特意选了一个失败例子。种子 173 给出的首选是 ` the`（4.80%），` Paris` 没有进入前十。换成下面这段重复的合成文本，首选变成 ` violet`（53.60%）。这能帮助理解为什么记住局部重复有利于降低平均困惑度，也说明困惑度低并不能保证事实问答准确。

```text
During the first round, Mira chose amber and Jules chose violet. During the second round, Mira chose amber and Jules chose violet. During the third round, Mira chose amber and Jules chose
```

`--download` 只下载 [assets.json](assets.json) 中列出的四个公开语料文件和一个分词器文件，合计约 317 MB，逐份校验 SHA-256。离线时把同名文件放到 `$work/corpus/` 并省略该选项。程序会要求新的结果目录，避免覆盖上一次训练。`$work/result.json` 可与上表对照。

只做小样本自检时无需网络、语料或 GPU，Python 依赖只需 NumPy。

```bash
scratch=$(mktemp -d)
c++ -O3 -std=c++17 build.cpp -o "$scratch/build"
c++ -O3 -std=c++17 extract.cpp -o "$scratch/extract"
python check.py "$scratch"
```

慢速 Python 计数器核对 1,128 组历史统计和 118 个非空概率分布，也测试目标替换、未来词元替换、分块边界、越界词元和损坏索引。`evaluate.py` 另外以复数双精度计算和反向递推重新核对每组评测的 49,152 个预测。

## 参考与归属

- Merity 等，[Pointer Sentinel Mixture Models](https://arxiv.org/abs/1609.07843)。WikiText 源自 Wikipedia，采用 [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/)。这里没有附带原文、词元、后缀索引或权重文件。
- Heafield 等，[Scalable Modified Kneser-Ney Language Model Estimation](https://aclanthology.org/P13-2121/)。这里自定了折扣常数，不能视作严格复刻其估计器。
- Neubig 与 Dyer，[Generalizing and Hybridizing Count-based and Neural Language Models](https://arxiv.org/abs/1606.00499)。本实验关注可学习的概率混合，以及在历史长度方向传播信息的效果。
- 账号持有人授权 OpenAI Codex 实现、训练和核验本实验。所有结果均来自公开语料的本地计算。
