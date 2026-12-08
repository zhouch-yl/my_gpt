# mini GPT (CS336 style)

从零手写一个迷你 GPT 语言模型，逐层实现，不调高层库。CS336 课程风格教学项目。

> 仓库：https://github.com/zhouch-yl/my_gpt · 最佳模型 PPL **39.27**（**4.21M 参数**）· MIT License

## 项目亮点
- 完整走通一条语言模型链路：**手写 BPE → 手写 Transformer → 训练 → 调参（手动 + Optuna 贝叶斯）→ 生成**
- 训练出一个 **420 万参数**的迷你 GPT，验证集 PPL 从 354 一路降到 **39.27**（降低 88%）
- 生成质量从「死循环乱码」提升到「通顺英文句子」

## 效果展示

**训练曲线**（loss 与 PPL 随训练步数下降）：

![训练曲线](runs/exp7/loss_ppl_curve.png)

**生成样例**（模型 `runs/exp9/best.pt`，贪心采样，prompt = `The`）：

> Theatre 's family in 2013 . Although the same time , the Sun 's name was a top five fourth film director School in September 1943 . In 1941 , Wheeler was invited to the Second Press ' Review of Books ...

（更多 prompt × 贪心/top-p 对照见 [samples/exp9.txt](samples/exp9.txt)）

## 设计选型
- 模型：标准 GPT Decoder（因果多头自注意力 + GELU MLP + Pre-LN + 残差）
- 分词：手写 BPE（Byte-Pair Encoding，词表由训练出的 merges 决定）
- 位置编码：RoPE（旋转位置编码，不用可学习位置嵌入）
- 输出层：共享头 weight tying（lm_head 复用 token embedding 权重）
- 优化器：AdamW + cosine decay + warmup
- 正则：weight decay + dropout + 早停
- 评估：PPL（困惑度）；生成：自回归（贪心 / temperature / top-k / top-p）

## 环境
- WSL2 Ubuntu + conda `cs336`（Python 3.10）
- PyTorch 2.5.1+cu121，GPU RTX 4050 (6GB)
- 依赖见 requirements.txt

## 一键复现

```bash
# 1. 建环境
conda create -n cs336 python=3.10 -y
conda activate cs336
pip install -r requirements.txt

# 2. 训练（复用 config.py 默认最佳配置）
python train.py

# 3. 评估验证集 PPL
python eval.py

# 4. 生成文本（加载 runs/exp9/best.pt）
python generate.py
```

训练产物（checkpoint / log.json / loss 曲线）会自动写到 `runs/exp9/`。

## 实验结果

| 实验 | 改动 | best PPL |
|---|---|---|
| 1 | 基线（无 dropout） | 354（过拟合回升） |
| 2 | + dropout=0.1 | 327 |
| 3 | + 数据 ×10 | 241 |
| 4 | + 模型加大 | 162 |
| 5 | + 步数 ×2.5 | 91 |
| 6 | + 数据 ×4（200万字符） | 81 |
| 7 | Optuna 调参（大模型+高lr+强wd） | **39.27** |
| 8 | Optuna 激进超参（过拟合） | 44.43 |
| 9 | 清理 @-@ 语料 | 39.95 |

完整调参轨迹、超参、生成质量诊断见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 项目结构
```
my_gpt/
├── config.py          # 超参（ModelConfig / TrainConfig dataclass）
├── tokenizer.py       # 手写 BPE 分词器
├── data.py            # 语料加载 + 编码 + get_batch
├── model.py           # Transformer decoder（RoPE + 共享头）
├── train.py           # 训练循环（AdamW + cosine warmup + 验证 + 早停）
├── eval.py            # 验证集 PPL 评估
├── generate.py        # 自回归采样生成（贪心 / top-k / top-p）
├── optuna_search.py   # Optuna 贝叶斯调参（TPE）
├── plot_curves.py     # 从 log.json 画 loss/PPL 折线图
├── utils.py           # seed / checkpoint / 日志
├── data/
│   ├── raw/           # 原始语料（WikiText-2）
│   └── processed/     # train.bin / val.bin
├── runs/<exp>/        # 各实验 checkpoint + 日志 + 曲线
├── samples/           # 生成样本留存（证据）
├── notebooks/         # 探索记录：01_tokenizer_demo（BPE 教学 demo）
├── EXPERIMENTS.md     # 完整实验记录
├── LICENSE
├── README.md
└── requirements.txt
```

## 路线
0 环境/骨架 → 1 数据 + 手写 BPE → 2 模型 → 3 训练 + 优化 → 4 评估/生成

## 关键配置（可复现，当前最佳 = 实验7/9）
- seed = 42（固定随机种子，保证可复现）
- vocab_size = 1000（手写 BPE 词表）
- 数据：wikitext-2 train 前 200 万字符（约 77 万 token），" @-@ " 清理为 "-"
- 模型：n_embd=256, n_head=8, n_layer=5, block_size=64, dropout=0.01（约 4.21M 参数）
- 训练：batch_size=16, max_iters=5000, lr=7.5e-4, min_lr=7.5e-5, warmup=300, cosine decay
- 正则：AdamW weight_decay=0.2 + dropout=0.01 + 早停(patience=3) + 梯度裁剪1.0
- 优化：bf16 混合精度 + torch.compile
- checkpoint: runs/exp9/best.pt（最优）/ ckpt.pt
- 生成样本: samples/exp9.txt（贪心 + top-p，可核对）
