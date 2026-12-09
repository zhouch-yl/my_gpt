# mini GPT (CS336 style)

从零手写一个迷你 GPT 语言模型，逐层实现，不调高层库。CS336 课程风格教学项目。

> 仓库：https://github.com/zhouch-yl/my_gpt · 最佳模型 PPL **39.27**（**4.21M 参数**）· MIT License

## 项目亮点
- 完整走通一条语言模型链路：**手写 BPE → 手写 Transformer → 训练 → 调参（手动 + Optuna 贝叶斯）→ 生成**
- 训练出一个 **420 万参数**的迷你 GPT，验证集 PPL 从 354 一路降到 **39.27**（降低 88%）
- 生成质量从「死循环乱码」提升到「通顺英文句子」

## 效果展示

**训练曲线**（loss 与 PPL 随训练步数下降）：

![训练曲线](results/loss_curve.png)

**9 个实验的 PPL 对比**：

![PPL 对比](results/ppl_comparison.png)

**生成样例**（模型 `runs/exp9/best.pt`，贪心采样，prompt = `The`）：

> Theatre 's family in 2013 . Although the same time , the Sun 's name was a top five fourth film director School in September 1943 . In 1941 , Wheeler was invited to the Second Press ' Review of Books ...

（更多 prompt × 贪心/top-p 对照见 [results/generation_samples.txt](results/generation_samples.txt)）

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
- 依赖见 requirements.txt 或 pyproject.toml

## 一键复现

```bash
# 1. 建环境
conda create -n cs336 python=3.10 -y
conda activate cs336
pip install -r requirements.txt

# 2. 训练（超参在 configs/default.yaml）
python -m src.train

# 3. 评估验证集 PPL
python -m src.eval

# 4. 生成文本（加载 runs/exp9/best.pt）
python -m src.generate
```

调超参只改 `configs/default.yaml`。训练产物（checkpoint / log.json / 曲线）会写到 `runs/<exp>/`。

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

完整调参轨迹见 [EXPERIMENTS.md](EXPERIMENTS.md)，踩坑记录见 [experiments/problems.md](experiments/problems.md)。

## 项目结构
```
my_gpt/
├── src/                    # 核心代码
│   ├── model.py            #   Transformer decoder（RoPE + 共享头）
│   ├── tokenizer.py        #   手写 BPE 分词器
│   ├── data.py             #   数据加载 + 编码 + get_batch
│   ├── train.py            #   训练循环（AdamW + cosine + 早停）
│   ├── eval.py             #   验证集 PPL 评估
│   ├── generate.py         #   自回归生成（贪心 / top-k / top-p）
│   ├── config.py           #   从 YAML 读超参并转 dataclass
│   ├── utils.py            #   通用工具函数
│   └── compat.py           #   旧 checkpoint 路径兼容
├── configs/
│   └── default.yaml        # 模型和训练超参（唯一数据源）
├── scripts/                # 辅助脚本
│   ├── optuna_search.py    #   Optuna 贝叶斯调参
│   ├── plot_curves.py      #   画 loss/PPL 曲线
│   ├── plot_comparison.py  #   画实验 PPL 对比图
│   └── prepare.py          #   重新生成 train.bin/val.bin
├── notebooks/              # 学习与演示
│   └── 01_tokenizer_demo.ipynb
├── experiments/            # 实验记录
│   └── problems.md         #   踩坑记录
├── results/                # 实验结果
│   ├── loss_curve.png      #   训练曲线
│   ├── ppl_comparison.png  #   9 实验 PPL 对比
│   └── generation_samples.txt
├── data/                   # 语料（raw 原始 / processed 编码后）
├── runs/<exp>/             # 各实验 checkpoint + 日志
├── tokenizer/             # BPE 词表目录（vocab.json + merges.txt）
├── README.md               # 项目说明
├── EXPERIMENTS.md          # 实验总记录
├── pyproject.toml          # 项目配置
├── requirements.txt        # 依赖
├── LICENSE
└── .gitignore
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
- 所有超参集中在 `configs/default.yaml`，改一处全项目生效
