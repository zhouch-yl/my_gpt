# mini GPT (CS336 style)

From-scratch mini GPT, every layer handwritten. 不调高层库，逐层手写。

## 设计选型
- 模型：标准 GPT Decoder（因果多头自注意力 + GELU MLP + Pre-LN + 残差）
- 分词：手写 BPE（Byte-Pair Encoding，词表由训练出的 merges 决定）
- 位置编码：RoPE（旋转位置编码，不用可学习位置嵌入）
- 输出层：共享头 weight tying（lm_head 复用 token embedding 权重）
- 优化器：AdamW + cosine decay + warmup
- 正则：weight decay + dropout
- 评估：PPL（困惑度）；生成：自回归 argmax 贪心（可扩展 top-k）

## 环境
- WSL2 Ubuntu + conda cs336（Python 3.10）
- PyTorch 2.5.1+cu121，GPU RTX 4050 (6GB)
- 依赖见 requirements.txt

## 项目结构
```
my_gpt/
├── config.py          # 超参（ModelConfig / TrainConfig dataclass）
├── tokenizer.py       # 手写 BPE 分词器
├── data.py            # 语料加载 + 编码 + get_batch
├── model.py           # Transformer decoder（RoPE + 共享头）
├── train.py           # 训练循环（AdamW + cosine warmup + 验证）
├── eval.py            # 验证集 PPL + 抽样生成
├── generate.py        # 自回归采样生成
├── eval.py            # 验证集 PPL 评估
├── optuna_search.py   # Optuna 贝叶斯调参（TPE）
├── plot_curves.py     # 从 log.json 画 loss/PPL 折线图
├── utils.py           # seed / checkpoint / 日志
├── data/
│   ├── raw/           # 原始语料
│   └── processed/     # train.bin / val.bin
├── runs/<exp>/        # 实验 checkpoint + 日志
├── samples/           # 生成样本留存（证据）
├── notebooks/         # 按阶段：01_tokenizer_demo / 02_forward_debug ...
├── README.md
└── requirements.txt
```

## 路线
0 环境/骨架 → 1 数据 + 手写 BPE → 2 模型 → 3 训练 + 优化 → 4 评估/生成

## 关键配置（可复现，当前最佳 = 实验7/9）
- seed = 42（固定随机种子，保证可复现）
- vocab_size = 1000（手写 BPE 词表）
- 数据：wikitext-2 train 前 200 万字符（约 77 万 token），" @-@ " 清理为 "-"
- 模型：n_embd=256, n_head=8, n_layer=5, block_size=64, dropout=0.01
- 训练：batch_size=16, max_iters=5000, lr=7.5e-4, min_lr=7.5e-5, warmup=300, cosine decay
- 正则：AdamW weight_decay=0.2 + dropout=0.01 + 早停(patience=3) + 梯度裁剪1.0
- 优化：bf16 混合精度 + torch.compile
- checkpoint: runs/exp9/best.pt（最优）/ ckpt.pt
- 生成样本: samples/exp9.txt（贪心 + top-p，可核对）
