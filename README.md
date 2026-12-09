# mini GPT (CS336 style)

从零手写一个迷你 GPT 语言模型，逐层实现，不调高层库。CS336 课程风格教学项目。

> 仓库：https://github.com/zhouch-yl/my_gpt · **4.21M 参数** · 验证集 PPL **35.5**（447k token，95%CI 35.1–35.9）· 测试集 PPL **37.2**（504k token，95%CI 36.8–37.6）· MIT License

## 项目亮点
- 完整走通一条语言模型链路：**手写 BPE → 手写 Transformer → 训练 → 调参（手动 + Optuna 贝叶斯）→ 生成**
- 420 万参数的迷你 GPT：验证集 PPL 从 unigram 水平（443）降到 **35.5**，比 bigram 基线（103.8）低 **66%**
- 生成质量：**局部通顺的英文句子**，但主题会漂移、长序列贪心解码仍会复读（见 [results/generation_samples.txt](results/generation_samples.txt)，不夸大）

## 评测口径（看数字前先看这里）

PPL 只有在「同一验证集、同一切分、同一 tokenizer」下才可比。本项目 v2 口径：

| 项 | v1（早期实验记录） | **v2（现在默认）** |
|---|---|---|
| 验证集 | `wikitext-2.validation.txt` 前 5000 字符 = **1,899 token**（一篇文章开头） | **整个文件 = 447,296 token** |
| 测试集 | 从未使用 | **504,320 token** |
| 评估窗口 | 随机采样 50×16 个，有重叠 | **固定、不重叠**，覆盖整个 split |
| 结果稳定性 | 同一 checkpoint 换种子 PPL 在 **39.2 ~ 42.3** 之间跳（sd≈1.05） | 无随机性，重跑**逐位一致** |
| 误差 | 只报一个数 | PPL + 95% bootstrap 置信区间 |

**结论**：v1 里 39.27（实验 7）和 39.95（实验 9）只差 0.65 个标准差，等于噪声；换成 v2 全量口径后，
**实验 9（清理 `@-@`）是 35.47，明显优于实验 7 的 38.15**，两者置信区间不重叠。
完整对照见 [EXPERIMENTS.md](EXPERIMENTS.md)，原始数据在 [results/eval_v2.json](results/eval_v2.json)。

复现：

```bash
python -m src.eval --ckpt runs/exp9/best.pt --split val     # 447k token
python -m src.eval --ckpt runs/exp9/best.pt --split test    # 504k token
```

## 效果展示

**训练曲线**（loss 随训练步数下降）：

![训练曲线](results/loss_curve.png)

**各实验 PPL 对比**（v2 口径，误差棒 = 95% CI；虚线 = bigram 基线）：

![PPL 对比](results/ppl_comparison.png)

**生成样例**（`runs/exp9/best.pt`，贪心，prompt = `The`）：

> Theatre 's family in 2013 . Although the same time , the Sun 's name was a top five fourth film director School in September 1943 . In 1941 , Wheeler was invited to the Second Press ' Review of Books ...

局部通顺、但会跑题；更多 prompt × 贪心/top-p 对照见 [results/generation_samples.txt](results/generation_samples.txt)。

## 设计选型
- 模型：标准 GPT Decoder（因果多头自注意力 + GELU MLP + Pre-LN + 残差）
- 分词：手写 BPE（Byte-Pair Encoding，词表由训练出的 merges 决定，1000 vocab / 744 merges）
- 位置编码：RoPE（旋转位置编码，不用可学习位置嵌入）
- 输出层：共享头 weight tying（lm_head 复用 token embedding 权重）
- 优化器：AdamW + cosine decay + warmup
- 正则：weight decay + dropout + 早停
- 评估：PPL（完整 val/test + 置信区间）；生成：自回归（贪心 / temperature / top-k / top-p）

## 环境
- WSL2 Ubuntu + conda `cs336`（Python 3.10）
- PyTorch 2.5.1+cu121，GPU RTX 4050 (6GB)
- 依赖见 requirements.txt 或 pyproject.toml

## 一键复现

```bash
# 1. 建环境
conda create -n cs336 python=3.10 -y
conda activate cs336
pip install -r requirements.txt        # torch 的 CUDA 轮子按官方索引装，见 requirements 注释

# 2. 准备数据（仓库已带 data/processed；需要重新生成时）
bash scripts/fetch_wikitext2.sh        # data/raw 不进仓库，先下载
python -m scripts.prepare              # 生成 train/val/test.bin（val/test 用全量）

# 3. 训练（超参在 configs/default.yaml；产物不会覆盖已有 runs/<exp>/）
python -m src.train

# 4. 评估（默认读 best.pt，不是 ckpt.pt）
python -m src.eval --split val
python -m src.eval --split test

# 5. 生成（v2 起支持固定种子，top-p 也可复现）
python -m src.generate --prompt "The" --greedy
python -m src.generate --prompt "The" --top-p 0.9 --temperature 0.8 --seed 42

# 6. 自检
pytest
```

调超参只改 `configs/default.yaml`。训练产物（`best.pt` / `ckpt.pt` / `log.json` / 曲线）写到 `runs/<exp>/`，
若目录已存在会自动加时间戳，不覆盖旧实验。

## 实验结果

| 实验 | 改动 | v1 val PPL | **v2 val PPL** | 95% CI |
|---|---|---|---|---|
| 1 | 基线（无 dropout） | 354（无 artifact） | — | — |
| 2 | + dropout=0.1 | 327 | 290.83 | 289.2 ~ 292.5 |
| 3 | + 数据 ×10 | 241 | 241.21 | 240.2 ~ 242.3 |
| 4 | + 模型加大 | 162 | 156.05 | 155.2 ~ 156.9 |
| 5 | + 步数 ×2.5 | 91 | 81.84 | 81.1 ~ 82.6 |
| 6 | + 数据 ×4（200万字符） | 81 | 74.72 | 74.1 ~ 75.4 |
| 7 | Optuna 调参（大模型+高lr+强wd） | 39.27 | 38.15 | 37.7 ~ 38.6 |
| 8 | Optuna 激进超参（过拟合） | 44.43 | 42.15 | 41.7 ~ 42.7 |
| 9 | 清理 @-@ 语料 | 39.95 | **35.47** | 35.1 ~ 35.9 |

- 测试集（未参与选模型）：实验 7 = 39.95，实验 8 = 44.50，实验 9 = **37.23**
- 基线：unigram 443.4 / bigram 103.8（同一验证集）
- 完整调参轨迹与踩坑见 [EXPERIMENTS.md](EXPERIMENTS.md)、[experiments/problems.md](experiments/problems.md)

## 项目结构
```
my_gpt/
├── src/                    # 核心代码
│   ├── model.py            #   Transformer decoder（RoPE + 共享头）
│   ├── tokenizer.py        #   手写 BPE 分词器
│   ├── data.py             #   数据加载 + 编码 + 随机 batch + 固定评估窗口
│   ├── train.py            #   训练循环（AdamW + cosine + 早停 + 元数据日志）
│   ├── eval.py             #   PPL 评估（全量 + bootstrap 置信区间 + CLI）
│   ├── generate.py         #   自回归生成（贪心 / top-k / top-p，可固定种子）
│   ├── config.py           #   从 YAML 读超参并转 dataclass
│   ├── utils.py            #   set_seed / count_params / load_trained
│   └── compat.py           #   旧 checkpoint 路径兼容
├── configs/default.yaml    # 模型和训练超参（唯一数据源）
├── scripts/
│   ├── optuna_search.py    #   Optuna 贝叶斯调参（token 预算对齐 + 可复现）
│   ├── prepare.py          #   重新生成 train/val/test.bin
│   ├── plot_curves.py      #   画单实验 loss/PPL 曲线
│   ├── plot_comparison.py  #   画实验对比图（读 results/eval_v2.json）
│   ├── cleanup_repo.sh     #   仓库瘦身（190MB → ~20MB）
│   └── fetch_wikitext2.sh  #   下载原始语料
├── tests/test_pipeline.py  # 11 个快速自检（BPE / batch / 窗口 / 前向 / 采样 / 评估契约）
├── notebooks/              # 学习与演示
├── experiments/problems.md # 踩坑记录
├── results/                # 实验结果
│   ├── eval_v2.json        #   v2 口径的全部 PPL + 置信区间
│   ├── ppl_comparison.png  #   各实验对比图（带误差棒）
│   ├── loss_curve.png
│   └── generation_samples.txt
├── data/                   # processed/ 编码后的 bin（raw/ 不进仓库）
├── runs/<exp>/             # 各实验 checkpoint + 日志（仓库只保留 exp9/best.pt）
├── tokenizer/              # BPE 词表目录（vocab.json + merges.txt + config.json）
├── README.md / EXPERIMENTS.md / CHANGES.md / LICENSE
└── pyproject.toml / requirements.txt
```

## 关键配置（当前最佳 = 实验 9）
- seed = 42
- vocab_size = 1000（手写 BPE，744 merges，约 2.6 字符/token）
- 数据：wikitext-2 train 前 200 万字符（约 77 万 token），` @-@ ` 清理为 `-`
- 模型：n_embd=256, n_head=8, n_layer=5, block_size=64, dropout=0.01（**4.21M 参数**）
- 训练：batch_size=16, max_iters=5000, lr=7.5e-4, min_lr=7.5e-5, warmup=300，cosine decay
- 正则：AdamW weight_decay=0.2 + dropout=0.01 + 早停(patience=3) + 梯度裁剪 1.0
- 优化：bf16 混合精度 + torch.compile（仅 CUDA）
- checkpoint：`runs/exp9/best.pt`（验证集最优）/ `runs/exp9/ckpt.pt`（训练结束）
- token 预算：5000 × 16 × 64 ≈ **512 万 token**，约 6.6 个 epoch
- 所有超参集中在 `configs/default.yaml`，改一处全项目生效

## 已知局限 / 下一步

1. **预算偏小**：4.2M 参数只看了 512 万 token（Chinchilla 口径约需 20× 参数）。加大数据/步数仍是最高性价比的改进。
2. **上下文太短**：`block_size=64` 是「句子断续、主题漂移」的结构性原因，4.2M 参数跑到 256/512 完全放得下。
3. **词表太小**：1000 vocab（2.6 字符/token）。BPE 词表扩大到 4k~8k 会明显改善生成。
4. **分词器没有预切分**：`BPETokenizer.encode` 不做 regex 预切分，merge 会跨词边界（会出现 `Theatre` 这类 token），与 GPT-2/minbpe 的做法不同，值得改成先按正则切词。
5. **没有 KV cache**：`generate()` 每个 token 重算整段前缀，长文本会慢。
6. **实验不是严格消融**：实验 1~9 每步同时改多个变量，尤其是实验 7（模型宽度/层数/lr/wd/数据一起换），
   因果归因要谨慎。
7. **仓库体积**：`scripts/cleanup_repo.sh` 可以把它从 190MB 压到 ~20MB（只保留 exp9/best.pt）；
   历史里的大文件还在 `.git` 里，要彻底瘦身得用 `git filter-repo`（破坏性，脚本没做）。
