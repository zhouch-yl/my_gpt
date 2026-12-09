# 踩坑记录（problems）

按时间顺序记录本项目遇到的典型问题与解法，供复现时避坑。完整实验数据见根目录 [EXPERIMENTS.md](../EXPERIMENTS.md)。

## 数据与分词

### 1. BookCorpusOpen 下载脚本失效
- 现象：`datasets` 报 `Dataset scripts are no longer supported`，老脚本不兼容新版。
- 解法：换用 WikiText-2，直接从镜像下载 4 个 txt。

### 2. `bytes must be in range(0,256)`
- 现象：BPE 合并后 token id ≥ 256，不能再用 `bytes(pair)` 解码。
- 解法：维护 `vocab` 表（id → token 字符串），解码一律查表。

### 3. 全量语料 encode 太慢
- 现象：1100 万字符纯 Python BPE 预估 1 小时以上。
- 解法：训练只用前 200 万字符（约 77 万 token）；encode 优化为"每轮合并所有当前最小 rank 的 pair"。

### 4. @-@ 是 WikiText 连字符标记
- 现象：生成时乱吐 `@-@`，贪心还会卡进死循环。
- 解法：data.py 读语料时 `text.replace(" @-@ ", "-")`（实验 9）。注意 raw 里 16906 处全是带空格形式，替换后 train.bin 中该 token 频次为 0。

## 模型与训练

### 5. mask 出现 NaN
- 现象：`torch.triu(torch.ones(...)) * (-inf)` 中 `0 * -inf = nan`，注意力全废。
- 解法：改用 `torch.triu(torch.full((T,T), float("-inf")), diagonal=1)`。

### 6. 初始 loss 高达 30
- 现象：embedding 初始化 `std=1`，logits 爆炸。
- 解法：`nn.init.normal_(token_embedding.weight, std=0.02)`，初始 loss ≈ ln(1000) ≈ 6.9。

### 7. 共享头后 forward 覆盖 logits
- 现象：debug 时 `logits shape [32, 1000]` 对不上。
- 解法：weight tying 后不要在 forward 里覆盖 logits；用 `logits.view(B*T, -1)` 算 cross_entropy。

### 8. `torch.compile` 导致 checkpoint key 带 `_orig_mod.` 前缀
- 现象：加载时 key 不匹配。
- 解法：保存用 `getattr(model, "_orig_mod", model).state_dict()`；加载时 `k.replace("_orig_mod.", "")`。

### 9. Optuna 快速评估高估激进超参（实验 8）
- 现象：1500 步快速评估看好 n_embd=320/lr=1.3e-3，完整训练到 2500 步后 val 回升，过拟合（PPL 44.43，不如实验 7 的 39.27）。
- 解法：快速评估必须配合更长步数验证；搜索时加大评估步数。

## 重构与工程

### 10. 模块移入 src/ 后旧 checkpoint 加载失败
- 现象：`ModuleNotFoundError: No module named 'config'` —— 旧 checkpoint 里 dataclass 的 `__module__` 记录的是旧路径。
- 解法：`src/compat.py` 用 `sys.modules.setdefault("config", src.config)` 把旧名字映射到新包；加载前 `import src.compat`。

### 11. 脚本运行方式
- 模块移入 `src/` 后，运行入口改为 `python -m src.train`（不是 `python src/train.py`），这样 `src` 作为包，`from src.xxx import` 才能解析。
