# 本次修改说明（v2）

改动针对上一轮评测里最影响「可信度」和「可复现性」的问题，分四块。所有改动都在本机 CPU 上真跑过（训练 smoke test、全量 val/test 评估、pytest、生成复现）。

---

## 1. 评测口径：从「1,899 token 的单篇文章」改成「完整验证集 + 测试集」

| | 改之前 | 改之后 |
|---|---|---|
| 验证集 | `wikitext-2.validation.txt` 前 5000 字符 → **1,899 token**（一篇文章的开头） | 整个文件 → **447,338 token** |
| 采样方式 | 随机抽 50×16 个 64-token 窗口（全局 RNG） | 固定、不重叠窗口，覆盖全部分词 |
| 随机种子影响 | 同权重换个种子 PPL 在 **39.24 ~ 42.26**（sd≈1.05） | 无随机性，重跑结果**逐位一致** |
| 误差报告 | 只报一个数，精确到 0.01 | PPL + 95% bootstrap 置信区间 + 窗口数/token 数 |
| 测试集 | 仓库里有 `wikitext-2.test.txt`，从未使用 | `--split test` 可直接评估 |
| 选模型 | 拿 `best.pt` 在同一个验证集上报成绩（选择偏差） | 训练日志记录 best 步数；`eval` 默认读 `best.pt` |

涉及文件：`src/data.py`（`iter_eval_batches`）、`src/eval.py`（全量评估 + 置信区间 + CLI）、`src/train.py`（验证改为固定窗口）、`configs/default.yaml`（`eval_windows`、`val_chars`、`test_chars`）。

**为什么重要**：旧口径下 39.27（exp7）和 39.95（exp9）只差 0.65 个标准差，等于噪声；现在有完整验证集和置信区间，实验之间才可比。

---

## 2. 可复现性：把「跑不通 / 跑不出」的地方补上

- `scripts/optuna_search.py`：重构到 `src/` 后它 `from train import ...` 会直接 ImportError —— 已修成 `src.*`。
- Optuna 现在 `TPESampler(seed=...)`，每个 trial `set_seed(base_seed + trial.number)`，同 trial 号结果可复现。
- 搜索预算按 **token 数** 对齐（`max_iters = 1500 * 16 / batch_size`），旧版固定 1500 步导致 bs=32 的 trial 多看 4 倍 token。
- 搜索空间补上 `n_layer=5`（exp7 的取值）。**旧版是 `[4,6,8]`，exp7 的记录不可能由那份脚本产生**，现在搜索空间和记录对得上了，并在 `EXPERIMENTS.md` 里写明。
- `requirements.txt` / `pyproject.toml` 补上 `optuna`（旧版缺，`optuna_search.py` 装了也跑不起来）。
- `src/generate.py` 现在会 `set_seed`，`--seed`、`--prompt`、`--top-p`、`--out` 都是命令行参数 —— 旧版 samples 写着 “seed=42” 但代码里根本没设种子。
- 训练产物不再互相覆盖：`out_dir` 已存在时自动写 `runs/exp9-20260101-120000/`，要覆盖得显式 `--force`。
- `src/eval.py` 默认读 `best.pt`（旧版读 `ckpt.pt`，那是训练结束时的权重，从没被验证过）。

## 3. 代码清理

- 删掉假开关：`ModelConfig.use_rope` / `tie_weights` 从来没被 `model.py` 读，设 `False` 也照旧走 RoPE + tying。现在从配置里移除，`load_config` 对旧 yaml 的未知项只警告不报错。
- 删掉死代码：`TrainConfig.gradient_accum_steps`（未实现）、`TrainConfig.dropout`（和 `ModelConfig.dropout` 重复）、`src/utils.py` 里没人用的 `save_checkpoint` / `load_checkpoint`（换成被 `eval`/`generate` 共用的 `load_trained`）。
- `train.py` 不再需要 tokenizer（它只读已经编码好的 `.bin`），也不再强制依赖 matplotlib（没装照样训练，只跳过画图）；`torch.compile` 只在 CUDA 上启用，失败会回退 eager。
- `log.json` 补元数据：参数量、token 预算、耗时、完整 model/train 配置、best 的步数和验证损失、可选的 test PPL。
- 新增 `tests/test_pipeline.py`（11 个用例，<10s）：BPE 往返、batch 的 shift 不变量、评估窗口的确定性与不重叠、前向形状与初始 loss、共享头、采样可复现、`evaluate_ppl` 返回契约。

## 4. 仓库体积

- 新增 `scripts/cleanup_repo.sh`：只保留 `runs/exp9/best.pt + log.json + loss_curve.png`，其余 checkpoint 出库（本地文件不删），`data/raw` 出库。入库体积 190MB → 约 20MB。
- 新增 `scripts/fetch_wikitext2.sh`：需要重新生成数据时下载 WikiText-2。
- 注意：脚本只改以后的提交，`.git` 历史里的大文件仍在；要真正缩小需要 `git filter-repo`（破坏性，未包含在脚本里）。

---

## 实测数字（本机 CPU，torch 2.14.0；CUDA + bf16 下会有 ~0.1 级差异）

v2 全量口径（val 447,296 token / test 504,320 token，固定窗口，bootstrap 2000 次）：

| ckpt | v1 记录（1,899 token） | v2 val PPL | 95% CI | v2 test PPL | 95% CI |
|---|---|---|---|---|---|
| `runs/exp7/best.pt` | 39.27 | 38.15 | 37.71 ~ 38.60 | 39.95 | 39.50 ~ 40.39 |
| `runs/exp8/best.pt` | 44.43 | 42.15 | 41.65 ~ 42.68 | 44.50 | 43.98 ~ 45.02 |
| `runs/exp9/best.pt` | 39.95 | **35.47** | 35.08 ~ 35.86 | **37.23** | 36.84 ~ 37.63 |

基线（同一 split）：unigram 443.4 / 443.0，bigram（加 0.5 平滑）103.8 / 106.5。
确定性：exp9 的 val 连跑两次，JSON 输出逐字节相同。

**结论变化**：v1 认为 exp9 ≈ exp7（39.95 vs 39.27），v2 认为 exp9 明显更好（35.47 vs 38.15，置信区间不重叠）。
也就是说「清理 @-@ 对 PPL 几乎无影响」这个旧结论是**错误的**，它是 1,899 token 验证集的噪声造成的。
反过来，`test PPL` 比 `val PPL` 高约 1.8（37.23 vs 35.47），因为 val 参与了早停选模型 —— 对外报数应该报 test。

其他实测：
- 参数量 **4,205,312**（与 README 的 4.21M 一致；`count_params` 对 tied weight 只算一次）
- 训练 smoke test：`--max-iters 6 --eval-interval 2 --eval-windows 8`，CPU 1.6s，`best.pt` / `ckpt.pt` / `log.json` 正常落盘
- `pytest`：**11 passed**
- 新 `generate.py` 的贪心输出与旧 `results/generation_samples.txt` **逐字符一致**（证明模型没被换，只是换了工具）

## 怎么验证

```bash
pytest                                              # 11 passed
python -m scripts.prepare                           # 重新生成 train/val/test bin
python -m src.eval --ckpt runs/exp9/best.pt --split val
python -m src.eval --ckpt runs/exp9/best.pt --split test
python -m src.train --max-iters 30 --eval-windows 64 --no-eval-test   # 训练 smoke test
python -m src.generate --prompt "The" --max-new-tokens 60 --out /tmp/s.txt
```
