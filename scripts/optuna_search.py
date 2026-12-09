"""Optuna 贝叶斯调参：搜索模型/训练超参，最小化验证集 PPL。

v2 改动（核心是「可比」和「可复现」）：
1. 修好重构后的导入路径：旧版 `from train import ...` 在 src/ 布局下会直接 ImportError。
2. 随机性可复现：TPESampler(seed=...) + 每个 trial 用 set_seed(base_seed + trial.number)。
3. 搜索预算按 **token 数** 对齐：max_iters = BASE_ITERS * REF_BS / batch_size。
   旧版固定 1500 步，bs=32 的 trial 实际看到 4 倍 token，横向比较不公平，
   实验 8「激进超参过拟合」有一部分是这个预算差造成的。
4. 评估用固定窗口（默认前 512 个窗口 ≈ 3.3 万 token），不再随机采样；
   注意它仍比全量验证集噪声大，最终结论请用 python -m src.eval 全量复核。
5. 搜索空间补上 n_layer=5（实验 7 的取值）。旧版是 [4, 6, 8]，
   所以 exp7 记录的超参**不可能**由那份脚本产生，已在 EXPERIMENTS.md 说明。

用法：
    python -m scripts.optuna_search --trials 30
    python -m scripts.optuna_search --trials 50 --eval-windows 1024
"""

import argparse
import math

try:
    import optuna
except ImportError:      # 依赖没装时给一句人话，而不是 ModuleNotFoundError 栈
    raise SystemExit("缺少 optuna，请先 `pip install optuna`（requirements.txt 里已包含）")

import torch

from src.config import ModelConfig, load_config
from src.data import DataLoader
from src.eval import estimate_loss
from src.model import GPT
from src.train import get_lr
from src.utils import set_seed

REF_BS = 16          # 预算对齐的参考 batch size
BASE_ITERS = 1500    # REF_BS 下的步数（= 1500 * 16 * 64 ≈ 154 万 token）


def objective(trial, eval_windows=512, device=None):
    mcfg, tcfg = load_config()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 采样超参
    n_embd = trial.suggest_categorical("n_embd", [128, 192, 256, 320])
    n_head = trial.suggest_categorical("n_head", [h for h in (4, 8) if n_embd % h == 0])
    n_layer = trial.suggest_categorical("n_layer", [4, 5, 6, 8])
    lr = trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.5)
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    warmup = trial.suggest_int("warmup_iters", 50, 400)

    # 2. 每个 trial 独立种子，保证同 trial 号可复现
    set_seed(tcfg.seed + trial.number)

    # 3. 构建模型 + 数据
    trial_cfg = ModelConfig(vocab_size=mcfg.vocab_size, n_embd=n_embd, n_head=n_head,
                            n_layer=n_layer, block_size=mcfg.block_size, dropout=dropout)
    dl = DataLoader("data/processed", block_size=mcfg.block_size, batch_size=batch_size,
                    seed=tcfg.seed + trial.number)
    dl.load(splits=("train", "val"))

    model = GPT(trial_cfg).to(device)
    optimizer = model.configure_optimizers(weight_decay, lr, tcfg.betas)

    # 4. 快速训练：token 预算与 batch_size 无关
    max_iters = int(BASE_ITERS * REF_BS / batch_size)
    min_lr = lr * 0.1
    for step in range(max_iters):
        lr_step = get_lr(step, warmup, lr, min_lr, max_iters)
        for g in optimizer.param_groups:
            g["lr"] = lr_step

        x, y = dl.get_batch("train")
        x = torch.from_numpy(x).long().to(device)
        y = torch.from_numpy(y).long().to(device)

        if device.startswith("cuda"):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(x, y)
        else:
            _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

    # 5. 固定窗口评估
    val_loss = estimate_loss(model, dl, device, max_windows=eval_windows)
    return math.exp(val_loss)


def main():
    ap = argparse.ArgumentParser(description="Optuna 贝叶斯调参")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--eval-windows", type=int, default=512,
                    help="每个 trial 的评估窗口数；0 = 完整验证集（很慢）")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="默认自动（有 CUDA 就用）；调试可用 cpu")
    ap.add_argument("--storage", default=None, help="可选：sqlite:///optuna.db，支持断点续跑")
    args = ap.parse_args()

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        storage=args.storage,
        study_name="mini-gpt",
        load_if_exists=bool(args.storage),
    )
    study.set_user_attr("eval_windows", args.eval_windows or None)
    study.optimize(lambda t: objective(t, eval_windows=args.eval_windows or None,
                                       device=args.device),
                   n_trials=args.trials, show_progress_bar=True)

    print("\n===== 最优结果 =====")
    print("best PPL:", round(study.best_value, 2))
    print("best params:", study.best_params)
    print("\n注意：这是 %s 个窗口上的快评结果，请用 python -m src.eval 在全量验证集/测试集复核。"
          % (args.eval_windows or "全部"))


if __name__ == "__main__":
    main()
