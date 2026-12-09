"""Optuna 贝叶斯调参：搜索模型/训练超参，最小化验证集 PPL。"""

import math
import torch
import optuna

from src.config import ModelConfig
from src.model import GPT
from src.data import DataLoader
from train import get_lr, estimate_loss, set_seed


def objective(trial):
    # 1. 采样超参（扩大搜索空间）
    n_embd = trial.suggest_categorical("n_embd", [128, 192, 256, 320])
    n_head = trial.suggest_categorical("n_head", [4, 8])
    n_layer = trial.suggest_categorical("n_layer", [4, 6, 8])
    if n_embd % n_head != 0:
        raise optuna.TrialPruned()
    lr = trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    weight_decay = trial.suggest_float("weight_decay", 0.01, 0.5)
    dropout = trial.suggest_float("dropout", 0.0, 0.3)
    warmup = trial.suggest_int("warmup_iters", 50, 400)

    # 2. 构建模型 + 数据
    device = "cuda" if torch.cuda.is_available() else "cpu"
    mcfg = ModelConfig(vocab_size=1000, n_embd=n_embd, n_head=n_head,
                       n_layer=n_layer, block_size=64, dropout=dropout,
                       use_rope=True, tie_weights=True)

    dl = DataLoader("data/processed", block_size=64, batch_size=batch_size)
    dl.load()

    model = GPT(mcfg).to(device)
    optimizer = model.configure_optimizers(weight_decay, lr, (0.9, 0.95))

    # 3. 快速训练（1500 步）
    max_iters = 1500
    min_lr = lr * 0.1
    for step in range(max_iters):
        lr_step = get_lr(step, warmup, lr, min_lr, max_iters)
        for g in optimizer.param_groups:
            g["lr"] = lr_step

        x, y = dl.get_batch("train")
        x = torch.from_numpy(x).long().to(device)
        y = torch.from_numpy(y).long().to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # 4. 评估验证集 PPL
    val_loss = estimate_loss(model, dl, device, eval_iters=30)
    return math.exp(val_loss)


def main():
    set_seed(42)
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=50, show_progress_bar=True)

    print("\n===== 最优结果 =====")
    print("best PPL:", round(study.best_value, 2))
    print("best params:", study.best_params)


if __name__ == "__main__":
    main()
