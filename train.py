"""训练脚本：完整训练循环 + 验证(PPL) + 早停 + checkpoint + 损失曲线。"""

import os
import math
import json
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ModelConfig, TrainConfig
from model import GPT
from data import DataLoader
from tokenizer import BPETokenizer


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_lr(step, warmup_iters, lr_max, min_lr, max_iters):
    if step < warmup_iters:
        return lr_max * (step + 1) / warmup_iters
    if step > max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr_max - min_lr)


@torch.no_grad()
def estimate_loss(model, dl, device, eval_iters):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = dl.get_batch("val")
        x = torch.from_numpy(x).long().to(device)
        y = torch.from_numpy(y).long().to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def plot_curves(train_hist, val_hist, out_path):
    tsteps = [s for s, _ in train_hist]
    tloss = [l for _, l in train_hist]
    vsteps = [s for s, _, _ in val_hist]
    vloss = [l for _, l, _ in val_hist]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tsteps, tloss, label="train loss", color="#4C78A8", linewidth=1.5)
    ax.plot(vsteps, vloss, "o-", label="val loss", color="#F58518", markersize=5)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title("Training and validation loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train():
    mcfg = ModelConfig(vocab_size=1000, n_embd=320, n_head=4, n_layer=6, block_size=64, dropout=0.005)
    tcfg = TrainConfig(batch_size=32, max_iters=5000, learning_rate=1.34e-3,
                       weight_decay=0.27, warmup_iters=371, min_lr=1.34e-4,
                       grad_clip=1.0, eval_interval=500, eval_iters=50,
                       out_dir="runs/exp8")

    set_seed(tcfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("设备:", device)

    tk = BPETokenizer()
    tk.load("tokenizer.json")
    dl = DataLoader("data/processed", block_size=mcfg.block_size, batch_size=tcfg.batch_size)
    dl.load()

    model = GPT(mcfg).to(device)
    model = torch.compile(model)
    optimizer = model.configure_optimizers(tcfg.weight_decay, tcfg.learning_rate, tcfg.betas)

    os.makedirs(tcfg.out_dir, exist_ok=True)
    train_hist = []
    val_hist = []

    best_val_loss = float("inf")
    patience = 3
    patience_counter = 0

    for step in range(tcfg.max_iters):
        lr = get_lr(step, tcfg.warmup_iters, tcfg.learning_rate, tcfg.min_lr, tcfg.max_iters)
        for g in optimizer.param_groups:
            g["lr"] = lr

        x, y = dl.get_batch("train")
        x = torch.from_numpy(x).long().to(device)
        y = torch.from_numpy(y).long().to(device)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.grad_clip)
        optimizer.step()

        if step % 100 == 0 or step == tcfg.max_iters - 1:
            train_hist.append((step, loss.item()))
            print(f"step {step}: train loss {loss.item():.4f}  lr {lr:.6f}")

        if step % tcfg.eval_interval == 0 and step > 0:
            val_loss = estimate_loss(model, dl, device, tcfg.eval_iters)
            ppl = math.exp(val_loss)
            val_hist.append((step, val_loss, ppl))
            print(f"    >>> 验证: val loss {val_loss:.4f}  PPL {ppl:.2f}")

            # 早停逻辑
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save({"model": getattr(model, "_orig_mod", model).state_dict(), "cfg": mcfg, "step": step},
                           os.path.join(tcfg.out_dir, "best.pt"))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"早停：val loss 连续 {patience} 次未下降，在 step {step} 停止")
                    break

    ckpt = {"model": getattr(model, "_orig_mod", model).state_dict(), "cfg": mcfg, "step": tcfg.max_iters}
    torch.save(ckpt, os.path.join(tcfg.out_dir, "ckpt.pt"))
    print(f"已保存 checkpoint: {tcfg.out_dir}/ckpt.pt")

    log = {"train": train_hist, "val": val_hist}
    with open(os.path.join(tcfg.out_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=1)
    plot_curves(train_hist, val_hist, os.path.join(tcfg.out_dir, "loss_curve.png"))
    print(f"已保存日志和曲线到 {tcfg.out_dir}/")


if __name__ == "__main__":
    train()
