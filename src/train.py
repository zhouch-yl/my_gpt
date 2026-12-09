"""训练脚本：训练循环 + 固定窗口验证(PPL) + 早停 + checkpoint + 日志/曲线。

v2 改动：
- 验证改成「固定、不重叠窗口」，覆盖完整验证集（不再是随机 50 个 batch 的 1899 token），
  同一个 checkpoint 的 PPL 可复现，日志里同时记录窗口数 / token 数。
- out_dir 已存在时自动加时间戳，**不会覆盖**已有实验的 best.pt / log.json（要覆盖加 --force）。
- log.json 补上元数据：参数量、token 预算、耗时、完整配置，以及 best 的步数与验证损失。
- matplotlib 变成可选依赖（没装也能训练），torch.compile 只在 CUDA 上启用。

用法：
    python -m src.train                          # 用 configs/default.yaml
    python -m src.train --out-dir runs/exp10 --max-iters 2000
    python -m src.train --eval-windows 256       # 验证只评前 256 个窗口（CPU 调试/快搜用）
"""

import argparse
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path

import torch

from src.config import load_config
from src.data import DataLoader
from src.eval import estimate_loss
from src.model import GPT
from src.utils import count_params, set_seed


def get_lr(step, warmup_iters, lr_max, min_lr, max_iters):
    if step < warmup_iters:
        return lr_max * (step + 1) / warmup_iters
    if step > max_iters:
        return min_lr
    decay_ratio = (step - warmup_iters) / (max_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (lr_max - min_lr)


def plot_curves(train_hist, val_hist, out_path):
    """画 loss 曲线；matplotlib 是可选项，没装就跳过。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] 未安装 matplotlib，跳过曲线绘制")
        return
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


def resolve_out_dir(base, force=False):
    """已存在且有内容时不覆盖，改为带时间戳的新目录。"""
    p = Path(base)
    if force or not p.exists() or not any(p.iterdir()):
        return p
    new = p.with_name(f"{p.name}-{time.strftime('%Y%m%d-%H%M%S')}")
    print(f"[warn] {p} 已存在且有内容，改为写入 {new}（加 --force 才覆盖）")
    return new


def build_parser():
    ap = argparse.ArgumentParser(description="训练 mini GPT")
    ap.add_argument("--config", default=None, help="yaml 配置路径，默认 configs/default.yaml")
    ap.add_argument("--out-dir", default=None, help="覆盖 yaml 里的 out_dir")
    ap.add_argument("--max-iters", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--eval-windows", type=int, default=None,
                    help="验证窗口数；0 = 完整验证集")
    ap.add_argument("--eval-interval", type=int, default=None, help="每多少步验证一次")
    ap.add_argument("--device", default=None)
    ap.add_argument("--force", action="store_true", help="允许覆盖已存在的 out_dir")
    ap.add_argument("--eval-test", dest="eval_test", action="store_true", default=None,
                    help="训练结束后在测试集上评估 best.pt（默认仅 CUDA 下自动开启）")
    ap.add_argument("--no-eval-test", dest="eval_test", action="store_false")
    return ap


def train(args=None):
    args = build_parser().parse_args(args)
    mcfg, tcfg = load_config(args.config)
    if args.out_dir is not None:
        tcfg.out_dir = args.out_dir
    if args.max_iters is not None:
        tcfg.max_iters = args.max_iters
    if args.seed is not None:
        tcfg.seed = args.seed
    if args.eval_windows is not None:
        tcfg.eval_windows = args.eval_windows
    if args.eval_interval is not None:
        tcfg.eval_interval = args.eval_interval

    set_seed(tcfg.seed)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print("设备:", device)

    dl = DataLoader("data/processed", block_size=mcfg.block_size,
                    batch_size=tcfg.batch_size, seed=tcfg.seed)
    dl.load(splits=("train", "val", "test"))

    model = GPT(mcfg).to(device)
    n_params = count_params(model)
    print(f"参数量: {n_params/1e6:.2f}M")
    use_compile = device.startswith("cuda")
    if use_compile:
        try:
            model = torch.compile(model)
        except Exception as e:      # 例如没有 triton 环境
            print(f"[warn] torch.compile 失败，回退 eager: {e}")
            use_compile = False
    raw_model = getattr(model, "_orig_mod", model)
    optimizer = raw_model.configure_optimizers(
        tcfg.weight_decay, tcfg.learning_rate, tcfg.betas)

    out_dir = resolve_out_dir(tcfg.out_dir, force=args.force)
    os.makedirs(out_dir, exist_ok=True)

    eval_windows = tcfg.eval_windows or None     # 0 -> None -> 完整验证集
    train_hist, val_hist = [], []
    best_val_loss, best_step = float("inf"), None
    patience, patience_counter = 3, 0
    t0 = time.time()

    for step in range(tcfg.max_iters):
        lr = get_lr(step, tcfg.warmup_iters, tcfg.learning_rate, tcfg.min_lr, tcfg.max_iters)
        for g in optimizer.param_groups:
            g["lr"] = lr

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

        if step % 100 == 0 or step == tcfg.max_iters - 1:
            train_hist.append((step, loss.item()))
            print(f"step {step}: train loss {loss.item():.4f}  lr {lr:.6f}")

        if step % tcfg.eval_interval == 0 and step > 0:
            val_loss = estimate_loss(model, dl, device, max_windows=eval_windows)
            ppl = math.exp(val_loss)
            val_hist.append((step, val_loss, ppl))
            print(f"    >>> 验证: val loss {val_loss:.4f}  PPL {ppl:.2f}")

            if val_loss < best_val_loss:
                best_val_loss, best_step = val_loss, step
                patience_counter = 0
                torch.save({"model": raw_model.state_dict(), "cfg": mcfg, "step": step,
                            "val_loss": val_loss, "tokens_seen": _tokens(step, tcfg, mcfg)},
                           os.path.join(out_dir, "best.pt"))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"早停：val loss 连续 {patience} 次未下降，在 step {step} 停止")
                    break

    last_step = train_hist[-1][0] if train_hist else 0
    torch.save({"model": raw_model.state_dict(), "cfg": mcfg, "step": last_step,
                "val_loss": best_val_loss, "tokens_seen": _tokens(last_step, tcfg, mcfg)},
               os.path.join(out_dir, "ckpt.pt"))
    print(f"已保存 checkpoint: {out_dir}/ckpt.pt")

    seconds = time.time() - t0
    log = {
        "train": train_hist,
        "val": val_hist,
        "best": {"step": best_step, "val_loss": best_val_loss,
                 "ppl": math.exp(best_val_loss) if best_step is not None else None},
        "meta": {
            "params": n_params,
            "tokens_seen": _tokens(last_step, tcfg, mcfg),
            "seconds": round(seconds, 1),
            "device": device,
            "compile": use_compile,
            "val_windows": None if eval_windows is None else eval_windows,
            "model_cfg": asdict(mcfg),
            "train_cfg": asdict(tcfg),
        },
        "test": None,
    }

    # 训练结束后用 best.pt 在测试集上评一次（默认 CUDA 下自动开，CPU 上可用 --eval-test 打开）
    want_test = args.eval_test if args.eval_test is not None else use_compile
    best_path = os.path.join(out_dir, "best.pt")
    if want_test and os.path.exists(best_path) and dl.test_data is not None:
        from src.utils import load_trained
        best_model, _, best_ckpt_step = load_trained(best_path, device)
        test_loss = estimate_loss(best_model, dl, device, split="test", max_windows=eval_windows)
        log["test"] = {"step": best_ckpt_step, "loss": test_loss, "ppl": math.exp(test_loss),
                       "tokens": int(dl.n_tokens("test"))}
        print(f"测试集: loss {test_loss:.4f}  PPL {log['test']['ppl']:.2f}")

    with open(os.path.join(out_dir, "log.json"), "w") as f:
        json.dump(log, f, indent=1, ensure_ascii=False)
    plot_curves(train_hist, val_hist, os.path.join(out_dir, "loss_curve.png"))
    print(f"已保存日志到 {out_dir}/（{seconds/60:.1f} min）")


def _tokens(step, tcfg, mcfg):
    """累计 token 预算（不含 warmup 之外的细节，只用于日志对照）。"""
    return (step + 1) * tcfg.batch_size * mcfg.block_size


if __name__ == "__main__":
    train()
