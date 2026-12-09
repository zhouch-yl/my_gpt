"""评估：在固定（不重叠）窗口上算 PPL，并给出 bootstrap 置信区间。

为什么改（v2）：
- 旧口径只用了验证集前 5000 字符（1,899 token，一篇文章的开头），随机采样 50 个 batch；
  同一个 checkpoint 换个随机种子重算，PPL 在 39.2 ~ 42.3 之间跳（sd≈1.0），
  所以 39.27 与 39.95 的差别没有意义，也不该精确到小数点后两位。
- 现在默认用**完整**验证集 / 测试集，窗口固定且互不重叠，结果完全可复现；
  同时给出 95% bootstrap 置信区间，便于判断两个实验的差距是否真实。

用法：
    python -m src.eval                                  # runs/exp9/best.pt + 完整验证集
    python -m src.eval --split test                     # 测试集
    python -m src.eval --ckpt runs/exp7/best.pt --split val
    python -m src.eval --max-windows 256                # 只评前 256 个窗口（快，噪声大）
"""

import argparse
import json
import math

import numpy as np
import torch

from src.data import DataLoader
from src.utils import load_trained


@torch.no_grad()
def evaluate_ppl(model, dl, split="val", device="cpu", max_windows=None,
                 batch_size=None, bootstrap=2000, seed=0):
    """在固定窗口上评估，返回 dict。

    - tokens / windows：实际评估的 token 数与窗口数
    - nll / ppl：交叉熵（nats/token）与困惑度
    - ci95：以窗口为单位做 bootstrap 得到的 95% 置信区间（PPL 尺度）
    - bits_per_token：nll / ln2，便于和其他 tokenizer 的方案粗比
    """
    model.eval()
    tok_nll, win_nll = [], []
    use_amp = str(device).startswith("cuda")
    for x, y in dl.iter_eval_batches(split, max_windows=max_windows, batch_size=batch_size):
        xb = torch.from_numpy(x).long().to(device)
        yb = torch.from_numpy(y).long().to(device)
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits, _ = model(xb)
        else:
            logits, _ = model(xb)
        logp = torch.log_softmax(logits.float(), dim=-1)
        nll = -logp.gather(-1, yb.unsqueeze(-1)).squeeze(-1)      # [B, T]
        tok_nll.append(nll.reshape(-1).cpu().numpy())
        win_nll.append(nll.mean(dim=1).cpu().numpy())

    tok = np.concatenate(tok_nll)
    win = np.concatenate(win_nll)
    nll_mean = float(tok.mean())

    rng = np.random.default_rng(seed)
    boot = win[rng.integers(0, len(win), size=(bootstrap, len(win)))].mean(axis=1)
    lo, hi = (math.exp(v) for v in np.percentile(boot, [2.5, 97.5]))

    return {
        "split": split,
        "tokens": int(tok.size),
        "windows": int(win.size),
        "nll": nll_mean,
        "ppl": math.exp(nll_mean),
        "ci95": (float(lo), float(hi)),
        "bits_per_token": nll_mean / math.log(2),
        "window_sd": float(win.std(ddof=1)) if win.size > 1 else 0.0,
    }


def estimate_loss(model, dl, device="cpu", split="val", max_windows=None, batch_size=None):
    """训练循环 / Optuna 用的轻量接口：只返回交叉熵（nats/token）。"""
    return evaluate_ppl(model, dl, split=split, device=device, max_windows=max_windows,
                        batch_size=batch_size, bootstrap=1)["nll"]


def main():
    ap = argparse.ArgumentParser(description="评估 checkpoint 在 val/test 上的 PPL")
    ap.add_argument("--ckpt", default="runs/exp9/best.pt", help="默认 best.pt（不是 ckpt.pt）")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--max-windows", type=int, default=0, help="0 = 全量（推荐）")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None)
    ap.add_argument("--json", action="store_true", help="输出 JSON，方便脚本收集")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, step = load_trained(args.ckpt, device)
    dl = DataLoader("data/processed", cfg.block_size, args.batch_size, seed=0)
    dl.load(splits=("val", "test"))

    r = evaluate_ppl(model, dl, split=args.split, device=device,
                     max_windows=args.max_windows or None, batch_size=args.batch_size)

    if args.json:
        print(json.dumps({"ckpt": args.ckpt, "step": step, **r}, ensure_ascii=False))
    else:
        lo, hi = r["ci95"]
        print(f"ckpt : {args.ckpt}  (step {step})")
        print(f"split: {args.split}   tokens={r['tokens']}  windows={r['windows']}")
        print(f"loss : {r['nll']:.4f} nats/token  ({r['bits_per_token']:.2f} bits/token)")
        print(f"PPL  : {r['ppl']:.2f}   95%CI [{lo:.2f}, {hi:.2f}]")


if __name__ == "__main__":
    main()
