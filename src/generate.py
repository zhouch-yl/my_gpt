"""自回归采样生成文本。支持贪心 / temperature / top-k / top-p。

v2 改动：
- 默认加载 runs/exp9/best.pt（旧版加载 ckpt.pt，那个是训练结束时的权重，没经过验证挑选）。
- 支持命令行参数与 --seed：top-p 采样是可复现的（旧版 samples 写着 seed=42 但代码里没设种子）。
- 支持一次跑多个 prompt，可选把结果写进文件（留证据）。

用法：
    python -m src.generate --prompt "The" --greedy
    python -m src.generate --prompt "The" "Chicago" --top-p 0.9 --temperature 0.8 --seed 42
    python -m src.generate --ckpt runs/exp9/best.pt --max-new-tokens 120 --out results/samples.txt
"""

import argparse

import torch

from src.tokenizer import BPETokenizer
from src.utils import load_trained, set_seed


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens, temperature=1.0, top_k=None, top_p=None, greedy=True):
    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt)
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-model.block_size:]], dtype=torch.long, device=device)
        logits, _ = model(x)
        logits = logits[:, -1, :]

        if greedy:
            next_id = torch.argmax(logits, dim=-1).item()
        else:
            logits = logits / temperature
            # top-k：只保留概率最高的 k 个
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            # top-p：动态截断，只保留累计概率达到 p 的词
            if top_p is not None:
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                cum = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                remove = cum > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0] = 0
                idx_remove = remove.scatter(1, sorted_idx, remove)
                logits[idx_remove] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
        ids.append(next_id)
    return tokenizer.decode(ids)


def main():
    ap = argparse.ArgumentParser(description="用训练好的 checkpoint 生成文本")
    ap.add_argument("--ckpt", default="runs/exp9/best.pt")
    ap.add_argument("--tokenizer", default="tokenizer", help="tokenizer 目录，或旧的 tokenizer.json")
    ap.add_argument("--prompt", nargs="+", default=["The"])
    ap.add_argument("--max-new-tokens", type=int, default=100)
    ap.add_argument("--greedy", action="store_true", help="贪心解码（默认）")
    ap.add_argument("--top-p", type=float, default=None)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None, help="把结果追加写入文件（留证据）")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg, step = load_trained(args.ckpt, device)
    tk = BPETokenizer()
    tk.load(args.tokenizer)

    greedy = args.greedy or (args.top_p is None and args.top_k is None)
    lines = [f"# ckpt={args.ckpt} step={step} cfg={cfg}",
             f"# greedy={greedy} top_p={args.top_p} top_k={args.top_k} "
             f"temperature={args.temperature} seed={args.seed}"]
    for prompt in args.prompt:
        set_seed(args.seed)          # 采样前固定种子，top-p 也能复现
        text = generate(model, tk, prompt, args.max_new_tokens, temperature=args.temperature,
                        top_k=args.top_k, top_p=args.top_p, greedy=greedy)
        block = f"\n## Prompt: {prompt!r}\n\n{text}\n"
        print(block)
        lines.append(block)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        print(f"[saved] {args.out}")


if __name__ == "__main__":
    main()
