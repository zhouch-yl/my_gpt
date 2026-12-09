"""评估：验证/测试集 PPL。"""

import math
import torch
import src.compat  # 兼容旧 checkpoint 模块路径
from src.model import GPT
from src.data import DataLoader
from src.tokenizer import BPETokenizer


@torch.no_grad()
def evaluate_ppl(model, dl, device, eval_iters=100):
    model.eval()
    total = 0.0
    for _ in range(eval_iters):
        x, y = dl.get_batch("val")
        x = torch.from_numpy(x).long().to(device)
        y = torch.from_numpy(y).long().to(device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        total += loss.item()
    avg = total / eval_iters
    model.train()
    return avg, math.exp(avg)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tk = BPETokenizer()
    tk.load("tokenizer.json")

    ckpt = torch.load("runs/exp9/ckpt.pt", map_location=device, weights_only=False)
    mcfg = ckpt["cfg"]   # 从 checkpoint 读配置
    dl = DataLoader("data/processed", block_size=mcfg.block_size, batch_size=16)
    dl.load()

    model = GPT(mcfg).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)

    loss, ppl = evaluate_ppl(model, dl, device)
    print(f"loss: {loss:.4f}  PPL: {ppl:.2f}")
