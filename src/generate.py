"""自回归采样生成文本。支持贪心 / temperature / top-k / top-p。"""

import torch
import src.compat  # 兼容旧 checkpoint 模块路径
from src.model import GPT
from src.tokenizer import BPETokenizer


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


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tk = BPETokenizer()
    tk.load("tokenizer.json")

    ckpt = torch.load("runs/exp9/ckpt.pt", map_location=device, weights_only=False)
    model = GPT(ckpt["cfg"]).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()

    prompt = "The "
    print("贪心生成:")
    print(generate(model, tk, prompt, max_new_tokens=80, greedy=True))
    print()
    print("top-p 采样 (p=0.9, temperature=0.8):")
    print(generate(model, tk, prompt, max_new_tokens=80, temperature=0.8, top_p=0.9, greedy=False))
