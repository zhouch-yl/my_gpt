"""自回归采样生成文本。默认 argmax 贪心，可扩展 temperature / top-k。"""

import torch
from config import ModelConfig
from model import GPT
from tokenizer import BPETokenizer


@torch.no_grad()
def generate(model, tokenizer, prompt, max_new_tokens, temperature=1.0, top_k=None, greedy=True):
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
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                logits[logits < v[:, [-1]]] = float("-inf")
            probs = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1).item()
        ids.append(next_id)
    return tokenizer.decode(ids)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tk = BPETokenizer()
    tk.load("tokenizer.json")
    mcfg = ModelConfig(vocab_size=1000, n_embd=64, n_head=4, n_layer=4, block_size=64)

    model = GPT(mcfg).to(device)
    ckpt = torch.load("runs/exp/ckpt.pt", map_location=device, weights_only=False)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()

    prompt = "The "
    print("贪心生成:")
    print(generate(model, tk, prompt, max_new_tokens=80, greedy=True))
    print()
    print("随机采样 (temperature=0.8):")
    print(generate(model, tk, prompt, max_new_tokens=80, temperature=0.8, greedy=False))
