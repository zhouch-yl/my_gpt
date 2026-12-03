"""自回归采样生成：默认 argmax 贪心，后续扩展 top-k/temperature。TODO 阶段4
"""


def generate(model, tokenizer, prompt, max_new_tokens, temperature=1.0, top_k=None):
    raise NotImplementedError


if __name__ == "__main__":
    raise NotImplementedError
