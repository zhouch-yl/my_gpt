"""工具函数：set_seed / 参数量统计 / checkpoint 加载。"""

import random

import numpy as np
import torch


def set_seed(seed):
    """固定随机种子，保证可复现（注意 CUDA + torch.compile 仍可能引入微小非确定性）。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_params(model):
    """可训练参数量；weight tying 后共享的张量只算一次。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_trained(ckpt_path, device="cpu"):
    """加载训练好的 checkpoint，返回 (model, cfg, step)。

    自动 import src.compat 处理旧 checkpoint 的模块路径，
    并去掉 torch.compile 留下的 `_orig_mod.` 前缀。
    """
    import src.compat  # noqa: F401  兼容旧 checkpoint 的 __module__ 路径
    from src.model import GPT

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = GPT(ckpt["cfg"]).to(device)
    state = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model"].items()}
    model.load_state_dict(state)
    model.eval()
    return model, ckpt["cfg"], ckpt.get("step")
