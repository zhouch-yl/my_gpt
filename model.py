"""Transformer decoder（标准 GPT Decoder + RoPE + 共享头）。阶段2 实现。

结构（pre-LN）：
    token embedding
    -> N x Block( LN -> CausalSelfAttention(RoPE) -> 残差
                  LN -> MLP(GELU) -> 残差 )
    -> LN -> lm_head(共享头)

对应目标设计前提：
- 因果掩码（不能看未来 token）
- GELU 激活（不用 SwiGLU）
- Pre-LN + 残差连接
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope(dim: int, max_len: int, base: float = 10000.0):
    """预计算 RoPE 的 cos/sin 表。TODO 阶段2"""
    raise NotImplementedError


def apply_rope(q, k, cos, sin):
    """对 Q/K 做旋转位置编码。TODO 阶段2"""
    raise NotImplementedError


class CausalSelfAttention(nn.Module):
    """多头因果自注意力 + RoPE。TODO 阶段2"""
    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class MLP(nn.Module):
    """前馈层：Linear -> GELU -> Linear。TODO 阶段2"""
    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class Block(nn.Module):
    """pre-LN: LN -> Attn -> 残差 -> LN -> MLP -> 残差。TODO 阶段2"""
    def __init__(self, cfg):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


class GPT(nn.Module):
    """顶层：embedding -> blocks -> LN -> lm_head(共享头)。TODO 阶段2"""
    def __init__(self, cfg):
        super().__init__()
        self.token_embedding = None
        self.blocks = None
        self.ln_f = None
        # lm_head 复用 token_embedding.weight（weight tying）
        raise NotImplementedError

    def forward(self, idx, targets=None):
        """idx (B,T) -> logits (B,T,vocab)；给 targets 则返回 loss。TODO 阶段2"""
        raise NotImplementedError

    def configure_optimizers(self, lr, weight_decay, betas):
        """返回 AdamW，并对需要衰减/不需要衰减的参数分组。TODO 阶段3"""
        raise NotImplementedError
