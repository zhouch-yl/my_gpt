"""集中管理超参。所有模块从这里 import，改一处全项目生效。

注意 vocab_size：用「手写 BPE」时，词表大小由训练出的 merges 数决定，
不是固定的 50257。本项目已回填为 1000。

当前默认值 = 实验 7/9 的最佳配置（PPL 39.27 / 39.95）。
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    """模型结构超参（对应目标：标准 GPT Decoder + RoPE + 共享头）。"""
    # 结构（当前最佳 = 实验7/9）
    n_layer: int = 5            # Transformer block 层数
    n_head: int = 8             # 注意力头数
    n_embd: int = 256           # 词向量维度（head_dim = n_embd // n_head）
    block_size: int = 64        # 上下文窗口长度（最多能看到多少个 token）
    vocab_size: int = 1000      # 词表大小（手写 BPE 训练后回填）
    dropout: float = 0.01       # 注意力 + 残差 dropout

    # 位置编码：RoPE（旋转位置编码，不用可学习位置嵌入）
    use_rope: bool = True

    # 共享头：lm_head 复用 token embedding 权重
    tie_weights: bool = True

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd 必须能被 n_head 整除"
        return self.n_embd // self.n_head


@dataclass
class TrainConfig:
    """训练超参（对应目标：AdamW + cosine warmup + weight decay + dropout）。"""
    # 数据 / 训练规模
    batch_size: int = 16        # 每步 token 数（batch）
    max_iters: int = 5000       # 总训练步数
    gradient_accum_steps: int = 1  # 梯度累积步数

    # 优化器：AdamW
    learning_rate: float = 7.5e-4   # 峰值学习率
    weight_decay: float = 0.2       # 权重衰减（L2 正则）
    betas: tuple = (0.9, 0.95)      # AdamW 的 beta1/beta2

    # 学习率策略：cosine decay + warmup
    warmup_iters: int = 300         # 热身步数（从 0 升到峰值）
    min_lr: float = 7.5e-5          # cosine 退火到的最小学习率

    # 正则 / 其他
    grad_clip: float = 1.0          # 梯度裁剪阈值
    dropout: float = 0.01           # 训练期 dropout（可覆盖 ModelConfig）

    # 评估：PPL
    eval_interval: int = 500        # 每多少步验证一次
    eval_iters: int = 50            # 验证时采样多少 batch 估 loss

    # 保存
    out_dir: str = "runs/exp9"      # checkpoint 保存目录（按实验分）
    seed: int = 42


def get_config():
    """返回一组默认配置，训练/评测/生成时统一调用。"""
    return ModelConfig(), TrainConfig()
