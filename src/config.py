"""集中管理超参：从 configs/default.yaml 读取，转成 dataclass 供全项目使用。

设计：yaml 是唯一数据源（single source of truth），改超参只改 default.yaml。
用 dataclass 包装是为了保持 `cfg.n_embd` 这种访问方式不变，兼容已有代码和旧 checkpoint。
"""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """模型结构超参（标准 GPT Decoder + RoPE + 共享头）。"""
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    vocab_size: int
    dropout: float
    use_rope: bool
    tie_weights: bool

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd 必须能被 n_head 整除"
        return self.n_embd // self.n_head


@dataclass
class TrainConfig:
    """训练超参（AdamW + cosine warmup + weight decay + dropout）。"""
    batch_size: int
    max_iters: int
    gradient_accum_steps: int
    learning_rate: float
    weight_decay: float
    betas: tuple
    warmup_iters: int
    min_lr: float
    grad_clip: float
    dropout: float
    eval_interval: int
    eval_iters: int
    out_dir: str
    seed: int


# 项目根目录（本文件在 src/ 下，上一级即根目录）
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YAML = ROOT / "configs" / "default.yaml"


def load_config(yaml_path=None):
    """从 YAML 读取配置，返回 (ModelConfig, TrainConfig)。"""
    path = Path(yaml_path) if yaml_path else DEFAULT_YAML
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    m = ModelConfig(**data["model"])
    t = TrainConfig(**data["train"])
    t.betas = tuple(t.betas)   # yaml 的 list -> tuple，兼容 AdamW
    return m, t


def get_config(yaml_path=None):
    """兼容旧接口：返回一组默认配置。"""
    return load_config(yaml_path)
