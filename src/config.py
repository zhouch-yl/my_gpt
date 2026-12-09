"""集中管理超参：从 configs/default.yaml 读取，转成 dataclass 供全项目使用。

设计：yaml 是唯一数据源（single source of truth），改超参只改 default.yaml。
用 dataclass 包装是为了保持 `cfg.n_embd` 这种访问方式不变，兼容已有 checkpoint。

注意：数据规模（train/val/test 各用多少字符）也放在 train 段里，
这样复现早期实验（例如 exp1/2 只用 5 万字符）不需要改代码。
val_chars / test_chars 为 null 表示用整个文件（v2 默认口径，约 45 万 token）。
"""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml


@dataclass
class ModelConfig:
    """模型结构超参（标准 GPT Decoder + RoPE + 共享头）。

    说明：RoPE 和 weight tying 是本项目的固定设计，不再做开关
    （旧 yaml 里的 use_rope / tie_weights 会被忽略，见 _build）。
    """
    n_layer: int
    n_head: int
    n_embd: int
    block_size: int
    vocab_size: int
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.n_embd % self.n_head == 0, "n_embd 必须能被 n_head 整除"
        return self.n_embd // self.n_head

    def params_estimate(self) -> int:
        """粗略估计参数量（tied embedding 只算一次），训练前打印用。"""
        e = self.n_embd
        per_block = (
            e * 3 * e + e              # c_attn: Linear(e, 3e)
            + e * e + e                # c_proj: Linear(e, e)
            + 2 * e                    # LayerNorm1 (weight + bias)
            + 2 * e                    # LayerNorm2
            + e * 4 * e + 4 * e        # mlp.c_fc:  Linear(e, 4e)
            + 4 * e * e + e            # mlp.c_proj: Linear(4e, e)
        )
        return self.vocab_size * e + self.n_layer * per_block + 2 * e


@dataclass
class TrainConfig:
    """训练超参（AdamW + cosine warmup + weight decay + dropout）。"""
    batch_size: int
    max_iters: int
    learning_rate: float
    weight_decay: float
    betas: tuple
    warmup_iters: int
    min_lr: float
    grad_clip: float
    eval_interval: int
    seed: int = 42
    out_dir: str = "runs/exp9"
    # 验证口径：0 / null = 完整验证集（v2 默认，最可信）；
    #           >0 = 只评前 N 个固定窗口（Optuna 快搜、CPU 调试用，噪声更大）
    eval_windows: int = 0
    # 数据规模（字符数），null = 整个文件；复现 exp1/2/3 时改这里
    train_chars: int = 2_000_000
    val_chars: int = None
    test_chars: int = None


# 项目根目录（本文件在 src/ 下，上一级即根目录）
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_YAML = ROOT / "configs" / "default.yaml"


def _build(cls, data):
    """按 dataclass 字段过滤 yaml 内容；未知键只警告不报错（兼容旧 yaml）。"""
    known = {f.name for f in fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        print(f"[config] {cls.__name__} 忽略未知项: {unknown}")
    return cls(**{k: v for k, v in data.items() if k in known})


def load_config(yaml_path=None):
    """从 YAML 读取配置，返回 (ModelConfig, TrainConfig)。"""
    path = Path(yaml_path) if yaml_path else DEFAULT_YAML
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    m = _build(ModelConfig, data["model"])
    t = _build(TrainConfig, data["train"])
    t.betas = tuple(t.betas)   # yaml 的 list -> tuple，兼容 AdamW
    return m, t


def get_config(yaml_path=None):
    """兼容旧接口：返回 (ModelConfig, TrainConfig)。"""
    return load_config(yaml_path)
