"""工具函数：set_seed / checkpoint 保存加载 / 日志。TODO 阶段2-3
"""

import random
import numpy as np
import torch


def set_seed(seed: int):
    """固定随机种子，保证可复现。TODO 阶段2"""
    raise NotImplementedError


def save_checkpoint(model, optimizer, step, path):
    raise NotImplementedError


def load_checkpoint(path, model, optimizer=None):
    raise NotImplementedError
