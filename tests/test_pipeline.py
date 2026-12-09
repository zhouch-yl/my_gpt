"""快速自检（CPU，全部跑完 < 10s）。

覆盖项目最容易写错、也最影响结论的几处：
- BPE 编解码往返（含没见过的字符）
- 训练 batch 的 shift 不变量（y 是 x 右移一位）
- 评估窗口的确定性、互不重叠、覆盖完整
- 模型前向形状、初始 loss、共享头
- 采样在固定种子下可复现
- evaluate_ppl 的返回契约（窗口数 / token 数 / 置信区间）

运行：pytest        （配置见 pyproject.toml）
"""

import math

import numpy as np
import pytest
import torch

from src.config import ModelConfig
from src.data import DataLoader
from src.eval import evaluate_ppl
from src.generate import generate
from src.model import GPT
from src.tokenizer import BPETokenizer
from src.utils import count_params, set_seed


# ---------------- BPE ----------------

@pytest.fixture(scope="module")
def tok():
    tk = BPETokenizer()
    tk.train("hello world, the quick brown fox jumps over the lazy dog. " * 40, 300)
    return tk


def test_tokenizer_roundtrip(tok):
    s = "The quick brown fox."
    assert tok.decode(tok.encode(s)) == s
    assert tok.vocab_size == 300


def test_tokenizer_handles_unseen_bytes(tok):
    # byte-level：没在训练语料里出现过的字符也要能编解码
    s = "中文 mixed 123 !"
    assert tok.decode(tok.encode(s)) == s


# ---------------- 数据 ----------------

@pytest.fixture
def dl(tmp_path):
    rng = np.random.default_rng(0)
    d = tmp_path / "processed"
    d.mkdir()
    rng.integers(0, 64, 4096).astype(np.uint16).tofile(d / "train.bin")
    rng.integers(0, 64, 1024).astype(np.uint16).tofile(d / "val.bin")
    loader = DataLoader(str(d), block_size=16, batch_size=4, seed=0)
    loader.load()
    return loader


def test_get_batch_is_shifted_by_one(dl):
    x, y = dl.get_batch("train")
    assert x.shape == (4, 16) and y.shape == (4, 16)
    np.testing.assert_array_equal(x[:, 1:], y[:, :-1])


def test_get_batch_is_deterministic_for_same_seed(dl):
    x1, y1 = dl.get_batch("train")
    other = DataLoader(dl.data_dir, dl.block_size, dl.batch_size, seed=0)
    other.load()
    x2, y2 = other.get_batch("train")
    np.testing.assert_array_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)


def test_eval_windows_are_fixed_and_contiguous(dl):
    batches = list(dl.iter_eval_batches("val", batch_size=2))
    again = list(dl.iter_eval_batches("val", batch_size=2))
    for (x1, _), (x2, _) in zip(batches, again):
        np.testing.assert_array_equal(x1, x2)

    flat = np.concatenate([x.reshape(-1) for x, _ in batches])
    n_win = (dl.n_tokens("val") - 1) // dl.block_size
    np.testing.assert_array_equal(flat, dl.val_data[: n_win * dl.block_size])


def test_max_windows_caps_evaluation(dl):
    batches = list(dl.iter_eval_batches("val", max_windows=3, batch_size=2))
    assert sum(x.shape[0] for x, _ in batches) == 3


def test_missing_split_raises(dl):
    with pytest.raises(FileNotFoundError):
        dl._data("test")


# ---------------- 模型 ----------------

def tiny_cfg(vocab_size=64):
    return ModelConfig(n_layer=2, n_head=2, n_embd=32, block_size=16,
                       vocab_size=vocab_size, dropout=0.0)


def test_forward_shapes_and_initial_loss():
    set_seed(0)
    model = GPT(tiny_cfg())
    x = torch.randint(0, 64, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, 64)
    assert torch.isfinite(loss)
    # embedding 用 std=0.02 初始化，初始 loss 应接近 ln(vocab)
    assert abs(loss.item() - math.log(64)) < 1.0


def test_weight_tying_and_param_count():
    model = GPT(tiny_cfg())
    assert model.lm_head.weight is model.token_embedding.weight
    n = count_params(model)
    assert n > 0 and n == sum(p.numel() for p in model.parameters())


# ---------------- 生成 / 评估 ----------------

def test_generate_reproducible(tok):
    set_seed(0)
    model = GPT(tiny_cfg(vocab_size=tok.vocab_size))
    model.eval()
    kwargs = dict(temperature=0.8, top_p=0.9, greedy=False)
    set_seed(42)
    a = generate(model, tok, "hello", 8, **kwargs)
    set_seed(42)
    b = generate(model, tok, "hello", 8, **kwargs)
    assert a == b
    # 贪心与种子无关
    assert generate(model, tok, "hello", 8, greedy=True) == \
           generate(model, tok, "hello", 8, greedy=True)


def test_evaluate_ppl_contract(dl):
    set_seed(0)
    model = GPT(tiny_cfg())
    r = evaluate_ppl(model, dl, split="val", max_windows=4, batch_size=2)
    assert r["windows"] == 4
    assert r["tokens"] == 4 * dl.block_size
    assert 1.0 < r["ppl"] < 1e6
    lo, hi = r["ci95"]
    assert 0 < lo <= hi
