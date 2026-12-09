"""数据加载：raw 语料 -> BPE 编码 -> train/val/test.bin，再采样 batch。

评测口径（v2）：
- val 默认使用**完整** wikitext-2 validation（447,338 token），不再只取前 5000 字符。
  旧口径只有 1,899 token（一篇文章的开头），同一个 checkpoint 换个随机种子重算，
  PPL 会在 39.2 ~ 42.3 之间跳，见 EXPERIMENTS.md「评测口径与统计波动」。
- 训练用随机窗口（带种子的 RNG，可复现）；评估用**固定、不重叠**窗口，
  同一个 checkpoint 的结果完全可复现，且覆盖整个 split。
"""

import os
import numpy as np

# split -> (原始文件名, 默认字符数)。None 表示整个文件。
SPLITS = [
    ("train", "wikitext-2.train.txt", 2_000_000),   # 约 77 万 token
    ("val", "wikitext-2.validation.txt", None),     # 全量，约 45 万 token
    ("test", "wikitext-2.test.txt", None),          # 全量
]


class DataLoader:
    def __init__(self, data_dir, block_size, batch_size, seed=42):
        self.data_dir = data_dir
        self.block_size = block_size
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        self.train_data = None
        self.val_data = None
        self.test_data = None

    # ---------- 预处理 ----------
    def prepare(self, raw_dir, tokenizer, chars=None):
        """读语料 -> encode -> 存成 numpy 二进制。

        chars: 可选的 {split: 字符数} 覆盖表；None 表示用 SPLITS 里的默认值。
        例：chars={"val": 5000} 可复现早期的「只取 5000 字符」口径。
        """
        os.makedirs(self.data_dir, exist_ok=True)
        chars = dict(chars or {})
        for split, fname, default_chars in SPLITS:
            path = os.path.join(raw_dir, fname)
            if not os.path.exists(path):
                print(f"[skip] {split}: 找不到 {path}")
                continue
            n = chars.get(split, default_chars)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read() if n is None else f.read(n)
            text = text.replace(" @-@ ", "-")   # 清理 wikitext 连字符标记
            ids = tokenizer.encode(text)
            arr = np.asarray(ids, dtype=np.uint16)   # vocab 1000 < 65536，2 字节够存
            out = os.path.join(self.data_dir, split + ".bin")
            arr.tofile(out)
            print(f"{split}: {len(ids)} tokens ({len(text)} chars) -> {out}")

    # ---------- 加载 ----------
    def load(self, splits=("train", "val", "test")):
        for split in splits:
            path = os.path.join(self.data_dir, split + ".bin")
            if os.path.exists(path):
                setattr(self, split + "_data", np.fromfile(path, dtype=np.uint16))
            elif split == "train":
                raise FileNotFoundError(f"缺少 {path}，请先运行 python -m scripts.prepare")

    def _data(self, split):
        data = getattr(self, split + "_data", None)
        if data is None:
            raise FileNotFoundError(f"{split}.bin 未加载（先 prepare + load）")
        return data

    def n_tokens(self, split="val"):
        return len(self._data(split))

    # ---------- 训练 batch：随机窗口 ----------
    def get_batch(self, split="train"):
        data = self._data(split)
        # high 不含端点：保证 i + block_size + 1 <= len(data)
        ix = self.rng.integers(0, len(data) - self.block_size, size=self.batch_size)
        x = np.stack([data[i:i + self.block_size] for i in ix])
        y = np.stack([data[i + 1:i + self.block_size + 1] for i in ix])
        return x, y

    # ---------- 评估 batch：固定、不重叠窗口 ----------
    def iter_eval_batches(self, split="val", max_windows=None, batch_size=None):
        """按 block_size 步长切不重叠窗口，再按 batch 组合。

        确定性：同样的 split / block_size 永远给出同样的窗口顺序，
        不依赖全局 RNG，因此 PPL 可复现、可对比。
        """
        data = self._data(split)
        bs = batch_size or self.batch_size
        n_win = (len(data) - 1) // self.block_size     # 丢掉最后一个不满的窗口
        if max_windows:
            n_win = min(n_win, max_windows)
        for start in range(0, n_win, bs):
            idx = [w * self.block_size for w in range(start, min(start + bs, n_win))]
            x = np.stack([data[i:i + self.block_size] for i in idx])
            y = np.stack([data[i + 1:i + self.block_size + 1] for i in idx])
            yield x, y
