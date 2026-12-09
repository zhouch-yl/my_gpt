"""数据加载：raw 语料 -> BPE 编码 -> train.bin / val.bin，再随机采样 batch。"""

import os
import numpy as np


class DataLoader:
    def __init__(self, data_dir, block_size, batch_size):
        self.data_dir = data_dir
        self.block_size = block_size
        self.batch_size = batch_size
        self.train_data = None
        self.val_data = None

    def prepare(self, raw_dir, tokenizer, train_chars=2000000, val_chars=5000):
        """读语料 -> encode -> 存成 numpy 二进制。"""
        os.makedirs(self.data_dir, exist_ok=True)
        for split, fname, nchars in [
            ("train", "wikitext-2.train.txt", train_chars),
            ("val", "wikitext-2.validation.txt", val_chars),
        ]:
            with open(os.path.join(raw_dir, fname), "r", encoding="utf-8") as f:
                text = f.read(nchars)
            text = text.replace(" @-@ ", "-")   # 清理 wikitext 连字符标记
            ids = tokenizer.encode(text)
            arr = np.array(ids, dtype=np.uint16)   # vocab 1000 < 65536，2 字节够存
            out = os.path.join(self.data_dir, split + ".bin")
            arr.tofile(out)
            print(split + ":", len(ids), "tokens ->", out)

    def load(self):
        self.train_data = np.fromfile(
            os.path.join(self.data_dir, "train.bin"), dtype=np.uint16)
        self.val_data = np.fromfile(
            os.path.join(self.data_dir, "val.bin"), dtype=np.uint16)

    def get_batch(self, split):
        data = self.train_data if split == "train" else self.val_data
        ix = np.random.randint(0, len(data) - self.block_size, (self.batch_size,))
        x = np.stack([data[i:i + self.block_size] for i in ix])
        y = np.stack([data[i + 1:i + self.block_size + 1] for i in ix])
        return x, y
