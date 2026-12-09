"""重新生成训练/验证/测试数据：raw 语料 -> encode -> data/processed/*.bin。

v2 改动：val/test 默认用**整个文件**（约 45 万 token），不再只取前 5000 字符；
规模由 configs/default.yaml 的 train.train_chars / val_chars / test_chars 控制，
需要复现早期实验时用 --chars 临时覆盖，例如：

    python -m scripts.prepare --chars val=5000        # 复现旧口径（1899 token）
    python -m scripts.prepare --chars train=50000     # 复现 exp1/2 的数据量
"""

import argparse

from src.config import load_config
from src.data import DataLoader
from src.tokenizer import BPETokenizer


def parse_chars(items):
    out = {}
    for item in items or []:
        k, _, v = item.partition("=")
        out[k.strip()] = int(v)
    return out


def main():
    ap = argparse.ArgumentParser(description="生成 data/processed/*.bin")
    ap.add_argument("--config", default=None)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--tokenizer", default="tokenizer", help="tokenizer 目录，或旧的 tokenizer.json")
    ap.add_argument("--chars", nargs="*", default=None,
                    help="覆盖各 split 的字符数，如 val=5000 train=50000")
    args = ap.parse_args()

    mcfg, tcfg = load_config(args.config)
    tk = BPETokenizer()
    tk.load(args.tokenizer)

    dl = DataLoader("data/processed", mcfg.block_size, tcfg.batch_size, seed=tcfg.seed)
    chars = {"train": tcfg.train_chars, "val": tcfg.val_chars, "test": tcfg.test_chars}
    chars.update(parse_chars(args.chars))
    dl.prepare(args.raw_dir, tk, chars=chars)
    dl.load()

    for split in ("train", "val", "test"):
        data = getattr(dl, split + "_data", None)
        if data is not None:
            print(f"{split}: {len(data)} tokens")
    if dl.test_data is None:
        print("[warn] 没有 test.bin（data/raw/wikitext-2.test.txt 缺失？）")


if __name__ == "__main__":
    main()
