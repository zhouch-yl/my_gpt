"""重新生成训练数据：读语料 -> encode -> train.bin / val.bin。"""

from src.tokenizer import BPETokenizer
from src.data import DataLoader


def main():
    tk = BPETokenizer()
    tk.load("tokenizer.json")
    dl = DataLoader("data/processed", block_size=64, batch_size=16)
    dl.prepare("data/raw", tk)   # 默认 train_chars=500000, val_chars=5000
    dl.load()
    print("train tokens:", len(dl.train_data))
    print("val tokens:", len(dl.val_data))


if __name__ == "__main__":
    main()
