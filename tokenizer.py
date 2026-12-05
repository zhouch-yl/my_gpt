"""手写 Byte-Pair Encoding 分词器。"""

import json


class BPETokenizer:
    def __init__(self):
        self.merges = {}      # (int, int) -> int  合并表（顺序很重要）
        self.vocab = {}       # int -> bytes       id 到字节
        self._rank = {}       # (int, int) -> int  合并优先级序号
        self.vocab_size = 0

    # ---------- 训练 ----------
    def train(self, text, target_vocab):
        ids = list(text.encode("utf-8"))
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.merges = {}
        num_merges = target_vocab - 256
        for step in range(num_merges):
            counts = {}
            for pair in zip(ids, ids[1:]):
                counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            top_pair = max(counts, key=counts.get)
            new_id = 256 + step
            self.merges[top_pair] = new_id
            self.vocab[new_id] = self.vocab[top_pair[0]] + self.vocab[top_pair[1]]
            ids = self._merge(ids, top_pair, new_id)
        self.vocab_size = len(self.vocab)
        self._rank = {p: i for i, p in enumerate(self.merges.keys())}

    def _merge(self, ids, pair, new_id):
        merged = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
                merged.append(new_id)
                i += 2
            else:
                merged.append(ids[i])
                i += 1
        return merged

    # ---------- 编码 / 解码 ----------
    def encode(self, text):
        """编码：每轮合并「所有」当前最小 rank 的相邻对（线性时间，快）。"""
        ids = list(text.encode("utf-8"))
        while len(ids) >= 2:
            best_rank = float("inf")
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                if pair in self.merges:
                    r = self._rank[pair]
                    if r < best_rank:
                        best_rank = r
            if best_rank == float("inf"):
                break
            new_ids = []
            i = 0
            while i < len(ids):
                if i < len(ids) - 1:
                    pair = (ids[i], ids[i + 1])
                    if pair in self.merges and self._rank[pair] == best_rank:
                        new_ids.append(self.merges[pair])
                        i += 2
                        continue
                new_ids.append(ids[i])
                i += 1
            ids = new_ids
        return ids

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    # ---------- 保存 / 加载 ----------
    def save(self, path):
        data = {
            "vocab": {str(k): list(v) for k, v in self.vocab.items()},
            "merges": [[a, b, c] for (a, b), c in self.merges.items()],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.vocab = {int(k): bytes(v) for k, v in data["vocab"].items()}
        self.merges = {}
        for a, b, c in data["merges"]:
            self.merges[(a, b)] = c
        self.vocab_size = len(self.vocab)
        self._rank = {p: i for i, p in enumerate(self.merges.keys())}
