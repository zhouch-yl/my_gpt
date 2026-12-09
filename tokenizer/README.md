# tokenizer 资源目录

手写 BPE 分词器的训练产物：

- `vocab.json` — 词表（vocab）：token id → 字节序列，共 1000 条
- `merges.txt` — 合并规则（merges）：每行 `a b c` 表示把 id=a 与 id=b 合并为新 id=c，共 744 条
- `config.json` — 元信息：词表大小、合并次数等

由 `src/tokenizer.py` 的 `BPETokenizer.save()` 生成，`load("tokenizer")` 读取。
