#!/usr/bin/env bash
# 下载 WikiText-2 原始语料到 data/raw/。
#
# 仓库不再跟踪 data/raw（26MB，且 wikitext-2.txt 是 train+valid+test 的拼接，重复）。
# 需要重新 prepare 数据时先跑这个脚本。
#
# 用法：bash scripts/fetch_wikitext2.sh
set -euo pipefail
cd "$(dirname "$0")/.."

RAW_DIR="${1:-data/raw}"
mkdir -p "$RAW_DIR"

URLS=(
  "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-2-v1.zip"
  "https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-2-v1.zip"
)

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for url in "${URLS[@]}"; do
  echo "== 尝试下载 $url =="
  if curl -fsSL --max-time 300 -o "$TMP/wikitext-2.zip" "$url"; then
    break
  fi
done

if [[ ! -s "$TMP/wikitext-2.zip" ]]; then
  echo "下载失败：请手动下载 wikitext-2-v1.zip 并解压到 $RAW_DIR" >&2
  echo "参考项目主页：https://blog.einstein.ai/the-wikitext-long-term-dependency-language-modeling-dataset/" >&2
  exit 1
fi

echo "== 解压到 $RAW_DIR =="
if command -v unzip >/dev/null 2>&1; then
  unzip -o -q "$TMP/wikitext-2.zip" -d "$TMP"
else
  python3 -m zipfile -e "$TMP/wikitext-2.zip" "$TMP"
fi
find "$TMP" -name 'wiki.train.tokens' -exec cp {} "$RAW_DIR/wikitext-2.train.txt" \;
find "$TMP" -name 'wiki.valid.tokens' -exec cp {} "$RAW_DIR/wikitext-2.validation.txt" \;
find "$TMP" -name 'wiki.test.tokens'  -exec cp {} "$RAW_DIR/wikitext-2.test.txt" \;

ls -la "$RAW_DIR"
echo
echo "下一步：python -m scripts.prepare"
