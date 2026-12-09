#!/usr/bin/env bash
# 仓库瘦身：把这个仓库从 ~190MB 压到 ~20MB（只改 git index，不删你本地文件）。
#
# 现状：入库文件约 190MB，其中
#   - runs/ 下 12 个 checkpoint：166MB（每个实验 best.pt + ckpt.pt 成对）
#   - data/raw：26MB（其中 wikitext-2.txt 13MB 是 train+valid+test 的拼接，纯重复）
# 这会让 git clone 非常慢，也是 GitHub 上最影响第一印象的东西。
#
# 策略：仓库只保留「能证明结果」的最小证据
#   - runs/exp9/best.pt + log.json + loss_curve.png（最好的一次实验）
#   - data/processed/*.bin（2.4MB，开箱就能评估）
#   - results/ 里的图和样例
# 其余本地保留，不再跟踪；需要时从 Release / 本地取。
#
# 用法：
#   bash scripts/cleanup_repo.sh --dry-run   # 只打印将执行什么
#   bash scripts/cleanup_repo.sh             # 真正执行（本地文件不会被删）
#
# 注意：这只让「以后的提交」变轻，历史里的大文件仍在 .git 里。
# 想真正缩小 .git 需要改写历史（git filter-repo --path ... --invert-paths），
# 那是破坏性操作，会改变所有 commit hash，请自行确认后再做（不在本脚本范围）。
set -euo pipefail
cd "$(dirname "$0")/.."

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1

run() {
  if [[ $DRY_RUN -eq 1 ]]; then
    printf '[dry-run] git %s\n' "$*"
  else
    git "$@"
  fi
}

KEEP_PT="runs/exp9/best.pt"

echo "== 1/4 停止跟踪除 ${KEEP_PT} 之外的 checkpoint（本地文件保留）=="
while IFS= read -r f; do
  [[ -z "$f" || "$f" == "$KEEP_PT" ]] && continue
  run rm --cached --quiet -- "$f"
done < <(git ls-files 'runs/*/*.pt' | sort -u)

echo "== 2/4 停止跟踪 data/raw（26MB，含 13MB 重复拼接文件）=="
while IFS= read -r f; do
  [[ -z "$f" ]] && continue
  run rm --cached --quiet -- "$f"
done < <(git ls-files 'data/raw/*' | sort -u)

echo "== 3/4 写入 .gitignore（以后自动忽略）=="
if [[ $DRY_RUN -eq 1 ]]; then
  echo "[dry-run] 更新 .gitignore"
else
  cat > .gitignore <<'EOF'
# Python 缓存 / 临时文件
__pycache__/
.ipynb_checkpoints/
.pytest_cache/
*.pyc
*.egg-info/

# 训练产物：只保留 exp9 的最小证据（best.pt + 日志 + 曲线）
runs/*
!runs/exp9/
runs/exp9/*
!runs/exp9/best.pt
!runs/exp9/log.json
!runs/exp9/loss_curve.png

# 语料：raw 不进仓库，用 scripts/fetch_wikitext2.sh 下载
data/raw/
EOF
fi

echo "== 4/4 重新加入要保留的证据 =="
run add -f "$KEEP_PT" runs/exp9/log.json runs/exp9/loss_curve.png 2>/dev/null || true
run add data/processed 2>/dev/null || true

echo
echo "完成。检查：git status --short"
echo "提交：  git commit -m \"仓库瘦身：只保留 exp9/best.pt 与 processed 数据\""
echo "推送：  git push"
echo
echo "想顺便看看还有哪些大文件："
echo "  git ls-files -z | xargs -0 du -k | sort -rn | head -20"
