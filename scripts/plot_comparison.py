"""画各实验的 PPL 对比柱状图（带 95% 置信区间），保存到 results/ppl_comparison.png。

数据源：results/eval_v2.json（由 `python -m src.eval --json` 生成，v2 口径 = 完整验证集）。
旧版把 9 个数字硬编码在脚本里，且用的是 1899 token 的旧口径，图和数据容易脱节。

用法：python -m scripts.plot_comparison
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "eval_v2.json"


def main():
    data = json.loads(DATA.read_text(encoding="utf-8"))
    exps = data["experiments"]

    labels = [f"E{e['exp']}" for e in exps]
    ppl = [e["val"]["ppl"] for e in exps]
    err = [[e["val"]["ppl"] - e["val"]["ci95"][0] for e in exps],
           [e["val"]["ci95"][1] - e["val"]["ppl"] for e in exps]]

    best = min(range(len(ppl)), key=ppl.__getitem__)
    colors = ["#2a9d8f" if i == best else "#c9c9c9" for i in range(len(exps))]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, ppl, yerr=err, color=colors, capsize=4,
                  error_kw={"ecolor": "#444", "lw": 1})
    for bar, v in zip(bars, ppl):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4, f"{v:.1f}",
                ha="center", va="bottom", fontsize=9)
    ax.axhline(data["baselines_val"]["bigram_ppl"], color="#e76f51", ls="--", lw=1.2,
               label=f"bigram baseline {data['baselines_val']['bigram_ppl']:.1f}")
    ax.set_ylabel("val PPL (full validation set, lower is better)")
    ax.set_title("mini GPT: val PPL by experiment (v2 protocol, 447k tokens)")
    ax.set_ylim(0, max(max(ppl) * 1.12, 400))
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend()
    fig.tight_layout()
    out = ROOT / "results" / "ppl_comparison.png"
    fig.savefig(out, dpi=140)
    print("saved:", out)


if __name__ == "__main__":
    main()
