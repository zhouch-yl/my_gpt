"""画 9 个实验的 best PPL 对比柱状图，保存到 results/ppl_comparison.png。"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

experiments = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "E9"]
ppl = [354, 327, 241, 162, 91, 81, 39.27, 44.43, 39.95]
colors = ["#c9c9c9"] * 6 + ["#2a9d8f", "#e76f51", "#264653"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(experiments, ppl, color=colors)
for bar, val in zip(bars, ppl):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 8, str(val),
            ha="center", va="bottom", fontsize=9)
ax.set_ylabel("best PPL (lower is better)")
ax.set_title("mini GPT: PPL across 9 experiments (354 -> 39.27)")
ax.set_ylim(0, 400)
ax.grid(axis="y", alpha=0.3)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig("results/ppl_comparison.png", dpi=140)
print("saved results/ppl_comparison.png")
