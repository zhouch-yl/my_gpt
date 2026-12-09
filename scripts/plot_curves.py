"""画实验的 train/val loss 与 val PPL 折线图，保存到对应 runs/<exp>/ 目录。"""
import json
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

exp = sys.argv[1] if len(sys.argv) > 1 else "exp7"
log = json.load(open("runs/%s/log.json" % exp))
train = log["train"]
val = log["val"]
steps_t = [p[0] for p in train]
loss_t = [p[1] for p in train]
steps_v = [p[0] for p in val]
loss_v = [p[1] for p in val]
ppl_v = [p[2] for p in val]

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
ax1.plot(steps_t, loss_t, label="train loss", linewidth=1.5)
ax1.plot(steps_v, loss_v, label="val loss", linewidth=2, marker="o", markersize=4)
ax1.set_ylabel("cross entropy loss")
ax1.set_title("Experiment %s: loss and PPL" % exp)
ax1.grid(alpha=0.3)
ax1.legend()

ax2.plot(steps_v, ppl_v, color="tab:orange", linewidth=2, marker="o", markersize=4, label="val PPL")
ax2.axhline(min(ppl_v), color="tab:gray", linestyle="--", linewidth=1, label="best PPL=%.2f" % min(ppl_v))
ax2.set_xlabel("step")
ax2.set_ylabel("perplexity")
ax2.grid(alpha=0.3)
ax2.legend()

fig.tight_layout()
out = "runs/%s/loss_ppl_curve.png" % exp
fig.savefig(out, dpi=140)
print("saved:", out)
