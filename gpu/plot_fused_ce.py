"""Plot speed-up over PyTorch from results/fused_ce.csv."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/fused_ce.csv")))
labels = [f"{int(r['rows']):,} x {int(r['vocab']):,}" for r in rows]
x = range(len(rows))
tri = [float(r["triton_speedup"]) for r in rows]
cu = [float(r["cuda_speedup"]) for r in rows]

fig, ax = plt.subplots(figsize=(9, 4))
w = 0.38
b1 = ax.bar([i - w / 2 - 0.01 for i in x], tri, w, color="#2a78d6", label="Triton, fused")
b2 = ax.bar([i + w / 2 + 0.01 for i in x], cu, w, color="#e0821e", label="CUDA, fused")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.04, f"{b.get_height():.1f}x",
                ha="center", va="bottom", fontsize=9)
ax.axhline(1.0, color="#999999", linewidth=1, label="PyTorch (F.cross_entropy + autograd) = 1x")
ax.set_xticks(list(x))
ax.set_xticklabels(labels)
ax.set_xlabel("rows x vocab (float32 logits)")
ax.set_ylabel("speed-up over PyTorch, forward + backward")
ax.set_title("Fused softmax + cross-entropy on a Tesla T4", loc="left", fontsize=11)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
ax.set_axisbelow(True)
ax.set_ylim(0, 4.0)
ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
fig.tight_layout()
fig.savefig("results/fused_ce.png", dpi=150)
print("saved results/fused_ce.png")
