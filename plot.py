"""Plot the NumPy and PyTorch loss curves from results/loss_curve.csv."""
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/loss_curve.csv")))
step = [int(r["step"]) for r in rows]
a = [float(r["loss_numpy"]) for r in rows]
b = [float(r["loss_torch"]) for r in rows]
d = [abs(x - y) for x, y in zip(a, b)]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
for ax in (ax1, ax2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_xlabel("training step (batch of 64)")

ax1.plot(step, a, color="#2a78d6", linewidth=2, label="NumPy, hand-written backprop")
ax1.plot(step, b, color="#e0821e", linewidth=2, linestyle=(0, (4, 3)), label="PyTorch autograd")
ax1.set_yscale("log")
ax1.set_ylabel("training loss (cross-entropy)")
ax1.set_title("Same weights, same batches: the curves overlap", loc="left", fontsize=11)
ax1.legend(frameon=False)

ax2.plot(step, d, color="#2a78d6", linewidth=2)
ax2.set_ylabel("|NumPy loss - PyTorch loss|")
ax2.set_title(f"Largest gap over {len(step)} steps: {max(d):.1e}", loc="left", fontsize=11)
ax2.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

fig.tight_layout()
fig.savefig("results/loss_curve.png", dpi=150)
print("saved results/loss_curve.png")
