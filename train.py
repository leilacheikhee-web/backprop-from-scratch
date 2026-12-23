"""Train the NumPy MLP on the scikit-learn digits set and compare it with
PyTorch running the same network, the same starting weights and the same batches.

Digits: 1,797 handwritten digits, 8x8 pixels, 10 classes. It ships with
scikit-learn, so this runs offline in under a minute on a laptop CPU.
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from nn import MLP, Adam


def load(seed):
    d = load_digits()
    x_tr, x_te, y_tr, y_te = train_test_split(
        d.data, d.target, test_size=0.2, random_state=seed, stratify=d.target
    )
    mu, sd = x_tr.mean(axis=0), x_tr.std(axis=0) + 1e-8  # train statistics only
    return (x_tr - mu) / sd, (x_te - mu) / sd, y_tr, y_te


def batches(n, bs, epochs, seed):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n, bs):
            yield idx[i : i + bs]


def train_numpy(x_tr, y_tr, x_te, y_te, sizes, args):
    model = MLP(sizes, seed=args.seed)
    init = [p.copy() for p, _ in model.params()]
    opt = Adam(model, lr=args.lr)
    losses = []
    t0 = time.perf_counter()
    for idx in batches(len(x_tr), args.batch, args.epochs, args.seed):
        losses.append(model.loss(x_tr[idx], y_tr[idx]))
        model.backward()
        opt.step()
    secs = time.perf_counter() - t0
    acc = float((model.predict(x_te) == y_te).mean())
    return init, losses, acc, secs


def train_torch(init, x_tr, y_tr, x_te, y_te, args):
    import torch

    ws = [torch.tensor(p, requires_grad=True) for p in init]
    opt = torch.optim.Adam(ws, lr=args.lr)

    def fwd(x):
        h = x
        for i in range(0, len(ws), 2):
            h = h @ ws[i] + ws[i + 1]
            if i < len(ws) - 2:
                h = torch.relu(h)
        return h

    xt, yt = torch.tensor(x_tr), torch.tensor(y_tr)
    losses = []
    for idx in batches(len(x_tr), args.batch, args.epochs, args.seed):
        i = torch.tensor(idx)
        loss = torch.nn.functional.cross_entropy(fwd(xt[i]), yt[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    with torch.no_grad():
        acc = float((fwd(torch.tensor(x_te)).argmax(1).numpy() == y_te).mean())
    return losses, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    x_tr, x_te, y_tr, y_te = load(args.seed)
    sizes = [x_tr.shape[1], *args.hidden, 10]

    init, np_losses, np_acc, np_secs = train_numpy(x_tr, y_tr, x_te, y_te, sizes, args)

    base = LogisticRegression(max_iter=2000).fit(x_tr, y_tr)
    base_acc = float(base.score(x_te, y_te))

    summary = {
        "dataset": "scikit-learn digits (8x8), stratified 80/20 split",
        "train_size": int(len(x_tr)),
        "test_size": int(len(x_te)),
        "layers": sizes,
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "seed": args.seed,
        "steps": len(np_losses),
        "numpy_test_accuracy": np_acc,
        "numpy_train_seconds": round(np_secs, 2),
        "logistic_regression_test_accuracy": base_acc,
    }

    try:
        t_losses, t_acc = train_torch(init, x_tr, y_tr, x_te, y_te, args)
        diff = np.abs(np.array(np_losses) - np.array(t_losses))
        summary["torch_test_accuracy"] = t_acc
        summary["max_loss_diff_vs_torch"] = float(diff.max())
        summary["final_loss_numpy"] = float(np_losses[-1])
        summary["final_loss_torch"] = float(t_losses[-1])
    except ImportError:
        t_losses = [None] * len(np_losses)
        summary["torch"] = "not installed, skipped"

    with open(os.path.join(args.out, "loss_curve.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "loss_numpy", "loss_torch"])
        for i, (a, b) in enumerate(zip(np_losses, t_losses)):
            w.writerow([i, a, b])
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
