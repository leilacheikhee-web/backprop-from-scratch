"""Check the hand-written gradients two ways.

1. Central finite differences: (L(w + h) - L(w - h)) / 2h for every weight.
2. PyTorch autograd on the same weights and the same batch.

Both run in float64 so the comparison is about the math, not rounding.
"""
import json
import sys

import numpy as np

from nn import MLP


def rel_err(a, b):
    """||a - b|| / (||a|| + ||b||) over the whole tensor, the usual gradient-check measure."""
    return float(np.linalg.norm(a - b) / max(1e-300, np.linalg.norm(a) + np.linalg.norm(b)))


def finite_differences(model, x, y, h=1e-6):
    out = []
    for p, _ in model.params():
        g = np.zeros_like(p)
        it = np.nditer(p, flags=["multi_index"])
        for _ in it:
            idx = it.multi_index
            old = p[idx]
            p[idx] = old + h
            lp = model.loss(x, y)
            p[idx] = old - h
            lm = model.loss(x, y)
            p[idx] = old
            g[idx] = (lp - lm) / (2 * h)
        out.append(g)
    return out


def torch_grads(model, x, y):
    import torch

    ws = [torch.tensor(p, requires_grad=True) for p, _ in model.params()]
    h = torch.tensor(x)
    for i in range(0, len(ws), 2):
        h = h @ ws[i] + ws[i + 1]
        if i < len(ws) - 2:
            h = torch.relu(h)
    loss = torch.nn.functional.cross_entropy(h, torch.tensor(y))
    loss.backward()
    return float(loss.detach()), [w.grad.numpy() for w in ws]


def main():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((16, 12))
    y = rng.integers(0, 5, size=16)
    model = MLP([12, 20, 15, 5], seed=2)

    loss = model.loss(x, y)
    model.backward()
    ours = [g.copy() for _, g in model.params()]
    names = []
    for i in range(len(ours) // 2):
        names += [f"W{i + 1}", f"b{i + 1}"]

    fd = finite_differences(model, x, y)
    report = {"loss_numpy": loss, "params": {}}
    for n, a, b in zip(names, ours, fd):
        report["params"][n] = {"shape": list(a.shape), "rel_err_vs_finite_diff": rel_err(a, b)}

    try:
        tloss, tg = torch_grads(model, x, y)
        report["loss_torch"] = tloss
        for n, a, b in zip(names, ours, tg):
            report["params"][n]["max_abs_diff_vs_torch"] = float(np.max(np.abs(a - b)))
    except ImportError:
        report["torch"] = "not installed, skipped"

    print(json.dumps(report, indent=2))
    worst_fd = max(v["rel_err_vs_finite_diff"] for v in report["params"].values())
    worst_t = max(v.get("max_abs_diff_vs_torch", 0.0) for v in report["params"].values())
    ok = worst_fd < 1e-7 and worst_t < 1e-12
    print(f"worst relative error vs finite differences: {worst_fd:.2e}")
    print(f"worst absolute difference vs PyTorch: {worst_t:.2e}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
