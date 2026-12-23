"""Check and benchmark fused softmax + cross-entropy against PyTorch on one GPU.

For each (rows, vocab) size:
  * correctness: loss and gradient of the Triton and CUDA kernels vs
    F.cross_entropy + autograd, in float32;
  * time: forward + backward, median of repeated runs, L2 cache cleared
    before each run, CUDA events;
  * memory: peak extra GPU memory during forward + backward.

Writes results/fused_ce.csv and prints a table.
"""
import csv
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_ce_triton import fused_cross_entropy as triton_ce  # noqa: E402
from fused_ce_cuda import fused_cross_entropy as cuda_ce  # noqa: E402

SIZES = [(4096, 1024), (4096, 4096), (4096, 16384), (4096, 32000), (2048, 128256)]
REPS, WARMUP = 20, 3
dev = "cuda"
flush = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=dev)  # bigger than any L2


def torch_fwd_bwd(z, y):
    z = z.detach().requires_grad_(True)
    loss = F.cross_entropy(z, y)
    loss.backward()
    return loss.detach(), z.grad


def time_ms(fn, make_inputs):
    ts = []
    for i in range(WARMUP + REPS):
        args = make_inputs()
        flush.zero_()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        out = fn(*args)
        b.record()
        torch.cuda.synchronize()
        if i >= WARMUP:
            ts.append(a.elapsed_time(b))
        del out, args
    ts.sort()
    return ts[len(ts) // 2]


def peak_extra_mb(fn, z, y):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn(z, y)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - base
    del out
    return peak / 2**20


def main():
    torch.manual_seed(0)
    print(torch.cuda.get_device_name(), "torch", torch.__version__)
    rows = []
    for n, v in SIZES:
        z = torch.randn(n, v, device=dev) * 2
        y = torch.randint(0, v, (n,), device=dev)
        ref_l, ref_g = torch_fwd_bwd(z, y)
        res = {"rows": n, "vocab": v, "logits_mb": round(n * v * 4 / 2**20, 1)}
        impls = {
            "torch": lambda zz, yy: torch_fwd_bwd(zz, yy),
            "triton": lambda zz, yy: triton_ce(zz, yy),
            "triton_inplace": lambda zz, yy: triton_ce(zz, yy, inplace=True),
            "cuda": lambda zz, yy: cuda_ce(zz, yy),
        }
        for name, fn in impls.items():
            if name != "torch":
                l, g = fn(z.clone(), y)
                res[f"{name}_loss_err"] = abs(float(l) - float(ref_l))
                res[f"{name}_grad_max_err"] = float((g - ref_g).abs().max())
            inplace = name.endswith("inplace")
            res[f"{name}_ms"] = round(time_ms(fn, (lambda: (z.clone(), y)) if inplace else (lambda: (z, y))), 3)
            zz = z.clone() if inplace else z
            res[f"{name}_peak_extra_mb"] = round(peak_extra_mb(fn, zz, y), 1)
            del zz
        for name in ("triton", "triton_inplace", "cuda"):
            res[f"{name}_speedup"] = round(res["torch_ms"] / res[f"{name}_ms"], 2)
        # Bytes the fused kernels move: read logits twice, write the gradient once.
        res["triton_gbps"] = round(3 * n * v * 4 / res["triton_ms"] / 1e6, 1)
        res["cuda_gbps"] = round(3 * n * v * 4 / res["cuda_ms"] / 1e6, 1)
        rows.append(res)
        print(res)
        del z, y, ref_l, ref_g
        torch.cuda.empty_cache()

    os.makedirs("results", exist_ok=True)
    with open("results/fused_ce.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nrows x vocab   | torch ms | triton ms (x) | cuda ms (x) | peak MB torch / triton / inplace")
    for r in rows:
        print(f"{r['rows']} x {r['vocab']:<7}| {r['torch_ms']:8.3f} | {r['triton_ms']:7.3f} ({r['triton_speedup']}x) |"
              f" {r['cuda_ms']:7.3f} ({r['cuda_speedup']}x) | {r['torch_peak_extra_mb']} / {r['triton_peak_extra_mb']} /"
              f" {r['triton_inplace_peak_extra_mb']}")
    worst = max(max(r[k] for k in r if k.endswith("_err")) for r in rows)
    print(f"\nworst error vs PyTorch (loss or any gradient entry): {worst:.2e}")
    print("PASS" if worst < 1e-5 else "FAIL")


if __name__ == "__main__":
    main()
