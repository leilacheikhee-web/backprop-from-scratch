# Backprop from scratch

A neural network in NumPy where every gradient is derived and written by hand, with no autograd, and its softmax + cross-entropy step written as a fused GPU kernel in Triton and CUDA. The hand-written gradients match finite differences to a relative error of 1.4e-9 and PyTorch autograd to 5.6e-17. Trained with the same starting weights and the same batches, the NumPy network and PyTorch stay within 8.9e-16 of each other in training loss over 690 Adam steps. On a Tesla T4, the fused kernel runs forward plus backward 2.4x to 2.9x faster than PyTorch in Triton (2.1x to 2.8x in CUDA) and needs a third of the extra memory.

![NumPy and PyTorch loss curves](results/loss_curve.png)

## How it fits together

![Network and gradient pipeline](results/backprop_pipeline.svg)

## What is here

| File | What it does |
|---|---|
| `nn.py` | `Linear`, `ReLU`, a fused `SoftmaxCrossEntropy`, an `MLP` and `Adam`, each with its backward pass written out |
| `gradcheck.py` | Checks every gradient against central finite differences and against PyTorch, in float64 |
| `train.py` | Trains a 64-128-64-10 network on the scikit-learn digits set, and trains the same network in PyTorch for comparison |
| `plot.py` | Draws the chart above from `results/loss_curve.csv` |
| `gpu/fused_ce_triton.py`, `gpu/fused_ce.cu` | The fused softmax + cross-entropy kernel in Triton and in CUDA (part 2) |
| `gpu/bench_fused_ce.py` | Checks both kernels against PyTorch and times them on a GPU |

## The math

Notation: a batch of N rows. `x` is (N, d_in), `W` is (d_in, d_out), `y = xW + b`. `dY` means dL/dy, the gradient arriving from the layer above.

**Linear layer.** Each output is `y[n, j] = sum_i x[n, i] W[i, j] + b[j]`. So:

- `dW = x^T dY`, because `W[i, j]` touches every row n through `x[n, i]`.
- `db = sum over n of dY[n, :]`, because the bias is added to every row.
- `dx = dY W^T`, which is the gradient passed down to the layer below.

**ReLU.** `relu(z) = max(z, 0)`, so its derivative is 1 where `z > 0` and 0 elsewhere. Backward multiplies `dY` by that mask, which is saved during forward.

**Softmax with cross-entropy, fused.** With logits `z`, `p = softmax(z)` and true class `c`, the loss for one row is `L = -log p[c] = -z[c] + log sum_k exp(z[k])`. Its derivative with respect to `z[j]` is `p[j] - 1[j = c]`. Averaged over the batch:

```
dZ = (p - onehot(y)) / N
```

Keeping the two together gives this short gradient and avoids `log(0)` when a probability underflows. The forward pass uses `log_softmax(z) = (z - m) - log sum exp(z - m)` with `m` the row max.

**Adam.** For each parameter with gradient `g`: `m = b1 m + (1 - b1) g`, `v = b2 v + (1 - b2) g^2`, bias-corrected `m_hat = m / (1 - b1^t)` and `v_hat = v / (1 - b2^t)`, then `w -= lr * m_hat / (sqrt(v_hat) + eps)`.

## Results

**Gradient check** (`results/gradcheck.txt`): a 12-20-15-5 network on a random batch of 16, float64.

| Parameter | Relative error vs finite differences | Largest difference vs PyTorch |
|---|---|---|
| W1 | 1.4e-9 | 6.9e-18 |
| b1 | 8.2e-10 | 3.5e-18 |
| W2 | 1.1e-9 | 6.9e-18 |
| b2 | 6.5e-10 | 1.4e-17 |
| W3 | 6.2e-10 | 1.4e-17 |
| b3 | 2.2e-10 | 5.6e-17 |

The finite-difference error is about what a step of h = 1e-6 allows in float64. The PyTorch difference is at the level of rounding.

**Training** on scikit-learn digits (1,797 images of 8x8 pixels, 10 classes, stratified 80/20 split, inputs standardised with train statistics only). 30 epochs, batch 64, Adam at lr 1e-3, 5 seeds (`results/seeds/`):

| Model | Test accuracy, mean of 5 seeds | Spread (sd) |
|---|---|---|
| NumPy MLP, hand-written backprop | 97.3% | 0.4 points |
| Same network in PyTorch | 97.3% | 0.4 points |
| Logistic regression (scikit-learn) | 97.0% | 0.8 points |

The NumPy and PyTorch networks give the same accuracy on every seed, and their training loss never differs by more than 8.9e-16. Training takes about 0.35 seconds on a CPU.

The MLP is not meaningfully better than logistic regression here: 0.3 points is about one test image out of 360, inside the spread between seeds. The digits set is small and nearly linearly separable once standardised. The point of this project is the exact match with PyTorch, not the accuracy.

## How this connects to GPU kernels

- **Softmax.** The forward pass subtracts the row max before `exp`, which is the same stability step as the first pass of the softmax kernels in [cuda-triton-softmax-t4](https://github.com/leilacheikhee-web/cuda-triton-softmax-t4). In Triton that is `tl.max(x, axis=0)` on the row block; in CUDA it is a warp reduction with `__shfl_xor_sync`.
- **Fusion.** `SoftmaxCrossEntropy` fuses two operations so the backward pass is one subtraction. A fused softmax plus cross-entropy kernel does the same on a GPU: one read of the logits, one write of `dZ`, and no probability tensor stored in between.
- **Linear backward is two matrix multiplies.** `dW = x^T dY` and `dx = dY W^T` are what cuBLAS (CUDA), rocBLAS (ROCm) or a `tl.dot` loop in Triton compute in training, which is why the backward pass costs about twice the forward pass.

## Part 2: the fused softmax + cross-entropy kernel on a GPU

`gpu/` takes `SoftmaxCrossEntropy` from `nn.py` and writes it as one GPU kernel, twice: in Triton (`fused_ce_triton.py`) and in CUDA C++ (`fused_ce.cu`). Each kernel computes the loss and the gradient `(softmax(z) - onehot(y)) / N` together, so no softmax or log-softmax tensor is ever stored.

![Fused cross-entropy speed-up on a T4](gpu/results/fused_ce.png)

**How it works.** One program (Triton) or one block of 256 threads (CUDA) handles one row of logits:

1. Read the row once, keeping a running max `m` and a running sum `d` of `exp(x - m)` (the online softmax update), so any vocab size works. Then `logsumexp = m + log(d)` and the row's loss is `logsumexp - z[y]`.
2. Read the row again and write `(exp(z - logsumexp) - onehot(y)) / N` straight into the gradient. With `inplace=True` the gradient overwrites the logits.

| Step | Triton | CUDA |
|---|---|---|
| Who owns a row | one program, `tl.program_id(0)` | one block, `blockIdx.x` |
| Row max and sum | `tl.max` and `tl.sum` on each block of the row | each thread keeps its own (max, sum), merged with `__shfl_xor_sync` inside a warp, then through shared memory across warps |
| Vocab larger than one block | a `for` loop over blocks of 4,096 | a strided loop, thread `t` takes columns `t, t + 256, ...` |

**Results** on a free Colab Tesla T4 (`gpu/results/run_colab.txt`, `gpu/results/fused_ce.csv`). Random float32 logits. Each time is forward plus backward, the median of 20 runs, with the L2 cache cleared before each run. PyTorch is `F.cross_entropy` followed by `backward()`.

| Rows x vocab | PyTorch | Triton | CUDA | Extra memory: PyTorch / fused / in place |
|---|---|---|---|---|
| 4,096 x 1,024 | 0.53 ms | 0.21 ms (2.5x) | 0.25 ms (2.1x) | 48 / 16 / 0 MB |
| 4,096 x 4,096 | 2.00 ms | 0.83 ms (2.4x) | 0.83 ms (2.4x) | 192 / 64 / 0 MB |
| 4,096 x 16,384 | 8.83 ms | 3.45 ms (2.6x) | 3.49 ms (2.5x) | 768 / 256 / 0 MB |
| 4,096 x 32,000 (Llama 2 vocab) | 19.0 ms | 6.69 ms (2.8x) | 6.86 ms (2.8x) | 1,500 / 500 / 0 MB |
| 2,048 x 128,256 (Llama 3 vocab) | 38.4 ms | 13.2 ms (2.9x) | 14.3 ms (2.7x) | 3,006 / 1,002 / 0 MB |

- **Correct at every size.** The largest difference from PyTorch is 9.5e-7 in the loss and 1.0e-10 in any gradient entry, both at float32 rounding.
- **2.4x to 2.9x faster in Triton, 2.1x to 2.8x in CUDA.** The fused kernels read the logits twice and write the gradient once, and they run at 233 to 243 GB/s (Triton) and 201 to 242 GB/s (CUDA), about 75% of the T4's 320 GB/s.
- **A third of the memory.** PyTorch's path needs about three extra tensors the size of the logits during forward and backward. The fused kernel needs one, for the gradient, and none in place. At the Llama 3 vocab that is 3.0 GB against 1.0 GB or nothing.
- **CUDA trails Triton at the small vocab.** At 1,024 columns each of the 256 CUDA threads handles only 4 numbers with scalar loads, while Triton loads the whole row as one block. This is likely the cause, but it is not measured.

Run it on any CUDA GPU (the CUDA kernel builds on first use and needs `ninja`):

```
pip install torch triton ninja matplotlib
cd gpu
python bench_fused_ce.py
python plot_fused_ce.py
```

## Limits

- Only Linear, ReLU and softmax with cross-entropy. No convolution, normalisation, dropout or attention yet.
- Part 1 runs on CPU in float64, chosen so the comparison tests the math rather than rounding.
- The digits set is small. Accuracy numbers are a sanity check, not a benchmark.
- The GPU kernels are float32 only, with no `ignore_index`, label smoothing or other reductions, and were measured on one T4 only. They are not compared with other fused kernels such as Liger Kernel.

## Run it

```
pip install numpy scikit-learn torch matplotlib
python gradcheck.py
python train.py
python plot.py
```

Tested with Python 3.13, NumPy 2.5.3, scikit-learn 1.10.0, PyTorch 2.16.0 and Matplotlib 3.11.2. PyTorch is only needed for the comparisons; without it both scripts skip that part.

## Next

1. Add layer normalisation and a single attention head, with their backward passes checked the same way.
2. Add bfloat16 logits and `ignore_index` to the fused kernel, and run it on an AMD MI300X with ROCm.
