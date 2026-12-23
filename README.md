# Backprop from scratch

A neural network in NumPy where every gradient is derived and written by hand, with no autograd. The hand-written gradients match finite differences to a relative error of 1.4e-9 and PyTorch autograd to 5.6e-17. Trained with the same starting weights and the same batches, the NumPy network and PyTorch stay within 8.9e-16 of each other in training loss over 690 Adam steps.

![NumPy and PyTorch loss curves](results/loss_curve.png)

## What is here

| File | What it does |
|---|---|
| `nn.py` | `Linear`, `ReLU`, a fused `SoftmaxCrossEntropy`, an `MLP` and `Adam`, each with its backward pass written out |
| `gradcheck.py` | Checks every gradient against central finite differences and against PyTorch, in float64 |
| `train.py` | Trains a 64-128-64-10 network on the scikit-learn digits set, and trains the same network in PyTorch for comparison |
| `plot.py` | Draws the chart above from `results/loss_curve.csv` |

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

## Limits

- Only Linear, ReLU and softmax with cross-entropy. No convolution, normalisation, dropout or attention yet.
- CPU and float64 only, chosen so the comparison tests the math rather than rounding.
- The digits set is small. Accuracy numbers are a sanity check, not a benchmark.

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
2. Write the fused softmax plus cross-entropy backward as a Triton kernel and as a CUDA kernel, and check them against `nn.py`.
