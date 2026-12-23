"""Fused softmax + cross-entropy, forward and backward in one Triton kernel.

One program per row of logits. Pass 1 reads the row once to get the row max
and the sum of exponentials with the online update, so it works for any vocab
size. That gives logsumexp and the row's loss. Pass 2 reads the row again and
writes the gradient (softmax - onehot) / N straight away, so no softmax or
log-softmax tensor is ever stored.

The same math in NumPy is SoftmaxCrossEntropy in ../nn.py.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _ce_fwd_bwd(
    logits_ptr, grad_ptr, labels_ptr, loss_ptr,
    stride_l, stride_g, V, inv_n,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    lp = logits_ptr + row * stride_l
    gp = grad_ptr + row * stride_g
    y = tl.load(labels_ptr + row)

    # Pass 1: running max m and running sum d of exp(x - m), one block at a time.
    m = float("-inf")
    d = 0.0
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        x = tl.load(lp + cols, mask=cols < V, other=float("-inf")).to(tl.float32)
        m_new = tl.maximum(m, tl.max(x, axis=0))
        d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
        m = m_new
    lse = m + tl.log(d)

    x_y = tl.load(lp + y).to(tl.float32)
    tl.store(loss_ptr + row, lse - x_y)

    # Pass 2: dL/dz = (softmax(z) - onehot(y)) / N, written as we go.
    for start in range(0, V, BLOCK):
        cols = start + tl.arange(0, BLOCK)
        mask = cols < V
        x = tl.load(lp + cols, mask=mask, other=0.0).to(tl.float32)
        g = tl.exp(x - lse)
        g = tl.where(cols == y, g - 1.0, g)
        tl.store(gp + cols, (g * inv_n).to(grad_ptr.dtype.element_ty), mask=mask)


def fused_cross_entropy(logits, labels, inplace=False):
    """Return (mean loss, dL/dlogits). With inplace=True the gradient overwrites logits."""
    assert logits.ndim == 2 and logits.stride(1) == 1
    n, v = logits.shape
    grad = logits if inplace else torch.empty_like(logits)
    loss = torch.empty(n, device=logits.device, dtype=torch.float32)
    block = min(triton.next_power_of_2(v), 4096)
    num_warps = 4 if block <= 1024 else 8
    _ce_fwd_bwd[(n,)](
        logits, grad, labels, loss,
        logits.stride(0), grad.stride(0), v, 1.0 / n,
        BLOCK=block, num_warps=num_warps,
    )
    return loss.mean(), grad


class FusedCrossEntropy(torch.autograd.Function):
    """Drop-in for F.cross_entropy(logits, labels): the gradient is made in forward."""

    @staticmethod
    def forward(ctx, logits, labels, inplace=False):
        loss, grad = fused_cross_entropy(logits.contiguous(), labels, inplace)
        ctx.save_for_backward(grad)
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        (grad,) = ctx.saved_tensors
        return grad * grad_out, None, None
