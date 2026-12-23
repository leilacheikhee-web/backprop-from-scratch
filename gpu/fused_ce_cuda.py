"""Build fused_ce.cu with PyTorch's JIT extension loader and expose it."""
import os

from torch.utils.cpp_extension import load_inline

_here = os.path.dirname(os.path.abspath(__file__))
_src = open(os.path.join(_here, "fused_ce.cu")).read()

_ext = load_inline(
    name="fused_ce_ext",
    cpp_sources="std::vector<torch::Tensor> fused_ce_cuda(torch::Tensor logits, torch::Tensor labels, bool inplace);",
    cuda_sources=_src,
    functions=["fused_ce_cuda"],
    extra_cuda_cflags=["-O3"],
    verbose=False,
)


def fused_cross_entropy(logits, labels, inplace=False):
    """Return (mean loss, dL/dlogits), float32 only."""
    loss, grad = _ext.fused_ce_cuda(logits, labels, inplace)
    return loss, grad
