// Fused softmax + cross-entropy, forward and backward, one block per row.
// Same algorithm as fused_ce_triton.py: an online max and sum in pass 1,
// then the gradient (softmax - onehot) / N written in pass 2.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <math_constants.h>

struct MD { float m; float d; };

// Merge two partial (max, sum of exp(x - max)) pairs.
__device__ __forceinline__ MD merge(MD a, MD b) {
  if (a.m == -CUDART_INF_F) return b;
  if (b.m == -CUDART_INF_F) return a;
  float m = fmaxf(a.m, b.m);
  return {m, a.d * expf(a.m - m) + b.d * expf(b.m - m)};
}

__device__ __forceinline__ MD warp_merge(MD v) {
  for (int off = 16; off > 0; off >>= 1) {
    MD o{__shfl_xor_sync(0xffffffffu, v.m, off), __shfl_xor_sync(0xffffffffu, v.d, off)};
    v = merge(v, o);
  }
  return v;
}

template <int THREADS>
__global__ void ce_fwd_bwd(const float* __restrict__ logits, const int64_t* __restrict__ labels,
                           float* __restrict__ grad, float* __restrict__ loss, int V, float inv_n) {
  const int64_t row = blockIdx.x;
  const float* x = logits + row * V;
  float* g = grad + row * V;
  const int64_t y = labels[row];

  // Pass 1: each thread keeps its own running max and sum over a strided slice.
  MD t{-CUDART_INF_F, 0.f};
  for (int i = threadIdx.x; i < V; i += THREADS) {
    float v = x[i];
    float m = fmaxf(t.m, v);
    t.d = t.d * expf(t.m - m) + expf(v - m);
    t.m = m;
  }

  // Block reduction: inside each warp with shuffles, then across warps in shared memory.
  __shared__ MD part[THREADS / 32];
  __shared__ float s_lse;
  t = warp_merge(t);
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  if (lane == 0) part[warp] = t;
  __syncthreads();
  if (warp == 0) {
    MD w = lane < THREADS / 32 ? part[lane] : MD{-CUDART_INF_F, 0.f};
    w = warp_merge(w);
    if (lane == 0) {
      float lse = w.m + logf(w.d);
      s_lse = lse;
      loss[row] = lse - x[y];
    }
  }
  __syncthreads();
  const float lse = s_lse;

  // Pass 2: write the gradient.
  for (int i = threadIdx.x; i < V; i += THREADS) {
    float p = expf(x[i] - lse);
    g[i] = (p - (i == y ? 1.f : 0.f)) * inv_n;
  }
}

std::vector<torch::Tensor> fused_ce_cuda(torch::Tensor logits, torch::Tensor labels, bool inplace) {
  TORCH_CHECK(logits.is_cuda() && logits.dtype() == torch::kFloat32 && logits.dim() == 2);
  TORCH_CHECK(labels.is_cuda() && labels.dtype() == torch::kInt64);
  logits = logits.contiguous();
  const int n = logits.size(0), V = logits.size(1);
  auto grad = inplace ? logits : torch::empty_like(logits);
  auto loss = torch::empty({n}, logits.options());
  constexpr int T = 256;
  ce_fwd_bwd<T><<<n, T, 0, at::cuda::getCurrentCUDAStream()>>>(logits.data_ptr<float>(), labels.data_ptr<int64_t>(),
                          grad.data_ptr<float>(), loss.data_ptr<float>(), V, 1.f / n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {loss.mean(), grad};
}
