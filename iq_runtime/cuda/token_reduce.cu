#include "token_reduce.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {
constexpr int threads = 256;
constexpr int warp_size = 32;
constexpr int warps = threads / warp_size;
constexpr int block_limit = 160; // T4: 40 SMs, at most 4 blocks of 256 threads/SM.
static_assert(threads % warp_size == 0 && warps <= warp_size);

__device__ inline IQPartial warp_reduce(IQPartial value) {
    // Full warps: even lanes with no input carry an identity. No modulo-based
    // selection or divergent branch around the collective instructions.
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        IQPartial other{
            __shfl_down_sync(0xffffffffu, value.maximum, offset),
            __shfl_down_sync(0xffffffffu, value.sum, offset),
            __shfl_down_sync(0xffffffffu, value.index, offset),
            __shfl_down_sync(0xffffffffu, value.finite, offset)
        };
        value = iq_merge(value, other);
    }
    return value;
}

__device__ inline IQPartial block_reduce(IQPartial value) {
    __shared__ IQPartial shared[warps];
    const unsigned lane = threadIdx.x & (warp_size - 1);
    const unsigned warp = threadIdx.x / warp_size;
    value = warp_reduce(value);
    if (lane == 0) shared[warp] = value;
    __syncthreads();
    if (warp == 0) { // warp-uniform branch, contiguous shared-memory reads
        value = lane < warps ? shared[lane] : iq_identity();
        value = warp_reduce(value);
    }
    return value; // valid in thread 0
}

__global__ void partial_reduce(const float* logits, int count, IQPartial* partials) {
    IQPartial value = iq_identity();
    // Neighboring lanes load neighboring logits on every grid-stride step.
    for (int index = blockIdx.x * blockDim.x + threadIdx.x;
         index < count; index += blockDim.x * gridDim.x) {
        value = iq_merge(value, iq_element(logits[index], index));
    }
    value = block_reduce(value);
    if (threadIdx.x == 0) partials[blockIdx.x] = value;
}

__global__ void finish_reduce(const IQPartial* partials, int count, float* output) {
    IQPartial value = iq_identity();
    for (int index = threadIdx.x; index < count; index += blockDim.x)
        value = iq_merge(value, partials[index]);
    value = block_reduce(value);
    if (threadIdx.x == 0) {
        output[0] = value.finite ? static_cast<float>(value.index) : 0.0f;
        output[1] = static_cast<float>(value.finite);
        output[2] = value.finite ? -logf(value.sum) : 0.0f;
    }
}

at::Tensor token_reduce(const at::Tensor& logits) {
    TORCH_CHECK(logits.is_cuda() && logits.scalar_type() == at::kFloat &&
                logits.dim() == 1 && logits.is_contiguous() &&
                logits.numel() > 0 && logits.numel() <= (1 << 24),
                "IQ CUDA reduction requires contiguous 1-D FP32 logits");
    const c10::cuda::CUDAGuard guard(logits.device());
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(logits.get_device()).stream();
    const int count = static_cast<int>(logits.numel());
    const int blocks = std::min(block_limit, (count + threads - 1) / threads);
    // The caching allocator gives aligned device memory. Allocate on the same
    // current stream as both kernels, so lifetime is ordered without a host sync.
    auto scratch = at::empty({static_cast<int64_t>(blocks) * static_cast<int64_t>(sizeof(IQPartial))},
                             logits.options().dtype(at::kByte));
    auto* partials = reinterpret_cast<IQPartial*>(scratch.data_ptr<uint8_t>());
    auto output = at::empty({3}, logits.options());
    partial_reduce<<<blocks, threads, 0, stream>>>(logits.data_ptr<float>(), count, partials);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // Same CUDA stream is the grid-wide ordering boundary.
    finish_reduce<<<1, threads, 0, stream>>>(partials, blocks, output.data_ptr<float>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
} // namespace

TORCH_LIBRARY(iq_cuda, m) {
    m.def("token_reduce(Tensor logits) -> Tensor");
}
TORCH_LIBRARY_IMPL(iq_cuda, CUDA, m) {
    m.impl("token_reduce", &token_reduce);
}
