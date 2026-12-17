// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "physical_forward_kernels.h"
#include "dispatch.h"
#include <cutlass/bfloat16.h>
#include <type_traits>
#include <c10/cuda/CUDAException.h>


namespace qsa {
namespace {
constexpr int kThreads = 256;

// All eight warps participate. The final barrier allows callers to reuse scratch.
template<class T, class Op>
__device__ T block_reduce(T value, T identity, T* scratch, Op combine) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    #pragma unroll
    for (int step = 16; step; step /= 2) {
        value = combine(value, __shfl_down_sync(0xffffffffu, value, step));
    }
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    if (warp == 0) {
        value = lane < kThreads / 32 ? scratch[lane] : identity;
        #pragma unroll
        for (int step = 16; step; step /= 2) {
            value = combine(value, __shfl_down_sync(0xffffffffu, value, step));
        }
    }
    __syncthreads();
    return value;
}

__global__ void build_band_mask(const int* table, int64_t stride, const int* lengths, const int* cu_q,
                                unsigned* mask, int* bands, int rows, int pool, int width) {
    __shared__ unsigned selected[kMaxPool / 32];
    const int row = blockIdx.x, tid = threadIdx.x, words = (pool + 31) / 32;
    for (int w = tid; w < words; w += blockDim.x) { selected[w] = 0; }
    __syncthreads();
    const int count = lengths[row];
    bool bad = cu_q[row] != row || cu_q[row + 1] != row + 1 || count <= 0 || count > width;
    for (int i = tid; i < count && i < width; i += blockDim.x) {
        const int key = table[row * stride + i];
        if (unsigned(key) >= unsigned(pool)) { bad = true; continue; }
        const unsigned bit = 1u << (key % 32);
        if (atomicOr(&selected[key / 32], bit) & bit) { bad = true; }
    }
    if (__syncthreads_or(bad) && !tid) { atomicExch(bands, 1); }
    int lo = pool, hi = -1;
    for (int w = tid; w < words; w += blockDim.x) {
        const unsigned bits = selected[w];
        mask[row * words + w] = bits;
        if (bits) { lo = min(lo, w * 32); hi = max(hi, min(pool, (w + 1) * 32) - 1); }
    }
    __shared__ int scratch[kThreads / 32];
    lo = block_reduce(lo, pool, scratch, [] __device__(int a, int b) { return min(a,b); });
    hi = block_reduce(hi, -1, scratch, [] __device__(int a, int b) { return max(a,b); });
    if (!tid) {
        int* band = bands + 1 + 3 * (row / kQueryBand);
        // bands starts at zero; encode the lower bound as distance from pool.
        atomicMax(band, pool - lo);
        atomicMax(band + 1, hi);
        if (!bad) { atomicAdd(band + 2, count); }
    }
}

// Dense PV would propagate zero times an unselected NaN. Keep exceptional
// or potentially overflowing values on the original indexed implementation.
__device__ inline bool invalid_value(uint16_t x) { return (x & 0x7fff) > 0x4780; }

__device__ inline bool invalid_value(uint4 x) {
    // After clearing sign bits, adding 0x387f sets bit 15 exactly when
    // magnitude > 0x4780. The two BF16 lanes cannot carry into each other.
    const unsigned a = (x.x & 0x7fff7fffU) + 0x387f387fU;
    const unsigned b = (x.y & 0x7fff7fffU) + 0x387f387fU;
    const unsigned c = (x.z & 0x7fff7fffU) + 0x387f387fU;
    const unsigned d = (x.w & 0x7fff7fffU) + 0x387f387fU;
    return (a | b | c | d) & 0x80008000U;
}

template<class T>
__global__ void validate_forward_values(const T* q, const T* k, const T* v,
                                        int64_t qn, int64_t kn, int* invalid) {
    bool bad = false;
    for (int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < qn || i < kn; i += gridDim.x * blockDim.x) {
        if (i < qn) { bad |= invalid_value(q[i]); }
        if (i < kn) { bad |= invalid_value(k[i]) | invalid_value(v[i]); }
    }
    if (__syncthreads_or(bad) && !threadIdx.x) { atomicExch(invalid, 1); }
}

template<int MaxKeys>
__global__ void physical_band_softmax(const float* scores, const unsigned* mask, cutlass::bfloat16_t* parts, float* lse, int rows, int group,
                                      int first, int base, int keys, int total, int words) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int query = first + (row / group) % rows;
    const int head = (row / (rows * group)) * group + row % group;
    // One block normalizes a whole row. All key addresses in this launch lie
    // in the physical band, but only the bits in this query's mask participate.
    const int offset = row * keys;
    // The physical boundaries are multiples of 16. Coalesce four FP32 scores
    // per lane, reuse the membership word, and pack four BF16 stores at once.
    constexpr int tiles = MaxKeys / (kThreads * 4);
    float values[tiles][4];
    float biggest = -INFINITY;
    #pragma unroll
    for (int j = 0; j < tiles; ++j) {
        const int col = (j * kThreads + tid) * 4;
        float4 x = {0.f, 0.f, 0.f, 0.f};
        unsigned selected = 0;
        if (col < keys) {
            x = *reinterpret_cast<const float4*>(scores + offset + col);
            const int key = base + col;
            selected = mask[query * words + key / 32] >> (key % 32);
        }
        const float loaded[4] = {x.x, x.y, x.z, x.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            values[j][k] = (selected & (1u << k)) ? loaded[k] * 0.0625f : -INFINITY;
            biggest = fmaxf(biggest, values[j][k]);
        }
    }
    __shared__ float scratch[kThreads / 32], shared_max, shared_sum;
    biggest = block_reduce(biggest, -float(INFINITY), scratch,
                           [] __device__(float a, float b) { return fmaxf(a,b); });
    if (!tid) { shared_max = biggest; }
    __syncthreads();
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < tiles; ++j) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            values[j][k] = __expf(values[j][k] - shared_max);
            sum += values[j][k];
        }
    }
    sum = block_reduce(sum, 0.f, scratch, [] __device__(float a, float b) { return a+b; });
    if (!tid) {
        shared_sum = sum;
        lse[head * total + query] = shared_max + __logf(sum);
    }
    __syncthreads();
    const float inv = 1.f / shared_sum;
    #pragma unroll
    for (int j = 0; j < tiles; ++j) {
        const int col = (j * kThreads + tid) * 4;
        if (col < keys) {
            unsigned hi[4], lo[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float p = values[j][k] * inv;
                const cutlass::bfloat16_t high(p), low(p - float(high));
                hi[k] = high.raw();
                lo[k] = low.raw();
            }
            *reinterpret_cast<uint2*>(parts + 2 * offset + col) =
                make_uint2(hi[0] | (hi[1] << 16), hi[2] | (hi[3] << 16));
            *reinterpret_cast<uint2*>(parts + 2 * offset + keys + col) =
                make_uint2(lo[0] | (lo[1] << 16), lo[2] | (lo[3] << 16));
        }
    }
}
// Each block consumes the two adjacent FP32 PV rows and writes the final
// BF16 vector directly in [query, head, dim] order.
__global__ void store_pv(const float* partials, cutlass::bfloat16_t* out, int rows, int group, int64_t row_stride) {
    const int r = blockIdx.x, lane = threadIdx.x;
    const int query = r / group % rows;
    const int head = (r / (rows * group)) * group + r % group;
    const auto high = partials[(r * 2) * 256 + lane];
    const auto low = partials[(r * 2 + 1) * 256 + lane];
    out[query * row_stride + head * 256 + lane] = cutlass::bfloat16_t(high + low);
}

// Only a full, single-document causal window has a dense local equivalent.
// In particular, equal min/max indices do not rule out duplicates or holes.
__global__ void check_causal_band_kernel(Flash_fwd_params p, int* mismatch) {
    int const row = blockIdx.x;
    int const first = max(0, row + 1 - p.seqlen_k);
    bool bad = row == 0 && (p.cu_seqlens_q[0] != 0 || p.cu_seqlens_q[1] != p.total_q
                            || p.seqused_k[0] != p.total_q);
    auto const* indices = p.page_table + int64_t(row) * p.page_table_batch_stride;
    for (int j = threadIdx.x; j < p.seqlen_k; j += blockDim.x) {
        bad |= indices[j] != (j <= row ? first + j : -1);
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { atomicExch(mismatch, 1); }
}
} // namespace

void check_causal_band(Flash_fwd_params const& p, int* mismatch, hggcStream_t stream) {
    check_causal_band_kernel<<<p.total_q, kThreads, 0, stream>>>(p, mismatch);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void store_forward_band(const float* partials, void* out, int rows, int heads, int group,
                        int64_t row_stride, hggcStream_t stream) {
    store_pv<<<rows * heads, 256, 0, stream>>>(partials, static_cast<cutlass::bfloat16_t*>(out), rows, group, row_stride);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prepare_forward_bands(const int* table, int64_t stride, const int* lengths, const int* cu_q,
                           const void* q, const void* k, const void* v, int64_t q_elements, int64_t kv_elements,
                           unsigned* mask, int* bands, int rows, int pool, int width, hggcStream_t stream) {
    build_band_mask<<<rows,kThreads,0,stream>>>(table,stride,lengths,cu_q,mask,bands,rows,pool,width);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // D256 guarantees whole vectors, but a contiguous view can start unaligned.
    const auto addresses = reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k) |
                           reinterpret_cast<uintptr_t>(v);
    if (addresses % alignof(uint4) == 0) {
        validate_forward_values<<<512,kThreads,0,stream>>>(static_cast<const uint4*>(q),
            static_cast<const uint4*>(k),static_cast<const uint4*>(v),q_elements/8,kv_elements/8,bands);
    } else {
        validate_forward_values<<<512,kThreads,0,stream>>>(static_cast<const uint16_t*>(q),
            static_cast<const uint16_t*>(k),static_cast<const uint16_t*>(v),q_elements,kv_elements,bands);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void band_softmax(const float* scores, const unsigned* mask, void* probability_parts, float* lse,
                  int rows, int group, int heads, int first, int key_base, int keys, int total,
                  int words, hggcStream_t stream) {
    auto launch = [&](auto capacity) {
        physical_band_softmax<decltype(capacity)::value><<<rows*heads,kThreads,0,stream>>>(scores,mask,
            static_cast<cutlass::bfloat16_t*>(probability_parts),lse,
            rows,group,first,key_base,keys,total,words);
    };
    if (keys <= 2048) { launch(std::integral_constant<int,2048>{}); }
    else if (keys <= 4096) { launch(std::integral_constant<int,4096>{}); }
    else if (keys <= 8192) { launch(std::integral_constant<int,8192>{}); }
    else { launch(std::integral_constant<int,kMaxPool>{}); }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace qsa
