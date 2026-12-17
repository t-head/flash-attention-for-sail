// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "physical_backward_kernels.h"
#include "dispatch.h"
#include <cutlass/bfloat16.h>
#include <c10/cuda/CUDAException.h>

namespace qsa {
namespace {
// Convert indexed prefixes to bitmaps once for all query heads. Repeated keys
// have multiplicity in QSA; defer those requests to the indexed implementation.
__global__ void build_physical_mask(const int* table, int64_t stride, const int* lengths,
                                    const int* cu_q, const float* lse, unsigned* mask, int* invalid, int heads) {
    const int row = blockIdx.x, lane = threadIdx.x;
    __shared__ unsigned selected[kWords];
    selected[lane] = 0;
    __syncthreads();
    const int n = lengths[row];
    bool bad = cu_q[row] != row || cu_q[row + 1] != row + 1 || n < 0 || n > kWidth;
    for (int64_t head = lane; head < heads && n > 0; head += blockDim.x) {
        if (!isfinite(lse[head * kSequence + row])) { bad = true; }
    }
    for (int col = lane; col < n && col < kWidth; col += blockDim.x) {
        const int token = table[row * stride + col];
        if (unsigned(token) <= unsigned(row)) {
            const unsigned bit = 1u << (token % 32);
            if (atomicOr(&selected[token / 32], bit) & bit) { bad = true; }
        } else { bad = true; }
    }
    if (__syncthreads_or(bad) && lane == 0) { atomicExch(invalid, 1); }
    mask[row * kWords + lane] = selected[lane];
}

// Each warp checks one contiguous head and computes its FP32 softmax derivative
// correction while the BF16 output and dO are already in registers.
__global__ void checked_delta(const uint16_t* q, const uint16_t* grad, const uint16_t* out,
                              const uint16_t* k, const uint16_t* v, float* delta, int* invalid) {
    const int64_t row = int64_t(blockIdx.x) * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int64_t kv_rows = int64_t(gridDim.x) * 4 / kGroup;
    float sum = 0.f;
    bool bad = false;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int64_t i = row * kDim + lane + 32 * j;
        const unsigned g = grad[i], o = out[i];
        bad |= (q[i] & 0x7fff) > 0x4780 || (g & 0x7fff) > 0x4780 || (o & 0x7fff) > 0x4780;
        if (row < kv_rows) { bad |= (k[i] & 0x7fff) > 0x4780 || (v[i] & 0x7fff) > 0x4780; }
        sum += __uint_as_float(g << 16) * __uint_as_float(o << 16);
    }
    #pragma unroll
    for (int step = 16; step > 0; step /= 2) { sum += __shfl_down_sync(0xffffffff, sum, step); }
    if (!lane) { delta[row] = sum; }
    if (__syncthreads_or(bad) && !threadIdx.x) { atomicExch(invalid, 1); }
}

// Dense products also read unselected tokens. Fall back if an exceptional value
// could propagate through a zero coefficient or overflow an intermediate.
__global__ void check_operands(const uint16_t* a, const uint16_t* b, const uint16_t* c,
                               const uint16_t* k, const uint16_t* v, int* invalid, int heads) {
    const int qsize = kSequence * heads * kDim, ksize = qsize / kGroup;
    bool bad = false;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < qsize; i += gridDim.x * blockDim.x) {
        const unsigned largest = max(max(a[i] & 0x7fff, b[i] & 0x7fff), c[i] & 0x7fff);
        bad |= largest > 0x4780;  // |value| > 65536, Inf or NaN
        if (i < ksize) { bad |= (k[i] & 0x7fff) > 0x4780 || (v[i] & 0x7fff) > 0x4780; }
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { atomicExch(invalid, 1); }
}

// A full causal sequence has min(row + 1, topk) selected entries. Ignore
// padding. A repeated key could give the same private plane multiple writers.
__global__ void check_grouped_sequence(Flash_bwd_params p, int* invalid, int* bounds) {
    int const row = blockIdx.x;
    bool const singletons = p.seqlen_q == 1;
    int const seq = singletons ? row : 0;
    int const cache = p.seqused_k[seq];
    bool bad = singletons
        ? (p.cu_seqlens_q[row] != row || p.cu_seqlens_q[row + 1] != row + 1 || cache <= 0)
        : (cache != p.total_q || p.cu_seqlens_q[0] != 0 || p.cu_seqlens_q[1] != p.total_q);
    int const count = min(singletons ? cache : row + 1, p.seqlen_k);
    auto const* indices = p.page_table + int64_t(row) * p.page_table_batch_stride;
    bool unordered = false;
    bool not_band = singletons;
    for (int j = threadIdx.x; j < count; j += blockDim.x) {
        int const t = indices[j];
        bad |= unsigned(t) >= unsigned(p.total_q);
        unordered |= j && indices[j - 1] >= t;
        if (!p.deterministic) { not_band |= t != row + 1 - count + j; }
    }
    // A strictly increasing prefix is already unique. For other orders use
    // one bit per physical key (at most 8 KiB per CTA) without sorting.
    // The group compactor enumerates its bitmap in physical KV order.
    if (__syncthreads_or(unordered)) {
        extern __shared__ unsigned seen[];
        __shared__ int lower, upper;
        if (threadIdx.x == 0) { lower = p.total_q; upper = -1; }
        for (int w = threadIdx.x; w < (p.total_q + 31) / 32; w += blockDim.x) { seen[w] = 0; }
        __syncthreads();
        int lo = p.total_q, hi = -1;
        for (int j = threadIdx.x; j < count; j += blockDim.x) {
            int const t = indices[j];
            if (unsigned(t) >= unsigned(p.total_q)) { continue; }
            unsigned const bit = 1u << (t % 32);
            bad |= (atomicOr(&seen[t / 32], bit) & bit) != 0;
            lo = min(lo, t);
            hi = max(hi, t);
        }
        if (bounds && hi >= 0) {
            atomicMin(&lower, lo);
            atomicMax(&upper, hi);
        }
        __syncthreads();
        if (bounds && threadIdx.x == 0) {
            bounds[2 * row] = lower;
            bounds[2 * row + 1] = upper;
        }
    } else if (bounds && threadIdx.x == 0 && count > 0) {
        bounds[2 * row] = indices[0];
        bounds[2 * row + 1] = indices[count - 1];
    }
    // Grouped products can read operands from other queries in a masked
    // column. Keep exceptional values on the original indexed path.
    for (int h = threadIdx.x; h < p.h; h += blockDim.x) {
        bad |= !isfinite(static_cast<float const*>(p.softmax_lse_ptr)[int64_t(h) * p.total_q + row]);
    }
    auto finite_row = [&](void const* ptr, int heads) {
        auto const* data = static_cast<uint16_t const*>(ptr) + int64_t(row) * heads * kDim;
        for (int64_t j = threadIdx.x * 8; j < int64_t(heads) * kDim; j += blockDim.x * 8) {
            uint16_t bits[8];
            __builtin_memcpy(bits, data + j, sizeof(bits));
#pragma unroll
            for (int i = 0; i < 8; ++i) { bad |= (bits[i] & 0x7f80) == 0x7f80; }  // BF16 Inf or NaN
        }
    };
    finite_row(p.q_ptr, p.h);
    finite_row(p.o_ptr, p.h);
    finite_row(p.do_ptr, p.h);
    finite_row(p.k_ptr, p.h_k);
    finite_row(p.v_ptr, p.h_k);
    if (!p.deterministic && __syncthreads_or(not_band) && threadIdx.x == 0) { atomicOr(reinterpret_cast<unsigned*>(invalid), 2u); }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { atomicOr(reinterpret_cast<unsigned*>(invalid), 1u); }
}

// In each stripe the GEMM row is (KV head, query, head within GQA group).
// Reuse the original sparse forward's LSE and output. A singleton has P=1, dS=0.
__global__ void stripe_weights(const float4* scores, const float4* dp, const unsigned* mask,
                               const float* lse, const float* delta, const int* lengths,
                               cutlass::bfloat16_t* prob, cutlass::bfloat16_t* ds,
                               int first, int rows, float scale, int heads) {
    const int row = blockIdx.x;
    const int query = first + (row / kGroup) % rows;
    const int head = (row / (rows * kGroup)) * kGroup + row % kGroup;
    const int col = threadIdx.x * 4;
    const int i = row * kStripe + col;
    const unsigned bits = mask[query * kWords + (first + col) / 32] >> (col % 32);
    const float4 s = scores[i / 4], d = dp[i / 4];
    const float score_values[] = {s.x, s.y, s.z, s.w};
    const float grad_values[] = {d.x, d.y, d.z, d.w};
    const float norm = lse[head * kSequence + query], sum = delta[query * heads + head];
    const int n = lengths[query];
    unsigned p4[4], ds4[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const bool selected = bits & (1u << j);
        const float p = !selected ? 0.f : (n == 1 ? 1.f : expf(score_values[j] * scale - norm));
        p4[j] = cutlass::bfloat16_t(p).raw();
        ds4[j] = cutlass::bfloat16_t(selected && n > 1 ? p * (grad_values[j] - sum) : 0.f).raw();
    }
    reinterpret_cast<uint2*>(prob)[i/4] = make_uint2(p4[0] | (p4[1] << 16), p4[2] | (p4[3] << 16));
    reinterpret_cast<uint2*>(ds)[i/4] = make_uint2(ds4[0] | (ds4[1] << 16), ds4[2] | (ds4[3] << 16));
}
} // namespace

void prepare_mask(const int* table, int64_t stride, const int* lengths, const int* cu_q,
                  const float* lse, unsigned* words, int* invalid, int heads, hggcStream_t stream) {
    build_physical_mask<<<kSequence,kWords,0,stream>>>(table,stride,lengths,cu_q,lse,words,invalid,heads);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void prepare_checked_delta(const void* q, const void* grad, const void* out, const void* k,
                           const void* v, float* delta, int* invalid, int heads, hggcStream_t stream) {
    checked_delta<<<int64_t(kSequence)*heads/4,128,0,stream>>>(static_cast<const uint16_t*>(q),
        static_cast<const uint16_t*>(grad),static_cast<const uint16_t*>(out),static_cast<const uint16_t*>(k),
        static_cast<const uint16_t*>(v),delta,invalid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void validate_grouped_sequence(Flash_bwd_params const& p, int* invalid, int* bounds, hggcStream_t stream) {
    int const bytes = ((p.total_q + 31) / 32) * sizeof(unsigned);
    check_grouped_sequence<<<p.total_q, 256, bytes, stream>>>(p, invalid, bounds);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void validate_operands(const void* q, const void* grad, const void* out, const void* k,
                       const void* v, int* invalid, int heads, hggcStream_t stream) {
    check_operands<<<512,256,0,stream>>>(static_cast<const uint16_t*>(q),static_cast<const uint16_t*>(grad),
        static_cast<const uint16_t*>(out),static_cast<const uint16_t*>(k),static_cast<const uint16_t*>(v),invalid,heads);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void materialize_weights(const void* score, const void* dp, const unsigned* words, const float* lse,
                         const float* delta, const int* lengths, void* prob, void* ds,
                         int first, int rows, float scale, int heads, hggcStream_t stream) {
    stripe_weights<<<rows*heads,kStripe/4,0,stream>>>(static_cast<const float4*>(score),static_cast<const float4*>(dp),
        words,lse,delta,lengths,static_cast<cutlass::bfloat16_t*>(prob),static_cast<cutlass::bfloat16_t*>(ds),
        first,rows,scale,heads);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
} // namespace qsa
