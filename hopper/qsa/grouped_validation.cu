// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "grouped_backward.h"
#include "dispatch.h"
#include <c10/cuda/CUDAException.h>

namespace qsa {
namespace {
// Apply the indexed kernel's bottom-right causal alignment per segment.
// The physical IDs are already in gathered-pool coordinates. Only the
// number of live sparse slots changes, never the IDs themselves.
__global__ void expand_segments(Flash_bwd_params p, int* offsets, int* counts, int* invalid) {
    int const row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= p.total_q) { return; }
    // One writer per row even if malformed offsets overlap. There are fewer
    // segments than queries, so the same grid can validate every segment.
    int const* cu = p.cu_seqlens_q;
    if (row < p.b) {
        int const begin = cu[row], end = cu[row + 1], cache = p.seqused_k[row];
        if (begin < 0 || end <= begin || end > p.total_q || end - begin > p.seqlen_q ||
            (row == 0 && begin != 0) || (row == p.b - 1 && end != p.total_q) ||
            cache < end - begin || cache > p.num_pages * p.page_size) {
            atomicExch(invalid, 1);
        }
    }
    int lo = 0, hi = p.b;
    while (lo + 1 < hi) {
        int const mid = (lo + hi) / 2;
        if (cu[mid] <= row) { lo = mid; } else { hi = mid; }
    }
    int64_t const visible = int64_t(p.seqused_k[lo]) - cu[lo + 1] + row + 1;
    counts[row] = visible <= 0 ? 0 : visible > p.seqlen_k ? p.seqlen_k : int(visible);
    offsets[row] = row;
    if (row == 0) { offsets[p.total_q] = p.total_q; }
}

// A full causal sequence has min(row + 1, topk) selected entries. Ignore
// padding. A repeated key could give the same private plane multiple writers.
__global__ void check_grouped_sequence(Flash_bwd_params p, int* invalid, int* bounds) {
    int const row = blockIdx.x;
    int const pool = p.num_pages * p.page_size;  // Bounded by the group dispatch.
    bool const singletons = p.seqlen_q == 1;
    int const seq = singletons ? row : 0;
    int const cache = p.seqused_k[seq];
    bool bad = singletons
        ? (p.cu_seqlens_q[row] != row || p.cu_seqlens_q[row + 1] != row + 1 || cache <= 0)
        : (cache != p.total_q || p.cu_seqlens_q[0] != 0 || p.cu_seqlens_q[1] != p.total_q);
    int const count = min(singletons ? cache : row + 1, p.seqlen_k);
    auto const* indices = p.page_table + int64_t(row) * p.page_table_batch_stride;
    // A single window needs only a 1 KiB bitmap. Check uniqueness and
    // bounds together in one pass, including for unordered prefixes.
    bool unordered = false;
    if (bounds) {
        for (int j = threadIdx.x; j < count; j += blockDim.x) {
            int const t = indices[j];
            bad |= unsigned(t) >= unsigned(pool);
            unordered |= j && indices[j - 1] >= t;
        }
    }
    // A strictly increasing prefix is already unique. For other orders use
    // one bit per physical key (at most 32 KiB per CTA) without sorting.
    // The group compactor enumerates its bitmap in physical KV order.
    if (!bounds || __syncthreads_or(unordered)) {
        extern __shared__ unsigned seen[];
        __shared__ int lower, upper;
        if (threadIdx.x == 0) { lower = pool; upper = -1; }
        for (int w = threadIdx.x; w < (pool + 31) / 32; w += blockDim.x) { seen[w] = 0; }
        __syncthreads();
        int lo = pool, hi = -1;
        for (int j = threadIdx.x; j < count; j += blockDim.x) {
            int const t = indices[j];
            if (unsigned(t) >= unsigned(pool)) { bad = true; continue; }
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
            bounds[2LL * row] = lower;
            bounds[2LL * row + 1] = upper;
        }
    } else if (bounds && threadIdx.x == 0 && count > 0) {
        bounds[2LL * row] = indices[0];
        bounds[2LL * row + 1] = indices[count - 1];
    }
    // Grouped products can read operands from other queries in a masked
    // column. Keep exceptional values on the original indexed path.
    for (int h = threadIdx.x; h < p.h; h += blockDim.x) {
        bad |= !isfinite(static_cast<float const*>(p.softmax_lse_ptr)[int64_t(h) * p.total_q + row]);
    }
    auto finite_row = [&](void const* ptr, int heads, int64_t index) {
        auto const* data = static_cast<uint16_t const*>(ptr) + index * heads * kDim;
        for (int64_t j = threadIdx.x * 8; j < int64_t(heads) * kDim; j += blockDim.x * 8) {
            // BF16 Inf/NaN magnitudes start at 0x7f80. Clearing the sign
            // leaves room for a lane-local add without a carry between halves.
            // A contiguous tensor can still have a misaligned storage offset.
            unsigned bits[4];
            if ((reinterpret_cast<uintptr_t>(data) & 15) == 0) {
                uint4 const val = *reinterpret_cast<uint4 const*>(data + j);
                __builtin_memcpy(bits, &val, sizeof(bits));
            } else {
                __builtin_memcpy(bits, data + j, sizeof(bits));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                bad |= (((bits[i] & 0x7fff7fffu) + 0x00800080u) & 0x80008000u) != 0;
            }
        }
    };
    finite_row(p.q_ptr, p.h, row);
    finite_row(p.o_ptr, p.h, row);
    finite_row(p.do_ptr, p.h, row);
    // The grid has one CTA per query. Cover the KV pool independently.
    for (int64_t kv = row; kv < pool; kv += p.total_q) {
        finite_row(p.k_ptr, p.h_k, kv);
        finite_row(p.v_ptr, p.h_k, kv);
    }
    if (__syncthreads_or(bad) && threadIdx.x == 0) { atomicExch(invalid, 1); }
}

} // namespace

void expand_causal_prefixes(Flash_bwd_params& p, int* storage, int* invalid, hggcStream_t stream) {
    int* counts = storage + p.total_q + 1;
    expand_segments<<<(p.total_q + 255) / 256, 256, 0, stream>>>(p, storage, counts, invalid);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    p.cu_seqlens_q = storage;
    p.seqused_k = counts;
    p.b = p.total_q;
    p.seqlen_q = 1;
}

void validate_grouped_sequence(Flash_bwd_params const& p, int* invalid, int* bounds, hggcStream_t stream) {
    int const pool = p.num_pages * p.page_size;
    int const bytes = ((pool + 31) / 32) * sizeof(unsigned);
    check_grouped_sequence<<<p.total_q, 256, bytes, stream>>>(p, invalid, bounds);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace qsa
