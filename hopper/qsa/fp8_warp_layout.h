// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#include "qsa/dispatch.h"

inline bool qsa_fp8_short_selector(Flash_fwd_params const& p) {
    return p.seqlen_k >= 2048 && p.seqlen_k <= 2051;
}

// Shared by automatic split selection, forward and the split merge.
inline bool qsa_fp8_warp_strides(Flash_fwd_params const& p) {
    return qsa_fp8_uses_tuned_layout(p) &&
        p.k_head_stride == 256 && p.v_head_stride == 256 &&
        p.k_row_stride == p.h_k * 256 &&
        p.q_head_stride == 256 &&
        p.o_head_stride == 256 && p.q_row_stride == p.h * 256 && p.o_row_stride == p.h * 256 &&
        !p.seqused_q && !p.kv_batch_idx && p.num_pages <= 0x7fffffff / 64 &&
        reinterpret_cast<uintptr_t>(p.q_ptr) % 16 == 0 &&
        reinterpret_cast<uintptr_t>(p.o_ptr) % alignof(uint2) == 0;
}

inline bool qsa_fp8_uses_warp_layout(Flash_fwd_params const& p, bool allow_small_pages = false) {
    return ((p.h == 24 && p.h_k == 2) ||
            (p.h == 6 && p.h_k == 1 && qsa_fp8_short_selector(p))) &&
        (p.page_size == 64 || (allow_small_pages && p.page_size == 16)) &&
        qsa_fp8_warp_strides(p);
}

inline bool qsa_fp8_compact_grid(Flash_fwd_params const& p) {
    return p.h_k == 1 && (p.h == 8 || p.h == 12) && p.total_q < 512 &&
        p.seqlen_k == 2051 && p.page_size == 64 && qsa_fp8_warp_strides(p);
}

// Four rows often stay within one short request on a large KV pool.
// This is a scheduling hint only. Each CTA verifies its own physical IDs.
inline bool qsa_four_row_groups(Flash_fwd_params const& p) {
    return p.total_q % 4 == 0 && p.num_pages >= 4LL * p.total_q;
}

// Evenly partitioned pools can hold four-query requests. This hint
// changes the grouping only. Reuse still requires exact physical IDs.
inline bool qsa_aligned_groups(Flash_fwd_params const& p) {
    return p.total_q >= 4 && qsa_four_row_groups(p) && p.num_pages % (p.total_q / 4) == 0;
}

inline bool qsa_fp8_gqa16(Flash_fwd_params const& p) {
    return p.h == 16LL * p.h_k && (p.h_k == 1 || p.h_k == 2 || p.h_k == 4);
}

// Large batches with little history can contain many short, independent
// prompts. Reuse the Union planner's on-device probe for those layouts.
inline bool qsa_probe_prompt_groups(Flash_fwd_params const& p) {
    return p.total_q >= 3072 && p.page_size == 64 && p.seqlen_k == 2051 &&
        p.num_pages * 64LL <= 2LL * p.total_q &&
        ((p.h == 12 && p.h_k == 1) || qsa_fp8_gqa16(p)) &&
        qsa_fp8_warp_strides(p);
}

// A flat table already supplies one physical list per row. Bypass the general
// Union planner only when the prefix kernel can check those lists directly.
inline bool qsa_fp8_flat_prompt(Flash_fwd_params const& p, int64_t capacity, bool four_queries) {
    bool const single_kv = p.h_k == 1 && (p.h == 3 || p.h == 8 || p.h == 12);
    bool const group16 = qsa_fp8_gqa16(p);
    if (!(single_kv || group16 || four_queries) || p.page_size != 64 || p.seqlen_k != 2051 ||
        int64_t(p.total_q) * p.h_k < 192 || int64_t(p.num_pages) * p.h_k > (1 << 18) ||
        !qsa_fp8_warp_strides(p) || qsa_probe_prompt_groups(p)) return false;

    // Large groups or four-row windows over triples often cross request
    // boundaries. A large batch can amortize the general planner instead.
    int64_t const rows = p.total_q;
    bool const long_group = p.h == 3 || p.h == 8;
    bool const triples = (group16 || p.h == 12) && rows % 3 == 0;
    bool const short_batches = rows * p.h_k >= 2048 && capacity <= 768 * rows &&
        ((long_group && capacity >= 256 * rows) || (triples && capacity > 512 * rows));
    // Multiple KV heads fill the device at smaller prompt sizes.
    bool const compact_pool = rows >= 1536 && capacity <= 4096 &&
        (p.h_k == 4 || (group16 && p.h_k == 2 && capacity > 2048 && capacity <= 3072));
    return !short_batches && !compact_pool;
}

// Only the flat 64-token layout uses this planner. A full pool of
// independent decode lists cannot amortize the additional grids. Leave
// the fused H6 short-list kernel in charge of its own plan and fallback.
__host__ __device__ inline bool qsa_flat_prefix_shape(Flash_fwd_params const& p) {
    if (p.seqlen_k != 2051 || p.total_q <= 128 || p.num_pages <= 2048 / 64 ||
        p.num_pages > (1 << 17)) return false;
    // Without space for prior tokens, compact prompts use the original
    // masked Union path and avoid issuing empty prefix and tail grids.
    if (p.num_pages <= 8192 / 64 && p.num_pages * 64 <= p.total_q) return false;
    if (p.h == 6 && p.total_q >= 1024 && p.total_q <= 2 * 39 * 14) return false;
    return p.total_q > 512 || p.num_pages < p.total_q * (2048 / 64);
}

// Paged prompts with a compact physical pool can share one CTA even
// before a separate Union planner amortizes its grid and workspace.
inline bool qsa_small_prompt(Flash_fwd_params const& p) {
    return p.seqlen_k == 2051 && p.total_q >= 192 && p.total_q <= 512 &&
        p.num_pages > 4 && p.num_pages < 32 && p.num_pages * 64 > p.total_q;
}

// Large single-split rows use a plan allocated by the tensor API.
// If the plan is unavailable, leave these rows to the original FA3 path.
inline bool qsa_fp8_union_shape(Flash_fwd_params const& p) {
    return p.num_splits == 1 &&
        (qsa_small_prompt(p) || (p.total_q > 512 && qsa_fp8_short_selector(p)) || qsa_flat_prefix_shape(p));
}

#ifdef FLASHATTENTION_QSA_FP8
namespace qsa {
// A single KV head serves a fixed group of query heads. Pack up to
// four 16-row MMA tiles per prefix CTA, keeping complete queries together.
template<int Heads> struct PrefixLayout {
    static constexpr int KV = Heads == 64 ? 4 : Heads == 24 || Heads == 32 ? 2 : 1;
    static constexpr int Group = Heads / KV;
    static constexpr int Rows = Group == 3 ? 20 : 64 / Group;
    static constexpr int QueryRows = Group <= 8 ? 8 : Group;
};

struct PagedOutput {
    void *q;
    float *scale, *unit;
    int *table, *lengths, *cu;
};
int fp8_paged_parts(int blocks, int width, int heads);
int fp8_verify_parts(int rows, int queries);
void run_fp8_verify(Flash_fwd_params &params, int const *row, int const *req, int const *length,
                    int const *slots, int stride, int context, int pool, hggcStream_t stream,
                    PagedOutput const *prepared);

constexpr int UnionTag = 4096;
constexpr int UnionPages = 256;

// Restart five-row groups on aligned prefill chunks. This avoids sending
// boundary windows from disjoint requests to the single-row kernel.
// No request length is assumed. The planner still verifies every group.
constexpr int UnionChunk = 1024;
constexpr int GroupsPerChunk = (UnionChunk + 4) / 5;
constexpr int ChunkPadding = GroupsPerChunk * 5 - UnionChunk;
template<int B> __host__ __device__ constexpr int union_group(int row) {
    return (row + (B == 5 ? (row / UnionChunk) * ChunkPadding : 0)) / B;
}

// One base address and five membership masks per 32-slot segment.
constexpr int UnionSegments = 128;
constexpr int UnionWords = 6 * UnionSegments;
constexpr int UnionLargePages = 4096;
inline bool can_pack_union(Flash_fwd_params const& p) {
    return p.num_pages >= 32 && p.num_pages <= UnionLargePages;
}

// The allocation and launch must agree on grouping, including padding
// for a partial group at each chunk boundary.
inline bool use_ten_rows(Flash_fwd_params const& p) {
    return p.h == 6 && !can_pack_union(p);
}
inline int union_groups(Flash_fwd_params const& p) {
    return 1 + (use_ten_rows(p) ? union_group<10>(p.total_q - 1) : union_group<5>(p.total_q - 1));
}
} // namespace qsa

void run_qsa_flat_prefix(Flash_fwd_params const& p, int* plan, hggcStream_t stream, int const* enabled = nullptr,
                         int const* any_fallback = nullptr, int const* lengths = nullptr);
void run_qsa_fp8_prompt(Flash_fwd_params const& p, int *plan, hggcStream_t stream, bool four_rows = false);
void run_qsa_fp8_union_fallback(Flash_fwd_params const& p, hggcStream_t stream);
void run_qsa_fp8_union(Flash_fwd_params& p, int* plan, hggcStream_t stream);
bool run_qsa_fp8_warp_merge(Flash_fwd_params const& p, hggcStream_t stream);
#endif
