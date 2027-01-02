// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#include "flash_fwd_launch_template.h"
#include "named_barrier.hpp"
#include "qsa/union_launch.h"
#include <cooperative_groups.h>
#include <climits>
#include <type_traits>

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_PACKGQA) && !defined(FA3_HLLM_BUILD)
namespace qsa_pipeline {

constexpr int Threads = 512;
constexpr int PrefixRows = 64;
constexpr int Warps = Threads / 32;
constexpr int SetWarps = Warps;
constexpr int Chunk = flash::QsaUnionWorkspaceLayout::chunk_queries;
constexpr int SetSplits = flash::QsaUnionWorkspaceLayout::set_splits;
constexpr int SetRows = Chunk / SetSplits;
constexpr int Descriptor = 7;
constexpr int Sm80CausalBlockM = 64;

__device__ __forceinline__ int masked_block_m(bool is_e4m3, int h, int h_k, bool has_masked) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    (void)is_e4m3; (void)h; (void)h_k; (void)has_masked;
    return Sm80CausalBlockM;
#else
    bool const use_m64 = is_e4m3 || (h_k > 0 && (has_masked
        ? (h == 16 * h_k || h == 12 * h_k)
        : (h <= 16 * h_k)));
    return use_m64 ? 64 : 256;
#endif
}

__host__ __device__ __forceinline__ bool short_dense_work(int total_q, int h, int h_k) {
    return h == 16 * h_k ? total_q >= 256
        : h <= 12 * h_k && int64_t(total_q) * (h / h_k) >= 256 * 24;
}

struct MaskedParams {
    int total_q, num_pages, page_size, h, h_k;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    int num_sm;
#endif
    int64_t page_table_batch_stride;
    int const* page_table;
    bool contiguous, is_e4m3;
    int64_t k_batch_stride, k_row_stride, k_head_stride;
    int64_t v_batch_stride, v_row_stride, v_head_stride;
    void const *k_ptr, *v_ptr;
};

template <int Teams_, int HashCap_, int MaxPartial_>
struct __align__(16) UnionMicroLayout {
    static constexpr int Teams = Teams_;
    // Keep teams warp-aligned. Five teams use 15 of the 16 warps.
    static constexpr int TeamThreads = (Warps / Teams) * 32;
    static constexpr int HashCap = HashCap_;
    static constexpr int MaxPartial = MaxPartial_;
    static constexpr int MaxUnique = 896;
    struct TeamMem {
        uint32_t kv[HashCap];
    };
    TeamMem team_mem[Teams];
    uint16_t partial_mask[Teams][MaxPartial];
    int32_t hist[Teams][64];
    int32_t comm8[Teams][16];
    int32_t tail_tok[Teams][64];
    uint16_t tail_mask[Teams][64];
    int32_t meta[Teams][32];
};

struct __align__(16) UnionMicroSmem {
    static constexpr int BitmapWords = 1024;
    static constexpr int WideQuads = 4864 / 4;  // Matches the ten-row page-table capacity.
    static constexpr int MaxUnique = 896;
    union {
        // Keep a power-of-two mask stride. The four-team layout still
        // fits in the same shared allocation as the five-team layout.
        UnionMicroLayout<4, 2048, 2048> u4;
        UnionMicroLayout<5, 2048, 1024> u5;
        UnionMicroLayout<8, 1024, MaxUnique> u8;
    };
    static_assert(sizeof(u4) <= sizeof(u5) && sizeof(u8) <= sizeof(u5));
};

struct MaskedPreparation {
    MaskedParams params;
    int const* loc;
    int requests, slots;
    int *flags, *selected, *chunk_keys, *fallback, *fallback_q, *routes, *private_counts;
    int *cu_q, *used_q, *used_k, *tiles;
    int *micro_start, *micro_len, *micro_lead, *micro_max, *cand_start, *cand_len;
    int *chunks, *sources, *shared, *descale_grp;
    void *k, *v;
    uint32_t* micro_mask;
    int width, mask_stride, max_mask_words;
    int micro_pt_stride, max_micro_slots, union_max_group;
    int mask_group_words, mask_row_u32;
    int64_t avail_mask_bytes;
    int suffix_meta[84];
    union {
        struct {
            __align__(16) uint8_t seen[Warps][2064];
            int req_loc[257];
            int req_anc[256];
            int req_vis0[256];
            int req_lim[256];
            int req_str[256];
        } vm;
        __align__(16) uint8_t seen[Warps][2064];
        unsigned dense[Warps][64];
        UnionMicroSmem u;
    };
};

template<int HashSize>
struct SharedStorage {
    using SeenType = std::conditional_t<HashSize == 4096, uint8_t, unsigned>;
    static constexpr int SeenSize = HashSize == 4096 ? 2176 : 256;
    union {
        struct {
            int keys[HashSize];
            uint16_t indices[HashSize == 16384 ? 1 : HashSize];
            __align__(16) SeenType seen[SetWarps][SeenSize];
            unsigned common[256];
        } hash;
        __align__(16) int expected[HashSize / 2 + 8];
        struct { unsigned common[256]; int ranks[256]; } reduce;
        MaskedPreparation masked;
    };
    static_assert(sizeof(MaskedPreparation) + 32 <= (HashSize == 4096 ? 65536 : 98304));
    int prefix, hits[2], shared_count, runs, carry;
};

struct Workspace {
    int *flags, *fallback, *routes, *private_counts, *chunks;
    int *cu_q, *cu_k, *used_q, *used_k, *sources, *tiles;
    int *micro_start, *micro_len, *micro_lead, *micro_max, *cand_start, *cand_len;
    int *row_cu, *fallback_q, *selected, *shared, *set_bits, *chunk_keys, *chunk_indices, *private_table;
    int *row_req, *descale_same, *descale_grp;
    void *k, *v, *priv;
    uint32_t* micro_mask;
    float* priv_lse;
    int mask_stride, max_mask_words;
    int micro_pt_stride, max_micro_slots, union_max_group;
    int mask_group_words, mask_row_u32;
    int64_t avail_mask_bytes;
    Workspace(void* buffer, flash::QsaUnionWorkspaceLayout const& l, Flash_fwd_params const& params, int segments, bool long_gqa16) {
        auto* p = static_cast<int*>(buffer);
        auto* b = static_cast<char*>(buffer);
        flags = p + l.valid_offset;
        fallback = p + l.fallback_offset;
        routes = p + l.routes_offset;
        private_counts = p + l.token_offsets_offset;
        chunks = p + l.chunks_offset;
        cu_q = p + l.cu_q_offset;
        cu_k = p + l.cu_k_offset;
        used_q = p + l.used_q_offset;
        used_k = p + l.used_k_offset;
        sources = p + l.sources_offset;
        tiles = p + l.tiles_offset;
        micro_start = p + l.micro_start_offset;
        micro_len = p + l.micro_len_offset;
        micro_lead = p + l.micro_lead_offset;
        micro_max = p + l.micro_max_offset;
        cand_start = p + l.cand_start_offset;
        cand_len = p + l.cand_len_offset;
        row_cu = p + l.row_cu_offset;
        fallback_q = p + l.fallback_q_offset;
        selected = p + l.selected_offset;
        shared = p + l.shared_offset;
        set_bits = p + l.set_bits_offset;
        chunk_keys = p + l.chunk_keys_offset;
        chunk_indices = p + l.chunk_indices_offset;
        private_table = p + l.private_table_offset;
        row_req = p + l.row_req_offset;
        descale_same = p + l.descale_same_offset;
        descale_grp = p + l.descale_grp_offset;
        k = b + l.kv_offset;
        v = b + l.kv_offset + l.kv_bytes;
        priv = b + l.private_offset;
        priv_lse = reinterpret_cast<float*>(b + l.private_lse_offset);
        int const gqa = params.h / params.h_k;
        mask_stride = l.mask_stride(gqa);
        auto const start = (reinterpret_cast<uintptr_t>(chunk_keys + params.total_q + 5LL * segments + 3) + 7) / 8 * 8;
        int64_t const available = reinterpret_cast<uintptr_t>(private_table) - start;
        bool const short_mask = params.seqlen_k >= 64 && short_dense_work(params.total_q, params.h, params.h_k);
        max_mask_words = (params.seqlen_k > 512 || short_mask) && available > 0 ? int(available / 2) : 0;
        union_max_group = params.is_e4m3
            ? ((gqa > 0 && gqa <= 16) ? std::min(10, 64 / gqa) : 1)
            : (long_gqa16 ? 4 : gqa == 16 ? 8 : gqa == 12 ? 5 : gqa == 8 ? 8 : (gqa > 0 && gqa < 8 ? std::min(10, 64 / gqa) : 1));
        int const gqa_cap = params.is_e4m3
            ? (gqa == 16 ? 3584 : gqa == 12 ? 3840 : gqa == 8 ? 4352 : 4864)
            : (long_gqa16 ? 3584 : gqa == 16 ? 4352 : gqa == 12 ? 3840 : gqa == 8 ? 4352 : 4864);
        int const seq_cap = std::min(gqa_cap, union_max_group * ((params.seqlen_k + 63) / 64 * 64));
        micro_pt_stride = std::max(l.kv_width, seq_cap);
        mask_group_words = std::max(1, union_max_group);
        mask_row_u32 = ((micro_pt_stride + 31) / 32) * mask_group_words + 1;
        int64_t const total_kv_bytes = 2LL * l.kv_bytes;
        int64_t const min_aux_bytes = (3LL * params.total_q + 1024LL) * 4LL;
        int64_t const row_bytes = int64_t(micro_pt_stride) * 4LL + int64_t(mask_row_u32) * 4LL;
        int64_t s_est = row_bytes > 0 && total_kv_bytes > 16 ? (total_kv_bytes - 16) / row_bytes : 0;
        if (s_est > params.total_q / 2) { s_est = params.total_q / 2; }
        while (s_est > 0) {
            int64_t const pt_bytes = ((s_est * int64_t(micro_pt_stride) * 4LL + 15) / 16) * 16;
            int64_t const need_mask = std::max(s_est * int64_t(mask_row_u32) * 4LL,
                total_kv_bytes >= min_aux_bytes + int64_t(micro_pt_stride) * 4LL ? min_aux_bytes : 0LL);
            if (pt_bytes + need_mask <= total_kv_bytes) { break; }
            --s_est;
        }
        max_micro_slots = int(std::max<int64_t>(0, s_est));
        int64_t const pt_bytes = ((int64_t(max_micro_slots) * micro_pt_stride * 4LL + 15) / 16) * 16;
        micro_mask = max_micro_slots > 0
            ? reinterpret_cast<uint32_t*>(static_cast<char*>(k) + pt_bytes)
            : nullptr;
        avail_mask_bytes = max_micro_slots > 0 ? total_kv_bytes - pt_bytes : 0;
    }
};

struct MaskedWorkspace {
    int *mask_offsets, *cu_q_masked, *cu_k_masked, *used_q_masked, *used_k_masked, *tiles_masked;
    uint16_t* mask_bits;
    __host__ __device__ MaskedWorkspace(int rows, int requests, int* chunk_keys) {
        mask_offsets = chunk_keys;
        cu_q_masked = mask_offsets + rows;
        cu_k_masked = cu_q_masked + requests + 1;
        used_q_masked = cu_k_masked + requests + 1;
        used_k_masked = used_q_masked + requests;
        tiles_masked = used_k_masked + requests;
        auto const start = (reinterpret_cast<uintptr_t>(tiles_masked + requests + 1) + 7) / 8 * 8;
        mask_bits = reinterpret_cast<uint16_t*>(start);
    }
};

struct PrefixParams {
    int total_q, seqlen_q, seqlen_k, num_pages, page_size;
    int64_t page_table_batch_stride;
    int const *page_table, *cu_seqlens_q;
};

struct PrefixWorkspace {
    int *flags, *fallback, *routes, *private_counts, *chunks, *selected, *chunk_keys, *chunk_indices;
};

__device__ __forceinline__ int load(int const* pointer) {
    return *reinterpret_cast<int const volatile*>(pointer);
}

__host__ __device__ __forceinline__ bool union_has_batch_descale(Flash_fwd_params const& p) {
    return p.is_e4m3 && p.b > 1
        && ((p.q_descale_ptr != nullptr && p.q_descale_batch_stride != 0)
            || (p.k_descale_ptr != nullptr && p.k_descale_batch_stride != 0)
            || (p.v_descale_ptr != nullptr && p.v_descale_batch_stride != 0));
}

__device__ __forceinline__ bool descale_same_at(int const* grp, int row) {
    if (!grp || row <= 0) { return true; }
    return __ldg(grp + row) == __ldg(grp + row - 1);
}

__device__ __forceinline__ bool range_descale_uniform(int const* grp, int begin, int end) {
    if (!grp || end - begin <= 1) { return true; }
    return __ldg(grp + begin) == __ldg(grp + end - 1);
}

__device__ __forceinline__ bool descale_diff_req(Flash_fwd_params const& p, int req_a, int req_b) {
    if (req_a == req_b) { return false; }
    for (int h = 0; h < p.h_k; ++h) {
        if (p.q_descale_ptr && p.q_descale_batch_stride != 0) {
            float const a = __ldg(p.q_descale_ptr + int64_t(req_a) * p.q_descale_batch_stride + int64_t(h) * p.q_descale_head_stride);
            float const b = __ldg(p.q_descale_ptr + int64_t(req_b) * p.q_descale_batch_stride + int64_t(h) * p.q_descale_head_stride);
            if (__float_as_uint(a) != __float_as_uint(b)) { return true; }
        }
        if (p.k_descale_ptr && p.k_descale_batch_stride != 0) {
            float const a = __ldg(p.k_descale_ptr + int64_t(req_a) * p.k_descale_batch_stride + int64_t(h) * p.k_descale_head_stride);
            float const b = __ldg(p.k_descale_ptr + int64_t(req_b) * p.k_descale_batch_stride + int64_t(h) * p.k_descale_head_stride);
            if (__float_as_uint(a) != __float_as_uint(b)) { return true; }
        }
        if (p.v_descale_ptr && p.v_descale_batch_stride != 0) {
            float const a = __ldg(p.v_descale_ptr + int64_t(req_a) * p.v_descale_batch_stride + int64_t(h) * p.v_descale_head_stride);
            float const b = __ldg(p.v_descale_ptr + int64_t(req_b) * p.v_descale_batch_stride + int64_t(h) * p.v_descale_head_stride);
            if (__float_as_uint(a) != __float_as_uint(b)) { return true; }
        }
    }
    return false;
}

__device__ __forceinline__ int location(int const* loc, int request, int rows) {
    return loc ? __ldg(loc + request) : (request == 0 ? 0 : rows);
}

__device__ __forceinline__ int request_for_row(int const* loc, int requests, int row, int rows) {
    int first = 0, last = requests;
    while (last - first > 1) {
        int const middle = (first + last) / 2;
        if (location(loc, middle, rows) <= row) { first = middle; }
        else { last = middle; }
    }
    return first;
}

__device__ __forceinline__ int trim_trailing_invalid(Flash_fwd_params const& p, int row, int sel) {
    int const floor_sel = p.seqlen_k & ~3;
    if (sel > floor_sel) {
        auto const* pt = p.page_table + int64_t(row) * p.page_table_batch_stride;
        while (sel > floor_sel && __ldg(pt + sel - 1) < 0) { --sel; }
    }
    return sel;
}

__device__ __forceinline__ int row_selected_count(Flash_fwd_params const& p, int row) {
    if (p.seqlen_q == 1) { return trim_trailing_invalid(p, row, max(0, min(p.seqlen_k, __ldg(p.seqused_k + row)))); }
    int const request = request_for_row(p.cu_seqlens_q, p.b, row, p.total_q);
    int const begin = __ldg(p.cu_seqlens_q + request), end = __ldg(p.cu_seqlens_q + request + 1);
    int64_t const count = __ldg(p.seqused_k + request);
    int const sel = int(max(int64_t(0), min(int64_t(p.seqlen_k), min(count, count - (end - begin) + row - begin + 1))));
    return trim_trailing_invalid(p, row, sel);
}

__device__ __forceinline__ void init_validate(Flash_fwd_params p, int const* loc, int requests, Workspace w) {
    int const lane = threadIdx.x & 31;
    bool const check_descale = union_has_batch_descale(p);
    auto row_to_req = [&](int r) -> int {
        if (p.seqlen_q == 1) { return r; }
        return p.cu_seqlens_q ? request_for_row(p.cu_seqlens_q, p.b, r, p.total_q) : (r / p.seqlen_q);
    };
    int my_descale_bits = 0;
    bool const fast_req = p.h_k > 0 && p.seqlen_q != 1 && p.b > 0 && p.b <= 32;
    if (fast_req) {
        int const req_end = lane < p.b ? __ldg(p.cu_seqlens_q + lane + 1) : INT_MAX;
        int const req_beg0 = lane == 0 ? __ldg(p.cu_seqlens_q) : 0;
        int const req_sk = lane < p.b ? __ldg(p.seqused_k + lane) : 0;
        int const beg0 = __shfl_sync(0xffffffffu, req_beg0, 0);
        for (int r_base = int(blockIdx.x) * Threads; r_base < p.total_q; r_base += int(gridDim.x) * Threads) {
            int const row = r_base + threadIdx.x;
            int const warp_row = row - lane;
            // Ballots are warp-wide; only boundary warps need a per-lane search.
            int request = min(p.b - 1, __popc(__ballot_sync(0xffffffffu, warp_row >= req_end)));
            int last = min(p.b - 1, __popc(__ballot_sync(0xffffffffu, warp_row + 31 >= req_end)));
            #pragma unroll 1
            for (int span = last - request; span > 0; span >>= 1) {
                int const mid = (request + last) / 2;
                int const mid_end = __shfl_sync(0xffffffffu, req_end, mid);
                if (request < last) {
                    if (row >= mid_end) { request = mid + 1; }
                    else { last = mid; }
                }
            }
            int const prev_end = __shfl_sync(0xffffffffu, req_end, max(0, request - 1));
            int const beg = request == 0 ? beg0 : prev_end;
            int const end = __shfl_sync(0xffffffffu, req_end, request);
            int64_t const cnt = __shfl_sync(0xffffffffu, req_sk, request);
            if (row < p.total_q) {
                int const sel = trim_trailing_invalid(p, row, int(max(int64_t(0), min(int64_t(p.seqlen_k), min(cnt, cnt - (end - beg) + row - beg + 1)))));
                w.fallback[row] = w.selected[row] = sel;
                w.routes[row] = w.private_counts[row] = 0;
                w.row_cu[row] = row;
                w.fallback_q[row] = 1;
                if (check_descale) {
                    w.row_req[row] = request;
                    bool const diff_prev = row > 0 && row == beg && descale_diff_req(p, row_to_req(row - 1), request);
                    w.descale_same[row] = diff_prev ? 1 : 0;
                    if (diff_prev) { my_descale_bits |= 1; }
                    if (loc) {
                        int const r_loc = requests == 1 ? 0 : request_for_row(loc, requests, row, p.total_q);
                        int const ref_row = location(loc, r_loc, p.total_q);
                        if (row > ref_row && descale_diff_req(p, row_to_req(ref_row), request)) { my_descale_bits |= 2; }
                    } else if (diff_prev) {
                        my_descale_bits |= 2;
                    }
                }
            }
        }
    } else {
        for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
            w.fallback[row] = w.selected[row] = row_selected_count(p, row);
            w.routes[row] = w.private_counts[row] = 0;
            w.row_cu[row] = row;
            w.fallback_q[row] = 1;
            if (check_descale) {
                int const req = row_to_req(row);
                w.row_req[row] = req;
                bool const diff_prev = row > 0 && descale_diff_req(p, row_to_req(row - 1), req);
                w.descale_same[row] = diff_prev ? 1 : 0;
                if (diff_prev) { my_descale_bits |= 1; }
                if (p.is_e4m3) {
                    // A request is nonuniform iff one of its interior adjacent pairs differs.
                    if (diff_prev && (!loc || row > location(loc,
                        requests == 1 ? 0 : request_for_row(loc, requests, row, p.total_q), p.total_q))) {
                        my_descale_bits |= 2;
                    }
                } else if (loc) {
                    int const r_loc = requests == 1 ? 0 : request_for_row(loc, requests, row, p.total_q);
                    int const ref_row = location(loc, r_loc, p.total_q);
                    if (row > ref_row && descale_diff_req(p, row_to_req(ref_row), req)) { my_descale_bits |= 2; }
                } else if (diff_prev) {
                    my_descale_bits |= 2;
                }
            }
        }
    }
    if (check_descale) {
        int const blk_bits = (__syncthreads_or((my_descale_bits & 1) != 0) ? 1 : 0)
                           | (__syncthreads_or((my_descale_bits & 2) != 0) ? 2 : 0);
        if (threadIdx.x == 0) {
            if (blockIdx.x < 512) { w.descale_same[p.total_q + blockIdx.x] = blk_bits; }
            else if (blk_bits) { atomicOr(w.descale_same + p.total_q + (blockIdx.x & 511), blk_bits); }
        }
    }
    bool const pre_mask_init = loc && w.max_mask_words && p.total_q >= 2
        && p.k_batch_stride == int64_t(p.page_size) * p.k_row_stride
        && p.v_batch_stride == int64_t(p.page_size) * p.v_row_stride;
    if (pre_mask_init) {
        MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
        for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
            mw.mask_offsets[row] = -1;
        }
        for (int request = int(blockIdx.x) * Threads + threadIdx.x; request < requests; request += int(gridDim.x) * Threads) {
            mw.cu_k_masked[request] = INT_MAX;
            mw.used_k_masked[request] = mw.used_q_masked[request] = -1;
        }
    }
    if (blockIdx.x != 0) { return; }
    if (threadIdx.x == 0) {
        w.row_cu[p.total_q] = p.total_q;
        if (p.is_e4m3) { w.row_req[p.total_q] = 0; }
    }
    if (threadIdx.x >= 1 && threadIdx.x <= 83) { w.flags[threadIdx.x] = 0; }
    bool invalid = location(loc, 0, p.total_q) != 0 || location(loc, requests, p.total_q) != p.total_q;
    for (int i = threadIdx.x; i < requests; i += Threads) {
        int const begin = location(loc, i, p.total_q), end = location(loc, i + 1, p.total_q);
        invalid |= begin < 0 || end < begin || end > p.total_q;
    }
    bool const any_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0) { w.flags[0] = !any_invalid; }
    // Fast-path: for all-dense (<=2048) batches (1..256 requests), compute anchors on block 0
    // right here before the first grid.sync() to eliminate masked_anchors + guard_masked + 2 grid.sync()s.
    if (!any_invalid && pre_mask_init && requests >= 1 && requests <= 256 && w.mask_stride * 64 >= 2048) {
        int const c_first = row_selected_count(p, 0);
        int const c_last = row_selected_count(p, p.total_q - 1);
        if (c_first > 0 && c_first < 2048 && c_last > 0 && c_last < 2048) {
            MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
            int const warp = threadIdx.x >> 5;
            int const limit = w.mask_stride * 64;
            int64_t const cap = int64_t(p.num_pages) * p.page_size;
            bool my_ok = true;
            bool my_worth = false;
            for (int r = warp; r < requests; r += Warps) {
                int const beg = location(loc, r, p.total_q);
                int const end = location(loc, r + 1, p.total_q);
                int const c0 = (beg < end) ? row_selected_count(p, beg) : 0;
                int const c1 = (beg + 1 < end) ? row_selected_count(p, beg + 1) : (c0 + 1);
                int64_t const max_vis = int64_t(c0) + (end - beg - 1);
                bool r_ok = (beg < end) && c0 > 0 && c0 < 2048
                    && (end == beg + 1 || c1 == c0 + 1) && max_vis <= 2048;
                int lo = INT_MAX, hi = -1;
                if (r_ok) {
                    int const* table = p.page_table + int64_t(beg) * p.page_table_batch_stride;
                    if (c0 == 1) {
                        lo = hi = __ldg(table);
                    } else {
                        int const head = min(c0, int((16u - (reinterpret_cast<uintptr_t>(table) & 15u)) & 15u) >> 2);
                        if (lane < head) { int const tok = __ldg(table + lane); lo = min(lo, tok); hi = max(hi, tok); }
                        int const* atable = table + head;
                        int const rem = c0 - head, full = rem & ~3;
                        for (int base = 0; base < full; base += 128) {
                            int const i = base + lane * 4;
                            if (i < full) {
                                int4 const v = __ldg(reinterpret_cast<int4 const*>(atable + i));
                                lo = min(lo, min(min(v.x, v.y), min(v.z, v.w)));
                                hi = max(hi, max(max(v.x, v.y), max(v.z, v.w)));
                            }
                        }
                        if (lane < rem - full) { int const tok = __ldg(atable + full + lane); lo = min(lo, tok); hi = max(hi, tok); }
                        #pragma unroll
                        for (int d = 16; d; d >>= 1) {
                            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, d));
                            hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, d));
                        }
                    }
                    r_ok = lo >= 0 && hi >= 0 && int64_t(hi) - lo < limit && int64_t(hi) < cap
                        && lo <= INT_MAX - 2048 && int64_t(lo) + max_vis <= cap;
                }
                bool const worth = max_vis > 512 || (max_vis >= 64 && short_dense_work(p.total_q, p.h, p.h_k));
                if (p.total_q < 2048 && p.h >= 12 * p.h_k) { r_ok &= worth; }
                my_ok &= r_ok;
                my_worth |= (r_ok && worth);
                if (lane == 0 && r_ok) {
                    mw.cu_q_masked[r] = beg;
                    mw.cu_k_masked[r] = lo;
                    mw.used_q_masked[r] = 0;
                    mw.used_k_masked[r] = c0;
                }
            }
            bool const all_ok = __syncthreads_and(my_ok);
            bool const any_worth = __syncthreads_or(my_worth);
            if (all_ok && any_worth) {
                if (threadIdx.x == 0) {
                    mw.cu_q_masked[requests] = p.total_q;
                    mw.cu_k_masked[requests] = int(cap);
                    w.flags[11] = requests;
                    w.flags[13] = 1;
                    w.flags[16] = 2;
                    w.flags[68] = 0;
                    w.flags[69] = p.total_q;
                }
            } else {
                if (threadIdx.x < requests) {
                    mw.cu_k_masked[threadIdx.x] = INT_MAX;
                    mw.used_k_masked[threadIdx.x] = mw.used_q_masked[threadIdx.x] = -1;
                }
            }
        }
    }
}

__device__ __forceinline__ int chunk_slot(int offset, int request) {
    return int((int64_t(offset) + Chunk - 1) / Chunk + request);
}

__device__ __forceinline__ int3 chunk_range(int const* loc, int requests, int group, int rows) {
    int first = 0, last = requests;
    while (last - first > 1) {
        int const middle = (first + last) / 2;
        if (chunk_slot(location(loc, middle, rows), middle) <= group) { first = middle; }
        else { last = middle; }
    }
    int const start = location(loc, first, rows), stop = location(loc, first + 1, rows);
    int64_t const begin = int64_t(start) + int64_t(group - chunk_slot(start, first)) * Chunk;
    if (begin < start || begin >= stop) { return make_int3(rows, rows, first); }
    return make_int3(int(begin), int(min(int64_t(stop), begin + Chunk)), first);
}

template<int HashSize>
__device__ __forceinline__ int lookup(int const* keys, int token) {
    unsigned slot = (unsigned(token) * 2654435761u) & (HashSize - 1);
    while (true) {
        int const key = keys[slot];
        if (key == -1) { return -1; }
        if (key == token) { return int(slot); }
        slot = (slot + 1) & (HashSize - 1);
    }
}

__device__ __forceinline__ uint32_t smem_atomic_exch(uint32_t* ptr, uint32_t val) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    uint32_t const smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    uint32_t old;
    asm volatile("ppu.atom.shared.exch.b32 %0, [%1], %2;"
                 : "=r"(old)
                 : "r"(smem_addr), "r"(val)
                 : "memory");
    return old;
#else
    return atomicExch(ptr, val);
#endif
}

template<int HashSize>
__device__ __forceinline__ bool build_hash(PrefixParams const& p, int begin, int count, int* keys) {
    for (int i = threadIdx.x; i < HashSize; i += Threads) { keys[i] = -1; }
    __syncthreads();
    bool invalid = false;
    int64_t const capacity = int64_t(p.num_pages) * p.page_size;
    for (int index = threadIdx.x; index < count; index += Threads) {
        int const token = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + index);
        if (token < 0 || int64_t(token) >= capacity) { invalid = true; continue; }
        unsigned slot = (unsigned(token) * 2654435761u) & (HashSize - 1);
        int previous = atomicCAS(keys + slot, -1, token);
        while (previous != -1 && previous != token) {
            slot = (slot + 1) & (HashSize - 1);
            previous = atomicCAS(keys + slot, -1, token);
        }
        invalid |= previous == token;
    }
    return !__syncthreads_or(invalid);
}

template<int HashSize>
__device__ __forceinline__ void validate_chunk(PrefixParams const& p, int const* loc, int requests,
    PrefixWorkspace w, int group, SharedStorage<HashSize>& s) {
    int const thread = threadIdx.x;
    auto* d = w.chunks + group * Descriptor;
    int3 const range = load(w.flags) ? chunk_range(loc, requests, group, p.total_q) : make_int3(p.total_q, p.total_q, 0);
    int const begin = range.x, end = range.y;
    int const count = begin < end ? load(w.selected + begin) : 0;
    if (thread == 0) {
        d[0] = begin; d[1] = end; d[3] = range.z;
        d[2] = d[4] = d[5] = d[6] = 0;
        s.shared_count = 0;
    }
    __syncthreads();
    if (end - begin < 32 || count < 64) { return; }
    if (thread == 0) { s.hits[0] = INT_MAX; s.hits[1] = 0; }
    __syncthreads();
    int min_selected = INT_MAX, max_selected = 0;
    for (int row = begin + thread; row < end; row += Threads) {
        int const selected = load(w.selected + row);
        min_selected = min(min_selected, selected); max_selected = max(max_selected, selected);
    }
    for (int offset = 16; offset; offset /= 2) {
        min_selected = min(min_selected, __shfl_down_sync(0xffffffffu, min_selected, offset));
        max_selected = max(max_selected, __shfl_down_sync(0xffffffffu, max_selected, offset));
    }
    if (thread % 32 == 0) { atomicMin(s.hits, min_selected); atomicMax(s.hits + 1, max_selected); }
    __syncthreads();
    if (s.hits[0] <= 2048 && s.hits[1] <= 2051 && s.hits[1] != s.hits[0]) { return; }
    bool invalid = false;
    if (p.seqlen_q == 1) {
        for (int row = begin + thread; row <= end; row += Threads) { invalid |= __ldg(p.cu_seqlens_q + row) != row; }
    }
    if (__syncthreads_or(invalid)) { if (thread == 0) { d[6] = -1; } return; }
    bool separate = false;
    if (thread == 0) {
        int const first = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride);
        separate = first != __ldg(p.page_table + int64_t(begin + 4) * p.page_table_batch_stride)
            && first != __ldg(p.page_table + int64_t(end - 1) * p.page_table_batch_stride);
    }
    bool const separated = __syncthreads_or(separate);
    if (separated) {
        bool micro_pair = false;
        if (thread < 8 && begin + thread + 1 < end) {
            int const row = begin + thread;
            int const length = min(load(w.selected + row), load(w.selected + row + 1));
            auto const* a = p.page_table + int64_t(row) * p.page_table_batch_stride;
            auto const* b = a + p.page_table_batch_stride;
            micro_pair = length >= 1 && __ldg(a) == __ldg(b)
                && __ldg(a + length / 2) == __ldg(b + length / 2)
                && __ldg(a + length - 1) == __ldg(b + length - 1);
        }
        if (__syncthreads_count(micro_pair) >= 3) { return; }
    }
    int const minimum = max(64, (count * 7 + 9) / 10);
    bool mismatch = false;
    for (int row = begin + thread; row < end; row += Threads) {
        auto const* actual = p.page_table + int64_t(row) * p.page_table_batch_stride;
        auto const* expected = p.page_table + int64_t(begin) * p.page_table_batch_stride;
        mismatch |= load(w.selected + row) < minimum || __ldg(actual) != __ldg(expected)
            || __ldg(actual + minimum - 1) != __ldg(expected + minimum - 1);
    }
    bool const positional = !__syncthreads_or(mismatch);
    bool valid = false;
    if (positional) {
        auto const* anchor = p.page_table + int64_t(begin) * p.page_table_batch_stride;
        int const first = __ldg(anchor);
        bool nonlinear = first < 0 || int64_t(first) + count > int64_t(p.num_pages) * p.page_size;
        if constexpr (HashSize == 4096) {
            if (thread == 0) { s.hits[0] = first; }
            nonlinear |= int64_t(first) + count > (int64_t(1) << 31);
            if ((reinterpret_cast<uintptr_t>(anchor) & 15) == 0) {
                for (int index = thread; index < count / 4; index += Threads) {
                    uint4 const tokens = __ldg(reinterpret_cast<uint4 const*>(anchor) + index);
                    unsigned const base = unsigned(first) + unsigned(index) * 4u;
                    nonlinear |= tokens.x != base || tokens.y != base + 1u
                        || tokens.z != base + 2u || tokens.w != base + 3u;
                }
                for (int index = count / 4 * 4 + thread; index < count; index += Threads) {
                    nonlinear |= unsigned(__ldg(anchor + index)) != unsigned(first) + unsigned(index);
                }
            } else {
                for (int index = thread; index < count; index += Threads) {
                    nonlinear |= unsigned(__ldg(anchor + index)) != unsigned(first) + unsigned(index);
                }
            }
        } else {
            for (int index = thread; index < count; index += Threads) {
                int const token = __ldg(anchor + index);
                nonlinear |= int64_t(token) != int64_t(first) + index;
                s.expected[index] = token;
            }
        }
        valid = !__syncthreads_or(nonlinear);
        if (thread == 0 && valid) { s.shared_count = count; }
    }
    if (!valid) { valid = build_hash<HashSize>(p, begin, count, s.hash.keys); }
    if (!valid) { if (thread == 0) { d[6] = -1; } return; }
    if (!positional) {
        int const lane = thread % 32, warp = thread / 32;
        if (thread < 2) { s.hits[thread] = 0; }
        __syncthreads();
        int const row = warp < Warps / 2 ? min(begin + 4, end - 1) : end - 1;
        int const selected = load(w.selected + row);
        int hits = 0;
        for (int i = (warp % (Warps / 2)) * 32 + lane; i < selected; i += Threads / 2) {
            hits += lookup<HashSize>(s.hash.keys, __ldg(p.page_table + int64_t(row) * p.page_table_batch_stride + i)) >= 0;
        }
        for (int offset = 16; offset; offset /= 2) { hits += __shfl_down_sync(0xffffffffu, hits, offset); }
        if (lane == 0) { atomicAdd(s.hits + warp / (Warps / 2), hits); }
        __syncthreads();
        if (s.hits[0] < minimum || s.hits[1] < minimum) { return; }
    }
    if (thread == 0) { d[2] = positional ? count : 0; d[6] = positional ? -count : count; atomicOr(w.flags + 2, 1); }
}

template<int HashSize>
__device__ __forceinline__ void prepare_set(PrefixParams const& p, PrefixWorkspace w, int group,
    bool rebuild, SharedStorage<HashSize>& s) {
    int const thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    auto* d = w.chunks + group * Descriptor;
    int const begin = d[0], end = d[1], count = d[6];
    if (thread == 0) { w.flags[16] = 0; }
    if (rebuild) { build_hash<HashSize>(p, begin, count, s.hash.keys); }
    for (int i = thread; i < HashSize; i += Threads) {
        w.chunk_keys[int64_t(group) * HashSize + i] = s.hash.keys[i];
        w.chunk_indices[int64_t(group) * HashSize + i] = 0;
    }
    __syncthreads();
    for (int i = thread; i < count; i += Threads) {
        int const token = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + i);
        int const slot = lookup<HashSize>(s.hash.keys, token);
        w.chunk_indices[int64_t(group) * HashSize + slot] = i;
    }
    if (thread < 2) { s.hits[thread] = 0; }
    __syncthreads();
    int const row = warp < Warps / 2 ? begin + 1 : end - 1;
    int const selected = load(w.selected + row);
    int local_hits = 0;
    for (int base = (warp % (Warps / 2)) * 32; base < selected; base += Threads / 2) {
        bool const hit = base + lane < selected
            && lookup<HashSize>(s.hash.keys, __ldg(p.page_table + int64_t(row) * p.page_table_batch_stride + base + lane)) >= 0;
        local_hits += __popc(__ballot_sync(0xffffffffu, hit));
    }
    if (lane == 0) { atomicAdd(s.hits + warp / (Warps / 2), local_hits); }
    __syncthreads();
    if (thread == 0) {
        int const minimum = max(64, (count * 7 + 9) / 10);
        d[4] = s.hits[0] < count || s.hits[1] < count;
        if (s.hits[0] >= minimum && s.hits[1] >= minimum) { atomicOr(w.flags + 5, 1); }
        else { d[6] = 0; }
    }
}

__device__ __forceinline__ int first_mismatch(uint4 a, uint4 b, int index, int count) {
    unsigned const bits = unsigned(a.x != b.x) | (unsigned(a.y != b.y) << 1)
        | (unsigned(a.z != b.z) << 2) | (unsigned(a.w != b.w) << 3);
    return bits ? index + __ffs(bits) - 1 : count;
}

template<int HashSize>
__device__ __forceinline__ void detect_prefix(PrefixParams const& p, int const* loc, PrefixWorkspace w,
    int set_chunks, bool allow_partial, int group, SharedStorage<HashSize>& s,
    int subtile = -1, bool finalize = false) {
    int const thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    auto* d = w.chunks + group * Descriptor;
    int const neg_count = load(d + 6);
    if (neg_count > -64) { return; }
    int const count = -neg_count, begin = load(d), end = load(d + 1);
    auto* expected = s.expected;
    auto& prefix = s.prefix;
    // Large requests scan each chunk on the CTA that validated its anchor.
    if (p.total_q > 4096 && s.shared_count == count) {
        if constexpr (HashSize == 4096) {
            for (int index = thread; index < count; index += Threads) {
                expected[index] = s.hits[0] + index;
            }
        }
    } else {
        for (int index = thread; index < count; index += Threads) {
            expected[index] = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + index);
        }
    }
    if (thread == 0) { prefix = finalize ? load(d + 2) : count; }
    __syncthreads();
    int local_prefix = count;
    int const scan_begin = subtile < 0 ? begin : begin + subtile * 16;
    int const scan_end = subtile < 0 ? end : min(end, scan_begin + 16);
    for (int row = scan_begin + warp; !finalize && row < scan_end; row += Warps) {
        int const selected = load(w.selected + row), n = min(count, selected);
        local_prefix = min(local_prefix, n);
        auto const* actual = p.page_table + int64_t(row) * p.page_table_batch_stride;
        if ((p.page_table_batch_stride & 3) == 0 && (reinterpret_cast<uintptr_t>(actual) & 15) == 0) {
            auto const* a = reinterpret_cast<uint4 const*>(actual);
            auto const* b = reinterpret_cast<uint4 const*>(expected);
            int step = lane;
            for (; step + 96 < n / 4; step += 128) {
                uint4 const a0 = a[step], a1 = a[step + 32], a2 = a[step + 64], a3 = a[step + 96];
                local_prefix = min(local_prefix, first_mismatch(a0, b[step], step * 4, n));
                local_prefix = min(local_prefix, first_mismatch(a1, b[step + 32], (step + 32) * 4, n));
                local_prefix = min(local_prefix, first_mismatch(a2, b[step + 64], (step + 64) * 4, n));
                local_prefix = min(local_prefix, first_mismatch(a3, b[step + 96], (step + 96) * 4, n));
            }
            for (; step < n / 4; step += 32) {
                local_prefix = min(local_prefix, first_mismatch(a[step], b[step], step * 4, n));
            }
        } else {
            #pragma unroll 4
            for (int index = lane; index < n; index += 32) {
                if (__ldg(actual + index) != expected[index]) { local_prefix = min(local_prefix, index); }
            }
        }
        for (int index = n / 4 * 4 + lane; index < n; index += 32) {
            if (__ldg(actual + index) != expected[index]) { local_prefix = min(local_prefix, index); }
        }
        if (selected != count) { local_prefix = min(local_prefix, count - 1); }
    }
    for (int offset = 16; offset; offset /= 2) { local_prefix = min(local_prefix, __shfl_down_sync(0xffffffffu, local_prefix, offset)); }
    if (lane == 0 && local_prefix < count) { atomicMin(&prefix, local_prefix); }
    __syncthreads();
    if (subtile >= 0) {
        if (thread == 0 && prefix < count) { atomicMin(d + 2, prefix); }
        return;
    }
    int const minimum = max(64, (count * 7 + 9) / 10);
    if (prefix < minimum) {
        if (thread == 0) {
            d[2] = 0;
            d[6] = group < set_chunks ? count : 0;
        }
        return;
    }
    bool partial = false, too_wide = false;
    for (int row = begin + thread; row < end; row += Threads) {
        partial |= load(w.selected + row) != prefix;
        too_wide |= load(w.selected + row) - prefix > (p.seqlen_k * 3 + 9) / 10;
    }
    bool const any_partial = __syncthreads_or(partial);
    if (__syncthreads_or(too_wide) || (any_partial && !allow_partial)) {
        if (thread == 0) { d[2] = 0; d[6] = 0; }
        return;
    }
    bool different = begin - location(loc, load(d + 3), p.total_q) < Chunk;
    if (!different) {
        for (int index = thread; index < prefix; index += Threads) {
            different |= expected[index] != __ldg(p.page_table + int64_t(begin - Chunk) * p.page_table_batch_stride + index);
        }
    }
    bool const join = !__syncthreads_or(different);
    if (thread == 0) { d[2] = prefix; d[4] = join; d[5] = 0; d[6] = any_partial ? 2 : 1; }
    for (int row = begin + thread; row < end; row += Threads) {
        int const selected = load(w.selected + row);
        w.routes[row] = prefix == selected ? 1 : 2;
        w.private_counts[row] = selected - prefix;
        w.fallback[row] = 0;
    }
}

template<int HashSize>
__device__ __forceinline__ void detect_sets(Flash_fwd_params const& p, int const* loc, Workspace w,
    int width, int private_width, int group, int subtile, SharedStorage<HashSize>& s) {
    int const thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    auto const* d = w.chunks + group * Descriptor;
    int const count = load(d + 6), begin = load(d), end = load(d + 1);
    if (load(d + 2) || count < 64) { return; }
    bool const collect_private = private_width > 0 && load(d + 4);
    auto* keys = s.hash.keys;
    auto* indices = s.hash.indices;
    auto& seen = s.hash.seen;
    auto* common = s.hash.common;
    constexpr int CommonWords = HashSize == 4096 ? 66 : 256;
    auto index_for_slot = [&](int slot) {
        if (slot < 0) { return -1; }
        if constexpr (HashSize == 16384) { return __ldg(w.chunk_indices + int64_t(group) * HashSize + slot); }
        else { return int(indices[slot]); }
    };
    for (int i = thread; i < HashSize; i += Threads) {
        keys[i] = __ldg(w.chunk_keys + int64_t(group) * HashSize + i);
        if constexpr (HashSize != 16384) { indices[i] = uint16_t(__ldg(w.chunk_indices + int64_t(group) * HashSize + i)); }
    }
    if constexpr (HashSize == 4096) {
        if (thread == 0) {
            s.hits[0] = INT_MAX; s.hits[1] = -1;
            s.prefix = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride);
        }
        __syncthreads();
        int minimum = INT_MAX, maximum = -1;
        for (int i = thread; i < count; i += Threads) {
            int const token = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + i);
            minimum = min(minimum, token); maximum = max(maximum, token);
        }
        for (int offset = 16; offset; offset /= 2) {
            minimum = min(minimum, __shfl_down_sync(0xffffffffu, minimum, offset));
            maximum = max(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
        }
        if (lane == 0) { atomicMin(s.hits, minimum); atomicMax(s.hits + 1, maximum); }
        __syncthreads();
        bool noncyclic = s.hits[1] - s.hits[0] != count - 1;
        for (int i = thread; i < count; i += Threads) {
            int offset = s.prefix - s.hits[0] + i;
            if (offset >= count) { offset -= count; }
            noncyclic |= __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + i) != s.hits[0] + offset;
        }
        bool const any_noncyclic = __syncthreads_or(noncyclic);
        if (thread == 0) { s.shared_count = !any_noncyclic; }
    }
    if (thread < CommonWords) {
        common[thread] = thread < count / 32 ? ~0u : (thread == count / 32 ? ((1u << (count % 32)) - 1) : 0u);
    }
    __syncthreads();
    bool duplicate = false, incomplete = false;
    for (int row = begin + subtile * SetRows + warp; warp < SetWarps && row < min(end, begin + (subtile + 1) * SetRows); row += SetWarps) {
        int const words = (count + 31) / 32;
        if constexpr (HashSize == 4096) {
            if (s.shared_count && !collect_private && load(w.selected + row) == count) {
                auto const* actual = p.page_table + int64_t(row) * p.page_table_batch_stride;
                int const token = __ldg(actual);
                bool valid = token >= s.hits[0] && token <= s.hits[1];
                int const first = valid ? token - s.hits[0] : 0;
                for (int base = 0; base < count; base += 128) {
                    int const tokens[4] = {
                        base + lane < count ? __ldg(actual + base + lane) : -1,
                        base + lane + 32 < count ? __ldg(actual + base + lane + 32) : -1,
                        base + lane + 64 < count ? __ldg(actual + base + lane + 64) : -1,
                        base + lane + 96 < count ? __ldg(actual + base + lane + 96) : -1};
                    #pragma unroll
                    for (int part = 0; part < 4; ++part) {
                        int const position = base + lane + part * 32;
                        int offset = first + position;
                        if (offset >= count) { offset -= count; }
                        valid &= position >= count || tokens[part] == s.hits[0] + offset;
                    }
                }
                if (__all_sync(0xffffffffu, valid)) {
                    if (private_width > 0 && lane == 0) {
                        w.private_table[int64_t(row) * private_width + private_width - 1] = 0;
                    }
                    continue;
                }
            }
            for (int i = lane; i < (words + 3) / 4 * 8; i += 32) {
                reinterpret_cast<uint4*>(seen[warp])[i] = make_uint4(0, 0, 0, 0);
            }
        } else {
            for (int i = lane; i < words; i += 32) { seen[warp][i] = 0; }
        }
        __syncwarp();
        int const selected = load(w.selected + row);
        incomplete |= selected != count;
        if constexpr (HashSize == 4096) {
            volatile uint8_t* marks = seen[warp];
            auto const* actual = p.page_table + int64_t(row) * p.page_table_batch_stride;
            int private_count = 0;
            auto append_private = [&](int index, int token, int shared_index) {
                bool const keep = index < selected && shared_index < 0;
                unsigned const bits = __ballot_sync(0xffffffffu, keep);
                int const destination = private_count + __popc(bits & ((1u << lane) - 1));
                if (keep && destination < private_width - 1) {
                    w.private_table[int64_t(row) * private_width + destination] = token;
                }
                private_count += __popc(bits);
            };
            auto index_for_token = [&](int token, int position) {
                if (token < s.hits[0] || token > s.hits[1]) { return -1; }
                if (s.shared_count) {
                    int index = token - s.prefix;
                    return index < 0 ? index + count : index;
                }
                if (position < count && token == __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + position)) { return position; }
                return index_for_slot(lookup<HashSize>(keys, token));
            };
            for (int base = 0; base < selected; base += 96) {
                int const token0 = base + lane < selected ? __ldg(actual + base + lane) : -1;
                int const token1 = base + lane + 32 < selected ? __ldg(actual + base + lane + 32) : -1;
                int const token2 = base + lane + 64 < selected ? __ldg(actual + base + lane + 64) : -1;
                int const i0 = index_for_token(token0, base + lane), i1 = index_for_token(token1, base + lane + 32);
                int const i2 = index_for_token(token2, base + lane + 64);
                if (i0 >= 0) { duplicate |= marks[i0] != 0; marks[i0] = uint8_t(lane + 1); }
                if (i1 >= 0) { duplicate |= marks[i1] != 0; marks[i1] = uint8_t(lane + 1); }
                if (i2 >= 0) { duplicate |= marks[i2] != 0; marks[i2] = uint8_t(lane + 1); }
                __syncwarp();
                duplicate |= i0 >= 0 && marks[i0] != uint8_t(lane + 1);
                duplicate |= i1 >= 0 && marks[i1] != uint8_t(lane + 1);
                duplicate |= i2 >= 0 && marks[i2] != uint8_t(lane + 1);
                if (collect_private) {
                    append_private(base + lane, token0, i0);
                    append_private(base + lane + 32, token1, i1);
                    append_private(base + lane + 64, token2, i2);
                }
            }
            if (private_width > 0 && lane == 0) {
                w.private_table[int64_t(row) * private_width + private_width - 1] = collect_private ? private_count + 1 : 0;
            }
        } else {
            #pragma unroll 2
            for (int base = 0; base < selected; base += 32) {
                int index = -1;
                if (base + lane < selected) {
                    int const slot = lookup<HashSize>(keys, __ldg(p.page_table + int64_t(row) * p.page_table_batch_stride + base + lane));
                    index = index_for_slot(slot);
                }
                if (index >= 0) {
                    unsigned const bit = 1u << (index % 32);
                    duplicate |= (atomicOr(seen[warp] + index / 32, bit) & bit) != 0;
                }
            }
        }
        __syncwarp();
        if constexpr (HashSize == 4096) {
            for (int base = 0; base < words; base += 4) {
                unsigned const packed = reinterpret_cast<unsigned const*>(seen[warp])[base * 8 + lane];
                unsigned const nibble = unsigned((packed & 0xffu) != 0) | (unsigned((packed & 0xff00u) != 0) << 1)
                    | (unsigned((packed & 0xff0000u) != 0) << 2) | (unsigned((packed & 0xff000000u) != 0) << 3);
                unsigned mask = nibble << ((lane % 8) * 4);
                for (int offset = 4; offset; offset /= 2) { mask |= __shfl_down_sync(0xffffffffu, mask, offset, 8); }
                int const word = base + lane / 8;
                if (lane % 8 == 0 && word < words) { atomicAnd(common + word, mask); }
            }
        } else {
            for (int i = lane; i < words; i += 32) { atomicAnd(common + i, seen[warp][i]); }
        }
    }
    bool different = begin - location(loc, load(d + 3), p.total_q) < Chunk;
    if (subtile == 0 && !different) {
        different = load(w.selected + begin - Chunk) != count;
        for (int i = thread; i < count; i += Threads) {
            different |= lookup<HashSize>(keys, __ldg(p.page_table + int64_t(begin - Chunk) * p.page_table_batch_stride + i)) < 0;
        }
    }
    bool const any_duplicate = __syncthreads_or(duplicate), any_incomplete = __syncthreads_or(incomplete);
    bool const any_different = __syncthreads_or(different);
    auto* bits = w.set_bits + (int64_t(group) * SetSplits + subtile) * (width / 32 + 2);
    if (thread < width / 32) { bits[thread] = int(common[thread]); }
    if (thread == 0) {
        bits[width / 32] = int(any_duplicate) | (int(any_incomplete) << 1);
        bits[width / 32 + 1] = any_different;
    }
}

template<int HashSize>
__device__ __forceinline__ void reduce_sets(Workspace w, int width, bool allow_partial,
    int group, SharedStorage<HashSize>& s) {
    int const thread = threadIdx.x;
    auto* d = w.chunks + group * Descriptor;
    int const count = load(d + 6), begin = load(d), end = load(d + 1);
    if (load(d + 2) || count < 64) { return; }
    auto* common = s.reduce.common;
    auto* ranks = s.reduce.ranks;
    auto& shared_count = s.shared_count;
    auto* bits = w.set_bits + int64_t(group) * SetSplits * (width / 32 + 2);
    int status = 0;
    for (int tile = 0; tile < SetSplits; ++tile) { status |= bits[tile * (width / 32 + 2) + width / 32]; }
    if (status & 1) { if (thread == 0) { d[6] = -1; } return; }
    unsigned value = ~0u;
    if (thread < width / 32) {
        for (int tile = 0; tile < SetSplits; ++tile) { value &= unsigned(bits[tile * (width / 32 + 2) + thread]); }
    } else { value = 0; }
    if (thread < 256) { common[thread] = value; }
    __syncthreads();
    if (thread < width / 32) { bits[thread] = int(value); }
    if (thread == 0) {
        int total = 0;
        for (int i = 0; i < (count + 31) / 32; ++i) { ranks[i] = total; total += __popc(common[i]); }
        shared_count = total;
    }
    __syncthreads();
    int const n = shared_count;
    bool const full = n == count && !(status & 2);
    if (n < max(64, (count * 7 + 9) / 10) || (!full && !allow_partial)) { if (thread == 0) { d[6] = 0; } return; }
    bool too_wide = false;
    for (int row = begin + thread; row < end; row += Threads) { too_wide |= load(w.selected + row) - n > (count * 3 + 9) / 10; }
    if (__syncthreads_or(too_wide)) { if (thread == 0) { d[6] = 0; } return; }
    for (int i = thread; i < count; i += Threads) {
        unsigned const bit = 1u << (i % 32), value = common[i / 32];
        if (value & bit) { w.shared[int64_t(group) * width + ranks[i / 32] + __popc(value & (bit - 1))] = i; }
    }
    if (thread == 0) { d[2] = n; d[4] = full && !bits[width / 32 + 1]; d[5] = 1; d[6] = full ? 1 : 2; }
    for (int row = begin + thread; row < end; row += Threads) {
        w.routes[row] = load(w.selected + row) == n ? 1 : 2;
        w.private_counts[row] = load(w.selected + row) - n;
        w.fallback[row] = 0;
    }
}

template<int HashSize>
__device__ __forceinline__ void join_sets(Flash_fwd_params const& p, Workspace w, int width,
    int group, SharedStorage<HashSize>& s) {
    if (group == 0) { return; }
    auto* d = w.chunks + group * Descriptor;
    auto const* previous = d - Descriptor;
    int const count = load(d + 2);
    if (!count || !load(d + 5) || !load(previous + 5)
        || load(d) != load(previous + 1) || count != load(previous + 2)
        || load(d + 3) != load(previous + 3)) { return; }
    for (int i = threadIdx.x; i < HashSize; i += Threads) {
        s.hash.keys[i] = __ldg(w.chunk_keys + int64_t(group - 1) * HashSize + i);
        if constexpr (HashSize != 16384) {
            s.hash.indices[i] = uint16_t(__ldg(w.chunk_indices + int64_t(group - 1) * HashSize + i));
        }
    }
    __syncthreads();
    bool different = false;
    auto const* common = w.set_bits + int64_t(group - 1) * SetSplits * (width / 32 + 2);
    int const begin = load(d);
    for (int i = threadIdx.x; i < count; i += Threads) {
        int const selected = __ldg(w.shared + int64_t(group) * width + i);
        int const token = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + selected);
        int const slot = lookup<HashSize>(s.hash.keys, token);
        int index = -1;
        if (slot >= 0) {
            if constexpr (HashSize == 16384) { index = __ldg(w.chunk_indices + int64_t(group - 1) * HashSize + slot); }
            else { index = int(s.hash.indices[slot]); }
        }
        different |= index < 0 || !((load(common + index / 32) >> (index % 32)) & 1u);
    }
    bool const any_different = __syncthreads_or(different);
    if (threadIdx.x == 0) { d[4] = !any_different; }
}

template<int HashSize>
__device__ __forceinline__ void coalesce_finalize(Workspace w, int rows, int width, int ratio,
    int chunks, int slots, SharedStorage<HashSize>& s) {
    if (threadIdx.x < 64 && threadIdx.x != 8
        && (threadIdx.x < 5 || threadIdx.x > 10)
    ) { w.flags[6 + threadIdx.x] = 0; }
    auto& s_runs = s.runs;
    auto& s_carry = s.carry;
    int const first_count = load(w.chunks + 2), first_request = load(w.chunks + 3), first_kind = load(w.chunks + 5);
    bool one_run = load(w.flags) && first_count > 0;
    for (int group = threadIdx.x; group < chunks; group += Threads) {
        auto const* d = w.chunks + group * Descriptor;
        one_run &= load(d) == group * Chunk && load(d + 1) == min(rows, (group + 1) * Chunk)
            && load(d + 2) == first_count && load(d + 3) == first_request && load(d + 5) == first_kind
            && load(d + 6) == 1 && (group == 0 || load(d + 4));
    }
    if (__syncthreads_and(one_run)) {
        if (threadIdx.x == 0) {
            s_runs = 1; s_carry = (rows * ratio + 255) / 256;
            w.cu_q[0] = 0; w.cu_q[1] = rows; w.used_q[0] = rows; w.used_k[0] = first_count; w.sources[0] = 0;
            w.tiles[0] = 0; w.tiles[1] = s_carry;
            w.flags[1] = w.flags[2] = w.flags[3] = 0; w.flags[4] = 1;
        }
    } else if (threadIdx.x < 32) {
        int runs = 0, first = 0, last = 0, previous_request = -1, previous_count = 0, previous_kind = -1, source = -1, carry = 0;
        bool native = !w.flags[0], partial = false;
        if (threadIdx.x == 0) { w.tiles[0] = 0; }
        for (int base = 0; base < chunks; base += 32) {
            int const group = base + threadIdx.x;
            int own_begin = rows, own_end = rows, own_count = 0, own_request = 0, own_join = 0, own_kind = 0, own_status = 0;
            if (group < chunks) {
                auto const* d = w.chunks + group * Descriptor;
                own_begin = load(d); own_end = load(d + 1); own_count = load(d + 2); own_request = load(d + 3);
                own_join = load(d + 4); own_kind = load(d + 5); own_status = load(d + 6);
            }
            for (int lane = 0; lane < min(32, chunks - base); ++lane) {
                int const begin = __shfl_sync(0xffffffffu, own_begin, lane), end = __shfl_sync(0xffffffffu, own_end, lane);
                int const count = __shfl_sync(0xffffffffu, own_count, lane), request = __shfl_sync(0xffffffffu, own_request, lane);
                int const join_previous = __shfl_sync(0xffffffffu, own_join, lane), kind = __shfl_sync(0xffffffffu, own_kind, lane);
                int const status = __shfl_sync(0xffffffffu, own_status, lane);
                if (threadIdx.x == 0 && begin != end) {
                    bool const join = source >= 0 && count > 0 && join_previous && previous_request == request
                        && previous_count == count && last == begin && previous_kind == kind;
                    if (source >= 0 && !join) {
                        w.cu_q[runs] = first; w.cu_q[runs + 1] = last;
                        w.used_q[runs] = last - first; w.used_k[runs] = previous_count; w.sources[runs] = source;
                        carry += ((last - first) * ratio + 255) / 256;
                        w.tiles[++runs] = carry; source = -1;
                    }
                    if (count > 0 && (source >= 0 || runs < slots)) {
                        if (source < 0) { first = begin; source = base + lane; previous_kind = kind; }
                        last = end; previous_count = count; previous_request = request;
                        partial |= status == 2;
                    } else {
                        native = true;
                        if (count > 0) {
                            for (int row = begin; row < end; ++row) { w.routes[row] = w.private_counts[row] = 0; w.fallback[row] = w.selected[row]; }
                        }
                    }
                }
            }
        }
        if (threadIdx.x == 0) {
            if (source >= 0) {
                w.cu_q[runs] = first; w.cu_q[runs + 1] = last;
                w.used_q[runs] = last - first; w.used_k[runs] = previous_count; w.sources[runs] = source;
                carry += ((last - first) * ratio + 255) / 256;
                w.tiles[++runs] = carry;
            }
            s_runs = runs; s_carry = carry;
            w.flags[1] = native; w.flags[2] = 0; w.flags[3] = partial; w.flags[4] = carry > 0;
        }
    }
    __syncthreads();
    for (int run = threadIdx.x; run < slots; run += Threads) {
        if (run >= s_runs) {
            w.cu_q[run] = rows; w.used_q[run] = w.used_k[run] = 0; w.sources[run] = -1;
            w.tiles[run + 1] = s_carry;
        }
        w.cu_k[run] = run * width;
    }
    if (threadIdx.x == 0) {
        w.cu_q[slots] = rows; w.cu_k[slots] = slots * width;
        w.flags[2] = s_runs;
    }
}

template<int HashSize>
__device__ __forceinline__ void prepare_private(Flash_fwd_params const& p, Workspace w, int width,
    int private_width, int group, int subtile, SharedStorage<HashSize>& s) {
    int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    auto const* d = w.chunks + group * Descriptor;
    int const count = load(d + 2), begin = load(d), end = load(d + 1);
    if (!count || load(d + 6) != 2) { return; }
    auto* keys = s.hash.keys;
    auto* indices = s.hash.indices;
    auto* common = s.hash.common;
    bool const unordered = load(d + 5) == 1;
    bool need_hash = unordered;
    if constexpr (HashSize == 4096) {
        if (unordered) {
            int const row = begin + subtile * SetRows + threadIdx.x;
            bool incomplete = false;
            if (threadIdx.x < SetRows && row < end && row != begin && load(w.routes + row) == 2) {
                int const tail = load(w.selected + row) - count;
                incomplete = tail >= private_width - 1
                    || load(w.private_table + int64_t(row) * private_width + private_width - 1) != tail + 1;
            }
            need_hash = __syncthreads_or(incomplete);
        }
    }
    if (unordered) {
        for (int i = threadIdx.x; need_hash && i < HashSize; i += Threads) {
            keys[i] = __ldg(w.chunk_keys + int64_t(group) * HashSize + i);
            if constexpr (HashSize != 16384) { indices[i] = uint16_t(__ldg(w.chunk_indices + int64_t(group) * HashSize + i)); }
        }
        if (threadIdx.x < width / 32) { common[threadIdx.x] = unsigned(load(w.set_bits + int64_t(group) * SetSplits * (width / 32 + 2) + threadIdx.x)); }
        __syncthreads();
    }
    for (int row = begin + subtile * SetRows + warp; row < min(end, begin + (subtile + 1) * SetRows); row += Warps) {
        if (load(w.routes + row) != 2) { continue; }
        int output = 0;
        int const selected = load(w.selected + row);
        if constexpr (HashSize == 4096) {
            if (unordered) {
                auto* marker = w.private_table + int64_t(row) * private_width + private_width - 1;
                int const tail = selected - count;
                // Nonmembers of the first row are private; equal counts prove completeness.
                if (load(marker) == tail + 1 && tail < private_width - 1) {
                    for (int i = tail + lane; i < min(private_width, (tail + 63) / 64 * 64); i += 32) {
                        w.private_table[int64_t(row) * private_width + i] = 0;
                    }
                    if (lane == 0) { *marker = 0; }
                    continue;
                }
                if (lane == 0) { *marker = 0; }
            }
        }
        if (!unordered) {
            output = selected - count;
            for (int i = lane; i < output; i += 32) {
                w.private_table[int64_t(row) * private_width + i] =
                    __ldg(p.page_table + int64_t(row) * p.page_table_batch_stride + count + i);
            }
        }
        auto index_for_token = [&](int token) {
            int const slot = lookup<HashSize>(keys, token);
            if (slot < 0) { return -1; }
            if constexpr (HashSize == 16384) { return __ldg(w.chunk_indices + int64_t(group) * HashSize + slot); }
            else { return int(indices[slot]); }
        };
        for (int base = 0; unordered && base < selected; base += 64) {
            auto const* actual = p.page_table + int64_t(row) * p.page_table_batch_stride;
            int const token0 = base + lane < selected ? __ldg(actual + base + lane) : -1;
            int const token1 = base + lane + 32 < selected ? __ldg(actual + base + lane + 32) : -1;
            int const indices2[2] = {row == begin ? base + lane : index_for_token(token0),
                                     row == begin ? base + lane + 32 : index_for_token(token1)};
            int const tokens[2] = {token0, token1};
            #pragma unroll
            for (int part = 0; part < 2; ++part) {
                int const shared_index = indices2[part];
                bool const keep = base + lane + part * 32 < selected
                    && !(shared_index >= 0 && ((common[shared_index / 32] >> (shared_index % 32)) & 1u));
                unsigned const bits = __ballot_sync(0xffffffffu, keep);
                if (keep) { w.private_table[int64_t(row) * private_width + output + __popc(bits & ((1u << lane) - 1))] = tokens[part]; }
                output += __popc(bits);
            }
        }
        // DirectIndex fetches whole tiles before applying the selected-count mask.
        for (int i = output + lane; i < min(private_width, (output + 63) / 64 * 64); i += 32) {
            w.private_table[int64_t(row) * private_width + i] = 0;
        }
    }
}

__device__ __forceinline__ int* micro_slot_map_ptr(MaskedPreparation const& w, int total_q) {
    if (load(w.flags + 4) || !w.micro_mask || int64_t(total_q) * 4 > w.avail_mask_bytes) {
        return nullptr;
    }
    return reinterpret_cast<int*>(w.micro_mask);
}

template<int Words = 64>
__device__ __forceinline__ int block_pair_overlap_blocks(
    MaskedParams const& p, int const* selected, int ra, int rb, unsigned* bm) {
    int const tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    int const ca = load(selected + ra) & ~3;
    int const cb = load(selected + rb) & ~3;
    int const na = min(ca, 2048) >> 2;
    int const nb = min(cb, 2048) >> 2;
    if (na < 16 || nb < 16) { return 0; }
    for (int j = tid; j < Words; j += Threads) { bm[j] = 0u; }
    __syncthreads();
    auto const* pa = p.page_table + int64_t(ra) * p.page_table_batch_stride;
    auto const* pb = p.page_table + int64_t(rb) * p.page_table_batch_stride;
    if ((reinterpret_cast<uintptr_t>(pa) & 15u) == 0u) {
        if (tid < na) {
            int const tok = __ldg(reinterpret_cast<int4 const*>(pa) + tid).x;
            if (tok >= 0) {
                uint32_t const b = uint32_t(tok) >> 2;
                uint32_t const idx = (b * 2654435761u) & (Words * 32u - 1u);
                atomicOr(bm + (idx >> 5), 1u << (idx & 31u));
            }
        }
    } else if (tid < na) {
        int const tok = __ldg(pa + tid * 4);
        if (tok >= 0) {
            uint32_t const b = uint32_t(tok) >> 2;
            uint32_t const idx = (b * 2654435761u) & (Words * 32u - 1u);
            atomicOr(bm + (idx >> 5), 1u << (idx & 31u));
        }
    }
    __syncthreads();
    int hits = 0;
    if ((reinterpret_cast<uintptr_t>(pb) & 15u) == 0u) {
        if (tid < nb) {
            int const tok = __ldg(reinterpret_cast<int4 const*>(pb) + tid).x;
            if (tok >= 0) {
                uint32_t const b = uint32_t(tok) >> 2;
                uint32_t const idx = (b * 2654435761u) & (Words * 32u - 1u);
                hits = int((bm[idx >> 5] >> (idx & 31u)) & 1u);
            }
        }
    } else if (tid < nb) {
        int const tok = __ldg(pb + tid * 4);
        if (tok >= 0) {
            uint32_t const b = uint32_t(tok) >> 2;
            uint32_t const idx = (b * 2654435761u) & (Words * 32u - 1u);
            hits = int((bm[idx >> 5] >> (idx & 31u)) & 1u);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) { hits += __shfl_down_sync(0xffffffffu, hits, d); }
    unsigned* scratch = bm + Words;
    if (lane == 0) { scratch[warp] = uint32_t(hits); }
    __syncthreads();
    if (warp == 0) {
        int tot = lane < Warps ? int(scratch[lane]) : 0;
        #pragma unroll
        for (int d = 16; d; d >>= 1) { tot += __shfl_down_sync(0xffffffffu, tot, d); }
        if (lane == 0) { scratch[0] = uint32_t(tot); }
    }
    __syncthreads();
    return int(scratch[0]);
}

__device__ __forceinline__ void discover_micro(MaskedParams const& p, int const* loc,
    int requests, MaskedPreparation& w) {
    int const max_group = p.is_e4m3 ? w.union_max_group : (PrefixRows / (p.h / p.h_k));
    int const mg = max(max_group, 1);
    int const chunk_cap = mg * 8;
    auto same_micro_sig = [&](int r0, int r1) -> bool {
        if (w.descale_grp && load(w.descale_grp + r0) != load(w.descale_grp + r1)) { return false; }
        auto const* a = p.page_table + int64_t(r0) * p.page_table_batch_stride;
        auto const* b = p.page_table + int64_t(r1) * p.page_table_batch_stride;
        if (__ldg(a) != __ldg(b)) { return false; }
        int const mc = min(load(w.selected + r0), load(w.selected + r1));
        return mc < 32 || (__ldg(a + 16) == __ldg(b + 16) && __ldg(a + mc - 1) == __ldg(b + mc - 1));
    };
    auto linked = [&](int prev, int curr, int begin) -> bool {
        if (!same_micro_sig(prev, curr)) { return false; }
        int const previous = load(w.selected + prev), current = load(w.selected + curr);
        if (previous >= 2048 && current >= 2048 && (previous & 3) == 3 && !(current & 3)) { return false; }
        int const off = curr - begin;
        if (off >= mg && off % chunk_cap == 0 && load(w.fallback + curr - mg) > 0
            && same_micro_sig(curr - mg, curr)) { return false; }
        return true;
    };
    for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
        if (load(w.fallback + row) < 1) { continue; }
        int const request = request_for_row(loc, requests, row, p.total_q);
        int const begin = location(loc, request, p.total_q), end = location(loc, request + 1, p.total_q);
        if (row > begin && load(w.fallback + row - 1) > 0 && linked(row - 1, row, begin)) { continue; }
        int stop = row + 1;
        for (; stop < end && load(w.fallback + stop) > 0 && linked(stop - 1, stop, begin); ++stop) {}
        if (stop - row == 1) {
            int const s_idx = atomicAdd(w.flags + 19, 1);
            if (s_idx < 16) { w.flags[22 + s_idx] = row; }
        } else {
            for (int start = row; start + 1 < stop;) {
                int length = min(max_group, stop - start);
                if (max_group > 2 && stop - start == max_group + 1) { --length; }
                int const candidate = atomicAdd(w.flags + 71, 1);
                w.cand_start[candidate] = start;
                w.cand_len[candidate] = length;
                start += length;
            }
        }
    }
}

__device__ __forceinline__ int4 read_quad_fast(int const* q, int shift) {
    if (shift == 0) { return __ldg(reinterpret_cast<int4 const*>(q)); }
    if (shift == 2) {
        int2 const a = __ldg(reinterpret_cast<int2 const*>(q));
        int2 const b = __ldg(reinterpret_cast<int2 const*>(q + 2));
        return make_int4(a.x, a.y, b.x, b.y);
    }
    int const a = __ldg(q);
    int2 const m = __ldg(reinterpret_cast<int2 const*>(q + 1));
    int const b = __ldg(q + 3);
    return make_int4(a, m.x, m.y, b);
}

__device__ __forceinline__ int4 load_token_quad(int const* row, int index, int count) {
    auto const* ptr = row + index;
    int const shift = (reinterpret_cast<uintptr_t>(ptr) & 15) / sizeof(int);
    if (!shift) { return __ldg(reinterpret_cast<int4 const*>(ptr)); }
    if (index < shift || index + 7 - shift >= count) {
        return make_int4(__ldg(ptr), __ldg(ptr + 1), __ldg(ptr + 2), __ldg(ptr + 3));
    }
    int4 const a = __ldg(reinterpret_cast<int4 const*>(ptr - shift));
    int4 const b = __ldg(reinterpret_cast<int4 const*>(ptr - shift + 4));
    if (shift == 1) { return make_int4(a.y, a.z, a.w, b.x); }
    if (shift == 2) { return make_int4(a.z, a.w, b.x, b.y); }
    return make_int4(a.w, b.x, b.y, b.z);
}

struct AlignedRowReader {
    int4 const* aligned;
    int head;
    int carry_y, carry_z, carry_w;

    __device__ __forceinline__ void init(int const* row, int cnt, int lane) {
        int const shift = int((reinterpret_cast<uintptr_t>(row) & 15u) >> 2);
        head = shift ? (4 - shift) : 0;
        aligned = reinterpret_cast<int4 const*>(row + head);
        carry_y = carry_z = carry_w = 0;
        if (head && lane == 0 && cnt >= head) {
            if (head == 1) { carry_w = __ldg(row); }
            else if (head == 2) { carry_z = __ldg(row); carry_w = __ldg(row + 1); }
            else { carry_y = __ldg(row); carry_z = __ldg(row + 1); carry_w = __ldg(row + 2); }
        }
    }

    __device__ __forceinline__ int4 load_raw(int cnt, int base, int full, int lane) const {
        int const i = base + lane * 4;
        if (!head) {
            return i < full ? __ldg(aligned + (i >> 2)) : make_int4(0, 0, 0, 0);
        }
        int const qidx = (base >> 2) + lane;
        int const max_aligned_q = (cnt - head) >> 2;
        return qidx < max_aligned_q ? __ldg(aligned + qidx) : make_int4(0, 0, 0, 0);
    }

    __device__ __forceinline__ int4 finish_quad(int const* raw, int cnt, int4 cur, int base, int full, int lane) {
        if (!head) { return cur; }
        int const i = base + lane * 4;
        int const qidx = (base >> 2) + lane;
        int const max_aligned_q = (cnt - head) >> 2;
        int py = head >= 3 ? __shfl_up_sync(0xffffffffu, cur.y, 1) : 0;
        int pz = head >= 2 ? __shfl_up_sync(0xffffffffu, cur.z, 1) : 0;
        int pw = __shfl_up_sync(0xffffffffu, cur.w, 1);
        if (lane == 0) { py = carry_y; pz = carry_z; pw = carry_w; }
        if (head >= 3) { carry_y = __shfl_sync(0xffffffffu, cur.y, 31); }
        if (head >= 2) { carry_z = __shfl_sync(0xffffffffu, cur.z, 31); }
        carry_w = __shfl_sync(0xffffffffu, cur.w, 31);
        if (i >= full) { return make_int4(0, 0, 0, 0); }
        if (qidx >= max_aligned_q) { return load_token_quad(raw, i, cnt); }
        if (head == 1) { return make_int4(pw, cur.x, cur.y, cur.z); }
        if (head == 2) { return make_int4(pz, pw, cur.x, cur.y); }
        return make_int4(py, pz, pw, cur.x);
    }

    __device__ __forceinline__ int4 next_quad(int const* raw, int cnt, int base, int full, int lane) {
        return finish_quad(raw, cnt, load_raw(cnt, base, full, lane), base, full, lane);
    }
};

__device__ __forceinline__ void detect_micro(MaskedParams const& p, MaskedPreparation& w) {
    int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int const candidates = load(w.flags + 71);
    int64_t const capacity = int64_t(p.num_pages) * p.page_size;
    if (candidates > 0 && candidates <= int(gridDim.x) * (Warps / 2)) {
        int const pair = warp >> 1, half = warp & 1;
        int const candidate = pair * int(gridDim.x) + int(blockIdx.x);
        bool half_bad = false;
        int start = 0, end = 0, len = 0, full = 0;
        bool fast_ok = false;
        if (candidate < candidates) {
            start = load(w.cand_start + candidate);
            end = start + load(w.cand_len + candidate);
            len = min(4, end - start);
            if (len >= 2) {
                int const c0 = load(w.selected + start);
                int const c1 = load(w.selected + start + 1);
                int const c2 = len > 2 ? load(w.selected + start + 2) : c0;
                int const c3 = len > 3 ? load(w.selected + start + 3) : c0;
                full = min(min(c0, c1), min(c2, c3)) / 4 * 4;
                if (c0 / 4 == c1 / 4 && c0 / 4 == c2 / 4 && c0 / 4 == c3 / 4 && full >= 256) {
                    fast_ok = true;
                    int const mid = ((full >> 1) / 128) * 128;
                    int const b_lo = half ? mid : 0;
                    int const b_hi = half ? full : mid;
                    auto const* a0 = p.page_table + int64_t(start) * p.page_table_batch_stride + b_lo;
                    auto const* a1 = a0 + p.page_table_batch_stride;
                    auto const* a2 = a1 + p.page_table_batch_stride;
                    auto const* a3 = a2 + p.page_table_batch_stride;
                    int const sub_full = b_hi - b_lo;
                    unsigned diff = 0;
                    bool invalid = false;
                    AlignedRowReader rd0, rd1, rd2, rd3;
                    rd0.init(a0, c0 - b_lo, lane);
                    rd1.init(a1, c1 - b_lo, lane);
                    if (len > 2) { rd2.init(a2, c2 - b_lo, lane); }
                    if (len > 3) { rd3.init(a3, c3 - b_lo, lane); }
                    for (int base = 0; base < sub_full; base += 128) {
                        int const i = base + lane * 4;
                        int4 const c0_raw = rd0.load_raw(c0 - b_lo, base, sub_full, lane);
                        int4 const c1_raw = rd1.load_raw(c1 - b_lo, base, sub_full, lane);
                        int4 const v0 = rd0.finish_quad(a0, c0 - b_lo, c0_raw, base, sub_full, lane);
                        if (i < sub_full) {
                            if (capacity <= INT_MAX) {
                                unsigned const cap = unsigned(capacity);
                                invalid |= unsigned(v0.x) >= cap || unsigned(v0.y) >= cap
                                    || unsigned(v0.z) >= cap || unsigned(v0.w) >= cap;
                            } else {
                                invalid |= min(min(v0.x, v0.y), min(v0.z, v0.w)) < 0
                                    || int64_t(max(max(v0.x, v0.y), max(v0.z, v0.w))) >= capacity;
                            }
                        }
                        {
                            int4 const v1 = rd1.finish_quad(a1, c1 - b_lo, c1_raw, base, sub_full, lane);
                            if (i < sub_full) {
                                diff |= unsigned((v1.x ^ v0.x) | (v1.y ^ v0.y) | (v1.z ^ v0.z) | (v1.w ^ v0.w));
                            }
                        }
                        if (len > 2) {
                            int4 const v2 = rd2.next_quad(a2, c2 - b_lo, base, sub_full, lane);
                            if (i < sub_full) {
                                diff |= unsigned((v2.x ^ v0.x) | (v2.y ^ v0.y) | (v2.z ^ v0.z) | (v2.w ^ v0.w));
                            }
                        }
                        if (len > 3) {
                            int4 const v3 = rd3.next_quad(a3, c3 - b_lo, base, sub_full, lane);
                            if (i < sub_full) {
                                diff |= unsigned((v3.x ^ v0.x) | (v3.y ^ v0.y) | (v3.z ^ v0.z) | (v3.w ^ v0.w));
                            }
                        }
                        if (base == 0 && __any_sync(0xffffffffu, invalid || diff)) { half_bad = true; break; }
                    }
                    half_bad |= __any_sync(0xffffffffu, invalid || diff);
                }
            }
        }
        if (half == 1 && lane == 0) { w.dense[pair][0] = half_bad ? 1u : 0u; }
        __syncthreads();
        if (half == 1 || candidate >= candidates) { return; }
        int lead = start, lead_count = start < end ? load(w.selected + start) : 0;
        int checked = start;
        if (fast_ok) {
            bool rejected = half_bad || (w.dense[pair][0] != 0u);
            for (int r = 0; !rejected && r < len; ++r) {
                int const count = load(w.selected + start + r), common = min(count, lead_count);
                auto const* a = p.page_table + int64_t(start + r) * p.page_table_batch_stride;
                auto const* b = p.page_table + int64_t(lead) * p.page_table_batch_stride;
                bool mismatch = false;
                if (lane < count - full) {
                    int const j = full + lane, token = __ldg(a + j);
                    mismatch = token < 0 || int64_t(token) >= capacity
                        || (start + r != lead && j < common && token != __ldg(b + j));
                }
                rejected = __any_sync(0xffffffffu, mismatch);
                if (!rejected && count > lead_count) { lead = start + r; lead_count = count; }
            }
            if (!rejected) { checked = start + len; }
            else { lead = start; lead_count = load(w.selected + start); }
        }
        while (start < end) {
            int stop = end;
            for (int row = checked; row < end; ++row) {
                int const count = load(w.selected + row), common = min(count, lead_count);
                auto const* a = p.page_table + int64_t(row) * p.page_table_batch_stride;
                auto const* b = p.page_table + int64_t(lead) * p.page_table_batch_stride;
                bool const compare = row != lead;
                for (int base = 0; base < count; base += 128) {
                    int const i = base + lane;
                    int const a0 = i < count ? __ldg(a + i) : 0;
                    int const a1 = i + 32 < count ? __ldg(a + i + 32) : 0;
                    int const a2 = i + 64 < count ? __ldg(a + i + 64) : 0;
                    int const a3 = i + 96 < count ? __ldg(a + i + 96) : 0;
                    int const b0 = compare && i < common ? __ldg(b + i) : 0;
                    int const b1 = compare && i + 32 < common ? __ldg(b + i + 32) : 0;
                    int const b2 = compare && i + 64 < common ? __ldg(b + i + 64) : 0;
                    int const b3 = compare && i + 96 < common ? __ldg(b + i + 96) : 0;
                    bool const mismatch = (i < count && (a0 < 0 || int64_t(a0) >= capacity || (compare && i < common && a0 != b0)))
                        || (i + 32 < count && (a1 < 0 || int64_t(a1) >= capacity || (compare && i + 32 < common && a1 != b1)))
                        || (i + 64 < count && (a2 < 0 || int64_t(a2) >= capacity || (compare && i + 64 < common && a2 != b2)))
                        || (i + 96 < count && (a3 < 0 || int64_t(a3) >= capacity || (compare && i + 96 < common && a3 != b3)));
                    if (__any_sync(0xffffffffu, mismatch)) { stop = row; break; }
                }
                if (stop == row) { break; }
                if (count > lead_count) { lead = row; lead_count = count; }
            }
            int const length = stop - start;
            if (length >= 2) {
                if (lane == 0) {
                    int const micro = atomicAdd(w.flags + 70, 1);
                    atomicAdd(w.flags + 17, length);
                    w.micro_start[micro] = start; w.micro_len[micro] = length;
                    w.micro_lead[micro] = lead; w.micro_max[micro] = lead_count;
                    if (int* smap = micro_slot_map_ptr(w, p.total_q)) {
                        smap[start] = micro;
                    }
                }
                for (int row = start + lane; row < stop; row += 32) { w.fallback[row] = 0; }
            }
            start = stop > start ? stop : start + 1;
            if (start < end) {
                lead = start;
                lead_count = load(w.selected + start);
                checked = start;
            }
        }
        return;
    }
    for (int c_base = 0; c_base < candidates; c_base += int(gridDim.x) * Warps) {
        int const candidate = c_base + warp * int(gridDim.x) + int(blockIdx.x);
        if (candidate >= candidates) { break; }
        int start = load(w.cand_start + candidate);
        int const end = start + load(w.cand_len + candidate);
        while (start < end) {
            int stop = end, lead = start;
            int lead_count = load(w.selected + lead);
            int checked = start;
            int const len = min(4, end - start);
            if (len >= 2) {
                auto const* a0 = p.page_table + int64_t(start) * p.page_table_batch_stride;
                auto const* a1 = a0 + p.page_table_batch_stride;
                auto const* a2 = a1 + p.page_table_batch_stride;
                auto const* a3 = a2 + p.page_table_batch_stride;
                int const c0 = lead_count, c1 = load(w.selected + start + 1);
                int const c2 = len > 2 ? load(w.selected + start + 2) : c0;
                int const c3 = len > 3 ? load(w.selected + start + 3) : c0;
                int const full = min(min(c0, c1), min(c2, c3)) / 4 * 4;
                bool const aligned = true;
                if (aligned && c0 / 4 == c1 / 4 && c0 / 4 == c2 / 4 && c0 / 4 == c3 / 4) {
                    unsigned diff = 0;
                    bool invalid = false, rejected = false;
                    AlignedRowReader rd0, rd1, rd2, rd3;
                    rd0.init(a0, c0, lane);
                    rd1.init(a1, c1, lane);
                    if (len > 2) { rd2.init(a2, c2, lane); }
                    if (len > 3) { rd3.init(a3, c3, lane); }
                    for (int base = 0; base < full; base += 128) {
                        int const i = base + lane * 4;
                        int4 const c0_raw = rd0.load_raw(c0, base, full, lane);
                        int4 const c1_raw = rd1.load_raw(c1, base, full, lane);
                        int4 const v0 = rd0.finish_quad(a0, c0, c0_raw, base, full, lane);
                        if (i < full) {
                            if (capacity <= INT_MAX) {
                                unsigned const cap = unsigned(capacity);
                                invalid |= unsigned(v0.x) >= cap || unsigned(v0.y) >= cap
                                    || unsigned(v0.z) >= cap || unsigned(v0.w) >= cap;
                            } else {
                                invalid |= min(min(v0.x, v0.y), min(v0.z, v0.w)) < 0
                                    || int64_t(max(max(v0.x, v0.y), max(v0.z, v0.w))) >= capacity;
                            }
                        }
                        {
                            int4 const v1 = rd1.finish_quad(a1, c1, c1_raw, base, full, lane);
                            if (i < full) {
                                diff |= unsigned((v1.x ^ v0.x) | (v1.y ^ v0.y) | (v1.z ^ v0.z) | (v1.w ^ v0.w));
                            }
                        }
                        if (len > 2) {
                            int4 const v2 = rd2.next_quad(a2, c2, base, full, lane);
                            if (i < full) {
                                diff |= unsigned((v2.x ^ v0.x) | (v2.y ^ v0.y) | (v2.z ^ v0.z) | (v2.w ^ v0.w));
                            }
                        }
                        if (len > 3) {
                            int4 const v3 = rd3.next_quad(a3, c3, base, full, lane);
                            if (i < full) {
                                diff |= unsigned((v3.x ^ v0.x) | (v3.y ^ v0.y) | (v3.z ^ v0.z) | (v3.w ^ v0.w));
                            }
                        }
                        if (base == 0 && __any_sync(0xffffffffu, invalid || diff)) { rejected = true; break; }
                    }
                    rejected |= __any_sync(0xffffffffu, invalid || diff);
                    for (int r = 0; !rejected && r < len; ++r) {
                        int const count = load(w.selected + start + r), common = min(count, lead_count);
                        auto const* a = p.page_table + int64_t(start + r) * p.page_table_batch_stride;
                        auto const* b = p.page_table + int64_t(lead) * p.page_table_batch_stride;
                        bool mismatch = false;
                        if (lane < count - full) {
                            int const j = full + lane, token = __ldg(a + j);
                            mismatch = token < 0 || int64_t(token) >= capacity
                                || (start + r != lead && j < common && token != __ldg(b + j));
                        }
                        rejected = __any_sync(0xffffffffu, mismatch);
                        if (!rejected && count > lead_count) { lead = start + r; lead_count = count; }
                    }
                    if (!rejected) { checked = start + len; }
                    else { lead = start; lead_count = c0; }
                }
            }
            for (int row = checked; row < end; ++row) {
                int const count = load(w.selected + row), common = min(count, lead_count);
                auto const* a = p.page_table + int64_t(row) * p.page_table_batch_stride;
                auto const* b = p.page_table + int64_t(lead) * p.page_table_batch_stride;
                bool const compare = row != lead;
                if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15) == 0) {
                    int const full = count / 4 * 4, shared = common / 4 * 4;
                    for (int base = 0; base < full; base += 256) {
                        int const i = base + lane * 4;
                        int4 a0 = make_int4(0, 0, 0, 0), a1 = a0, b0 = a0, b1 = a0;
                        if (i < full) { a0 = __ldg(reinterpret_cast<int4 const*>(a + i)); }
                        if (i + 128 < full) { a1 = __ldg(reinterpret_cast<int4 const*>(a + i + 128)); }
                        if (compare && i < shared) { b0 = __ldg(reinterpret_cast<int4 const*>(b + i)); }
                        if (compare && i + 128 < shared) { b1 = __ldg(reinterpret_cast<int4 const*>(b + i + 128)); }
                        bool mismatch = false;
                        #pragma unroll 1
                        for (int chunk = 0; chunk < 2; ++chunk) {
                            int const j = i + chunk * 128;
                            int4 const av = chunk ? a1 : a0, bv = chunk ? b1 : b0;
                            if (j < full) {
                                mismatch |= min(min(av.x, av.y), min(av.z, av.w)) < 0 || int64_t(max(max(av.x, av.y), max(av.z, av.w))) >= capacity;
                                if (compare && j < shared) { mismatch |= av.x != bv.x || av.y != bv.y || av.z != bv.z || av.w != bv.w; }
                                else if (compare && j < common) {
                                    mismatch |= av.x != __ldg(b + j);
                                    if (j + 1 < common) { mismatch |= av.y != __ldg(b + j + 1); }
                                    if (j + 2 < common) { mismatch |= av.z != __ldg(b + j + 2); }
                                }
                            }
                        }
                        if (__any_sync(0xffffffffu, mismatch)) { stop = row; break; }
                    }
                    bool mismatch = false;
                    if (stop != row && lane < count % 4) {
                        int const j = full + lane, token = __ldg(a + j);
                        mismatch = token < 0 || int64_t(token) >= capacity || (compare && j < common && token != __ldg(b + j));
                    }
                    if (__any_sync(0xffffffffu, mismatch)) { stop = row; }
                } else {
                    for (int base = 0; base < count; base += 128) {
                        int const i = base + lane;
                        int const a0 = i < count ? __ldg(a + i) : 0;
                        int const a1 = i + 32 < count ? __ldg(a + i + 32) : 0;
                        int const a2 = i + 64 < count ? __ldg(a + i + 64) : 0;
                        int const a3 = i + 96 < count ? __ldg(a + i + 96) : 0;
                        int const b0 = compare && i < common ? __ldg(b + i) : 0;
                        int const b1 = compare && i + 32 < common ? __ldg(b + i + 32) : 0;
                        int const b2 = compare && i + 64 < common ? __ldg(b + i + 64) : 0;
                        int const b3 = compare && i + 96 < common ? __ldg(b + i + 96) : 0;
                        bool const mismatch = (i < count && (a0 < 0 || int64_t(a0) >= capacity || (compare && i < common && a0 != b0)))
                            || (i + 32 < count && (a1 < 0 || int64_t(a1) >= capacity || (compare && i + 32 < common && a1 != b1)))
                            || (i + 64 < count && (a2 < 0 || int64_t(a2) >= capacity || (compare && i + 64 < common && a2 != b2)))
                            || (i + 96 < count && (a3 < 0 || int64_t(a3) >= capacity || (compare && i + 96 < common && a3 != b3)));
                        if (__any_sync(0xffffffffu, mismatch)) { stop = row; break; }
                    }
                }
                if (stop == row) { break; }
                if (count > lead_count) { lead = row; lead_count = count; }
            }
            int const length = stop - start;
            if (length >= 2) {
                if (lane == 0) {
                    int const micro = atomicAdd(w.flags + 70, 1);
                    atomicAdd(w.flags + 17, length);
                    w.micro_start[micro] = start; w.micro_len[micro] = length;
                    w.micro_lead[micro] = lead; w.micro_max[micro] = lead_count;
                    if (int* smap = micro_slot_map_ptr(w, p.total_q)) {
                        smap[start] = micro;
                    }
                }
                for (int row = start + lane; row < stop; row += 32) { w.fallback[row] = 0; }
            }
            start = stop > start ? stop : start + 1;
        }
    }
}

__device__ __forceinline__ void detect_micro_remainders(MaskedParams const& p, MaskedPreparation& w) {
    int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int64_t const capacity = int64_t(p.num_pages) * p.page_size;
    bool native = false;
    for (int row = int(blockIdx.x) * Warps + warp; row < p.total_q; row += int(gridDim.x) * Warps) {
        if (!load(w.fallback_q + row)) { continue; }
        int const count = load(w.selected + row);
        auto const* tokens = p.page_table + int64_t(row) * p.page_table_batch_stride;
        bool invalid = count == 0;
        for (int base = 0; base < count && !invalid; base += 128) {
            int const i = base + lane;
            int const a0 = i < count ? __ldg(tokens + i) : 0;
            int const a1 = i + 32 < count ? __ldg(tokens + i + 32) : 0;
            int const a2 = i + 64 < count ? __ldg(tokens + i + 64) : 0;
            int const a3 = i + 96 < count ? __ldg(tokens + i + 96) : 0;
            invalid = __any_sync(0xffffffffu,
                (i < count && (a0 < 0 || int64_t(a0) >= capacity))
                || (i + 32 < count && (a1 < 0 || int64_t(a1) >= capacity))
                || (i + 64 < count && (a2 < 0 || int64_t(a2) >= capacity))
                || (i + 96 < count && (a3 < 0 || int64_t(a3) >= capacity)));
        }
        if (invalid) { native = true; continue; }
        if (lane == 0) {
            int const micro = atomicAdd(w.flags + 70, 1);
            w.micro_start[micro] = row; w.micro_len[micro] = 1;
            w.micro_lead[micro] = row; w.micro_max[micro] = count;
            if (int* smap = micro_slot_map_ptr(w, p.total_q)) {
                smap[row] = micro;
            }
            w.fallback[row] = w.fallback_q[row] = 0;
        }
    }
    if (__syncthreads_or(native) && threadIdx.x == 0) { atomicOr(w.flags + 71, 1); }
}

template<class Params, class Work>
__device__ __forceinline__ void gather(Params const& p, Work const& w, int width,
    int run, int head, int tile) {
    if (load(w.used_q + run) == 0) { return; }
    int const count = load(w.used_k + run), group = load(w.sources + run);
    auto const* d = w.chunks + group * Descriptor;
    int const source_row = load(d);
    for (int index = threadIdx.x; index < 32 * 32; index += Threads) {
        int const token = tile * 32 + index / 32, column = index % 32;
        if (token >= (count + 63) / 64 * 64) { continue; }
        int64_t const destination = ((int64_t(run) * width + token) * p.h_k + head) * 32 + column;
        uint4 key = make_uint4(0, 0, 0, 0), value = key;
        if (token < count) {
            int const selected_index = load(d + 5) ? load(w.shared + int64_t(group) * width + token) : token;
            int const physical = __ldg(p.page_table + int64_t(source_row) * p.page_table_batch_stride + selected_index);
            int const page = physical / p.page_size, offset = physical % p.page_size;
            int64_t const ks = int64_t(page) * (p.k_batch_stride / 8) + int64_t(offset) * (p.k_row_stride / 8) + head * (p.k_head_stride / 8) + column;
            int64_t const vs = int64_t(page) * (p.v_batch_stride / 8) + int64_t(offset) * (p.v_row_stride / 8) + head * (p.v_head_stride / 8) + column;
            key = static_cast<uint4 const*>(p.k_ptr)[ks]; value = static_cast<uint4 const*>(p.v_ptr)[vs];
        }
        static_cast<uint4*>(w.k)[destination] = key; static_cast<uint4*>(w.v)[destination] = value;
    }
}

__device__ __forceinline__ void discover_masked_segments(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const capacity = min(p.total_q, 256);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    int const limit = w.mask_stride * 64;
    for (int base = int(blockIdx.x) * Threads; base < p.total_q; base += int(gridDim.x) * Threads) {
        int const row = base + threadIdx.x;
        bool start = row == 0;
        if (row > 0 && row < p.total_q) {
            int const previous = load(w.selected + row - 1), count = load(w.selected + row);
            bool continuation = previous > 0 && previous < 2048 && count == previous + 1;
            if (previous >= 2048 && previous <= 2051 && count >= 2048 && count <= 2051
                && (((count - 2048) == ((previous - 2048 + 1) & 3)) || (previous == 2048 && count == 2048))) {
                int const a = __ldg(p.page_table + int64_t(row - 1) * p.page_table_batch_stride);
                int const b = __ldg(p.page_table + int64_t(row) * p.page_table_batch_stride);
                continuation = int64_t(a) - b < limit && int64_t(b) - a < limit;
                if (!continuation) {
                    auto const* pt = p.page_table + int64_t(row) * p.page_table_batch_stride;
                    int const b_mid = __ldg(pt + count / 2), b_last = __ldg(pt + count - 1);
                    continuation = int64_t(max(b, max(b_mid, b_last))) - min(b, min(b_mid, b_last)) >= limit;
                }
            }
            if (w.descale_grp && !descale_same_at(w.descale_grp, row)) { continuation = false; }
            start = !continuation;
        }
        int const lane = threadIdx.x % 32;
        unsigned const mask = __ballot_sync(0xffffffffu, row < p.total_q && start);
        int slot = 0;
        if (lane == 0 && mask) { slot = atomicAdd(w.flags + 12, __popc(mask)); }
        slot = __shfl_sync(0xffffffffu, slot, 0) + __popc(mask & ((1u << lane) - 1u));
        if (row < p.total_q && start && slot < capacity) { mw.cu_q_masked[slot] = row; }
    }
}

__device__ __forceinline__ void compact_masked_segments(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const capacity = min(p.total_q, 256);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    if (blockIdx.x != 0) { return; }
    int const segments = load(w.flags + 12);
    __syncthreads();
    if (threadIdx.x == 0) {
        w.flags[12] = min(segments, capacity);
        w.flags[14] = segments > capacity;
    }
    if (segments <= capacity) {
        auto* sorted = reinterpret_cast<int*>(w.dense);
        unsigned n_pow2 = 1u;
        while (n_pow2 < unsigned(segments)) { n_pow2 <<= 1; }
        if (threadIdx.x < int(n_pow2)) { sorted[threadIdx.x] = threadIdx.x < segments ? load(mw.cu_q_masked + threadIdx.x) : INT_MAX; }
        __syncthreads();
        for (unsigned width = 2; width <= n_pow2; width *= 2) {
            for (unsigned distance = width / 2; distance; distance /= 2) {
                if (threadIdx.x < int(n_pow2)) {
                    unsigned const partner = threadIdx.x ^ distance;
                    if (partner > threadIdx.x) {
                        int const a = sorted[threadIdx.x], b = sorted[partner];
                        bool const ascending = (threadIdx.x & width) == 0;
                        sorted[threadIdx.x] = ascending ? min(a, b) : max(a, b);
                        sorted[partner] = ascending ? max(a, b) : min(a, b);
                    }
                }
                __syncthreads();
            }
        }
        if (threadIdx.x < segments) { mw.cu_q_masked[threadIdx.x] = sorted[threadIdx.x]; }
    }
    if (threadIdx.x >= min(segments, capacity) && threadIdx.x <= capacity) { mw.cu_q_masked[threadIdx.x] = p.total_q; }
    for (int r = threadIdx.x; r < capacity; r += Threads) {
        mw.cu_k_masked[r] = INT_MAX;
        mw.used_k_masked[r] = mw.used_q_masked[r] = -1;
    }
}

constexpr int Fp8SplitFirst = 2304;
constexpr int Fp8SplitStep = 56;

__device__ __forceinline__ int compute_req_limit(
    MaskedParams const& p, int requests, int visible0, int64_t max_vis, bool high_overlap, bool med_overlap, int limit,
    bool request_suffixes = false
) {
    if (p.is_e4m3) {
        if (p.h < 12 * p.h_k) { return limit; }
        int cutoff;
        if (p.h == 16 * p.h_k) {
            cutoff = p.total_q >= 4096
                ? (high_overlap ? 2048 : (request_suffixes || med_overlap) ? 2560 : 2816)
                : (high_overlap ? 2816 : (request_suffixes || med_overlap) ? 3328 : 3584);
        } else if (p.h == 12 * p.h_k) {
            cutoff = p.total_q >= 4096
                ? (high_overlap ? 2560 : 3072)
                : (high_overlap ? 3072 : (request_suffixes || med_overlap) ? 3840 : 4096);
        } else { return limit; }
        return max_vis - cutoff < 256 ? limit : min(limit, cutoff);
    }
    // Split only after the multi-request probe, leaving other routes unchanged.
    if (request_suffixes) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        if (p.h == 16 * p.h_k) {
            return min(limit, 2464);
        }
#endif
        bool const long_gqa16_suffix = p.h == 16 * p.h_k && requests > 1
            && int64_t(p.num_pages / requests) * p.page_size > 6400;
        return min(limit, (p.total_q >= 24576 && !long_gqa16_suffix) ? 3328 : 2816);
    }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    if (p.h == 16 * p.h_k && requests == 1 && max_vis > 2464) {
        int const wave_r = max(1, (p.num_sm * 4) / p.h_k) * 4;
        int const want = min(p.total_q, max(0, int(max_vis) - 2464));
        int const full_w = want / wave_r;
        int const rem_r = want - full_w * wave_r;
        int const waves = max(1, (rem_r * 3 >= wave_r * 2) ? (full_w + 1) : full_w);
        int const cap = max(2048, int(max_vis) - waves * wave_r);
        return min(limit, cap);
    }
#else
    if (p.h == 16 * p.h_k && requests == 1 && (high_overlap || med_overlap) && max_vis > 3584) {
        return min(limit, (p.h_k <= 2 && max_vis <= 6396) ? 3072 : 2688);
    }
#endif
    bool const split_gqa16 = p.h == 16 * p.h_k && (
        (high_overlap && p.h_k >= 2 && int64_t(p.total_q) * p.h >= 64000)
        || (p.h_k == 1 && ((high_overlap && int64_t(p.total_q) * p.h >= 120000) || max_vis > 3584)));
    bool const extend_gqa12 = p.h == 12 && p.h_k == 1 && !high_overlap && max_vis <= 6400 && p.total_q <= 4096;
    bool const mid_gqa12 = p.h == 12 * p.h_k && ((!high_overlap && max_vis <= 5120) || (p.h_k == 1 && visible0 > 1536 && max_vis <= 5120 && p.total_q <= 4096));
    bool const split_gqa12 = high_overlap && p.h == 12 * p.h_k && !mid_gqa12 && max_vis > 3840 && int64_t(p.total_q) * p.h >= 96000;
    if (p.h == 12 * p.h_k) {
        if (extend_gqa12) { return limit; }
        if (split_gqa12) { return 2048; }
        if (!high_overlap && !med_overlap && p.total_q < 12288) { return limit; }
        if (mid_gqa12) { return 5120; }
        bool const short_prefix = visible0 <= 2048
            || (requests > 1 && visible0 <= 3072 && int64_t(p.total_q) * p.h < 150000);
        return short_prefix && max_vis <= 3840 && p.total_q < 12288 ? 3840 : 3584;
    }
    if (p.h == 16 * p.h_k) {
        if (split_gqa16) { return 2048; }
        return med_overlap ? 3584 : limit;
    }
    return limit;
}

// For a partially occupied GQA16 prefix tile, extend its last rows only
// while both the query tile count and its causal N64 depth stay unchanged.
// Price the same boundary that the row-validation pass will consume.
__device__ __forceinline__ int masked_prefix_rows_gqa16(int rows, int visible, int cap, int limit) {
    int const raw = visible > 0 ? min(rows, max(0, cap + 1 - visible)) : 0;
    if (raw <= 0 || raw >= rows) { return raw; }
    int const tile_end = (raw + 15) & ~15;
    int const causal_end = ((visible + raw + 62) & ~63) + 1 - visible;
    return min(min(limit + 1 - visible, rows), min(tile_end, causal_end));
}

__device__ __forceinline__ void masked_anchors_and_guard(unsigned address, bool early = false, bool pre_inited = false, bool run_guard = false) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const capacity = w.loc ? w.requests : min(p.total_q, 256);
    int const requests = w.loc ? w.requests : load(w.flags + 12);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int const limit = w.mask_stride * 64;
    auto grid = cooperative_groups::this_grid();
    if (!pre_inited && (w.loc || !early)) {
        for (int request = int(blockIdx.x) * Threads + threadIdx.x; request < capacity; request += int(gridDim.x) * Threads) {
            mw.cu_k_masked[request] = INT_MAX;
            mw.used_k_masked[request] = mw.used_q_masked[request] = -1;
        }
        grid.sync();
    }
    for (int work = warp * int(gridDim.x) + int(blockIdx.x); work < requests * 17; work += int(gridDim.x) * Warps) {
        int const request = work / 17, sample = work % 17;
        int const begin = w.loc ? location(w.loc, request, p.total_q) : load(mw.cu_q_masked + request);
        int const end = w.loc ? location(w.loc, request + 1, p.total_q) : load(mw.cu_q_masked + request + 1);
        int const count = request < requests && begin < end ? load(w.selected + begin) : 0;
        bool const dense = count < 2048 && (end == begin + 1 || (count > 0 && load(w.selected + begin + 1) == count + 1));
        bool eligible = count > 0 && count <= 2051 && (dense || count >= 2048);
        if (early && eligible && end > begin + 1) { eligible = (load(w.selected + begin + 1) & 3) == ((count + 1) & 3); }
        if (!eligible || (dense && sample)) { continue; }
        int const samples = min(end - begin, 16);
        if (sample < 16 && sample >= samples) { continue; }
        int row = begin;
        if (sample == 16) {
            while (row < min(end, begin + 4) && !(load(w.selected + row) & 3)) { ++row; }
            if (row == min(end, begin + 4)) { continue; }
        } else if (sample) { row += int(int64_t(sample) * (end - begin - 1) / max(1, samples - 1)); }
        auto const* table = p.page_table + int64_t(row) * p.page_table_batch_stride;
        int const count_row = load(w.selected + row);
        int lo = INT_MAX, hi = -1;
        {
            int const head = min(count_row, int((16u - (reinterpret_cast<uintptr_t>(table) & 15u)) & 15u) >> 2);
            if (lane < head) { int const token = __ldg(table + lane); lo = min(lo, token); hi = max(hi, token); }
            auto const* atable = table + head;
            int const rem = count_row - head;
            int const full = rem / 4 * 4;
            for (int base = 0; base < full; base += 256) {
                int const i = base + lane * 4;
                int4 v0 = make_int4(INT_MAX, INT_MAX, INT_MAX, INT_MAX), v1 = v0;
                if (i < full) { v0 = __ldg(reinterpret_cast<int4 const*>(atable + i)); }
                if (i + 128 < full) { v1 = __ldg(reinterpret_cast<int4 const*>(atable + i + 128)); }
                if (i < full) { lo = min(lo, min(min(v0.x, v0.y), min(v0.z, v0.w))); hi = max(hi, max(max(v0.x, v0.y), max(v0.z, v0.w))); }
                if (i + 128 < full) { lo = min(lo, min(min(v1.x, v1.y), min(v1.z, v1.w))); hi = max(hi, max(max(v1.x, v1.y), max(v1.z, v1.w))); }
            }
            if (lane < rem - full) { int const token = __ldg(atable + full + lane); lo = min(lo, token); hi = max(hi, token); }
        }
        for (int d = 16; d; d /= 2) { lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, d)); hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, d)); }
        if (lane == 0) {
            if (sample != 16) { atomicMin(mw.cu_k_masked + request, lo); }
            if (sample == 0) { mw.used_k_masked[request] = lo >= 0 && int64_t(hi) - lo < limit && int64_t(hi) < int64_t(p.num_pages) * p.page_size ? hi : -1; }
            if (sample == 16) { mw.used_q_masked[request] = hi; }
        }
    }
    grid.sync();
    bool const fused_b0 = run_guard && capacity <= Threads;
    auto finalize_req = [&](int request) {
        int const begin = w.loc ? location(w.loc, request, p.total_q) : load(mw.cu_q_masked + request);
        int const end = w.loc ? location(w.loc, request + 1, p.total_q) : load(mw.cu_q_masked + request + 1);
        int const count = request < requests && begin < end ? load(w.selected + begin) : 0;
        int const lo = load(mw.cu_k_masked + request), hi = load(mw.used_k_masked + request);
        bool eligible = hi >= 0 && lo >= 0 && lo != INT_MAX;
        if (eligible && w.descale_grp) {
            eligible &= range_descale_uniform(w.descale_grp, begin, end);
        }
        int visible = count;
        if (eligible && count >= 2048) {
            int probe = begin;
            while (probe < min(end, begin + 4) && !(load(w.selected + probe) & 3)) { ++probe; }
            if (probe < min(end, begin + 4)) { visible = load(mw.used_q_masked + request) - lo + 1 - (probe - begin); }
            else { visible = (hi - lo + 4) / 4 * 4; eligible = end == begin + 1; }
            eligible = eligible && visible >= 2048 && visible <= limit && int64_t(lo) + visible <= int64_t(p.num_pages) * p.page_size;
        }
        int const visible0 = visible;
        int64_t const max_vis = int64_t(visible0) + (end - begin - 1);
        bool const request_suffixes = requests > 1 && load(w.flags + 75) == 1;
        int const req_limit = compute_req_limit(p, requests, visible0, max_vis,
            load(w.flags + 79) != 0, load(w.flags + 77) != 0, limit, request_suffixes);
        if (early && eligible && max_vis > req_limit) { atomicOr(w.flags + 15, 1); }
        bool const gqa16_short = w.loc && requests == 1
            && (p.is_e4m3 ? (p.total_q >= 256)
                : (((p.h == 16 * p.h_k && p.total_q >= (p.h_k >= 2 ? 768 : 1024))
                    || (p.h == 12 * p.h_k && p.total_q >= 768))
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                   && int64_t(p.num_pages) * p.page_size <= (p.h == 16 * p.h_k ? 2560 : 3584)));
#else
                   && int64_t(p.num_pages) * p.page_size <= 3584));
#endif
        if (eligible && visible >= 2048) {
            // A split request still needs its anchor to verify the masked prefix.
            bool const fp8_prefix = p.is_e4m3 && (request_suffixes && p.h >= 12 * p.h_k
                ? visible <= Fp8SplitFirst + 31 * Fp8SplitStep
                : req_limit < limit && visible <= req_limit && max_vis <= limit);
            eligible = (gqa16_short || p.total_q >= 2048) && (max_vis <= req_limit || fp8_prefix);
        }
        bool const worth_dense = max_vis > 512 || (max_vis >= 64 && short_dense_work(p.total_q, p.h, p.h_k));
        if (p.total_q < 2048 && p.h >= 12 * p.h_k) { eligible &= worth_dense; }
        if (eligible && worth_dense) { atomicOr(w.flags + 13, 1); }
        mw.cu_q_masked[request] = begin;
        mw.cu_k_masked[request] = eligible ? lo : -1;
        if (eligible) { atomicAdd(w.flags + 11, 1); }
        mw.used_q_masked[request] = 0;
        mw.used_k_masked[request] = eligible ? visible : 0;
    };
    if (fused_b0) {
        if (blockIdx.x == 0) {
            if (threadIdx.x < capacity) { finalize_req(threadIdx.x); }
            if (threadIdx.x == 0) {
                w.flags[9] = w.flags[10] = 0;
                if (w.loc) { mw.cu_q_masked[capacity] = p.total_q; }
                mw.cu_k_masked[capacity] = int64_t(p.num_pages) * p.page_size;
            }
            __syncthreads();
        }
    } else {
        for (int request = int(blockIdx.x) * Threads + threadIdx.x; request < capacity; request += int(gridDim.x) * Threads) {
            finalize_req(request);
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            w.flags[9] = w.flags[10] = 0;
            if (w.loc) { mw.cu_q_masked[capacity] = p.total_q; }
            mw.cu_k_masked[capacity] = int64_t(p.num_pages) * p.page_size;
        }
        if (run_guard) { grid.sync(); }
    }
}

__device__ __forceinline__ void masked_anchors(unsigned address, bool early = false) {
    masked_anchors_and_guard(address, early, false, false);
}

__device__ __forceinline__ void guard_masked(unsigned address) {
    if (blockIdx.x != 0) { return; }
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const capacity = w.loc ? w.requests : min(p.total_q, 256);
    int const requests = w.loc ? w.requests : load(w.flags + 12);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    int tiles = 0;
    bool low_prefix = false;
    for (int request = threadIdx.x; request < requests; request += Threads) {
        int const visible = load(mw.used_k_masked + request);
        if (!visible) { continue; }
        low_prefix |= visible < 2048;
        int const length = load(mw.cu_q_masked + request + 1) - load(mw.cu_q_masked + request);
        int const bm = masked_block_m(p.is_e4m3, p.h, p.h_k, true);
        tiles += (length * (p.h / p.h_k) + bm - 1) / bm;
    }
    bool const any_low = __syncthreads_or(low_prefix);
    for (int d = 16; d; d /= 2) { tiles += __shfl_down_sync(0xffffffffu, tiles, d); }
    auto* scratch = reinterpret_cast<int*>(w.dense);
    int const lane = threadIdx.x % 32;
    if (lane == 0) { scratch[threadIdx.x / 32] = tiles; }
    __syncthreads();
    if (threadIdx.x < 32) {
        tiles = lane < Warps ? scratch[lane] : 0;
        for (int d = 16; d; d /= 2) { tiles += __shfl_down_sync(0xffffffffu, tiles, d); }
        // One lane per candidate split. Compare the area of the causal
        // prefixes with the number of waves of Group4Prefix CTAs. Each
        // group needs a separate main-kernel CTA for each KV head.
        if (requests > 1 && w.loc && load(w.flags + 75) == 1) {
            if (p.is_e4m3 && p.h < 12 * p.h_k) {
                if (!lane) { w.flags[74] = w.mask_stride * 64; }
            } else {
                bool const paired_gqa16 = w.union_max_group == 8 && p.h == 16 * p.h_k;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                int const first_limit = p.is_e4m3 ? Fp8SplitFirst : (p.h == 16 * p.h_k ? 2048 : 2560);
#else
                int const first_limit = p.is_e4m3 ? Fp8SplitFirst : 2560;
#endif
                int const step = p.is_e4m3 ? Fp8SplitStep : paired_gqa16 ? 24 : 32;
                int const cap = min(w.mask_stride * 64, first_limit + lane * step);
                bool const eight = w.union_max_group == 8;
                bool const four = w.union_max_group == 4;
                int count = 0, work = 0;
                for (int r = 0; r < requests; ++r) {
                    int const visible = load(mw.used_k_masked + r);
                    int const rows = load(w.loc + r + 1) - load(w.loc + r);
                    int const prefix = paired_gqa16
                        ? masked_prefix_rows_gqa16(rows, visible, cap, w.mask_stride * 64)
                        : visible > 0 ? min(rows, max(0, cap + 1 - visible)) : 0;
                    int const n = rows - prefix;
                    count += four ? (n + 3) / 4 : eight ? (n + 7) / 8 : (n + 4) / 5;
                    if (paired_gqa16) {
                        // Price the causal N64 steps, including the partial tail tile.
                        auto causal_steps = [](int z) { return ((z >> 2) + 1) * ((z >> 2) * 2 + (z & 3)); };
                        int const first_tile = (visible + 14) >> 4;
                        int const full_tiles = max(0, prefix - 1) >> 4;
                        int const last_steps = prefix ? (visible + prefix + 62) >> 6 : 0;
                        work += 1024 * (causal_steps(first_tile + full_tiles) - causal_steps(first_tile) + last_steps);
                    } else { work += prefix * (2 * visible + prefix - 1) / 2; }
                }
                bool const wide_wave = !p.is_e4m3 && ((four && p.h == 16 * p.h_k) || (w.union_max_group == 5 && p.h == 12 * p.h_k));
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                (void)wide_wave;
                int const wave = max(1, (p.num_sm * 4) / p.h_k);
#else
                int const wave = max(1, (wide_wave ? 4 : 2) * int(gridDim.x) / p.h_k);
#endif
                int const target = ((count + wave - 1) / wave) * wave;
                // Weight the last wave separately from the number of active groups.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                float const gqa16_wdiv = 2500.f;
#else
                float const gqa16_wdiv = 2900.f;
#endif
                float const score = four
                    ? float(work) / (p.is_e4m3 ? 3000.f : p.h == 16 * p.h_k ? gqa16_wdiv : 2600.f) + 3.6f * target + 0.4f * count
                    : eight
                    ? paired_gqa16 ? float(work) / float(3340 - 112 * min(4, p.h_k)) + 6.40f * target + 1.60f * count
                                   : float(work) / 3024.f + 7.2f * target + 0.8f * count
                    : float(work) / (p.is_e4m3 ? 3900.f : 3232.f) + 4.5f * target + 0.5f * count;
                int winner = min(int(score), INT_MAX / 32) * 32 + lane;
                for (int d = 16; d; d >>= 1) { winner = min(winner, __shfl_xor_sync(0xffffffffu, winner, d)); }
                // Later schedulers reuse this word outside multi-request verification.
                if (!lane) { w.flags[74] = min(w.mask_stride * 64, first_limit + (winner & 31) * step); }
            }
        }
        if (lane == 0) {
            w.flags[68] = 0;
            w.flags[69] = p.total_q;
            if (!any_low && tiles * p.h_k < 78) {
                if (!p.is_e4m3 && p.h >= 12 * p.h_k && load(w.flags + 79) != 0) { w.flags[11] = 0; w.flags[14] = 1; }
            }
        }
    }
}

__device__ __forceinline__ bool verify_row_marks_and_emit(
    MaskedPreparation& w, MaskedWorkspace const& mw,
    int const* table, int count, int visible, int anchor, bool safe_i32,
    int slot, int stride, int warp, int lane
) {
    bool const is_dense = visible <= 2048;
    int const full = visible >> 2;
    int const full_tokens = count & ~3;
    int const words = (full + 31) >> 5;
    uint8_t* marks = w.vm.seen[warp];
    uint32_t* seen = reinterpret_cast<uint32_t*>(marks);
    bool inv = false;
    if (full_tokens > 0 || !is_dense) {
        if (is_dense) {
            int const clear_u4 = (full + 15) >> 4;
            for (int i = lane; i < clear_u4; i += 32) {
                reinterpret_cast<uint4*>(marks)[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            for (int i = lane; i < words; i += 32) { seen[i] = 0u; }
        }
        __syncwarp();
    }
    if (full_tokens > 0) {
        uint32_t const u_anchor = uint32_t(anchor);
        uint32_t const u_full = uint32_t(full);
        int const shift = int((reinterpret_cast<uintptr_t>(table) & 15u) >> 2);
        auto run_batches = [&](auto ld_fn) {
            #pragma unroll 1
            for (int batch = 0; batch < full_tokens; batch += 512) {
                int4 pkt[4];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int const i = batch + lane * 4 + n * 128;
                    pkt[n] = i < full_tokens ? ld_fn(table + i) : make_int4(0, 0, 0, 0);
                }
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    int const i = batch + lane * 4 + n * 128;
                    if (i < full_tokens) {
                        int4 const v = pkt[n];
                        uint32_t const ux = uint32_t(v.x);
                        uint32_t const off = ux - u_anchor;
                        uint32_t const b = off >> 2;
                        bool const ok = (((off & 3u) | (uint32_t(v.y) ^ (ux + 1u)) | (uint32_t(v.z) ^ (ux + 2u)) | (uint32_t(v.w) ^ (ux + 3u))) == 0u)
                            && b < u_full
                            && (safe_i32 || (v.x >= anchor && v.x <= INT_MAX - 3));
                        inv |= !ok;
                        if (ok) {
                            if (is_dense) {
                                marks[b] = 1;
                            } else {
                                uint32_t const bit = 1u << (b & 31u);
                                inv |= (atomicOr(seen + (b >> 5), bit) & bit) != 0u;
                            }
                        }
                    }
                }
            }
        };
        if (shift == 0) {
            run_batches([](int const* q) { return __ldg(reinterpret_cast<int4 const*>(q)); });
        } else if (shift == 2) {
            run_batches([](int const* q) {
                int2 const a = __ldg(reinterpret_cast<int2 const*>(q));
                int2 const b = __ldg(reinterpret_cast<int2 const*>(q + 2));
                return make_int4(a.x, a.y, b.x, b.y);
            });
        } else {
            run_batches([](int const* q) {
                int const a = __ldg(q);
                int2 const m = __ldg(reinterpret_cast<int2 const*>(q + 1));
                int const b = __ldg(q + 3);
                return make_int4(a, m.x, m.y, b);
            });
        }
        __syncwarp();
        if (is_dense) {
            uint4 const* m4 = reinterpret_cast<uint4 const*>(marks);
            for (int i = lane; i < (full >> 4); i += 32) {
                uint4 const v = m4[i];
                inv |= ((v.x & v.y & v.z & v.w) != 0x01010101u);
            }
            if (lane < (full & 15)) { inv |= (marks[(full & ~15) + lane] != 1); }
        }
    }
    if (lane < (count & 3)) {
        inv |= int64_t(__ldg(table + full_tokens + lane)) != int64_t(anchor) + 4 * full + lane;
    }
    if (__any_sync(0xffffffffu, inv)) { return false; }
    if (!is_dense) {
        int const u32_words = (stride + 1) >> 1;
        for (int word = lane; word < u32_words; word += 32) {
            uint32_t bits = word < words ? seen[word] : 0u;
            if ((visible & 3) && word == (full >> 5)) { bits |= 1u << (full & 31); }
            if (word * 2 + 1 < stride) {
                reinterpret_cast<uint32_t*>(mw.mask_bits + slot)[word] = bits;
            } else {
                mw.mask_bits[slot + word * 2] = uint16_t(bits);
            }
        }
    }
    return true;
}

__device__ __forceinline__ bool verify_row_identity(
    int const* table, int count, int anchor, bool safe_i32, int lane
) {
    if (__ldg(table) != anchor || (count > 4 && int64_t(__ldg(table + 4)) != int64_t(anchor) + 4)) {
        return false;
    }
    bool identity = true;
    if (safe_i32) {
        int const head = min(count, int((16u - (reinterpret_cast<uintptr_t>(table) & 15u)) & 15u) >> 2);
        if (lane < head) { identity &= __ldg(table + lane) == anchor + lane; }
        table += head; anchor += head; count -= head;
        int const full_tokens = count & ~3;
        for (int base = 0; base < full_tokens; base += 256) {
            int const i = base + lane * 4;
            int4 v0 = make_int4(0, 0, 0, 0), v1 = v0;
            if (i < full_tokens) v0 = __ldg(reinterpret_cast<int4 const*>(table + i));
            if (i + 128 < full_tokens) v1 = __ldg(reinterpret_cast<int4 const*>(table + i + 128));
            if (i < full_tokens) {
                int const e0 = anchor + i;
                identity &= v0.x == e0 && v0.y == e0 + 1 && v0.z == e0 + 2 && v0.w == e0 + 3;
            }
            if (i + 128 < full_tokens) {
                int const e1 = anchor + i + 128;
                identity &= v1.x == e1 && v1.y == e1 + 1 && v1.z == e1 + 2 && v1.w == e1 + 3;
            }
        }
        if (lane < (count & 3)) { identity &= __ldg(table + full_tokens + lane) == anchor + full_tokens + lane; }
    } else {
        for (int i = lane; i < count; i += 32) { identity &= int64_t(__ldg(table + i)) == int64_t(anchor) + i; }
    }
    return __all_sync(0xffffffffu, identity);
}

static __device__ __forceinline__ void verify_dense_smem(unsigned address, bool pre_inited_offsets = false) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const requests = w.loc ? w.requests : load(w.flags + 12);
    int const capacity = w.loc ? w.requests : min(p.total_q, 256);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int const tot_w = int(gridDim.x) * Warps;
    int const g_warp = int(blockIdx.x) * Warps + warp;
    int cur_req = 0, cur_end = w.vm.req_loc[1];
    // Use uint32_t marks[516] in seen[warp][2064]: 0..511 valid quads + 512 invalid sink.
    // Forceinline eliminates 2x per-row stub calls (__syncwarp / __any_sync pipe_flush).
    uint32_t* marks = reinterpret_cast<uint32_t*>(w.vm.seen[warp]);
    {
        uint4* m4 = reinterpret_cast<uint4*>(marks);
        uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int k = 0; k < 4; ++k) { m4[k * 32 + lane] = z4; }
    }
    __syncwarp();
    uint32_t tag = 1u;
    for (int wave = 0; ; ++wave) {
        int const r_idx = wave * tot_w + ((wave & 1) ? (tot_w - 1 - g_warp) : g_warp);
        if (r_idx >= p.total_q) { break; }
        int const row = (requests == 1) ? (p.total_q - 1 - r_idx) : r_idx;
        if (requests > 1 && row >= cur_end) {
            int lo = cur_req, hi = requests;
            while (hi - lo > 1) {
                int const mid = (lo + hi) >> 1;
                if (w.vm.req_loc[mid] <= row) { lo = mid; } else { hi = mid; }
            }
            cur_req = lo;
            cur_end = w.vm.req_loc[lo + 1];
        }
        int const visible = w.vm.req_vis0[cur_req] + row - w.vm.req_loc[cur_req];
        int const count = __ldg(w.selected + row);
        if (count != visible || count <= 0) {
            if (lane == 0) {
                mw.mask_offsets[row] = -2;
                if (row < load(w.flags + 69)) { atomicMin(w.flags + 69, row); }
            }
            continue;
        }
        int const anchor = w.vm.req_anc[cur_req];
        int const* table = p.page_table + int64_t(row) * p.page_table_batch_stride;
        int const full = visible >> 2, full_tokens = count & ~3;
        int const tail_rem = count & 3;
        bool inv = false;
        // Issue tail load BEFORE __syncwarp() so it overlaps completely with main quad loads.
        int const tail_tok = (lane < tail_rem) ? __ldg(table + full_tokens + lane) : 0;
        if (full_tokens > 0) {
            uint32_t const u_anchor = uint32_t(anchor), u_full = uint32_t(full);
            int const shift = int((reinterpret_cast<uintptr_t>(table) & 15u) >> 2);
            int const* row_ptr = table + lane * 4;
            auto check_mark = [&](int4 const v) {
                uint32_t const ux = uint32_t(v.x), off = ux - u_anchor, b = off >> 2;
                bool const ok = (((off & 3u) | (uint32_t(v.y) ^ (ux + 1u)) | (uint32_t(v.z) ^ (ux + 2u)) | (uint32_t(v.w) ^ (ux + 3u))) == 0u) && b < u_full;
                inv |= !ok;
                marks[ok ? b : 512u] = tag;
            };
            auto run_d = [&](auto ld_fn) {
                int batch = 0;
                #pragma unroll 1
                for (; batch + 512 <= full_tokens; batch += 512) {
                    int const* src = row_ptr + batch;
                    int4 const p0 = ld_fn(src);
                    int4 const p1 = ld_fn(src + 128);
                    int4 const p2 = ld_fn(src + 256);
                    int4 const p3 = ld_fn(src + 384);
                    check_mark(p0);
                    check_mark(p1);
                    check_mark(p2);
                    check_mark(p3);
                }
                if (batch + 256 <= full_tokens) {
                    int const* src = row_ptr + batch;
                    int4 const p0 = ld_fn(src);
                    int4 const p1 = ld_fn(src + 128);
                    check_mark(p0);
                    check_mark(p1);
                    batch += 256;
                }
                if (batch + 128 <= full_tokens) {
                    int4 const p0 = ld_fn(row_ptr + batch);
                    check_mark(p0);
                    batch += 128;
                }
                if (batch + lane * 4 < full_tokens) {
                    int4 const p0 = ld_fn(row_ptr + batch);
                    check_mark(p0);
                }
            };
            if (shift == 0) {
                run_d([](int const* q) { return __ldg(reinterpret_cast<int4 const*>(q)); });
            } else if (shift == 2) {
                run_d([](int const* q) {
                    int2 const a = __ldg(reinterpret_cast<int2 const*>(q));
                    int2 const b = __ldg(reinterpret_cast<int2 const*>(q + 2));
                    return make_int4(a.x, a.y, b.x, b.y);
                });
            } else {
                run_d([](int const* q) {
                    int const a = __ldg(q);
                    int2 const m = __ldg(reinterpret_cast<int2 const*>(q + 1));
                    int const b = __ldg(q + 3);
                    return make_int4(a, m.x, m.y, b);
                });
            }
            __syncwarp();
            uint4 const* m4 = reinterpret_cast<uint4 const*>(marks);
            int const full4 = full >> 2;
            #pragma unroll 1
            for (int k = lane; k < full4; k += 32) {
                uint4 const v = m4[k];
                inv |= (((v.x ^ tag) | (v.y ^ tag) | (v.z ^ tag) | (v.w ^ tag)) != 0u);
            }
            if (lane < (full & 3)) { inv |= (marks[(full & ~3) + lane] != tag); }
            ++tag;
        }
        if (lane < tail_rem) {
            inv |= (tail_tok != anchor + 4 * full + lane);
        }
        bool const ok = !__any_sync(0xffffffffu, inv);
        if (lane == 0) {
            if (!ok || !pre_inited_offsets) { mw.mask_offsets[row] = ok ? -1 : -2; }
            if (!ok && row < load(w.flags + 69)) { atomicMin(w.flags + 69, row); }
        }
    }
}

__device__ __forceinline__ void verify_masked(unsigned address, bool pre_inited_offsets = false) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const capacity = w.loc ? w.requests : min(p.total_q, 256);
    int const requests = w.loc ? w.requests : load(w.flags + 12);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    auto const* loc = mw.cu_q_masked;
    int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int64_t const cap = int64_t(p.num_pages) * p.page_size;
    if (requests <= 0) {
        for (int r = int(blockIdx.x) * Threads + threadIdx.x; r < p.total_q; r += int(gridDim.x) * Threads) {
            mw.mask_offsets[r] = -2;
        }
        return;
    }
    bool const use_smem = requests <= 256;
    if (use_smem) {
        bool const req_suf = requests > 1 && load(w.flags + 75) == 1;
        int const p_lim = req_suf ? load(w.flags + 74) : 0;
        bool const high_ov = load(w.flags + 79) != 0;
        bool const med_ov = load(w.flags + 77) != 0;
        int const lim = w.mask_stride * 64;
        if (threadIdx.x <= requests) { w.vm.req_loc[threadIdx.x] = location(loc, threadIdx.x, p.total_q); }
        bool req_dense = true;
        if (threadIdx.x < requests) {
            int const r = threadIdx.x;
            int const beg = location(loc, r, p.total_q), end = location(loc, r + 1, p.total_q);
            int const anc = __ldg(mw.cu_k_masked + r), vis0 = __ldg(mw.used_k_masked + r);
            w.vm.req_anc[r] = anc;
            w.vm.req_vis0[r] = vis0;
            bool const ext = req_suf && w.union_max_group == 8 && p.h == 16 * p.h_k && vis0 > 0 && vis0 <= p_lim;
            int const rlim = ext
                ? (vis0 - 1 + masked_prefix_rows_gqa16(end - beg, vis0, p_lim, lim))
                : req_suf ? p_lim : compute_req_limit(p, requests, vis0, int64_t(vis0) + (end - beg - 1), high_ov, med_ov, lim);
            w.vm.req_lim[r] = rlim;
            w.vm.req_str[r] = (min(lim, vis0 + end - beg - 1) + 63) / 64;
            if (end > beg) {
                int64_t const max_v = int64_t(vis0) + (end - beg - 1);
                req_dense = anc >= 0 && vis0 > 0 && max_v <= 2048
                    && anc <= INT_MAX - 2048 && int64_t(anc) + max_v <= cap && max_v <= rlim;
            }
        }
        bool const all_dense = __syncthreads_and(req_dense)
            && p.total_q > 0 && w.vm.req_loc[0] == 0 && w.vm.req_loc[requests] == p.total_q;
        if (all_dense) {
            verify_dense_smem(address, pre_inited_offsets);
            return;
        }
    }

    int const total_warps = int(gridDim.x) * Warps;
    int s_begin = 0, s_max_row = p.total_q;
    if (requests == 1) {
        s_begin = w.vm.req_loc[0];
        int const s_end = w.vm.req_loc[1];
        int const s_anc = w.vm.req_anc[0], s_vis0 = w.vm.req_vis0[0], s_lim = w.vm.req_lim[0];
        s_max_row = (s_anc < 0 || s_begin >= s_end) ? s_begin : min(s_end, s_begin + max(0, s_lim - s_vis0 + 1));
        if (s_begin > 0 || s_max_row < p.total_q) {
            for (int r = int(blockIdx.x) * Threads + threadIdx.x; r < p.total_q; r += int(gridDim.x) * Threads) {
                if (r < s_begin || r >= s_max_row) { mw.mask_offsets[r] = -2; }
            }
            if (blockIdx.x == 0 && threadIdx.x == 0 && s_max_row < s_end) {
                atomicMin(w.flags + 69, s_max_row);
            }
        }
        if (s_max_row <= s_begin) { return; }
    }

    int const n_rows = s_max_row - s_begin;
    int const loc_end = use_smem ? w.vm.req_loc[requests] : __ldg(loc + requests);
    int cur_req = 0, cur_end = (requests == 1) ? w.vm.req_loc[1] : 0;

    for (int wave = 0; ; ++wave) {
        int const g_warp = (requests == 1) ? (int(blockIdx.x) * Warps + warp) : (warp * int(gridDim.x) + int(blockIdx.x));
        int const r_idx = wave * total_warps + ((requests == 1 && (wave & 1)) ? (total_warps - 1 - g_warp) : g_warp);
        if (r_idx >= n_rows) { break; }
        int const row = (requests == 1) ? (s_max_row - 1 - r_idx) : r_idx;
        int beg, anc, vis0, req_lim, cur_stride;
        if (use_smem) {
            if (requests > 1 && row >= cur_end) {
                int lo = cur_req, hi = requests;
                while (hi - lo > 1) {
                    int const mid = (lo + hi) >> 1;
                    if (w.vm.req_loc[mid] <= row) { lo = mid; } else { hi = mid; }
                }
                cur_req = lo;
                cur_end = w.vm.req_loc[lo + 1];
            }
            beg = w.vm.req_loc[cur_req];
            anc = w.vm.req_anc[cur_req];
            vis0 = w.vm.req_vis0[cur_req];
            req_lim = w.vm.req_lim[cur_req];
            cur_stride = w.vm.req_str[cur_req];
        } else {
            int const req = request_for_row(loc, requests, row, p.total_q);
            beg = location(loc, req, p.total_q);
            int const end = location(loc, req + 1, p.total_q);
            anc = __ldg(mw.cu_k_masked + req);
            vis0 = __ldg(mw.used_k_masked + req);
            bool const req_suf = load(w.flags + 75) == 1;
            int const p_lim = req_suf ? load(w.flags + 74) : 0;
            int const lim = w.mask_stride * 64;
            bool const ext = req_suf && w.union_max_group == 8 && p.h == 16 * p.h_k && vis0 > 0 && vis0 <= p_lim;
            req_lim = ext
                ? (vis0 - 1 + masked_prefix_rows_gqa16(end - beg, vis0, p_lim, lim))
                : req_suf ? p_lim : compute_req_limit(p, requests, vis0, int64_t(vis0) + (end - beg - 1),
                    load(w.flags + 79) != 0, load(w.flags + 77) != 0, lim);
            cur_stride = (min(lim, vis0 + end - beg - 1) + 63) / 64;
        }
        int const visible = vis0 + row - beg;
        if (anc < 0 || row >= loc_end || visible > req_lim) {
            if (lane == 0) {
                mw.mask_offsets[row] = -2;
                if (row < load(w.flags + 69)) { atomicMin(w.flags + 69, row); }
            }
            continue;
        }
        int const count = __ldg(w.selected + row);
        int const slot = row * w.mask_stride;
        if (count <= 0 || count > visible
            || (visible <= 2048 && count != visible) || (count & 3) != (visible & 3)
            || int64_t(anc) + visible > cap
            || (visible > 2048 && slot > w.max_mask_words - cur_stride)) {
            if (lane == 0) {
                mw.mask_offsets[row] = -2;
                if (row < load(w.flags + 69)) { atomicMin(w.flags + 69, row); }
            }
            continue;
        }
        auto const* table = p.page_table + int64_t(row) * p.page_table_batch_stride;
        bool const safe_i32 = anc <= INT_MAX - visible;
        bool const ok = (visible <= 2048 && (count & ~3) > 128 && verify_row_identity(table, count, anc, safe_i32, lane))
            || verify_row_marks_and_emit(w, mw, table, count, visible, anc, safe_i32, slot, cur_stride, warp, lane);
        if (lane == 0) {
            mw.mask_offsets[row] = ok ? (visible <= 2048 ? -1 : slot) : -2;
            if (!ok && row < load(w.flags + 69)) { atomicMin(w.flags + 69, row); }
        }
    }
}

__device__ __forceinline__ void trim_masked(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const capacity = w.loc ? w.requests : min(p.total_q, 256);
    int const requests = w.loc ? w.requests : load(w.flags + 12);
    auto* scratch = reinterpret_cast<int*>(w.dense);
    MaskedWorkspace mw(p.total_q, capacity, w.chunk_keys);
    auto const* loc = mw.cu_q_masked;
    int const lane = threadIdx.x % 32;
    if (requests == 1) {
        int const begin = location(loc, 0, p.total_q), end = location(loc, 1, p.total_q);
        int const stop = min(end, max(begin, load(w.flags + 69)));
        int masks = 0;
        for (int row = begin + int(blockIdx.x) * Threads + threadIdx.x; row < stop; row += int(gridDim.x) * Threads) {
            masks += load(mw.mask_offsets + row) >= 0;
            if (stop < end || load(w.flags + 1) != 0) {
                w.fallback[row] = w.fallback_q[row] = 0;
                w.routes[row] = w.private_counts[row] = 0;
            }
        }
        for (int d = 16; d; d /= 2) { masks += __shfl_down_sync(0xffffffffu, masks, d); }
        if (lane == 0) { scratch[threadIdx.x / 32] = masks; }
        __syncthreads();
        if (threadIdx.x == 0) {
            int count = 0;
            for (int i = 0; i < Warps; ++i) { count += scratch[i]; }
            if (count) { atomicAdd(w.flags + 10, count); atomicAdd(w.flags + 9, count * w.mask_stride); }
            if (blockIdx.x == 0) {
                mw.used_q_masked[0] = stop - begin;
                mw.used_k_masked[0] = stop > begin ? load(mw.used_k_masked + 0) + stop - begin - 1 : 0;
            }
        }
        __syncthreads();
        return;
    }
    for (int request = int(blockIdx.x); request < requests; request += int(gridDim.x)) {
        int const begin = location(loc, request, p.total_q), end = location(loc, request + 1, p.total_q);
        int stop = end;
        for (int row = begin + threadIdx.x; row < end; row += Threads) {
            if (load(mw.mask_offsets + row) < -1) { stop = row; break; }
        }
        for (int d = 16; d; d /= 2) { stop = min(stop, __shfl_xor_sync(0xffffffffu, stop, d)); }
        if (lane == 0) { scratch[threadIdx.x / 32] = stop; }
        __syncthreads();
        stop = lane < Warps ? scratch[lane] : end;
        for (int d = 16; d; d /= 2) { stop = min(stop, __shfl_xor_sync(0xffffffffu, stop, d)); }
        for (int row = begin + threadIdx.x; row < stop; row += Threads) {
            w.fallback[row] = w.fallback_q[row] = 0;
            w.routes[row] = w.private_counts[row] = 0;
        }
        if (threadIdx.x == 0) {
            int const first_visible = load(mw.used_k_masked + request);
            int const count = max(0, stop - begin - max(0, 2049 - first_visible));
            if (count) { atomicAdd(w.flags + 10, count); atomicAdd(w.flags + 9, count * w.mask_stride); }
            mw.used_q_masked[request] = stop - begin;
            mw.used_k_masked[request] = stop > begin ? load(mw.used_k_masked + request) + stop - begin - 1 : 0;
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void masked_tiles(unsigned address, bool early = false) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const requests = w.loc ? w.requests : min(p.total_q, 256), slots = w.slots;
    if (blockIdx.x == 0) {
        MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
        auto* scratch = reinterpret_cast<int*>(w.dense);
        int const group = p.h / p.h_k;
        int const block_m = masked_block_m(p.is_e4m3, p.h, p.h_k, load(w.flags + 10) > 0);
        int const lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        int const width = (requests + Threads - 1) / Threads;
        int const begin = threadIdx.x * width, end = min(requests, begin + width);
        int rows = 0, inclusive = 0;
        for (int request = begin; request < end; ++request) {
            int const count = load(mw.used_q_masked + request);
            rows += count; inclusive += (count * group + block_m - 1) / block_m;
        }
        int const own = inclusive;
        for (int d = 1; d < 32; d *= 2) {
            int const previous = __shfl_up_sync(0xffffffffu, inclusive, d);
            int const previous_rows = __shfl_up_sync(0xffffffffu, rows, d);
            if (lane >= d) { inclusive += previous; rows += previous_rows; }
        }
        if (lane == 31) { scratch[warp] = inclusive; scratch[Warps + warp] = rows; }
        __syncthreads();
        int offset = 0;
        for (int i = 0; i < warp; ++i) { offset += scratch[i]; }
        int tiles = offset + inclusive - own;
        for (int request = begin; request < end; ++request) {
            mw.tiles_masked[request] = tiles;
            tiles += (load(mw.used_q_masked + request) * group + block_m - 1) / block_m;
        }
        if (threadIdx.x == 0) {
            int total = 0, row_total = 0;
            for (int i = 0; i < Warps; ++i) { total += scratch[i]; row_total += scratch[Warps + i]; }
            scratch[2 * Warps] = total; scratch[2 * Warps + 1] = row_total;
        }
        __syncthreads();
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
        auto const* loc = mw.cu_q_masked;
        auto const* scratch = reinterpret_cast<int const*>(w.dense);
        int tiles = scratch[2 * Warps], rows = scratch[2 * Warps + 1];
        mw.tiles_masked[requests] = tiles;
        w.flags[8] = tiles > 0;
        w.flags[18] = rows;
        bool const dense_only = tiles > 0 && load(w.flags + 10) == 0;
        w.flags[72] = dense_only ? 1 : 0;
        w.flags[73] = (tiles > 0 && !dense_only) ? 1 : 0;
        if (rows == p.total_q) {
            w.flags[1] = w.flags[3] = w.flags[4] = w.flags[70] = 0;
            w.flags[71] = 1;
            return;
        }
        if (early) { return; }
        if (tiles > 0) {
            if (load(w.flags + 2) == 0) {
                w.tiles[0] = 0;
                w.flags[4] = 0;
                w.flags[3] = load(w.flags + 3) && rows < p.total_q;
                return;
            }
            int remaining_tiles = 0;
            for (int run = 0; run < slots; ++run) {
                int const begin = load(w.cu_q + run), count = load(w.used_q + run);
                int length = count;
                if (count > 0) {
                    int const request = request_for_row(loc, requests, begin, p.total_q);
                    int const stop = load(mw.cu_q_masked + request) + load(mw.used_q_masked + request);
                    int const start = min(begin + count, max(begin, stop));
                    w.cu_q[run] = start;
                    length = begin + count - start;
                    w.used_q[run] = length;
                }
                w.tiles[run] = remaining_tiles;
                remaining_tiles += (length * (p.h / p.h_k) + 255) / 256;
            }
            w.tiles[slots] = remaining_tiles;
            w.flags[4] = remaining_tiles > 0;
            w.flags[3] = load(w.flags + 3) && rows < p.total_q;
        }
    }
}

__device__ __forceinline__ bool prepare_early_masked(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto grid = cooperative_groups::this_grid();
    if (load(w.flags + 16) == 2) {
        // Fast 2-grid-sync path: init_validate already verified all requests are dense (<=2048)
        // and populated mw.cu_q/cu_k/used_q/used_k + mask_offsets=-1 + flags[11,13,68,69].
        int const requests = w.requests;
        {
            MaskedWorkspace mw(w.params.total_q, requests, w.chunk_keys);
            if (threadIdx.x <= requests) { w.vm.req_loc[threadIdx.x] = location(w.loc, threadIdx.x, w.params.total_q); }
            if (threadIdx.x < requests) {
                w.vm.req_anc[threadIdx.x] = __ldg(mw.cu_k_masked + threadIdx.x);
                w.vm.req_vis0[threadIdx.x] = __ldg(mw.used_k_masked + threadIdx.x);
            }
            __syncthreads();
        }
        verify_dense_smem(address, true);
        grid.sync();
        if (load(w.flags + 69) >= w.params.total_q) {
            if (requests == 1) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    MaskedWorkspace mw(w.params.total_q, w.requests, w.chunk_keys);
                    int const vis0 = load(mw.used_k_masked);
                    int const group = w.params.h / w.params.h_k;
                    int const block_m = masked_block_m(w.params.is_e4m3, w.params.h, w.params.h_k, false);
                    int const tiles = (w.params.total_q * group + block_m - 1) / block_m;
                    mw.used_q_masked[0] = w.params.total_q;
                    mw.used_k_masked[0] = w.params.total_q > 0 ? (vis0 + w.params.total_q - 1) : 0;
                    mw.tiles_masked[0] = 0;
                    mw.tiles_masked[1] = tiles;
                    w.flags[8] = tiles > 0;
                    w.flags[9] = 0; w.flags[10] = 0;
                    w.flags[18] = w.params.total_q;
                    w.flags[72] = tiles > 0 ? 1 : 0;
                    w.flags[73] = 0;
                    w.flags[1] = w.flags[3] = w.flags[4] = w.flags[68] = w.flags[70] = 0;
                    w.flags[71] = 1;
                }
                return true;
            }
            if (blockIdx.x == 0) {
                auto const& p = w.params;
                MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
                auto* scratch = reinterpret_cast<int*>(w.dense);
                int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
                int const group = p.h / p.h_k;
                int const block_m = masked_block_m(p.is_e4m3, p.h, p.h_k, false);
                int const width = (requests + Threads - 1) / Threads;
                int const r_beg = threadIdx.x * width, r_end = min(requests, r_beg + width);
                int inclusive = 0;
                for (int r = r_beg; r < r_end; ++r) {
                    int const len = location(w.loc, r + 1, p.total_q) - location(w.loc, r, p.total_q);
                    int const vis0 = load(mw.used_k_masked + r);
                    mw.used_q_masked[r] = len;
                    mw.used_k_masked[r] = len > 0 ? vis0 + len - 1 : 0;
                    inclusive += (len * group + block_m - 1) / block_m;
                }
                int const own = inclusive;
                for (int d = 1; d < 32; d <<= 1) {
                    int const prev = __shfl_up_sync(0xffffffffu, inclusive, d);
                    if (lane >= d) { inclusive += prev; }
                }
                if (lane == 31) { scratch[warp] = inclusive; }
                __syncthreads();
                int offset = 0;
                for (int i = 0; i < warp; ++i) { offset += scratch[i]; }
                int tiles = offset + inclusive - own;
                for (int r = r_beg; r < r_end; ++r) {
                    mw.tiles_masked[r] = tiles;
                    int const len = location(w.loc, r + 1, p.total_q) - location(w.loc, r, p.total_q);
                    tiles += (len * group + block_m - 1) / block_m;
                }
                if (threadIdx.x == 0) {
                    int total_tiles = 0;
                    for (int i = 0; i < Warps; ++i) { total_tiles += scratch[i]; }
                    mw.tiles_masked[requests] = total_tiles;
                    w.flags[8] = total_tiles > 0;
                    w.flags[9] = 0; w.flags[10] = 0;
                    w.flags[18] = p.total_q;
                    w.flags[72] = total_tiles > 0 ? 1 : 0;
                    w.flags[73] = 0;
                    w.flags[1] = w.flags[3] = w.flags[4] = w.flags[68] = w.flags[70] = 0;
                    w.flags[71] = 1;
                }
            }
            return true;
        }
        trim_masked(address);
        grid.sync();
        masked_tiles(address, true);
        grid.sync();
        if (load(w.flags + 71) && !load(w.flags + 1)) { return true; }
        for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < w.params.total_q; row += int(gridDim.x) * Threads) {
            w.fallback[row] = load(w.selected + row);
            w.fallback_q[row] = 1;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            w.flags[8] = w.flags[9] = w.flags[10] = w.flags[18] = w.flags[19] = w.flags[20] = w.flags[21] = w.flags[71] = w.flags[72] = w.flags[73] = 0;
            w.flags[68] = 0; w.flags[69] = w.params.total_q;
            w.flags[11] = w.flags[16] = 0;
        }
        grid.sync();
        return false;
    }
    int const count0 = load(w.selected);
    // Before the native schedulers start, flags[75] selects generic (1)
    // or full-row (2) union. flags[76] records any rejected candidate.
    // Uniform windows can go directly to the union builder. Sampling
    // only selects a route. Every candidate still validates its actual rows.
    int const rows = w.params.total_q;
    int64_t const capacity = int64_t(w.params.num_pages) * w.params.page_size;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    bool const gqa8 = (w.params.h_k == 1 || w.params.h_k == 2 || w.params.h_k == 4)
        && w.params.h == 8 * w.params.h_k;
#else
    constexpr bool gqa8 = false;
#endif
    bool const gqa12 = (w.params.h_k == 1 || w.params.h_k == 2) && w.params.h == 12 * w.params.h_k;
    bool const gqa16 = (w.params.h_k == 1 || w.params.h_k == 2 || w.params.h_k == 4)
        && w.params.h == 16 * w.params.h_k;
    // Preserve the cheaper masked path when a wide group fits in one window.
    bool const union_window = !w.descale_grp && w.loc && w.requests == 1 && rows >= 64
        && (gqa12 || gqa16 || (w.union_max_group >= 8 && capacity > w.mask_stride * 64))
        && w.micro_mask && w.max_micro_slots >= (rows + w.union_max_group - 1) / w.union_max_group
        && count0 >= 2048 && count0 <= 2051
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        && capacity > (w.params.is_e4m3 && !(gqa16 || gqa12) ? int64_t(w.mask_stride) * 64 : (!w.params.is_e4m3 && gqa16 ? 2560LL : 6144LL))
#else
        && capacity > (w.params.is_e4m3 && !(gqa16 || gqa12) ? int64_t(w.mask_stride) * 64 : 6144LL)
#endif
        && capacity <= int64_t(UnionMicroSmem::BitmapWords) * 32 * 4;
    // A masked causal prefix can precede a sparse suffix in each request.
    // Probe a full pair within each request. This is only a routing hint:
    // every prefix and every union still undergoes complete validation.
    if (!w.descale_grp && w.loc && w.requests > 1 && w.requests <= 16 && (gqa8 || gqa12 || gqa16)
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        && ((gqa16 && rows >= 2048 && capacity > 2560) || (rows >= 8192 && capacity > 8192))
#else
        && rows >= 8192 && capacity > 8192
#endif
        && w.micro_mask && w.max_micro_slots > 0
        && capacity <= (1LL << 24) && w.params.contiguous) {
        int const r = int(blockIdx.x);
        if (r < w.requests) {
            int const begin = load(w.loc + r), end = load(w.loc + r + 1);
            if (begin >= 0 && end <= rows && end >= 2 && begin <= end - 2
                && load(w.selected + end - 2) >= 2048
                && load(w.selected + end - 1) >= 2048) {
                int const hits = block_pair_overlap_blocks<UnionMicroSmem::BitmapWords>(
                    w.params, w.selected, end - 2, end - 1, w.u.u4.team_mem[0].kv);
                // Publish the initial fallback state with the winning probe.
                // All readers wait for the grid barrier below.
                if (!threadIdx.x && hits >= 400 && hits < 508 && atomicCAS(w.flags + 75, 0, 1) == 0) {
                    w.flags[77] = 1;
                    w.flags[78] = 2;
                    w.flags[1] = 1;
                    w.tiles[0] = 0;
                }
            }
        }
        grid.sync();
        if (load(w.flags + 75)) { return false; }
    }
    // The newly admitted FP8 windows can still start with a dense row.
    if (union_window && (!w.params.is_e4m3 || count0 > 2048 || capacity > int64_t(w.mask_stride) * 64)
        && load(w.selected + 1) >= 2048 && load(w.selected + rows - 1) >= 2048
        && ((count0 | load(w.selected + 1) | load(w.selected + 2) | load(w.selected + 3)) & 3)) {
        if (blockIdx.x == 0) {
            // Estimate union growth from the first adjacent pair. Only GQA12
            // can enter the direct five-row builder after this probe.
            int const hits = block_pair_overlap_blocks<UnionMicroSmem::BitmapWords>(
                w.params, w.selected, 0, 1, w.u.u4.team_mem[0].kv);
            constexpr int min_hits = 512 - (UnionMicroSmem::MaxUnique - 512) / 4;
            // The generic builder uses ranked lookup only for one KV head.
            // Keep other windows on the regular route if five rows may overflow.
            int const route_hits = w.params.h_k == 1 ? 400 : min_hits;
            if (threadIdx.x == 0 && hits >= route_hits && hits < 508) {
                w.flags[1] = 1;
                w.tiles[0] = 0;
                w.flags[14] = w.flags[15] = w.flags[16] = 1;
                w.flags[75] = gqa12 && hits >= min_hits ? 2 : 1;
            }
        }
        grid.sync();
        if (load(w.flags + 75)) { return false; }
    }
    bool const skip_b0 = w.loc && w.requests > 1 && count0 > 0 && count0 < 2048
        && load(w.selected + rows - 1) < 2048;
    if (!skip_b0 && blockIdx.x == 0) {
        bool const gqa16_short = w.loc && w.requests == 1
            && (w.params.is_e4m3 ? (w.params.total_q >= 256)
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                : (((w.params.h == 16 * w.params.h_k && w.params.total_q >= 1200)
                    || (w.params.h == 12 * w.params.h_k && w.params.total_q >= 768))
                   && int64_t(w.params.num_pages) * w.params.page_size <= (w.params.h == 16 * w.params.h_k ? 2560 : 3584)));
#else
                : (((w.params.h == 16 * w.params.h_k && w.params.total_q >= (w.params.h_k >= 2 ? 768 : 1024))
                    || (w.params.h == 12 * w.params.h_k && w.params.total_q >= 768))
                   && int64_t(w.params.num_pages) * w.params.page_size <= 3584));
#endif
        bool unsupported = count0 <= 0 || count0 > 2051 || (count0 >= 2048 && !gqa16_short && w.params.total_q < 2048);
        if (w.loc && w.requests == 1 && count0 >= 2048 && w.params.total_q > 1) {
            bool no_tail = true;
            for (int row = 0; row < min(w.params.total_q, 4); ++row) {
                no_tail &= !(load(w.selected + row) & 3);
            }
            unsupported |= no_tail;
        }
        int lo = INT_MAX, hi = -1;
        if (!unsupported) {
            auto const* pt = w.params.page_table;
            if ((reinterpret_cast<uintptr_t>(pt) & 15u) == 0u) {
                int const full4 = count0 >> 2;
                for (int i = threadIdx.x; i < full4; i += Threads) {
                    int4 const v = __ldg(reinterpret_cast<int4 const*>(pt) + i);
                    lo = min(lo, min(min(v.x, v.y), min(v.z, v.w)));
                    hi = max(hi, max(max(v.x, v.y), max(v.z, v.w)));
                }
                int const tail = full4 << 2;
                if (threadIdx.x < count0 - tail) {
                    int const t = __ldg(pt + tail + threadIdx.x);
                    lo = min(lo, t); hi = max(hi, t);
                }
            } else {
                for (int i = threadIdx.x; i < count0; i += Threads) {
                    int const t = __ldg(pt + i);
                    lo = min(lo, t); hi = max(hi, t);
                }
            }
        }
        int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        for (int d = 16; d; d >>= 1) {
            lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, d));
            hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, d));
        }
        auto* scratch = reinterpret_cast<int*>(w.dense);
        if (lane == 0) { scratch[warp] = lo; scratch[Warps + warp] = hi; }
        __syncthreads();
        if (warp == 0) {
            lo = lane < Warps ? scratch[lane] : INT_MAX;
            hi = lane < Warps ? scratch[Warps + lane] : -1;
            for (int d = 16; d; d >>= 1) {
                lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, d));
                hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, d));
            }
            if (lane == 0) {
                w.dense[5][0] = uint32_t(lo);
                w.dense[5][1] = uint32_t(hi);
            }
        }
        if (threadIdx.x < 4) { w.dense[4][threadIdx.x] = 0u; }
        __syncthreads();
        lo = int(w.dense[5][0]);
        hi = int(w.dense[5][1]);
        bool const span_ok = !unsupported && lo >= 0 && int64_t(hi) - lo < w.mask_stride * 64
            && int64_t(hi) < int64_t(w.params.num_pages) * w.params.page_size;
        bool const two_head_gqa16 = w.params.h == 32 && w.params.h_k == 2
            && count0 >= 2048 && w.params.total_q >= 1024 && w.params.total_q <= 4096;
        bool const need_high_ov = !unsupported && (span_ok || two_head_gqa16);
        int const r1 = w.params.total_q - 1;
        bool const skip_gqa12_probe = (w.params.h == 12 * w.params.h_k) && count0 <= 2048
            && (int64_t(count0) + w.params.total_q - 1 <= 3840)
            && w.params.total_q >= 1700 && w.params.total_q < 12288;
        bool const can_tail_probe = need_high_ov && !skip_gqa12_probe && w.params.total_q >= 4
            && load(w.selected + r1) >= 2048
            && load(w.selected + r1 - 1) >= 2048
            && load(w.selected + r1 - 2) >= 2048;
        int const h0 = can_tail_probe ? block_pair_overlap_blocks(w.params, w.selected, r1 - 1, r1, w.dense[0]) : 0;
        int const h1 = (can_tail_probe && h0 < 508) ? block_pair_overlap_blocks(w.params, w.selected, r1 - 2, r1 - 1, w.dense[0]) : 0;
        if (threadIdx.x == 0) {
            bool const high_overlap_tail = max(h0, h1) >= 508;
            // Skip redundant masked probes. Each candidate still passes union validation.
            bool const fast_gqa12 = span_ok && union_window && max(h0, h1) >= 400
                && !high_overlap_tail && int64_t(hi) - lo + rows > 6144;
            bool const fast_pure_g4 = !w.params.is_e4m3 && ((!unsupported && high_overlap_tail && two_head_gqa16) || fast_gqa12);
            bool const rejected = unsupported || fast_pure_g4 || !span_ok;
            w.flags[79] = high_overlap_tail ? 1 : 0;
            w.flags[77] = (max(h0, h1) >= 400) ? 1 : 0;
            w.flags[78] = 0;
            w.flags[13] = rejected ? -1 : 0;
            w.flags[12] = 0;
            w.flags[20] = lo;
            w.flags[21] = hi;
            if (fast_pure_g4) { w.flags[14] = 1; w.flags[15] = 1; w.flags[16] = 1; }
            else if (rejected && ((w.loc && w.requests == 1) || (count0 >= 2048 && !gqa16_short && w.params.total_q < 2048))) { w.flags[14] = 1; }
            else if (!rejected && w.loc && w.requests == 1 && count0 > 0 && count0 < 2048
                     && (w.params.total_q == 1 || load(w.selected + 1) == count0 + 1)) {
                auto const& p = w.params;
                MaskedWorkspace mw(p.total_q, 1, w.chunk_keys);
                int const visible0 = count0;
                int64_t const max_vis = int64_t(visible0) + (p.total_q - 1);
                int const limit = w.mask_stride * 64;
                int const req_limit = compute_req_limit(p, 1, visible0, max_vis, high_overlap_tail, max(h0, h1) >= 400, limit);
                bool eligible = hi >= 0 && lo >= 0 && lo != INT_MAX && int64_t(hi) - lo < limit
                    && int64_t(hi) < int64_t(p.num_pages) * p.page_size;
                if (eligible && w.descale_grp) {
                    eligible &= range_descale_uniform(w.descale_grp, 0, p.total_q);
                }
                if (eligible && max_vis > req_limit) {
                    w.flags[15] = 1;
                    if (!w.descale_grp && max(h0, h1) >= 400 && !high_overlap_tail && w.micro_mask && w.max_micro_slots > 0
                        && (w.union_max_group == 4 || w.union_max_group == 5 || w.union_max_group == 8)) {
                        w.flags[75] = 3;
                        w.flags[1] = 1;
                        w.tiles[0] = 0;
                    }
                }
                bool const worth_dense = max_vis > 512 || (max_vis >= 64 && short_dense_work(p.total_q, p.h, p.h_k));
                if (p.total_q < 2048 && p.h >= 12 * p.h_k) { eligible &= worth_dense; }
                if (eligible && worth_dense) {
                    w.flags[13] = 1;
                }
                mw.cu_q_masked[0] = 0;
                mw.cu_q_masked[1] = p.total_q;
                mw.cu_k_masked[0] = eligible ? lo : -1;
                mw.used_q_masked[0] = 0;
                mw.used_k_masked[0] = eligible ? visible0 : 0;
                mw.cu_k_masked[1] = int64_t(p.num_pages) * p.page_size;
                w.flags[11] = eligible ? 1 : 0;
                w.flags[9] = w.flags[10] = 0;
                w.flags[68] = 0; w.flags[69] = p.total_q; w.flags[16] = 1;
            }
        }
    }
    if (!skip_b0) {
        grid.sync();
        if (load(w.flags + 13) < 0) { return false; }
    }
    if (!w.loc) {
        discover_masked_segments(address);
        grid.sync();
        int const segs = load(w.flags + 12);
        int const cap = min(w.params.total_q, 256);
        if (segs > cap) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                w.flags[14] = 1;
                w.flags[11] = w.flags[13] = 0;
            }
            return false;
        }
        if (segs == 1) {
            if (count0 >= 2048 && int64_t(2048) + w.params.total_q - 1 > w.mask_stride * 64) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    w.flags[14] = 1;
                    w.flags[11] = w.flags[13] = 0;
                }
                grid.sync();
                return false;
            }
            if (blockIdx.x == 0) {
                MaskedWorkspace mw(w.params.total_q, cap, w.chunk_keys);
                if (threadIdx.x >= 1 && threadIdx.x <= cap) {
                    mw.cu_q_masked[threadIdx.x] = w.params.total_q;
                }
                for (int r = threadIdx.x; r < cap; r += Threads) {
                    mw.cu_k_masked[r] = INT_MAX;
                    mw.used_k_masked[r] = mw.used_q_masked[r] = -1;
                }
                if (threadIdx.x == 0) {
                    mw.cu_q_masked[0] = 0;
                    w.flags[14] = 0;
                }
            }
            grid.sync();
        } else {
            compact_masked_segments(address);
            grid.sync();
            if (load(w.flags + 14)) { return false; }
        }
    } else if (w.requests == 1 && count0 >= 2048 && int64_t(2048) + w.params.total_q - 1 > w.mask_stride * 64) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            w.flags[14] = 1;
            w.flags[11] = w.flags[13] = 0;
        }
        return false;
    }
    int const requests = w.loc ? w.requests : load(w.flags + 12);
    bool const fast_single_dense = requests == 1 && count0 > 0 && count0 < 2048
        && (w.params.total_q == 1 || load(w.selected + 1) == count0 + 1);
    if (fast_single_dense) {
        if (!load(w.flags + 16)) {
        if (blockIdx.x == 0) {
            auto const& p = w.params;
            int const cap = w.loc ? w.requests : min(p.total_q, 256);
            MaskedWorkspace mw(p.total_q, cap, w.chunk_keys);
            for (int r = threadIdx.x; r < cap; r += Threads) {
                mw.cu_k_masked[r] = -1;
                mw.used_q_masked[r] = 0;
                mw.used_k_masked[r] = 0;
                if (w.loc && r > 0) { mw.cu_q_masked[r] = p.total_q; }
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                int const lo = load(w.flags + 20), hi = load(w.flags + 21);
                int const visible0 = count0;
                int64_t const max_vis = int64_t(visible0) + (p.total_q - 1);
                int const limit = w.mask_stride * 64;
                int const req_limit = compute_req_limit(p, requests, visible0, max_vis, load(w.flags + 79) != 0, load(w.flags + 77) != 0, limit);
                bool eligible = hi >= 0 && lo >= 0 && lo != INT_MAX && int64_t(hi) - lo < limit
                    && int64_t(hi) < int64_t(p.num_pages) * p.page_size;
                if (eligible && w.descale_grp) {
                    eligible &= range_descale_uniform(w.descale_grp, 0, p.total_q);
                }
                if (eligible && max_vis > req_limit) { w.flags[15] = 1; }
                bool const worth_dense = max_vis > 512 || (max_vis >= 64 && short_dense_work(p.total_q, p.h, p.h_k));
                if (p.total_q < 2048 && p.h >= 12 * p.h_k) { eligible &= worth_dense; }
                if (eligible && worth_dense) {
                    w.flags[13] = 1;
                }
                mw.cu_q_masked[0] = 0;
                mw.cu_q_masked[cap] = p.total_q;
                if (cap >= 1) { mw.cu_q_masked[1] = p.total_q; }
                mw.cu_k_masked[0] = eligible ? lo : -1;
                mw.used_k_masked[0] = eligible ? visible0 : 0;
                mw.cu_k_masked[cap] = int64_t(p.num_pages) * p.page_size;
                w.flags[11] = eligible ? 1 : 0;
                w.flags[9] = w.flags[10] = 0;
                w.flags[68] = 0; w.flags[69] = p.total_q; w.flags[16] = 1;
            }
        }
        grid.sync();
        }
    } else {
        masked_anchors_and_guard(address, true, w.loc != nullptr && !w.descale_grp, true);
        guard_masked(address);
        if (blockIdx.x == 0 && threadIdx.x == 0) { w.flags[16] = 1; }
        grid.sync();
    }
    if (!load(w.flags + 15) && requests > 0 && load(w.flags + 11) == requests && load(w.flags + 13)) {
        verify_masked(address, w.loc != nullptr && !w.descale_grp);
        grid.sync();
        if (w.loc && load(w.flags + 69) >= w.params.total_q) {
            if (requests == 1) {
                if (blockIdx.x == 0 && threadIdx.x == 0) {
                    MaskedWorkspace mw(w.params.total_q, w.requests, w.chunk_keys);
                    int const vis0 = load(mw.used_k_masked);
                    int const n_dense = min(w.params.total_q, max(0, 2049 - vis0));
                    int const masked_cnt = max(0, w.params.total_q - n_dense);
                    int const group = w.params.h / w.params.h_k;
                    int const block_m = masked_block_m(w.params.is_e4m3, w.params.h, w.params.h_k, masked_cnt > 0);
                    int const tiles = (w.params.total_q * group + block_m - 1) / block_m;
                    mw.used_q_masked[0] = w.params.total_q;
                    mw.used_k_masked[0] = w.params.total_q > 0 ? (vis0 + w.params.total_q - 1) : 0;
                    mw.tiles_masked[0] = 0;
                    mw.tiles_masked[1] = tiles;
                    w.flags[8] = tiles > 0;
                    w.flags[9] = masked_cnt * w.mask_stride;
                    w.flags[10] = masked_cnt;
                    w.flags[18] = w.params.total_q;
                    bool const dense_only = tiles > 0 && masked_cnt == 0;
                    w.flags[72] = dense_only ? 1 : 0;
                    w.flags[73] = (tiles > 0 && !dense_only) ? 1 : 0;
                    w.flags[1] = w.flags[3] = w.flags[4] = w.flags[68] = w.flags[70] = 0;
                    w.flags[71] = 1;
                }
                return true;
            }
            if (blockIdx.x == 0) {
                auto const& p = w.params;
                MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
                auto* scratch = reinterpret_cast<int*>(w.dense);
                int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
                int local_masked = 0;
                for (int r = threadIdx.x; r < requests; r += Threads) {
                    int const begin = location(w.loc, r, p.total_q), end = location(w.loc, r + 1, p.total_q);
                    int const len = end - begin;
                    int const vis0 = load(mw.used_k_masked + r);
                    mw.used_q_masked[r] = len;
                    mw.used_k_masked[r] = len > 0 ? vis0 + len - 1 : 0;
                    local_masked += max(0, len - max(0, 2049 - vis0));
                }
                for (int d = 16; d; d >>= 1) { local_masked += __shfl_down_sync(0xffffffffu, local_masked, d); }
                if (lane == 0) { scratch[warp] = local_masked; }
                __syncthreads();
                if (warp == 0) {
                    int tot_m = lane < Warps ? scratch[lane] : 0;
                    for (int d = 16; d; d >>= 1) { tot_m += __shfl_down_sync(0xffffffffu, tot_m, d); }
                    if (lane == 0) { scratch[2 * Warps] = tot_m; }
                }
                __syncthreads();
                int const masked_cnt = scratch[2 * Warps];
                int const group = p.h / p.h_k;
                int const block_m = masked_block_m(p.is_e4m3, p.h, p.h_k, masked_cnt > 0);
                int const width = (requests + Threads - 1) / Threads;
                int const r_beg = threadIdx.x * width, r_end = min(requests, r_beg + width);
                int inclusive = 0;
                for (int r = r_beg; r < r_end; ++r) {
                    int const len = location(w.loc, r + 1, p.total_q) - location(w.loc, r, p.total_q);
                    inclusive += (len * group + block_m - 1) / block_m;
                }
                int const own = inclusive;
                for (int d = 1; d < 32; d <<= 1) {
                    int const prev = __shfl_up_sync(0xffffffffu, inclusive, d);
                    if (lane >= d) { inclusive += prev; }
                }
                if (lane == 31) { scratch[warp] = inclusive; }
                __syncthreads();
                int offset = 0;
                for (int i = 0; i < warp; ++i) { offset += scratch[i]; }
                int tiles = offset + inclusive - own;
                for (int r = r_beg; r < r_end; ++r) {
                    mw.tiles_masked[r] = tiles;
                    int const len = location(w.loc, r + 1, p.total_q) - location(w.loc, r, p.total_q);
                    tiles += (len * group + block_m - 1) / block_m;
                }
                if (threadIdx.x == 0) {
                    int total_tiles = 0;
                    for (int i = 0; i < Warps; ++i) { total_tiles += scratch[i]; }
                    mw.tiles_masked[requests] = total_tiles;
                    w.flags[8] = total_tiles > 0;
                    w.flags[9] = masked_cnt * w.mask_stride;
                    w.flags[10] = masked_cnt;
                    w.flags[18] = p.total_q;
                    bool const dense_only = total_tiles > 0 && masked_cnt == 0;
                    w.flags[72] = dense_only ? 1 : 0;
                    w.flags[73] = (total_tiles > 0 && !dense_only) ? 1 : 0;
                    w.flags[1] = w.flags[3] = w.flags[4] = w.flags[68] = w.flags[70] = 0;
                    w.flags[71] = 1;
                }
            }
            return true;
        } else {
            trim_masked(address);
            grid.sync();
            masked_tiles(address, true);
            grid.sync();
        }
        if (load(w.flags + 71) && !load(w.flags + 1)) { return true; }
        for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < w.params.total_q; row += int(gridDim.x) * Threads) {
            w.fallback[row] = load(w.selected + row);
            w.fallback_q[row] = 1;
        }
    }
    bool const keep_early = load(w.flags + 15) != 0;
    bool const skip_end_sync = keep_early && load(w.flags + 11) != 0 && load(w.flags + 13) != 0;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (!load(w.flags + 11)) { w.flags[14] = 1; }
        w.flags[8] = w.flags[9] = w.flags[10] = w.flags[18] = w.flags[19] = w.flags[20] = w.flags[21] = w.flags[71] = w.flags[72] = w.flags[73] = 0;
        w.flags[68] = 0;
        // The FP8 suffix route already published this bound and can verify without another barrier.
        if (!w.params.is_e4m3 || load(w.flags + 75) != 3) { w.flags[69] = w.params.total_q; }
        if (!keep_early) { w.flags[11] = w.flags[16] = 0; }
    }
    if (!skip_end_sync) { grid.sync(); }
    return false;
}


__device__ __forceinline__ void sort_micro_bitmap_one(
    MaskedParams const& p, MaskedPreparation& w, int g, int warp, int lane,
    uint32_t* bits, int* dst_base) {
    int const start = load(w.micro_start + g);
    int const len   = load(w.micro_len + g);
    int const lead  = load(w.micro_lead + g);
    int const max_k = load(w.micro_max + g);
    int min_k = load(w.selected + start);
    #pragma unroll 1
    for (int r = 1; r < len; ++r) { min_k = min(min_k, load(w.selected + start + r)); }
    int const full_k = min_k & ~3;
    if (full_k < 64 || full_k > 2048 || max_k > w.micro_pt_stride) { return; }
    int const n_blk = full_k >> 2;
    int const* src = p.page_table + int64_t(lead) * p.page_table_batch_stride;
    int* dst = dst_base + int64_t(g) * w.micro_pt_stride;

    int min_b = INT_MAX, max_b = -1;
    int prev_last = -1;
    bool ok = true, sorted = true;
    AlignedRowReader rd;
    rd.init(src, max_k, lane);
    int b_reg[16];
    int n_iter = 0;
    #pragma unroll 1
    for (int base = 0; base < full_k; base += 128) {
        int const i = (base >> 2) + lane;
        int4 const v = rd.next_quad(src, max_k, base, full_k, lane);
        int b = -1;
        if (i < n_blk) {
            ok &= (v.x >= 0 && (v.x & 3) == 0 && v.y == v.x + 1 && v.z == v.x + 2 && v.w == v.x + 3);
            b = v.x >> 2;
            min_b = min(min_b, b);
            max_b = max(max_b, b);
            b_reg[n_iter] = b;
        }
        int const up = __shfl_up_sync(0xffffffffu, b, 1);
        int const prev_b = (lane == 0) ? prev_last : up;
        if (i < n_blk) { sorted &= (b > prev_b); }
        prev_last = __shfl_sync(0xffffffffu, b, 31);
        ++n_iter;
    }
    if (!__all_sync(0xffffffffu, ok) || __all_sync(0xffffffffu, sorted)) { return; }
    for (int d = 16; d; d >>= 1) {
        min_b = min(min_b, __shfl_xor_sync(0xffffffffu, min_b, d));
        max_b = max(max_b, __shfl_xor_sync(0xffffffffu, max_b, d));
    }
    int const span = max_b - min_b;
    if (span < 0 || span >= 16384) { return; }
    int const words = (span >> 5) + 1;

    #pragma unroll 1
    for (int wi = lane; wi < words; wi += 32) { bits[wi] = 0u; }
    __syncwarp();
    bool dup = false;
    #pragma unroll 1
    for (int k = 0; k < n_iter; ++k) {
        int const i = (k << 5) + lane;
        if (i < n_blk) {
            int const rel = b_reg[k] - min_b;
            uint32_t const mask = 1u << (rel & 31);
            uint32_t const prev = atomicOr(&bits[rel >> 5], mask);
            dup |= (prev & mask) != 0u;
        }
    }
    if (__any_sync(0xffffffffu, dup)) { return; }
    __syncwarp();

    int out_blk = 0;
    if (words <= 256) {
        int* smem_out = reinterpret_cast<int*>(bits + 256);
        #pragma unroll 1
        for (int base = 0; base < words; base += 8) {
            int const wi = base + (lane >> 2);
            int const byte_shift = (lane & 3) << 3;
            uint32_t m = wi < words ? ((bits[wi] >> byte_shift) & 0xffu) : 0u;
            int const c = __popc(m);
            int scan = c;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const up = __shfl_up_sync(0xffffffffu, scan, d);
                if (lane >= d) { scan += up; }
            }
            int pos = scan - c;
            int const tot = __shfl_sync(0xffffffffu, scan, 31);
            int const base_tok = (min_b + (wi << 5) + byte_shift) << 2;
            while (m) {
                int const bit = __ffs(m) - 1;
                m &= m - 1;
                smem_out[pos++] = base_tok + (bit << 2);
            }
            __syncwarp();
            #pragma unroll 1
            for (int k = lane; k < tot; k += 32) {
                int const v0 = smem_out[k];
                reinterpret_cast<int4*>(dst)[out_blk + k] = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
            }
            out_blk += tot;
            __syncwarp();
        }
    } else {
        #pragma unroll 1
        for (int base = 0; base < words; base += 32) {
            int const wi = base + lane;
            uint32_t m = wi < words ? bits[wi] : 0u;
            int const c = __popc(m);
            int scan = c;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const up = __shfl_up_sync(0xffffffffu, scan, d);
                if (lane >= d) { scan += up; }
            }
            int pos = out_blk + scan - c;
            out_blk += __shfl_sync(0xffffffffu, scan, 31);
            int const base_tok = (min_b + (wi << 5)) << 2;
            while (m) {
                int const bit = __ffs(m) - 1;
                m &= m - 1;
                int const v0 = base_tok + (bit << 2);
                reinterpret_cast<int4*>(dst)[pos++] = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
            }
        }
    }
    for (int i = full_k + lane; i < max_k; i += 32) { dst[i] = __ldg(src + i); }
    __syncwarp();
    if (lane == 0) { w.micro_lead[g] = -2 - 2 * g; }
}

__device__ __forceinline__ void sort_micro_order_and_bitmap(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const groups = load(w.flags + 70);
    if (load(w.flags + 4) || int64_t(groups) * p.h < 2048 || groups > w.max_micro_slots || !w.micro_mask) {
        return;
    }
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    uint32_t* bits = reinterpret_cast<uint32_t*>(w.seen[warp]);
    int* dst_base = reinterpret_cast<int*>(w.k);

    bool const can_order = (int64_t(p.total_q) + 4LL * groups + int64_t(gridDim.x) + 16) * 4 <= w.avail_mask_bytes;
    int g_begin = int(blockIdx.x) * Warps + warp;
    int g_end   = groups;
    int g_step  = int(gridDim.x) * Warps;
    if (can_order) {
        auto grid = cooperative_groups::this_grid();
        int* slot_map  = reinterpret_cast<int*>(w.micro_mask);
        int* tmp_start = slot_map + p.total_q;
        int* tmp_len   = tmp_start + groups;
        int* tmp_lead  = tmp_len + groups;
        int* tmp_max   = tmp_lead + groups;
        int* blk_cnt   = tmp_max + groups;

        int const g_chunk = (groups + int(gridDim.x) - 1) / int(gridDim.x);
        int const g_lo = min(groups, int(blockIdx.x) * g_chunk);
        int const g_hi = min(groups, g_lo + g_chunk);
        for (int g = g_lo + threadIdx.x; g < g_hi; g += Threads) {
            tmp_start[g] = load(w.micro_start + g);
            tmp_len[g]   = load(w.micro_len + g);
            tmp_lead[g]  = load(w.micro_lead + g);
            tmp_max[g]   = load(w.micro_max + g);
        }

        int const chunk = (p.total_q + int(gridDim.x) - 1) / int(gridDim.x);
        int const s_lo = min(p.total_q, int(blockIdx.x) * chunk);
        int const s_hi = min(p.total_q, s_lo + chunk);
        int my_cnt = 0;
        for (int i = s_lo + threadIdx.x; i < s_hi; i += Threads) { my_cnt += (load(slot_map + i) >= 0); }
        int* sbuf = reinterpret_cast<int*>(w.seen);
        for (int d = 16; d; d >>= 1) { my_cnt += __shfl_down_sync(0xffffffffu, my_cnt, d); }
        if (lane == 0) { sbuf[warp] = my_cnt; }
        __syncthreads();
        if (threadIdx.x < 32) {
            int tot = lane < Warps ? sbuf[lane] : 0;
            for (int d = 16; d; d >>= 1) { tot += __shfl_down_sync(0xffffffffu, tot, d); }
            if (lane == 0) { blk_cnt[blockIdx.x] = tot; }
        }
        grid.sync();

        if (threadIdx.x < 32) {
            int psum = 0, mx = 0;
            for (int b = lane; b < int(gridDim.x); b += 32) {
                int const c = load(blk_cnt + b);
                if (b < int(blockIdx.x)) { psum += c; }
                mx = max(mx, c);
            }
            for (int d = 16; d; d >>= 1) {
                psum += __shfl_down_sync(0xffffffffu, psum, d);
                mx = max(mx, __shfl_down_sync(0xffffffffu, mx, d));
            }
            if (lane == 0) {
                sbuf[0] = psum;
                sbuf[1] = load(blk_cnt + blockIdx.x);
                sbuf[2] = mx;
            }
        }
        __syncthreads();
        int const my_base = sbuf[0];
        int const my_tot  = sbuf[1];
        int const max_blk = sbuf[2];
        int out_base = my_base;
        __syncthreads();  // All warps must read the totals before reusing sbuf.

        for (int base = s_lo; base < s_hi; base += Threads) {
            int const pos = base + threadIdx.x;
            int const g = pos < s_hi ? load(slot_map + pos) : -1;
            unsigned const mask = __ballot_sync(0xffffffffu, g >= 0);
            int const w_rank = __popc(mask & ((1u << lane) - 1));
            if (lane == 0) { sbuf[warp] = __popc(mask); }
            __syncthreads();
            if (threadIdx.x < 32) {
                int const val = lane < Warps ? sbuf[lane] : 0;
                int inc = val;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    int const up = __shfl_up_sync(0xffffffffu, inc, d);
                    if (lane >= d) { inc += up; }
                }
                if (lane < Warps) { sbuf[lane] = inc - val; }
                if (lane == Warps - 1) { sbuf[Warps] = inc; }
            }
            __syncthreads();
            if (g >= 0) {
                int const dst_g = out_base + sbuf[warp] + w_rank;
                w.micro_start[dst_g] = load(tmp_start + g);
                w.micro_len[dst_g]   = load(tmp_len + g);
                w.micro_lead[dst_g]  = load(tmp_lead + g);
                w.micro_max[dst_g]   = load(tmp_max + g);
            }
            out_base += sbuf[Warps];
            __syncthreads();
        }

        int const avg_blk = (groups + int(gridDim.x) - 1) / int(gridDim.x);
        if (max_blk <= avg_blk + 2) {
            __threadfence();
            __syncthreads();
            g_begin = my_base + warp;
            g_end   = my_base + my_tot;
            g_step  = Warps;
        } else {
            grid.sync();
        }
    }
    if (g_step == int(gridDim.x) * Warps) {
        for (int g_base = 0; g_base < g_end; g_base += g_step) {
            int const g = g_base + warp * int(gridDim.x) + int(blockIdx.x);
            if (g >= g_end) { break; }
            sort_micro_bitmap_one(p, w, g, warp, lane, bits, dst_base);
        }
    } else {
        for (int g = g_begin; g < g_end; g += g_step) {
            sort_micro_bitmap_one(p, w, g, warp, lane, bits, dst_base);
        }
    }
}

enum class UnionPath { General, Direct, Ranked, Window, Short };

template <UnionPath Path = UnionPath::General, typename Layout>
static __device__ __noinline__ bool union_micro_candidate(
    MaskedPreparation& w, Layout& u, int c, int existing_groups,
    int team, int tid, int team_warp, int lane, bool early_abort,
    int2 range = make_int2(0, 0)
) {
    constexpr bool FullGroup = Path != UnionPath::General;
    constexpr bool Direct = Path == UnionPath::Direct;
    constexpr bool Short = Path == UnionPath::Short;
    constexpr bool Window = Path == UnionPath::Window || Short;
    constexpr bool Ranked = Path == UnionPath::Ranked || Window;
    int const base_group = Ranked ? 0 : existing_groups;
    constexpr int TeamThreads = Layout::TeamThreads;
    constexpr int HashCap = Layout::HashCap;
    constexpr int MaxPartial = Layout::MaxPartial;
    static_assert(MaxPartial >= Layout::MaxUnique);
    // Four 256-word bitmaps use the lower half of kv. The fifth borrows
    // partial_mask until tail validation. The upper half holds packed entries.
    static_assert(!Window || (TeamThreads == 128 && HashCap == 2048 && MaxPartial >= 1024));
    constexpr int WarpsPerTeam = TeamThreads / 32;
    constexpr int HashMixShift = (HashCap == 2048) ? 11 : 10;
    constexpr uint32_t HashMask = uint32_t(HashCap - 1);
    auto const& p = w.params;
    // Hash entries store at most ten row bits. Leave the remaining
    // 22 bits for physical quad indices, including later requests in a
    // padded batch. The bitmap paths keep their own 16-bit encoding.
    constexpr int HashRowBits = 10;
    constexpr uint32_t HashRows = (1u << HashRowBits) - 1;
    // Use an odd stride for the large table. Keep quadratic probing for
    // the smaller, more densely occupied table used by eight teams.
    auto probe_step = [] __device__ (uint32_t b, uint32_t probe) {
        if constexpr (HashCap == 2048) { return (b >> 10) | 1u; }
        return probe + 1u;
    };
    auto hash_block = [] __device__ (int32_t b) -> uint32_t {
        // Preserve distinct slots within each aligned HashCap-block range.
        uint32_t const x = uint32_t(b) ^ (uint32_t(b) >> HashMixShift);
        // Short windows use the physical block order without a permutation.
        if constexpr (Direct) { return x & HashMask; }
        return (x * 2654435761u) & HashMask;
    };

    flash::named_barrier_sync(TeamThreads, team);
    {
        uint4* kv4 = reinterpret_cast<uint4*>(u.team_mem[team].kv);
        uint4 const z4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int k = tid; k < (Short ? 128 : Window ? 256 : HashCap / 4); k += TeamThreads) { kv4[k] = z4; }
        if constexpr (Window && !Short) {
            if (!FullGroup || range.y > 4) {
                for (int k = tid; k < 64; k += TeamThreads) { reinterpret_cast<uint4*>(u.partial_mask[team])[k] = z4; }
            }
        }
    }

    if (team_warp == 0) {
        int const start = FullGroup ? range.x : load(w.cand_start + c);
        int const len = FullGroup ? range.y : load(w.cand_len + c);
        // A candidate has at most ten rows. Keep their counts in meta[0..9].
        int const cnt = lane < len && lane < 10 ? load(w.selected + start + lane) : 0;
        if (lane < 10) { u.meta[team][lane] = cnt; }
        int min_cnt = lane < len ? cnt : INT_MAX;
        int sum_blocks = cnt >> 2;
        bool const has_tail = __any_sync(0xffffffffu, (cnt & 3) != 0);
        bool const full_rows = __all_sync(0xffffffffu, lane >= len || (cnt & ~3) == 2048);
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            min_cnt = min(min_cnt, __shfl_xor_sync(0xffffffffu, min_cnt, d));
            sum_blocks += __shfl_xor_sync(0xffffffffu, sum_blocks, d);
        }
        if (lane == 0) {
            int const tile_tok = p.is_e4m3 ? 64 : 32;
            int const cap_tokens = w.micro_pt_stride & ~(tile_tok - 1);
            // Use the full table width even for a shorter final group.
            // Bitmap paths must stay within the original budget.
            int const budget = (Short && w.mask_group_words == 8) ? 1024 : !FullGroup && MaxPartial >= UnionMicroSmem::WideQuads && w.mask_group_words >= 8
                ? UnionMicroSmem::WideQuads : UnionMicroSmem::MaxUnique;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
            // On SM80 GQA=16, native Sm80WideN32 achieves ~42% TFU with 1.0x KV work, so
            // 4-warp Sm80GroupPrefix (~54% raw MMA) only wins when sum_blocks / (4 * U) >= 0.80.
            int const sm80_gqa16_cap = budget;
            int const limit_blocks = min(min(budget, sm80_gqa16_cap),
                min(cap_tokens >> 2, max(4, (sum_blocks * 7) / 10)));
#else
            int const limit_blocks = min(budget,
                min(cap_tokens >> 2, max(4, (sum_blocks * 7) / 10)));
#endif
            bool const descale_ok = !w.descale_grp || range_descale_uniform(w.descale_grp, start, start + len);
            if constexpr (Ranked) { u.meta[team][12] = existing_groups; }
            u.meta[team][15] = 0;
            u.meta[team][16] = 0;
            u.meta[team][17] = 0;
            u.meta[team][18] = 0;
            u.meta[team][19] = start;
            u.meta[team][20] = len;
            u.meta[team][21] = full_rows;
            u.meta[team][22] = 0;
            u.meta[team][23] = INT_MAX;
            u.meta[team][24] = -1;
            u.meta[team][25] = 0;
            u.meta[team][26] = 0;
            u.meta[team][29] = len <= 10 && len > 0 ? (1 << len) - 1 : 0;
            // Keep these inputs immutable through insertion and tail validation.
            u.meta[team][30] = (!descale_ok || len < 2 || len > 10 || min_cnt <= 0 || cap_tokens < tile_tok) ? -1 : limit_blocks;
            u.meta[team][31] = has_tail;
        }
    }
    flash::named_barrier_sync(TeamThreads, team);
    int const limit_blocks = u.meta[team][30];
    if (limit_blocks < 0 || u.meta[team][20] > w.mask_group_words
        || (FullGroup && !u.meta[team][21]) || (Window && u.meta[team][20] > (Short ? 8 : 5))) { return false; }
    int64_t const capacity = int64_t(p.num_pages) * p.page_size;
    // For long GQA12 windows, split the table into a presence bitmap and
    // a dense list of entries in physical block order. Each bit covers
    // four tokens. The rank offsets borrow partial_mask until the tail check.
    constexpr int BitmapWords = UnionMicroSmem::BitmapWords;
    bool const ranked = Ranked || (!FullGroup && HashCap == 2 * BitmapWords && MaxPartial >= BitmapWords
        && !early_abort && u.meta[team][21] && p.h == 12 && p.h_k == 1
        && capacity >= 24576 && capacity <= int64_t(BitmapWords) * 32 * 4);
    auto rank_of = [&](uint32_t b) -> int {
        uint32_t const lower = (1u << (b & 31u)) - 1u;
        // Keep the warp offsets in hist through tail validation.
        return u.hist[team][b >> 10] + u.partial_mask[team][b >> 5]
            + __popc(u.team_mem[team].kv[b >> 5] & lower);
    };

    {
        uint32_t* kv = u.team_mem[team].kv;
        int64_t const cap = int64_t(p.num_pages) * p.page_size;
        int const len_cur = u.meta[team][20];
        int const start_cur = u.meta[team][19];
        bool const gqa16 = p.h == 16 * p.h_k;
        bool const pipeline_row = WarpsPerTeam == 4 && len_cur == WarpsPerTeam;
        constexpr int64_t MaxBlocks = Ranked ? (1LL << 29) : (1LL << (32 - HashRowBits));
        uint32_t const max_blocks = uint32_t(min(MaxBlocks, cap / 4));
        int my_new = 0;
        int32_t my_min_b = INT_MAX;
        int32_t my_max_b = -1;

        auto scan_all_rows = [&](auto&& on_quad_row) {
            if constexpr (Ranked) {
                if (Short && WarpsPerTeam == 4 && len_cur == 8) {
                    auto const* ptr0 = p.page_table + int64_t(start_cur + team_warp) * p.page_table_batch_stride;
                    auto const* ptr1 = ptr0 + 4 * p.page_table_batch_stride;
                    int const s0 = int((reinterpret_cast<uintptr_t>(ptr0) & 15u) >> 2);
                    auto run8 = [&](auto ld_fn) {
                        #pragma unroll 1
                        for (int batch = 0; batch < 16; batch += 2) {
                            int const off = batch * 128 + lane * 4;
                            int4 const q0a = ld_fn(ptr0 + off);
                            int4 const q1a = ld_fn(ptr1 + off);
                            int4 const q0b = ld_fn(ptr0 + off + 128);
                            int4 const q1b = ld_fn(ptr1 + off + 128);
                            on_quad_row(q0a, team_warp);
                            on_quad_row(q1a, team_warp + 4);
                            on_quad_row(q0b, team_warp);
                            on_quad_row(q1b, team_warp + 4);
                        }
                    };
                    if (s0 == 0) {
                        run8([](int const* q) { return __ldg(reinterpret_cast<int4 const*>(q)); });
                    } else if (s0 == 2) {
                        run8([](int const* q) {
                            int2 const a = __ldg(reinterpret_cast<int2 const*>(q));
                            int2 const b = __ldg(reinterpret_cast<int2 const*>(q + 2));
                            return make_int4(a.x, a.y, b.x, b.y);
                        });
                    } else {
                        run8([](int const* q) {
                            int const a = __ldg(q);
                            int2 const m = __ldg(reinterpret_cast<int2 const*>(q + 1));
                            int const b = __ldg(q + 3);
                            return make_int4(a, m.x, m.y, b);
                        });
                    }
                } else if (pipeline_row) {
                    auto const* tokens = p.page_table + int64_t(start_cur + team_warp) * p.page_table_batch_stride;
                    int const sh = int((reinterpret_cast<uintptr_t>(tokens) & 15u) >> 2);
                    auto run4 = [&](auto ld_fn) {
                        #pragma unroll 1
                        for (int i = 0; i < 2048; i += 512) {
                            auto const* src = tokens + i + lane * 4;
                            int4 const q0 = ld_fn(src);
                            int4 const q1 = ld_fn(src + 128);
                            int4 const q2 = ld_fn(src + 256);
                            int4 const q3 = ld_fn(src + 384);
                            on_quad_row(q0, team_warp);
                            on_quad_row(q1, team_warp);
                            on_quad_row(q2, team_warp);
                            on_quad_row(q3, team_warp);
                        }
                    };
                    if (sh == 0) {
                        run4([](int const* q) { return __ldg(reinterpret_cast<int4 const*>(q)); });
                    } else if (sh == 2) {
                        run4([](int const* q) {
                            int2 const a = __ldg(reinterpret_cast<int2 const*>(q));
                            int2 const b = __ldg(reinterpret_cast<int2 const*>(q + 2));
                            return make_int4(a.x, a.y, b.x, b.y);
                        });
                    } else {
                        run4([](int const* q) {
                            int const a = __ldg(q);
                            int2 const m = __ldg(reinterpret_cast<int2 const*>(q + 1));
                            int const b = __ldg(q + 3);
                            return make_int4(a, m.x, m.y, b);
                        });
                    }
                } else {
                    #pragma unroll 1
                    for (int chunk = team_warp; chunk < len_cur * 4; chunk += WarpsPerTeam) {
                        int const r = chunk >> 2;
                        int const off = (chunk & 3) * 512;
                        auto const* src = p.page_table + int64_t(start_cur + r) * p.page_table_batch_stride + off + lane * 4;
                        int const sh = int((reinterpret_cast<uintptr_t>(src) & 15u) >> 2);
                        int4 q0, q1, q2, q3;
                        if (sh == 0) {
                            q0 = __ldg(reinterpret_cast<int4 const*>(src));
                            q1 = __ldg(reinterpret_cast<int4 const*>(src + 128));
                            q2 = __ldg(reinterpret_cast<int4 const*>(src + 256));
                            q3 = __ldg(reinterpret_cast<int4 const*>(src + 384));
                        } else if (sh == 2) {
                            int2 const a0 = __ldg(reinterpret_cast<int2 const*>(src)), b0 = __ldg(reinterpret_cast<int2 const*>(src + 2));
                            int2 const a1 = __ldg(reinterpret_cast<int2 const*>(src + 128)), b1 = __ldg(reinterpret_cast<int2 const*>(src + 130));
                            int2 const a2 = __ldg(reinterpret_cast<int2 const*>(src + 256)), b2 = __ldg(reinterpret_cast<int2 const*>(src + 258));
                            int2 const a3 = __ldg(reinterpret_cast<int2 const*>(src + 384)), b3 = __ldg(reinterpret_cast<int2 const*>(src + 386));
                            q0 = make_int4(a0.x, a0.y, b0.x, b0.y);
                            q1 = make_int4(a1.x, a1.y, b1.x, b1.y);
                            q2 = make_int4(a2.x, a2.y, b2.x, b2.y);
                            q3 = make_int4(a3.x, a3.y, b3.x, b3.y);
                        } else {
                            int const a0 = __ldg(src), b0 = __ldg(src + 3); int2 const m0 = __ldg(reinterpret_cast<int2 const*>(src + 1));
                            int const a1 = __ldg(src + 128), b1 = __ldg(src + 131); int2 const m1 = __ldg(reinterpret_cast<int2 const*>(src + 129));
                            int const a2 = __ldg(src + 256), b2 = __ldg(src + 259); int2 const m2 = __ldg(reinterpret_cast<int2 const*>(src + 257));
                            int const a3 = __ldg(src + 384), b3 = __ldg(src + 387); int2 const m3 = __ldg(reinterpret_cast<int2 const*>(src + 385));
                            q0 = make_int4(a0, m0.x, m0.y, b0);
                            q1 = make_int4(a1, m1.x, m1.y, b1);
                            q2 = make_int4(a2, m2.x, m2.y, b2);
                            q3 = make_int4(a3, m3.x, m3.y, b3);
                        }
                        on_quad_row(q0, r);
                        on_quad_row(q1, r);
                        on_quad_row(q2, r);
                        on_quad_row(q3, r);
                    }
                }
            } else {
                auto read_quad = [](int const* x, bool aligned) {
                    return aligned ? __ldg(reinterpret_cast<int4 const*>(x))
                                   : make_int4(__ldg(x), __ldg(x + 1), __ldg(x + 2), __ldg(x + 3));
                };
                if (pipeline_row) {
                    auto const* tokens = p.page_table + int64_t(start_cur + team_warp) * p.page_table_batch_stride;
                    bool const aligned = (reinterpret_cast<uintptr_t>(tokens) & 15u) == 0u;
                    #pragma unroll 1
                    for (int i = 0; i < 2048; i += 512) {
                        auto const* src = tokens + i + lane * 4;
                        int4 const q0 = read_quad(src, aligned);
                        int4 const q1 = read_quad(src + 128, aligned);
                        int4 const q2 = read_quad(src + 256, aligned);
                        int4 const q3 = read_quad(src + 384, aligned);
                        on_quad_row(q0, team_warp);
                        on_quad_row(q1, team_warp);
                        on_quad_row(q2, team_warp);
                        on_quad_row(q3, team_warp);
                    }
                } else {
                    #pragma unroll 1
                    for (int strip = team_warp; strip < len_cur * 16; strip += WarpsPerTeam) {
                        int const r = strip >> 4;
                        auto const* tokens = p.page_table + int64_t(start_cur + r) * p.page_table_batch_stride;
                        bool const aligned = (reinterpret_cast<uintptr_t>(tokens) & 15u) == 0u;
                        on_quad_row(read_quad(tokens + ((strip & 15) * 32 + lane) * 4, aligned), r);
                    }
                }
            }
        };
        auto insert_quad = [&](int4 const q, uint32_t row_bit, bool direct) {
            uint32_t const x = uint32_t(q.x);
            int32_t const b = q.x >> 2;
            bool const bad = ((x & 3u) | (uint32_t(q.y) ^ (x + 1u))
                | (uint32_t(q.z) ^ (x + 2u)) | (uint32_t(q.w) ^ (x + 3u))) != 0;
            if (bad || uint32_t(b) >= max_blocks) {
                atomicExch(&u.meta[team][17], 1);
            } else {
                uint32_t const b_hi = uint32_t(b) << HashRowBits;
                my_min_b = min(my_min_b, b);
                my_max_b = max(my_max_b, b);
                uint32_t slot = hash_block(b) & HashMask;
                // The low-bit permutation is bijective within the table.
                if (direct) {
                    uint32_t const old = atomicOr(&kv[slot], b_hi | row_bit);
                    my_new += int(old == 0u);
                    if (old & row_bit) { atomicExch(&u.meta[team][17], 1); }
                    return;
                }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                // PPU0010 lacks native TSM CAS without stack spill; use tsm.atm.swap.b32
                // lock with sentinel kLock (low HashRowBits==0, disjoint from 0u and all valid entries).
                constexpr uint32_t kLock = 0x80000000u;
                bool inserted = false;
                bool done = false;
                uint32_t probe = 0;
                #pragma unroll 1
                while (!done) {
                    uint32_t const old = smem_atomic_exch(&kv[slot], kLock);
                    if (old != kLock) {
                        uint32_t next_val = old;
                        bool dup = false;
                        if (old == 0u) {
                            next_val = b_hi | row_bit;
                            ++my_new;
                            inserted = true;
                        } else if ((old >> HashRowBits) == uint32_t(b)) {
                            dup = (old & row_bit) != 0u;
                            next_val = old | row_bit;
                            inserted = true;
                        }
                        smem_atomic_exch(&kv[slot], next_val);
                        if (dup) { atomicExch(&u.meta[team][17], 1); }
                        if (inserted || ++probe >= 512u) {
                            done = true;
                        } else {
                            slot = (slot + probe_step(b, probe - 1u)) & HashMask;
                        }
                    }
                }
                if (!inserted) { atomicExch(&u.meta[team][17], 1); }
#else
                bool inserted = false;
                #pragma unroll 1
                for (uint32_t probe = 0; probe < 512; ++probe) {
                    uint32_t const old = atomicCAS(&kv[slot], 0u, b_hi | row_bit);
                    if (old == 0u) {
                        ++my_new;
                        inserted = true;
                        break;
                    }
                    if ((old >> HashRowBits) == uint32_t(b)) {
                        if (atomicOr(&kv[slot], row_bit) & row_bit) {
                            atomicExch(&u.meta[team][17], 1);
                        }
                        inserted = true;
                        break;
                    }
                    slot = (slot + probe_step(b, probe)) & HashMask;
                }
                if (!inserted) { atomicExch(&u.meta[team][17], 1); }
#endif
            }
        };
        if constexpr (Window) {
            auto* const last_mask = reinterpret_cast<uint32_t*>(u.partial_mask[team]);
            uint32_t const win_origin = uint32_t(u.meta[team][12]);
            auto commit_quad = [&](int4 const q, int r) {
                uint32_t const x = uint32_t(q.x), b = x >> 2, rb = b - win_origin;
                bool const bad = ((x & 3u) | (uint32_t(q.y) ^ (x + 1u))
                    | (uint32_t(q.z) ^ (x + 2u)) | (uint32_t(q.w) ^ (x + 3u))) != 0;
                if (bad || b >= max_blocks || rb >= (Short ? 2048u : 8192u)) { atomicExch(&u.meta[team][17], 1); }
                else {
                    if constexpr (Short) {
                        atomicOr(kv + (rb >> 2), 1u << (((rb & 3u) << 3) + r));
                    } else {
                        uint32_t* const bits = r == 4 ? last_mask : kv + 256 * r;
                        // Interleave four 8K-token stripes to spread short requests across lanes.
                        uint32_t const code = ((rb & 2047u) << 2) | (rb >> 11);
                        atomicOr(bits + (code >> 5), 1u << (code & 31));
                    }
                }
            };
            scan_all_rows([&](int4 q, int r) { commit_quad(q, r); });
            flash::named_barrier_sync(TeamThreads, team);
            uint32_t m[2][5], bits4[4];
            bool const pair_halves = Short && !p.is_e4m3 && p.h == 16 * p.h_k && w.mask_group_words == 8 && len_cur > 4;
            // Packed counts: left/right/full use 11/11/10 bits, the three
            // N16 planes use 10 bits each and the two outside pairs use 16 each.
            uint32_t side_counts = 0;
            uint32_t plane_counts = 0;
            uint32_t edge_counts = 0;
            uint32_t const full_mask = (1u << len_cur) - 1u;
            int before[2];
            int val = 0;
            if constexpr (Short) {
                uint4 const data = reinterpret_cast<uint4 const*>(kv)[tid];
                bits4[0] = data.x; bits4[1] = data.y; bits4[2] = data.z; bits4[3] = data.w;
                if (pair_halves) {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint32_t y = bits4[i];
                        val += __popc(y) << 16;
                        uint32_t const x = y ^ (full_mask * 0x01010101u);
                        uint32_t const nz = ((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x;
                        side_counts += uint32_t(__popc(~nz & 0x80808080u)) << 22;
                        y |= y >> 2; y |= y >> 1;
                        uint32_t const a = y & 0x01010101u;
                        uint32_t const b = (y >> 4) & 0x01010101u;
                        val += __popc(a | b);
                        side_counts += __popc(a & ~b) + (__popc(b & ~a) << 11);
                        uint32_t const row_pairs = bits4[i] | (bits4[i] >> 1);
                        uint32_t const edge_bits = ~((row_pairs >> 2) | (row_pairs >> 4));
                        edge_counts += __popc(a & ~b & edge_bits) + (__popc(b & ~a & edge_bits) << 16);
                        uint32_t const crossing = a & b;
                        uint32_t const prefer_last = (row_pairs >> 6) | (bits4[i] >> 2);
                        uint32_t const first_bits = crossing & ~(row_pairs >> 6) & (row_pairs | ~prefer_last);
                        uint32_t const last_bits = crossing & ~row_pairs & prefer_last;
                        uint32_t const middle_bits = crossing & ~((row_pairs >> 2) | (row_pairs >> 4));
                        plane_counts += __popc(first_bits) + (__popc(last_bits) << 10) + (__popc(middle_bits) << 20);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 4; i++) {
                        uint32_t y = bits4[i];
                        val += __popc(y) << 16;
                        y |= y >> 2; y |= y >> 1;
                        val += __popc((y | (y >> 4)) & 0x01010101u);
                    }
                }
            } else {
                bool const has5 = len_cur > 4;
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    int const idx = 2 * tid + k;
                    uint32_t all = 0;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        m[k][r] = kv[r * 256 + idx];
                        all |= m[k][r];
                        val += __popc(m[k][r]) << 16;
                    }
                    m[k][4] = has5 ? last_mask[idx] : 0u;
                    if (has5) {
                        all |= m[k][4];
                        val += __popc(m[k][4]) << 16;
                    }
                    before[k] = val & 0xffff;
                    val += __popc(all);
                }
            }
            int sum = val;
            uint32_t side_scan = side_counts;
            uint32_t plane_scan = plane_counts;
            uint32_t edge_scan = edge_counts;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const a = __shfl_up_sync(0xffffffffu, sum, d);
                if (lane >= d) { sum += a; }
                if constexpr (Short) {
                    if (pair_halves) {
                        uint32_t const b = __shfl_up_sync(0xffffffffu, side_scan, d);
                        if (lane >= d) { side_scan += b; }
                        uint32_t const planes_up = __shfl_up_sync(0xffffffffu, plane_scan, d);
                        if (lane >= d) { plane_scan += planes_up; }
                        uint32_t const edges_up = __shfl_up_sync(0xffffffffu, edge_scan, d);
                        if (lane >= d) { edge_scan += edges_up; }
                    }
                }
            }
            if (lane == 31) {
                u.hist[team][team_warp] = sum;
                if constexpr (Short) {
                    if (pair_halves) {
                        u.hist[team][4 + team_warp] = side_scan;
                        u.hist[team][8 + team_warp] = plane_scan;
                        u.hist[team][12 + team_warp] = edge_scan;
                    }
                }
            }
            flash::named_barrier_sync(TeamThreads, team);
            int off = sum - val, totals = 0;
            uint32_t side_off = side_scan - side_counts, side_totals = 0;
            uint32_t plane_off = plane_scan - plane_counts, plane_totals = 0;
            uint32_t edge_off = edge_scan - edge_counts, edge_totals = 0;
            #pragma unroll
            for (int k = 0; k < (Short ? 4 : 3); ++k) {
                int const n = u.hist[team][k];
                if (team_warp > k) { off += n; }
                if constexpr (Short) {
                    totals += n;
                    if (pair_halves) {
                        uint32_t const pair = uint32_t(u.hist[team][k + 4]);
                        if (team_warp > k) { side_off += pair; }
                        side_totals += pair;
                        uint32_t const planes = u.hist[team][k + 8];
                        if (team_warp > k) { plane_off += planes; }
                        plane_totals += planes;
                        uint32_t const edges = u.hist[team][12 + k];
                        if (team_warp > k) { edge_off += edges; }
                        edge_totals += edges;
                    }
                }
            }
            if (tid == 127) {
                int const total = off + val;
                u.meta[team][16] = total & 0xffff;
                if ((total >> 16) != len_cur * 512) { atomicExch(&u.meta[team][17], 1); }
            }
            off &= 0xffff;
            if constexpr (Short) {
                if (pair_halves) {
                    int const num_quads = totals & 65535;
                    int na = side_totals & 2047u, nb = (side_totals >> 11) & 2047u;
                    int const full_quads = side_totals >> 22;
                    bool const pack_triples = len_cur >= 7 && num_quads <= 1024 && full_quads >= 8;
                    int const left_edges = edge_totals & 65535u, right_edges = edge_totals >> 16;
                    int const shared_edges = (plane_totals >> 20) & 1023u;
                    int const max_triples = pack_triples
                        ? min(31, min(int(plane_totals & 1023u), min(int((plane_totals >> 10) & 1023u),
                            shared_edges + left_edges + right_edges)) >> 3)
                        : 0;
                    int const excess = (max_triples << 3) - shared_edges;
                    int const triples = max_triples - int((excess >= 8 && ((na + nb - excess) & 8) != 0));
                    int const edge_need = max(0, triples * 8 - shared_edges);
                    int const take_left = max(max(0, edge_need - right_edges),
                        min(min(edge_need, left_edges), (edge_need + na - nb + 1) >> 1));
                    int const take_right = edge_need - take_left;
                    int left_seen = edge_off & 65535u, right_seen = edge_off >> 16;
                    int const left_taken = min(left_seen, take_left), right_taken = min(right_seen, take_right);
                    na -= take_left; nb -= take_right;
                    int const plane_size = triples * 8;
                    int first_pos = plane_off & 1023u, last_pos = (plane_off >> 10) & 1023u, center_pos = (plane_off >> 20) & 1023u;
                    if (tid == 0) {
                        u.hist[team][32] = na + (nb << 16);
                        u.hist[team][33] = full_quads;
                        u.hist[team][35] = triples;
                    }
                    int const fa = na & ~7, fb = nb & ~7;
                    int const common = num_quads - na - nb - 3 * plane_size;
                    int ra = side_off & 2047u, rb = (side_off >> 11) & 2047u;
                    ra -= left_taken; rb -= right_taken; center_pos += left_taken + right_taken;
                    int full_pos = side_off >> 22;
                    first_pos = min(first_pos, plane_size);
                    last_pos = min(last_pos, plane_size);
                    center_pos = min(center_pos, plane_size);
                    int regular_pos = full_quads + off - ra - rb - full_pos - first_pos - last_pos - center_pos;
                    int j = off;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t y = bits4[i];
                        #pragma unroll 1
                        while (y && j < limit_blocks) {
                            int const n = (__ffs(y) - 1) >> 3;
                            uint32_t const rb_idx = uint32_t(tid * 16 + i * 4 + n);
                            uint32_t const mask = (y >> (n * 8)) & 255u;
                            bool const left_edge = mask < 4u, right_edge = (mask & 63u) == 0;
                            bool const left_only = mask < 16u, right_only = (mask & 15u) == 0;
                            bool const left = left_only && !(left_edge && left_seen < take_left);
                            bool const right = right_only && !(right_edge && right_seen < take_right);
                            left_seen += int(left_edge); right_seen += int(right_edge);
                            bool const full = mask == full_mask;
                            int const left_slot = ra - fa + (ra < fa ? num_quads : common + nb - fb);
                            int const right_slot = rb - fb + (rb < fb ? num_quads - fa : common);
                            bool const both = !left && !right;
                            bool const take_last = !(mask & 3u) && (mask & 196u);
                            bool const first = (mask >= 16u && mask < 64u && (mask & 15u) && !take_last) && first_pos < plane_size;
                            bool const last = !left_only && !right_only && take_last && last_pos < plane_size;
                            bool const center = both && !(mask & 60u) && center_pos < plane_size;
                            int const tbase = num_quads - fa - fb - 1;
                            int const front = tbase - (8 * (last_pos >> 2) + (last_pos & 3));
                            int const middle = tbase - (8 * (first_pos >> 2) + 4 + (first_pos & 3));
                            int const back = tbase - (2 * plane_size + center_pos);
                            int const sh = first ? middle : last ? front : center ? back : regular_pos;
                            regular_pos += int(both && !full && !first && !last && !center);
                            first_pos += int(first); last_pos += int(last); center_pos += int(center);
                            int const slot = left ? left_slot : right ? right_slot : full ? full_pos : sh;
                            ra += int(left); rb += int(right); full_pos += int(full);
                            if (uint32_t(slot) < uint32_t(limit_blocks)) { kv[BitmapWords + slot] = (rb_idx << 16) | mask; }
                            ++j;
                            y &= ~(255u << (8 * n));
                        }
                    }
                } else {
                    if (tid == 0) { u.hist[team][32] = 0; u.hist[team][33] = 0; u.hist[team][35] = 0; }
                    int j = off;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t const y = bits4[i];
                        if (y) {
                            uint32_t const base_rb = uint32_t(tid * 16 + i * 4);
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                uint32_t const mask = (y >> (n * 8)) & 255u;
                                if (mask && j < limit_blocks) {
                                    kv[BitmapWords + j++] = ((base_rb + uint32_t(n)) << 16) | mask;
                                }
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    int j = off + before[k];
                    uint32_t all = m[k][0] | m[k][1] | m[k][2] | m[k][3] | m[k][4];
                    #pragma unroll 1
                    while (all && j < limit_blocks) {
                        int const bit = __ffs(all) - 1;
                        uint32_t const code = (tid * 2 + k) * 32 + bit;
                        uint32_t const rb = (code >> 2) | ((code & 3u) << 11);
                        uint32_t packed = rb << 16;
                        #pragma unroll
                        for (int r = 0; r < 5; ++r) { packed |= ((m[k][r] >> bit) & 1u) << r; }
                        kv[BitmapWords + j++] = packed;
                        all &= all - 1;
                    }
                }
            }
        } else if (ranked) {
            // Validate every quad before using its block number as a relative bit index.
            uint32_t const rank_origin = Ranked ? uint32_t(u.meta[team][12]) : 0u;
            auto mark_block_rb = [&](int4 const q, int) {
                uint32_t const x = uint32_t(q.x);
                uint32_t const b = x >> 2;
                uint32_t const rb = b - rank_origin;
                bool const bad = ((x & 3u) | (uint32_t(q.y) ^ (x + 1u))
                    | (uint32_t(q.z) ^ (x + 2u)) | (uint32_t(q.w) ^ (x + 3u))) != 0;
                if (bad || b >= max_blocks || rb >= BitmapWords * 32u) { atomicExch(&u.meta[team][17], 1); }
                else { atomicOr(&kv[rb >> 5], 1u << (rb & 31u)); }
            };
            scan_all_rows(mark_block_rb);
            flash::named_barrier_sync(TeamThreads, team);
            // Scan the bitmap in warp-sized chunks, then scan the 32 totals.
            for (int idx = tid; idx < BitmapWords; idx += TeamThreads) {
                int const n = __popc(kv[idx]);
                int val = n;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    int const a = __shfl_up_sync(0xffffffffu, val, d);
                    if (lane >= d) { val += a; }
                }
                if (lane == 31) { u.hist[team][idx >> 5] = val; }
                u.partial_mask[team][idx] = val - n;
            }
            flash::named_barrier_sync(TeamThreads, team);
            if (!team_warp) {
                int const n = u.hist[team][lane];
                int val = n;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    int const a = __shfl_up_sync(0xffffffffu, val, d);
                    if (lane >= d) { val += a; }
                }
                u.hist[team][lane] = val - n;
                if (lane == 31) { u.meta[team][16] = val; }
            }
            flash::named_barrier_sync(TeamThreads, team);
            if (u.meta[team][17] || u.meta[team][16] > limit_blocks) { return false; }
            // Use meta[15] for pass-2 duplicates so pass-2 can start immediately without a second barrier.
            auto mark_row_rb = [&](uint32_t rb, uint32_t bit) {
                uint32_t const prev = atomicOr(&kv[BitmapWords + rank_of(rb)], (rb << 16) | bit);
                if (prev & bit) { atomicExch(&u.meta[team][15], 1); }
            };
            if (pipeline_row) {
                int const* tokens = p.page_table + int64_t(start_cur + team_warp) * p.page_table_batch_stride;
                uint32_t const bit = 1u << team_warp;
                if constexpr (Ranked) {
                    #pragma unroll 1
                    for (int i = 0; i < 2048; i += 1024) {
                        auto const* src = tokens + i + lane * 4;
                        uint32_t const rb0 = (uint32_t(__ldg(src)) >> 2) - rank_origin;
                        uint32_t const rb1 = (uint32_t(__ldg(src + 128)) >> 2) - rank_origin;
                        uint32_t const rb2 = (uint32_t(__ldg(src + 256)) >> 2) - rank_origin;
                        uint32_t const rb3 = (uint32_t(__ldg(src + 384)) >> 2) - rank_origin;
                        uint32_t const rb4 = (uint32_t(__ldg(src + 512)) >> 2) - rank_origin;
                        uint32_t const rb5 = (uint32_t(__ldg(src + 640)) >> 2) - rank_origin;
                        uint32_t const rb6 = (uint32_t(__ldg(src + 768)) >> 2) - rank_origin;
                        uint32_t const rb7 = (uint32_t(__ldg(src + 896)) >> 2) - rank_origin;
                        mark_row_rb(rb0, bit);
                        mark_row_rb(rb1, bit);
                        mark_row_rb(rb2, bit);
                        mark_row_rb(rb3, bit);
                        mark_row_rb(rb4, bit);
                        mark_row_rb(rb5, bit);
                        mark_row_rb(rb6, bit);
                        mark_row_rb(rb7, bit);
                    }
                } else {
                    #pragma unroll 1
                    for (int i = 0; i < 2048; i += 512) {
                        auto const* src = tokens + i + lane * 4;
                        uint32_t const rb0 = (uint32_t(__ldg(src)) >> 2) - rank_origin;
                        uint32_t const rb1 = (uint32_t(__ldg(src + 128)) >> 2) - rank_origin;
                        uint32_t const rb2 = (uint32_t(__ldg(src + 256)) >> 2) - rank_origin;
                        uint32_t const rb3 = (uint32_t(__ldg(src + 384)) >> 2) - rank_origin;
                        mark_row_rb(rb0, bit);
                        mark_row_rb(rb1, bit);
                        mark_row_rb(rb2, bit);
                        mark_row_rb(rb3, bit);
                    }
                }
            } else {
                #pragma unroll 1
                for (int strip = team_warp; strip < len_cur * 16; strip += WarpsPerTeam) {
                    int const r = strip >> 4;
                    int const i = ((strip & 15) * 32 + lane) * 4;
                    int const* tokens = p.page_table + int64_t(start_cur + r) * p.page_table_batch_stride;
                    uint32_t const rb = (uint32_t(__ldg(tokens + i)) >> 2) - rank_origin;
                    mark_row_rb(rb, 1u << r);
                }
            }
        } else if (Direct || (HashCap == 2048 && !early_abort && u.meta[team][21])) {
            bool const direct = Direct || max_blocks <= HashCap;
            scan_all_rows([&](int4 q, int r) { insert_quad(q, 1u << r, direct); });
        } else {
            #pragma unroll 1
            for (int r = 0; r < len_cur; ++r) {
                int const count = u.meta[team][r];
                int const full_k = count & ~3;
                int const* tokens = p.page_table + int64_t(start_cur + r) * p.page_table_batch_stride;
                uint32_t const row_bit = 1u << r;
                int const n_pass = (early_abort && r == 1 && full_k > 1024) ? 4 : 1;
                #pragma unroll 1
                for (int pass = 0; pass < n_pass; ++pass) {
                    int const b_start = pass * 512;
                    int const b_end = (n_pass == 4 && pass < 3) ? min(full_k, b_start + 512) : full_k;
                    int const sh = int((reinterpret_cast<uintptr_t>(tokens) & 15u) >> 2);
                    #pragma unroll 1
                    for (int base = b_start; base < b_end; base += TeamThreads * 4) {
                        int const i = base + tid * 4;
                        if (i < b_end) {
                            insert_quad(read_quad_fast(tokens + i, sh), row_bit, false);
                        }
                    }
                    // Only the early-abort path needs a team-wide count between passes.
                    if (early_abort) {
                        #pragma unroll
                        for (int d = 16; d; d >>= 1) { my_new += __shfl_down_sync(0xffffffffu, my_new, d); }
                        if (lane == 0 && my_new) { atomicAdd(&u.meta[team][16], my_new); }
                        my_new = 0;
                        flash::named_barrier_sync(TeamThreads, team);
                        bool const abort = u.meta[team][17] || u.meta[team][16] > limit_blocks;
                        // Finish reading the decision before any warp starts the next pass.
                        flash::named_barrier_sync(TeamThreads, team);
                        if (abort) { return false; }
                    }
                }
            }
        }

        if (!ranked) {
            #pragma unroll
            for (int d = 16; d; d >>= 1) {
                my_new += __shfl_down_sync(0xffffffffu, my_new, d);
                my_min_b = min(my_min_b, __shfl_xor_sync(0xffffffffu, my_min_b, d));
                my_max_b = max(my_max_b, __shfl_xor_sync(0xffffffffu, my_max_b, d));
            }
            if (lane == 0) {
                if (my_new) { atomicAdd(&u.meta[team][16], my_new); }
                if (my_min_b < INT_MAX) { atomicMin(&u.meta[team][23], my_min_b); }
                if (my_max_b >= 0) { atomicMax(&u.meta[team][24], my_max_b); }
            }
        }
        if (!ranked && tid < 32) {
            u.hist[team][tid] = 0;
            u.hist[team][32 + tid] = 0;
        }
    }
    flash::named_barrier_sync(TeamThreads, team);

    if (u.meta[team][31]) {
        if (team_warp == 0) {
            // Up to ten rows with three tails each fit in one warp.
            // Distinct rows can reference the same token through disjoint masks.
            // Only duplicates within a row invalidate the group.
            int const r = lane / 3;
            int const k = lane - r * 3;
            int const row = u.meta[team][19] + r;
            int const count = r < u.meta[team][20] ? u.meta[team][r] : 0;
            bool const active = k < (count & 3);
            int tok = -1;
            uint32_t const active_lanes = __ballot_sync(0xffffffffu, active);
            if (active) {
                int const* tail = p.page_table + int64_t(row) * p.page_table_batch_stride + (count & ~3);
                tok = __ldg(tail + k);
                uint32_t const bit = 1u << r;
                bool invalid = tok < 0 || int64_t(tok) >= int64_t(p.num_pages) * p.page_size
                    || (k > 0 && tok == __ldg(tail)) || (k > 1 && tok == __ldg(tail + 1));
                uint32_t const b = uint32_t(tok) >> 2;
                if constexpr (Window) {
                    uint32_t const rb = b - uint32_t(u.meta[team][12]);
                    if constexpr (Short) {
                        if (rb < 2048u && (u.team_mem[team].kv[rb >> 2] & (1u << (((rb & 3u) << 3) + r)))) { invalid = true; }
                    } else {
                        auto const* bits = r == 4 ? reinterpret_cast<uint32_t const*>(u.partial_mask[team])
                                                  : u.team_mem[team].kv + r * 256;
                        uint32_t const code = ((rb & 2047u) << 2) | (rb >> 11);
                        if (rb < 8192u && ((bits[code >> 5] >> (code & 31)) & 1u)) { invalid = true; }
                    }
                } else if (ranked) {
                    uint32_t const rb = b - (Ranked ? uint32_t(u.meta[team][12]) : 0u);
                    if (!invalid && rb < BitmapWords * 32u && (u.team_mem[team].kv[rb >> 5] & (1u << (rb & 31u)))) {
                        invalid |= (u.team_mem[team].kv[BitmapWords + rank_of(rb)] & bit) != 0;
                    }
                } else {
                    uint32_t slot = hash_block(b) & HashMask;
                    #pragma unroll 1
                    for (uint32_t probe = 0; probe < 512; ++probe) {
                        uint32_t const cur = u.team_mem[team].kv[slot];
                        if (!cur) { break; }
                        if ((cur >> HashRowBits) == b) { invalid |= (cur & bit) != 0; break; }
                        slot = (slot + probe_step(b, probe)) & HashMask;
                    }
                }
                if (invalid) { atomicExch(&u.meta[team][17], 1); }
            }
            uint32_t survivors = active_lanes, owners = 1u << r;
            if constexpr (Short) {
                // Equal addresses on consecutive rows at the same tail position.
                // The phase prevents chains longer than three, even for irregular input.
                int const phase = (__shfl_sync(0xffffffffu, count, 0) + r) & 3;
                int const prior_token = __shfl_up_sync(0xffffffffu, tok, 3);
                uint32_t const links = __ballot_sync(0xffffffffu, active && lane >= 3 && phase >= 2 && prior_token == tok);
                survivors &= ~links;
                uint32_t const next_links = (links >> lane);
                owners |= (next_links & 8u) ? (2u << r) : 0u;
                owners |= ((next_links & 72u) == 72u) ? (4u << r) : 0u;
            }
            if (lane == 0) { u.meta[team][18] = __popc(survivors); }
            if ((survivors >> lane) & 1u) {
                int const pos = __popc(survivors & ((1u << lane) - 1u));
                u.tail_tok[team][pos] = tok;
                u.tail_mask[team][pos] = uint16_t(owners);
            }
        }
        flash::named_barrier_sync(TeamThreads, team);
    }
    if (u.meta[team][15] || u.meta[team][17] || u.meta[team][16] > limit_blocks) { return false; }

    bool const packed_masks = Short && ranked && !p.is_e4m3 && p.h == 16 * p.h_k && w.mask_group_words == 8 && u.meta[team][20] > 4;
    if (ranked) {
        int const comm_need = p.is_e4m3 ? 16 : 8;
        // Reserve one fully shared tile for the first softmax step. If the
        // first 64 blocks have fewer than comm_need common quads, mask all tiles.
        if (team_warp == 0) {
            uint32_t const all = u.meta[team][29];
            int const win_origin = Ranked ? u.meta[team][12] : 0;
            int n = 0;
            int const first_blk = win_origin + int(u.team_mem[team].kv[BitmapWords] >> 16);
            if (packed_masks) {
                n = u.hist[team][33] >= 8 ? 8 : 0;
                if (lane < n) { u.comm8[team][lane] = win_origin + int(u.team_mem[team].kv[BitmapWords + lane] >> 16); }
                if (!lane) {
                    u.meta[team][10] = n ? 255 : 0;
                    u.meta[team][11] = 0;
                }
            } else {
                uint32_t t0 = 0u, t1 = 0u;
                uint32_t const e0 = u.team_mem[team].kv[BitmapWords + lane];
                uint32_t const e1 = u.team_mem[team].kv[BitmapWords + 32 + lane];
                {
                    uint32_t const peers = __ballot_sync(0xffffffffu, (e0 & 65535u) == all);
                    int const rank = __popc(peers & ((1u << lane) - 1u));
                    bool const active = rank < comm_need && (e0 & 65535u) == all;
                    t0 = __ballot_sync(0xffffffffu, active);
                    if (active) { u.comm8[team][rank] = win_origin + int(e0 >> 16); }
                    n = __popc(t0);
                }
                {
                    uint32_t const peers = __ballot_sync(0xffffffffu, (e1 & 65535u) == all);
                    int const rank = n + __popc(peers & ((1u << lane) - 1u));
                    bool const active = rank < comm_need && (e1 & 65535u) == all;
                    t1 = __ballot_sync(0xffffffffu, active);
                    if (active) { u.comm8[team][rank] = win_origin + int(e1 >> 16); }
                    n += __popc(t1);
                }
                if (n >= comm_need) {
                    int const keep0_tot = 32 - __popc(t0);
                    bool const keep0 = !((t0 >> lane) & 1u);
                    bool const keep1 = !((t1 >> lane) & 1u);
                    int const p0 = __popc((~t0) & ((1u << lane) - 1u));
                    int const p1 = keep0_tot + __popc((~t1) & ((1u << lane) - 1u));
                    __syncwarp();
                    if (keep0) { u.team_mem[team].kv[BitmapWords + comm_need + p0] = e0; }
                    if (keep1) { u.team_mem[team].kv[BitmapWords + comm_need + p1] = e1; }
                }
                if (lane == 0) {
                    u.meta[team][10] = int(t0);
                    u.meta[team][11] = int(t1);
                }
            }
            if (lane == 0) {
                u.meta[team][22] = (n >= comm_need ? comm_need : 0);
                // Padding must read a valid selected token even without a
                // common tile or a tail. Unused cache pages may contain NaNs.
                u.meta[team][23] = first_blk;
                int extra_common = 0;
                if (packed_masks && n >= 8) {
                    int const counts = u.hist[team][32];
                    int const priv = ((counts & 65535) >> 3) + (counts >> 19) + 3*u.hist[team][35];
                    int const tiles = (4 * u.meta[team][16] + u.meta[team][18] + 31) >> 5;
                    // Preserve the two shared masked iterations expected by the dual pipeline.
                    int const room = priv ? max(1, tiles - priv - 2) : tiles;
                    extra_common = 8 * max(0, min(u.hist[team][33] >> 3, room) - 1);
                }
                u.meta[team][25] = u.meta[team][16] - (n >= comm_need ? comm_need : 0) - extra_common;
                u.meta[team][26] = extra_common;
                u.meta[team][27] = 1;
                u.meta[team][28] = 0;
            }
        }
    } else {
        uint32_t* kv = u.team_mem[team].kv;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        // Deterministic in-place bitonic sort on kv[0..HashCap-1] (non-zero ascending by block id,
        // zeros to the tail) so UnionPath::General produces bit-identical outputs across repeats.
        #pragma unroll 1
        for (int k = 2; k <= HashCap; k <<= 1) {
            #pragma unroll 1
            for (int j = k >> 1; j > 0; j >>= 1) {
                #pragma unroll 1
                for (int p_idx = tid; p_idx < HashCap / 2; p_idx += TeamThreads) {
                    int const ix = ((p_idx & ~(j - 1)) << 1) | (p_idx & (j - 1));
                    int const iy = ix | j;
                    uint32_t const vx = kv[ix], vy = kv[iy];
                    if (vx != vy) {
                        bool const asc = (ix & k) == 0;
                        bool const x_gt_y = (vx == 0u) ? true : (vy != 0u && vx > vy);
                        if (x_gt_y == asc) {
                            kv[ix] = vy;
                            kv[iy] = vx;
                        }
                    }
                }
                flash::named_barrier_sync(TeamThreads, team);
            }
        }
        int const U = u.meta[team][16];
        int const n_chunks = (U + 31) >> 5;
        uint16_t const all_mask = uint16_t(u.meta[team][29]);
        int const comm_need = p.is_e4m3 ? 16 : 8;
        #pragma unroll 1
        for (int ch = team_warp; ch < n_chunks; ch += WarpsPerTeam) {
            int const idx = (ch << 5) + lane;
            bool const is_comm = (idx < U) && (uint16_t(kv[idx] & HashRows) == all_mask);
            uint32_t const cm = __ballot_sync(0xffffffffu, is_comm);
            if (lane == 0) { u.hist[team][ch] = __popc(cm); }
        }
        flash::named_barrier_sync(TeamThreads, team);
        if (team_warp == 0) {
            int const c0 = lane < n_chunks ? u.hist[team][lane] : 0;
            int s0 = c0;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const up = __shfl_up_sync(0xffffffffu, s0, d);
                if (lane >= d) { s0 += up; }
            }
            int const base1 = __shfl_sync(0xffffffffu, s0, 31);
            if (lane < n_chunks) { u.hist[team][lane] = s0 - c0; }
            int const c1 = (lane + 32) < n_chunks ? u.hist[team][lane + 32] : 0;
            int s1 = c1;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const up = __shfl_up_sync(0xffffffffu, s1, d);
                if (lane >= d) { s1 += up; }
            }
            int const tot_comm = base1 + __shfl_sync(0xffffffffu, s1, 31);
            if (lane + 32 < n_chunks) { u.hist[team][lane + 32] = base1 + s1 - c1; }
            if (lane == 0) {
                int const U_comm = min(comm_need, tot_comm);
                u.meta[team][22] = U_comm;
                u.meta[team][23] = U > 0 ? int32_t(kv[0] >> HashRowBits) : 0;
                u.meta[team][25] = tot_comm - U_comm;
                u.meta[team][26] = U - tot_comm;
                u.meta[team][27] = 0;
                u.meta[team][28] = 0;
            }
        }
#else
        int32_t min_b = u.meta[team][23];
        int32_t max_b = u.meta[team][24];
        if (min_b > max_b) { min_b = 0; max_b = 0; }
        uint32_t const span = uint32_t(max_b - min_b);
        // With two KV heads the cache footprint grows sooner. Favor locality
        // across common and partial blocks from 24K tokens on this path.
        int const sort_threshold = !FullGroup && p.h == 16 * p.h_k ? 4096
            : (p.h == 24 && p.h_k == 2) ? 24576 : 32768;
        bool const use_64bkt = !p.is_e4m3 && !Direct && span >= 2048u && int64_t(p.num_pages) * p.page_size >= sort_threshold;
        uint32_t const bkt_limit = use_64bkt ? 64u : 32u;
        int shift = 0;
        while ((span >> shift) >= bkt_limit) { ++shift; }
        if (tid == 0) {
            u.meta[team][23] = min_b;
            u.meta[team][24] = max_b;
            u.meta[team][27] = use_64bkt ? 1 : 0;
            u.meta[team][28] = shift;
        }
        flash::named_barrier_sync(TeamThreads, team);
        uint16_t const all_mask = uint16_t(u.meta[team][29]);
        int const comm_need = p.is_e4m3 ? 16 : 8;
        #pragma unroll 1
        for (int idx = tid; idx < HashCap; idx += TeamThreads) {
            uint32_t const entry = kv[idx];
            if (entry != 0u) {
                int32_t const b = int32_t(entry >> HashRowBits);
                uint16_t const m = uint16_t(entry & HashRows);
                bool reserved = false;
                if (m == all_mask && *static_cast<volatile int*>(&u.meta[team][22]) < comm_need) {
                    int const cs = atomicAdd(&u.meta[team][22], 1);
                    if (cs < comm_need) {
                        u.comm8[team][cs] = b;
                        kv[idx] = 0u;
                        reserved = true;
                    }
                }
                if (!reserved) {
                    int const key_bkt = use_64bkt
                        ? int(min(63u, uint32_t(b - min_b) >> shift))
                        : (int(min(31u, uint32_t(b - min_b) >> shift)) + ((m == all_mask) ? 0 : 32));
                    atomicAdd(&u.hist[team][key_bkt], 1);
                }
            }
        }
#endif
    }
    flash::named_barrier_sync(TeamThreads, team);
#if !(defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100)
    if (!ranked) {
        if (team_warp < 2) {
            int const h_off = team_warp * 32;
            int const c_cnt = u.hist[team][h_off + lane];
            int s = c_cnt;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const up = __shfl_up_sync(0xffffffffu, s, d);
                if (lane >= d) { s += up; }
            }
            if (lane == 31) {
                if (team_warp == 0) { u.meta[team][25] = s; }
                else { u.meta[team][26] = s; }
            }
            u.hist[team][h_off + lane] = s - c_cnt;
            int const comm_need = p.is_e4m3 ? 16 : 8;
            int const U_comm = min(comm_need, u.meta[team][22]);
            if (tid == 0) { u.meta[team][22] = U_comm; }
            if (team_warp == 0 && lane < comm_need) {
                uint32_t const sort_mask = p.is_e4m3 ? 0xffffu : 0xffu;
                int32_t x = (lane < U_comm) ? u.comm8[team][lane] : INT_MAX;
                for (int kk = 2; kk <= comm_need; kk <<= 1) {
                    for (int jj = kk >> 1; jj > 0; jj >>= 1) {
                        int32_t const pval = __shfl_xor_sync(sort_mask, x, jj, comm_need);
                        bool const dir = ((lane & kk) == 0);
                        x = ((lane & jj) == 0) ? (dir ? min(x, pval) : max(x, pval)) : (dir ? max(x, pval) : min(x, pval));
                    }
                }
                u.comm8[team][lane] = x;
            }
        }
        flash::named_barrier_sync(TeamThreads, team);
    }
#endif

    {
        int const comm_need = p.is_e4m3 ? 16 : 8;
        int const comm_shift = p.is_e4m3 ? 4 : 3;
        int const tile_tok = p.is_e4m3 ? 64 : 32;
        int const U_comm_total = u.meta[team][22];
        int const take_comm = (U_comm_total >= comm_need) ? comm_need : 0;
        bool const single_sorted = (u.meta[team][27] != 0);
        int const s0_total = u.meta[team][25];
        int const s1_total = u.meta[team][26];
        int const non_comm8 = single_sorted ? (s0_total + s1_total) : 0;
        int const common_rem = (take_comm == comm_need && !single_sorted) ? s0_total : 0;
        int const common_total = U_comm_total + (single_sorted ? non_comm8 : common_rem);
        int const extra_common = Short && ranked ? u.meta[team][26] : 0;
        int const pure_comm_tiles = (take_comm == comm_need) ? (single_sorted ? 1 + (extra_common >> comm_shift) : (common_total >> comm_shift)) : 0;
        int const comm_in_part = (take_comm == comm_need) ? (single_sorted ? 0 : (common_rem & (comm_need - 1))) : U_comm_total;
        int const partial_cnt = single_sorted ? non_comm8 - extra_common : s1_total;
        int const tail_n = u.meta[team][18];
        int const cap_tokens = w.micro_pt_stride & ~(tile_tok - 1);
        int const total_unique = single_sorted ? common_total : (common_total + partial_cnt);
        int const total_tokens = total_unique * 4 + tail_n;
        int const total_tiles = (total_tokens + tile_tok - 1) / tile_tok;
        int const U_pad = total_tiles * tile_tok;
        int const partial_tiles = total_tiles - pure_comm_tiles;
        int const part_pad = partial_tiles * tile_tok;
        if (total_tokens <= 0 || U_pad > cap_tokens
            || partial_cnt > MaxPartial
            || total_unique > (MaxPartial >= UnionMicroSmem::WideQuads ? UnionMicroSmem::WideQuads : UnionMicroSmem::MaxUnique)) {
            return false;
        }
        if (tid == 0) {
            u.meta[team][24] = comm_in_part;
            u.meta[team][30] = U_pad;
            u.meta[team][31] = take_comm;
        }

        uint32_t* kv = u.team_mem[team].kv;
        int32_t const min_b = u.meta[team][23];
        int const shift = u.meta[team][28];
        uint16_t const all_mask = uint16_t(u.meta[team][29]);
        int* dst_tok = reinterpret_cast<int*>(w.k) + int64_t(base_group + c) * w.micro_pt_stride;
        int4* dst_tok4 = reinterpret_cast<int4*>(dst_tok);
        uint32_t* dst_mask_base = w.micro_mask + int64_t(base_group + c) * w.mask_row_u32;

        int const win_origin = Ranked ? u.meta[team][12] : 0;
        bool const fuse_ranked_mask = (Layout::Teams == 4) && Ranked && !packed_masks
            && (Short ? (w.mask_group_words == 8) : (w.mask_group_words == 4 || w.mask_group_words == 5));
        if (packed_masks) {
            // Consume the reversed list in output order. Any reserved first
            // eight quads are emitted separately by the existing comm8 path.
            int const whole_quads = partial_cnt & ~7;
            for (int quad_base = team_warp * 32; quad_base < non_comm8; quad_base += TeamThreads) {
                int const out_quad = quad_base + lane;
                uint32_t const entry = out_quad < non_comm8 ? kv[BitmapWords + total_unique - 1 - out_quad] : 0u;
                if (out_quad < non_comm8) {
                    int const pos = out_quad >= partial_cnt ? out_quad + (U_pad >> 2) - total_unique : out_quad;
                    int const v = (win_origin + int(entry >> 16)) << 2;
                    dst_tok4[pos] = make_int4(v, v + 1, v + 2, v + 3);
                    if (out_quad >= whole_quads && out_quad < partial_cnt) {
                        u.partial_mask[team][out_quad] = uint16_t(entry);
                    }
                }
                if (quad_base < whole_quads) {
                    uint32_t row_bits = entry & 255u;
                    #pragma unroll
                    for (int d = 1; d <= 4; d <<= 1) {
                        uint32_t const low = d == 1 ? 0x55u : (d == 2 ? 0x33u : 0x0fu);
                        uint32_t const peer = __shfl_xor_sync(0xffffffffu, row_bits, d);
                        row_bits = (lane & d) ? ((row_bits & (low << d)) | ((peer >> d) & low))
                                        : ((row_bits & low) | ((peer & low) << d));
                    }
                    row_bits = (row_bits | (row_bits << 12)) & 0x000f000fu;
                    row_bits = (row_bits | (row_bits << 6)) & 0x03030303u;
                    row_bits = (row_bits | (row_bits << 3)) & 0x11111111u;
                    if (out_quad < whole_quads) { dst_mask_base[out_quad] = row_bits * 15u; }
                }
            }
        } else if (ranked) {
            int const mask_rows = w.mask_group_words;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
            bool const sm80_try_priv2x2 = (Layout::Teams == 4) && Ranked && !p.is_e4m3
                && p.h == 16 * p.h_k && mask_rows == 4 && u.meta[team][20] == 4
                && take_comm == 8 && partial_tiles >= 2 && partial_tiles < 256 && non_comm8 >= 16;
            int sm80_pk = 0;
            if (sm80_try_priv2x2) {
                if (tid < 6) { u.hist[team][tid] = 0; }
                flash::named_barrier_sync(TeamThreads, team);
                int ca = 0, cb = 0;
                #pragma unroll 1
                for (int q = tid; q < non_comm8; q += TeamThreads) {
                    int const src_idx = Window ? (take_comm + non_comm8 - 1 - q) : (take_comm + q);
                    uint32_t const mv = kv[BitmapWords + src_idx] & 15u;
                    ca += int((mv & 3u) != 0u && (mv & 12u) == 0u);
                    cb += int((mv & 3u) == 0u && (mv & 12u) != 0u);
                }
                #pragma unroll
                for (int dd = 16; dd; dd >>= 1) {
                    ca += __shfl_down_sync(0xffffffffu, ca, dd);
                    cb += __shfl_down_sync(0xffffffffu, cb, dd);
                }
                if (lane == 0) {
                    if (ca) { atomicAdd(&u.hist[team][0], ca); }
                    if (cb) { atomicAdd(&u.hist[team][1], cb); }
                }
                flash::named_barrier_sync(TeamThreads, team);
                int const na = u.hist[team][0] >> 3;
                int const nb = u.hist[team][1] >> 3;
                sm80_pk = ((na | nb) && (na + nb) <= (non_comm8 >> 3))
                    ? ((na & 255) | ((nb & 255) << 8)) : 0;
                if (tid == 0) {
                    u.hist[team][3] = 0;
                    u.hist[team][4] = na * 8;
                    u.hist[team][5] = (na + nb) * 8;
                    u.meta[team][28] = sm80_pk;
                }
                flash::named_barrier_sync(TeamThreads, team);
                if (sm80_pk) {
                    int const lim_a = na * 8;
                    int const lim_b = (na + nb) * 8;
                    #pragma unroll 1
                    for (int q = tid; q < non_comm8; q += TeamThreads) {
                        int const src_idx = Window ? (take_comm + non_comm8 - 1 - q) : (take_comm + q);
                        uint32_t const entry = kv[BitmapWords + src_idx];
                        int const v = (win_origin + int(entry >> 16)) << 2;
                        uint16_t const mv = uint16_t(entry & 15u);
                        int pos;
                        if ((mv & 3u) != 0u && (mv & 12u) == 0u) {
                            int const k = atomicAdd(&u.hist[team][3], 1);
                            pos = (k < lim_a) ? k : atomicAdd(&u.hist[team][5], 1);
                        } else if ((mv & 3u) == 0u && (mv & 12u) != 0u) {
                            int const k = atomicAdd(&u.hist[team][4], 1);
                            pos = (k < lim_b) ? k : atomicAdd(&u.hist[team][5], 1);
                        } else {
                            pos = atomicAdd(&u.hist[team][5], 1);
                        }
                        dst_tok4[pos] = make_int4(v, v + 1, v + 2, v + 3);
                        u.partial_mask[team][pos] = mv;
                    }
                }
            }
            if (!sm80_pk)
#endif
            {
            int const whole_quads = fuse_ranked_mask ? (Short ? (non_comm8 & ~7) : ((non_comm8 >> 5) << 5)) : 0;
            for (int quad_base = team_warp * 32; quad_base < non_comm8; quad_base += TeamThreads) {
                int const out_quad = quad_base + lane;
                uint32_t entry = 0u;
                if (out_quad < non_comm8) {
                    int const src_idx = Window ? (take_comm + non_comm8 - 1 - out_quad) : (take_comm + out_quad);
                    entry = kv[BitmapWords + src_idx];
                    int const v = (win_origin + int(entry >> 16)) << 2;
                    dst_tok4[out_quad] = make_int4(v, v + 1, v + 2, v + 3);
                    if (!fuse_ranked_mask || out_quad >= whole_quads) {
                        u.partial_mask[team][out_quad] = uint16_t(entry);
                    }
                }
                if (fuse_ranked_mask && quad_base < whole_quads) {
                    if constexpr (Short) {
                        uint32_t row_bits = entry & 255u;
                        #pragma unroll
                        for (int d = 1; d <= 4; d <<= 1) {
                            uint32_t const low = d == 1 ? 0x55u : (d == 2 ? 0x33u : 0x0fu);
                            uint32_t const peer = __shfl_xor_sync(0xffffffffu, row_bits, d);
                            row_bits = (lane & d) ? ((row_bits & (low << d)) | ((peer >> d) & low))
                                            : ((row_bits & low) | ((peer & low) << d));
                        }
                        row_bits = (row_bits | (row_bits << 12)) & 0x000f000fu;
                        row_bits = (row_bits | (row_bits << 6)) & 0x03030303u;
                        row_bits = (row_bits | (row_bits << 3)) & 0x11111111u;
                        if (out_quad < whole_quads) { dst_mask_base[out_quad] = row_bits * 15u; }
                    } else {
                        int const nb = quad_base >> 3;
                        if (mask_rows == 4) {
                            uint32_t const a = __ballot_sync(0xffffffffu, entry & 1u);
                            uint32_t const b = __ballot_sync(0xffffffffu, entry & 2u);
                            uint32_t const c0 = __ballot_sync(0xffffffffu, entry & 4u);
                            uint32_t const d0 = __ballot_sync(0xffffffffu, entry & 8u);
                            if (lane < 16) {
                                uint32_t const bits = (lane & 2) ? ((lane & 1) ? d0 : c0) : ((lane & 1) ? b : a);
                                uint32_t v = (bits >> (((lane >> 2) & 3) * 8)) & 0xffu;
                                v = (v | (v << 12)) & 0x000F000Fu;
                                v = (v | (v << 6)) & 0x03030303u;
                                v = (v | (v << 3)) & 0x11111111u;
                                dst_mask_base[4 * nb + lane] = v * 15u;
                            }
                        } else {
                            uint32_t const b0 = __ballot_sync(0xffffffffu, entry & 1u);
                            uint32_t const b1 = __ballot_sync(0xffffffffu, entry & 2u);
                            uint32_t const b2 = __ballot_sync(0xffffffffu, entry & 4u);
                            uint32_t const b3 = __ballot_sync(0xffffffffu, entry & 8u);
                            uint32_t const b4 = __ballot_sync(0xffffffffu, entry & 16u);
                            int const tile_idx = nb + (lane >> 3);
                            int const row_idx = lane & 7;
                            if (row_idx < 5) {
                                uint32_t const ballot = (row_idx == 0) ? b0 : (row_idx == 1) ? b1
                                    : (row_idx == 2) ? b2 : (row_idx == 3) ? b3 : b4;
                                uint32_t v = (ballot >> ((lane >> 3) * 8)) & 0xFFu;
                                v = (v | (v << 12)) & 0x000F000Fu;
                                v = (v | (v << 6)) & 0x03030303u;
                                v = (v | (v << 3)) & 0x11111111u;
                                dst_mask_base[5 * tile_idx + row_idx] = v * 15u;
                            }
                        }
                    }
                }
            }
            }
        } else {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
            int const U = u.meta[team][16];
            int const n_chunks = (U + 31) >> 5;
            #pragma unroll 1
            for (int ch = team_warp; ch < n_chunks; ch += WarpsPerTeam) {
                int const idx = (ch << 5) + lane;
                uint32_t const entry = (idx < U) ? kv[idx] : 0u;
                uint16_t const m_val = uint16_t(entry & HashRows);
                bool const is_comm = (idx < U) && (m_val == all_mask);
                uint32_t const cm = __ballot_sync(0xffffffffu, is_comm);
                int const comm_rank = u.hist[team][ch] + __popc(cm & ((1u << lane) - 1u));
                int const part_rank = idx - comm_rank;
                if (idx < U) {
                    int32_t const b = int32_t(entry >> HashRowBits);
                    int32_t const v0 = b << 2;
                    int4 const q = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
                    if (is_comm) {
                        if (comm_rank < U_comm_total) {
                            u.comm8[team][comm_rank] = b;
                        } else {
                            int const slot_pos = comm_rank - U_comm_total;
                            if (slot_pos < comm_in_part) {
                                dst_tok4[partial_cnt + slot_pos] = q;
                            } else {
                                dst_tok4[(part_pad >> 2) + (slot_pos - comm_in_part)] = q;
                            }
                        }
                    } else {
                        dst_tok4[part_rank] = q;
                        u.partial_mask[team][part_rank] = m_val;
                    }
                }
            }
            flash::named_barrier_sync(TeamThreads, team);
#else
            #pragma unroll 1
            for (int idx = tid; idx < HashCap; idx += TeamThreads) {
                uint32_t const entry = kv[idx];
                if (entry != 0u) {
                    int32_t const b = int32_t(entry >> HashRowBits);
                    uint16_t const m_val = uint16_t(entry & HashRows);
                    int const key_bkt = single_sorted
                        ? int(min(63u, uint32_t(b - min_b) >> shift))
                        : (int(min(31u, uint32_t(b - min_b) >> shift)) + ((m_val == all_mask) ? 0 : 32));
                    int const slot_pos = atomicAdd(&u.hist[team][key_bkt], 1)
                        + ((single_sorted && key_bkt >= 32) ? s0_total : 0);
                    int32_t const v0 = b << 2;
                    int4 const q = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
                    if (!single_sorted && m_val == all_mask) {
                        if (slot_pos < comm_in_part) {
                            dst_tok4[partial_cnt + slot_pos] = q;
                        } else {
                            dst_tok4[(part_pad >> 2) + (slot_pos - comm_in_part)] = q;
                        }
                    } else {
                        dst_tok4[slot_pos] = q;
                        u.partial_mask[team][slot_pos] = m_val;
                    }
                }
            }
#endif
        }
        int const tail_start = (partial_cnt + comm_in_part) * 4;
        #pragma unroll 1
        for (int i = tid; i < tail_n; i += TeamThreads) { dst_tok[tail_start + i] = u.tail_tok[team][i]; }
        int32_t const safe_tok = (U_comm_total > 0) ? (u.comm8[team][0] << 2)
            : ((tail_n > 0) ? u.tail_tok[team][0] : (min_b << 2));
        #pragma unroll 1
        for (int i = tail_start + tail_n + tid; i < part_pad; i += TeamThreads) { dst_tok[i] = safe_tok; }
        if (take_comm == comm_need) {
            if (tid < comm_need) {
                int32_t const v0 = u.comm8[team][tid] << 2;
                reinterpret_cast<int4*>(dst_tok + U_pad - tile_tok)[tid] = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
            }
        } else if (tid < U_comm_total) {
            int32_t const v0 = u.comm8[team][tid] << 2;
            dst_tok4[partial_cnt + tid] = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
        }
    }
    flash::named_barrier_sync(TeamThreads, team);

    {
        int const comm_need = p.is_e4m3 ? 16 : 8;
        int const comm_shift = p.is_e4m3 ? 4 : 3;
        int const U_comm_total = u.meta[team][22];
        int const take_comm = u.meta[team][31];
        bool const single_sorted = (u.meta[team][27] != 0);
        int const non_comm8 = single_sorted ? (u.meta[team][25] + u.meta[team][26]) : 0;
        int const common_rem = (take_comm == comm_need && !single_sorted) ? u.meta[team][25] : 0;
        int const common_total = U_comm_total + (single_sorted ? non_comm8 : common_rem);
        int const extra_common = Short && ranked ? u.meta[team][26] : 0;
        int const pure_comm_tiles = (take_comm == comm_need) ? (single_sorted ? 1 + (extra_common >> comm_shift) : (common_total >> comm_shift)) : 0;
        int const pure_comm_n32 = pure_comm_tiles << (p.is_e4m3 ? 1 : 0);
        int const comm_in_part = u.meta[team][24];
        int const non_tail_blocks = single_sorted ? non_comm8 - extra_common : u.meta[team][26];
        int const tail_n = u.meta[team][18];
        int const len_cur = u.meta[team][20];
        int const U_pad = u.meta[team][30];
        uint16_t const all_mask = uint16_t(u.meta[team][29]);
        int const partial_tok = non_tail_blocks * 4;
        int const tail_start = (non_tail_blocks + comm_in_part) * 4;
        int const tail_end = tail_start + tail_n;
        int const partial_nblocks = (U_pad >> 5) - pure_comm_n32;
        uint32_t* dst_mask_base = w.micro_mask + int64_t(base_group + c) * w.mask_row_u32;

        if (partial_nblocks > 0) {
            bool const fast_four = !FullGroup && (w.mask_group_words == 4 && len_cur == 4
                && ((reinterpret_cast<uintptr_t>(dst_mask_base) & 15u) == 0));
            bool const fast_five = w.mask_group_words == 5 && len_cur >= 2 && len_cur <= 5;
            // One lane per quad handles four whole tiles in a single warp.
            // The scalar-token loop below covers incomplete tiles and tails.
            int const mask_rows = w.mask_group_words;
            bool const sm80_fused_pk =
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                (Layout::Teams == 4) && Ranked && !packed_masks && mask_rows == 4 && u.meta[team][28] != 0;
#else
                false;
#endif
            bool const pre_emitted_fast = packed_masks
                || (!sm80_fused_pk && (Layout::Teams == 4) && Ranked && (Short ? (mask_rows == 8) : (mask_rows == 4 || mask_rows == 5)));
            int const fast_tiles = (packed_masks || ((Layout::Teams == 4) && Short && mask_rows == 8)) ? (non_tail_blocks >> 3)
                : mask_rows >= 4 ? (non_tail_blocks >> 5) * 4 : 0;
            // Four ballots cover 32 quads. Lanes 0..15 store four contiguous tiles of four words.
            // Packed masks and fused ranked masks already cover all complete tiles.
            if (!pre_emitted_fast && mask_rows == 4) {
                #pragma unroll 1
                for (int nb = team_warp * 4; nb < fast_tiles; nb += WarpsPerTeam * 4) {
                    uint32_t const m = u.partial_mask[team][nb * 8 + lane];
                    uint32_t const a = __ballot_sync(0xffffffffu, m & 1u);
                    uint32_t const b = __ballot_sync(0xffffffffu, m & 2u);
                    uint32_t const c0 = __ballot_sync(0xffffffffu, m & 4u);
                    uint32_t const d0 = __ballot_sync(0xffffffffu, m & 8u);
                    uint32_t const bits = (lane & 2) ? ((lane & 1) ? d0 : c0) : ((lane & 1) ? b : a);
                    uint32_t v = (bits >> (((lane >> 2) & 3) * 8)) & 0xffu;
                    v = (v | (v << 12)) & 0x000F000Fu;
                    v = (v | (v << 6)) & 0x03030303u;
                    v = (v | (v << 3)) & 0x11111111u;
                    if (lane < 16) { dst_mask_base[4 * nb + lane] = v * 15u; }
                }
            } else if (!pre_emitted_fast) {
                #pragma unroll 1
                for (int nb = team_warp * 4; nb < fast_tiles; nb += WarpsPerTeam * 4) {
                    uint16_t const mask = u.partial_mask[team][nb * 8 + lane];
                    #pragma unroll 2
                    for (int row_base = 0; row_base < mask_rows; row_base += 5) {
                        uint16_t const m16 = mask >> row_base;
                        const uint32_t b0 = __ballot_sync(0xffffffffu, (m16 >> 0) & 1u);
                        const uint32_t b1 = __ballot_sync(0xffffffffu, (m16 >> 1) & 1u);
                        const uint32_t b2 = __ballot_sync(0xffffffffu, (m16 >> 2) & 1u);
                        const uint32_t b3 = __ballot_sync(0xffffffffu, (m16 >> 3) & 1u);
                        const uint32_t b4 = __ballot_sync(0xffffffffu, (m16 >> 4) & 1u);

                        const int tile_idx = nb + (lane >> 3);
                        const int row_idx = lane & 7;

                        if (row_idx < 5 && row_base + row_idx < mask_rows) {
                            const uint32_t ballot = (row_idx == 0) ? b0 :
                                                    (row_idx == 1) ? b1 :
                                                    (row_idx == 2) ? b2 :
                                                    (row_idx == 3) ? b3 : b4;

                            // Expand each of the eight selected bits into a four-bit mask.
                            uint32_t v = (ballot >> ((lane >> 3) * 8)) & 0xFFu;
                            v = (v | (v << 12)) & 0x000F000Fu;
                            v = (v | (v << 6))  & 0x03030303u;
                            v = (v | (v << 3))  & 0x11111111u;
                            dst_mask_base[mask_rows * tile_idx + row_base + row_idx] = v * 15u;
                        }
                    }
                }
            }
            #pragma unroll 1
            for (int nb = fast_tiles + team_warp; nb < partial_nblocks; nb += WarpsPerTeam) {
                int const tok_pos = nb * 32 + lane;
                uint16_t m16 = 0;
                if (tok_pos < partial_tok) {
                    int const slot_idx = tok_pos >> 2;
                    m16 = u.partial_mask[team][slot_idx];
                } else if (tok_pos < tail_start) {
                    m16 = all_mask;
                } else if (tok_pos < tail_end) {
                    m16 = u.tail_mask[team][tok_pos - tail_start];
                }
                if (fast_four) {
                    if (__all_sync(0xffffffffu, m16 == all_mask)) {
                        if (lane == 0) { reinterpret_cast<uint4*>(dst_mask_base)[nb] = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu); }
                    } else {
                        uint32_t const b0 = __ballot_sync(0xffffffffu, (m16 >> 0) & 1u);
                        uint32_t const b1 = __ballot_sync(0xffffffffu, (m16 >> 1) & 1u);
                        uint32_t const b2 = __ballot_sync(0xffffffffu, (m16 >> 2) & 1u);
                        uint32_t const b3 = __ballot_sync(0xffffffffu, (m16 >> 3) & 1u);
                        if (lane == 0) { reinterpret_cast<uint4*>(dst_mask_base)[nb] = make_uint4(b0, b1, b2, b3); }
                    }
                } else if (fast_five) {
                    int const g_off = nb * 5;
                    if (__all_sync(0xffffffffu, m16 == all_mask)) {
                        if (lane < 5) { dst_mask_base[g_off + lane] = lane < len_cur ? 0xFFFFFFFFu : 0u; }
                    } else {
                        uint32_t const b0 = __ballot_sync(0xffffffffu, (m16 >> 0) & 1u);
                        uint32_t const b1 = __ballot_sync(0xffffffffu, (m16 >> 1) & 1u);
                        uint32_t const b2 = __ballot_sync(0xffffffffu, (m16 >> 2) & 1u);
                        uint32_t const b3 = __ballot_sync(0xffffffffu, (m16 >> 3) & 1u);
                        uint32_t const b4 = __ballot_sync(0xffffffffu, (m16 >> 4) & 1u);
                        uint32_t const ow = (lane == 0) ? b0 : ((lane == 1) ? b1 : ((lane == 2) ? b2 : ((lane == 3) ? b3 : b4)));
                        if (lane < 5) { dst_mask_base[g_off + lane] = ow; }
                    }
                } else {
                    int const g_off = nb * w.mask_group_words;
                    uint32_t out_w = 0u;
                    #pragma unroll 1
                    for (int r = 0; r < len_cur; ++r) {
                        uint32_t const bits = __ballot_sync(0xffffffffu, (m16 >> r) & 1u);
                        if (lane == r) { out_w = bits; }
                    }
                    if (lane < w.mask_group_words) {
                        dst_mask_base[g_off + lane] = (lane < len_cur) ? out_w : 0u;
                    }
                }
            }
        }
        if (tid == 0) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
            if ((Layout::Teams == 4) && Ranked && !packed_masks && w.mask_group_words == 4 && u.meta[team][28] != 0) {
                dst_mask_base[w.mask_row_u32 - 1] =
                    0x40000000u | (uint32_t(u.meta[team][28]) << 8) | uint32_t(partial_nblocks);
            } else
#endif
            dst_mask_base[w.mask_row_u32 - 1] = (take_comm == comm_need)
                ? uint32_t(partial_nblocks)
                : (0x80000000u | uint32_t(partial_nblocks));
            // One unmasked head tile seeds both softmax accumulators.
            // Partially filled private tiles stay in the shared span.
            if (packed_masks && take_comm == comm_need
                    && len_cur >= 5 && U_pad - tail_n <= 4127 && partial_nblocks < 256) {
                uint32_t const counts = u.hist[team][32];
                uint32_t const a = (counts & 65535u) >> 3, b = counts >> 19;
                uint32_t const triples = u.hist[team][35];
                if ((a | b | triples) && int(a + b + 3 * triples) <= partial_nblocks - 2) {
                    dst_mask_base[w.mask_row_u32 - 1] =
                        0x40000000u | (triples << 24) | (a << 8) | (b << 16) | uint32_t(partial_nblocks);
                }
            }
            if constexpr (FullGroup) {
                w.micro_start[c] = range.x;
                w.micro_len[c] = range.y;
                w.micro_lead[c] = -1 - 2 * c;
                w.micro_max[c] = U_pad;
            } else { w.routes[c] = U_pad; }
        }
    }
    flash::named_barrier_sync(TeamThreads, team);
    return true;
}

// The main kernel consumes groups in reverse order. Put shorter groups
// first so that they run in the last wave. A zero count means use the
// ordinary partition (which also handles partial coverage).
struct Gqa12Groups {
    int count, shorter, cut, first_adjust;

    __device__ __forceinline__ int2 range(int c) const {
        int const start = 5 * c - cut * min(c, shorter) + (c > 0 ? first_adjust : 0);
        int const len = 5 - (c < shorter ? cut : 0) + (c == 0 ? first_adjust : 0);
        return make_int2(start, len);
    }
};

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
static __device__ __forceinline__ Gqa12Groups gqa12_groups(int rows, int heads_k, int room, bool uniform, int num_sm) {
    int const wave = max(1, num_sm * 2);
#else
static __device__ __forceinline__ Gqa12Groups gqa12_groups(int rows, int heads_k, int room, bool uniform) {
    int const wave = int(gridDim.x);
#endif
    int const groups = (rows + 4) / 5;
    if (room < groups || rows < 64) { return {}; }
    // Model two main-kernel CTAs per resident Prepare CTA. Each group
    // uses one main-kernel CTA per KV head.
    int const batch = heads_k == 1 ? 2 * wave : wave;
    // For a partial first wave, adjust only the first group. Rounding to
    // the nearest group keeps its length between two and five rows.
    if (rows <= 4 * batch) {
        int const width = rows <= 3 * batch ? 3 : 4;
        int const n = (rows + width / 2) / width;
        if (n <= room) { return {n, n, 5 - width, rows - n * width}; }
    }
    int const base = (rows - 1) / (5 * batch) * batch;
    int const tail = rows - 5 * base;
    // Keep at most three quarters of the last wave in pairs. Leave
    // larger tails to the balanced four/five-row partition below.
    if (uniform && base > 0 && tail >= 2 && 2 * tail < 3 * batch && room >= base + tail / 2) {
        return {base + tail / 2, tail / 2, 3, tail & 1};
    }
    int const target = (groups + wave - 1) / wave * wave;
    int const delta = target * 5 - rows;
    if (room >= target && delta <= min(2 * wave, target)) {
        return {target, delta, 1, 0};
    }
    return uniform ? Gqa12Groups{groups, groups * 5 - rows, 1, 0} : Gqa12Groups{};
}

// If four teams leave at most one extra wave, use five on the last pass.
static __device__ __forceinline__ int four_team_end(int count, int wave) {
    int const passes = count / (4 * wave);
    int const rem = count - passes * (4 * wave);
    return passes > 0 && rem > 0 && rem <= wave ? (passes - 1) * (4 * wave) : count;
}

// Run the regular GQA12 schedule directly after the overlap probe. A
// rejected team leaves all descriptors unpublished for the generic path.
static __device__ __forceinline__ bool try_full_union(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    int const rows = p.total_q, wave = int(gridDim.x);
    int const room = min(w.max_micro_slots, rows / 2);
    int64_t const cap = int64_t(p.num_pages) * p.page_size;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    auto const groups = gqa12_groups(rows, p.h_k, room, true, p.num_sm);
#else
    auto const groups = gqa12_groups(rows, p.h_k, room, true);
#endif
    if (!groups.count || w.micro_pt_stride < 96 || w.mask_group_words != 5) { return false; }
    auto issue = [&](auto path, auto& u, int begin, int end) {
        using Layout = std::remove_reference_t<decltype(u)>;
        constexpr int T = Layout::TeamThreads;
        int const team = threadIdx.x / T, tid = threadIdx.x % T;
        for (int c = begin + team * wave + blockIdx.x; team < Layout::Teams && c < end; c += wave * Layout::Teams) {
            int2 const range = groups.range(c);
            bool const ok = union_micro_candidate<decltype(path)::value>(w, u, c, 0, team, tid, tid >> 5, tid & 31, false, range);
            if (!ok && !tid) { atomicExch(w.flags + 74, 1); }
        }
    };
    int const count = groups.count;
    if (cap <= 8192) {
        issue(std::integral_constant<UnionPath, UnionPath::Direct>{}, w.u.u4, 0, count);
    } else {
        int const split = four_team_end(count, wave);
        issue(std::integral_constant<UnionPath, UnionPath::Ranked>{}, w.u.u4, 0, split);
        if (split < count) {
            __syncthreads();  // The u4 and u5 scratch layouts alias.
            issue(std::integral_constant<UnionPath, UnionPath::Ranked>{}, w.u.u5, split, count);
        }
    }
    // No descriptor is visible to Group4Prefix until the whole grid succeeds.
    // On failure the generic path revalidates the groups and clears flag 74.
    cooperative_groups::this_grid().sync();
    if (load(w.flags + 74)) { return false; }
    for (int r = int(blockIdx.x) * Threads + threadIdx.x; r < rows; r += int(gridDim.x) * Threads) {
        w.fallback[r] = w.fallback_q[r] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        w.flags[70] = count;
        w.flags[1] = w.flags[14] = w.flags[15] = w.flags[16] = w.flags[75] = 0;
    }
    return true;
}

__device__ __forceinline__ void suffix_range_and_origin(
    MaskedPreparation const& w, int c, int2& out_range, int& out_origin
) {
    int const reqs = w.requests;
    int r = 0;
    for (int k = 1; k < reqs; ++k) {
        if (c >= w.suffix_meta[k]) { r = k; }
    }
    int const width = w.union_max_group;
    int const balanced = (width - 1) * (width - 2);
    int const j = c - w.suffix_meta[r];
    int const n = w.suffix_meta[32 + r];
    int const groups = w.suffix_meta[48 + r];
    int const short_n = width * groups - n;
    int const a = n >= balanced ? j * width - (width == 4 ? min(j, short_n) : max(0, j - groups + short_n)) : min(j * width, n - 2);
    int const b = n >= balanced ? min(n, (j + 1) * width - (width == 4 ? min(j + 1, short_n) : max(0, j + 1 - groups + short_n)))
                                : (j + 1 == groups ? n : min((j + 1) * width, n - 2));
    out_range = make_int2(w.suffix_meta[16 + r] + a, b - a);
    out_origin = w.suffix_meta[64 + r];
}

__device__ __forceinline__ void build_union_micro(unsigned address) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    if (load(w.flags + 4) || !w.micro_mask || w.max_micro_slots <= 0 || load(w.flags + 1) <= 0) {
        return;
    }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    // Reuse the existing prepare overlap probes: when GQA=16 pairwise overlap < 92%,
    // 4-row union inflation exceeds ~1.25x so native Sm80WideN32 beats Sm80GroupPrefix.
    if (load(w.flags + 78) == 3) { return; }
#endif
    int const existing_groups = load(w.flags + 70);
    int const gqa = p.h_k > 0 ? p.h / p.h_k : 0;
    int const max_group = w.union_max_group;
    int const room_slots = min(w.max_micro_slots, p.total_q / 2) - existing_groups;
    if (gqa <= 0 || gqa > 16 || max_group < 2 || max_group > 10 || room_slots <= 0 || w.micro_pt_stride < 96) {
        return;
    }
    auto grid = cooperative_groups::this_grid();
    int const* loc = w.loc;
    int const requests = w.requests;
    // Fill the last main-kernel wave by reducing rows per group. Keep
    // the physical mask stride unchanged and respect the available slots.
    int const remaining = p.total_q - (load(w.flags + 8) ? load(w.flags + 18) : 0);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    int const wave_groups = max(1, (p.num_sm * 4) / p.h_k);
#else
    int const wave_groups = max(1, (2 * int(gridDim.x)) / p.h_k);
#endif
    int const required = max(1, (remaining + max_group - 1) / max_group);
    int const target_groups = ((required + wave_groups - 1) / wave_groups) * wave_groups;
    int const fit = max(3, (remaining + target_groups - 1) / target_groups);
    // A fragmented suffix can need more CTAs than a contiguous span.
    // Keep the original width if the batch has multiple short windows.
    bool const long_windows = int64_t(p.num_pages) * p.page_size
        > int64_t(requests) * w.mask_stride * 128;
    int const group_rows = max_group != 5 && (requests == 1 || (max_group >= 8 && long_windows))
        && remaining > 0 && fit < max_group
        && (remaining + fit - 1) / fit <= room_slots ? fit : max_group;
    bool const all_native_counted = (load(w.flags + 1) == p.total_q);
    bool fast_uniform = (!w.descale_grp && existing_groups == 0 && requests == 1
        && (all_native_counted || (!load(w.flags + 2) && !load(w.flags + 3) && !load(w.flags + 4) && !load(w.flags + 8) && load(w.flags + 1) > 0))
        // Only the counted path has a completed empty-row check here.
        // Other blocks may already be setting this flag in the scan below.
        && p.total_q >= 2 && (!all_native_counted || !load(w.flags + 21)));
    int candidates = 0;
    if (fast_uniform) {
        if (!all_native_counted) {
            for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
                if (load(w.selected + row) <= 0) { atomicExch(w.flags + 21, 1); }
            }
        }
        int const full_g = p.total_q / group_rows;
        int const rem = p.total_q - full_g * group_rows;
        bool const split_tail = (rem == 1 && full_g >= 1 && group_rows > 2);
        int const total_cands = full_g + (rem > 0 ? 1 : 0);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        auto const groups = max_group == 5 && (p.h_k == 1 || p.h_k == 2)
            ? gqa12_groups(p.total_q, p.h_k, room_slots, load(w.flags + 75) != 0, p.num_sm)
            : Gqa12Groups{};
        int const wg4 = max(1, (p.num_sm * 4) / p.h_k);
#else
        auto const groups = max_group == 5 && (p.h_k == 1 || p.h_k == 2)
            ? gqa12_groups(p.total_q, p.h_k, room_slots, load(w.flags + 75) != 0)
            : Gqa12Groups{};
        int const wg4 = max(1, (2 * int(gridDim.x)) / p.h_k);
#endif
        int const req4 = (p.total_q + 3) / 4;
        int const tgt4 = ((req4 + wg4 - 1) / wg4) * wg4;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        bool const bal4 = false;
#else
        bool const bal4 = (max_group == 4 && gqa == 16 && group_rows == 4 && !groups.count
            && p.total_q >= 512 && p.total_q <= 4096
            && tgt4 > req4 && tgt4 <= room_slots && 3 * tgt4 < p.total_q);
#endif
        int const short4 = bal4 ? (4 * tgt4 - p.total_q) : 0;
        candidates = groups.count ? groups.count : bal4 ? tgt4 : min(total_cands, room_slots);
        for (int c = int(blockIdx.x) * Threads + threadIdx.x; c < candidates; c += int(gridDim.x) * Threads) {
            int start = c * group_rows;
            int length = group_rows;
            if (groups.count) {
                int2 const range = groups.range(c);
                start = range.x;
                length = range.y;
            } else if (bal4) {
                if (c < short4) {
                    start = 3 * c;
                    length = 3;
                } else {
                    start = 3 * short4 + 4 * (c - short4);
                    length = 4;
                }
            } else if (split_tail) {
                if (c == full_g - 1) { length = group_rows - 1; }
                else if (c == full_g) { start = p.total_q - 2; length = 2; }
            } else if (rem > 0 && c == full_g) {
                length = rem;
            }
            w.cand_start[c] = start;
            w.cand_len[c] = length;
            w.routes[c] = 0;
        }
        if (blockIdx.x == 0 && !load(w.flags + 75)) {
            if (threadIdx.x == 0) { w.flags[71] = 0; w.flags[77] = 0; }
            bool const probe = min(load(w.selected), load(w.selected + 1)) >= 64;
            int const hits = probe ? block_pair_overlap_blocks(p, w.selected, 0, 1, w.dense[0]) : 0;
            if (threadIdx.x == 0) { w.flags[79] = probe && hits < 256; }
        }
        grid.sync();
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        if (load(w.flags + 78) == 3) { return; }
#endif
        if (load(w.flags + 21)) { fast_uniform = false; }
    }
    // Masked tiles consume a contiguous prefix in each request (or 0 rows for chunked-prefill
    // batches with flags[8] == 0). Partition each remaining suffix independently into Window/Short/Ranked.
    bool const suffixes = !w.descale_grp && loc && ((requests > 1 && requests <= 16 && load(w.flags + 75) == 1)
            || (requests == 1 && load(w.flags + 75) == 3 && load(w.flags + 8)))
        && (max_group == 4 || max_group == 8 || max_group == 5) && !existing_groups;
    if (!suffixes) {
        if (threadIdx.x == 0) { w.suffix_meta[81] = 0; w.suffix_meta[82] = 0; }
        __syncthreads();
    }
    if (suffixes) {
        if (threadIdx.x == 0) {
            bool const has_masked = load(w.flags + 8) != 0;
            MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
            int const width = max_group;
            int const balanced = (width - 1) * (width - 2);
            int offset = 0, extra = 0, available = 0;
            for (int r = 0; r < requests; ++r) {
                int const uq = has_masked ? load(mw.used_q_masked + r) : 0;
                int const beg = load(loc + r) + uq;
                int const n = load(loc + r + 1) - beg;
                w.suffix_meta[16 + r] = beg;
                w.suffix_meta[32 + r] = n;
                int const count = n < 2 ? 0 : (n + width - 1) / width;
                extra += count;
                if (n >= balanced) { available += n / (width - 1) - count; }
            }
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
            int const wave_size = max(1, (p.num_sm * 4) / p.h_k);
#else
            int const wave_size = min(int(gridDim.x), max(1, 2 * int(gridDim.x) / p.h_k));
#endif
            int const target = (extra + wave_size - 1) / wave_size * wave_size;
            extra = target <= room_slots && target - extra <= available ? target - extra : 0;
            bool comp = true;
            int64_t const span = int64_t(p.num_pages / requests) * p.page_size;
            for (int r = 0; r < requests; ++r) {
                int const n = w.suffix_meta[32 + r];
                int groups = n >= 2 ? (n + width - 1) / width : 0;
                if (n >= balanced) {
                    int const add = min(extra, n / (width - 1) - groups);
                    groups += add;
                    extra -= add;
                }
                if (n == 1) { comp = false; }
                w.suffix_meta[r] = offset;
                w.suffix_meta[48 + r] = groups;
                int const orig = int((span * r) >> 2);
                int64_t const end_blk_full = (span * (r + 1) - 1) >> 2;
                bool const uq_pos = has_masked && load(mw.used_q_masked + r) > 0;
                int64_t const uk_end = int64_t(uq_pos ? load(mw.used_k_masked + r) : 0) + n;
                bool const small = (span <= 32768 && end_blk_full - orig < 8192)
                    || (uq_pos && uk_end <= 32768 && ((span * r + uk_end - 1) >> 2) - orig < 8192);
                bool const can_ranked = !small && (
                    (span <= 131072 && end_blk_full - orig < 32768)
                    || (uq_pos && uk_end <= 131072 && ((span * r + uk_end - 1) >> 2) - orig < 32768));
                w.suffix_meta[64 + r] = small ? orig : can_ranked ? (orig | (1 << 30)) : -1;
                offset += groups;
            }
            int const cands = min(room_slots, offset);
            comp &= cands == offset;
            bool const sw_ok = p.num_pages % requests == 0
                && int64_t(p.num_pages) * p.page_size <= (1LL << 31) - 4
                && (w.mask_group_words == 4 || w.mask_group_words == 5
                    || (w.mask_group_words == 8 && span <= 8192));
            w.suffix_meta[80] = cands;
            w.suffix_meta[81] = comp ? 1 : 0;
            w.suffix_meta[82] = sw_ok ? 1 : 0;
            if (blockIdx.x == 0) {
                w.flags[71] = cands;
                w.flags[77] = w.flags[79] = 0;
            }
        }
        __syncthreads();
        candidates = w.suffix_meta[80];
        if (!candidates) { return; }
        if (!w.suffix_meta[82]) {
            for (int c = int(blockIdx.x) * Threads + threadIdx.x; c < candidates; c += int(gridDim.x) * Threads) {
                int2 range; int origin;
                suffix_range_and_origin(w, c, range, origin);
                w.cand_start[c] = range.x;
                w.cand_len[c] = range.y;
                w.routes[c] = 0;
            }
            grid.sync();
        }
    } else if (!fast_uniform) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            w.flags[71] = 0;
            w.flags[77] = 0;
            w.flags[79] = 0;
        }
        grid.sync();
        int const gps = max(1, 32 / group_rows);
        int const seg_span = gps * group_rows;
        int const n_segs = (p.total_q + seg_span - 1) / seg_span;
        int* seg_off = w.routes + (p.total_q - n_segs);
        int const scan_warp = threadIdx.x >> 5;
        int const scan_lane = threadIdx.x & 31;
        auto scan_segment = [&](int seg, bool write_out, int out_base) -> int {
            int const seg_b = seg * seg_span;
            int const seg_e = min(p.total_q, seg_b + seg_span);
            int const seg_len = seg_e - seg_b;
            int const row = seg_b + scan_lane;
            bool const active = (scan_lane < seg_len) && (load(w.fallback_q + row) > 0) && (load(w.selected + row) > 0);
            int const req = active ? ((requests <= 1) ? 0 : request_for_row(loc, requests, row, p.total_q)) : -1;
            uint32_t const active_mask = __ballot_sync(0xffffffffu, active);
            int const prev_req = __shfl_up_sync(0xffffffffu, req, 1);
            bool const cont = active && scan_lane > 0 && (req == prev_req)
                && (!w.descale_grp || descale_same_at(w.descale_grp, row));
            uint32_t const cont_mask = __ballot_sync(0xffffffffu, cont);
            int cnt = 0;
            if (scan_lane == 0) {
                for (int pos = 0; pos < seg_len; ) {
                    if (!((active_mask >> pos) & 1u)) { ++pos; continue; }
                    int stop = pos + 1;
                    while (stop < seg_len && ((cont_mask >> stop) & 1u)) { ++stop; }
                    if (stop - pos >= 2) {
                        for (int s_off = pos; s_off + 1 < stop; ) {
                            int length = min(group_rows, stop - s_off);
                            if (group_rows > 2 && stop - s_off == group_rows + 1) { --length; }
                            if (write_out && out_base + cnt < room_slots) {
                                w.cand_start[out_base + cnt] = seg_b + s_off;
                                w.cand_len[out_base + cnt] = length;
                                w.routes[out_base + cnt] = 0;
                            }
                            ++cnt;
                            s_off += length;
                        }
                    }
                    pos = stop;
                }
            }
            return cnt;
        };
        for (int seg = int(blockIdx.x) * Warps + scan_warp; seg < n_segs; seg += int(gridDim.x) * Warps) {
            int const c_seg = scan_segment(seg, false, 0);
            if (scan_lane == 0) { seg_off[seg] = c_seg; }
        }
        grid.sync();

        if (blockIdx.x == 0) {
            int const warp_id = threadIdx.x >> 5;
            int const lane_id = threadIdx.x & 31;
            int off_so_far = 0;
            int* sbuf = reinterpret_cast<int*>(w.u.u8.team_mem[0].kv);
            for (int base = 0; base < n_segs; base += Threads) {
                int const seg = base + threadIdx.x;
                int const val = seg < n_segs ? seg_off[seg] : 0;
                int inc = val;
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    int const up = __shfl_up_sync(0xffffffffu, inc, d);
                    if (lane_id >= d) { inc += up; }
                }
                if (lane_id == 31) { sbuf[warp_id] = inc; }
                __syncthreads();
                if (threadIdx.x < 32) {
                    int const wval = lane_id < Warps ? sbuf[lane_id] : 0;
                    int winc = wval;
                    #pragma unroll
                    for (int d = 1; d < 16; d <<= 1) {
                        int const up = __shfl_up_sync(0xffffffffu, winc, d);
                        if (lane_id >= d) { winc += up; }
                    }
                    if (lane_id < Warps) { sbuf[lane_id] = winc - wval; }
                    if (lane_id == Warps - 1) { sbuf[Warps] = winc; }
                }
                __syncthreads();
                if (seg < n_segs) {
                    seg_off[seg] = off_so_far + sbuf[warp_id] + (inc - val);
                }
                off_so_far += sbuf[Warps];
                __syncthreads();
            }
            if (threadIdx.x == 0) { w.flags[71] = off_so_far; }
        }
        grid.sync();

        candidates = min(load(w.flags + 71), room_slots);
        if (candidates <= 0) {
            if (blockIdx.x == 0 && threadIdx.x == 0) { w.flags[71] = 0; }
            return;
        }
        for (int seg = int(blockIdx.x) * Warps + scan_warp; seg < n_segs; seg += int(gridDim.x) * Warps) {
            int const base = seg_off[seg];
            if (base < room_slots) { scan_segment(seg, true, base); }
        }
        grid.sync();
    }

    auto run_candidates = [&](auto& u_layout, int first, int count) {
        using Layout = std::remove_reference_t<decltype(u_layout)>;
        constexpr int Teams = Layout::Teams;
        constexpr int TeamThreads = Layout::TeamThreads;
        int const team = threadIdx.x / TeamThreads;
        int const tid = threadIdx.x % TeamThreads;
        int const team_warp = tid >> 5;
        int const t_lane = tid & 31;
        int const wave_teams = int(gridDim.x) * Teams;
        bool const use_probe = (count > wave_teams) && (load(w.flags + 79) != 0);
        // Stripe full wide groups across the team. The per-group
        // limit and duplicate checks still run before publication.
        bool const early_abort = (!fast_uniform && !suffixes && max_group < 4) || (load(w.flags + 79) != 0);
        int const probe_n = use_probe ? min(count, int(gridDim.x)) : count;
        int const sample_stride = use_probe ? max(1, count / probe_n) : 1;
        int const gap = sample_stride - 1;
        int const interleaved = probe_n * gap;
        int const rem_total = count - probe_n;
        #pragma unroll 1
        for (int phase = 0; phase < (use_probe ? 2 : 1); ++phase) {
            if (phase == 1) {
                grid.sync();
                if (load(w.flags + 77) == 0) {
                    if (blockIdx.x == 0 && threadIdx.x == 0) { w.flags[71] = 0; }
                    return false;
                }
            }
            int const n_iter = (phase == 0) ? probe_n : rem_total;
            int const first_idx = Teams == 8 ? int(blockIdx.x) * Teams + team
                                             : team * int(gridDim.x) + int(blockIdx.x);
            #pragma unroll 1
            for (int idx = first_idx; idx < n_iter && team < Teams; idx += wave_teams) {
                int const c = (phase == 0)
                    ? (use_probe ? (idx * sample_stride) : idx)
                    : ((gap <= 0)
                        ? (probe_n + idx)
                        : ((idx < interleaved)
                            ? ((idx / gap) * sample_stride + 1 + (idx % gap))
                            : (probe_n * sample_stride + (idx - interleaved))));
                bool const ok = union_micro_candidate(w, u_layout, first + c, existing_groups, team, tid, team_warp, t_lane, early_abort);
                if (!ok && tid == 0 && (fast_uniform || w.suffix_meta[81])) { atomicExch(w.flags + 76, 1); }
                if (phase == 0 && use_probe && ok && tid == 0) {
                    atomicOr(w.flags + 77, 1);
                }
            }
        }
        return true;
    };
    // Small irregular groups benefit from eight parallel teams. Keep
    // the larger hash table for full windows and sparse suffixes.
    bool const use_4team = max_group > 4 || fast_uniform || suffixes;
    bool run_ok;
    int const wave = int(gridDim.x);
    int const split = four_team_end(candidates, wave);
    int64_t const capacity = int64_t(p.num_pages) * p.page_size;
    bool const single_gqa16 = requests == 1 && gqa == 16 && !existing_groups && candidates > 0;
    bool const single_short_gqa16 = (single_gqa16 && w.mask_group_words == 8 && capacity <= 8192)
        || (requests == 1 && gqa == 12 && !existing_groups && candidates > 0 && w.mask_group_words == 5 && capacity <= 32768);
    if (single_gqa16 && !__ppu_read_firstlane(load(w.flags + 79)) && w.mask_group_words == 4 && capacity <= 131072 && !w.suffix_meta[82]) {
        int const team = threadIdx.x / 128;
        int const tid = threadIdx.x % 128;
        bool const window = capacity <= 32768;
        bool const early_abort = load(w.flags + 79) != 0;
        for (int c = team * wave + int(blockIdx.x); c < candidates; c += 4 * wave) {
            int2 const range{load(w.cand_start + c), load(w.cand_len + c)};
            bool sorted;
            if (window) {
                sorted = union_micro_candidate<UnionPath::Window>(
                    w, w.u.u4, c, 0, team, tid, tid >> 5, tid & 31, false, range);
            } else {
                sorted = union_micro_candidate<UnionPath::Ranked>(
                    w, w.u.u4, c, 0, team, tid, tid >> 5, tid & 31, false, range);
            }
            if (sorted) {
                if (tid == 0) { w.routes[c] = load(w.micro_max + c); }
            } else {
                bool const ok = union_micro_candidate(w, w.u.u4, c, 0, team, tid, tid >> 5, tid & 31, early_abort);
                if (!ok && tid == 0 && fast_uniform) { atomicExch(w.flags + 76, 1); }
            }
        }
        run_ok = true;
    } else if (w.suffix_meta[82] || (single_short_gqa16 && !__ppu_read_firstlane(load(w.flags + 79)))) {
        int const team = threadIdx.x / 128;
        int const tid = threadIdx.x % 128;
        bool const sw_ok = w.suffix_meta[82] != 0;
        int64_t const span_req = int64_t(p.num_pages / requests) * p.page_size;
        for (int c = team * wave + int(blockIdx.x); c < candidates; c += 4 * wave) {
            int2 range;
            int origin_meta = 0;
            if (sw_ok) {
                suffix_range_and_origin(w, c, range, origin_meta);
            } else {
                range = make_int2(load(w.cand_start + c), load(w.cand_len + c));
            }
            bool const small = !sw_ok || (origin_meta >= 0 && !(origin_meta & (1 << 30)));
            bool const ranked_ok = !small && origin_meta >= 0;
            int const origin = origin_meta >= 0 ? (origin_meta & ((1 << 30) - 1)) : 0;
            bool const use_short = small && span_req <= 8192 && (origin == 0 || (span_req & 3) == 0 || span_req <= 8188);
            bool const sorted = use_short ?
                union_micro_candidate<UnionPath::Short>(
                    w, w.u.u4, c, origin, team, tid, tid >> 5, tid & 31, false, range)
                : small ? union_micro_candidate<UnionPath::Window>(
                    w, w.u.u4, c, origin, team, tid, tid >> 5, tid & 31, false, range)
                : ranked_ok && union_micro_candidate<UnionPath::Ranked>(
                    w, w.u.u4, c, origin, team, tid, tid >> 5, tid & 31, false, range);
            if (sorted) {
                if (tid == 0) { w.routes[c] = load(w.micro_max + c); }
            } else if (!sw_ok || (!small && !ranked_ok)) {
                if (sw_ok) {
                    if (tid == 0) { w.cand_start[c] = range.x; w.cand_len[c] = range.y; w.routes[c] = 0; }
                    flash::named_barrier_sync(128, team);
                }
                bool const early_abort = !sw_ok && load(w.flags + 79) != 0;
                bool const ok = union_micro_candidate(w, w.u.u4, c, 0, team, tid, tid >> 5, tid & 31, early_abort);
                if (ok && sw_ok && tid == 0) {
                    w.micro_start[c] = range.x;
                    w.micro_len[c] = range.y;
                    w.micro_lead[c] = -1 - 2 * c;
                    w.micro_max[c] = load(w.routes + c);
                } else if (!ok && tid == 0) {
                    w.routes[c] = 0;
                    if (sw_ok || fast_uniform) { atomicExch(w.flags + 76, 1); }
                }
            } else if (tid == 0) {
                w.routes[c] = 0;
                atomicExch(w.flags + 76, 1);
            }
        }
        run_ok = true;
    } else if (max_group == 5 && fast_uniform && p.h == 12 && p.h_k == 1
        && split < candidates && !load(w.flags + 79)) {
        // The layouts alias shared storage, so drain all teams at the switch.
        if (!run_candidates(w.u.u4, 0, split)) { return; }
        __syncthreads();
        run_ok = run_candidates(w.u.u5, split, candidates - split);
    } else {
        run_ok = use_4team ? run_candidates(w.u.u4, 0, candidates) : run_candidates(w.u.u8, 0, candidates);
    }
    if (!run_ok) { return; }
    int const lane = threadIdx.x & 31;
    grid.sync();
    // Uniform groups or masked prefixes plus complete suffixes cover
    // every row. Any rejected group still requires compaction and fallback.
    if (((fast_uniform && candidates * group_rows >= p.total_q) || w.suffix_meta[81])
        && !load(w.flags + 76)) {
        if (!w.suffix_meta[82]) for (int c = int(blockIdx.x) * Threads + threadIdx.x; c < candidates; c += int(gridDim.x) * Threads) {
            w.micro_start[c] = load(w.cand_start + c);
            w.micro_len[c] = load(w.cand_len + c);
            w.micro_lead[c] = -1 - 2 * c;
            w.micro_max[c] = load(w.routes + c);
        }
        for (int r = int(blockIdx.x) * Threads + threadIdx.x; r < p.total_q; r += int(gridDim.x) * Threads) { w.fallback[r] = w.fallback_q[r] = 0; }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            w.flags[71] = 0;
            w.flags[70] = candidates;
            w.flags[77] = 1;
            w.flags[1] = 0;
        }
        return;
    }

    if (w.suffix_meta[82]) {
        for (int c = int(blockIdx.x) * Threads + threadIdx.x; c < candidates; c += int(gridDim.x) * Threads) {
            int2 range; int origin;
            suffix_range_and_origin(w, c, range, origin);
            w.cand_start[c] = range.x;
            w.cand_len[c] = range.y;
        }
        grid.sync();
    }
    int const warp = threadIdx.x >> 5;
    for (int c = int(blockIdx.x) * Warps + warp; c < candidates; c += int(gridDim.x) * Warps) {
        if (load(w.routes + c) <= 0) { continue; }
        int const start = load(w.cand_start + c), len = load(w.cand_len + c);
        for (int r = lane; r < len; r += 32) { w.fallback[start + r] = w.fallback_q[start + r] = 0; }
    }
    if (blockIdx.x == 0) {
        int accepted_so_far = 0;
        int* sbuf = reinterpret_cast<int*>(w.u.u8.team_mem[0].kv);
        for (int base = 0; base < candidates; base += Threads) {
            int const c = base + threadIdx.x;
            int const u_tot = c < candidates ? load(w.routes + c) : 0;
            int const acc = u_tot > 0 ? 1 : 0;
            int inc = acc;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                int const up = __shfl_up_sync(0xffffffffu, inc, d);
                if (lane >= d) { inc += up; }
            }
            if (lane == 31) { sbuf[warp] = inc; }
            __syncthreads();
            if (threadIdx.x < 32) {
                int const wval = lane < Warps ? sbuf[lane] : 0;
                int winc = wval;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    int const up = __shfl_up_sync(0xffffffffu, winc, d);
                    if (lane >= d) { winc += up; }
                }
                if (lane < Warps) { sbuf[lane] = winc - wval; }
                if (lane == Warps - 1) { sbuf[Warps] = winc; }
            }
            __syncthreads();
            if (c < candidates && acc) {
                int const out = existing_groups + accepted_so_far + sbuf[warp] + (inc - acc);
                w.micro_start[out] = load(w.cand_start + c);
                w.micro_len[out] = load(w.cand_len + c);
                w.micro_lead[out] = -1 - 2 * (existing_groups + c);
                w.micro_max[out] = u_tot;
            }
            accepted_so_far += sbuf[Warps];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            w.flags[71] = 0;
            if (accepted_so_far > 0) {
                w.flags[70] = existing_groups + accepted_so_far;
                w.flags[77] = 1;
                w.flags[1] = 0;
            }
        }
    }
    grid.sync();

    if (load(w.flags + 77) > 0) {
        int native = 0;
        for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
            native += (load(w.fallback_q + row) > 0);
        }
        #pragma unroll
        for (int offset = 16; offset; offset >>= 1) { native += __shfl_down_sync(0xffffffffu, native, offset); }
        if (lane == 0 && native) { atomicAdd(w.flags + 1, native); }
    }
}

__device__ __forceinline__ void prepare_fallback(unsigned address, bool ran_detect_sets, bool force_fallback = false) {
    auto& w = *reinterpret_cast<MaskedPreparation*>(__cvta_shared_to_generic(address));
    auto const& p = w.params;
    auto const* loc = w.loc;
    int const requests = w.requests;
    auto grid = cooperative_groups::this_grid();
    bool const possible_mask = load(w.flags) && p.contiguous && p.total_q >= 2;
    if (w.max_mask_words && possible_mask && !load(w.flags + 14)) {
        bool const reuse_early = !ran_detect_sets && load(w.flags + 16) && load(w.flags + 15);
        // The multi-request probe returns directly from init_validate
        // with the anchor counters still zero and the request boundaries known.
        if (!reuse_early && !(requests > 1 && load(w.flags + 75) == 1)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                w.flags[13] = 0;
                w.flags[11] = 0;
                w.flags[12] = 0;
            }
            grid.sync();
            if (!loc) {
                discover_masked_segments(address);
                grid.sync();
                compact_masked_segments(address);
                grid.sync();
            }
        }
        if (!load(w.flags + 14)) {
            if (!reuse_early) {
                bool const pre_init = w.loc != nullptr && requests > 1 && load(w.flags + 75) == 1;
                masked_anchors_and_guard(address, false, pre_init, true);
                guard_masked(address);
                grid.sync();
            }
            if (load(w.flags + 11) && load(w.flags + 13)) {
                verify_masked(address);
                grid.sync();
                trim_masked(address);
                grid.sync();
                masked_tiles(address);
                grid.sync();
            }
        }
    } else if (w.max_mask_words && blockIdx.x == 0 && threadIdx.x == 0) {
        MaskedWorkspace mw(p.total_q, requests, w.chunk_keys);
        mw.used_q_masked[0] = 0;
        w.flags[9] = w.flags[10] = 0;
    }
    if (!force_fallback && !load(w.flags + 1)) { return; }
    bool const valid_micro = load(w.flags) && p.h / p.h_k <= (p.is_e4m3 ? 16 : PrefixRows / 2) && p.contiguous;
    auto prepare_prefix_groups = [&] {
        if (blockIdx.x == 0 && threadIdx.x == 0) { w.flags[21] = 0; }
        if (valid_micro) {
            discover_micro(p, loc, requests, w);
            if (int* slot_map = micro_slot_map_ptr(w, p.total_q)) {
                for (int i = int(blockIdx.x) * Threads + threadIdx.x; i < p.total_q; i += int(gridDim.x) * Threads) {
                    slot_map[i] = -1;
                }
            }
        }
        grid.sync();
        if (load(w.flags + 71) || load(w.flags + 3) || load(w.flags + 4) || load(w.flags + 8)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) { w.flags[1] = 0; }
            if (valid_micro) {
                detect_micro(p, w);
                int const singles = load(w.flags + 19);
                int const candidates = load(w.flags + 71);
                if (singles > 0 && singles <= 16 && candidates * 2 + singles <= p.total_q / 2) {
                    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
                    int64_t const cap = int64_t(p.num_pages) * p.page_size;
                    for (int si = int(blockIdx.x) * Warps + warp; si < singles; si += int(gridDim.x) * Warps) {
                        int const row = load(w.flags + 22 + si);
                        int const count = load(w.selected + row);
                        auto const* tokens = p.page_table + int64_t(row) * p.page_table_batch_stride;
                        bool invalid = count <= 0;
                        for (int base = 0; base < count && !invalid; base += 128) {
                            int const i = base + lane;
                            int const a0 = i < count ? __ldg(tokens + i) : 0;
                            int const a1 = i + 32 < count ? __ldg(tokens + i + 32) : 0;
                            int const a2 = i + 64 < count ? __ldg(tokens + i + 64) : 0;
                            int const a3 = i + 96 < count ? __ldg(tokens + i + 96) : 0;
                            invalid = __any_sync(0xffffffffu,
                                (i < count && (a0 < 0 || int64_t(a0) >= cap))
                                || (i + 32 < count && (a1 < 0 || int64_t(a1) >= cap))
                                || (i + 64 < count && (a2 < 0 || int64_t(a2) >= cap))
                                || (i + 96 < count && (a3 < 0 || int64_t(a3) >= cap)));
                        }
                        if (!invalid && lane == 0) {
                            int const micro = atomicAdd(w.flags + 70, 1);
                            atomicAdd(w.flags + 17, 1);
                            w.micro_start[micro] = row; w.micro_len[micro] = 1;
                            w.micro_lead[micro] = row; w.micro_max[micro] = count;
                            if (int* smap = micro_slot_map_ptr(w, p.total_q)) {
                                smap[row] = micro;
                            }
                            w.fallback[row] = 0;
                        }
                    }
                }
            }
            grid.sync();
            int const groups = load(w.flags + 70);
            int const micro_rows = load(w.flags + 17);
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                w.flags[71] = 0;
            }
            if (!(valid_micro && load(w.flags + 18) + micro_rows == p.total_q)) {
                int native = 0;
                bool any_zero_sel = false;
                for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
                    int const sel_c = load(w.selected + row);
                    bool const needs_output = load(w.fallback + row) > 0 || sel_c == 0;
                    any_zero_sel |= (sel_c <= 0);
                    w.fallback_q[row] = needs_output;
                    native += needs_output;
                }
                if (__any_sync(0xffffffffu, any_zero_sel) && (threadIdx.x & 31) == 0) { atomicExch(w.flags + 21, 1); }
                for (int offset = 16; offset; offset /= 2) { native += __shfl_down_sync(0xffffffffu, native, offset); }
                if (threadIdx.x % 32 == 0 && native) { atomicAdd(w.flags + 1, native); }
                grid.sync();
                int const native_rows = load(w.flags + 1);
                if (!p.is_e4m3 && valid_micro && groups > 0 && native_rows > 0 && groups + native_rows <= p.total_q / 2) {
                    detect_micro_remainders(p, w);
                    grid.sync();
                    if (blockIdx.x == 0 && threadIdx.x == 0) { w.flags[1] = load(w.flags + 71); }
                }
            }
        }
        if (valid_micro && load(w.flags + 70) > 0) {
            sort_micro_order_and_bitmap(address);
        }
        grid.sync();
    };
    if (!load(w.flags + 75)) { prepare_prefix_groups(); }
    if (valid_micro) {
        build_union_micro(address);
        grid.sync();
    }
    // Native schedulers reuse flags 6..69 (fallback: 6..37, private: 38..69).
    if (blockIdx.x == 0 && threadIdx.x >= 18 && threadIdx.x <= 37) {
        w.flags[threadIdx.x] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        w.flags[6] = 0;
        w.flags[14] = 0;
        w.flags[17] = 0;
        w.flags[38] = 0;
        w.flags[74] = w.flags[75] = w.flags[76] = w.flags[78] = w.flags[79] = 0;
        int const has_m = load(w.flags + 8);
        bool const dense_only = has_m && load(w.flags + 10) == 0;
        w.flags[72] = dense_only ? 1 : 0;
        w.flags[73] = (has_m && !dense_only) ? 1 : 0;
        w.flags[71] = has_m;
    }
#if !(defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100)
    if (!p.is_e4m3 && load(w.flags + 4)) {
        int64_t const work = int64_t(load(w.flags + 2)) * p.h_k * (w.width / 32);
        for (int64_t idx = blockIdx.x; idx < work; idx += gridDim.x) {
            int const tile = idx % (w.width / 32);
            int const head = (idx / (w.width / 32)) % p.h_k;
            int const run = idx / (int64_t(w.width / 32) * p.h_k);
            gather(p, w, w.width, run, head, tile);
        }
    }
#endif
}

__device__ __forceinline__ void init_masked(Flash_fwd_params const& p, int const* loc, int requests,
    Workspace const& w, int width, int slots, MaskedPreparation& m) {
    if (threadIdx.x != 0) { return; }
    m.params.total_q = p.total_q; m.params.num_pages = p.num_pages;
    m.params.page_size = p.page_size; m.params.h = p.h; m.params.h_k = p.h_k;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    m.params.num_sm = p.num_sm;
#endif
    m.params.page_table_batch_stride = p.page_table_batch_stride; m.params.page_table = p.page_table;
    m.params.contiguous = p.k_batch_stride == int64_t(p.page_size) * p.k_row_stride
        && p.v_batch_stride == int64_t(p.page_size) * p.v_row_stride;
    m.params.is_e4m3 = p.is_e4m3;
    m.params.k_batch_stride = p.k_batch_stride; m.params.k_row_stride = p.k_row_stride;
    m.params.k_head_stride = p.k_head_stride; m.params.v_batch_stride = p.v_batch_stride;
    m.params.v_row_stride = p.v_row_stride; m.params.v_head_stride = p.v_head_stride;
    m.params.k_ptr = p.k_ptr; m.params.v_ptr = p.v_ptr;
    m.loc = loc; m.requests = requests; m.slots = slots;
    m.flags = w.flags; m.selected = w.selected; m.chunk_keys = w.chunk_keys;
    m.fallback = w.fallback; m.fallback_q = w.fallback_q;
    m.routes = w.routes; m.private_counts = w.private_counts;
    m.cu_q = w.cu_q; m.used_q = w.used_q; m.used_k = w.used_k; m.tiles = w.tiles;
    m.micro_start = w.micro_start; m.micro_len = w.micro_len;
    m.micro_lead = w.micro_lead; m.micro_max = w.micro_max;
    m.cand_start = w.cand_start; m.cand_len = w.cand_len;
    m.chunks = w.chunks; m.sources = w.sources; m.shared = w.shared;
    m.descale_grp = (p.is_e4m3 && load(w.flags + 80) == 2) ? w.descale_grp : nullptr;
    m.k = w.k; m.v = w.v; m.width = width;
    m.mask_stride = w.mask_stride; m.max_mask_words = w.max_mask_words;
    m.micro_mask = w.micro_mask; m.micro_pt_stride = w.micro_pt_stride;
    m.max_micro_slots = w.max_micro_slots; m.union_max_group = w.union_max_group;
    m.mask_group_words = w.mask_group_words; m.mask_row_u32 = w.mask_row_u32;
    m.avail_mask_bytes = w.avail_mask_bytes;
}

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
__device__ __forceinline__ void sm80_pack_priv2x2_all(MaskedPreparation& w) {
    auto const& p = w.params;
    int const micro_groups = load(w.flags + 70);
    if (p.is_e4m3 || p.h != 16 * p.h_k || w.mask_group_words != 4 || micro_groups <= 0 || !w.micro_mask) {
        return;
    }
    __syncthreads();
    auto& u = w.u.u4;
    constexpr int Teams = 4;
    constexpr int TeamThreads = 128;
    constexpr int WarpsPerTeam = TeamThreads / 32;
    int const team = threadIdx.x / TeamThreads;
    int const tid = threadIdx.x % TeamThreads;
    int const team_warp = tid >> 5;
    int const lane = tid & 31;
    int const wave = int(gridDim.x);
    #pragma unroll 1
    for (int g = team * wave + int(blockIdx.x); g < micro_groups; g += Teams * wave) {
        if (load(w.micro_len + g) != 4 || load(w.micro_lead + g) >= 0) { continue; }
        uint32_t* const dst_mask_base = w.micro_mask + int64_t(g) * w.mask_row_u32;
        uint32_t const meta = __ldg(dst_mask_base + w.mask_row_u32 - 1);
        if ((meta & 0xC0000000u) != 0u) { continue; }
        int const partial_nblocks = int(meta & 0xFFu);
        if (partial_nblocks < 2 || partial_nblocks >= 256) { continue; }
        int const total_quads = partial_nblocks * 8;
        if (tid < 8) { u.hist[team][tid] = (tid == 6) ? total_quads : 0; }
        flash::named_barrier_sync(TeamThreads, team);
        int4* const dt4 = reinterpret_cast<int4*>(reinterpret_cast<int*>(w.k) + int64_t(g) * w.micro_pt_stride);
        #pragma unroll 1
        for (int q = tid; q < total_quads; q += TeamThreads) {
            int const nb = q >> 3;
            int const sh = (q & 7) * 4;
            uint32_t const m0 = __ldg(dst_mask_base + 4 * nb + 0);
            uint32_t const m1 = __ldg(dst_mask_base + 4 * nb + 1);
            uint32_t const m2 = __ldg(dst_mask_base + 4 * nb + 2);
            uint32_t const m3 = __ldg(dst_mask_base + 4 * nb + 3);
            uint32_t const b0 = (m0 >> sh) & 15u;
            uint32_t const b1 = (m1 >> sh) & 15u;
            uint32_t const b2 = (m2 >> sh) & 15u;
            uint32_t const b3 = (m3 >> sh) & 15u;
            bool ok = (b0 == 0u || b0 == 15u) && (b1 == 0u || b1 == 15u)
                   && (b2 == 0u || b2 == 15u) && (b3 == 0u || b3 == 15u);
            uint32_t const mv = (b0 & 1u) | ((b1 & 1u) << 1) | ((b2 & 1u) << 2) | ((b3 & 1u) << 3);
            int4 const t4 = __ldg(dt4 + q);
            ok = ok && (mv != 0u) && ((t4.x & 3) == 0) && (uint32_t(t4.x) < (1u << 30))
                 && (t4.y == t4.x + 1) && (t4.z == t4.x + 2) && (t4.w == t4.x + 3);
            u.team_mem[team].kv[q] = ((uint32_t(t4.x) >> 2) << 4) | mv;
            if (!ok) { atomicMin(&u.hist[team][6], q); }
        }
        flash::named_barrier_sync(TeamThreads, team);
        int const movable = u.hist[team][6];
        if (movable < 16) { continue; }
        int ca = 0, cb = 0;
        #pragma unroll 1
        for (int q = tid; q < movable; q += TeamThreads) {
            uint32_t const mv = u.team_mem[team].kv[q] & 15u;
            ca += int((mv & 3u) != 0u && (mv & 12u) == 0u);
            cb += int((mv & 3u) == 0u && (mv & 12u) != 0u);
        }
        #pragma unroll
        for (int dd = 16; dd; dd >>= 1) {
            ca += __shfl_down_sync(0xffffffffu, ca, dd);
            cb += __shfl_down_sync(0xffffffffu, cb, dd);
        }
        if (lane == 0) {
            if (ca) { atomicAdd(&u.hist[team][0], ca); }
            if (cb) { atomicAdd(&u.hist[team][1], cb); }
        }
        flash::named_barrier_sync(TeamThreads, team);
        if (tid == 0) {
            int const na = u.hist[team][0] >> 3;
            int const nb = u.hist[team][1] >> 3;
            u.hist[team][3] = 0;
            u.hist[team][4] = na * 8;
            u.hist[team][5] = (na + nb) * 8;
            u.meta[team][28] = ((na | nb) && (na + nb) <= (movable >> 3)) ? ((na & 255) | ((nb & 255) << 8)) : 0;
        }
        flash::named_barrier_sync(TeamThreads, team);
        int const pk = u.meta[team][28];
        if (!pk) { continue; }
        int const lim_a = (pk & 255) * 8;
        int const lim_b = lim_a + ((pk >> 8) & 255) * 8;
        #pragma unroll 1
        for (int q = tid; q < movable; q += TeamThreads) {
            uint32_t const e = u.team_mem[team].kv[q];
            int32_t const v0 = int32_t(e >> 4) << 2;
            uint16_t const mv = uint16_t(e & 15u);
            int pos;
            if ((mv & 3u) != 0u && (mv & 12u) == 0u) {
                int const k = atomicAdd(&u.hist[team][3], 1);
                pos = (k < lim_a) ? k : atomicAdd(&u.hist[team][5], 1);
            } else if ((mv & 3u) == 0u && (mv & 12u) != 0u) {
                int const k = atomicAdd(&u.hist[team][4], 1);
                pos = (k < lim_b) ? k : atomicAdd(&u.hist[team][5], 1);
            } else {
                pos = atomicAdd(&u.hist[team][5], 1);
            }
            dt4[pos] = make_int4(v0, v0 + 1, v0 + 2, v0 + 3);
            u.partial_mask[team][pos] = mv;
        }
        flash::named_barrier_sync(TeamThreads, team);
        int const full_tiles = movable >> 3;
        int const rem_q = movable & 7;
        #pragma unroll 1
        for (int nb = team_warp * 4; nb < full_tiles; nb += WarpsPerTeam * 4) {
            uint32_t const m = (nb * 8 + lane < full_tiles * 8) ? uint32_t(u.partial_mask[team][nb * 8 + lane]) : 0u;
            uint32_t const a = __ballot_sync(0xffffffffu, m & 1u);
            uint32_t const b = __ballot_sync(0xffffffffu, m & 2u);
            uint32_t const c0 = __ballot_sync(0xffffffffu, m & 4u);
            uint32_t const d0 = __ballot_sync(0xffffffffu, m & 8u);
            uint32_t const bits = (lane & 2) ? ((lane & 1) ? d0 : c0) : ((lane & 1) ? b : a);
            uint32_t v = (bits >> (((lane >> 2) & 3) * 8)) & 0xffu;
            v = (v | (v << 12)) & 0x000F000Fu;
            v = (v | (v << 6)) & 0x03030303u;
            v = (v | (v << 3)) & 0x11111111u;
            if (lane < 16 && nb + (lane >> 2) < full_tiles) { dst_mask_base[4 * nb + lane] = v * 15u; }
        }
        if (rem_q > 0 && tid < 4) {
            uint32_t new_w = 0u;
            for (int q = 0; q < rem_q; ++q) {
                if ((u.partial_mask[team][full_tiles * 8 + q] >> tid) & 1u) {
                    new_w |= (15u << (q * 4));
                }
            }
            uint32_t const keep = ~0u << (rem_q * 4);
            uint32_t const old_w = dst_mask_base[4 * full_tiles + tid];
            dst_mask_base[4 * full_tiles + tid] = new_w | (old_w & keep);
        }
        if (tid == 0) {
            dst_mask_base[w.mask_row_u32 - 1] =
                0x40000000u | (uint32_t(pk) << 8) | uint32_t(partial_nblocks);
        }
        flash::named_barrier_sync(TeamThreads, team);
    }
}
#endif

template<int HashSize>
__global__ __launch_bounds__(Threads, 2) void qsa_union_prepare_sm89(Flash_fwd_params p, int const* loc,
    int requests, Workspace w, int chunks, int set_chunks, int width, int slots, int private_width, bool allow_partial) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
    constexpr bool sm80_no_runs = true;
#else
    constexpr bool sm80_no_runs = false;
#endif
    if constexpr (sm80_no_runs && HashSize != 4096) {
        return;
    } else {
    static_assert(sizeof(SharedStorage<HashSize>) <= 96 * 1024);
    __shared__ SharedStorage<HashSize> s;
    auto grid = cooperative_groups::this_grid();
    bool const can_early = w.max_mask_words && p.total_q >= 2
        && p.k_batch_stride == int64_t(p.page_size) * p.k_row_stride
        && p.v_batch_stride == int64_t(p.page_size) * p.v_row_stride;
    init_validate(p, loc, requests, w);
    grid.sync();
    if constexpr (!sm80_no_runs) {
    if (union_has_batch_descale(p)) {
        int const n_slots = min(int(gridDim.x), 512);
        int local_bits = threadIdx.x < n_slots ? load(w.descale_same + p.total_q + threadIdx.x) : 0;
        bool const need_grp = __syncthreads_or((local_bits & 2) != 0);
        if (need_grp) {
            if (blockIdx.x == 0) {
                int* s_warp_sums = reinterpret_cast<int*>(s.reduce.ranks);
                int& s_carry = s.carry;
                if (threadIdx.x == 0) {
                    s_carry = 0;
                    w.flags[80] = 2;
                    if (load(w.flags + 16) == 2) {
                        w.flags[16] = 0;
                        w.flags[11] = 0;
                        w.flags[13] = 0;
                    }
                }
                __syncthreads();
                int const lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
                for (int base = 0; base < p.total_q; base += Threads) {
                    int const row = base + threadIdx.x;
                    int val = row < p.total_q ? load(w.descale_same + row) : 0;
                    #pragma unroll
                    for (int d = 1; d < 32; d <<= 1) {
                        int const up = __shfl_up_sync(0xffffffffu, val, d);
                        if (lane >= d) { val += up; }
                    }
                    if (lane == 31) { s_warp_sums[warp] = val; }
                    __syncthreads();
                    if (warp == 0) {
                        int wv = lane < Warps ? s_warp_sums[lane] : 0;
                        #pragma unroll
                        for (int d = 1; d < Warps; d <<= 1) {
                            int const up = __shfl_up_sync(0xffffffffu, wv, d);
                            if (lane >= d) { wv += up; }
                        }
                        if (lane < Warps) { s_warp_sums[lane] = wv; }
                    }
                    __syncthreads();
                    int const warp_off = warp > 0 ? s_warp_sums[warp - 1] : 0;
                    if (row < p.total_q) { w.descale_grp[row] = s_carry + warp_off + val; }
                    __syncthreads();
                    if (threadIdx.x == Threads - 1) { s_carry += s_warp_sums[Warps - 1]; }
                    __syncthreads();
                }
            }
            grid.sync();
        }
    }
    }
    if (can_early && load(w.flags)) {
        init_masked(p, loc, requests, w, width, slots, s.masked);
        __syncthreads();
        if (prepare_early_masked(cute::cast_smem_ptr_to_uint(&s.masked))) { return; }
        if (load(w.flags + 75) == 2 && load(w.flags + 80) != 2 && try_full_union(cute::cast_smem_ptr_to_uint(&s.masked))) { return; }
    }
    if constexpr (sm80_no_runs) {
        if (!load(w.flags + 75)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                w.flags[1] = 1; w.tiles[0] = 0;
            }
            grid.sync();
        }
        if (!(can_early && load(w.flags))) {
            init_masked(p, loc, requests, w, width, slots, s.masked);
            __syncthreads();
        }
        prepare_fallback(cute::cast_smem_ptr_to_uint(&s.masked), false, true);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        sm80_pack_priv2x2_all(s.masked);
#endif
        return;
    } else {
    bool const need_probe = !p.is_e4m3 && can_early && load(w.flags) && loc && requests == 1 && p.total_q >= 64
        && load(w.selected) >= 2048 && !(load(w.flags + 15) && load(w.flags + 16)) && !load(w.flags + 75);
    if (need_probe) {
        int const mid = p.total_q >> 1;
        if (gridDim.x >= 2) {
            if (blockIdx.x == 0) {
                int const hs = block_pair_overlap_blocks(s.masked.params, w.selected, 0, 16, s.masked.dense[0]);
                if (threadIdx.x == 0 && hs < 400) { atomicAdd(w.flags + 78, 1); }
            } else if (blockIdx.x == 1) {
                int const hm = block_pair_overlap_blocks(s.masked.params, w.selected, mid, mid + 16, s.masked.dense[0]);
                if (threadIdx.x == 0 && hm < 400) { atomicAdd(w.flags + 78, 1); }
            }
        } else if (blockIdx.x == 0) {
            int const hs = block_pair_overlap_blocks(s.masked.params, w.selected, 0, 16, s.masked.dense[0]);
            int const hm = hs < 400 ? block_pair_overlap_blocks(s.masked.params, w.selected, mid, mid + 16, s.masked.dense[0]) : 400;
            if (threadIdx.x == 0 && hs < 400 && hm < 400) { w.flags[78] = 2; }
        }
        grid.sync();
    }
    bool const skip_val = p.is_e4m3 || (load(w.flags + 15) && load(w.flags + 16)) || (load(w.flags + 78) >= 2);
    PrefixParams const pp{p.total_q, p.seqlen_q, p.seqlen_k, p.num_pages, p.page_size,
                          p.page_table_batch_stride, p.page_table, p.cu_seqlens_q};
    PrefixWorkspace const pw{w.flags, w.fallback, w.routes, w.private_counts, w.chunks,
                             w.selected, w.chunk_keys, w.chunk_indices};
    if (!skip_val) {
        for (int group = blockIdx.x; group < chunks; group += gridDim.x) {
            validate_chunk<HashSize>(pp, loc, requests, pw, group, s);
            __syncthreads();
            if (p.total_q > 4096) {
                auto* d = w.chunks + group * Descriptor;
                bool const positional = load(d + 6) <= -64;
                if (positional) { detect_prefix<HashSize>(pp, loc, pw, set_chunks, allow_partial, group, s); }
                __syncthreads();
                if (group < set_chunks && !load(d + 2) && load(d + 6) >= 64) {
                    prepare_set<HashSize>(pp, pw, group, positional, s);
                }
                __syncthreads();
            }
        }
        grid.sync();
    }
    bool const force_fb = !load(w.flags + 2);
    if (force_fb) {
        if (!load(w.flags + 75)) {
            if (blockIdx.x == 0 && threadIdx.x == 0) {
                w.flags[1] = 1; w.tiles[0] = 0;
            }
            grid.sync();
        }
    } else {
        if (p.total_q <= 4096) {
            for (int idx = blockIdx.x; idx < chunks * 16; idx += gridDim.x) {
                detect_prefix<HashSize>(pp, loc, pw, set_chunks, allow_partial, idx / 16, s, idx % 16);
                __syncthreads();
            }
            grid.sync();
            for (int group = blockIdx.x; group < chunks; group += gridDim.x) {
                auto* d = w.chunks + group * Descriptor;
                bool const positional = load(d + 6) <= -64;
                if (positional) { detect_prefix<HashSize>(pp, loc, pw, set_chunks, allow_partial, group, s, -1, true); }
                __syncthreads();
                if (group < set_chunks && !load(d + 2) && load(d + 6) >= 64) {
                    prepare_set<HashSize>(pp, pw, group, positional, s);
                }
                __syncthreads();
            }
            grid.sync();
        }
        if (load(w.flags + 5)) {
            for (int idx = blockIdx.x; idx < set_chunks * SetSplits; idx += gridDim.x) {
                detect_sets<HashSize>(p, loc, w, width, private_width, idx / SetSplits, idx % SetSplits, s);
                __syncthreads();
            }
            grid.sync();
            for (int group = blockIdx.x; group < set_chunks; group += gridDim.x) {
                reduce_sets<HashSize>(w, width, allow_partial, group, s);
                __syncthreads();
            }
            grid.sync();
            for (int group = blockIdx.x; group < set_chunks; group += gridDim.x) {
                join_sets<HashSize>(p, w, width, group, s);
                __syncthreads();
            }
            grid.sync();
        }
        if (blockIdx.x == 0) {
            coalesce_finalize<HashSize>(w, p.total_q, width, p.h / p.h_k, chunks, slots, s);
            if (threadIdx.x == 0 && load(w.flags + 3)) { w.flags[1] = 1; }
        }
        grid.sync();
        if (allow_partial && load(w.flags + 3)) {
            for (int idx = blockIdx.x; idx < chunks * SetSplits; idx += gridDim.x) {
                prepare_private<HashSize>(p, w, width, private_width, idx / SetSplits, idx % SetSplits, s);
                __syncthreads();
            }
            grid.sync();
        }
    }
    if (force_fb || load(w.flags + 1)) {
        if (!(can_early && load(w.flags) && (p.is_e4m3 || load(w.flags + 75)))) {
            init_masked(p, loc, requests, w, width, slots, s.masked);
            __syncthreads();
        }
        prepare_fallback(cute::cast_smem_ptr_to_uint(&s.masked), !force_fb && (load(w.flags + 5) != 0), force_fb);
        return;
    }
    // Native schedulers reuse flags 6..69 (fallback: 6..37, private: 38..69).
    if (blockIdx.x == 0 && threadIdx.x >= 18 && threadIdx.x <= 37) {
        w.flags[threadIdx.x] = 0;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        w.flags[6] = 0;
        w.flags[14] = 0;
        w.flags[17] = 0;
        w.flags[38] = 0;
        w.flags[74] = w.flags[75] = w.flags[76] = w.flags[78] = 0;
        int const has_m = load(w.flags + 8);
        bool const dense_only = has_m && load(w.flags + 10) == 0;
        w.flags[72] = dense_only ? 1 : 0;
        w.flags[73] = (has_m && !dense_only) ? 1 : 0;
        w.flags[71] = has_m;
    }
    if (load(w.flags + 4)) {
        int64_t const work = int64_t(load(w.flags + 2)) * p.h_k * (width / 32);
        for (int64_t idx = blockIdx.x; idx < work; idx += gridDim.x) {
            int const tile = idx % (width / 32);
            int const head = (idx / (width / 32)) % p.h_k;
            int const run = idx / (int64_t(width / 32) * p.h_k);
            gather(p, w, width, run, head, tile);
        }
    }
    }
    }
}

template<int HashSize>
void launch_prepare(Flash_fwd_params const& p, int const* loc, int requests, Workspace w,
    flash::QsaUnionWorkspaceLayout const& l, hggcStream_t stream) {
    struct PrepLaunchCache { int device = -1, blocks = 0; };
    static thread_local PrepLaunchCache cache;
    int device;
    CHECK_CUDA(hggcGetDevice(&device));
    if (cache.device != device || cache.blocks <= 0) {
        int active = 0;
        hggcDeviceProp properties;
        CHECK_CUDA(hggcGetDeviceProperties(&properties, device));
        CHECK_CUDA(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, qsa_union_prepare_sm89<HashSize>, Threads, 0));
        CHECK_CUDA(active > 0 ? hggcSuccess : hggcErrorInvalidConfiguration);
        cache = {device, active * properties.multiProcessorCount};
    }
    int const blocks = cache.blocks;
    auto params = p;
    int chunks = l.num_chunks, sets = l.max_set_chunks, width = l.kv_width, slots = l.max_kv_slots, private_width = l.private_width;
    bool allow_partial = l.max_priv_rows > 0;
    void* args[] = {&params, &loc, &requests, &w, &chunks, &sets, &width, &slots, &private_width, &allow_partial};
    CHECK_CUDA(hggcLaunchCooperativeKernel(reinterpret_cast<void const*>(qsa_union_prepare_sm89<HashSize>),
        dim3(blocks), dim3(Threads), args, 0, stream));
}

void launch_micro(Flash_fwd_params& p, hggcStream_t stream);
void launch_sm80_masked(Flash_fwd_params& p, hggcStream_t stream);

struct MaskedDecoupledD256 : flash::QsaConfig {
    static constexpr bool SingleTile = true, Bitmask = true;
};
struct DenseCausalD256 : flash::QsaConfig {
    static constexpr bool SingleTile = true;
};
struct DenseCausalM64 : flash::QsaConfig {
    static constexpr int M = 64, N = 32, Warps = 4, Stages = 1, RowBytes = 64, PrefetchB = 2;
    static constexpr bool CacheKVInL1 = true, SingleTile = true;
    static constexpr bool QRegs = false, TsmQ = true, TsmKV = true;
    static constexpr bool AdaptiveVWait = true;
};
struct MaskedCausalM64 : flash::QsaConfig {
    static constexpr int M = 64, N = 32, Warps = 4, Stages = 1, RowBytes = 64, PrefetchB = 2;
    static constexpr bool CacheKVInL1 = true, SingleTile = true, Bitmask = true;
    static constexpr bool QRegs = false, TsmQ = true, TsmKV = true;
    static constexpr bool AdaptiveVWait = true;
};
inline void launch_masked(Flash_fwd_params& p, hggcStream_t stream) {
    if (p.arch == 80) {
        launch_sm80_masked(p, stream);
        return;
    }
    if (p.h_k > 0 && (p.h == 16 * p.h_k || p.h == 12 * p.h_k)) {
        run_flash_fwd<89, 256, 256, 1, cutlass::bfloat16_t, cutlass::bfloat16_t,
            true, false, false, true, false, false, 16, false, false,
            true, false, false, false, false, false, false, MaskedCausalM64, false>(p, stream);
        return;
    }
    run_flash_fwd<89, 256, 256, 1, cutlass::bfloat16_t, cutlass::bfloat16_t,
        true, false, false, true, false, false, 16, false, false,
        true, false, false, false, false, false, false, MaskedDecoupledD256, true>(p, stream);
}
inline void launch_dense_causal(Flash_fwd_params& p, hggcStream_t stream) {
    if (p.h_k > 0 && p.h <= 16 * p.h_k) {
        run_flash_fwd<89, 256, 256, 1, cutlass::bfloat16_t, cutlass::bfloat16_t,
            true, false, false, true, false, false, 16, false, false,
            true, false, false, false, false, false, false, DenseCausalM64, false>(p, stream);
        return;
    }
    run_flash_fwd<89, 256, 256, 1, cutlass::bfloat16_t, cutlass::bfloat16_t,
        true, false, false, true, false, false, 16, false, false,
        true, false, false, false, false, false, false, DenseCausalD256, true>(p, stream);
}
struct RunConfig : flash::QsaConfig {
    static constexpr bool SingleTile = true, CombinePrivate = true;
};
struct Fp8MaskedCausalM64 : flash::QsaConfig {
    static constexpr int M = 64, N = 64, Warps = 4, Stages = 2;
    static constexpr bool SingleTile = true, QRegs = true, Bitmask = true;
};
template<class Element>
inline void launch_runs(Flash_fwd_params& p, hggcStream_t stream) {
    run_flash_fwd<89, 256, 256, 1, Element, Element, false, false, false, true, false, false, 16, false, false,
        true, false, false, false, false, false, false, RunConfig, true>(p, stream);
}
inline void launch_masked_fp8(Flash_fwd_params& p, hggcStream_t stream) {
#ifdef FLASHATTENTION_QSA_FP8
    run_flash_fwd<89, 256, 256, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
        true, false, false, true, false, false, 16, false, false,
        true, false, false, false, false, false, false, Fp8MaskedCausalM64, false>(p, stream);
#else
    (void)p; (void)stream;
#endif
}
}

void run_qsa_union_pipeline(Flash_fwd_params const& p, int const* loc, int requests,
    void* buffer, flash::QsaUnionWorkspaceLayout const& l, hggcStream_t stream) {
    using namespace qsa_pipeline;
    int const max_segments = loc ? requests : std::min(p.total_q, 256);
    int const short_limit = 8192;
    int64_t const cap = int64_t(p.num_pages) * p.page_size;
    bool const short_multi = loc && requests > 1 && requests <= 16
        && p.num_pages % requests == 0 && int64_t(p.num_pages / requests) * p.page_size <= short_limit;
    bool const short_single = loc && requests == 1 && cap <= (p.h_k == 1 ? 6400 : 8192)
        && p.total_q >= (cap <= 6000 ? 2048 : (cap <= 6400 ? 4096 : 4608));
    bool const long_gqa16 = p.h_k > 0 && p.h == 16 * p.h_k && (p.arch == 80 || p.is_e4m3 || !(short_multi || short_single));
    Workspace w(buffer, l, p, max_segments, long_gqa16);
    if (p.arch == 80 || l.hash_size == 4096) { launch_prepare<4096>(p, loc, requests, w, l, stream); }
    else { launch_prepare<16384>(p, loc, requests, w, l, stream); }
    bool const has_batch_descale = union_has_batch_descale(p);
    auto p_eff = p;
    if (p_eff.is_e4m3 && !has_batch_descale) {
        p_eff.q_descale_batch_stride = 0;
        p_eff.k_descale_batch_stride = 0;
        p_eff.v_descale_batch_stride = 0;
    }
    auto fallback = p_eff;
    fallback.b = p.total_q; fallback.seqlen_q = 1; fallback.cu_seqlens_q = w.row_cu;
    fallback.num_splits_dynamic_ptr = nullptr; fallback.tile_count_semaphore = w.flags + 6;
    fallback.skip_scheduler_metadata_computation = true;
    fallback.seqused_q = w.fallback_q; fallback.seqused_k = w.fallback;
    fallback.qsa_any_fallback_ptr = w.flags + 1;
    if (p.is_e4m3) {
        fallback.is_varlen_q = true;
        if (has_batch_descale) { fallback.seqlens_rotary = w.row_req; }
    }
    run_mha_fwd(fallback, stream);
    if (!p.is_e4m3 && p.arch != 80 && l.max_priv_rows) {
        fallback.seqused_q = nullptr;
        fallback.o_ptr = w.priv; fallback.softmax_lse_ptr = w.priv_lse;
        fallback.page_table = w.private_table; fallback.page_table_batch_stride = l.private_width;
        fallback.seqlen_k = l.private_width; fallback.seqused_k = w.private_counts;
        fallback.qsa_any_fallback_ptr = w.flags + 3; fallback.tile_count_semaphore = w.flags + 38;
        run_mha_fwd(fallback, stream);
    }
    bool const contiguous_kv = p.k_batch_stride == int64_t(p.page_size) * p.k_row_stride
        && p.v_batch_stride == int64_t(p.page_size) * p.v_row_stride;
    if (contiguous_kv && p.h / p.h_k <= (p.is_e4m3 ? 16 : PrefixRows / 2)) {
        auto micro = p_eff;
        micro.b = p.total_q / 2; micro.seqlen_q = 1; micro.num_splits = 1;
        micro.seqlen_k = std::max(p.seqlen_k, w.micro_pt_stride);
        micro.cu_seqlens_q = w.micro_start; micro.seqused_q = w.micro_len; micro.seqused_k = w.micro_max;
        micro.kv_batch_idx = w.micro_lead; micro.b_k = p.total_q;
        micro.is_causal = false; micro.window_size_left = micro.window_size_right = -1;
        micro.num_splits_dynamic_ptr = w.flags + 70; micro.tile_count_semaphore = nullptr;
        micro.skip_scheduler_metadata_computation = true; micro.qsa_any_fallback_ptr = w.flags + 70;
        micro.rotary_cos_ptr = w.selected;
        micro.vnew_ptr = w.k;
        micro.vnew_row_stride = w.micro_pt_stride;
        micro.vnew_head_stride = 0;
        micro.knew_ptr = w.micro_mask;
        micro.knew_row_stride = w.mask_row_u32;
        micro.knew_head_stride = w.mask_group_words;
        if (has_batch_descale) { micro.seqlens_rotary = w.row_req; }
        launch_micro(micro, stream);
    }
    if (!p.is_e4m3 && p.arch != 80) {
        auto runs = p;
        runs.is_qsa = false; runs.is_causal = false; runs.window_size_left = runs.window_size_right = -1;
        runs.b = l.max_kv_slots; runs.seqlen_q = p.total_q; runs.seqlen_k = l.kv_width;
        runs.total_k = l.max_kv_slots * l.kv_width;
        runs.k_ptr = w.k; runs.v_ptr = w.v; runs.page_table = nullptr;
        runs.cu_seqlens_q = w.cu_q; runs.cu_seqlens_k = w.cu_k;
        runs.seqused_q = w.used_q; runs.seqused_k = w.used_k; runs.is_varlen_q = true;
        runs.k_row_stride = runs.v_row_stride = p.h_k * 256; runs.k_head_stride = runs.v_head_stride = 256;
        runs.k_batch_stride = runs.v_batch_stride = 0;
        runs.num_splits_dynamic_ptr = w.tiles; runs.tile_count_semaphore = w.flags + 74;
        runs.skip_scheduler_metadata_computation = true; runs.qsa_any_fallback_ptr = w.flags + 4;
        runs.qsa_combine_priv_ptr = w.priv; runs.qsa_combine_priv_lse_ptr = w.priv_lse;
        runs.qsa_combine_routes_ptr = w.routes; runs.qsa_any_private_ptr = w.flags + 3;
        launch_runs<cutlass::bfloat16_t>(runs, stream);
    }
    if (w.max_mask_words) {
        MaskedWorkspace mw(p.total_q, max_segments, w.chunk_keys);
        auto masked = p_eff;
        masked.is_qsa = false; masked.is_causal = true; masked.is_local = false; masked.page_table = nullptr;
        masked.b = max_segments; masked.seqlen_q = p.total_q; masked.seqlen_k = w.mask_stride * 64;
        masked.total_k = int64_t(p.num_pages) * p.page_size;
        masked.cu_seqlens_q = mw.cu_q_masked; masked.cu_seqlens_k = mw.cu_k_masked;
        masked.seqused_q = mw.used_q_masked; masked.seqused_k = mw.used_k_masked;
        masked.is_varlen_q = true; masked.num_splits = 1;
        masked.num_splits_dynamic_ptr = mw.tiles_masked; masked.tile_count_semaphore = w.flags + 75;
        masked.skip_scheduler_metadata_computation = true; masked.qsa_any_fallback_ptr = w.flags + 73;
        masked.rotary_cos_ptr = mw.mask_offsets;
        masked.knew_ptr = mw.mask_bits;
        masked.knew_row_stride = w.mask_stride; masked.knew_head_stride = 0;
        masked.window_size_left = -1; masked.window_size_right = 0;
        if (p.is_e4m3) {
            if (has_batch_descale) { masked.seqlens_rotary = w.row_req; }
            if (cap > 2048 && cap <= 4096 && p.total_q <= 2048 && p.h_k == 1) {
                // The bitmask kernel also handles dense rows (offset -1).
                masked.qsa_any_fallback_ptr = w.flags + 8;
                launch_masked_fp8(masked, stream);
                CHECK_CUDA_KERNEL_LAUNCH();
                return;
            }
            if (cap > 2048) {
                launch_masked_fp8(masked, stream);
            }
            auto dense_c = masked;
            dense_c.qsa_any_fallback_ptr = w.flags + 72;
            dense_c.tile_count_semaphore = w.flags + 76;
            dense_c.knew_ptr = nullptr;
            dense_c.rotary_cos_ptr = nullptr;
            launch_masked_fp8(dense_c, stream);
        } else if (p.arch == 80) {
            if (cap <= 2048) {
                masked.qsa_any_fallback_ptr = w.flags + 8;
                masked.knew_ptr = nullptr;
                masked.rotary_cos_ptr = nullptr;
                launch_masked(masked, stream);
            } else {
                launch_masked(masked, stream);
                auto dense_c = masked;
                dense_c.qsa_any_fallback_ptr = w.flags + 72;
                dense_c.tile_count_semaphore = w.flags + 76;
                dense_c.knew_ptr = nullptr;
                dense_c.rotary_cos_ptr = nullptr;
                launch_masked(dense_c, stream);
            }
        } else {
            if (int64_t(p.num_pages) * p.page_size > 2048) {
                launch_masked(masked, stream);
            }
            auto dense_c = masked;
            dense_c.qsa_any_fallback_ptr = w.flags + 72;
            dense_c.tile_count_semaphore = w.flags + 76;
            launch_dense_causal(dense_c, stream);
        }
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}
#else
void run_qsa_union_pipeline(Flash_fwd_params const&, int32_t const*, int,
    void*, flash::QsaUnionWorkspaceLayout const&, hggcStream_t) {}
#endif
