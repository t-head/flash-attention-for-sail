// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#include "flash_fwd_launch_template.h"
#include "qsa/union_launch.h"
#include <cooperative_groups.h>

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_PACKGQA) && !defined(FA3_HLLM_BUILD)
namespace qsa_pipeline {
constexpr int Threads = 512;
constexpr int Warps = Threads / 32;
constexpr int SetWarps = Warps;
constexpr int Chunk = flash::QsaUnionWorkspaceLayout::chunk_queries;
constexpr int SetSplits = flash::QsaUnionWorkspaceLayout::set_splits;
constexpr int SetRows = Chunk / SetSplits;
constexpr int Descriptor = 7;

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
    };
    int prefix, hits[2], shared_count, runs, carry;
};

struct Workspace {
    int *flags, *fallback, *routes, *private_counts, *chunks;
    int *cu_q, *cu_k, *used_q, *used_k, *sources, *tiles;
    int *row_cu, *selected, *shared, *set_bits, *chunk_keys, *chunk_indices, *private_table;
    void *k, *v, *priv;
    float* priv_lse;
    Workspace(void* buffer, flash::QsaUnionWorkspaceLayout const& l) {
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
        row_cu = p + l.row_cu_offset;
        selected = p + l.selected_offset;
        shared = p + l.shared_offset;
        set_bits = p + l.set_bits_offset;
        chunk_keys = p + l.chunk_keys_offset;
        chunk_indices = p + l.chunk_indices_offset;
        private_table = p + l.private_table_offset;
        k = b + l.kv_offset;
        v = b + l.kv_offset + l.kv_bytes;
        priv = b + l.private_offset;
        priv_lse = reinterpret_cast<float*>(b + l.private_lse_offset);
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

__device__ __forceinline__ int row_selected_count(Flash_fwd_params const& p, int row) {
    if (p.seqlen_q == 1) { return max(0, min(p.seqlen_k, __ldg(p.seqused_k + row))); }
    int const request = request_for_row(p.cu_seqlens_q, p.b, row, p.total_q);
    int const begin = __ldg(p.cu_seqlens_q + request), end = __ldg(p.cu_seqlens_q + request + 1);
    int64_t const count = __ldg(p.seqused_k + request);
    return int(max(int64_t(0), min(int64_t(p.seqlen_k), min(count, count - (end - begin) + row - begin + 1))));
}

__device__ __forceinline__ void init_validate(Flash_fwd_params p, int const* loc, int requests, Workspace w) {
    for (int row = int(blockIdx.x) * Threads + threadIdx.x; row < p.total_q; row += int(gridDim.x) * Threads) {
        w.fallback[row] = w.selected[row] = row_selected_count(p, row);
        w.routes[row] = w.private_counts[row] = 0;
        w.row_cu[row] = row;
    }
    if (blockIdx.x != 0) { return; }
    if (threadIdx.x == 0) { w.row_cu[p.total_q] = p.total_q; }
    if (threadIdx.x > 0 && threadIdx.x < 6) { w.flags[threadIdx.x] = 0; }
    bool invalid = location(loc, 0, p.total_q) != 0 || location(loc, requests, p.total_q) != p.total_q;
    for (int i = threadIdx.x; i < requests; i += Threads) {
        int const begin = location(loc, i, p.total_q), end = location(loc, i + 1, p.total_q);
        invalid |= begin < 0 || end < begin || end > p.total_q;
    }
    bool const any_invalid = __syncthreads_or(invalid);
    if (threadIdx.x == 0) { w.flags[0] = !any_invalid; }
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
    }
    __syncthreads();
    if (end - begin < 32 || count < 64) { return; }
    bool invalid = false;
    if (p.seqlen_q == 1) {
        for (int row = begin + thread; row <= end; row += Threads) { invalid |= __ldg(p.cu_seqlens_q + row) != row; }
    }
    bool const valid = build_hash<HashSize>(p, begin, count, s.hash.keys);
    if (__syncthreads_or(invalid) || !valid) { return; }
    int const minimum = max(64, (count * 7 + 9) / 10);
    bool mismatch = false;
    for (int row = begin + thread; row < end; row += Threads) {
        auto const* actual = p.page_table + int64_t(row) * p.page_table_batch_stride;
        auto const* expected = p.page_table + int64_t(begin) * p.page_table_batch_stride;
        mismatch |= load(w.selected + row) < minimum || __ldg(actual) != __ldg(expected)
            || __ldg(actual + minimum - 1) != __ldg(expected + minimum - 1);
    }
    bool const positional = !__syncthreads_or(mismatch);
    if (thread == 0) { d[2] = positional ? count : 0; d[6] = positional ? -count : count; }
}

template<int HashSize>
__device__ __forceinline__ void prepare_set(PrefixParams const& p, PrefixWorkspace w, int group,
    bool rebuild, SharedStorage<HashSize>& s) {
    int const thread = threadIdx.x, lane = thread % 32, warp = thread / 32;
    auto* d = w.chunks + group * Descriptor;
    int const begin = d[0], end = d[1], count = d[6];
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
    if (neg_count >= 0) { return; }
    int const count = -neg_count, begin = load(d), end = load(d + 1);
    auto* expected = s.expected;
    auto& prefix = s.prefix;
    for (int index = thread; index < count; index += Threads) {
        expected[index] = __ldg(p.page_table + int64_t(begin) * p.page_table_batch_stride + index);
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
    if (lane == 0) { atomicMin(&prefix, local_prefix); }
    __syncthreads();
    if (subtile >= 0) {
        if (thread == 0) { atomicMin(d + 2, prefix); }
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
    if (status & 1) { if (thread == 0) { d[6] = 0; } return; }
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
    if (threadIdx.x < 64) { w.flags[6 + threadIdx.x] = 0; }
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

__device__ __forceinline__ void gather(Flash_fwd_params const& p, Workspace w, int width,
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

template<int HashSize>
__global__ __launch_bounds__(Threads) void qsa_union_prepare_sm89(Flash_fwd_params p, int const* loc,
    int requests, Workspace w, int chunks, int set_chunks, int width, int slots, int private_width, bool allow_partial) {
    static_assert(sizeof(SharedStorage<HashSize>) <= 96 * 1024);
    __shared__ SharedStorage<HashSize> s;
    auto grid = cooperative_groups::this_grid();
    init_validate(p, loc, requests, w);
    grid.sync();
    PrefixParams const pp{p.total_q, p.seqlen_q, p.seqlen_k, p.num_pages, p.page_size,
                          p.page_table_batch_stride, p.page_table, p.cu_seqlens_q};
    PrefixWorkspace const pw{w.flags, w.fallback, w.routes, w.private_counts, w.chunks,
                             w.selected, w.chunk_keys, w.chunk_indices};
    bool const parallel_prefix = p.total_q <= 4096;
    for (int group = blockIdx.x; group < chunks; group += gridDim.x) {
        validate_chunk<HashSize>(pp, loc, requests, pw, group, s);
        __syncthreads();
        if (!parallel_prefix) {
            auto* d = w.chunks + group * Descriptor;
            bool const positional = load(d + 6) < 0;
            if (positional) { detect_prefix<HashSize>(pp, loc, pw, set_chunks, allow_partial, group, s); }
            __syncthreads();
            if (group < set_chunks && !load(d + 2) && load(d + 6) >= 64) {
                prepare_set<HashSize>(pp, pw, group, positional, s);
            }
            __syncthreads();
        }
    }
    grid.sync();
    if (parallel_prefix) {
        for (int idx = blockIdx.x; idx < chunks * 16; idx += gridDim.x) {
            detect_prefix<HashSize>(pp, loc, pw, set_chunks, allow_partial, idx / 16, s, idx % 16);
            __syncthreads();
        }
        grid.sync();
        for (int group = blockIdx.x; group < chunks; group += gridDim.x) {
            auto* d = w.chunks + group * Descriptor;
            bool const positional = load(d + 6) < 0;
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
    if (blockIdx.x == 0) { coalesce_finalize<HashSize>(w, p.total_q, width, p.h / p.h_k, chunks, slots, s); }
    grid.sync();
    if (allow_partial && load(w.flags + 3)) {
        for (int idx = blockIdx.x; idx < chunks * SetSplits; idx += gridDim.x) {
            prepare_private<HashSize>(p, w, width, private_width, idx / SetSplits, idx % SetSplits, s);
            __syncthreads();
        }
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

template<int HashSize>
void launch_prepare(Flash_fwd_params const& p, int const* loc, int requests, Workspace w,
    flash::QsaUnionWorkspaceLayout const& l, hggcStream_t stream) {
    int device, active;
    hggcDeviceProp properties;
    CHECK_CUDA(hggcGetDevice(&device));
    CHECK_CUDA(hggcGetDeviceProperties(&properties, device));
    CHECK_CUDA(hggcOccupancyMaxActiveBlocksPerMultiprocessor(&active, qsa_union_prepare_sm89<HashSize>, Threads, 0));
    CHECK_CUDA(active > 0 ? hggcSuccess : hggcErrorInvalidConfiguration);
    int const resident_blocks = active * properties.multiProcessorCount;
    int const blocks = p.total_q > 4096 ? resident_blocks
        : std::min(resident_blocks, std::max(properties.multiProcessorCount, l.num_chunks));
    auto params = p;
    int chunks = l.num_chunks, sets = l.max_set_chunks, width = l.kv_width, slots = l.max_kv_slots, private_width = l.private_width;
    bool allow_partial = l.max_priv_rows > 0;
    void* args[] = {&params, &loc, &requests, &w, &chunks, &sets, &width, &slots, &private_width, &allow_partial};
    CHECK_CUDA(hggcLaunchCooperativeKernel(reinterpret_cast<void const*>(qsa_union_prepare_sm89<HashSize>),
        dim3(blocks), dim3(Threads), args, 0, stream));
}

struct RunConfig : flash::QsaConfig {
    static constexpr bool SingleTile = true, CombinePrivate = true;
};
template<class Element>
void launch_runs(Flash_fwd_params& p, hggcStream_t stream) {
    run_flash_fwd<89, 256, 256, 1, Element, Element, false, false, false, true, false, false, 16, false, false,
        true, false, false, false, false, false, false, RunConfig, true>(p, stream);
}
}

void run_qsa_union_pipeline(Flash_fwd_params const& p, int const* loc, int requests,
    void* buffer, flash::QsaUnionWorkspaceLayout const& l, hggcStream_t stream) {
    using namespace qsa_pipeline;
    Workspace w(buffer, l);
    if (l.hash_size == 4096) { launch_prepare<4096>(p, loc, requests, w, l, stream); }
    else if (l.hash_size == 8192) { launch_prepare<8192>(p, loc, requests, w, l, stream); }
    else { launch_prepare<16384>(p, loc, requests, w, l, stream); }
    auto fallback = p;
    fallback.b = p.total_q; fallback.seqlen_q = 1; fallback.cu_seqlens_q = w.row_cu;
    fallback.num_splits_dynamic_ptr = nullptr; fallback.tile_count_semaphore = w.flags + 6;
    fallback.skip_scheduler_metadata_computation = true;
    fallback.seqused_k = w.fallback; fallback.qsa_any_fallback_ptr = w.flags + 1;
    run_mha_fwd(fallback, stream);
    if (l.max_priv_rows) {
        fallback.o_ptr = w.priv; fallback.softmax_lse_ptr = w.priv_lse;
        fallback.page_table = w.private_table; fallback.page_table_batch_stride = l.private_width;
        fallback.seqlen_k = l.private_width; fallback.seqused_k = w.private_counts;
        fallback.qsa_any_fallback_ptr = w.flags + 3; fallback.tile_count_semaphore = w.flags + 38;
        run_mha_fwd(fallback, stream);
    }
    auto runs = p;
    runs.is_qsa = false; runs.is_causal = false; runs.window_size_left = runs.window_size_right = -1;
    runs.b = l.max_kv_slots; runs.seqlen_q = p.total_q; runs.seqlen_k = l.kv_width;
    runs.total_k = l.max_kv_slots * l.kv_width;
    runs.k_ptr = w.k; runs.v_ptr = w.v; runs.page_table = nullptr;
    runs.cu_seqlens_q = w.cu_q; runs.cu_seqlens_k = w.cu_k;
    runs.seqused_q = w.used_q; runs.seqused_k = w.used_k; runs.is_varlen_q = true;
    runs.k_row_stride = runs.v_row_stride = p.h_k * 256; runs.k_head_stride = runs.v_head_stride = 256;
    runs.k_batch_stride = runs.v_batch_stride = 0;
    runs.num_splits_dynamic_ptr = w.tiles; runs.tile_count_semaphore = nullptr;
    runs.skip_scheduler_metadata_computation = true; runs.qsa_any_fallback_ptr = w.flags + 4;
    runs.qsa_combine_priv_ptr = w.priv; runs.qsa_combine_priv_lse_ptr = w.priv_lse;
    runs.qsa_combine_routes_ptr = w.routes; runs.qsa_any_private_ptr = w.flags + 3;
    launch_runs<cutlass::bfloat16_t>(runs, stream);
    CHECK_CUDA_KERNEL_LAUNCH();
}
#else
void run_qsa_union_pipeline(Flash_fwd_params const&, int32_t const*, int,
    void*, flash::QsaUnionWorkspaceLayout const&, hggcStream_t) {}
#endif
