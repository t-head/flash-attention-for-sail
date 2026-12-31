// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

namespace qsa {
namespace warp_detail {
// A 2048-slot union needs no inner-tile masks only if every row
// contains every slot. Tag the other case separately from the length.
constexpr int MaskedUnion = 8192;
// Prepared H6 unions use a private compact address list. Keep the plan
// layout and the capacity of every other dispatch unchanged.
constexpr int BlockUnionSlots = 6144;
static_assert(BlockUnionSlots <= MaskedUnion);
constexpr int MinUnionWidth = 2016;
// A joint H24 tile consumes the common part once, then one private
// tail per row. Keep the prefix/tail reduction for longer prefixes.
constexpr int JointTag = -32768;
constexpr int JointPrefix = 1536;
constexpr int JointTail = 2048 - JointPrefix;
static_assert(JointTag < -(UnionTag + MaskedUnion + UnionSegments * 32));

// Build one bitmap per query, shared between KV heads. Counting bits
// after insertion detects repeated or invalid slots. Fall back to keep
// repeated occurrences in the attention normalization.
template <int B, bool Wide, bool Small, bool Sweep, int NT = 256>
CUTLASS_DEVICE int pack_union(Flash_fwd_params const &p, int base, int rows, int *entries, unsigned *mask) {
    int const t = threadIdx.x & (NT - 1), w = t / 32, lane = t % 32, size = p.num_pages * 64;
    if (rows < 2)
        return 0;
    // A short table and a remapped table both use at most 128 pages.
    constexpr int Words = (Wide || Small) ? 2 * UnionSegments : UnionPages * 2;
    static_assert(B == 5 && (NT == 128 || NT == 256));
    // An unordered group cannot fit if even a subset of row zero
    // touches more segments than the plan can represent.
    if (!Sweep && p.num_pages > UnionSegments / 2 && p.total_q < 12288) {
        static_assert(UnionLargePages * 2 / 32 <= 256);
        mask[t] = 0;
        if constexpr (NT == 128)
            mask[t + 128] = 0;
        __syncthreads();
        auto table = p.page_table + base * p.page_table_batch_stride;
        static_assert(MinUnionWidth >= 256);
        // With four warps, each thread can discover two new segments.
        if constexpr (NT == 128) {
            int cnt = 0;
#pragma unroll
            for (int j = 0; j < 2; j++) {
                unsigned id = table[t + j * 128];
                if (id < unsigned(size)) {
                    unsigned bit = 1u << ((id >> 5) & 31);
                    cnt += !(atomicOr(mask + (id >> 10), bit) & bit);
                }
            }
            int segs = __syncthreads_count(cnt > 0) + __syncthreads_count(cnt > 1);
            if (segs > UnionSegments)
                return 0;
        } else {
            unsigned const id = table[t];
            bool fresh = false;
            if (id < unsigned(size)) {
                unsigned const bit = 1u << ((id >> 5) & 31);
                fresh = !(atomicOr(mask + (id >> 10), bit) & bit);
            }
            int segments = __syncthreads_count(fresh);
            if (segments > UnionSegments)
                return 0;
            // A second sample helps near the capacity limit. A rejection
            // requires strictly more segments than the plan can represent.
            if (segments >= UnionSegments * 3 / 4) {
                static_assert(MinUnionWidth >= 512);
                unsigned const slot = table[t + NT];
                bool add = false;
                if (slot < unsigned(size)) {
                    unsigned const bit = 1u << ((slot >> 5) & 31);
                    add = !(atomicOr(mask + (slot >> 10), bit) & bit);
                }
                segments += __syncthreads_count(add);
                if (segments > UnionSegments)
                    return 0;
            }
        }
    }
    for (int i = t; i < B * Words; i += NT)
        mask[i] = 0;
    __syncthreads();
    // The cache may contain 4096 physical pages. Rank all pages in the
    // group before packing. A page first selected by a later row counts.
    constexpr int PageWords = UnionLargePages / 32;
    static_assert(PageWords == 4 * 32 && UnionSegments * 2 <= Words);
    // Seed a read-only page bitmap with one slot per thread. All other
    // slots are inspected, but only omitted pages need an atomic update.
    static_assert(UnionSegments <= 256);
    __shared__ unsigned live_pages[PageWords];
    __shared__ int rank[PageWords], physical[UnionSegments];
    __shared__ uint8_t back[Wide && NT == 256 ? UnionLargePages : 1];
    auto reverse = NT == 256 ? back : reinterpret_cast<uint8_t *>(mask + B * Words);
    // Keep each slot live across the page scan to avoid rereading
    // the first 2048 columns from the page table.
    unsigned selected[B][2048 / NT];
#pragma unroll
    for (int r = 0; r < B; ++r) {
        auto ptr = p.page_table + (base + min(r, rows - 1)) * p.page_table_batch_stride;
#pragma unroll
        for (int j = 0; j < 2048 / NT; j++)
            selected[r][j] = ptr[t + j * NT];
    }
    if constexpr (Wide) {
        __shared__ unsigned sample_map[PageWords];
        if (t < PageWords)
            sample_map[t] = 0;
        for (int i = t; i < PageWords; i += NT)
            live_pages[i] = 0;
        __syncthreads();
        unsigned const first = selected[0][0];
        if (first < unsigned(size))
            atomicOr(sample_map + (first >> 11), 1u << ((first >> 6) & 31));
        __syncthreads();
#pragma unroll
        for (int r = 0; r < B; ++r) {
            if (r >= rows)
                break;
            auto const *table = p.page_table + (base + min(r, rows - 1)) * p.page_table_batch_stride;
            int const width = min(p.seqlen_k, p.seqused_k[base + r]);
#pragma unroll
            for (int i = 0; i < 2048; i += NT) {
                unsigned const j = selected[r][i / NT];
                if ((r != 0 || i != 0) && ((t + i < width) & (j < unsigned(size))) &&
                    !(sample_map[j >> 11] & (1u << ((j >> 6) & 31))))
                    atomicOr(live_pages + (j >> 11), 1u << ((j >> 6) & 31));
            }
            if (t + 2048 < width) {
                unsigned const j = table[t + 2048];
                if (j < unsigned(size))
                    atomicOr(live_pages + (j >> 11), 1u << ((j >> 6) & 31));
            }
        }
        __syncthreads();
        if (t < PageWords)
            live_pages[t] |= sample_map[t];
        __syncthreads();
        __shared__ int active;
        if (w == 0) {
            int sum = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                sum += __popc(live_pages[4 * lane + i]);
            int n = sum;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                int a = __shfl_up_sync(0xffffffff, n, d);
                if (lane >= d)
                    n += a;
            }
            int start = n - sum;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                rank[4 * lane + i] = start;
                start += __popc(live_pages[4 * lane + i]);
            }
            if (lane == 31)
                active = n;
        }
        __syncthreads();
        if (active > UnionSegments)
            return 0;
        if (t < PageWords) {
            unsigned bits = live_pages[t];
            int dest = rank[t];
            while (bits) {
                // Preserve ascending physical order. Reverse lookup replaces a
                // population count on every selected token.
                int const page = 32 * t + __ffs(bits) - 1;
                physical[dest] = page;
                reverse[page] = dest++;
                bits &= bits - 1;
            }
        }
    }
    if constexpr (Wide)
        __syncthreads();
    auto word_of = [&](unsigned j) {
        if constexpr (Wide) {
            unsigned const page = j >> 6;
            return int(reverse[page]) * 2 + int((j >> 5) & 1);
        } else
            return int(j >> 5);
    };
    int min_width = 2048;
    int expected = 0;
    int invalid = 0;
    if (t < rows * p.h_k) {
        int const row = base + t / p.h_k, hk = t % p.h_k;
        float const scale = qk_scale(p, row, hk);
        invalid =
            !(scale > 0.f && isfinite(scale)) || p.seqused_k[row] < MinUnionWidth || p.seqused_k[row] > p.seqlen_k;
    }
#pragma unroll
    for (int r = 0; r < B; ++r) {

        int const width = r < rows ? p.seqused_k[base + r] : 0;
        if (r < rows)
            min_width = min(min_width, width);
        expected += min(p.seqlen_k, max(0, width));
        auto const *table = p.page_table + (base + min(r, rows - 1)) * p.page_table_batch_stride;
#pragma unroll
        for (int i = 0; i < 2048; i += NT) {
            unsigned const j = selected[r][i / NT];
            if ((t + i < width) & (j < unsigned(size)))
                atomicOr(&mask[r * Words + word_of(j)], 1u << (j % 32));
        }
        if (t + 2048 < min(p.seqlen_k, width)) {
            unsigned const j = table[t + 2048];
            if (j < unsigned(size))
                atomicOr(&mask[r * Words + word_of(j)], 1u << (j % 32));
        }
    }
    if (__syncthreads_or(invalid))
        return 0;
    {
        // One record for each 32-slot segment. Count all distinct
        // (row,slot) pairs in parallel, including the short last group.
        static_assert(Words == ((Wide || Small) ? 256 : 512));
        constexpr int Groups = Words / NT;
        // The bottom ten bits hold at most 512 nonempty segments.
        // Higher bits count unique (query, slot) pairs.
        __shared__ int scanned[16];
        unsigned live[Groups] = {};
        int counts[Groups] = {};
#pragma unroll
        for (int j = 0; j < Groups; ++j) {
            int const i = t + j * NT;
            unsigned bits = 0;
            int count = 0;
#pragma unroll
            for (int r = 0; r < 5; ++r) {
                unsigned const row_mask = mask[r * Words + i];
                bits |= row_mask;
                count += __popc(row_mask);
            }
            live[j] = bits;
            int sum = count;
#pragma unroll
            for (int s = 16; s; s >>= 1)
                sum += __shfl_xor_sync(0xffffffff, sum, s);
            unsigned const active = __ballot_sync(0xffffffff, bits != 0);
            counts[j] = __popc(active & ((1u << lane) - 1));
            if (!lane)
                scanned[w + (NT / 32) * j] = __popc(active) + (sum << 10);
        }
        __syncthreads();
        int total = 0;
#pragma unroll
        for (int u = 0; u < Words / 32; u++) {
            int const x = scanned[u];
#pragma unroll
            for (int j = 0; j < Groups; j++)
                counts[j] += u < w + (NT / 32) * j ? (x & 1023) : 0;
            total += x;
        }
        int const blocks = total & 1023;
        if ((total >> 10) != expected || !blocks || blocks > UnionSegments)
            return 0;
        auto out = reinterpret_cast<unsigned *>(entries);
#pragma unroll
        for (int j = 0; j < Groups; ++j) {
            int const i = t + j * NT;
            if (!live[j])
                continue;
            int const pos = counts[j];
            // Keep one valid slot in the low bits for masked gather padding.
            int const actual = Wide ? 2 * physical[i >> 1] + (i & 1) : i;
            out[pos] = actual * 32 + __ffs(live[j]) - 1;
#pragma unroll
            for (int r = 0; r < 5; ++r)
                out[(r + 1) * UnionSegments + pos] = mask[r * Words + i];
        }
        return blocks * 32 + (blocks == 64 && min_width != 2048 ? MaskedUnion : 0);
    }
}

template <int B> CUTLASS_DEVICE int first_row(int group) {
    return group * B - (B == 5 ? (group / GroupsPerChunk) * ChunkPadding : 0);
}

CUTLASS_DEVICE bool positive_scale(Flash_fwd_params const &p, int row, int hk = 0) {
    float const s = qk_scale(p, row, hk);
    return s > 0.f && isfinite(s);
}

// Schedule the single-row CTAs once per replay. Save both row and length so
// the two KV heads use the same permutation without any host readback.
CUTLASS_DEVICE bool rank_rows(Flash_fwd_params const &p) {
    return (abs(row_length(p, 0) - row_length(p, 1)) > 128) |
           (abs(row_length(p, p.total_q - 1) - row_length(p, p.total_q - 2)) > 128);
}

// Fourteen pairs per SM fit on the 39-SM part with 18 KiB per CTA.
// Keep the existing compact-cache and multiple-wave schedules.
__host__ __device__ inline bool short_grid(Flash_fwd_params const &p) {
    return p.h == 6 && p.total_q >= 1024 && p.total_q <= 2 * 39 * 14 && !(p.total_q & 1) &&
           p.num_pages <= UnionLargePages && p.num_pages > UnionPages;
}
CUTLASS_DEVICE bool short_count(int n) { return n == 256 || n == 512; }
CUTLASS_DEVICE bool skip_union_probe(Flash_fwd_params const &p) {
    int const n = p.seqused_k[0];
    // A sampled match only selects the ordinary pair/row fallback. It
    // never authorizes sharing or predicts a length for any other row.
    bool const separate = (n >= 1024) &
                          ((n < MinUnionWidth) |
                           ((n == 2048) & (p.page_table[4] != p.page_table[4 * p.page_table_batch_stride]))) &
                          (p.page_table[0] != p.page_table[p.page_table_batch_stride]) &
                          (p.page_table[1] != p.page_table[p.page_table_batch_stride]);
    return (short_count(n) | separate) & (p.seqused_k[1] == n) & (p.seqused_k[p.total_q - 1] == n) &
           (p.seqused_k[p.total_q - 2] == n);
}
// Pair CTAs can derive the reverse order locally on uniform grids.
__host__ __device__ inline bool large_pair_grid(Flash_fwd_params const &p) {
    return p.h == 6 && p.total_q >= 3072 && p.total_q < 12288 && p.num_pages > 1024 && p.num_pages < 2048;
}
__host__ __device__ inline bool pair_grid(Flash_fwd_params const &p) {
    return large_pair_grid(p) || (p.h == 6 && p.total_q >= 1024 && p.total_q < 2048 && p.num_pages <= 1024);
}
template <int B, int NT = 256> CUTLASS_DEVICE void plan_rows(Flash_fwd_params const &p, int *order) {
    constexpr int Width = B == 10 ? 16 : 32;
    bool const sort = rank_rows(p);
    int const t = threadIdx.x;
    // A single warp leaves large gaps between the last rows of each wave
    // on irregular H6 grids. Rank a strided set of up to 256 rows per CTA.
    // Ties affect only CTA order. Each row retains its exact length and
    // the reduction order within it is unchanged.
    if (p.h == 6 && p.total_q >= 1024 && sort) {
        // Preserve the 256-row ranking granularity on four-warp CTAs.
        // Each lane can own two rows and scan two adjacent length bins.
        constexpr int Span = 256, Items = Span / NT;
        int const step = (p.total_q + Span - 1) / Span, first = blockIdx.x;
        if (first >= step)
            return;
        __shared__ int bins[Span], prefix[NT / 32];
#pragma unroll
        for (int h = 0; h < Items; h++)
            bins[t + NT * h] = 0;
        __syncthreads();
        int len[Items], bin[Items], rank[Items];
#pragma unroll
        for (int h = 0; h < Items; h++) {
            int src = first + (t + NT * h) * step;
            len[h] = src < p.total_q ? row_length(p, src) : -1;
            bin[h] = 255 - min(255, max(0, len[h]) >> 3);
            rank[h] = len[h] >= 0 ? atomicAdd(bins + bin[h], 1) : 0;
        }
        __syncthreads();
        int lane = t % 32, w = t / 32;
        int low = bins[Items * t], high = Items == 2 ? bins[Items * t + 1] : 0, sum = low + high;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            int x = __shfl_up_sync(0xffffffff, sum, d);
            if (lane >= d)
                sum += x;
        }
        if (lane == 31)
            prefix[w] = sum;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < NT / 32; i++)
            if (i < w)
                sum += prefix[i];
        bins[Items * t] = sum - low - high;
        if constexpr (Items == 2)
            bins[Items * t + 1] = sum - high;
        __syncthreads();
#pragma unroll
        for (int h = 0; h < Items; h++)
            if (len[h] >= 0)
                order[first + (bins[bin[h]] + rank[h]) * step] =
                    (len[h] << 16) | (first + (t + NT * h) * step);
        return;
    }
    if (B == 5 && !sort && pair_grid(p))
        return;
    if (!sort) {
        int const pos = int(blockIdx.x) * B + t;
        if (t < B && pos < p.total_q) {
            int const row = p.total_q - 1 - pos;
            order[pos] = (row_length(p, row) << 16) | row;
        }
        return;
    }
    int const step = (p.total_q + Width - 1) / Width;
    int const first = (int(blockIdx.x) * NT + t) / Width;
    int const col = t % Width;
    int const src = first + col * step;
    int const key = ranked_key<Width>(p, src, col);
    if (first < step && src < p.total_q) {
        int const row = first + (Width - 1 - key % Width) * step;
        order[src] = ((key / Width - 1) << 16) | row;
    }
}
// Grouped fallback walks adjacent rows directly, without a permutation.
__host__ __device__ inline bool group_fallback(Flash_fwd_params const &p) {
    // A compact cache fits in the segment budget even for disjoint page
    // lists. With more pages, keep individual fallback CTAs until the
    // grid can hide the imbalance from rejected groups.
    return p.total_q >= 12288 || (p.total_q >= 2048 && p.num_pages <= UnionSegments / 2) ||
           (p.h == 24 && p.num_pages < 32);
}
// Large H6 grids check several strided rows per fallback CTA.
// Confine a sweep to 512 consecutive queries. A large stride across the
// entire grid disperses an active CTA's gathers on long single requests.
constexpr int SweepRows = 4;
constexpr int SweepSpan = 128;
CUTLASS_DEVICE int sweep_row(int total, int seq, int i) {
    int const first = (seq / SweepSpan) * SweepSpan * SweepRows;
    return total - 1 - (first + seq % SweepSpan + i * SweepSpan);
}
__host__ __device__ inline bool split_fallback(Flash_fwd_params const &p) {
    return p.h == 6 && p.total_q >= 12288 && p.num_pages > UnionPages && p.num_pages <= UnionLargePages;
}
// Plan one group of adjacent queries without assuming request boundaries.
// Zero means single row. +/-width encodes nested prefixes / a sliding
// window. Adding UnionTag to the magnitude denotes a shared prefix with
// a private tail (+) or a materialized, unordered union (-). Check every
// reused slot, including page boundaries and the last partial group.
template <int B, bool Pack, bool Wide = false, bool Small = false, bool Sweep = false, int NT = 256>
CUTLASS_DEVICE void make_plan(Flash_fwd_params const &p, int *plan, int block, Byte *storage = nullptr) {
    if (!Sweep && !group_fallback(p))
        plan_rows<B, NT>(p, plan + gridDim.x);
    int const base = first_row<B>(block), last = min(p.total_q, first_row<B>(block + 1)) - 1;
    int const rows = last - base + 1;
    int const t = threadIdx.x;
    int const n = p.seqused_k[last], m = p.seqused_k[base];
    auto const *a = p.page_table + base * p.page_table_batch_stride;
    auto const *z = a + (rows - 1) * p.page_table_batch_stride;
    // A lone H6 row in a short, packed launch cannot amortize a full
    // union CTA. Let the four-warp row kernel handle it instead.
    if ((Pack && p.h == 6 && p.total_q < 1024 && rows == 1) || n < B || n > p.seqlen_k || m < n - 32 || m > n ||
        m <= 0) {
        if (!t)
            plan[block] = 0;
        return;
    }
    bool const slide = a[0] != z[0];
    if ((slide && (m != n || a[rows - 1] != z[0] || a[n - 1] != z[n - rows])) ||
        (Pack && !slide && n >= MinUnionWidth && a[1] != z[1])) {
        int length = 0;
        if constexpr (Pack) {
            if (m >= MinUnionWidth && n >= MinUnionWidth) {
                __shared__ unsigned
                    scratch[NT == 256 ? B * ((Wide || Small) ? UnionSegments : UnionPages) * 2 : 1];
                auto mask = NT == 256 ? scratch : reinterpret_cast<unsigned *>(storage);
                auto entries = plan + gridDim.x + p.total_q + int(block) * UnionWords;
                length = pack_union<B, Wide, Small, Sweep, NT>(p, base, rows, entries, mask);
            }
        }
        if (!t)
            plan[block] = length ? -UnionTag - length : 0;
        return;
    }
    // A mismatch in the first private tile bounds the rounded prefix.
    // Accept it only after checking every shared slot, length and scale.
    if constexpr (B == 5 && Pack && Wide && !Sweep) {
        // For 2051-wide selectors a mismatch within the next 32 slots
        // bounds the rounded prefix. Validate both KV heads before reuse.
        if (m == n && !slide &&
            ((p.h == 6 && p.total_q >= 1024 && p.total_q < 2048 && n == 2048 &&
              (a[JointPrefix] != z[JointPrefix])) ||
             (p.h == 24 && n == 2051 && a[JointPrefix + 31] != z[JointPrefix + 31]))) {
            bool bad = false;
            if (t < rows * p.h_k) {
                int u = base + t / p.h_k;
                int hk = t % p.h_k;
                float val = qk_scale(p, u, hk);
                bad = !(val > 0.f && isfinite(val)) || p.seqused_k[u] != n;
            }
#pragma unroll
            for (int k = 0; k < JointPrefix; k += NT) {
                int j = k + t;
                int x = z[j];
                bad |= unsigned(x) >= unsigned(p.num_pages * 64);
#pragma unroll
                for (int r = 0; r < 4; r++)
                    bad |= (x != a[j + min(r, rows - 1) * p.page_table_batch_stride]);
            }
            if (!__syncthreads_or(bad)) {
                if (t == 0)
                    plan[block] = UnionTag + JointPrefix;
                return;
            }
        }
    }
    int const slots = p.num_pages * 64;
    int bad = 0;
    if (t < rows * p.h_k) {
        int const row = base + t / p.h_k, hk = t % p.h_k;
        float const scale = qk_scale(p, row, hk);
        bad = !(scale > 0.f && isfinite(scale));
    }
    int cut = n;
    int no_join = 0;
    // Verify full sliding groups without clamping every address. The
    // wrapped lanes read valid padding within their row but do not vote.
    // The four newly exposed end positions are checked separately.
    if (NT == 128 && slide && n == 2048 && rows == 5) {
        if (t < 5)
            bad |= p.seqused_k[base + t] != 2048;
#pragma unroll 4
        for (int i = 0; i < 2048; i += 128) {
            int j = t + i;
            int x = a[j];
            bad |= unsigned(x) >= unsigned(slots);
#pragma unroll
            for (int r = 1; r < 5; r++) {
                auto ptr = a + r * p.page_table_batch_stride;
                int k = (j + 2048 - r) & 2047;
                int val = ptr[k];
                bad |= (j >= r) & (val != x);
            }
        }
        if (t < 4) {
            bad |= unsigned(z[2044 + t]) >= unsigned(slots);
#pragma unroll
            for (int r = 1; r < 5; r++)
                if (t < r)
                    bad |= a[r * p.page_table_batch_stride + 2048 - r + t] != z[2044 + t];
        }
        bool reject = __syncthreads_or(bad);
        if (t == 0)
            plan[block] = reject ? 0 : -2048;
        return;
    }
    if (slide) {
#pragma unroll
        for (int i = 0; i < 2048; i += NT) {
            int j = i + t;
            int ref = a[j];
            bad |= unsigned(ref) >= unsigned(slots) && j < n;
#pragma unroll
            for (int r = 1; r < B; ++r) {
                auto const *row = a + min(r, rows - 1) * p.page_table_batch_stride;
                bad |= r < rows && j < n && j >= r && row[max(0, j - r)] != ref;
            }
        }
#pragma unroll
        for (int r = 0; r < B; ++r) {
            if (r >= rows)
                break;
            bad |= p.seqused_k[base + r] != n;
            auto const *row = a + r * p.page_table_batch_stride;
            if (t < r) {
                int const x = row[n - r + t];
                bad |= (x != z[n - rows + 1 + t]) || (unsigned(x) >= unsigned(slots));
            }
            if (2048 + t < n)
                bad |= a[2048 + t] != row[2048 + t - r] || unsigned(a[2048 + t]) >= unsigned(slots);
        }
    } else if (Sweep && n <= 2048) {
        int len[B];
#pragma unroll
        for (int r = 0; r < B; r++) {
            len[r] = p.seqused_k[base + min(r, rows - 1)];
            bad |= (len[r] < n - 32) | (len[r] > n) | (len[r] <= 0);
        }
// Load the reference slot once for all five rows. Map padding to
// the last reference entry. Only live columns can shorten the prefix.
#pragma unroll
        for (int off = 0; off < 2048; off += NT) {
            int col = t + off;
            int k = min(col, n - 1);
            int x = z[k];
            bad |= (unsigned(x) >= unsigned(slots)) & (col < n);
            unsigned m = 0;
#pragma unroll
            for (int r = 0; r < B - 1; r++) {
                int y = a[min(r, rows - 1) * p.page_table_batch_stride + k];
                m |= (x != y) & (col < len[r]);
            }
            cut = m ? min(cut, col) : cut;
        }

    } else {
#pragma unroll
        for (int r = 0; r < B; ++r) {
            int const pos = min(r, rows - 1);
            int const len = p.seqused_k[base + pos];
            if constexpr (Wide)
                no_join |= len != 2048;
            bad |= len < n - 32 || len > n || len <= 0;
            auto const *row = a + pos * p.page_table_batch_stride;
#pragma unroll
            for (int i = 0; i < 2048; i += NT) {
                int j = i + t;
                if constexpr (Wide)
                    if (!Sweep && j >= JointPrefix && p.h == 24 && p.num_pages <= 1024)
                        no_join |= unsigned(row[j]) >= unsigned(slots);
                if (r == B - 1)
                    bad |= (j < n) & (unsigned(z[j]) >= unsigned(slots));
                else { // Read the padded row unconditionally. Only live positions can limit sharing.
                    bool const differs = (j < len) & (z[j] != row[j]);
                    cut = differs ? min(cut, j) : cut;
                }
            }
            if (t + 2048 < min(len, n)) {
                if (z[2048 + t] != row[2048 + t])
                    cut = min(cut, 2048 + t);
                bad |= unsigned(z[2048 + t]) >= unsigned(slots);
            }
        }
    }
    // Count the distinct pages in a sample of one private tail.
    // Dense tails favor the existing prefix plus per-row reduction.
    __shared__ unsigned sample[UnionLargePages / 32];
    if constexpr (Wide)
        if (t < UnionLargePages / 32)
            sample[t] = 0;
    bool const reject = __syncthreads_or(bad);
    // Sample only validated addresses. This decision changes the
    // reduction order, never which rows or addresses participate.
    // Joint tiles retain full physical addresses on caches with wide slot IDs.
    bool joined = NT == 256 && !Sweep && Wide && p.num_pages <= 1024 && p.h == 24 && n == 2048 && !slide &&
                  !__syncthreads_or(no_join);
    if constexpr (Wide && NT == 256) {
        if (joined) {
            unsigned const page = unsigned(z[2048 - 256 + t]) >> 6;
            unsigned const bit = 1u << (page & 31);
            auto old = atomicOr(&sample[page >> 5], bit);
            joined = __syncthreads_count((old & bit) == 0) >= 160;
        }
    }
    if (!slide) {
        __shared__ int cuts[8];
#pragma unroll
        for (int s = 16; s; s >>= 1)
            cut = min(cut, __shfl_xor_sync(0xffffffff, cut, s));
        if (t % 32 == 0)
            cuts[t / 32] = cut;
        __syncthreads();
        if (!t) {
#pragma unroll
            for (int j = 1; j < NT / 32; ++j)
                cut = min(cut, cuts[j]);
        }
    }
    if (!t) {
        int const common = min(cut, n - 32) / 32 * 32;
        int const code = cut == n ? n : common * 2 >= n ? UnionTag + common : 0;
        plan[block] = reject  ? 0
                      : slide ? -n
                              : (joined && cut >= JointPrefix && cut < JointPrefix + 64 ? JointTag : code);
    }
}

CUTLASS_DEVICE float union_lse(float sum, float m, float scale) {
    return sum > 0 ? __fmaf_rn(log2f(sum / 256.f), float(M_LN2), m * scale) : -INFINITY;
}

// The two sibling grids sample the same adjacent counts on every replay.
// Uniform lists (including sliding windows) retain the general union planner.
// The sample only selects a schedule. Each group still validates every slot.
CUTLASS_DEVICE bool causal_tails(Flash_fwd_params const &p) {
    int const last = p.total_q - 1;
    return (p.seqused_k[last] >= 2048 && p.seqused_k[last] != p.seqused_k[last - 1]) ||
           (p.seqused_k[0] >= 2048 && p.seqused_k[0] != p.seqused_k[1]) ||
           (p.seqused_k[last / 2] >= 2048 && p.seqused_k[last / 2] != p.seqused_k[last / 2 + 1]);
}

// The unpacked H6 plan has a dedicated code for a flat prefix. Use
// it per ten-row group when the five-row block union is available.
CUTLASS_DEVICE bool local_prefix_plan(Flash_fwd_params const &p) {
    return p.h == 6 && p.num_pages > UnionLargePages && p.total_q >= 3072 &&
           !group_fallback(p);
}

// A causal selector can be a permutation even when the sets overlap.
// Sample positions in a full group. The chosen kernel checks every ID.
CUTLASS_DEVICE bool ordered_group(Flash_fwd_params const &p) {
    int const base = 10 * blockIdx.x;
    if (base + 9 >= p.total_q) return true;
    if (p.seqused_k[base] < 2048 || p.seqused_k[base + 9] < 2048) return true;
    auto a = p.page_table + base * p.page_table_batch_stride;
    auto b = a + 9 * p.page_table_batch_stride;
    return a[0] == b[0] && a[640] == b[640] && a[1280] == b[1280];
}

// Short, nested lists need masks only at their right edge. The sample
// selects the grid. nested_length still checks every ID and both KV heads.
__host__ __device__ inline bool compact_nested_shape(Flash_fwd_params const &p) {
    return p.h == 24 && p.total_q >= 1536 && p.total_q <= 4096 &&
           p.num_pages <= UnionSegments && qsa_flat_prefix_shape(p);
}

CUTLASS_DEVICE bool compact_nested(Flash_fwd_params const &p) {
    int const last = p.total_q - 1;
    auto len = p.seqused_k;
    return len[0] < 2048 && len[last / 2] < 2048 && len[last] < 2048 &&
           len[0] == len[1] - 1LL && len[last - 1] == len[last] - 1LL;
}

template <int B, bool Pack, bool Wide = false, bool Small = false, bool Sweep = false>
__global__ void union_plan(Flash_fwd_params p, int *plan) {
    if (qsa_flat_prefix_shape(p) && (causal_tails(p) || (compact_nested_shape(p) && compact_nested(p)))) {
        // Only the unpacked ten-row path can assign individual groups
        // to the prefix grid. All groups must share the same row permutation.
        bool const local = B == 10 && local_prefix_plan(p);
        if (local && !ordered_group(p)) {
            make_plan<B, Pack, Wide, Small, Sweep>(p, plan, blockIdx.x);
            return;
        }
        if (!threadIdx.x) plan[blockIdx.x] = -UnionTag;
        if (local) {
            plan_rows<B>(p, plan + gridDim.x);
        } else {
            // All groups use the prefix grid. The fallback reads the row
            // permutation before checking the tag, so give it a valid row.
            int const i = blockIdx.x * B + threadIdx.x;
            if (threadIdx.x < B && i < p.total_q) plan[gridDim.x + i] = 0;
        }
        return;
    }
    make_plan<B, Pack, Wide, Small, Sweep>(p, plan, blockIdx.x);
}

// Four membership bytes per lane, in QK accumulator order.
CUTLASS_DEVICE int membership_index(int k) {
    return (k & ~15) + ((k & 6) << 1) + ((k & 8) >> 2) + (k & 1);
}

template <int Slice, int N>
CUTLASS_DEVICE void union_qk(float *scores, unsigned const *q, Byte const *k, int offset, int i) {
    constexpr int Line = Slice / 16, Step = 8 / Line;
    int const lane = threadIdx.x % 32;
    auto ptr = k + (i / (Line / 2)) * N * Slice + (offset + (lane & 7) + (lane / 16) * 8) * Slice +
               ((2 * i % Line + ((lane / 8) & 1)) ^ ((lane & 7) / Step)) * 16;
    qk_mma(scores, q, ptr);
}

CUTLASS_DEVICE float union_bias(float top, float scale, float &m, float &alpha) {
    float const safe = top == -INFINITY ? 0.f : top;
    alpha = exp2f((m - safe) * scale);
    m = top;
    return 8.f - safe * scale;
}

enum class UnionMode { Default, Prefix, HalfTiles, Prepared, Verify, TaggedVerify };

// A pair of warps computes QK for 16 heads. All warps consume
// the packed probabilities and split
// PV along the 256 output columns. Stage K and V in separate buffers.
// Reuse a warp pair for two short H6 lists. Radix grouping preserves
// repeated occurrences, with exclusion masks for the other query.
template <int Heads, int B, bool Packed, bool Wide, int N,
          UnionMode Mode = UnionMode::Default, bool Staged = false, typename Idx>
CUTLASS_DEVICE void compute_union(Flash_fwd_params const &p, int const *plan, int block, int base, int hk,
                                  int rows, int code, int mode, Byte *kt, Byte *vt, Byte (*buf)[4096], Idx *ids,
                                  uint8_t *flags, float2 (*exchange)[2][32], float2 (*amax)[64],
                                  float2 (*denom)[8], int groups = 0,
                                  float const *gains = nullptr, int split = 0) {
    constexpr bool PlainPrefix = Mode == UnionMode::Prefix, HalfTiles = Mode == UnionMode::HalfTiles;
    constexpr bool Verify = Mode == UnionMode::Verify || Mode == UnionMode::TaggedVerify;
    // The flat prefix probe has staged and checked every complete tile.
    // Its alpha buffer, like the 192-wide path, aliases the max exchange.
    constexpr bool ReuseExchange = N == 192 || Staged;
    static_assert(!Staged || (PlainPrefix && B == PrefixLayout<Heads>::Rows &&
                              (N == 160 || ((Heads == 6 || Heads == 8 || Heads == 12) && N == 128))));
    constexpr bool Prepared = Mode == UnionMode::Prepared || Verify;
    static_assert(!HalfTiles || (B == 2 && Heads == 6 && N == 32 && !Wide));
    static_assert(!PlainPrefix || (Packed && Wide &&
                  (Staged || (Heads == 6 && B == 5 && N == 96))));
    constexpr int KV = PrefixLayout<Heads>::KV, G = Heads / KV;
    constexpr int M = B * G, Pairs = (M + 15) / 16;
    constexpr int W = Pairs * 2, Threads = W * 32;

    constexpr int Copies = N * 8 / Threads, S = N / 32, Cols = 16 / W;
    static_assert(N % 32 == 0 && N * 8 % Threads == 0 && 16 % W == 0);
    constexpr int Slots = UnionSegments * 32;
    constexpr int Padded = (Slots + N - 1) / N * N;
    bool const use_list = !PlainPrefix && (B == 2 || code < -UnionTag);
    bool const joined = Heads == 24 && Packed && !Wide && code == JointTag;
    int const t = threadIdx.x, lane = t & 31, warp = unsigned(t) >> 5;
    int const pair = warp / 2, part = warp % 2, r = lane / 4, c = lane % 4;
    constexpr int Pitch = 256;
    // A warp stages its own K half for two-row tiles. Use the same wide slice
    // to reduce address arithmetic for wide slot IDs and short H6 grids.
    constexpr int Slice = HalfTiles ? 64
                          : B == 2 || (Heads == 24 && (!Packed || Wide)) || (Heads == 6 && N == 96 && !Wide)
                              ? 128
                              : (ReuseExchange ? 128 : 32);
    constexpr int Line = Slice / 16, Step = 8 / Line;

    int const n = (PlainPrefix ? mode : abs(mode)), length = n + (!PlainPrefix && mode < 0 ? rows - 1 : 0),
              tiles = (length + N - 1) / N;
    auto const *a = p.page_table + base * p.page_table_batch_stride + (B == 2 ? code : 0);
    auto const *z = a + (rows - 1) * p.page_table_batch_stride;
    // Verify supplies quantized Q in shared memory and the corresponding row scales.
    if constexpr (!Verify) {
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int const x = part * 128 + lane + i * 32;
            int const row = pair * 16 + x / 16, head = row % G + hk * G;
            int const b = min(row / G, rows - 1);
            auto ptr = static_cast<Byte const *>(p.q_ptr) + ((base + b) * Heads + head) * Pitch + (x % 16) * 16;
            auto dst = buf[pair] + (x / 16) * Pitch + (((x / 16) & 7) ^ (x % 16)) * 16;
            cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>::copy(*reinterpret_cast<cute::uint128_t const *>(ptr),
                                                                  *reinterpret_cast<cute::uint128_t *>(dst));
        }
        cute::cp_async_fence();
    }
    // Store exclusion bits so PRMT can form -inf directly for masked entries.
    if constexpr (Prepared) {
        static_assert(Heads == 6 && B == 5 && Packed && Wide);
    } else if constexpr (B == 2) {
        static_assert(Packed && Heads == 6 && Threads == 64);
        int const size = n / 2;
        // Sort by physical page within the pair. The two input rows
        // have independent strides and may contain holes or duplicates.
        auto sort_group = [&](auto width) {
            constexpr int Width = decltype(width)::value * Threads;
            // The two contiguous 8 KiB tiles are free until the first gather.
            // Use 64 buckets for larger lists. A 4096-slot histogram stores
            // one byte of intra-thread rank per slot behind the counters.
            // For wide pairs, group the longest lists by half-page (32 KV slots).
            constexpr bool large = Width >= 1024;
            group_slots<Threads,
                        (Width > 1024) ? (Wide ? 5 : 8)
                        : large        ? 9
                                       : 6,
                        2 * Width, large ? 32 : 16, 2 * N * Pitch>(
                kt, [&](int j) { return j % Width < size; },
                [&](int j) { return a[(j / Width) * p.page_table_batch_stride + j % Width]; },
                [&](int j, int dst, unsigned id) {
                    bool const valid = id < unsigned(p.num_pages * 64);
                    if constexpr (Wide) {
                        ids[dst] = valid ? id | ((3u ^ (1u << (j / Width))) << 24) : 3u << 24;
                    } else {
                        ids[dst] = valid ? id : 0;
                        flags[membership_index(dst)] = valid ? ~(1u << (j / Width)) : 255;
                    }
                });
        };
        if (size <= 256)
            sort_group(std::integral_constant<int, 4>{});
        else if (size <= 512)
            sort_group(std::integral_constant<int, 8>{});
        else if (size <= 1024)
            sort_group(std::integral_constant<int, 16>{});
        else if (size <= 1536)
            sort_group(std::integral_constant<int, 24>{});
        else
            sort_group(std::integral_constant<int, 32>{});

        if constexpr (Wide)
            if (4096 + t < n) {
                int const j = t >> 1, r = t & 1;
                unsigned id = a[r * p.page_table_batch_stride + 2048 + j];
                bool ok = id < unsigned(p.num_pages * 64);
                ids[4096 + t] = ok ? id | ((3u ^ (1u << r)) << 24) : 3u << 24;
            }
        if (t < tiles * N - n) {
            if constexpr (Wide)
                ids[n + t] = 3u << 24;
            else {
                ids[n + t] = 0;
                flags[membership_index(n + t)] = 255;
            }
        }
        __syncthreads();
    } else if (joined) {
        constexpr int Common = JointPrefix / Threads, Private = JointTail / Threads;
        static_assert(JointPrefix % Threads == 0 && Private * Threads == JointTail);
#pragma unroll
        for (int j = 0; j < Slots / Threads; ++j) {
            int const k = j * Threads + t;
            int const group = j < Common ? 0 : min((j - Common) / Private, rows - 1);
            int const col = j < Common ? k : JointPrefix + (k % JointTail);
            ids[k] = a[group * p.page_table_batch_stride + col];
            flags[membership_index(k)] = ~unsigned(j < Common ? 31u : (k < n ? 1u << group : 0u));
        }
        if (t < Padded - Slots) {
            ids[Slots + t] = a[0];
            flags[Slots + t] = 255;
        }
        __syncthreads();
    } else if (Packed && use_list) {
        auto table = plan + gridDim.x + p.total_q + block * UnionWords;
        auto in = reinterpret_cast<unsigned const *>(table);
        unsigned const sample = in[0];
#pragma unroll
        for (int chunk = 0; chunk < min(tiles * N, Slots); chunk += Threads * 4) {
            int const k = chunk + t * 4;
            int const slot = k / 32;
            int const col = k % 32;
            unsigned const addr = k < n ? (in[slot] & ~31u) : 0;
            unsigned present = 0;
            unsigned tags = 0;
#pragma unroll
            for (int r = 0; r < 5; ++r) {
                unsigned x = k < n ? in[(1 + r) * UnionSegments + slot] : 0;
                present |= x;
                x = (x >> col) & 15u;
                // Spread four bits into four byte lanes.
                tags |= (((x * 0x00204081u) & 0x01010101u)) << r;
            }
            if constexpr (Wide) {
                for (int d = 0; d < 4; ++d)
                    ids[k + d] = (present >> (col + d)) & 1 ? addr + col + d : sample;
            } else {
                auto id = [&](unsigned p) { return ((present >> p) & 1) ? addr + p : sample; };
                reinterpret_cast<uint2 *>(ids)[k / 4] =
                    make_uint2(id(col) | (id(col + 1) << 16), id(col + 2) | (id(col + 3) << 16));
            }
            tags = ~tags;
            reinterpret_cast<uint16_t *>(flags)[membership_index(k) / 2] = tags;
            reinterpret_cast<uint16_t *>(flags)[membership_index(k + 2) / 2] = tags >> 16;
        }
        if (t < Padded - Slots) {
            ids[Slots + t] = sample;
            flags[Slots + t] = 255;
        }
        __syncthreads();
    } else if constexpr (!Staged) {
        auto table = PlainPrefix ? a : mode > 0 ? z : a;
#pragma unroll
        for (int i = 0; i < 2048; i += Threads) {
            int const col = t + i;
            // Clamp padding to a selected KV slot, including short first tiles.
            ids[col] = table[min(col, n - 1)];
        }
        ids[2048 + t] = table[min(t + 2048, n - 1)];
        __syncthreads();
        if (!PlainPrefix && Packed) {
            int lengths[5];
#pragma unroll
            for (int group = 0; group < 5; ++group)
                lengths[group] = mode < 0 ? n : min(n, p.seqused_k[base + min(group, rows - 1)]);
#pragma unroll
            for (int j = 0; j < 3; j++) {
                int const k = (j == 0 ? 0 : (max(1, tiles - 1) - 1) * N + (j - 1) * N) + t;
                unsigned bits = 0;
#pragma unroll
                for (int group = 0; group < 5; ++group)
                    if (unsigned(k - (mode < 0 ? group : 0)) < unsigned(lengths[group]))
                        bits |= 1u << group;
                if (t < N && (j != 0 || tiles >= 3))
                    flags[membership_index(k)] = ~bits;
            }
        }
        if (mode < 0 && t < rows - 1)
            ids[n + t] = z[n + t - (rows - 1)];
        __syncthreads();
    }
    static_assert(UnionLargePages * 64LL * KV * Pitch <= 0x7fffffff);
    // K and V share a tile index. Carry the gather addresses across QK.
    // A validated packed address fits in 32 bits, including the byte offset.
    int ix[Copies];
    // For two short rows, overlap K and V in three 128-column buffers.
    // K uses both halves of kt. V uses vt and the second half of kt.
    // The first K copy retains the gather offsets for both V copies.
    auto copy = [&](Byte *dst, void const *src, int tile, auto is_k, int half = -1) {
        if (decltype(is_k)::value && (!HalfTiles || half != 1)) {
#pragma unroll
            for (int j = 0; j < Copies; ++j) {
                int const x = B == 2 ? warp * (N * 4) + lane + j * 32 : (t & (Threads - 1)) + j * Threads;
                int const k = tile * N + x / 8;
                if constexpr (Prepared) {
                    // Aligned groups store one address per four slots. The
                    // private tail and padding use one address per slot.
                    int const index = k < 4 * groups ? k / 4 : k - 3 * groups;
                    ix[j] = ids[index] + (k < 4 * groups ? (k & 3) : 0);
                } else {
                    ix[j] = ids[k] & (Packed && !Wide ? 65535 : -1);
                    if constexpr (B == 2) {
                        unsigned const excluded = Wide ? unsigned(ix[j]) >> 24 : flags[membership_index(k)];
                        if ((excluded & 3u) == 3u) ix[j] = -1;
                    }
                }
                if constexpr (Packed)
                    ix[j] = unsigned(ix[j]) * KV * Pitch + hk * Pitch + (t & 7) * 16;
            }
        }
#pragma unroll
        for (int j = 0; j < Copies; ++j) {
            int const x = B == 2 ? warp * (N * 4) + lane + j * 32 : (t & (Threads - 1)) + j * Threads;
            auto ptr = static_cast<Byte const *>(src);
            // The -1 sentinel encodes the last 256-byte range. Zero-fill
            // padding before PV even when an unused cache slot holds NaNs.
            constexpr bool guard_slots = Verify || B == 2;
            bool const readable = !guard_slots || unsigned(ix[j]) < 0xffffff00u;
            if constexpr (Packed)
                ptr += readable ? uint64_t(unsigned(ix[j])) : 0;
            else
                ptr += uint64_t(unsigned(ix[j])) * KV * Pitch + hk * Pitch + (t & 7) * 16;
#pragma unroll
            for (int y = 0; y < 2; ++y) {
                int const col = x % 8 + y * 8;
                if (HalfTiles && half >= 0 && half != y)
                    continue;
                auto d = (HalfTiles && half == 1 && !decltype(is_k)::value ? kt : dst) + (col / Line) * N * Slice +
                         x / 8 * Slice + ((x / 8 / Step & (Line - 1)) ^ (col % Line)) * 16;
                if constexpr (guard_slots) {
                    cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                        *reinterpret_cast<cute::uint128_t const *>(ptr + y * 128),
                        *reinterpret_cast<cute::uint128_t *>(d), readable);
                } else {
                    cute::PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                        *reinterpret_cast<cute::uint128_t const *>(ptr + y * 128),
                        *reinterpret_cast<cute::uint128_t *>(d));
                }
            }
        }
        cute::cp_async_fence();
    };
    copy(kt, p.k_ptr, 0, std::true_type{});
    copy(vt, p.v_ptr, 0, std::false_type{}, HalfTiles ? 0 : -1);
    int begin[2], len[2];
    float scale[2], vs[2], step[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        int const b = min((pair * 16 + r + 8 * h) / G, rows - 1), u = base + b;
        begin[h] = mode < 0 ? b : 0;
        if constexpr (Verify) {
            len[h] = n;
            scale[h] = gains[b];
        } else {
            len[h] = mode < 0 ? n : min(n, max(0, p.seqused_k[u]));
            scale[h] = qk_scale(p, u, hk);
        }
        // For the packed paths, keep more tile peaks exactly
        // representable at 256 in E4M3, even after a large early score.
        // Allow the FP32 softmax reference to track a smaller current peak.
        // Limit the total downward drift to 32 logits for long unions.
        // Bound the reciprocal for tiny positive input scales.
        if constexpr (ReuseExchange || (Heads == 6 && B == 5)) {
            static_assert(Packed && (B == 5 || PlainPrefix) && (Slots + N - 1) / N <= 64);
            float const delta = Prepared && tiles > 64 ? 32.f * N / BlockUnionSlots : 0.5f;
            step[h] = delta / fmaxf(scale[h], 0x1p-64f);
        }
        vs[h] = Verify ? 1.f : p.v_descale_ptr[u * p.v_descale_batch_stride + hk * p.v_descale_head_stride];
    }

    // After the Q load, reuse the same shared storage for probabilities.
    static_assert(S * 64 * sizeof(uint2) <= 16 * Pitch);
    auto prob = reinterpret_cast<uint2(*)[S][64]>(buf);
    float acc[Pairs][Cols][8] = {}, m[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    flash::cp_async_wait<2>();
    __syncthreads();
    unsigned q[8][4];
    read_query<16>(buf[pair], q);
    // In a long pair, the exchange array aliases the consumed Q tile.
    if constexpr (B == 2)
        __syncthreads();
    for (int tile = 0; tile < tiles; ++tile) {
        float s[S][8] = {};
        // Seed masked dot products with -inf before the MMA chain.
        // Ordered windows and full sharing only need edge masks.
        if (!PlainPrefix && Packed &&
            (B == 2 || (use_list && code != -UnionTag - 2048 && (!joined || (tile + 1) * N > JointPrefix)) ||
             (mode < 0 && tile == 0) || (tile + 1) * N > length - 32)) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int j = 0; j < S * 4; ++j) {
                    float &v = s[j / 4][2 * h + ((j / 2) % 2) * 4 + (j % 2)];
                    int const b = (pair * 16 + r + 8 * h) / G;
                    unsigned f;
                    // Wide pairs and tagged Verify keep membership in the high slot byte.
                    // The byte offset calculation drops that byte before each KV load.
                    if constexpr ((B == 2 && Wide) || Mode == UnionMode::TaggedVerify) {
                        auto ptr = ids + tile * N + (j / 4) * 32 + part * 16 + c * 2;
                        uint2 xy = *reinterpret_cast<uint2 const *>(ptr),
                              zw = *reinterpret_cast<uint2 const *>(ptr + 8);
                        uint4 tag = make_uint4(xy.x, xy.y, zw.x, zw.y);

                        f = __byte_perm(__byte_perm(tag.x, tag.y, 0x7373), __byte_perm(tag.z, tag.w, 0x7373),
                                        0x5410);
                    } else
                        f = reinterpret_cast<unsigned const *>(flags)[tile * (N / 4) + (j / 4) * 8 + part * 4 + c];
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
                    // PRMT sign-replicates one membership bit to all 32 bits.
                    unsigned const shifted = f << (7 - b);
                    unsigned keep;
                    asm("ppu.prmt.b32 %0, %1, %1, %2;"
                        : "=r"(keep)
                        : "r"(shifted), "r"(0x8888 + 0x1111 * (j % 4)));
                    v = __uint_as_float(0xff800000u & keep);
#else
                    if (f & (1u << (b + 8 * (j % 4))))
                        v = -INFINITY;
#endif
                }
            }
        }

        flash::cp_async_wait<1>();
        if constexpr (B == 2)
            __syncwarp();
        else
            __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int j = 0; j < S; ++j) {
                union_qk<Slice, N>(s[j], q[i], kt, j * 32 + part * 16, i);
            }
        }
        {
            // V may overwrite the second half of K only after both
            // warps have consumed the tile.
            if constexpr (B == 2 && !HalfTiles)
                __syncwarp();
            else
                __syncthreads();
            if constexpr (HalfTiles)
                copy(vt, p.v_ptr, tile, std::false_type{}, 1);
            if (tile + 1 < tiles)
                copy(kt, p.k_ptr, tile + 1, std::true_type{}, HalfTiles ? 0 : -1);
            else
                cute::cp_async_fence();
        }
        // Ordered-only kernels need no per-tile membership lookup.
        // Apply these edge predicates after QK to shorten register lifetimes.
        if (!Packed && ((mode < 0 && tile == 0) || (tile + 1) * N > length - 32)) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int j = 0; j < S * 4; ++j) {
                    int const k = tile * N + (j / 4) * 32 + part * 16 + c * 2 + ((j / 2) % 2) * 8 + (j % 2);
                    float &v = s[j / 4][2 * h + ((j / 2) % 2) * 4 + (j % 2)];
                    if (unsigned(k - begin[h]) >= unsigned(len[h]))
                        v = -INFINITY;
                }
            }
        }

        float2 mx = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            // Break the serial max chain into independent reductions.
            constexpr int U = (Heads == 6 && B == 5) || ReuseExchange ? 4 : 3;
            float local[U];
#pragma unroll
            for (int j = 0; j < S * 4; ++j) {
                float const v = s[j / 4][2 * h + ((j / 2) % 2) * 4 + j % 2];
                local[j % U] = j < U ? v : fmaxf(local[j % U], v);
            }
            // Lower only the previous reference. The new one still covers
            // every score in this tile. The existing FP32 alpha rescales both
            // numerator and denominator, including fully masked tiles.
            float x = m[h];
            if constexpr (ReuseExchange || (Heads == 6 && B == 5))
                x -= step[h];
#pragma unroll
            for (int j = 0; j < U; ++j)
                x = fmaxf(x, local[j]);
            x = max_four_lanes(x);
            if (h == 0)
                mx.x = x;
            else
                mx.y = x;
        }
        flash::cp_async_wait<1>();
        // When alpha and maxima alias, publish to
        // the peer slot so each lane can overwrite the slot it alone reads.
        exchange[pair][ReuseExchange ? (part ^ 1) : part][lane] = mx;
        __syncthreads();
        auto peer = exchange[pair][ReuseExchange ? part : (part ^ 1)][lane];
        mx.x = fmaxf(mx.x, peer.x);
        mx.y = fmaxf(mx.y, peer.y);
        float alpha[2], bias[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float const top = h ? mx.y : mx.x;
            bias[h] = union_bias(top, scale[h] * float(M_LOG2E), m[h], alpha[h]);
        }
        // Both warps have the same correction. Give each its own slot.
        if constexpr (B != 2)
            amax[pair][part * 32 + lane] = make_float2(alpha[0], alpha[1]);
        // Load V one fragment behind P packing. This overlaps matrix
        // loads with conversion without holding every score and V register
        // at the same time. Finish all loads before reusing V storage.
        qsa_v4uint frag[S][Cols];
        auto capture_v = [&](int j) {
#pragma unroll
            for (int i = 0; i < Cols; ++i) {
                int const col = warp * Cols + i;
                frag[j][i] = qsa_fp8_load_v_direct<Slice>((HalfTiles && warp == 1 ? kt : vt) +
                                                                 (col / Line) * N * Slice + j * 32 * Slice +
                                                                 ((col % Line) ^ ((lane & 7) / Step)) * 16);
            }
        };
#pragma unroll
        for (int l = 0; l < S; ++l) {
            uint2 pack = {};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                reinterpret_cast<unsigned *>(&pack)[h] =
                    pack_probability<true>(s[l] + 2 * h, scale[h] * float(M_LOG2E), bias[h]);
            }
            prob[pair][l][lane * 2 + part] = pack;
            if (l > 0)
                capture_v(l - 1);
        }
        capture_v(S - 1);
        __syncthreads();
        if (tile + 1 < tiles) {
            if constexpr (HalfTiles)
                copy(kt, p.k_ptr, tile + 1, std::true_type{}, 1);
            copy(vt, p.v_ptr, tile + 1, std::false_type{}, HalfTiles ? 0 : -1);
        } else
            cute::cp_async_fence();

        float2 rescale[Pairs];
#pragma unroll
        for (int b = 0; b < Pairs; ++b)
            rescale[b] = B == 2 ? make_float2(alpha[0], alpha[1]) : amax[b][part * 32 + lane];
        // Start each tile from zero. Feeding the full running sum back to
        // FP8 MMA introduces a downward bias in the positive denominator.
        // Use identical chains for P*V and P*1 to preserve constant V=1.
        float d[8] = {};
        float partial[Pairs][Cols][8] = {};
#pragma unroll
        for (int b = 0; b < Pairs; ++b) {
#pragma unroll
            for (int j = 0; j < S; ++j) {
                uint4 const a4 = reinterpret_cast<uint4 *>(prob[b][j])[lane];
#pragma unroll
                for (int i = 0; i < Cols; ++i)
                    pv_mma(partial[b][i], a4, frag[j][i]);
            }
        }
#pragma unroll
        for (int j = 0; j < S; j++) {
            uint4 const p4 = reinterpret_cast<uint4 *>(prob[pair][j])[lane];
            sum_mma(d, p4);
        }
        // Merge only once per tile, with the online softmax rescale in FP32.
#pragma unroll
        for (int b = 0; b < Pairs; b++) {
#pragma unroll
            for (int i = 0; i < Cols; i++)
                merge_pv(acc[b][i], partial[b][i], reinterpret_cast<float const*>(&rescale[b]));
        }
        sums[0] = __fmaf_rn(sums[0], alpha[0], d[0]);
        sums[1] = __fmaf_rn(sums[1], alpha[1], d[2]);
    }
    // In paired tails, code is the prefix length and amax is free.
    // Combine the shared prefix with the FP32 tail before the BF16 store.
    auto weights = reinterpret_cast<PairWeights *>(amax);
    if (!part && !c) {
        float2 inv = {};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int const index = pair * 16 + r + 8 * h;
            int const row = base + index / G, head = hk * G + index % G;
            float const factor = sums[h] > 0 ? vs[h] / sums[h] : 0.f;
            if (h == 0)
                inv.x = factor;
            else
                inv.y = factor;
            // Specify the final base conversion and rounding explicitly.
            // A contraction on the maximum term changes the LSE by one ulp.
            if (index < rows * G) {
                auto dst = static_cast<float *>(p.softmax_lse_ptr) + head * p.total_q + row;
                if constexpr (Verify)
                    dst = static_cast<float *>(p.softmax_lseaccum_ptr) + split * p.lseaccum_split_stride +
                          head * p.total_q + row;
                float e = union_lse(sums[h], m[h], scale[h]);
                if (B == 2 && code) {
                    auto w = pair_weights(*dst, e);
                    weights[index] = w;
                    e = w.lse;
                }
                *dst = e;
            }
        }
        denom[pair][r] = inv;
    }
    __syncthreads();
#pragma unroll
    for (int b = 0; b < Pairs; ++b) {
        float2 const inv = denom[b][r];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            int const index = b * 16 + r + 8 * h;
            if (index >= rows * G)
                continue;
            int const row = base + index / G, head = hk * G + index % G;
            float const factor = h ? inv.y : inv.x;
#pragma unroll
            for (int i = 0; i < Cols; ++i) {
                int const col = (warp * Cols + i) * 16 + c * 4;
                float4 y = scaled_output(acc[b][i], h, factor);
                if constexpr (Verify) {
                    // Keep each split in FP32 until the LSE-weighted merge.
                    auto ptr = static_cast<float *>(p.oaccum_ptr) + split * p.oaccum_split_stride +
                               head * p.oaccum_head_stride + row * p.oaccum_row_stride + col;
                    *reinterpret_cast<float4 *>(ptr) = y;
                    continue;
                }
                auto dst = static_cast<cutlass::bfloat16_t *>(p.o_ptr) + (row * Heads + head) * 256 + col;
                store_output4(dst, y, B == 2 && code ? &weights[index] : nullptr);
            }
        }
    }
}

// The two-row case needs a single Q tile. Stage its membership bytes
// and online softmax corrections after the slot list or the Q tile.
enum class PairLayout { Standard, Compact, Wide, Long };
template <PairLayout Layout>
CUTLASS_DEVICE void prefill_pair(Flash_fwd_params const &p, int base, int size, int shared,
                                 Byte (&kv)[2][8192], int *list, Byte *qbuf) {
    constexpr bool Compact = Layout == PairLayout::Compact, Large = Layout == PairLayout::Wide;
    auto buf = reinterpret_cast<Byte(*)[4096]>(qbuf);
    // The compact path fits both lists of IDs in 2048 bytes. Extended pairs use
    // the entire Q tile for probabilities and reductions after staging Q.
    // Large pairs also reserve a final tile for up to six additional slots.
    auto temp = Compact ? reinterpret_cast<Byte *>(list) : qbuf;
    auto flags = Large ? nullptr : temp + 4096;
    auto exchange = reinterpret_cast<float2(*)[2][32]>(temp + (Compact ? 6144 : 512));
    auto amax = reinterpret_cast<float2(*)[64]>(temp + (Compact ? 6656 : 2048));
    auto denom = reinterpret_cast<float2(*)[8]>(temp + (Compact ? 7168 : 1024));

    // Keep constant loop bounds on the common lengths without duplicating the launch layout.
    auto run = [&](int prior, int width, auto mode) {
        using Id = std::conditional_t<Large, int, uint16_t>;
        compute_union<6, 2, true, Large, 32, decltype(mode)::value>(
            p, nullptr, 0, base, 0, 2, prior, width, kv[0], kv[1], buf, reinterpret_cast<Id *>(list),
            flags, exchange, amax, denom);
    };
    using Full = std::integral_constant<UnionMode, UnionMode::Default>;
    if constexpr (!Large) {
        if (!Compact && size == 1024 && !shared) return run(0, 2048, Full{});
        if (!Compact && size == 2048 && !shared) return run(0, 4096, Full{});
        if (!Compact && size == 1536 && !shared) return run(0, 3072, Full{});
        if constexpr (Layout != PairLayout::Long) {
            using Short = std::integral_constant<UnionMode, Compact ? UnionMode::Default : UnionMode::HalfTiles>;
            if (size == 512) return run(shared, 1024, Short{});
            if (size == 256 && !shared) return run(0, 512, Short{});
        }
    }
    run(shared, size * 2, Full{});
}
// Each CTA checks all rows and scales, including those of the other KV head.
template<int Heads = 24, bool Flat = false, int Step = PrefixLayout<Heads>::Rows>
CUTLASS_DEVICE int nested_length(Flash_fwd_params const &p, int block) {
    constexpr int KVHeads = PrefixLayout<Heads>::KV, B = PrefixLayout<Heads>::Rows;
    int const t = threadIdx.x;
    int const base = Flat ? block * Step : first_row<B>(block);
    int const rows = min(p.total_q - base, Flat ? Step : first_row<B>(block + 1) - base);
    auto a = p.page_table + base * p.page_table_batch_stride;
    auto z = a + (rows - 1) * p.page_table_batch_stride;
    int const n = p.seqused_k[base + rows - 1];
    if (n <= 0 || n > p.seqlen_k) return 0;
    int bad = t < rows * KVHeads && !positive_scale(p, base + t / KVHeads, t % KVHeads);
    int len[B];
#pragma unroll
    for (int r = 0; r < B; r++) {
        len[r] = p.seqused_k[base + min(r, rows - 1)];
        bad |= len[r] < n - 32 || len[r] > n || len[r] <= 0;
    }
#pragma unroll 2
    for (int j = t; j < n; j += 256) {
        unsigned const id = z[j];
        bad |= id >= unsigned(p.num_pages * 64);
#pragma unroll
        for (int r = 0; r < B - 1; r++) {
            auto row = a + min(r, rows - 1) * p.page_table_batch_stride;
            // The page table is padded to seqlen_k. Ignore the suffix.
            bad |= (j < len[r]) & (row[j] != id);
        }
    }
    return __syncthreads_or(bad) ? 0 : n;
}

template <int ArenaBytes, int Heads = 24, int Warps = 8>
CUTLASS_DEVICE void group_member(Flash_fwd_params const &p, int member, int head, Byte (&arena)[ArenaBytes]) {
    constexpr int N = 128, Stages = 2;
    constexpr Schedule Plan = Schedule::Default;
    constexpr bool AdaptiveTile = false, Split = false, SingleTile = false, TwoSplits = false, Fold = false,
                   PackedSplits = false;
#define QSA_FP8_TILE_GROUP
#define QSA_FP8_TILE_ARENA
#include "qsa/fp8_warp_tile.h"
#undef QSA_FP8_TILE_ARENA
#undef QSA_FP8_TILE_GROUP
}

template<int Heads, bool Direct = false>
static __global__ __launch_bounds__(256) void nested_small(Flash_fwd_params p) {
    if (!Direct && p.num_pages >= 32 && (!compact_nested(p) || causal_tails(p))) return;
    constexpr int KV = Heads == 6 ? 1 : 2, B = 10 / KV, N = 96, Pairs = 4;
    struct Storage {
        Byte kt[N * 256], vt[N * 256], buf[Pairs][4096];
        int ids[2304];
        float2 exchange[Pairs][2][32], amax[Pairs][64], denom[Pairs][8];
    };
    static_assert(sizeof(Storage) <= 79232);
    union Arena {
        Storage u;
        Byte raw[79232];
    };
    __shared__ __align__(128) Arena mem;
    auto &sm = mem.u;
    // A rejected group stays in this CTA. Its members reuse the same
    // eight warps and scratch storage sequentially.
    int const linear = blockIdx.x + gridDim.x * blockIdx.y;
    int const block = gridDim.x - 1 - linear / KV, head_id = linear % KV;
    int const base = first_row<B>(block), rows = min(p.total_q, first_row<B>(block + 1)) - base;
    int const code = nested_length<Heads>(p, block);
    if (code) {
        compute_union<Heads, B, false, false, N>(p, nullptr, block, base, head_id, rows, code, code, sm.kt,
                                              sm.vt, sm.buf, sm.ids, nullptr, sm.exchange, sm.amax, sm.denom);
        return;
    }
    for (int i = 0; i < rows; i++) {
        __syncthreads();
        group_member<sizeof(Arena), Heads>(p, base + i, head_id, mem.raw);
    }
}

template <int Heads, int B, bool Packed = false, bool Wide = false,
          int N = Heads == 6 ? (B == 5 ? 64 : 128) : 160, bool Inline = false>
__global__ __launch_bounds__(Heads == 6 && B == 5 ? 128 : 256) void fp8_qsa_union(Flash_fwd_params p,
                                                                                  int *plan) {
    constexpr int KV = Heads == 6 ? 1 : 2, G = Heads / KV;
    constexpr int M = B * G, Pairs = (M + 15) / 16;
    constexpr int W = Pairs * 2, Threads = W * 32;
    // Five H6 rows cover 30 heads with four warps. All other
    // configurations use eight warps for 60 heads.
    static_assert(!Wide || (B == 5 && Packed));
    static_assert((M == 30 && Threads == 128) || (M == 60 && Threads == 256));
    // Interleave KV heads by group. The wider CTA reads the two heads
    // in batches of 32 groups. Account for the last partial batch.
    constexpr bool Interleave = Heads == 24 && N != 192;
    int const linear = int(blockIdx.x) + int(gridDim.x) * int(blockIdx.y);
    int block = int(gridDim.x) - 1 - (Interleave ? linear / 2 : int(blockIdx.x)),
        head_id = Interleave ? linear % 2 : int(blockIdx.y);
    if constexpr (N == 192) {
        constexpr int Span = 32;
        int const base = linear / (2 * Span) * Span;
        int s = min(Span, int(gridDim.x) - base);
        head_id = linear - 2 * base >= s;
        block = int(gridDim.x) - 1 - (linear - base - head_id * s);
    }
    constexpr int Pitch = 256;
    __shared__ __align__(128) Byte kt[N * Pitch];
    if constexpr (Inline) {
        // H6 has one consumer per group. Reuse the K tile for the page
        // bitmap and reverse map until every thread finishes planning.
        constexpr int MaskWords = B * (Wide ? UnionSegments : UnionPages) * 2;
        static_assert(MaskWords * sizeof(unsigned) + (Wide ? UnionLargePages : 0) <= N * Pitch);
        if (p.num_pages <= 1024 && skip_union_probe(p)) {
            if (!threadIdx.x)
                plan[block] = 0;
            return;
        }
        // A wide single-row fallback needs an explicit order even when
        // the sampled lengths agree. Read the actual length for each row.
        if (p.num_pages > 1024) {
            auto a = p.page_table;
            auto d = p.page_table_batch_stride;
            if ((p.seqused_k[0] == 2048) & (p.seqused_k[1] == 2048) & (p.seqused_k[p.total_q - 1] == 2048) &
                (p.seqused_k[p.total_q - 2] == 2048) & (a[0] != a[d]) & (a[1] != a[d]) & (a[4] != a[d * 4])) {
                if (!threadIdx.x)
                    plan[block] = 0;
                int pos = int(blockIdx.x) * 5 + threadIdx.x;
                if (threadIdx.x < 5 && pos < p.total_q) {
                    int row = p.total_q - 1 - pos;
                    plan[gridDim.x + pos] = (row_length(p, row) << 16) | row;
                }
                return;
            }
        }
        static_assert(Heads == 6 && Packed && B == 5);
        make_plan<B, true, Wide, false, false, 128>(p, plan, block, kt);
        __syncthreads();
    }
    // For small H24 caches validate a nested prefix in both head CTAs.
    // Only the first head publishes the decision for the fallback grid.
    // A mismatch leaves the group to the ordinary row implementation.
    int code;
    if constexpr (Heads == 24 && !Packed) {
        if (p.num_pages < 32) {
            code = nested_length(p, block);
            if (!threadIdx.x && linear % 2 == 0)
                plan[block] = code;
        } else
            code = plan[block];
    } else
        code = plan[block];
    bool const use_list = code < -UnionTag;
    static_assert(!Packed || B == 5);
    static_assert(Heads == 24 || Packed || B == 10);
    if (!code || code == -UnionTag)
        return;
    int const base = first_row<B>(block), hk = KV == 1 ? 0 : head_id;
    // The last group in each 1024-row chunk may be short even when
    // p.total_q extends past the chunk. Count only its own private tails.
    int const rows = min(p.total_q, first_row<B>(block + 1)) - base;
    bool const joined = Heads == 24 && Packed && !Wide && code == JointTag;
    int const mode = joined            ? JointPrefix + JointTail * rows
                     : use_list        ? ((-UnionTag - code) & (MaskedUnion - 1))
                     : code > UnionTag ? code - UnionTag
                                       : code;
    __shared__ __align__(128) Byte vt[N * Pitch];
    __shared__ __align__(128) Byte buf[Pairs][16 * Pitch];
    using Idx = std::conditional_t<Packed && !Wide, uint16_t, int>;
    constexpr int Slots = UnionSegments * 32;
    constexpr int Padded = (Slots + N - 1) / N * N;
    static_assert(!Packed || JointPrefix + B * JointTail == Slots);
    __shared__ __align__(16) Idx ids[Packed ? Padded : 2304];
    __shared__ __align__(16) uint8_t flags[Packed ? Padded : 1];
    __shared__ float2 exchange[Pairs][2][32];
    __shared__ float2 denom[Pairs][8];
    __shared__ float2 corrections[N == 192 ? 1 : Pairs][64];
    auto amax = N == 192 ? reinterpret_cast<float2(*)[64]>(exchange) : corrections;
    // No membership masks are needed for a fully verified prefix.
    if constexpr (Heads == 6 && Packed && Wide && N == 96) {
        if (code == UnionTag + JointPrefix)
            return compute_union<Heads, B, Packed, Wide, N, UnionMode::Prefix>(
                p, plan, block, base, hk, rows, code, JointPrefix, kt, vt, buf, ids, flags, exchange, amax, denom);
    }
    compute_union<Heads, B, Packed, Wide, N>(p, plan, block, base, hk, rows, code, mode, kt, vt, buf, ids,
                                            flags, exchange, amax, denom);
}
} // namespace warp_detail
} // namespace qsa
