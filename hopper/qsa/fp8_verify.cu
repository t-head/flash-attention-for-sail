// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "flash_fwd_launch_template.h"

#ifdef FLASHATTENTION_QSA_FP8
#include "qsa/fp8_warp_layout.h"
#include "qsa/fp8_warps.h"
#include "qsa/fp8_union.h"

namespace qsa {
namespace warp_detail {
struct VerifyMap {
    const int *req, *row, *length, *slots;
    int stride, context, pool;
};
// Each split quantizes one KV group of 6 or 12 query heads. The offset keeps the
// swizzle continuous when adjacent rows span two MMA tiles.
template <int Warps, int Group = 6, bool Swizzle = true>
CUTLASS_DEVICE float quantize(void const *q, int row, Byte *buf, float *tmp, int off = 0) {
    int const t = Warps == 1 ? threadIdx.x % 32 : threadIdx.x;
    constexpr int Threads = Warps * 32, Items = Group * 32, V = (Items + Threads - 1) / Threads;
    using BF = cutlass::bfloat16_t;
    using Input = cutlass::Array<BF, 8>;
    using F = cutlass::Array<float, 8>;
    auto src = static_cast<Input const *>(q) + row * Items;
    F x[V];
    float peak = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) {
        int k = i * Threads + t;
        uint4 v = k < Items ? *reinterpret_cast<uint4 const *>(src + k) : make_uint4(0, 0, 0, 0);
        x[i] = cutlass::NumericArrayConverter<float, BF, 8>()(*reinterpret_cast<Input *>(&v));
#pragma unroll
        for (int j = 0; j < 8; ++j)
            peak = fmaxf(peak, fabsf(x[i][j]));
    }
#pragma unroll
    for (int d = 16; d; d /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    if constexpr (Warps > 1) {
        if ((t & 31) == 0) tmp[t / 32] = peak;
        __syncthreads();
        peak = 0.f;
#pragma unroll
        for (int j = 0; j < Warps; ++j) peak = fmaxf(peak, tmp[j]);
    }
    float scale = fmaxf(peak / 448.f, 1.e-12f);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        int k = i * Threads + t;
        if (k < Items) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                x[i][j] = __fdividef(x[i][j], scale);
            auto y = cutlass::NumericArrayConverter<E4, float, 8>()(x[i]);
            *reinterpret_cast<uint2 *>(buf + (Swizzle ? k ^ ((((k >> 5) + off) & 7) * 2) : k) * 8) =
                *reinterpret_cast<uint2 *>(&y);
        }
    }
    return scale;
}
// The compressed indexer emits 512 block IDs and a per-row position.
// Only the unfinished group at the causal frontier contributes a tail.
CUTLASS_DEVICE int verify_tail(int position, int offset) {
    if (position < 0 || position == INT_MAX)
        return -1;
    int visible = position + 1;
    return unsigned(offset) < unsigned(visible & 3) ? (visible & ~3) + offset : -1;
}
CUTLASS_DEVICE int verify_token(int block, int col) {
    return unsigned(block) < (1u << 29) ? block * 4 + (col & 3) : -1;
}

// The large grid shares the existing Union and warp kernels. Build the
// physical slot table and per-group scales in one grid, including the
// unfinished group at the causal frontier of compressed lists.
template<int Group, bool Blocks, int Threads>
__global__ __launch_bounds__(Threads) void prepare_paged(
        Flash_fwd_params p, VerifyMap map, Byte *q, float *scale, float *unit,
        int *table, int *lengths, int *cu) {
    int const KV = Group == 16 ? p.h_k : Group == 12 ? 2 : 1;
    constexpr bool SkipPadding = Group == 16 && Blocks;
    int const row = blockIdx.y, t = threadIdx.x;
    static_assert(Threads >= 64 && 512 % Threads == 0);
    if (blockIdx.x < KV) {
        int const group = row * KV + blockIdx.x;
        __shared__ float tmp[Threads / 32];
        float const gain = quantize<Threads / 32, Group, false>(
            p.q_ptr, group, q + group * Group * 256, tmp);
        if (!t) {
            scale[group] = gain;
            unit[group] = 1.f;
        }
        return;
    }
    auto src = p.page_table + row * p.page_table_batch_stride;
    auto dst = table + row * p.seqlen_k;
    int const b = map.row[row];
    bool const live = unsigned(b) < unsigned(p.b);
    int const req = live ? map.req[b] : -1;
    int const length = live ? min(map.length[b], map.context) : 0;
    bool const known = unsigned(req) < unsigned(map.pool);
    auto const *slots = map.slots + (known ? int64_t(req) * map.stride : 0);
    auto physical = [&](int x) {
        bool const valid = x >= 0 && x < length && known;
        if constexpr (Threads < 128) {
            if (!valid) return -1;
        }
        int const id = slots[valid ? x : 0];
        return valid && unsigned(id) < unsigned(p.num_pages * 64) ? id : -1;
    };
    int last = 0;
    constexpr int Width = Blocks ? 512 : 2048;
    int logical[Width / Threads];
#pragma unroll
    for (int i = 0; i < Width; i += Threads) {
        int const j = t + i;
        int const id = src[j];
        if (id >= 0) last = j + 1;
        if constexpr (Blocks && !SkipPadding) {
#pragma unroll
            for (int k = 0; k < 4; ++k)
                dst[j * 4 + k] = physical(verify_token(id, k));
        } else {
            logical[i / Threads] = id;
        }
    }
    if (t < 3 && p.seqlen_k > 2048) {
        int const extra = Blocks ? -1 : src[2048 + t];
        dst[2048 + t] = physical(extra);
        if (extra >= 0) last = 2049 + t;
    }
    __shared__ int peaks[Threads / 32];
#pragma unroll
    for (int i = 16; i > 0; i /= 2)
        last = max(last, __shfl_xor_sync(0xffffffff, last, i));
    if (!(t % 32)) peaks[t / 32] = last;
    __syncthreads();
    if (SkipPadding || !Blocks || t < 3) {
#pragma unroll
        for (int i = 0; i < Threads / 32; ++i) last = max(last, peaks[i]);
        if constexpr (!Blocks) {
            // Only skip iterations beyond the last nonnegative ID.
            // Interior holes are explicit -1 entries, even on replay.
#pragma unroll
            for (int j = 0; j < Width; j += Threads) {
                if (j < last) dst[j + t] = physical(logical[j / Threads]);
            }
        } else {
            if constexpr (SkipPadding) {
                // Skip complete groups of negative block IDs. Write every
                // earlier ID, including holes, before placing the causal tail.
#pragma unroll
                for (int j = 0; j < Width; j += Threads) {
                    if (j < last) {
#pragma unroll
                        for (int k = 0; k < 4; ++k)
                            dst[(j + t) * 4 + k] = physical(verify_token(logical[j / Threads], k));
                    }
                }
                __syncthreads();
                if (t >= 3) return;
            }
            int const position = p.seqused_k[row];
            last *= 4;
            int const extra = verify_tail(position, t);
            if (extra >= 0) dst[last + t] = physical(extra);
            if (position >= 0 && position != INT_MAX) last += (position + 1) & 3;
        }
        if (!t) {
            lengths[row] = last;
            cu[row] = row;
            if (!row) cu[p.total_q] = p.total_q;
        }
    }
}

// PPU1.5 has 39 CUs with 256 KiB of shared memory each.
// The joint path pays for the final wave even when it is nearly
// empty. Keep the overlap probe for those grids and long prefixes.
constexpr int VerifyCUs = 39;
constexpr int VerifyShortContext = 6144;
constexpr int JointContext = 10240;
constexpr int ThreeCtaWave = 3 * VerifyCUs;
constexpr int FourCtaWave = 4 * VerifyCUs;

// Sample the same rows in all CTAs. A long first request followed
// by short rows should retain the original overlap decision.
CUTLASS_DEVICE bool verify_context_band(Flash_fwd_params const &p, VerifyMap map, int limit) {
    int const a = map.length[0], b = map.length[p.total_q / 2], c = map.length[p.total_q - 1];
    return min(a, min(b, c)) > VerifyShortContext && max(a, max(b, c)) <= limit + p.seqlen_q;
}

template <int Parts, int Rows>
CUTLASS_DEVICE bool prefer_joint_verify(Flash_fwd_params const &p, VerifyMap map) {
    int const ctas = gridDim.x * gridDim.y;
    if (ctas > p.total_q) return false;
    if (ctas <= FourCtaWave)
        return (Parts == 2 || p.total_q >= ThreeCtaWave) && verify_context_band(p, map, JointContext);
    // Larger grids use the separate exclusion array.
    constexpr int wave = Parts == 2 && Rows == 5 ? ThreeCtaWave : FourCtaWave;
    return ctas >= wave + wave / 2 && ctas <= 2 * wave && verify_context_band(p, map, 9216);
}

// A uniform graph-replay hint. Short contexts benefit from the dense
// bitmap. For long, low-overlap lists avoid computing masked attention
// over unrelated keys. Sampling affects work partitioning only.
template <bool Blocks, int P, int Rows>
CUTLASS_DEVICE bool verify_independent(Flash_fwd_params const &p, VerifyMap map) {
    if (map.length[0] <= VerifyShortContext) return false;
    if (p.total_q <= 72) return true;
    if (prefer_joint_verify<P, Rows>(p, map)) return false;
    // Estimate set overlap with a small bitmap of the first query.
    // Hash collisions and padding only influence scheduling. Check
    // the same two rows in every CTA, including on graph replays.
    __shared__ unsigned seen[128];
    int const t = threadIdx.x;
    seen[t] = 0;
    __syncthreads();
    auto read = [&](int row, int col) {
        auto a = p.page_table + row * p.page_table_batch_stride;
        int key = Blocks ? a[col] : a[4 * col];
        return Blocks || key < 0 ? key : key / 4;
    };
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int k = read(0, t + j * 128);
        if (k >= 0) atomicOr(seen + (k & 127), 1u << ((k >> 7) & 31));
    }
    int k = read(1, t);
    __syncthreads();
    bool hit = k >= 0 && (seen[k & 127] & (1u << ((k >> 7) & 31)));
    return __syncthreads_count(hit) < 56;
}

template <int Warps, int N, int Parts, bool Blocks, int Finish = 0, bool Wide = false,
          bool FourRows = false, int Heads = 6, int Width = 2051, bool Paged = false>
__global__ __launch_bounds__(Warps * 32) void fp8_qsa_verify(Flash_fwd_params p, VerifyMap map) {
    if constexpr (Finish > 0) {
        // Only split LSEs are needed for Verify. The first element
        // of the reserved output LSE is free to relay the probe result.
        bool const direct = p.total_q <= 72 ? map.length[0] > VerifyShortContext
                                            : *static_cast<float const *>(p.softmax_lse_ptr) != 0.f;
        if (!direct) {
            if constexpr (FourRows) {
                static_assert(Finish == 2 && Warps == 4);
                // Each warp owns three half-heads of this output row.
#pragma unroll
                for (int i = 0; i < 12; i += Warps)
                    merge_fragment<6, Finish, true>(p, blockIdx.y * 12 + i + threadIdx.x / 32,
                                                    threadIdx.x % 32);
            } else {
#pragma unroll 1
                for (int stripe = threadIdx.x / 32; stripe < 12; stripe += Warps)
                    merge_fragment<6, Finish, true>(p, blockIdx.y * 12 + stripe, threadIdx.x % 32);
            }
            return;
        }
    }
    constexpr bool Split = Parts > 1, SingleTile = false, TwoSplits = false, Fold = false,
                   AdaptiveTile = false, PackedSplits = false;
    constexpr int Stages = Warps == 1 ? 1 : 3;
    constexpr Schedule Plan = Schedule::Default;
#define QSA_FP8_TILE_VERIFY
#include "qsa/fp8_warp_tile.h"
#undef QSA_FP8_TILE_VERIFY
}

// Complete four-row groups launch two joint CTAs per group. In the
// 129..192 CTA range the last wave can dominate sparse, low-overlap
// requests. Probe for that case and keep the compact merge elsewhere.
__host__ __device__ inline bool probe_four_rows(int queries, int rows) {
    return queries % 4 == 0 && queries % 5 != 0 && rows > 256 && rows <= 384;
}

// The first 2048 selectors normally describe 512 aligned groups of four.
// Store membership by logical group, since token order differs by row.
// Use K/V staging space for the bitmap until physical slots are ready.
// Full equal-sized groups are a good fit for the joint path when
// each CTA owns half the list. Use the compact merge on that path.
__host__ __device__ inline bool adaptive_finish(int queries, int parts, int rows) {
    // With enough five-query requests, independent rows fill the grid.
    // Use the same overlap probe and finish decision in both launches.
    if (parts == 2 && probe_four_rows(queries, rows)) return true;
    if (queries == 5) return parts == 4 && rows > 128;
    return (queries == 2 || queries == 4 || queries >= 6) &&
           (parts == 4 || (queries % 4 != 0 && queries % 3 != 0));
}

template <bool Blocks, int Rows, int P, bool Tagged = false>
__global__ __launch_bounds__(128) void fp8_qsa_verify_joint(Flash_fwd_params p, VerifyMap map) {
    if (adaptive_finish(p.seqlen_q, P, p.total_q)) {
        bool direct = verify_independent<Blocks, P, Rows>(p, map);
        if (p.total_q > 72 && !(threadIdx.x | blockIdx.x | blockIdx.y))
            *static_cast<float *>(p.softmax_lse_ptr) = direct ? 1.f : 0.f;
        if (direct) return;
    }
    constexpr int N = 64, Rounds = 12 / P;
    static_assert(Rows >= 2 && Rows <= 5);
    static_assert(P == 2 || P == 4);
    constexpr int Chunk = 2048 / P;
    // Compact stripes can span 6144 positions even in a two-query group.
    constexpr int Max = Chunk * (Rows < 3 ? 3 : Rows) + N;
    __shared__ __align__(128) Byte kv[2 * N * 256], buf[2][4096];
    Byte *kt = kv, *vt = kv + N * 256;
    __shared__ __align__(16) int ids[Max];
    static_assert(!Tagged || (P == 2 && Rows == 5));
    __shared__ __align__(16) uint8_t flags[Tagged ? 1 : Max];
    __shared__ float2 exchange[2][2][32], amax[2][64], denom[2][8];
    __shared__ int totals[4 * Rounds], tail[Rows * 3], valid_blocks[Rows];
    __shared__ float scales[Rows];
    int const t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int const split = blockIdx.x;
    int base = Rows * blockIdx.y, live = Rows;
    // A group may end before its last row (e.g. 4 + 3 or 5 + 4).
    // Start every request at its own boundary, including on padded graphs.
    if constexpr (Rows >= 4) {
        int const groups = (p.seqlen_q + Rows - 1) / Rows;
        int const request = blockIdx.y / groups;
        // For Q16 both layouts have four groups per request. Switch
        // all CTAs together on replay, including the final group.
        int span = Rows;
        if constexpr (Rows == 5) {
            if (p.seqlen_q == 16 && !verify_context_band(p, map, JointContext))
                span = 4;
        }
        base = request * p.seqlen_q + blockIdx.y % groups * span;
        live = min(span, (request + 1) * p.seqlen_q - base);
    }
    int const first_row = map.row[base];
    int const req = unsigned(first_row) < unsigned(p.total_q) ? map.req[first_row] : -1;
    int const bound = p.num_pages * 64;
    auto lut = map.slots + (long long)(unsigned(req) < unsigned(map.pool) ? req : 0) * map.stride;
    auto mask = reinterpret_cast<unsigned *>(kv);
    // A five-row bitmap fits up to 196608 positions in the KV staging
    // area. Selections above this bound take the exact private path.
    constexpr int MaxWords = Rows == 5 ? 1536 : 2048;
    int last = 0;
    bool bad = unsigned(req) >= unsigned(map.pool);
    int lim[Rows], rr[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (r >= live) continue;
        int const u = map.row[base + r];
        bool const active = unsigned(u) < unsigned(p.total_q);
        rr[r] = active ? map.req[u] : -1;
        lim[r] = active ? min(map.context, max(0, map.length[u])) : 0;
        last = max(last, lim[r]);
        bad |= rr[r] != req;
    }
    // Issue compressed selector reads before clearing the membership bitmap.
    int blocks[Rows][4];
    if constexpr (Blocks) {
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r >= live) continue;
            auto a = p.page_table + (base + r) * p.page_table_batch_stride;
#pragma unroll
            for (int j = 0; j < 4; ++j) blocks[r][j] = a[t + j * 128];
        }
    }
    int const words = min(MaxWords, max(128, ((min(last, 262144) + 16383) / 16384) * 128));
    bool compact = last <= VerifyShortContext;
    // Expanded rows track a partial group before padding or the tail
    // at 2048. Compressed rows always keep the tail separate.
    if (t < Rows) valid_blocks[t] = 512;
    if (compact) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            reinterpret_cast<uint4 *>(mask)[t + j * 128] = make_uint4(0, 0, 0, 0);
    } else {
        for (int i = t; i < Rows * words; i += 128) mask[i] = 0;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        if (r >= live) continue;
        auto a = p.page_table + (base + r) * p.page_table_batch_stride;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned v;
            bool valid;
            if constexpr (Blocks) {
                int const group = blocks[r][j];
                v = unsigned(group) * 4u;
                valid = unsigned(group) < MaxWords * 32 && v + 3 < unsigned(lim[r]);
            } else {
                auto x = a + (t + j * 128) * 4;
                v = x[0];
                valid = (v & 3) == 0 && v < 4 * MaxWords * 32 && v + 3 < unsigned(lim[r]) &&
                        unsigned(x[1]) == v + 1 && unsigned(x[2]) == v + 2 && unsigned(x[3]) == v + 3;
            }
            if (valid) {
                unsigned key = v / 4;
                unsigned bit = 1u << ((key / 128) & 31);
                int off = compact ? key : r * words + (key % 128) + (key / 4096) * 128;
                bit = compact ? 1u << r : bit;
                unsigned old = atomicOr(mask + off, bit);
                bad |= bool(old & bit);
            } else if constexpr (Blocks) {
                // Negative selectors can appear anywhere. Skip holes without
                // dropping later blocks. Out-of-range blocks use private slots.
                bad |= blocks[r][j] >= 0;
            } else {
                auto x = a + (t + j * 128) * 4;
                if (x[3] < 0) {
                    if (t + j * 128 < 511 && x[4] >= 0) bad = true;
                    if (x[0] >= 0 || x[1] >= 0 || x[2] >= 0) {
                        // Any extra partial groups require the private layout.
                        int const prior = atomicCAS(valid_blocks + r, 512, t + j * 128);
                        bad |= prior != 512 || a[2048] >= 0 || a[2049] >= 0 || a[2050] >= 0;
                    }
                } else {
                    bad = true;
                }
            }
        }
    }
    // Quantize rows in parallel. Publish the scales and the swizzled rows
    // at the same barrier used to resolve invalid or duplicate groups.
    for (int i = warp; i < live; i += 4) {
        float scale = quantize<1>(p.q_ptr, base + i, reinterpret_cast<Byte *>(buf) + i * 6 * 256,
                                  nullptr, i * 6);
        // A positive normal multiplier keeps masked -inf logits intact
        // even when the supplied scale times the quantizer underflows.
        if (lane == 0) scales[i] = fmaxf(0x1p-126f, scale * p.scale_softmax);
    }
    bool const plain = __syncthreads_or(bad);
    if (t < live * 3 && !split) {
        int const r = t / 3;
        int const start = valid_blocks[r] * 4;
        int const v = Blocks ? verify_tail(p.seqused_k[base + r], t % 3)
                             : p.page_table[(base + r) * 2051 + (plain ? 2048 : start) + t % 3];
        tail[t] = unsigned(v) < unsigned(lim[r]) && unsigned(rr[r]) < unsigned(map.pool)
                      ? map.slots[(long long)rr[r] * map.stride + v]
                      : -1;
    }
    float gains[Rows];
#pragma unroll
    for (int i = 0; i < Rows; ++i) gains[i] = i < live ? scales[i] : 0.f;
    auto put = [&](int pos, int id, int bits) {
        bool valid = unsigned(id) < unsigned(bound);
        if constexpr (Tagged) {
            // Slot numbers fit in 24 bits. Gather offsets discard the mask.
            ids[pos] = valid ? int(unsigned(id) | (~unsigned(bits) << 24)) : -1;
        } else {
            ids[pos] = valid ? id : -1;
            flags[membership_index(pos)] = valid ? ~bits : 255;
        }
    };
    int n = 0;
    if (plain) {
        // Duplicates, unaligned lists and mixed requests retain multiplicity.
        // Each split then owns the same private range in all rows.
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            if (r >= live) continue;
#pragma unroll
            for (int j = 0; j < (Chunk + 127) / 128; ++j) {
                int const k = t + j * 128;
                int v;
                if constexpr (Blocks) {
                    int col = split * Chunk + k;
                    int block = p.page_table[(base + r) * 512 + col / 4];
                    v = verify_token(block, col);
                } else
                    v = p.page_table[(base + r) * 2051 + split * Chunk + k];
                int slot = unsigned(v) < unsigned(lim[r]) && unsigned(rr[r]) < unsigned(map.pool)
                               ? map.slots[(long long)rr[r] * map.stride + v]
                               : -1;
                put(r * Chunk + k, slot, 1 << r);
            }
        }
        n = Chunk * live;
    } else if (compact) {
        // All warp counts fit in shared memory. Compute the
        // ballots up front and fetch physical slots while counts are published.
        unsigned bits[Rounds], wave[Rounds];
        int slots[Rounds][4];
#pragma unroll
        for (int j = 0; j < Rounds; ++j) {
            int const u = (t + j * 128) * P + split;
            bits[j] = mask[u];
            wave[j] = __ballot_sync(0xffffffff, bits[j] != 0);
            if (lane == 0) totals[j * 4 + warp] = 4 * __popc(wave[j]);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                slots[j][k] = bits[j] ? lut[u * 4 + k] : 0;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < Rounds; ++j) {
            int pos = n + 4 * __popc(wave[j] & ((1u << lane) - 1));
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                int const count = totals[j * 4 + w];
                if (w < warp) pos += count;
                n += count;
            }
            if (bits[j]) {
#pragma unroll
                for (int k = 0; k < 4; ++k) put(pos + k, slots[j][k], bits[j]);
            }
        }
    } else {
        // For long contexts split by rank so at most ceil(Rows * 512 / P) groups
        // fall in a CTA even for a heavily clustered selection.
        auto present = [&](int j) {
            unsigned active = 0;
#pragma unroll
            for (int r = 0; r < Rows; ++r) active |= mask[r * words + j];
            return active;
        };
        int count = __popc(present(t));
        for (int j = t + 128; j < words; j += 128)
            count += __popc(present(j));
        int scan = count;
#pragma unroll
        for (int k = 1; k < 32; k *= 2) {
            int v = __shfl_up_sync(0xffffffff, scan, k);
            if (lane >= k)
                scan += v;
        }
        if (lane == 31)
            totals[warp] = scan;
        __syncthreads();
        int first = scan - count, groups = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (w < warp)
                first += totals[w];
            groups += totals[w];
        }
        int const begin = groups * split / P, end = groups * (split + 1) / P;
        n = (end - begin) * 4;
        for (int j = t; j < words && first < end; j += 128) {
            unsigned membership[Rows], alive = 0;
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                membership[r] = mask[r * words + j];
                alive |= membership[r];
            }
            if (first + __popc(alive) <= begin) {
                first += __popc(alive);
                continue;
            }
            while (alive && first < end) {
                unsigned idx = __ffs(alive) - 1;
                unsigned addr = ((j / 128) * 4096 + t + idx * 128) * 4;
                if (first >= begin) {
                    unsigned bits = 0;
#pragma unroll
                    for (int r = 0; r < Rows; ++r) bits |= ((membership[r] >> idx) & 1) << r;
                    int pos = (first - begin) * 4;
#pragma unroll
                    for (int z = 0; z < 4; ++z)
                        put(pos + z, lut[addr + z], bits);
                }
                alive &= alive - 1;
                ++first;
            }
        }
    }
    // Causal suffixes are private, even if they repeat a selected key.
    if (!split) {
        if (t < live * 3)
            put(n + t, tail[t], 1u << (t / 3));
        n += live * 3;
    }
    if (t + n < (max(1, n) + N - 1) / N * N) put(t + n, -1, 0);
    __syncthreads();
    n = max(1, n);
    compute_union<6, 5, true, true, N, Tagged ? UnionMode::TaggedVerify : UnionMode::Verify>(
        p, nullptr, 0, base, 0, live, -UnionTag - MaskedUnion - n, n, kt, vt, buf, ids, flags, exchange, amax,
        denom, 0, gains, split);
}

} // namespace warp_detail

// Keep a full wave at small batch sizes. Once enough groups are resident,
// a second wave of short splits mostly adds redundant mapping and merging.
static int verify_group(int queries) {
    // Keep complete groups when possible. Four- and five-row kernels
    // also handle the last partial group of each request.
    if (queries <= 5) return queries;
    // For nine queries, 5 + 4 reads fewer duplicate pages than 3 + 3 + 3.
    if (queries == 9 || queries % 5 == 0) return 5;
    if (queries % 3 == 0 && queries % 4 != 0) return 3;
    return 4;
}

int fp8_verify_parts(int rows, int queries) {
    // Odd counts select independent rows, including a single CTA per
    // row without a merge. Even counts select the shared bitmap path.
    if (rows <= 8) return 9;
    if (rows <= 16) return 5;
    if (rows <= 24) return 3;
    // Two-query lists have a low reuse ceiling. An unsplit wide
    // gather avoids merging a third partial wave on cold pages.
    if (queries == 2 && rows <= 72) return 1;
    if (rows <= 40 && queries != 3) return 1;
    int const group = verify_group(queries);
    int const groups = rows / queries * ((queries + group - 1) / group);
    // A 5 + 4 group has an uneven tail. Keep smaller chunks in that case.
    return groups >= 48 && queries != 9 ? 2 : 4;
}

// A split selector contains 16 tiles. Keep each split nonempty and
// issue the merge only when the query grid cannot fill a wave.
int fp8_paged_parts(int blocks, int width, int heads) {
    if (heads == 24 && width != 2048) {
        if (blocks <= 2) return 17;
        if (blocks <= 6) return 9;
        if (blocks <= 14) return 5;
        if (blocks <= 26) return 3;
        if (blocks <= 38) return 2;
        return 1;
    }
    if (width != 2048 || blocks > 24) return 1;
    if (blocks <= 3) return 16;
    if (blocks <= 9) return 4;
    return 2;
}

template<int Heads>
static void launch_paged(Flash_fwd_params const& p, warp_detail::VerifyMap map, hggcStream_t stream) {
    using namespace warp_detail;
    dim3 grid(p.h_k, p.total_q, p.num_splits);
    if (p.seqlen_k == 2051) {
        constexpr int Warps = Heads == 24 ? 4 : 8;
        auto short_rows = [&](auto mode) {
            constexpr bool Blocks = decltype(mode)::value;
            if constexpr (Heads == 24) {
                auto split = [&](auto parts) {
                    constexpr int P = decltype(parts)::value;
                    fp8_qsa_verify<8, 128, P, Blocks, 0, true, false, Heads, 2051, true>
                        <<<grid, 256, 0, stream>>>(p, map);
                    merge_small<Heads, P, true><<<2 * Heads * p.total_q, 32, 0, stream>>>(p);
                };
                switch (p.num_splits) {
                    case 17: return split(std::integral_constant<int, 17>{});
                    case 9: return split(std::integral_constant<int, 9>{});
                    case 5: return split(std::integral_constant<int, 5>{});
                    case 3: return split(std::integral_constant<int, 3>{});
                    case 2: return split(std::integral_constant<int, 2>{});
                }
            }
            // A single wave of compressed H6 rows can reuse each slot
            // for two 128-byte reads. Keep the wider gather once rows
            // spill into a second wave, especially with scattered pages.
            if constexpr (Heads == 6 && Blocks) {
                if (p.total_q <= VerifyCUs) {
                    fp8_qsa_verify<Warps, Warps * 16, 1, true, 0, false, false, Heads, 2051, true>
                        <<<grid, Warps * 32, 0, stream>>>(p, map);
                    return;
                }
            }
            fp8_qsa_verify<Warps, Warps * 16, 1, Blocks, 0, true, false, Heads, 2051, true>
                <<<grid, Warps * 32, 0, stream>>>(p, map);
        };
        if (p.seqused_k) short_rows(std::true_type{});
        else short_rows(std::false_type{});
        return;
    }
    if (p.total_q > 96) {
        // Dense grids benefit from more resident rows. One
        // H24 warp handles both MMAs. H6 uses two to overlap K and V.
        constexpr int Warps = Heads == 24 ? 1 : 2;
        fp8_qsa_verify<Warps, 32, 1, false, 0, true, false, Heads, 2048, true>
            <<<grid, Warps * 32, 0, stream>>>(p, map);
        return;
    }
    auto run = [&](auto parts) {
        constexpr int P = decltype(parts)::value;
        // A second wave of H24 rows benefits from a smaller buffer.
        // Keep the 128-token tile for H6 and independent splits.
        constexpr int Warps = Heads == 24 && P == 1 ? 4 : 8;
        fp8_qsa_verify<Warps, Warps * 16, P, false, 0, true, false, Heads, 2048, true>
            <<<grid, Warps * 32, 0, stream>>>(p, map);
        if constexpr (P > 1)
            merge_small<Heads, P, true><<<2 * Heads * p.total_q, 32, 0, stream>>>(p);
    };
    switch (p.num_splits) {
        case 1: run(std::integral_constant<int, 1>{}); break;
        case 2: run(std::integral_constant<int, 2>{}); break;
        case 4: run(std::integral_constant<int, 4>{}); break;
        case 16: run(std::integral_constant<int, 16>{}); break;
    }
}

void run_fp8_verify(Flash_fwd_params &p, int const *row, int const *req, int const *length, int const *slots,
                    int stride, int context, int pool, hggcStream_t stream, PagedOutput const *prepared) {
    using namespace warp_detail;
    VerifyMap map{req, row, length, slots, stride, context, pool};
    if (prepared) {
        // Two warps skip padded suffixes at 64-token granularity.
        // Block selectors expand four tokens per thread.
        auto select = [&](auto group) {
            auto prep = [&](auto blocks) {
                constexpr bool Blocks = decltype(blocks)::value;
                constexpr int Group = decltype(group)::value;
                constexpr int Threads = Blocks && Group != 16 ? 128 : 64;
                prepare_paged<Group, Blocks, Threads>
                    <<<dim3(p.h_k + 1, p.total_q), Threads, 0, stream>>>(
                        p, map, static_cast<Byte *>(prepared->q), prepared->scale, prepared->unit,
                        prepared->table, prepared->lengths, prepared->cu);
            };
            if (p.seqused_k) prep(std::true_type{});
            else prep(std::false_type{});
        };
        if (p.h == 6) select(std::integral_constant<int, 6>{});
        else if (p.h == 24) select(std::integral_constant<int, 12>{});
        else select(std::integral_constant<int, 16>{});
        return;
    }
    // Small independent H6 rows with tails reuse the split kernels below.
    if (p.seqlen_q == 1 && (p.h == 24 || p.seqlen_k == 2048 || p.num_splits == 1)) {
        if (p.h == 6) launch_paged<6>(p, map, stream);
        else launch_paged<24>(p, map, stream);
        return;
    }
    auto launch = [&](auto blocks) {
        constexpr bool Blocks = decltype(blocks)::value;
        auto separate = [&](auto parts) {
            constexpr int P = decltype(parts)::value;
            if constexpr (P == 1) {
                if (p.total_q > 40) {
                    fp8_qsa_verify<8, 128, 1, Blocks, 0, true><<<dim3(1, p.total_q), 256, 0, stream>>>(p, map);
                    return;
                }
            }
            // Resolve compressed slots before Q quantization on the
            // three-split path. Each CTA retains its own tile bounds.
            constexpr bool MapEarly = Blocks && P == 3;
            fp8_qsa_verify<8, 128, P, Blocks, 0, false, false, 6, 2051, MapEarly>
                <<<dim3(1, p.total_q, P), 256, 0, stream>>>(p, map);
            if constexpr (P == 9 || MapEarly)
                merge_contiguous<P, true><<<12 * p.total_q, 32, 0, stream>>>(
                    p.oaccum_ptr, p.softmax_lseaccum_ptr, p.o_ptr, nullptr, p.total_q);
            else if constexpr (P > 1)
                merge_small<6, P, true><<<12 * p.total_q, 32, 0, stream>>>(p);
        };
        auto joint = [&](auto parts) {
            constexpr int P = decltype(parts)::value;
            // Sixteen queries fit four groups either way. Filling three
            // groups of five reduces duplicate gathers across groups.
            bool const group_five = P == 4 && p.seqlen_q == 16 &&
                                    p.total_q >= ThreeCtaWave && p.total_q <= FourCtaWave;
            int const group = group_five ? 5 : verify_group(p.seqlen_q);
            bool const adaptive = adaptive_finish(p.seqlen_q, P, p.total_q);
            dim3 grid(P, p.total_q / p.seqlen_q * ((p.seqlen_q + group - 1) / group));
            switch (group) {
                case 2: fp8_qsa_verify_joint<Blocks, 2, P><<<grid, 128, 0, stream>>>(p, map); break;
                case 3: fp8_qsa_verify_joint<Blocks, 3, P><<<grid, 128, 0, stream>>>(p, map); break;
                case 4: fp8_qsa_verify_joint<Blocks, 4, P><<<grid, 128, 0, stream>>>(p, map); break;
                case 5:
                    // Packing exclusions drops the two-split tile from 69,888
                    // to 64,640 bytes. Pay the unpack cost only if the fourth
                    // resident CTA eliminates a partial wave.
                    if constexpr (P == 2) {
                        int const ctas = grid.x * grid.y;
                        if (adaptive && ctas > ThreeCtaWave && ctas <= FourCtaWave) {
                            fp8_qsa_verify_joint<Blocks, 5, P, true><<<grid, 128, 0, stream>>>(p, map);
                            break;
                        }
                    }
                    fp8_qsa_verify_joint<Blocks, 5, P><<<grid, 128, 0, stream>>>(p, map);
                    break;
            }
            if (!adaptive) {
                merge_small<6, P, true><<<12 * p.total_q, 32, 0, stream>>>(p);
                return;
            }
            dim3 finish(1, p.total_q);
            if constexpr (P == 2) {
                if (probe_four_rows(p.seqlen_q, p.total_q)) {
                    fp8_qsa_verify<4, 64, 1, Blocks, P, true, true><<<finish, 128, 0, stream>>>(p, map);
                    return;
                }
            }
            // In the low-overlap fallback, resolve compressed selectors
            // before quantizing Q. At 128 rows, long query groups share
            // enough rows per request to use the narrower gather.
            if (p.total_q <= 72 || (p.total_q > 128 && p.total_q <= 256))
                fp8_qsa_verify<8, 128, 1, Blocks, P, true, false, 6, 2051, Blocks>
                    <<<finish, 256, 0, stream>>>(p, map);
            else if (p.total_q < 128 || (Blocks && p.total_q == 128 && p.seqlen_q >= 8))
                fp8_qsa_verify<4, 64, 1, Blocks, P, false, false, 6, 2051, Blocks>
                    <<<finish, 128, 0, stream>>>(p, map);
            else
                fp8_qsa_verify<4, 64, 1, Blocks, P, true><<<finish, 128, 0, stream>>>(p, map);
        };
        switch (p.num_splits) {
            case 1: separate(std::integral_constant<int, 1>{}); break;
            case 3: separate(std::integral_constant<int, 3>{}); break;
            case 5: separate(std::integral_constant<int, 5>{}); break;
            case 9: separate(std::integral_constant<int, 9>{}); break;
            case 2: joint(std::integral_constant<int, 2>{}); break;
            case 4: joint(std::integral_constant<int, 4>{}); break;
        }
    };
    if (p.seqused_k)
        launch(std::true_type{});
    else
        launch(std::false_type{});
}

} // namespace qsa
#endif
