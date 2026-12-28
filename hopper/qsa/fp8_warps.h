// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#include "qsa/fp8_mma.h"
#include <cutlass/numeric_conversion.h>
#include <type_traits>

namespace qsa {
namespace warp_detail {
typedef unsigned qsa_v4uint __attribute__((ext_vector_type(4)));

// Match FA's V-direct pi_k/pi_n mapping using hardware b16 matrix loads
// and lane-local byte permutations, without the software b8 transpose.
// P uses permute_Cregs_fp8; the epilogue restores the permuted columns.
template <int RowStride, class Element>
CUTLASS_DEVICE qsa_v4uint qsa_fp8_load_v_direct(Element const* base) {
    static_assert(sizeof(Element) == 1 && RowStride % 16 == 0);
    auto const* row = base + (threadIdx.x % 32) * RowStride;
    uint32_t r[4];
    cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(row),
                               r[0], r[1], r[2], r[3]);
    return {__byte_perm(r[0], r[1], 0x6420u),
            __byte_perm(r[2], r[3], 0x6420u),
            __byte_perm(r[0], r[1], 0x7531u),
            __byte_perm(r[2], r[3], 0x7531u)};
}

using Byte = unsigned char;
using E4 = cutlass::float_e4m3_t;
using Atom = cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN;
constexpr int Stride = 256;

// Each CTA reads the same samples. This keeps the permutation common to
// all CTAs for a given head and works when lengths change between graph replays.
CUTLASS_DEVICE bool varied_lengths(Flash_fwd_params const& p) {
    // Two 128-position tiles of spread justify ranking this group.
    // The samples only select a schedule. Every CTA re-reads the
    // selected row's actual length, including empty and unsampled rows.
    auto const* c = p.seqused_k;
    int const last = p.total_q - 1, quarter = last / 4;
    int const a = c[0], b = c[quarter], d = c[last / 2], e = c[last - quarter], f = c[last];
    int const hi = min(p.seqlen_k, max(max(a, b), max(d, max(e, f))));
    int const lo = max(0, min(min(a, b), min(d, min(e, f))));
    return hi - lo > 2 * 128;
}

// Ranking by length pays for a broad distribution. A batch made
// mostly of full and almost empty rows can have the same range but
// still needs the wide kernel. Look for work between these extremes.
CUTLASS_DEVICE bool has_intermediate_rows(Flash_fwd_params const& p) {
    auto const* c = p.seqused_k;
    int const last = p.total_q - 1, quarter = last / 4;
    auto middle = [&](int len) {
        return len > 128 && len < p.seqlen_k - 128;
    };
    // Combine the predicates without serializing the five reads.
    return bool(int(middle(c[0])) | int(middle(c[quarter])) | int(middle(c[last / 2])) |
                int(middle(c[last - quarter])) | int(middle(c[last])));
}

// Only the short-selector path can use this dispatch. Sample valid
// positions in one request to distinguish remote pages from nearby rows.
template<int KVHeads>
CUTLASS_DEVICE bool scattered_pages(Flash_fwd_params const& p) {
    if (p.seqused_k[0] < 4) return false;
    auto const* t = p.page_table;
    return unsigned((t[0] ^ t[1]) | (t[2] ^ t[3])) >= (8u << 20) / (KVHeads * Stride);
}

// A sparse list may contain four consecutive tokens per selected block.
// Adjacent lanes then see one page even if successive blocks are far apart.
// Keep the decision uniform across both grids on every graph replay.
template<int KVHeads>
CUTLASS_DEVICE bool wide_gather(Flash_fwd_params const& p) {
    bool remote = scattered_pages<KVHeads>(p);
    if (p.num_pages > 8192 && p.seqused_k[0] > 12) {
        auto const* t = p.page_table;
        remote |= unsigned((t[0] ^ t[4]) | (t[8] ^ t[12])) >= 65536u;
    }
    return remote && !varied_lengths(p);
}

enum class Schedule {
    Default, Adaptive, Regular, Mixed, EvenLengths, UnevenLengths, Local, Scattered, Opposed
};

CUTLASS_DEVICE int row_length(Flash_fwd_params const& p, int row) {
    return min(p.seqlen_k, max(0, p.seqused_k[row]));
}

CUTLASS_DEVICE float qk_scale(Flash_fwd_params const& p, int row, int hk = 0) {
    return p.scale_softmax
        * p.q_descale_ptr[row * p.q_descale_batch_stride + hk * p.q_descale_head_stride]
        * p.k_descale_ptr[row * p.k_descale_batch_stride + hk * p.k_descale_head_stride];
}

// Missing rows sort below empty requests. The low bits break ties by input order.
template<int Width>
CUTLASS_DEVICE int ranked_key(Flash_fwd_params const& p, int src, int col) {
    int const len = src < p.total_q ? row_length(p, src) : -1;
    int key = len < 0 ? 0 : (len + 1) * Width + (Width - 1 - col);
    #pragma unroll
    for (int size = 2; size <= Width; size *= 2) {
        #pragma unroll
        for (int bit = size / 2; bit; bit >>= 1) {
            int const peer = __shfl_xor_sync(0xffffffff, key, bit);
            bool const keep_max = bool(col & bit) == bool(col & size);
            key = keep_max ? max(key, peer) : min(key, peer);
        }
    }
    return key;
}

// Long requests enter the grid first. A warp sorts one strided group
// of up to 32 lengths, with a stable tie break on the original row.
// Multiple CTAs can derive the same order without a workspace or a
// host read of the lengths. Only the selected row contributes K or V.
template<int Width>
CUTLASS_DEVICE int scheduled_row(Flash_fwd_params const& p, int pos, int& count) {
    static_assert(Width == 8 || Width == 16 || Width == 32);
    int const step = (p.total_q + Width - 1) / Width;
    int const col = threadIdx.x % Width;
    int rank = 0;
    #pragma unroll
    for (int bit = Width / 2; bit; bit >>= 1) {
        if ((rank + bit) * step <= pos) rank += bit;
    }
    int const first = pos - rank * step;
    int const key = ranked_key<Width>(p, first + col * step, col);
    int const selected = __shfl_sync(0xffffffff, key, rank);
    count = selected / Width - 1;
    return first + (Width - 1 - (selected & (Width - 1))) * step;
}

// One CTA handles one query and one KV head. QK partitions selected
// positions across warps. PV partitions the 256 output channels. In
// folded mode the same CTA also handles the other split of this head.
template<int N, int Warps, bool ByWarp, bool Full>
CUTLASS_DEVICE int gather_row(int i) {
    constexpr int Lanes = Full ? 16 : 8;
    constexpr int Rows = 32 / Lanes;
    // With warp-local K, every warp issues exactly the rows it
    // consumes in QK. Only that warp needs to finish before recycling K.
    if constexpr (ByWarp) {
        static_assert(N % (Rows * Warps) == 0);
        return (threadIdx.x / 32) * (N / Warps) + i * Rows + (threadIdx.x % 32) / Lanes;
    }
    return i * (Warps * Rows) + threadIdx.x / Lanes;
}

template<int KVHeads, int N, int Warps, bool ByWarp, bool Full, int Half = -1, bool NarrowOffset = false,
         bool SwizzledV = false, class Indices = int const*>
CUTLASS_DEVICE void gather(void const* src, Byte* dst, Indices ids, int hk, int slots,
                           int* save = nullptr, int const* cached = nullptr) {
    static_assert(Half < 0 || !Full);
    constexpr int Pitch = Half < 0 ? Stride : 128;
    int const lane = threadIdx.x % (Full ? 16 : 8);
    // A half warp can fetch a 256 B row in one issue. For localized
    // addresses, eight lanes amortize the index lookup across two copies.
    constexpr int RowsPerPass = Warps * (Full ? 2 : 4);
    constexpr int Passes = N / RowsPerPass;
    int row[Passes];
    #pragma unroll
    for (int i = 0; i < Passes; ++i) {
        int const source = gather_row<N, Warps, ByWarp, Full>(i);
        if constexpr (std::is_same_v<Indices, int>) {
            static_assert(Warps == 1 && N == 32);
            row[i] = __shfl_sync(0xffffffff, ids, source);
        } else {
            row[i] = cached ? cached[i] : ids[source];
        }
        if (save) save[i] = row[i];
    }
    auto base = static_cast<Byte const*>(src) + hk * 256 + lane * 16;
    #pragma unroll
    for (int b = 0; b < (Full ? 1 : 2); ++b) {
        if constexpr (Half >= 0) { if (b != Half) continue; }
        #pragma unroll
        for (int i = 0; i < Passes; ++i) {
            int const n = gather_row<N, Warps, ByWarp, Full>(i);
            bool const valid = unsigned(row[i]) < unsigned(slots);
            // The single-buffer gather is limited to 4096 physical pages. The byte
            // offset of a validated slot fits in 32 bits on this path.
            static_assert(!NarrowOffset || KVHeads <= 4);
            auto ptr = base + (NarrowOffset ? int64_t(unsigned(valid ? row[i] : 0) * (KVHeads * Stride))
                                     : int64_t(valid ? row[i] : 0) * (KVHeads * Stride));
            cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                *reinterpret_cast<cute::uint128_t const*>(ptr + b * 128),
                *reinterpret_cast<cute::uint128_t*>(
                    SwizzledV ? dst + (b * 2 + lane / 4) * N * 64 + n * 64 + (((n / 2) & 3) ^ (lane % 4)) * 16
                              : dst + n * Pitch + (Half < 0 ? b * 128 : 0) + (lane ^ (n & 7)) * 16), valid);
        }
    }
    // The low and high halves of K form one async group.
    if constexpr (Half != 0) cute::cp_async_fence();
}

CUTLASS_DEVICE void qk_mma(float* c, unsigned const* a, Byte const* ptr) {
    unsigned b[4];
    cute::PPU_U32x4_LDSM_N::copy(*reinterpret_cast<cute::uint128_t const*>(ptr),
                                b[0], b[1], b[2], b[3]);
    Atom::fma(c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7],
              a[0],a[1],a[2],a[3], b[0],b[1],b[2],b[3],
              c[0],c[1],c[2],c[3],c[4],c[5],c[6],c[7]);
}

template<int Pitch = Stride>
CUTLASS_DEVICE void qk(float* c, unsigned const* a, Byte const* k, int kt) {
    int const lane = threadIdx.x % 32;
    auto ptr = k + ((lane & 7) + (lane >> 4) * 8) * Pitch
        + ((2 * kt + ((lane >> 3) & 1)) ^ (lane & 7)) * 16;
    qk_mma(c, a, ptr);
}

// Only accumulate inside a short chain of FP8 products. The running
// output and softmax denominator stay in FP32 between chains.
CUTLASS_DEVICE void pv_mma(float* d, uint4 a, qsa_v4uint b) {
    Atom::fma(d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],
              a.x,a.y,a.z,a.w, b[0],b[1],b[2],b[3],
              d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7]);
}

// Four E4M3 +1 values per word. Sum the same rounded probabilities used by PV.
CUTLASS_DEVICE void sum_mma(float* d, uint4 p) {
    constexpr unsigned one = 0x38383838u;
    pv_mma(d, p, qsa_v4uint{one, one, one, one});
}

struct PairWeights {
    float a, b, inv, lse;
};

CUTLASS_DEVICE PairWeights pair_weights(float l0, float l1) {
    // A nonempty pair has a unit weight. With two empty splits both
    // weights are zero and the final log-sum-exp is negative infinity.
    float const mx = fmaxf(l0, l1);
    float const safe = fmaxf(mx, -3.402823466e38f);
    float const a = exp2f((l0 - safe) * float(M_LOG2E));
    float const b = exp2f((l1 - safe) * float(M_LOG2E));
    float const sum = fmaxf(a + b, 1.f);
    return {a, b, __fdividef(1.f, sum), mx + logf(sum)};
}

// FP8 PV fragments alternate the two row halves every two registers.
// Apply the online correction only to the first partial of each tile.
CUTLASS_DEVICE void merge_pv(float* acc, float const* partial, float const* alpha, bool first = true) {
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        acc[j] = first ? __fmaf_rn(acc[j], alpha[(j >> 1) & 1], partial[j])
                       : __fadd_rn(acc[j], partial[j]);
}

CUTLASS_DEVICE uint2 combine_values(float4 v0, float4 v1, PairWeights const& w) {
    cutlass::Array<cutlass::bfloat16_t, 4> y;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float const x0 = reinterpret_cast<float const*>(&v0)[j];
        float const x1 = reinterpret_cast<float const*>(&v1)[j];
        // Match the component-wise rounding of merge_small on PPU0015.
        float const left = __fmul_rn(w.a, x0);
        float const val = j == 3 ? __fadd_rn(left, __fmul_rn(w.b, x1))
                                 : __fmaf_rn(w.b, x1, left);
        y[j] = cutlass::bfloat16_t(val * w.inv);
    }
    return *reinterpret_cast<uint2 const*>(&y);
}

// This grid has at least twelve CTAs per CU. Cover the
// intervening eighths too, to detect batches of short and full rows.
CUTLASS_DEVICE bool varied_warp_lengths(Flash_fwd_params const& p) {
    auto const* c = p.seqused_k;
    int const last = p.total_q - 1, eighth = last / 8;
    int const a = c[eighth], b = c[3 * eighth];
    int const d = c[last - 3 * eighth], e = c[last - eighth];
    int const hi = min(p.seqlen_k, max(max(a, b), max(d, e)));
    int const lo = max(0, min(min(a, b), min(d, e)));
    return bool(int(varied_lengths(p)) | int(hi - lo > 2 * 128));
}

// The caller owns the async group and the lifetime of the shared Q tile.
template<int Heads, int QueryRows, int Warps>
CUTLASS_DEVICE void stage_query(Flash_fwd_params const& p, int row, int hk, Byte* buf) {
    constexpr int Group = PrefixLayout<Heads>::Group;
    #pragma unroll
    for (int i = 0; i < QueryRows * 16; i += Warps * 32) {
        int const z = i + threadIdx.x;
        if constexpr (QueryRows * 16 % (Warps * 32) != 0) {
            if (z >= QueryRows * 16) continue;
        }
        int const rr = z / 16, cc = z % 16;
        int const head = hk * Group + rr % Group;
        auto src = static_cast<Byte const*>(p.q_ptr) + (row * Heads + head) * Stride + cc * 16;
        auto dst = buf + rr * Stride + ((rr & 7) ^ cc) * 16;
        cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>::copy(
            *reinterpret_cast<cute::uint128_t const*>(src),
            *reinterpret_cast<cute::uint128_t*>(dst));
    }
}

template<int QueryRows>
CUTLASS_DEVICE void read_query(Byte const* buf, unsigned (&q)[8][4]) {
    int const lane = threadIdx.x % 32;
    // The 8-row and 16-byte halves are exchanged relative to B in qk().
    // Rows beyond Group are padding. Map any absent row to the same bank
    // in the first eight so every lane has a valid matrix load address.
    int const rr = (lane % 16) < QueryRows ? lane % 16 : lane % 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        auto ptr = buf + rr * Stride + ((2 * i + lane / 16) ^ (lane & 7)) * 16;
        cute::PPU_U32x4_LDSM_N::copy(*reinterpret_cast<cute::uint128_t const*>(ptr),
                                    q[i][0], q[i][1], q[i][2], q[i][3]);
    }
}

CUTLASS_DEVICE float max_four_lanes(float x) {
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
    return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
}

template<int RowHalves, int ScoreAtoms>
CUTLASS_DEVICE float2 mask_scores(float (&s)[ScoreAtoms][8], bool const (&valid)[ScoreAtoms][4],
                                  float const* m, float scale) {
    float2 local_max = {};
    // A lane covers two rows and four columns per 16x16 score atom.
    #pragma unroll
    for (int h = 0; h < RowHalves; ++h) {
        float mx = m[h];
        #pragma unroll
        for (int n = 0; n < ScoreAtoms; ++n) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float& x = s[n][2*h + (j >> 1)*4 + (j & 1)];
                x = valid[n][j] ? x * scale : -INFINITY;
                mx = fmaxf(mx, x);
            }
        }
        mx = max_four_lanes(mx);
        if (h == 0) local_max.x = mx;
        else local_max.y = mx;
    }
    return local_max;
}

// Warp subtracts the maximum after scaling. Union folds it into a per-row
// bias. Preserve both rounding orders and use the same FP8 values for PV and P*1.
template<bool Union>
CUTLASS_DEVICE unsigned pack_probability(float const* scores, float scale, float offset) {
    unsigned word = 0;
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        cutlass::Array<float, 2> p2;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float const x = scores[pair * 4 + j];
            p2[j] = exp2f(Union ? x * scale + offset : (x - offset) * scale + 8.f);
        }
        auto const a = cutlass::NumericArrayConverter<E4, float, 2>::convert(p2);
        word |= unsigned(*reinterpret_cast<uint16_t const*>(&a)) << (pair * 16);
    }
    return word;
}

template<int RowHalves, int ScoreAtoms, class Packed>
CUTLASS_DEVICE void update_softmax(float2 local_max, float const (&s)[ScoreAtoms][8],
                                   float* m, float* sums, float* alpha, Packed& packed) {
    auto words = reinterpret_cast<unsigned*>(&packed);
    #pragma unroll
    for (int h = 0; h < RowHalves; ++h) {
        float const mx = h == 0 ? local_max.x : local_max.y;
        float const safe = mx == -INFINITY ? 0.f : mx;
        float const rescale = exp2f((m[h] - safe) * float(M_LOG2E));
        sums[h] *= rescale;
        m[h] = mx;
        #pragma unroll
        for (int n = 0; n < ScoreAtoms; ++n)
            words[2*n + h] = pack_probability<false>(s[n] + 2*h, float(M_LOG2E), safe);
        alpha[h] = rescale;
    }
}

CUTLASS_DEVICE float4 scaled_output(float const* acc, int h, float factor) {
    float4 val;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        reinterpret_cast<float*>(&val)[j] = acc[2*h + (j & 1)*4 + (j >> 1)] * factor;
    return val;
}

CUTLASS_DEVICE void store_output4(cutlass::bfloat16_t* dst, float4 val, PairWeights const* prefix = nullptr,
                                   uint2 const* prior = nullptr) {
    cutlass::Array<cutlass::bfloat16_t, 4> y;
    if (prefix) {
        *reinterpret_cast<uint2*>(&y) = prior ? *prior : *reinterpret_cast<uint2 const*>(dst);
        float4 front;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            reinterpret_cast<float*>(&front)[j] = float(y[j]);
        *reinterpret_cast<uint2*>(dst) = combine_values(front, val, *prefix);
        return;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        y[j] = cutlass::bfloat16_t(reinterpret_cast<float*>(&val)[j]);
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2 const*>(&y);
}

template<int Heads, bool Split, int Warps, int N, int Stages = 2, bool SingleTile = false,
         bool TwoSplits = false, bool Fold = false, bool PackedSplits = false,
         Schedule Plan = Schedule::Default>
__global__ __launch_bounds__(Warps * 32) void fp8_qsa_warp_forward(Flash_fwd_params p) {
    constexpr bool AdaptiveTile = false;
#include "qsa/fp8_warp_tile.h"
}

// A 128-token scattered tile fits twice per CU. Keep one resident
// wave for both heads and advance each CTA through its own rows.
// Local requests then pay for only one wave of the page check.
template <int Heads, int N = 128>
__global__ __launch_bounds__(256) void scattered_rows(Flash_fwd_params p) {
    if (!wide_gather<2>(p)) return;
    constexpr int Warps = 8, Stages = 3;
    constexpr Schedule Plan = Schedule::Scattered;
    constexpr bool Split = false, AdaptiveTile = false, SingleTile = false, TwoSplits = false,
                   Fold = false, PackedSplits = false;
    int const head = blockIdx.x;
    for (int member = blockIdx.y; member < p.total_q; member += gridDim.y) {
#define QSA_FP8_TILE_GROUP
#include "qsa/fp8_warp_tile.h"
#undef QSA_FP8_TILE_GROUP
        // All warps must finish reading V before the next row reuses it.
        __syncthreads();
    }
}

// Tiles selected at run time share a single 128-byte-aligned TSM arena.
// For the static paths the compiler keeps the original per-tile allocations.
template<int Warps, int N, int Stages, Schedule Plan, int ArenaBytes>
CUTLASS_DEVICE void run_tile(Flash_fwd_params p, Byte (&arena)[ArenaBytes]) {
    static_assert((Warps == 2 && N == 32 && Stages == 2) ||
                  (Warps == 1 && N == 32 && Stages == 2) ||
                  (Warps == 4 && ((N == 64 && Stages == 3) || (N == 128 && Stages == 2))));
    constexpr int Heads = 24;
    constexpr bool AdaptiveTile = true;
    constexpr bool Split = false, SingleTile = false, TwoSplits = false;
    constexpr bool Fold = false, PackedSplits = false;
#define QSA_FP8_TILE_ARENA
#include "qsa/fp8_warp_tile.h"
#undef QSA_FP8_TILE_ARENA
}

// The sampled predicates are uniform over the grid, including graph replays.
// Each branch computes exactly one output for this (request, KV head).
static __global__ __launch_bounds__(128) void adaptive_single(Flash_fwd_params p) {
    // Each candidate checks its final scratch offset against this size.
    __shared__ __align__(128) Byte arena[86528];
    // Keep the three-slot 64-position ring on regular rows. On a
    // broad length distribution, rank rows and prefetch K by halves.
    // Test length spread first so the regular path falls through.
    if (varied_lengths(p) || scattered_pages<2>(p)) {
        if (scattered_pages<2>(p)) {
            run_tile<4, 64, 3, Schedule::Scattered>(p, arena);
        } else {
            run_tile<4, 128, 2, Schedule::Mixed>(p, arena);
        }
    } else {
        run_tile<4, 64, 3, Schedule::Local>(p, arena);
    }
}

// At around 13 head tiles per CU use the same grid for both
// distributions. Uneven requests benefit from two cooperating warps.
// For full rows let one warp own both MMAs and pipeline K and V in
// separate buffers. The second warp exits before any warp-local sync.
static __global__ __launch_bounds__(64) void adaptive_warp(Flash_fwd_params p) {
    if (p.num_pages > 8192 && wide_gather<2>(p)) return;
    __shared__ __align__(128) Byte arena[20096];
    if (varied_warp_lengths(p) && !scattered_pages<2>(p)) {
        run_tile<2, 32, 2, Schedule::Mixed>(p, arena);
    } else {
        if (threadIdx.x >= 32) return;
        run_tile<1, 32, 2, Schedule::Default>(p, arena);
    }
}

// For small static splits, one warp owns a full 128-channel output segment.
// Broadcast loads of LSE are overlapped with independent vector partials.
template<int Heads, int Parts, bool OutputOnly = false>
CUTLASS_DEVICE void merge_fragment(Flash_fwd_params p, int x, int lane) {
    // Output-only Verify uses adjacent warps for the two halves of a head.
    int const index = OutputOnly ? x / 2 : x;
    int const row = index / Heads, head = index % Heads;
    int const col = (OutputOnly ? x % 2 : blockIdx.y) * 128 + lane * 4;
    auto src = static_cast<float const*>(p.oaccum_ptr)
        + head * p.oaccum_head_stride + row * p.oaccum_row_stride + col;
    auto lse = static_cast<float const*>(p.softmax_lseaccum_ptr) + head * p.lseaccum_head_stride + row;
    float4 val[Parts];
    float logs[Parts];
    #pragma unroll
    for (int i = 0; i < Parts; ++i) {
        val[i] = *reinterpret_cast<float4 const*>(src + i * p.oaccum_split_stride);
        logs[i] = lse[i * p.lseaccum_split_stride];
    }
    float mx = -INFINITY;
    #pragma unroll
    for (int i = 0; i < Parts; ++i) mx = fmaxf(mx, logs[i]);
    float const safe = mx == -INFINITY ? 0.f : mx;
    float4 acc = {0.f,0.f,0.f,0.f};
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < Parts; ++i) {
        float const weight = exp2f((logs[i] - safe) * float(M_LOG2E));
        sum += weight;
        acc.x += weight * val[i].x;
        acc.y += weight * val[i].y;
        acc.z += weight * val[i].z;
        acc.w += weight * val[i].w;
    }
    float const inv = sum > 0 ? 1.f / sum : 0.f;
    if (!OutputOnly && col == 0)
        static_cast<float*>(p.softmax_lse_ptr)[head * p.total_q + row] =
            sum > 0 ? mx + logf(sum) : -INFINITY;
    cutlass::Array<cutlass::bfloat16_t,4> out;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        out[j] = cutlass::bfloat16_t(reinterpret_cast<float*>(&acc)[j] * inv);
    auto dst = static_cast<cutlass::bfloat16_t*>(p.o_ptr) + (row * Heads + head) * 256 + col;
    *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<uint2 const*>(&out);
}

template<int Heads, int Parts, bool OutputOnly = false>
__global__ __launch_bounds__(32) void merge_small(Flash_fwd_params p) {
    merge_fragment<Heads, Parts, OutputOnly>(p, blockIdx.x, threadIdx.x);
}

// Small H6 grids spend a significant fraction of their time launching
// the reduction. Pass just the four buffers and use the contiguous strides.
// Reuse the same fragment to keep the FP32 accumulation order unchanged.
template<int Parts, bool OutputOnly>
__global__ __launch_bounds__(32) void merge_contiguous(
        void* partials, void* logs, void* out, void* lse, int rows) {
    Flash_fwd_params p{};
    p.oaccum_ptr = partials;
    p.softmax_lseaccum_ptr = logs;
    p.o_ptr = out;
    p.softmax_lse_ptr = lse;
    p.total_q = OutputOnly ? rows : 1;
    p.oaccum_row_stride = 256;
    p.oaccum_head_stride = p.total_q * 256;
    p.oaccum_split_stride = 6 * p.oaccum_head_stride;
    p.lseaccum_head_stride = p.total_q;
    p.lseaccum_split_stride = 6 * p.total_q;
    merge_fragment<6, Parts, OutputOnly>(p, blockIdx.x, threadIdx.x);
}

// One CTA owns one (row, head). Two warps read the full pair of
// normalized FP32 partials. Keep the launch arguments and offsets small.
template<int Heads>
__global__ __launch_bounds__(64) void merge_two(
        float const* __restrict__ values, float const* __restrict__ logs,
        cutlass::bfloat16_t* __restrict__ out, float* __restrict__ final_lse,
        int rows) {
    int const row = blockIdx.y, head = blockIdx.x, lane = threadIdx.x;
    int const h = head * rows + row;
    int const h2 = h + Heads * rows;
    float const l0 = logs[h], l1 = logs[h2];
    float4 const v0 = reinterpret_cast<float4 const*>(values)[h * 64 + lane];
    float4 const v1 = reinterpret_cast<float4 const*>(values)[h2 * 64 + lane];

    PairWeights const weights = pair_weights(l0, l1);
    if (lane == 0) final_lse[h] = weights.lse;
    reinterpret_cast<uint2*>(out)[(row * Heads + head) * 64 + lane] =
        combine_values(v0, v1, weights);
}

// The main kernel and the merge must make the same decision. "blocks"
// counts the unmerged grid. Folding one pair halves its block count.
// Favor complete waves on PPU0015. A partially filled wave can instead
// benefit from scheduling the halves independently on irregular rows.
inline int folded_warps(Flash_fwd_params const& p) {
    if (p.num_splits != 2 || !qsa_fp8_short_selector(p) || p.num_sm <= 0 ||
        p.seqused_q || p.tile_count_semaphore || p.num_splits_dynamic_ptr) return 0;
    int const blocks = 2 * p.h_k * p.total_q, sm = p.num_sm;
    if (p.h == 24) {
        // Keep independent splits until the four-CTA wave is 90% full.
        if ((5 * blocks > 18 * sm && blocks <= 4 * sm) ||
            (blocks > 7 * sm && blocks <= 8 * sm) ||
            blocks > 14 * sm) return 8;
    } else if (p.h == 6) {
        // Eight warps can consume the two partitions in one CTA on
        // the second and fourth full waves. At eight waves favor four
        // warps again so that the tail has more resident CTAs.
        if ((2 * blocks > 7 * sm && blocks <= 4 * sm) ||
            (blocks > 7 * sm && blocks <= 8 * sm)) return 8;
        // Two slots and a local FP32 partial use 42,112 B for H6.
        // This keeps up to six folded CTAs resident by TSM capacity.
        if ((blocks > 8 * sm && blocks <= 12 * sm) ||
            (blocks > 14 * sm && blocks <= 16 * sm)) return 4;
    }
    return 0;
}

template<int Heads>
inline bool launch_merge_for(Flash_fwd_params const& p, hggcStream_t stream) {
    if (folded_warps(p)) return true;
    // The compact path expects contiguous [splits, Heads, rows, 256] and
    // [splits, Heads, rows] partials. grid.y and all element offsets must fit.
    int const rows = p.total_q;
    bool const single = Heads == 6 && p.num_splits == 17 && rows == 1;
    if ((p.num_splits == 2 || single) && rows > 0 && rows <= 65535 &&
        p.oaccum_row_stride == 256 && p.oaccum_head_stride == rows * 256 &&
        p.oaccum_split_stride == Heads * rows * 256 && p.lseaccum_head_stride == rows &&
        p.lseaccum_split_stride == Heads * rows) {
        if (single) {
            merge_contiguous<17, false><<<dim3(6, 2), 32, 0, stream>>>(
                p.oaccum_ptr, p.softmax_lseaccum_ptr, p.o_ptr, p.softmax_lse_ptr, rows);
            return true;
        }
        merge_two<Heads><<<dim3(Heads, rows), 64, 0, stream>>>(
            static_cast<float const*>(p.oaccum_ptr),
            static_cast<float const*>(p.softmax_lseaccum_ptr),
            static_cast<cutlass::bfloat16_t*>(p.o_ptr),
            static_cast<float*>(p.softmax_lse_ptr), rows);
        return true;
    }
    dim3 grid(p.total_q * Heads, 2);
    switch (p.num_splits) {
        case 2: merge_small<Heads, 2><<<grid, 32, 0, stream>>>(p); return true;
        case 3: merge_small<Heads, 3><<<grid, 32, 0, stream>>>(p); return true;
        case 4: merge_small<Heads, 4><<<grid, 32, 0, stream>>>(p); return true;
        case 5: merge_small<Heads, 5><<<grid, 32, 0, stream>>>(p); return true;
        case 6: merge_small<Heads, 6><<<grid, 32, 0, stream>>>(p); return true;
        case 9: merge_small<Heads, 9><<<grid, 32, 0, stream>>>(p); return true;
        case 17: merge_small<Heads, 17><<<grid, 32, 0, stream>>>(p); return true;
        default: return false;
    }
}

inline bool launch_merge(Flash_fwd_params const& p, hggcStream_t stream) {
    if (p.h == 8) return launch_merge_for<8>(p, stream);
    if (p.h == 12) return launch_merge_for<12>(p, stream);
    return p.h == 6 ? launch_merge_for<6>(p, stream) : launch_merge_for<24>(p, stream);
}

// Reorder just one row of physical positions, retaining every occurrence.
// Adjacent CTAs tend to visit the same subset of KV lines concurrently.
// Each thread owns a column of the histogram, including its scatter ranks.
// Counter pairs in the two halfwords of a word can be scanned together:
// no count or offset exceeds 2048. No atomics or inter-CTA communication.
template<int Threads, int Shift, int Capacity, int Pairs, int Bytes, bool InPlace = false, class Live, class Load, class Store>
CUTLASS_DEVICE void group_slots(Byte* storage, Live live, Load load, Store store) {
    static_assert(Capacity % Threads == 0 && Capacity <= 4096);
    static_assert(Pairs == 16 || Pairs == 32);
    constexpr int Items = Capacity / Threads;
    constexpr int Pad = Threads == 128 ? 2 : 1;
    constexpr int W = Threads / 32;
    constexpr int Words = Threads * Pairs;
    static_assert((Words + Words / 32 * Pad + W) * sizeof(unsigned) <= Bytes);
    auto barrier = []() {
        if constexpr (Threads == 32) __syncwarp();
        else __syncthreads();
    };
    auto scratch = reinterpret_cast<unsigned*>(storage);
    // Two independent warp lists can share a CTA. Each warp supplies
    // its own storage and all warps follow the same barrier sequence.
    int const tid = Threads == 32 ? threadIdx.x % 32 : threadIdx.x;
    int const lane = tid % 32, warp = tid / 32;
    // Pad each 32-word chunk to avoid a 32-way conflict during the scan.
    auto pos = [](int j) { return j + (j >> 5) * Pad; };
    unsigned* totals = scratch + pos(Words);
    // Slots in one page are adjacent. Use page bits so CTAs in the
    // same wave tend to touch the same pages at about the same time.
    auto digit = [](int slot) { return int((unsigned(slot) >> Shift) & (2 * Pairs - 1)); };
    int keys[Items];
    unsigned dest[Items];
    constexpr bool ByteRank = Capacity >= 3072;
    // Keep ranks out of registers for 3072- and 4096-slot pairs. One byte
    // per entry is enough for a thread-local rank among Items values.
    constexpr int RankOffset = 8704;
    static_assert(!ByteRank || ((Words + Words / 32 * Pad + W) * sizeof(unsigned) <= RankOffset
                                && Items < 256 && RankOffset + Capacity <= Bytes));
    auto ranks = ByteRank ? storage + RankOffset : nullptr;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int const j = tid + i * Threads;
        keys[i] = live(j) ? load(j) : -1;
    }
    #pragma unroll
    for (int b = 0; b < Pairs; ++b)
        scratch[pos(b * Threads + tid)] = 0;
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int const bin = digit(keys[i]);
        int const j = pos((bin % Pairs) * Threads + tid);
        unsigned const v = scratch[j];
        unsigned const add = bin >= Pairs ? 65536u : 1u;
        scratch[j] = v + (live(tid + i * Threads) ? add : 0);
        // Keep the local rank packed until the bucket prefix is known.
        if constexpr (ByteRank) ranks[tid + i * Threads] = (v >> (bin >= Pairs ? 16 : 0)) & 255;
        else dest[i] = v;
    }
    barrier();
    // Scan contiguous chunks, then add the prefixes of the other
    // chunks and the total number of slots in the lower half of the buckets.
    unsigned sum = 0;
    unsigned pref[Pairs];
    #pragma unroll
    for (int i = 0; i < Pairs; ++i) {
        // The long H6 gather reuses each counter for its own exclusive
        // prefix, freeing the registers otherwise held across the warp scan.
        int const j = pos(tid * Pairs + i);
        if constexpr (InPlace) {
            unsigned x = scratch[j];
            scratch[j] = sum;
            sum += x;
        } else {
            pref[i] = sum;
            sum += scratch[j];
        }
    }
    unsigned inclusive = sum;
    #pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        unsigned const v = __shfl_up_sync(0xffffffff, inclusive, step);
        if (lane >= step) inclusive += v;
    }
    if (lane == 31) totals[warp] = inclusive;
    barrier();
    unsigned run = inclusive - sum, all = 0;
    #pragma unroll
    for (int w = 0; w < W; ++w) {
        unsigned n = totals[w];
        if (w < warp) run += n;
        all += n;
    }
    run += all << 16;
    #pragma unroll
    for (int i = 0; i < Pairs; ++i)
        if constexpr (InPlace) scratch[pos(tid * Pairs + i)] += run;
        else scratch[pos(tid * Pairs + i)] = run + pref[i];
    barrier();
    #pragma unroll
    for (int i = 0; i < Items; ++i) {
        int const bin = digit(keys[i]);
        unsigned const v = scratch[pos((bin % Pairs) * Threads + tid)];
        if constexpr (ByteRank) {
            int const j = tid + i * Threads;
            unsigned const dst = ranks[j] + ((v >> (bin >= Pairs ? 16 : 0)) & 65535);
            if (live(j)) store(j, dst, keys[i]);
        } else {
            dest[i] = ((dest[i] + v) >> (bin >= Pairs ? 16 : 0)) & 65535;
        }
    }
    #pragma unroll
    for (int i = 0; i < Items; ++i)
        if (!ByteRank && live(tid + i * Threads))
            store(tid + i * Threads, dest[i], keys[i]);
    barrier();
}

template<int Threads, int Shift, int Capacity, int Pairs, bool InPlace, int Bytes, int Banks>
CUTLASS_DEVICE void group_prefill_slots(int const* input, int count, int* output,
                                        Byte (&storage)[Banks][Bytes]) {
    group_slots<Threads, Shift, Capacity, Pairs, Banks * Bytes, InPlace>(
        storage[0], [&](int j) { return j < count; }, [&](int j) { return input[j]; },
        [&](int, int dst, int slot) { output[dst] = slot; });
}

// Each CTA owns one query and KV head. For H6 specialize the loop for
// streaming or grouped indices.
template<int Heads, bool Stream, bool InPlace = false, bool TuneBuckets = false, bool SharedPrefix = false,
         bool Shifted = false, int Bytes, class Exchange, int Banks>
CUTLASS_DEVICE void prefill_row(Flash_fwd_params const& p, int row, int hk, int count,
                                int prefix, bool reorder, Byte (&kv)[Banks][Bytes], Exchange& exchange,
                                int* ids, Byte* scratch, int lead = 0) {
    constexpr bool ReuseKV = Banks == 1;
    constexpr int KVHeads = PrefixLayout<Heads>::KV;
    // The union fallback normally uses two warps, except on short H6 grids.
    constexpr int Warps = Bytes / (Stride * 16);
    static_assert(Warps == 2 || (Heads == 6 && Warps == 4));
    constexpr int N = Warps * 16;
    constexpr int Chain = N / 32;
    constexpr int Group = Heads / KVHeads;
    constexpr int QueryRows = PrefixLayout<Heads>::QueryRows;
    static_assert(QueryRows * 16 % (Warps * 32) == 0);
    constexpr int RowHalves = Group <= 8 ? 1 : 2;
    constexpr int OutAtoms = 256 / (Warps * 16);
    constexpr int Rows = N / (Warps * 4);
    static_assert(Chain * OutAtoms == 8);
    using Packed = uint2;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    constexpr bool SwizzledV = (Heads == 24 || SharedPrefix) && Warps == 2;
#else
    constexpr bool SwizzledV = false;
#endif
    // The streaming prefix grids limit the pool to 2^23 slots per KV head.
    constexpr bool Narrow = ReuseKV || (Heads == 24 && Stream) || SharedPrefix;
    static_assert(Bytes == N * Stride + (ReuseKV ? 512 : 0));
    static_assert(Warps * 32 * sizeof(Packed) <= QueryRows * Stride);
    auto prob = reinterpret_cast<Packed*>(scratch);
    int const warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int const r = lane / 4, c = lane % 4;
    int const tiles = (count + N - 1) / N;
    int const* table = p.page_table + row * p.page_table_batch_stride + prefix;
    int const slots = p.num_pages * (SharedPrefix ? p.page_size : 64);
    float const scale = qk_scale(p, row, hk);
    float const vs = p.v_descale_ptr[row * p.v_descale_batch_stride + hk * p.v_descale_head_stride];

    if constexpr (!Stream) {
        if (reorder) {
            // KV storage is free until the first gather. The final barrier
            // in group_prefill_slots also publishes the padded tail.
            constexpr int Shift = Heads == 24 || (!ReuseKV && Warps == 2) ? 8
                                : TuneBuckets ? 4 : 6;
            int const n = min(count, 2048);
            if (count > 2048 && threadIdx.x < count - 2048)
                ids[2048 + threadIdx.x] = table[2048 + threadIdx.x];
            if (threadIdx.x < N && count % N && threadIdx.x >= count % N)
                ids[(count / N) * N + threadIdx.x] = -1;
            // Small H24 maps occupy at most 32 of the 256-slot buckets.
            // For a dispersed H6 map, group by 16-slot runs within a page.
            constexpr int Pairs = TuneBuckets && Heads == 24 ? 16 : 32;
            // Bound the work and register dependencies on short lists.
            // A shared prefix can leave a tail just above 512 slots.
            // Use fewer buckets and reserve room for the partial last tile.
            if (Heads == 24 && prefix && n <= 576)
                group_prefill_slots<Warps * 32, 8, (Warps == 2 ? 576 : 640), 16, InPlace>(table, n, ids, kv);
            else if (n <= 512)
                group_prefill_slots<Warps * 32, Shift, 512, Pairs, InPlace>(table, n, ids, kv);
            else if (n <= 1024)
                group_prefill_slots<Warps * 32, Shift, 1024, Pairs, InPlace>(table, n, ids, kv);
            else if (n <= 1536)
                group_prefill_slots<Warps * 32, Shift, 1536, Pairs, InPlace>(table, n, ids, kv);
            else
                group_prefill_slots<Warps * 32, Shift, 2048, Pairs, InPlace>(table, n, ids, kv);
        } else if constexpr (Heads == 24) {
            for (int k = threadIdx.x; k < tiles * N; k += Warps * 32)
                ids[k] = k < count ? table[k] : -1;
            __syncthreads();
        }
    }
    // Stream ordered rows through a four-tile ring. The warp that
    // consumes the IDs enqueues its own copies in the preceding K group.
    // The residual list concatenates [0, lead) and [lead + prefix, end).
    // table already points past prefix, so only the first span needs adjustment.
    auto residual = [&](int i) { return i - (Shifted && i < lead ? prefix : 0); };
    auto prefetch_ids = [&](int tile) {
        if constexpr (Stream) {
            int const i = warp * 16 + lane;
            if (tile >= 0 && lane < 16)
                cute::PPU_CP_ASYNC_CACHEALWAYS<int>::copy(table[residual(tile * N + i)], ids[(tile & 3) * N + i]);
        }
    };
    auto indices = [&](int tile) {
        if constexpr (Stream) return ids + (tile & 3) * N;
        else return ids + max(0, tile) * N;
    };
    unsigned q[8][4];
    // Load the normalized prefix while its tiles are still hot. Each
    // lane both reads and publishes its own four BF16 output elements.
    constexpr bool Prefetch = (Heads == 24 && Stream) || SharedPrefix;
    uint2 front[RowHalves][OutAtoms];
    if constexpr (Prefetch) {
        if (prefix) {
            auto base = static_cast<uint2 const*>(p.o_ptr) + (row * Heads + hk * Group) * 64;
            #pragma unroll
            for (int h = 0; h < RowHalves; ++h) {
                if (r + h * 8 >= Group) continue;
                #pragma unroll
                for (int n = 0; n < OutAtoms; ++n)
                    front[h][n] = base[(r + h * 8) * 64 + (warp * OutAtoms + n) * 4 + c];
            }
        }
    }
    float prior[2] = {};
    auto read_prefix = [&]() {
        if (prefix) {
            #pragma unroll
            for (int h = 0; h < RowHalves; ++h) {
                if (r + h * 8 < Group)
                    prior[h] = static_cast<float*>(p.softmax_lse_ptr)[(hk * Group + r + h * 8) * p.total_q + row];
            }
        }
    };
    if constexpr (Prefetch) read_prefix();
    if (tiles > 0) {
        // Stage Q once. The maxima barrier frees its storage for P.
        stage_query<Heads, QueryRows, Warps>(p, row, hk, scratch);
        cute::cp_async_fence();
        if constexpr (Stream) {
            if (threadIdx.x < N) {
                int const col = (tiles - 1) * N + threadIdx.x;
                ids[((tiles - 1) & 3) * N + threadIdx.x] = col < count ? table[residual(col)] : -1;
            }
            __syncthreads();
        }
        prefetch_ids(tiles - 2);
        int list[Rows];
        auto first = indices(tiles - 1);
        gather<KVHeads, N, Warps, true, false, -1, Narrow>(p.k_ptr, kv[0], first, hk, slots, list);
        if constexpr (!ReuseKV)
            gather<KVHeads, N, Warps, true, false, -1, Narrow && !ReuseKV, SwizzledV>(p.v_ptr, kv[1], first, hk, slots, nullptr, list);
        flash::cp_async_wait<ReuseKV ? 1 : 2>();
        __syncthreads();
        read_query<QueryRows>(scratch, q);
    }

    float acc[OutAtoms][8] = {};
    float m[2] = {-INFINITY, -INFINITY}, sums[2] = {};
    for (int tile = tiles - 1; tile >= 0; --tile) {
        flash::cp_async_wait<ReuseKV ? 0 : 1>();
        // K is produced and read by the same warp.
        __syncwarp();
        bool valid[1][4];
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            int const col = warp * 16 + c * 2 + pair * 8;
            // The current tile is live. Only the speculative next tile needs a lower bound.
            int2 const idx = *reinterpret_cast<int2 const*>(&ids[(Stream ? (tile & 3) : tile) * N + col]);
            valid[0][pair * 2] = unsigned(idx.x) < unsigned(slots);
            valid[0][pair * 2 + 1] = unsigned(idx.y) < unsigned(slots);
        }
        float scores[1][8] = {};
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            qk(scores[0], q[i], kv[0] + warp * 16 * Stride, i);
        // Only this warp will reuse these 16 K rows, so K(next) can
        // overlap the rest of QK and the entire softmax and PV.
        // In the transposed layout a V write may cross the warp's K region.
        if constexpr (SwizzledV && ReuseKV) __syncthreads();
        else __syncwarp();
        prefetch_ids(tile - 2);
        int next_rows[Rows];
        auto next = indices(tile - 1);
        if constexpr (ReuseKV) {
            // All K reads for these rows are complete. Refill the same
            // bytes with V while computing the row maxima.
            gather<KVHeads, N, Warps, true, false, -1, true, SwizzledV>(
                p.v_ptr, kv[0], indices(tile), hk, slots);
        } else if (tile > 0)
            gather<KVHeads, N, Warps, true, false, -1, Narrow>(p.k_ptr, kv[0], next, hk, slots, next_rows);
        else cute::cp_async_fence();

        float2 local_max = mask_scores<RowHalves>(scores, valid, m, scale);
        // One lane publishes both row maxima in a single store.
        if (c == 0) {
            if constexpr (RowHalves == 1) exchange[r][warp] = local_max.x;
            else exchange[r][warp] = local_max;
        }
        // Only K(next) may still be pending when V is read early.
        flash::cp_async_wait<ReuseKV ? 0 : 1>();
        __syncthreads();
        qsa_v4uint lead[Chain][OutAtoms];
        if constexpr (SwizzledV) {
            static_assert(Chain == 1 && OutAtoms == 8);
            // Each pair of loads provides two 16-column fragments. Unpack
            // the two byte lanes of each transposed b16 element separately.
            auto load = [](Byte* base, unsigned (&out)[4]) {
                uint32_t addr = uint32_t(__cvta_generic_to_shared(base)) / 16;
                asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.trans.shared.b16 "
                             "{%0, %1, %2, %3}, [%4], 1, %5, %6;"
                             : "=r"(out[0]), "=r"(out[1]), "=r"(out[2]), "=r"(out[3])
                             : "r"(addr), "r"(32), "r"(1));
            };
            #pragma unroll
            for (int i = 0; i < OutAtoms / 2; ++i) {
                unsigned lo[4], hi[4];
                int const col = warp * OutAtoms + 2 * i;
                auto ptr = kv[ReuseKV ? 0 : 1] + (col / 4) * N * 64 + (col % 4) * 16;
                load(ptr, lo);
                load(ptr + 1024, hi);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    lead[0][2 * i + h] = qsa_v4uint{
                        __byte_perm(lo[2 * h], lo[2 * h + 1], 0x6420),
                        __byte_perm(hi[2 * h], hi[2 * h + 1], 0x6420),
                        __byte_perm(lo[2 * h], lo[2 * h + 1], 0x7531),
                        __byte_perm(hi[2 * h], hi[2 * h + 1], 0x7531)};
                }
            }
        } else {
            #pragma unroll
            for (int k = 0; k < Chain; ++k) {
                #pragma unroll
                for (int i = 0; i < OutAtoms; ++i)
                    lead[k][i] = qsa_fp8_load_v_direct<Stride>(
                        kv[ReuseKV ? 0 : 1] + k * 32 * Stride + ((warp * OutAtoms + i) ^ (lane & 7)) * 16);
            }
        }
        if constexpr (RowHalves == 2) {
            float2 const other = exchange[r][warp ^ 1];
            local_max.x = fmaxf(local_max.x, other.x);
            local_max.y = fmaxf(local_max.y, other.y);
        } else {
            #pragma unroll
            for (int w = 0; w < Warps; ++w) {
                float const next_max = exchange[r][w];
                local_max.x = w ? fmaxf(local_max.x, next_max) : next_max;
            }
        }
        // Apply the online correction once, with the first PV partial.
        float alpha[2] = {};
        Packed packed = {};
        update_softmax<RowHalves>(local_max, scores, m, sums, alpha, packed);
        // Pack two adjacent QK warps into one 16-byte PV operand.
        prob[(warp / 2) * 64 + 2 * lane + (warp & 1)] = packed;
        __syncthreads();
        // P is visible to every warp and the V buffer is free.
        if constexpr (ReuseKV) {
            // Both warps have captured V. Overlap the next K gather
            // with PV and the running softmax update.
            if (tile > 0)
                gather<KVHeads, N, Warps, true, false, -1, true>(p.k_ptr, kv[0], next, hk, slots);
            else
                cute::cp_async_fence();
        } else if (tile > 0)
            gather<KVHeads, N, Warps, true, false, -1, Narrow && !ReuseKV, SwizzledV>(p.v_ptr, kv[1], next, hk, slots, nullptr, next_rows);
        constexpr int Batch = Heads == 6 ? OutAtoms / 2 : 4;
        float dsum[8] = {};
        #pragma unroll
        for (int first = 0; first < OutAtoms; first += Batch) {
            float part[Batch][8] = {};
            #pragma unroll
            for (int k = 0; k < Chain; ++k) {
                uint4 const a = reinterpret_cast<uint4*>(prob)[k * 32 + lane];
                if (first == 0) sum_mma(dsum, a);
                #pragma unroll
                for (int i = 0; i < Batch; ++i) pv_mma(part[i], a, lead[k][first + i]);
            }
            #pragma unroll
            for (int i = 0; i < Batch; ++i)
                merge_pv(acc[first + i], part[i], alpha);
        }
        sums[0] = __fadd_rn(sums[0], dsum[0]);
        sums[1] = __fadd_rn(sums[1], dsum[2]);
    }
    // A shared prefix was normalized in the preceding launch. Read all
    // log sums before any warp publishes the merged row's log sum.
    if constexpr (!Prefetch) read_prefix();
    if (prefix) __syncthreads();
    #pragma unroll
    for (int h = 0; h < RowHalves; ++h) {
        if (r + h * 8 >= Group) continue;
        int const head = hk * Group + r + h * 8;
        float const sum = sums[h];
        float const factor = sum > 0 ? vs / sum : 0.f;
        float const lse = sum > 0 ? m[h] + logf(sum / 256.f) : -INFINITY;
        PairWeights w;
        if (prefix) w = pair_weights(prior[h], lse);
        if (warp == 0 && c == 0)
            static_cast<float*>(p.softmax_lse_ptr)[head * p.total_q + row] = prefix ? w.lse : lse;
        #pragma unroll
        for (int n = 0; n < OutAtoms; ++n) {
            int const col = (warp * OutAtoms + n) * 16 + c * 4;
            auto dst = static_cast<cutlass::bfloat16_t*>(p.o_ptr) +
                (row * Heads + head) * 256 + col;
            store_output4(dst, scaled_output(acc[n], h, factor), prefix ? &w : nullptr,
                          Prefetch ? &front[h][n] : nullptr);
        }
    }
}

// Flat prefill uses one independently selected KV list per query. Keeping
// a KV head on the same grid axis lets neighboring rows share cache lines.
// The final causal rows usually take the longest, so start with them.
} // namespace warp_detail

template<int Heads>
inline void launch_fp8_warps_for(Flash_fwd_params& p, hggcStream_t stream) {
    using warp_detail::fp8_qsa_warp_forward;
    using warp_detail::Schedule;
    // Independent W8 splits may swap the head and split axes.
    dim3 grid(p.h_k, p.total_q, p.num_splits);
    int const ctas = p.total_q * p.h_k, sm = p.num_sm;
    bool const short_list = qsa_fp8_short_selector(p);
    // Compare wave counts in units of CTAs per SM, rounded up to
    // a full group. These capacities are calibrated on PPU0015.
    int const load = sm > 0 ? (ctas + sm - 1) / sm : 0;
    if (short_list && p.num_splits == 2) {
        int const fold = warp_detail::folded_warps(p);
        int const blocks = 2 * ctas;
        if constexpr (Heads == 24) {
            if (fold && blocks <= 8 * sm) {
                fp8_qsa_warp_forward<Heads, true, 8, 128, 3, false, true, true, false, Schedule::Opposed>
                    <<<dim3(p.h_k, p.total_q), 256, 0, stream>>>(p);
                return;
            }
            // Keep the two splits of each KV head adjacent on partial waves.
            if (blocks > 2 * sm && blocks <= 7 * sm) {
                dim3 packed(4, p.total_q);
                if (blocks <= 3 * sm)
                    fp8_qsa_warp_forward<Heads, true, 8, 128, 2, false, true, false, true, Schedule::Adaptive>
                        <<<packed, 256, 0, stream>>>(p);
                else if (5 * blocks <= 16 * sm)
                    fp8_qsa_warp_forward<Heads, true, 4, 64, 3, false, true, false, true>
                        <<<packed, 128, 0, stream>>>(p);
                else if (blocks <= 5 * sm - sm / 16)
                    fp8_qsa_warp_forward<Heads, true, 8, 128, 3, false, true, false, true>
                        <<<packed, 256, 0, stream>>>(p);
                else
                    fp8_qsa_warp_forward<Heads, true, 2, 64, 2, false, false, false, true, Schedule::Opposed>
                        <<<packed, 64, 0, stream>>>(p);
                return;
            }
        }
        if constexpr (Heads == 6) {
            if (fold == 8 && blocks > 7 * sm) {
                fp8_qsa_warp_forward<Heads, true, 8, 128, 3, false, true, true, false, Schedule::Adaptive>
                    <<<dim3(p.h_k, p.total_q), 256, 0, stream>>>(p);
                return;
            }
            if (fold == 4) {
                if (blocks <= 12 * sm)
                    fp8_qsa_warp_forward<Heads, true, 4, 64, 2, false, true, true>
                        <<<dim3(p.h_k, p.total_q), 128, 0, stream>>>(p);
                else
                    fp8_qsa_warp_forward<Heads, true, 4, 64, 3, false, true, true>
                        <<<dim3(p.h_k, p.total_q), 128, 0, stream>>>(p);
                return;
            }
        }
        if (fold == 8)
            fp8_qsa_warp_forward<Heads, true, 8, 128, 3, false, true, true>
                <<<dim3(p.h_k, p.total_q), 256, 0, stream>>>(p);
        else if (blocks <= 2 * sm || (Heads == 6 && blocks > 4 * sm && blocks <= 5 * sm - sm / 16) ||
                 (blocks > 8 * sm && blocks <= 12 * sm))
            fp8_qsa_warp_forward<Heads, true, 8, 128, 3, false, true><<<grid, 256, 0, stream>>>(p);
        else if (Heads == 6 && (blocks <= 4 * sm || blocks > 16 * sm))
            fp8_qsa_warp_forward<Heads, true, 4, 64, 3, false, true><<<grid, 128, 0, stream>>>(p);
        else if (Heads == 6 && blocks <= 6 * sm)
            fp8_qsa_warp_forward<Heads, true, 4, 64, 2, false, true><<<grid, 128, 0, stream>>>(p);
        else
            fp8_qsa_warp_forward<Heads, true, 2, 64><<<grid, 64, 0, stream>>>(p);
    } else if (p.num_splits > 1) {
        // Preserve the specialized one-tile path for explicit high split counts.
        if (short_list && ctas * 6 <= sm && p.num_splits > 17)
            fp8_qsa_warp_forward<Heads, true, 8, 128, 2, true><<<grid, 256, 0, stream>>>(p);
        else if (short_list && ctas * 3 <= 2 * sm && ctas * p.num_splits <= 2 * sm)
            fp8_qsa_warp_forward<Heads, true, 8, 128, 3><<<grid, 256, 0, stream>>>(p);
        else if (short_list && ctas <= 2 * sm && ctas * p.num_splits <= 4 * sm)
            fp8_qsa_warp_forward<Heads, true, 4, 64, 3><<<grid, 128, 0, stream>>>(p);
        else if (short_list && ctas * p.num_splits <= 5 * sm)
            fp8_qsa_warp_forward<Heads, true, 4, 64><<<grid, 128, 0, stream>>>(p);
        else
            fp8_qsa_warp_forward<Heads, true, 2, 64><<<grid, 64, 0, stream>>>(p);
    } else if (short_list && ctas <= sm / 2) {
        fp8_qsa_warp_forward<Heads, false, 8, 256, 3><<<grid, 256, 0, stream>>>(p);
    } else if (short_list && Heads == 6 && ctas > sm && 3 * ctas <= 4 * sm) {
        // Four warps sustain a partial second wave without a split merge.
        fp8_qsa_warp_forward<Heads, false, 4, 128, 3><<<grid, 128, 0, stream>>>(p);
    } else if (short_list && Heads == 6 && (load == 13 || load == 14)) {
        // One slot admits more workers. Reuse K storage for V and
        // overlap its gather with softmax on the six-head path.
        fp8_qsa_warp_forward<Heads, false, 1, 32, 1><<<grid, 32, 0, stream>>>(p);
    } else if (Heads == 24 && p.seqlen_k == 2051 && p.page_size == 64 && qsa_aligned_groups(p)
               && ctas >= 3 * sm && ctas <= 6 * sm) {
        // Four warps keep a partial wave resident without a separate ranking pass.
        fp8_qsa_warp_forward<Heads, false, 4, 64, 2><<<grid, 128, 0, stream>>>(p);
    } else if (short_list && Heads == 24 && load == 3 && 3 * ctas <= 7 * sm) {
        // At the start of wave three use a narrower CTA and rank only
        // mixed batches. Both pipelines fit the same four-warp launch.
        warp_detail::adaptive_single<<<grid, 128, 0, stream>>>(p);
    } else if (short_list && Heads == 24 && load == 3) {
        // Three half-K CTAs fit in the TSM budget. Avoid sorting when
        // sampled lengths are close and issue long rows first otherwise.
        fp8_qsa_warp_forward<Heads, false, 8, 128, 2, false, false, false, false, Schedule::Adaptive>
            <<<grid, 256, 0, stream>>>(p);
    } else if (short_list && Heads == 24 && load == 7 && ctas <= 6 * sm + sm / 8) {
        fp8_qsa_warp_forward<Heads, false, 2, 32, 2, false, false, false, false, Schedule::Adaptive>
            <<<grid, 64, 0, stream>>>(p);
    } else if (short_list && Heads == 24 && load == 7) {
        fp8_qsa_warp_forward<Heads, false, 2, 64, 2, false, false, false, false, Schedule::Adaptive>
            <<<grid, 64, 0, stream>>>(p);
    } else if (short_list && Heads == 24 && load == 8 && 2 * ctas > 15 * sm) {
        fp8_qsa_warp_forward<Heads, false, 8, 256, 3, false, false, false, false, Schedule::Scattered>
            <<<grid, 256, 0, stream>>>(p);
        fp8_qsa_warp_forward<Heads, false, 2, 32, 3, false, false, false, false, Schedule::Local>
            <<<grid, 64, 0, stream>>>(p);
    } else if (short_list && Heads == 6 && load == 7 &&
               (p.num_pages > 8192 || (2 * ctas > 13 * sm && ctas > 256))) {
        // On small pools the direct two-warp launch below avoids a second grid.
        fp8_qsa_warp_forward<Heads, false, 8, 256, 3, false, false, false, false, Schedule::Scattered>
            <<<grid, 256, 0, stream>>>(p);
        fp8_qsa_warp_forward<Heads, false, 2, 64, 2, false, false, false, false, Schedule::Local>
            <<<grid, 64, 0, stream>>>(p);
    } else if (short_list && Heads == 24 &&
               ((load == 13 && 4 * ctas > 49 * sm) || (load == 14 && 6 * ctas <= 79 * sm))) {
        // Favor the shorter ring up to 2 GiB per K or V buffer. Beyond
        // that range more independent loads hide translation latency.
        if (p.num_pages > 65536)
            fp8_qsa_warp_forward<Heads, false, 8, 256, 3, false, false, false, false, Schedule::Scattered>
                <<<grid, 256, 0, stream>>>(p);
        else if (p.num_pages > 8192)
            warp_detail::scattered_rows<Heads><<<dim3(p.h_k, sm), 256, 0, stream>>>(p);
        warp_detail::adaptive_warp<<<grid, 64, 0, stream>>>(p);
    } else if (short_list && Heads == 24 && (load == 15 || load == 16)) {
        // Retain the ranked four-warp path for irregular rows including
        // the two extremes. The serial path is only for similar lengths.
        fp8_qsa_warp_forward<Heads, false, 1, 32, 1, false, false, false, false, Schedule::EvenLengths>
            <<<grid, 32, 0, stream>>>(p);
        fp8_qsa_warp_forward<Heads, false, 4, 64, 3, false, false, false, false, Schedule::UnevenLengths>
            <<<grid, 128, 0, stream>>>(p);
    } else if (short_list && Heads == 24 &&
               (load == 14 || (load > 16 && (load % 4 == 1 || load % 4 == 2)))) {
        // Beyond the first waves the compact ranked tile keeps more
        // requests resident and reduces the tail of uneven workloads.
        fp8_qsa_warp_forward<Heads, false, 8, 128, 3, false, false, false, false, Schedule::Regular>
            <<<grid, 256, 0, stream>>>(p);
        fp8_qsa_warp_forward<Heads, false, 2, 32, 2, false, false, false, false, Schedule::Mixed>
            <<<grid, 64, 0, stream>>>(p);
    } else if (short_list && load == 8) {
        // Two warps split a 32-position tile. Eight three-slot CTAs fit
        // on one CU, and long rows can make progress on a shorter tail.
        fp8_qsa_warp_forward<Heads, false, 2, 32, 3><<<grid, 64, 0, stream>>>(p);
    } else if (short_list && (load == 12 ||
               (load == 11 && 4 * ctas > 41 * sm))) {
        fp8_qsa_warp_forward<Heads, false, 1, 32><<<grid, 32, 0, stream>>>(p);
    } else if (short_list && (load <= 2 || load == 10 || load == 11 ||
               (Heads == 24 && load == 13) ||
               (Heads == 6 && load > 15 && load % 4 != 0))) {
        fp8_qsa_warp_forward<Heads, false, 8, 128, 3><<<grid, 256, 0, stream>>>(p);
    } else if (short_list && Heads == 6 && load == 7) {
        fp8_qsa_warp_forward<Heads, false, 2, 64><<<grid, 64, 0, stream>>>(p);
    } else if (short_list && ((Heads == 24 && load == 5) || load == 6)) {
        // The smaller two-slot loop keeps more independent gathers in flight.
        fp8_qsa_warp_forward<Heads, false, 4, 64><<<grid, 128, 0, stream>>>(p);
    } else if (short_list) {
        // A 24 KiB reservation limits the kernel to three CTAs per SM.
        // Nine blocks then fill an integral number of waves.
        // For large H24 grids, four warps help when the final wave
        // has at least three of its four CTA slots occupied.
        int const reserve = (load == 9 || (Heads == 6 && load == 15)) ? 24 * 1024 : 0;
        fp8_qsa_warp_forward<Heads, false, 4, 64, 3><<<grid, 128, reserve, stream>>>(p);
    } else {
        fp8_qsa_warp_forward<Heads, false, 2, 64><<<grid, 64, 0, stream>>>(p);
    }
}
} // namespace qsa
