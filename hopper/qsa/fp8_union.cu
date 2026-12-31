// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "flash_fwd_launch_template.h"

#ifdef FLASHATTENTION_QSA_FP8
#include "qsa/fp8_warp_layout.h"
#include "qsa/fp8_warps.h"
#include "qsa/fp8_union.h"

namespace qsa {
namespace warp_detail {

// Both short-pair pipelines use the same page grouping and exclusion tags.
template <int K, int Threads, bool Compact, typename Id>
CUTLASS_DEVICE void pair_slots(Flash_fwd_params const &p, int const *table, Byte *kv, Id *ids, Byte *flags) {
    constexpr bool Wide = sizeof(Id) == 4;
    int const tid = threadIdx.x % Threads;
    group_slots<Threads, Compact ? 6 : 5, K * 2, Compact ? 16 : 32, Threads == 64 ? 8192 : 5120>(
        kv, [](int) { return true; }, [&](int i) { return table[(i / K) * p.page_table_batch_stride + i % K]; },
        [&](int i, int d, unsigned id) {
            bool const ok = id < unsigned(p.num_pages * 64);
            ids[d] = ok ? Id(id) : Id(-1);
            (Wide ? flags : kv + 5120)[membership_index(d)] = ok ? ~(1u << (i / K)) : 255;
        });
    // Narrow IDs leave room for a third 4 KiB buffer when four
    // two-bit exclusion masks share a byte. Preserve holes and duplicates.
    if constexpr (!Wide) {
#pragma unroll
        for (int i = 0; i < K / (2 * Threads); i++) {
            unsigned x = reinterpret_cast<unsigned *>(kv + 5120)[tid + Threads * i] & 0x03030303u;
            flags[tid + Threads * i] = ((x * 0x01041040u) >> 24);
        }
    }
}

CUTLASS_DEVICE void read_pair_q(Byte const *q, int i, unsigned *a) {
    int const lane = threadIdx.x % 32;
    auto ptr = q + ((lane & 8) / 8 * 6 + min(5, lane & 7)) * 256 + ((2 * i + lane / 16) ^ (lane & 7)) * 16;
    cute::PPU_U32x4_LDSM_N::copy(*reinterpret_cast<cute::uint128_t const *>(ptr), a[0], a[1], a[2], a[3]);
}

template <int Cols>
CUTLASS_DEVICE void store_pair(Flash_fwd_params const &p, int row, int w, float const (&acc)[Cols][8],
                               float const *m, float const *sum, float const *vs, float const *scale) {
    int const r = threadIdx.x % 32 / 4, c = threadIdx.x % 4;
    if (r >= 6) return;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int const u = row + h;
        float factor = sum[h] > 0 ? vs[h] / sum[h] : 0.f;
        if (!w && !c)
            static_cast<float *>(p.softmax_lse_ptr)[r * p.total_q + u] =
                union_lse(sum[h], m[h], scale[h]);
#pragma unroll
        for (int i = 0; i < Cols; ++i) {
            auto dst = static_cast<cutlass::bfloat16_t *>(p.o_ptr) + (u * 6 + r) * 256 +
                       (w * Cols + i) * 16 + c * 4;
            store_output4(dst, scaled_output(acc[i], h, factor));
        }
    }
}

CUTLASS_DEVICE void pair_scales(Flash_fwd_params const &p, int row, float *scale, float *vs) {
#pragma unroll
    for (int h = 0; h < 2; h++) {
        int u = row + h;
        scale[h] = qk_scale(p, u);
        vs[h] = p.v_descale_ptr[u * p.v_descale_batch_stride];
    }
}

// Each warp loads and scores 16 slots. Both warps consume all 32 for PV,
// splitting the output dimension into 128-column halves.
template <int K, bool Wide, bool Tail = false>
CUTLASS_DEVICE void short_pair(Flash_fwd_params const &p, int row, Byte *kv, Byte *q,
                               std::conditional_t<Wide, uint32_t, uint16_t> *ids, Byte *flags) {
    static_assert(K == 256 || K == 512);
    int const tid = threadIdx.x, w = tid / 32, lane = tid % 32, r = lane / 4, c = lane % 4;
    constexpr int Tiles = 2 * K / 32;
    auto const *table = p.page_table + row * p.page_table_batch_stride + (Tail ? JointPrefix : 0);
#pragma unroll
    for (int i = 0; i < 3; i++) {
        int h = lane / 16 + i * 2, col = lane % 16;
        auto src = static_cast<Byte const *>(p.q_ptr) + ((row + w) * 6 + h % 6) * 256 + col * 16;
        auto dst = q + (w * 6 + h) * 256 + (h ^ col) * 16;
        cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>::copy(*reinterpret_cast<cute::uint128_t const *>(src),
                                                              *reinterpret_cast<cute::uint128_t *>(dst));
    }
    cute::cp_async_fence();
    pair_slots<K, 64, true>(p, table, kv, ids, flags);
    float scale[2], vs[2];
    pair_scales(p, row, scale, vs);
    constexpr int Slice = 128, Line = Slice / 16, Step = 8 / Line, Stride = Slice * 32;
    // For narrow IDs, stage K low, K high, V high in three 4 KiB slices.
    // Once QK consumes K high, reuse it for V low and issue next K low.
    // A wide slot needs the extra space for IDs. Read K and V in turn.
    int offsets[4];
    auto issue = [&](int tile, auto key, auto first) {
        constexpr bool load = decltype(key)::value;
        constexpr bool front = decltype(first)::value;
        auto src = static_cast<Byte const *>(load ? p.k_ptr : p.v_ptr);
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int const k = w * 16 + lane / 8 + j * 4;
            if (load && (front || Wide)) {
                unsigned const id = ids[tile * 32 + k];
                offsets[j] = id == (Wide ? ~0u : 65535u) ? -1 : int(id * 256 + (lane & 7) * 16);
            }
        }
#pragma unroll
        for (int j = 0; j < 4; j++) {
            int const k = w * 16 + lane / 8 + j * 4;
#pragma unroll
            for (int a = 0; a < 2; a++) {
                int const col = (lane & 7) + a * 8;
                if (!Wide && (front != (load ? a == 0 : a == 1)))
                    continue;
                auto dest = kv + (load || Wide ? 0 : Stride) + (col / Line) * Stride + k * Slice +
                            (((k / Step) ^ col) & (Line - 1)) * 16;
                bool const valid = offsets[j] >= 0;
                auto ptr = src + (valid ? offsets[j] : 0) + a * 128;
                cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                    *reinterpret_cast<cute::uint128_t const *>(ptr),
                    *reinterpret_cast<cute::uint128_t *>(dest), valid);
            }
        }
        cute::cp_async_fence();
    };
    auto prob = reinterpret_cast<uint2 *>(q + 3072);
    auto exchange = reinterpret_cast<float2 *>(q + 3584);
    float acc[8][8] = {}, m[2] = {-INFINITY, -INFINITY}, sum[2] = {};
    flash::cp_async_wait<0>();
    __syncthreads();
    if constexpr (!Wide)
        issue(0, std::true_type{}, std::true_type{});
#pragma unroll 1
    for (int t = 0; t < Tiles; t++) {
        issue(t, std::true_type{}, std::false_type{});
        if constexpr (!Wide)
            issue(t, std::false_type{}, std::true_type{});
        float scores[8];
        unsigned const m8 = flags[t * 8 + w * 4 + c];
        unsigned const mask = Wide ? reinterpret_cast<unsigned const *>(flags)[t * 8 + w * 4 + c]
                                   : (m8 & 3) + ((m8 & 12) << 6) + ((m8 & 48) << 12) + ((m8 & 192) << 18);
#pragma unroll
        for (int h = 0; h < 2; h++) {
#pragma unroll
            for (int j = 0; j < 4; j++) {
                unsigned keep;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
                unsigned const bits = mask << (7 - h);
                asm("ppu.prmt.b32 %0, %1, %1, %2;" : "=r"(keep) : "r"(bits), "r"(0x8888 + 0x1111 * j));
#else
                keep = 0u - ((mask >> (8 * j + h)) & 1u);
#endif
                scores[(j / 2) * 4 + 2 * h + j % 2] = __uint_as_float(keep & 0xff800000u);
            }
        }
        auto dot = [&](int i) {
            unsigned a[4];
            read_pair_q(q, i, a);
            union_qk<Slice, 32>(scores, a, kv, w * 16, i);
        };
        if constexpr (Wide) {
            flash::cp_async_wait<0>();
            __syncwarp();
#pragma unroll 4
            for (int i = 0; i < 8; i++)
                dot(i);
        } else {
            flash::cp_async_wait<2>();
            __syncwarp();
#pragma unroll 2
            for (int i = 0; i < 4; i++)
                dot(i);
            flash::cp_async_wait<1>();
            __syncwarp();
#pragma unroll 2
            for (int i = 4; i < 8; i++)
                dot(i);
        }
        __syncwarp();
        issue(t, std::false_type{}, std::false_type{});
        if constexpr (!Wide) {
            if (t + 1 < Tiles)
                issue(t + 1, std::true_type{}, std::true_type{});
            else
                cute::cp_async_fence();
        }
        float peak[2];
#pragma unroll
        for (int h = 0; h < 2; h++) {
            auto d = scores + 2 * h;
            float x = fmaxf(m[h], fmaxf(fmaxf(d[0], d[1]), fmaxf(d[4], d[5])));
            peak[h] = max_four_lanes(x);
        }
        if (!c || Wide)
            exchange[Wide ? tid : tid / 4] = make_float2(peak[0], peak[1]);
        __syncthreads();
        auto other = exchange[Wide ? (tid ^ 32) : (tid ^ 32) / 4];
        float alpha[2];
        uint2 packed;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float top = fmaxf(peak[h], h ? other.y : other.x);
            float const s = scale[h] * float(M_LOG2E);
            float const bias = union_bias(top, s, m[h], alpha[h]);
            reinterpret_cast<unsigned *>(&packed)[h] = pack_probability<true>(scores + 2 * h, s, bias);
        }
        prob[lane * 2 + w] = packed;
        flash::cp_async_wait<Wide ? 0 : 1>();
        __syncthreads();
        uint4 const p4 = reinterpret_cast<uint4 *>(prob)[lane];
        // Accumulate a fresh P*V and P*1 per tile, then rescale in FP32.
        float den[8] = {};
        sum_mma(den, p4);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto v =
                qsa_fp8_load_v_direct<Slice>(kv + (Wide ? 0 : Stride) + w * 4096 + (i / Line) * Stride +
                                                    ((i % Line) ^ ((lane & 7) / Step)) * 16);
            float part[8] = {};
            pv_mma(part, p4, v);
            merge_pv(acc[i], part, alpha);
        }
        __syncthreads();
        sum[0] = __fmaf_rn(sum[0], alpha[0], den[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], den[2]);
    }
    flash::cp_async_wait<0>();
    // A validated 1536-slot shared prefix has already written BF16 and LSE.
    // Merge that prefix with the private FP32 tail before rounding to BF16.
    if constexpr (Tail) {
        auto weight = reinterpret_cast<PairWeights *>(kv);
        auto factors = reinterpret_cast<float *>(kv + 256);
        if (r < 6 && !w && !c) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                auto dst = static_cast<float *>(p.softmax_lse_ptr) + r * p.total_q + row + h;
                float e = union_lse(sum[h], m[h], scale[h]);
                auto f = pair_weights(*dst, e);
                weight[8 * h + r] = f;
                factors[8 * h + r] = sum[h] > 0 ? vs[h] / sum[h] : 0.f;
                *dst = f.lse;
            }
        }
        __syncthreads();
        if (r < 6) {
#pragma unroll
            for (int h = 0; h < 2; h++) {
                int u = row + h;
                float factor = factors[8 * h + r];
                auto f = weight[8 * h + r];
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    auto dst = static_cast<cutlass::bfloat16_t *>(p.o_ptr) + (u * 6 + r) * 256 + w * 128 +
                               i * 16 + c * 4;
                    store_output4(dst, scaled_output(acc[i], h, factor), &f);
                }
            }
        }
    } else {
        store_pair(p, row, w, acc, m, sum, vs, scale);
    }
}

// A warp owns two rows of six heads with K private slots each.
template <bool Compact, int K>
CUTLASS_DEVICE void warp_pair(Flash_fwd_params const &p, int row, Byte *kv, uint16_t *ids, Byte *flags) {
    const int lane = threadIdx.x % 32, r = lane / 4, c = lane % 4;
    static_assert(K == 256 || K == 512);
    constexpr int Tiles = K / 16,
                  Slice = Compact ? 32 : 128, Line = Slice / 16, Step = 8 / Line, Stride = Slice * 32;
    auto table = p.page_table + row * p.page_table_batch_stride;
    auto q = kv + (Compact ? 8192 : 12288);
#pragma unroll
    for (int i = 0; i < 6; i++) {
        int h = i, rr = lane / 16, col = lane % 16;
        auto src = static_cast<Byte const *>(p.q_ptr) + ((row + rr) * 6 + h) * 256 + col * 16;
        auto dst = q + (rr * 6 + h) * 256 + (h ^ col) * 16;
        cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>::copy(*reinterpret_cast<cute::uint128_t const *>(src),
                                                              *reinterpret_cast<cute::uint128_t *>(dst));
    }
    cute::cp_async_fence();
    pair_slots<K, 32, Compact>(p, table, kv, ids, flags);
    float scale[2], vs[2];
    pair_scales(p, row, scale, vs);
    int offsets[8];
    auto address = [&](int t) {
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int pos = (lane / 8) + i * 4;
            int const slot = ids[t * 32 + pos];
            offsets[i] = Compact && slot == 65535 ? -1 : slot * 256 + (lane % 8) * 16;
        }
    };
    auto compact_copy = [&](int t, auto key) {
        constexpr bool k = decltype(key)::value;
        auto src = static_cast<Byte const *>(k ? p.k_ptr : p.v_ptr);
        if constexpr (k)
            address(t);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int pos = (lane / 8) + i * 4;
#pragma unroll
            for (int a = 0; a < 2; a++) {
                int col = lane % 8 + a * 8;
                auto dst = kv + (k ? 0 : 8192) + col / Line * Stride + pos * Slice +
                           ((col ^ (pos / Step)) & (Line - 1)) * 16;
                bool const valid = offsets[i] >= 0;
                auto ptr = src + (valid ? offsets[i] : 0) + a * 128;
                cute::PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>::copy(
                    *reinterpret_cast<cute::uint128_t const *>(ptr),
                    *reinterpret_cast<cute::uint128_t *>(dst), valid);
            }
        }
        cute::cp_async_fence();
    };
    // With Q in TSM, keep separate low halves for K and V and reuse the
    // middle 4 KiB for their high halves. Only that middle bank has to
    // wait for the previous matrix multiply before being overwritten.
    auto issue = [&](void const *base, int half, bool value) {
        auto src = static_cast<Byte const *>(base);
        int bank = (half ? 1 : 2 * int(value)) * 4096;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            int pos = (lane / 8) + i * 4;
            int col = lane % 8 + half * 8;
            auto dst = kv + bank + pos * Slice + ((col ^ (pos / Step)) & (Line - 1)) * 16;
            auto ptr = src + offsets[i] + half * 128;
            cute::PPU_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>::copy(
                *reinterpret_cast<cute::uint128_t const *>(ptr), *reinterpret_cast<cute::uint128_t *>(dst));
        }
    };
    float acc[16][8] = {}, sum[2] = {}, m[2] = {-INFINITY, -INFINITY};
    flash::cp_async_wait<0>();
    __syncwarp();
    if constexpr (!Compact)
        __ppu_sched_bound();
    unsigned qa[8][4];
    if constexpr (!Compact) {
        address(0);
        issue(p.k_ptr, 0, false);
        issue(p.k_ptr, 1, false);
        cute::cp_async_fence();
    } else {
        compact_copy(0, std::true_type{});
        // Keep the first K gather ahead of the register loads for Q.
        if constexpr (K == 256)
            __ppu_sched_bound();
#pragma unroll
        for (int i = 0; i < 8; i++) read_pair_q(q, i, qa[i]);
        __syncwarp();
    }
#pragma unroll 1
    for (int t = 0; t < Tiles; t++) {
        if constexpr (Compact) {
            compact_copy(t, std::false_type{});
        } else {
            issue(p.v_ptr, 0, true);
            cute::cp_async_fence();
        }
        float scores[2][8];
#pragma unroll
        for (int side = 0; side < 2; side++) {
            unsigned const mask = flags[t * 8 + side * 4 + c];
#pragma unroll
            for (int h = 0; h < 2; h++) {
#pragma unroll
                for (int j = 0; j < 4; j++)
                    scores[side][j / 2 * 4 + h * 2 + j % 2] = ((mask >> (j * 2 + h)) & 1) ? -INFINITY : 0.f;
            }
        }
        flash::cp_async_wait<1>();
        __syncwarp();
        if constexpr (!Compact)
            __ppu_sched_bound();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            auto a = qa[i];
            if constexpr (!Compact) read_pair_q(q, i, a);
#pragma unroll
            for (int side = 0; side < 2; side++)
                union_qk<Slice, 32>(scores[side], a, kv, side * 16, i);
        }
        __syncwarp();
        if constexpr (!Compact)
            __threadfence_block();
        if constexpr (Compact) {
            if (t + 1 < Tiles)
                compact_copy(t + 1, std::true_type{});
            else
                cute::cp_async_fence();
        } else {
            issue(p.v_ptr, 1, true);
            cute::cp_async_fence();
            // Leave the next low K half in flight during PV. Commit
            // an empty group on the last tile to preserve wait<1>.
            if (t + 1 < Tiles) {
                address(t + 1);
                issue(p.k_ptr, 0, false);
            }
            cute::cp_async_fence();
            __ppu_sched_bound();
        }
        float alpha[2];
        uint4 p4;
#pragma unroll
        for (int h = 0; h < 2; h++) {
            float top = m[h];
#pragma unroll
            for (int k = 0; k < 2; k++) {
                auto d = scores[k] + h * 2;
                top = fmaxf(top, fmaxf(fmaxf(d[0], d[1]), fmaxf(d[4], d[5])));
            }
            float const s = scale[h] * float(M_LOG2E);
            float const bias = union_bias(max_four_lanes(top), s, m[h], alpha[h]);
#pragma unroll
            for (int side = 0; side < 2; side++)
                reinterpret_cast<unsigned *>(&p4)[side * 2 + h] =
                    pack_probability<true>(scores[side] + 2 * h, s, bias);
        }
        flash::cp_async_wait<1>();
        __syncwarp();
        if constexpr (!Compact)
            __threadfence_block();
        float den[8] = {};
        sum_mma(den, p4);
        // For the shorter list, consume the shared high half first.
        // Start the next K-high transfer while PV finishes in V-low.
        constexpr bool Early = !Compact && K == 256;
#pragma unroll
        for (int step = 0; step < 16; step++) {
            int i = Early ? (step ^ 8) : step;
            if constexpr (Early) {
                if (step == 11) {
                    __syncwarp();
                    __threadfence_block();
                    if (t + 1 < Tiles) {
                        issue(p.k_ptr, 1, false);
                        cute::cp_async_fence();
                    }
                }
            }
            int const bank = Compact ? 8192 + (i / Line) * Stride : (i < 8 ? 8192 : 4096);
            auto v = qsa_fp8_load_v_direct<Slice>(
                kv + bank + ((i % Line) ^ ((lane & 7) / Step)) * 16);
            float part[8] = {};
            pv_mma(part, p4, v);
            merge_pv(acc[i], part, alpha);
        }
        __syncwarp();
        if constexpr (!Compact)
            __threadfence_block();
        if constexpr (!Compact && !Early) {
            if (t + 1 < Tiles) {
                issue(p.k_ptr, 1, false);
                cute::cp_async_fence();
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], den[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], den[2]);
    }
    flash::cp_async_wait<0>();
    store_pair(p, row, 0, acc, m, sum, vs, scale);
}

// The hint must be identical in both grids. It is never proof of overlap.
CUTLASS_DEVICE bool slide_hint(Flash_fwd_params const &p) {
    return p.seqused_k[0] == 2048 && p.seqused_k[1] == 2048 &&
           p.page_table[1] == p.page_table[p.page_table_batch_stride];
}

CUTLASS_DEVICE bool prefix_hint(Flash_fwd_params const &p) {
    return p.seqused_k[0] == 2048 && p.seqused_k[1] == 2048 &&
           p.page_table[0] == p.page_table[p.page_table_batch_stride];
}

// Keep a separate four-warp grid for sliding windows and shared prefixes.
// The two-warp grid consumes the result or recomputes each rejected row.
__global__ __launch_bounds__(128) void fp8_shared_h6(Flash_fwd_params p, int *plan) {
    constexpr int N = 96;
    bool const slide = slide_hint(p);
    if (!slide && !prefix_hint(p))
        return;
    int const block = blockIdx.x, first = block * 5;
    int const rows = min(5, p.total_q - first);
    auto const stride = p.page_table_batch_stride;
    auto list = p.page_table + first * stride;
    int const tid = threadIdx.x;
    __shared__ __align__(128) Byte kt[N * 256], vt[N * 256], buf[2][4096];
    __shared__ __align__(16) uint16_t ids[2304];
    __shared__ __align__(16) uint8_t flags[2304];
    __shared__ float2 exchange[2][2][32], amax[2][64], denom[2][8];
    bool bad = false;
#pragma unroll
    for (int j = 0; j < 5; j++) {
        int u = first + min(j, rows - 1);
        float s = qk_scale(p, u);
        bad |= !(s > 0.f && isfinite(s) && p.seqused_k[u] == 2048);
    }

    if (!slide) {
#pragma unroll 4
        for (int i = tid; i < JointPrefix; i += 128) {
            unsigned id = list[i];
            bad |= id >= unsigned(p.num_pages * 64);
#pragma unroll
            for (int j = 1; j < 5; ++j)
                bad |= list[min(j, rows - 1) * stride + i] != int(id);
        }
        bool reject = __syncthreads_or(int(bad));
        if (!tid) plan[block] = reject ? 0 : JointPrefix;
        if (!reject) compute_union<6, 5, true, true, N, UnionMode::Prefix>(
            p, nullptr, block, first, 0, rows, JointPrefix, JointPrefix, kt, vt,
            buf, ids, nullptr, exchange, amax, denom);
        return;
    }
#pragma unroll 8
    for (int i = tid; i < 2048; i += 128) {
        int slot = list[i];
        bad |= unsigned(slot) >= p.num_pages * 64u;
#pragma unroll
        for (int j = 1; j < 5; j++) {
            // Wrap ignored lanes and clamp missing rows to keep all loads in bounds.
            int other = list[min(j, rows - 1) * stride + ((i - j) & 2047)];
            bad |= (i >= j) & (j < rows) & (other != slot);
        }
    }
    // Check the new right edge, including the intermediate rows.
    if (tid < rows - 1) {
        unsigned slot = list[(rows - 1) * stride + 2048 - (rows - 1) + tid];
        bad |= slot >= p.num_pages * 64u;
#pragma unroll
        for (int j = 1; j < 4; j++)
            if (tid < j && j < rows - 1)
                bad |= unsigned(list[j * stride + 2048 + tid - j]) != slot;
    }
    bool reject = __syncthreads_or(int(bad));
    if (!tid)
        plan[block] = !reject;
    if (reject)
        return;
    compute_union<6, 5, true, false, N>(p, nullptr, block, first, 0, rows, -2048, -2048, kt, vt, buf, ids,
                                        flags, exchange, amax, denom);
}

// Each CTA can derive the same schedule on every graph replay. The first
// lengths choose ownership only. Validate all rows before sharing data.
template <bool Compact>
__global__ __launch_bounds__(64) void fp8_adaptive_h6(Flash_fwd_params p, int const *plan) {
    constexpr int Bank = Compact ? 16384 : 15360;
    constexpr int ListBytes = 2 * 512 * sizeof(uint16_t);
    constexpr int WarpBytes = Bank + ListBytes + 256;
    static_assert(WarpBytes * 2 <= 262144 / 7);
    struct Single {
        Byte kv[2][8192];
        int ids[2048];
        __align__(128) Byte scratch[2048];
        float exchange[8][2];
    };
    struct Both {
        int ids[2048];
        Byte scratch[8192];
    };
    union Arena {
        Single single;
        struct {
            Byte kv[2][8192];
            Both tmp;
        } both;
        Byte pair[2][WarpBytes];
    };
    __shared__ __align__(128) Arena work;
    int seq = blockIdx.x;
    int groups = p.total_q / 4;

    int n = p.seqused_k[0];
    auto t = p.page_table;
    if (!Compact && short_count(n) && p.seqused_k[1] == n && seq >= groups)
        return;
    bool const grouped = short_count(n) && p.seqused_k[1] == n;
    auto one = [&](int u) {
        int size = min(2048, max(0, p.seqused_k[u]));
        auto &sm = work.single;
        prefill_row<6, false>(p, u, 0, size, 0, true, sm.kv, sm.exchange, sm.ids, sm.scratch);
    };
    // Both grids run on the same stream. Consult the plan only for
    // sliding windows or the validated 1536-slot prefix.
    if (slide_hint(p)) {
        if (!plan[seq / 5])
            one(seq);
        return;
    }
    if (prefix_hint(p)) {
        if constexpr (!Compact) {
            if (seq >= groups * 2) return;
            int const row = seq * 2;
            // The two rows can straddle neighboring five-row groups.
            if (plan[row / 5] && plan[(row + 1) / 5]) {
                prefill_pair<PairLayout::Standard>(p, row, JointTail, JointPrefix, work.both.kv,
                                                    work.both.tmp.ids, work.both.tmp.scratch);
                return;
            }
            one(row);
            __syncthreads();
            one(row + 1);
        } else {
            int const common = plan[seq / 5];
            int const count = row_length(p, seq) - common;
            auto &sm = work.single;
            prefill_row<6, false>(p, seq, 0, count, common, true, sm.kv, sm.exchange, sm.ids, sm.scratch);
        }
        return;
    }
    if (!grouped) {
        if (!Compact && (n == 1024 || n >= 1280) && n <= 2048 && p.seqused_k[1] == n && !rank_rows(p)) {
            if (seq >= groups * 2)
                return;
            int row = (groups * 2 - 1 - seq) * 2;
            bool valid = p.seqused_k[row] == n && p.seqused_k[row + 1] == n;
            valid &= positive_scale(p, row) & positive_scale(p, row + 1);
            if (valid)
                prefill_pair<PairLayout::Long>(p, row, n, 0, work.both.kv, work.both.tmp.ids,
                                                   work.both.tmp.scratch);
            else {
                one(row);
                __syncthreads();
                one(row + 1);
            }
            return;
        }
        // Each CTA ranks its strided subset identically. A barrier publishes
        // the selected row before the histogram is reused for its KV tile.
        if (p.total_q == 1024 && n != p.seqused_k[1]) {
            constexpr int Step = 4;
            int part = seq % Step;
            auto &sm = work.single;
            group_slots<64, 6, 1024 / Step, 16, 16384>(
                sm.kv[0], [](int) { return true; },
                [&](int j) { return 2048 - max(1, min(2048, p.seqused_k[j * Step + part])); },
                [&](int j, int d, unsigned) {
                    if (d == seq / Step)
                        sm.ids[0] = j * Step + part;
                });
            int row = sm.ids[0];
            __syncthreads();
            one(row);
            return;
        }
        one(p.total_q - 1 - seq);
        return;
    }
    // Four rows per CTA. An exceptional length or scale falls back for
    // the entire quartet, keeping the group barriers uniform.
    if (seq >= groups)
        return;
    int first = 4 * seq;
    bool ok = true;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        int u = first + j;
        ok &= positive_scale(p, u) & (p.seqused_k[u] == n);
    }
    int w = threadIdx.x / 32, row = first + w * 2;

    // The three-bank pipeline can issue unpredicated copies after a
    // single range check. Keep zero-fill in the compact two-bank path.
    if (!Compact && ok) {
        auto a = t + row * p.page_table_batch_stride;
        auto b = a + p.page_table_batch_stride;
        unsigned high = 0;
#pragma unroll
        for (int i = 0; i < 512; i += 32) {
            int const col = i + (threadIdx.x & 31);
            if (col < n) high = max(high, max(unsigned(a[col]), unsigned(b[col])));
        }
        ok = !__syncthreads_or(high >= p.num_pages * 64u);
    }
    if (ok) {
        auto mem = work.pair[w];
        auto list = reinterpret_cast<uint16_t *>(mem + Bank);
        if (n == 256)
            warp_pair<Compact, 256>(p, row, mem, list, mem + Bank + ListBytes);
        else if (n == 512)
            warp_pair<Compact, 512>(p, row, mem, list, mem + Bank + ListBytes);
        return;
    }
    for (int j = 0; j < 4; j++) {
        __syncthreads();
        one(first + j);
    }
}

template <bool Wide> __global__ __launch_bounds__(64, 14) void fp8_short_h6(Flash_fwd_params p, int *plan) {
    int const row = 2 * int(blockIdx.x), n = p.seqused_k[row];
    // 1024 slots use the ordinary pair CTA. Both grids skip the order
    // marker together, including on a graph replay after a shorter list.
    if (!Wide && p.seqused_k[0] == 1024)
        return;
    // Leave the permutation untouched on length-ranked grids.
    if (rank_rows(p))
        return;
    if (Wide && plan[0] != UnionTag + JointPrefix && !short_count(p.seqused_k[0]))
        return;
    bool const tail = (n == 2048) & (plan[union_group<5>(row)] == UnionTag + JointPrefix) &
                      (plan[union_group<5>(row + 1)] == UnionTag + JointPrefix);
    bool const ok =
        (((plan[union_group<5>(row)] == 0) & (plan[union_group<5>(row + 1)] == 0) & short_count(n)) | tail) &
        (n == p.seqused_k[row + 1]) & positive_scale(p, row) & positive_scale(p, row + 1);
    // -1 is outside the packed (length,row) range. The narrow fallback
    // visits even rows, then odd rows. Wide grids use descending row IDs.
    // Wide order entries already exist for pairs that do not qualify.
    int *order = plan + union_group<5>(p.total_q - 1) + 1;
    int i = p.total_q / 2 - 1 - row / 2;
    if (!Wide && threadIdx.x == 0)
        order[i] = order[p.total_q / 2 + i] = ok ? -1 : 0;
    if (!ok)
        return;
    if (Wide && threadIdx.x == 0)
        order[i * 2] = order[i * 2 + 1] = -1;
    // The last 1 KiB of buf holds 512 B of probabilities, then 128 B
    // of maxima and up to 256 B of row tags, or 512 B of wide-path maxima.
    __shared__ __align__(128) Byte bank[Wide ? 8192 : 12288];
    __shared__ __align__(128) Byte buf[4096];
    __shared__ __align__(128) Byte slots[Wide ? 5120 : 2048];
    auto ids = reinterpret_cast<std::conditional_t<Wide, uint32_t, uint16_t> *>(slots);
    auto flags = Wide ? slots + 4096 : buf + 3712;
    if (n == 256)
        short_pair<256, Wide>(p, row, bank, buf, ids, flags);
    if (n == 512)
        short_pair<512, Wide>(p, row, bank, buf, ids, flags);
    if (tail)
        short_pair<512, Wide, true>(p, row, bank, buf, ids, flags);
}

// A single grid covers both private tails and full fallback.
enum class Prefill { Row, Group, Sweep, LongRow, Pair, CompactPair, LargePair, ReuseKV, WideTail, Buckets };

template <int Heads, int Rows, Prefill Path = Prefill::Row, int Warps = 2>
__global__ __launch_bounds__(
    Warps * 32, Heads == 24 && Path != Prefill::Group ? (Path == Prefill::ReuseKV ? 10 : 8)
              : Path == Prefill::LongRow ? 13
              : Heads == 6 && Rows == 5 && Warps == 2 && (Path == Prefill::Row || Path == Prefill::Buckets)
                  ? 12 : 0)
void fp8_qsa_prefill(Flash_fwd_params p, int const *plan) {
    constexpr bool Sweep = Path == Prefill::Sweep, Grouped = Path == Prefill::Group || Sweep;
    constexpr bool Compact = Path == Prefill::CompactPair, DoubleRow = Path == Prefill::LargePair;
    constexpr bool Pair = Path == Prefill::Pair || Compact || DoubleRow;
    constexpr bool Long = Path == Prefill::LongRow;
    static_assert(Heads == 6 || Heads == 24);
    static_assert(!(Pair || Long || Sweep) || (Heads == 6 && Rows == 5 && Warps == 2));
    static_assert(!(Path == Prefill::ReuseKV || Path == Prefill::WideTail) || Heads == 24);
    constexpr int N = Warps * 16;
    constexpr int QueryRows = Heads == 6 ? 8 : 12;
    static_assert(QueryRows * 16 % (Warps * 32) == 0);
    using Maxima = std::conditional_t<Heads == 6, float, float2>;
    // One 32-slot KV tile leaves room for more concurrent gathers.
    // The padded histogram needs another 264 bytes before the first load.
    constexpr bool Reuse = Path == Prefill::ReuseKV ||
                           (Heads == 6 && Warps == 2 && Rows == 5 && (!Grouped || Sweep) && !Pair);
    constexpr int Storage = N * Stride + (Reuse ? 512 : 0);
    __shared__ __align__(128) Byte kv[Reuse ? 1 : 2][Storage];
    __shared__ __align__(16) Maxima exchange[8][Warps];
    // Keep the last, possibly partial, tile in the same array.
    __shared__ __align__(16) int ids[(DoubleRow ? 4096 : 2048) + N];
    __shared__ __align__(128) Byte scratch[Pair ? (Compact || DoubleRow ? 4096 : 8192) : QueryRows * Stride];
    int hk = Heads == 6 ? 0 : int(blockIdx.y);
    int seq = int(blockIdx.x);
    if constexpr (Heads == 24 && !Grouped && Path != Prefill::ReuseKV) {
        // Keep both KV heads of the active rows in the same part of the grid.
        // Complete the last batch even when there are fewer than 256 rows.
        if (p.total_q >= 4096 && p.num_pages <= qsa::UnionSegments) {
            constexpr int Chunk = 256;
            int const linear = seq + hk * p.total_q;
            int const base = (linear / (Chunk * 2)) * Chunk;
            int const remain = min(Chunk, p.total_q - base);
            int const local = linear - 2 * base;
            hk = local >= remain;
            seq = base + local - hk * remain;
        }
    }
    // The SM89 Union planner supplies one ownership bit per query in
    // seqused_q. Its rejected rows need the same range-checked gather as
    // the flat planner, including zero-length rows and interior holes.
    if constexpr (Path == Prefill::Row && Rows == 5 && Warps == 2) {
        if (p.qsa_any_fallback_ptr) {
            if (*p.qsa_any_fallback_ptr && p.seqused_q[seq])
                prefill_row<Heads, Heads == 6>(p, seq, hk, row_length(p, seq), 0, false,
                                               kv, exchange, ids, scratch);
            return;
        }
    }
    // Tail and fallback CTAs use the same group ID as the planner.

    // When ranking lengths, preserve the planner's row order.
    // On short uniform grids, odd positions in descending order own even row
    // IDs for an even grid. Bring active pair CTAs together. The mapping
    // stays bijective for odd grids and for any order of the plan.

    int const rev = p.total_q / 2;
    if constexpr (Pair && !DoubleRow && !Compact) {
        if (short_grid(p) && p.seqused_k[0] != 1024 && plan[union_group<5>(p.total_q - 1) + 1 + seq] == -1)
            return;
    }
    bool const simple = Pair && !rank_rows(p);
    int const pos = simple && !DoubleRow ? (seq < rev ? 2 * seq + 1 : 2 * (seq - rev)) : seq;
    // A grouped CTA can skip every row in an accepted group at once.
    int const group = union_group<Rows>(p.total_q - 1) - pos;
    // Skip an entire CTA when every strided row was accepted. Mask
    // unused lanes of the last sweep before looking up a group.
    if constexpr (Sweep) {
        int live = 0;
#pragma unroll
        for (int j = 0; j < SweepRows; j++) {
            int const idx = sweep_row(p.total_q, seq, j);
            int const full = plan[union_group<Rows>(max(0, idx))];
            live |= (idx >= 0) & ((full == 0) | (full > UnionTag));
        }
        if (!live)
            return;
    }
    int const start = Sweep ? 0 : Grouped ? first_row<Rows>(group) : 0;
    int const end = Sweep       ? SweepRows
                    : Grouped   ? min(p.total_q, first_row<Rows>(group + 1))
                    : DoubleRow ? 2
                                : 1;
#pragma unroll 1
    for (int i = start; i < end; ++i) {
        // The warp layout limits row IDs to 16 bits.
        // On long grids use one CTA for both rows. If they cannot be paired,
        // process both separately. In a ranked grid the two passes traverse
        // distinct halves of the permutation and only even rows start pairs.
        if constexpr (DoubleRow)
            if (i)
                __syncthreads();
        int const place = DoubleRow ? seq + i * int(gridDim.x) : pos;
        int const direct = DoubleRow ? 2 * ((p.total_q + 1) / 2 - 1 - seq) + i : p.total_q - 1 - pos;
        if constexpr (DoubleRow)
            if ((simple ? direct : place) >= p.total_q)
                continue;
        int const item = Grouped  ? 0
                         : simple ? ((row_length(p, direct) << 16) | direct)
                                  : plan[union_group<Rows>(p.total_q - 1) + 1 + place];
        if constexpr (Heads == 6 && !Pair && !Grouped && Warps == 2 && !Long)
            if (item == -1)
                return;
        int const row = Sweep ? sweep_row(p.total_q, seq, i) : Grouped ? i : item & 65535;
        if constexpr (Sweep)
            if (row < 0)
                return;
        int count = Grouped ? row_length(p, row) : item >> 16;
        int const code = plan[Grouped && !Sweep ? group : union_group<Rows>(row)];
        if (code && code <= UnionTag)
            continue;
        // Consult both groups even when the pair straddles a boundary.
        // Pair equal lengths with the same prefix. Both CTAs must agree.
        if constexpr (Pair) {
            // A packed row masks logits before applying the scale.
            // Both CTAs must fall back for nonpositive scales.
            int const common = code > UnionTag ? code - UnionTag : 0;
            int const length = count - common;
            constexpr int Limit = Compact ? 512 : DoubleRow ? 2051 : 2048;
            if (length >= 128 && length <= Limit &&
                (row ^ 1) < p.total_q &&
                ((row_length(p, row ^ 1) == count) & (code == plan[union_group<Rows>(row ^ 1)]) &
                 positive_scale(p, row) & positive_scale(p, row ^ 1))) {
                if (!(row & 1)) {
                    constexpr auto Layout = DoubleRow ? PairLayout::Wide
                                            : Compact ? PairLayout::Compact : PairLayout::Standard;
                    prefill_pair<Layout>(p, row, length, common, kv, ids, scratch);
                }
                if (!DoubleRow || simple)
                    return;
                continue;
            }
        }
        int const prefix = code ? code - UnionTag : 0;
        count -= prefix;
        int const *table = p.page_table + row * p.page_table_batch_stride + prefix;
        // Only the order changes. Either adjacent pair indicates a likely
        // sequential access pattern, even if the other straddles a page.
        constexpr int Threshold = 384;
        bool const reorder =
            count >= Threshold && ((unsigned(table[count - 1]) != unsigned(table[count - 2]) + 1u) &
                                   (unsigned(table[count - 3]) != unsigned(table[count - 4]) + 1u));

        if constexpr (Heads == 6) {
            if (!reorder) {
                prefill_row<Heads, true, Long>(p, row, hk, count, prefix, false, kv, exchange, ids, scratch);
                if constexpr (Grouped)
                    __syncthreads();
                continue;
            }
        }
        // The generic path handles every other length and order.
        if constexpr (Path == Prefill::WideTail) {
            if (prefix == JointPrefix && count == 515 && reorder)
                return prefill_row<24, false>(p, row, hk, 515, JointPrefix, true, kv, exchange, ids, scratch);
        }
        prefill_row<Heads, false, Long, Path == Prefill::Buckets>(
            p, row, hk, count, prefix, reorder, kv, exchange, ids, scratch);
        if constexpr (Grouped)
            __syncthreads();
    }
}


// Handle five short, highly overlapping lists from a large paged KV pool.
// The first 2048 slots must consist of unique aligned groups of four.
// Keep full physical addresses. Probe overflows, malformed groups and sparse
// unions leave all five rows to the normal fallback.
__global__ __launch_bounds__(128)
void fp8_block_union(Flash_fwd_params p, int *plan) {
    constexpr int N = 64;
    static_assert(BlockUnionSlots % N == 0);
    // Each of the five rows contributes at most three private tail slots.
    // Reserve a full tile for padding after the compacted addresses.
    constexpr int Ids = BlockUnionSlots / 4 + 5 * 3 + N;
    constexpr int Buckets = 4096;
    __shared__ __align__(128) Byte kt[N * 256], vt[N * 256], buf[2][4096];
    __shared__ __align__(16) int ids[Ids];
    __shared__ __align__(16) uint8_t flags[BlockUnionSlots];
    __shared__ float2 exchange[2][2][32], amax[2][64], denom[2][8];
    __shared__ int totals[4], lengths[5];
    int const base = blockIdx.x * 5;
    if (plan[base / 10] || rank_rows(p))
        return;
    int const t = threadIdx.x, warp = t / 32, lane = t % 32;
    auto const *a = p.page_table + base * p.page_table_batch_stride;
    static_assert(N * 256 >= Buckets * sizeof(unsigned));
    // The low 14 bits directly index the common contiguous case. Check
    // the full address to detect aliases before using this cheaper layout.
    unsigned *map = reinterpret_cast<unsigned *>(kt);
    unsigned *members = reinterpret_cast<unsigned *>(vt);
    for (int k = t; k < Buckets; k += 128) map[k] = 0;
    bool alias = false;
    bool bad = false;
    if (t < 5) {
        int const row = base + t;
        float const scale = qk_scale(p, row);
        int const len = p.seqused_k[row];
        lengths[t] = len;
        bad = len < 2048 || len > 2051 || !(scale > 0.f && isfinite(scale));
    }
    if (__syncthreads_or(bad)) return;
    unsigned const end = p.num_pages * 64;
    for (int r = 0; r < 5; ++r) {
        auto const *table = a + r * p.page_table_batch_stride;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            auto const *x = table + (j * 128 + t) * 4;
            unsigned const id = x[0], high = id & ~16383u;
            bad |= (id & 3) || id >= end || id + 1 != unsigned(x[1]) ||
                   id + 2 != unsigned(x[2]) || id + 3 != unsigned(x[3]);
            unsigned const old = atomicOr(&map[(id >> 2) & (Buckets - 1)], high | (1u << r));
            alias |= (old && (old & ~31u) != high) || (old & (1u << r));
        }
        if (t + 2048 < lengths[r]) bad |= unsigned(table[2048 + t]) >= end;
    }
    if (__syncthreads_or(bad)) return;
    bool const remap = __syncthreads_or(alias);
    constexpr unsigned Empty = ~0u;
    if (remap) {
        // Recycled physical pages often differ by multiples of 16K slots.
        // Rebuild with a full-address hash. Each bucket keeps the smaller
        // address and forwards the larger to the next bucket. Bound both
        // passes, leaving unresolvable groups to the original row kernel.
        auto bucket = [](unsigned id) { return ((id >> 2) * 2654435761u) >> 20; };
        for (int k = t; k < Buckets; k += 128) {
            map[k] = Empty;
            members[k] = 0;
        }
        __syncthreads();
        for (int r = 0; r < 5; ++r) {
            auto const *table = a + r * p.page_table_batch_stride;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned const id = table[(j * 128 + t) * 4];
                unsigned key = bucket(id), pending = id;
#pragma unroll 1
                for (int step = 0; step < 32; ++step) {
                    unsigned const old = atomicMin(map + key, pending);
                    if (old == pending || old == Empty) {
                        pending = Empty;
                        break;
                    }
                    pending = max(old, pending);
                    key = (key + 1) & (Buckets - 1);
                }
                bad |= pending != Empty;
            }
        }
        if (__syncthreads_or(bad)) return;
        // Resolve the final positions separately. Distinct maps allow concurrent
        // lookups without racing atomic updates to the membership masks.
        for (int r = 0; r < 5; ++r) {
            auto const *table = a + r * p.page_table_batch_stride;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned const id = table[(j * 128 + t) * 4];
                unsigned key = bucket(id);
#pragma unroll 1
                for (int step = 0; step < 15 && map[key] != id; ++step)
                    key = (key + 1) & (Buckets - 1);
                unsigned const old = atomicOr(members + key, 1u << r);
                bad |= map[key] != id || (old & (1u << r));
            }
        }
        if (__syncthreads_or(bad)) return;
    }
    // Compact deterministically across four warps. This keeps the FP8
    // reduction order independent of insertion order and graph replay.
    unsigned mask = 0;
#pragma unroll
    for (int j = 0; j < 32; ++j)
        mask |= unsigned(map[j * 128 + t] != (remap ? Empty : 0u)) << j;
    int count = __popc(mask), scan = count;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
        int const prev = __shfl_up_sync(0xffffffff, scan, step);
        if (lane >= step) scan += prev;
    }
    if (lane == 31) totals[warp] = scan;
    __syncthreads();
    int first = scan - count, groups = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (w < warp) first += totals[w];
        groups += totals[w];
    }
    int n = groups * 4;
    for (int r = 0; r < 5; ++r) n += lengths[r] - 2048;
    if (n > BlockUnionSlots)
        return;
    while (mask) {
        int const key = (__ffs(mask) - 1) * 128 + t;
        unsigned const entry = map[key];
        unsigned const v = remap ? members[key] : entry;
        unsigned const id = remap ? entry : ((entry & ~16383u) | (key << 2));
        ids[first] = id;
        uint16_t const tag = (~v & 255) * 257;
        reinterpret_cast<uint16_t *>(flags)[membership_index(first * 4) / 2] = tag;
        reinterpret_cast<uint16_t *>(flags)[membership_index(first * 4 + 2) / 2] = tag;
        ++first;
        mask &= mask - 1;
    }
    // Keep the unaligned tail private, including repeated occurrences.
    int k = groups * 4;
    for (int r = 0; r < 5; ++r) {
        if (2048 + t < lengths[r]) {
            ids[k + t - 3 * groups] = a[r * p.page_table_batch_stride + 2048 + t];
            flags[membership_index(k + t)] = ~(1u << r);
        }
        k += lengths[r] - 2048;
    }
    if (t + n < (n + N - 1) / N * N) {
        ids[n + t - 3 * groups] = a[0];
        flags[membership_index(n + t)] = 255;
    }
    // plan_rows uses reverse order when rank_rows is false. Its entries
    // encode nonnegative (length, row) pairs, leaving -1 for completed rows.
    if (t < 5)
        plan[union_group<10>(p.total_q - 1) + 1 + (p.total_q - 1 - base - t)] = -1;
    __syncthreads();
    compute_union<6, 5, true, true, N, UnionMode::Prepared>(
        p, plan, 0, base, 0, 5, -UnionTag - MaskedUnion - n, n, kt, vt, buf, ids,
        flags, exchange, amax, denom, groups);
}
} // namespace warp_detail
} // namespace qsa

// A packed prefill uses the cooperative planner's device flag. Smaller
// chunks select the schedule directly from seqused_k on the current stream.
namespace qsa::warp_detail {
// Each prefix CTA handles up to 64 query heads from a single KV head.
// Share only complete tiles. H6, H8 and H12 can also use 128 slots instead of 160.
template <int Heads, bool Direct = false, int Step = PrefixLayout<Heads>::Rows, bool Shifted = false>
__global__ __launch_bounds__(256) void flat_common(Flash_fwd_params p, int *plan, int const *enabled) {
    bool const local = !Direct && !enabled && local_prefix_plan(p);
    if (local) {
        if (plan[blockIdx.x] != -UnionTag) return;
    } else if (enabled ? !*enabled : (!Direct && !causal_tails(p))) return;
    constexpr int KV = PrefixLayout<Heads>::KV;
    constexpr int Group = PrefixLayout<Heads>::Rows, Threads = 256, Pairs = 4;
    constexpr int N = 160;
    static_assert(Step <= Group);
    int const block = blockIdx.x / KV, hk = blockIdx.x % KV;
    int const base = block * Step, rows = min(Step, p.total_q - base), t = threadIdx.x;
    auto table = p.page_table + base * p.page_table_batch_stride;
    __shared__ __align__(128) Byte kt[N * 256], vt[N * 256], buf[Pairs][4096];
    __shared__ float2 exchange[Pairs][2][32], denom[Pairs][8];
    __shared__ __align__(16) int ids[Direct ? 2304 : 2048 + 8];
    static_assert(!Shifted || (Direct && Heads == 24 && Step == 4));
    int offset[Step] = {};
    auto publish = [&](int n) {
        if (hk) return;
        if constexpr (Shifted) {
            // A negative code marks a completed nested group. Otherwise
            // the low 12 bits hold the common length, at most 2048.
            if (t < rows) plan[base + t] = n > 0 ? (offset[t] << 12) | n : n;
        } else if (!t) {
            plan[block] = local ? -UnionTag - n : n;
        }
    };
    // All KV head CTAs validate the same slots. A negative plan
    // entry means the nested CTA already wrote the complete result.
    if constexpr (Direct && Heads != 6) {
        if constexpr (Shifted) {
            // A rotated block list can begin at a different slot on either
            // side of a four-token boundary. Locate one candidate anchor,
            // then validate every slot below before issuing a shared load.
            bool same = true, full = true;
#pragma unroll
            for (int i = 0; i < Step; ++i) {
                same &= table[0] == table[i * p.page_table_batch_stride];
                full &= row_length(p, base + i) >= 1024;
            }
            if (!same) {
                if (!full) return publish(0);
                __shared__ int anchor[Step];
                if (t < Step) anchor[t] = t ? 1024 : 512;
                __syncthreads();
#pragma unroll
                for (int i = 1; i < Step; ++i) {
#pragma unroll
                    for (int j = t; j < 1024; j += Threads)
                        if (table[i * p.page_table_batch_stride + j] == table[512]) atomicMin(anchor + i, j);
                }
                __syncthreads();
                int const start = min(min(anchor[0], anchor[1]), min(anchor[2], anchor[3]));
#pragma unroll
                for (int i = 0; i < Step; ++i) offset[i] = anchor[i] - start;
            }
        } else if (table[0] != table[(rows - 1) * p.page_table_batch_stride]) {
            return publish(0);
        }
        if (p.seqused_k[base + rows - 1] < 2048) {
            int const n = nested_length<Heads, true, Step>(p, block);
            if (n) {
                publish(-1);
                __shared__ float2 corrections[Pairs][64];
                compute_union<Heads, Group, false, false, N>(
                    p, nullptr, block, base, hk, rows, n, n, kt, vt, buf, ids,
                    nullptr, exchange, corrections, denom);
                return;
            }
        }
    }
    // Check every KV head and compare slots by position.
    // Repeated slots retain their multiplicity and holes end the prefix.
    constexpr bool NarrowTiles = Heads == 6 || Heads == 8 || Heads == 12;
    int cut = 2048;
    if (t < rows * KV) {
        int const row = base + t / KV;
        int const available = min(2048, row_length(p, row)) - (Shifted ? offset[t / KV] : 0);
        cut = positive_scale(p, row, t % KV) ? max(0, available) : 0;
    }
#pragma unroll
    for (int k = 0; k < 2048; k += Threads) {
        int const j = k + t, ref = table[Shifted ? min(2047, j + offset[0]) : j];
        ids[j] = ref;
        int mismatch = unsigned(ref) >= unsigned(p.num_pages * p.page_size);
#pragma unroll
        for (int i = 1; i < Step; ++i) {
            int const k = Shifted ? min(2047, j + offset[i]) : j;
            mismatch |= table[min(i, rows - 1) * p.page_table_batch_stride + k] != ref;
        }
        if (mismatch) cut = min(cut, j);
    }
#pragma unroll
    for (int i = 16; i; i >>= 1) cut = min(cut, __shfl_xor_sync(0xffffffff, cut, i));
    if (!(t % 32)) ids[2048 + t / 32] = cut;
    __syncthreads();
    if (!t) {
#pragma unroll
        for (int i = 1; i < Threads / 32; ++i) cut = min(cut, ids[2048 + i]);
        // At medium overlap, leaving up to 159 slots in each
        // private tail costs more than an additional, narrower shared tile.
        int const full = cut / N * N;
        ids[2048] = NarrowTiles && full >= 480 ? max(full, cut / 128 * 128) : full;
    }
    __syncthreads();
    int const count = ids[2048];
    publish(count);
    if (!count) return;
    auto amax = reinterpret_cast<float2 (*)[64]>(exchange);
    if constexpr (NarrowTiles) {
        if (count % N != 0)
            return compute_union<Heads, Group, true, true, 128, UnionMode::Prefix, true>(
                p, nullptr, block, base, hk, rows, count, count, kt, vt, buf, ids, nullptr, exchange, amax, denom);
    }
    compute_union<Heads, Group, true, true, N, UnionMode::Prefix, true>(
        p, nullptr, block, base, hk, rows, count, count, kt, vt, buf, ids, nullptr, exchange, amax, denom);
}

template <int Heads, bool Direct = false, int Step = PrefixLayout<Heads>::Rows, bool Shifted = false>
__global__ __launch_bounds__(64) void flat_tail(
    Flash_fwd_params p, int const *plan, int const *enabled, int const *any_fallback, int const *lengths) {
    // The cooperative planner publishes either the prefix lengths or a
    // per-row fallback mask in the same buffer. Use one grid for both.
    int const row = blockIdx.x;
    int common, count, lead = 0;
    if (enabled && !*enabled) {
        if (!*any_fallback || !plan[row]) return;
        common = 0;
        count = min(p.seqlen_k, max(0, lengths[row]));
    } else {
        if (!Direct && !enabled && local_prefix_plan(p)) {
            int const code = plan[row / 10];
            if (code > -UnionTag) return;
            common = -UnionTag - code;
        } else {
            if (!Direct && !enabled && !causal_tails(p)) return;
            common = plan[Shifted ? row : row / Step];
            if constexpr (Shifted) {
                if (common < 0) return;
                lead = common >> 12;
                common &= 4095;
            }
        }
        if (Direct && common < 0) return;
        count = row_length(p, row) - common;
    }
    if (!count && common) return;
    constexpr int Bytes = Heads == 6 ? 3072 : PrefixLayout<Heads>::QueryRows * 256;
    __shared__ __align__(128) Byte kv[2][8192], scratch[Bytes];
    __shared__ __align__(16) std::conditional_t<(PrefixLayout<Heads>::Group <= 8), float, float2> exchange[8][2];
    __shared__ __align__(16) int ids[128];
    prefill_row<Heads, true, false, false, true, Shifted>(
        p, row, blockIdx.y, count, common, false, kv, exchange, ids, scratch, lead);
}

template <int Heads>
__global__ __launch_bounds__(64) void compact_tail(
    Flash_fwd_params p, int const *plan, int const *enabled, int const *any_fallback, int const *lengths) {
    // Reuse each block across compact requests. Preserve the one-row
    // schedule above for longer lists to keep the inner loop fully resident.
    bool const fallback = !*enabled;
    if (fallback && !*any_fallback) return;
    __shared__ __align__(128) Byte kv[2][8192], scratch[PrefixLayout<Heads>::Group * 256];
    __shared__ __align__(16) float2 exchange[8][2];
    __shared__ __align__(16) int ids[128];
    for (int row = blockIdx.x; row < p.total_q; row += gridDim.x) {
        if (fallback && !plan[row]) continue;
        int const common = fallback ? 0 : plan[row / PrefixLayout<Heads>::Rows];
        int const count = fallback ? min(p.seqlen_k, max(0, lengths[row])) : row_length(p, row) - common;
        if (common < 0 || (!count && common)) continue;
        prefill_row<Heads, true, false, false, true>(p, row, blockIdx.y, count, common, false, kv, exchange, ids, scratch);
        __syncthreads();
    }
}
} // namespace qsa::warp_detail

template<int Heads, int Step = qsa::PrefixLayout<Heads>::Rows, bool Shifted = false>
static void launch_flat_groups(Flash_fwd_params const& p, int *plan, hggcStream_t stream,
                               int const *enabled = nullptr, int const *any_fallback = nullptr,
                               int const *lengths = nullptr) {
    using namespace qsa::warp_detail;
    constexpr int B = Step, KV = qsa::PrefixLayout<Heads>::KV;
    flat_common<Heads, true, Step, Shifted><<<((p.total_q + B - 1) / B) * KV, 256, 0, stream>>>(p, plan, enabled);
    if constexpr (qsa::PrefixLayout<Heads>::Group == 16) {
        // Heavy page padding is common for many short requests. Bound
        // the fallback grid so a dense plan can retire it cheaply.
        if (enabled && 2LL * p.num_pages * p.page_size >= 3LL * p.total_q) {
            compact_tail<Heads><<<dim3(1024, KV), 64, 0, stream>>>(p, plan, enabled, any_fallback, lengths);
            return;
        }
    }
    flat_tail<Heads, true, Step, Shifted><<<dim3(p.total_q, KV), 64, 0, stream>>>(p, plan, enabled, any_fallback, lengths);
}

void run_qsa_flat_prefix(Flash_fwd_params const &p, int *plan, hggcStream_t stream, int const *enabled,
                        int const *any_fallback, int const *lengths) {
    using namespace qsa::warp_detail;
    if (p.h != 6 && p.h != 24) {
        // On a failed probe the plan contains per-row fallback flags.
        switch (p.h) {
            case 12: return launch_flat_groups<12>(p, plan, stream, enabled, any_fallback, lengths);
            case 16: return launch_flat_groups<16>(p, plan, stream, enabled, any_fallback, lengths);
            case 32: return launch_flat_groups<32>(p, plan, stream, enabled, any_fallback, lengths);
            case 64: return launch_flat_groups<64>(p, plan, stream, enabled, any_fallback, lengths);
        }
    }
    if (p.h == 6) {
        flat_common<6><<<(p.total_q + 9) / 10, 256, 0, stream>>>(p, plan, enabled);
        flat_tail<6><<<p.total_q, 64, 0, stream>>>(p, plan, enabled, any_fallback, lengths);
        return;
    }
    int const groups = (p.total_q + 4) / 5;
    flat_common<24><<<2 * groups, 256, 0, stream>>>(p, plan, enabled);
    // A batch that fills most of its KV pool can contain many short
    // requests. Bound the empty tail grid when the regular planner wins.
    if (enabled && 5LL * p.total_q >= 4LL * p.num_pages * p.page_size) {
        int const rows = std::min(p.total_q, 32 * std::max(1, p.num_sm));
        compact_tail<24><<<dim3(rows, 2), 64, 0, stream>>>(p, plan, enabled, any_fallback, lengths);
    } else {
        flat_tail<24><<<dim3(p.total_q, 2), 64, 0, stream>>>(p, plan, enabled, any_fallback, lengths);
    }
}

template <int Heads, int B> static void launch_union(Flash_fwd_params &p, int *plan, hggcStream_t stream) {
    using namespace qsa::warp_detail;
    if constexpr (Heads == 6 && B == 5) {
        // Seven four-row CTAs per SM fit one wave on the 39-SM part.
        if (p.total_q >= 1024 && p.total_q <= 2 * 39 * 14 && !(p.total_q & 3) &&
            p.num_pages > qsa::UnionSegments && p.num_pages < 1024 && p.seqlen_k == 2048) {
            // Use separate grids so the sliding tile does not limit occupancy
            // of the two-warp short-list kernel. Both hints read device data.
            fp8_shared_h6<<<(p.total_q + 4) / 5, 128, 0, stream>>>(p, plan);
            if (p.num_pages <= qsa::UnionPages)
                fp8_adaptive_h6<true><<<p.total_q, 64, 0, stream>>>(p, plan);
            else
                fp8_adaptive_h6<false><<<p.total_q, 64, 0, stream>>>(p, plan);
            return;
        }
    }
    constexpr int Threads = Heads == 6 && B == 5 ? 128 : 256;
    int const groups = qsa::union_groups(p);
    dim3 const grid(groups, p.h_k);
    if constexpr (Heads == 24) {
        if (compact_nested_shape(p)) {
            nested_small<24><<<grid, Threads, 0, stream>>>(p);
        }
    }
    if constexpr (B == 10) {
        union_plan<B, false><<<groups, 256, 0, stream>>>(p, plan);
        fp8_qsa_union<Heads, B><<<grid, Threads, 0, stream>>>(p, plan);
    } else if (qsa::can_pack_union(p)) {
        bool const fuse = Heads == 6 && p.total_q >= 1024 && p.total_q <= 2 * 39 * 14 &&
                          !(p.total_q & 1) && p.num_pages > qsa::UnionSegments;
        if (!fuse) {
            if (Heads == 6 && split_fallback(p))
                union_plan<5, true, true, false, true><<<groups, 256, 0, stream>>>(p, plan);
            else if (p.num_pages > qsa::UnionPages)
                union_plan<B, true, true><<<groups, 256, 0, stream>>>(p, plan);
            else if (p.num_pages <= qsa::UnionSegments)
                union_plan<B, true, false, true><<<groups, 256, 0, stream>>>(p, plan);
            else
                union_plan<B, true><<<groups, 256, 0, stream>>>(p, plan);
        }
        // H6 remaps above UnionPages. H24 can use 16-bit slots up to 1024 pages.
        if constexpr (Heads == 6) {
            if (fuse) {
                if (p.num_pages > qsa::UnionPages)
                    fp8_qsa_union<6, 5, true, true, 96, true><<<grid, 128, 0, stream>>>(p, plan);
                else
                    fp8_qsa_union<6, 5, true, false, 96, true><<<grid, 128, 0, stream>>>(p, plan);
            } else if (p.total_q >= 1024 && p.total_q < 2048) {
                if (p.num_pages <= qsa::UnionPages)
                    fp8_qsa_union<Heads, B, true, false, 96><<<grid, Threads, 0, stream>>>(p, plan);
                else
                    fp8_qsa_union<Heads, B, true, true, 96><<<grid, Threads, 0, stream>>>(p, plan);
            } else if (p.num_pages > qsa::UnionPages)
                fp8_qsa_union<Heads, B, true, true><<<grid, Threads, 0, stream>>>(p, plan);
            else
                fp8_qsa_union<Heads, B, true><<<grid, Threads, 0, stream>>>(p, plan);
        } else {
            if (p.num_pages <= qsa::UnionSegments && p.total_q < 2048)
                fp8_qsa_union<24, 5, true, false, 192><<<grid, Threads, 0, stream>>>(p, plan);
            else if (p.num_pages > 1024 && p.total_q < 1024)
                fp8_qsa_union<24, 5, true, true, 128><<<grid, Threads, 0, stream>>>(p, plan);
            else if (p.num_pages > 1024)
                fp8_qsa_union<Heads, B, true, true><<<grid, Threads, 0, stream>>>(p, plan);
            else
                fp8_qsa_union<Heads, B, true><<<grid, Threads, 0, stream>>>(p, plan);
        }
    } else if constexpr (Heads == 24) {
        // On smaller caches the union CTA validates the prefix itself.
        if (p.num_pages < 32 && p.total_q < 1280) {
            nested_small<24><<<grid, Threads, 0, stream>>>(p);
            return;
        }
        if (p.num_pages >= 32)
            union_plan<B, false><<<groups, 256, 0, stream>>>(p, plan);
        // Larger nested groups amortize the wider tile. Short grids
        // finish earlier with a smaller final tile.
        if (p.total_q >= 1280)
            fp8_qsa_union<Heads, B><<<grid, Threads, 0, stream>>>(p, plan);
        else
            fp8_qsa_union<Heads, B, false, false, 96><<<grid, Threads, 0, stream>>>(p, plan);
    }
    // Outside the compact page-map range, try two five-row unions
    // per rejected ten-row group. The fallback still owns every unmarked
    // row, including the final partial group. Packed byte offsets are u32.
    if constexpr (Heads == 6 && B == 10) {
        if (p.num_pages > qsa::UnionLargePages && p.num_pages <= (1 << 18) &&
            p.seqlen_k == 2051 && p.total_q >= 3072 && !group_fallback(p))
            fp8_block_union<<<p.total_q / 5, 128, 0, stream>>>(p, plan);
    }
    // On short H6 grids use a wider row CTA to reduce tail latency.
    if constexpr (Heads == 6 && B == 5) {
        if (p.total_q < 1024) {
            fp8_qsa_prefill<Heads, B, Prefill::Row, 4><<<dim3(p.total_q, p.h_k), 128, 0, stream>>>(p, plan);
            return;
        }
        // A long pair uses a 32-bit tagged slot instead of separate arrays.
        // Its smaller grid avoids launching an idle CTA for every pair.
        if (short_grid(p)) {
            if (p.num_pages >= 1024)
                fp8_short_h6<true><<<p.total_q / 2, 64, 0, stream>>>(p, plan);
            else
                fp8_short_h6<false><<<p.total_q / 2, 64, 0, stream>>>(p, plan);
        }
        if (pair_grid(p)) {
            // Reuse the unused high half of the slot array on small caches.
            // With more pages the separate buffer balances the number of
            // concurrent gathers against cache pressure.
            if (large_pair_grid(p))
                fp8_qsa_prefill<6, 5, Prefill::LargePair>
                    <<<(p.total_q + 1) / 2, 64, 0, stream>>>(p, plan);
            else if (p.num_pages <= qsa::UnionPages)
                fp8_qsa_prefill<Heads, B, Prefill::CompactPair>
                    <<<dim3(p.total_q, p.h_k), 64, 0, stream>>>(p, plan);
            else
                fp8_qsa_prefill<Heads, B, Prefill::Pair><<<dim3(p.total_q, p.h_k), 64, 0, stream>>>(p, plan);
            return;
        }
        // Interleave adjacent CTAs within each chunk. Incomplete chunks
        // use the same bounds checks as a fully rejected group.
        if (split_fallback(p)) {
            constexpr int Chunk = SweepSpan * SweepRows;
            int const blocks = (p.total_q + Chunk - 1) / Chunk * SweepSpan;
            // Limit simultaneous random gathers to preserve cache locality.
            fp8_qsa_prefill<6, 5, Prefill::Sweep>
                <<<blocks, 64, 11520, stream>>>(p, plan);
            return;
        }
    }
    // Large grids share one fallback CTA per group. Small H24 caches also favor this path.
    if (group_fallback(p))
        fp8_qsa_prefill<Heads, B, Prefill::Group><<<grid, 64, 0, stream>>>(p, plan);
    else {
        // Reuse a single KV buffer for short H24 grids over large physical caches.
        // Larger grids favor overlapping the two transfers instead.
        int padding = 0;
        if constexpr (Heads == 24) {
            if (p.num_pages > 1024 && p.num_pages <= qsa::UnionLargePages && p.total_q <= 4096) {
                fp8_qsa_prefill<24, 5, Prefill::ReuseKV>
                    <<<dim3(p.total_q, p.h_k), 64, 0, stream>>>(p, plan);
                return;
            }
            if (p.num_pages > qsa::UnionPages && p.num_pages <= 1024 && p.total_q >= 4096 &&
                p.seqlen_k == 2051) {
                fp8_qsa_prefill<24, 5, Prefill::WideTail>
                    <<<dim3(p.total_q, p.h_k), 64, 3584, stream>>>(p, plan);
                return;
            }
            if (p.num_pages <= 1024)
                padding = 3584;
        }
        if constexpr (Heads == 6 && B == 5) {
            // A longer grid can amortize the tighter register limit. On a short
            // grid the ordinary gather can use more registers.
            if (p.total_q >= 3072 && p.num_pages >= 512) {
                int tsm = p.num_pages > 1024 ? 2048 : 2560;
                fp8_qsa_prefill<6, 5, Prefill::LongRow><<<p.total_q, 64, tsm, stream>>>(p, plan);
                return;
            }
            if (p.num_pages >= 2048 && p.total_q <= 2048)
                padding = 7680;
            else if (p.num_pages > 1024 && p.num_pages < 2048)
                padding = 5632;
            else
                padding = 2560;
        }
        if constexpr (B == 5) {
            if ((Heads == 6 && short_grid(p) && p.num_pages >= 2048) ||
                (Heads == 24 && p.num_pages <= qsa::UnionSegments && p.total_q >= 4096 && p.seqlen_k == 2051)) {
                fp8_qsa_prefill<Heads, B, Prefill::Buckets>
                    <<<dim3(p.total_q, p.h_k), 64, padding, stream>>>(p, plan);
                return;
            }
        }
        fp8_qsa_prefill<Heads, B><<<dim3(p.total_q, p.h_k), 64, padding, stream>>>(p, plan);
    }
}
void run_qsa_fp8_union_fallback(Flash_fwd_params const &p, hggcStream_t stream) {
    using qsa::warp_detail::fp8_qsa_prefill;
    dim3 const grid(p.total_q, p.h_k);
    if (p.h == 24)
        fp8_qsa_prefill<24, 5><<<grid, 64, 0, stream>>>(p, nullptr);
    else
        fp8_qsa_prefill<6, 5><<<grid, 64, 0, stream>>>(p, nullptr);
}

void run_qsa_fp8_prompt(Flash_fwd_params const& p, int *plan, hggcStream_t stream, bool four_rows) {
    // Only the H24 paged path can request the short nested-only kernel.
    if (!plan) {
        qsa::warp_detail::nested_small<24, true><<<dim3(qsa::union_groups(p), 2), 256, 0, stream>>>(p);
        return;
    }
    switch (p.h) {
        case 3:  return launch_flat_groups<3>(p, plan, stream);
        case 6:  return launch_flat_groups<6>(p, plan, stream);
        case 8:  return launch_flat_groups<8>(p, plan, stream);
        case 12:
            if (four_rows) return launch_flat_groups<12, 4>(p, plan, stream);
            return launch_flat_groups<12>(p, plan, stream);
        case 16: return launch_flat_groups<16>(p, plan, stream);
        case 24:
            if (four_rows && qsa_aligned_groups(p)) return launch_flat_groups<24, 4, true>(p, plan, stream);
            if (four_rows) return launch_flat_groups<24, 4>(p, plan, stream);
            return launch_flat_groups<24>(p, plan, stream);
        case 32: return launch_flat_groups<32>(p, plan, stream);
        case 64: return launch_flat_groups<64>(p, plan, stream);
    }
}

void run_qsa_fp8_union(Flash_fwd_params &p, int *plan, hggcStream_t stream) {
    if (qsa_small_prompt(p)) {
        // Short prefixes fit a single group CTA. Skip the bitmap and
        // scheduling grids. Rejected groups fall back within the CTA.
        dim3 grid(qsa::union_groups(p), p.h_k);
        if (p.h == 6) qsa::warp_detail::nested_small<6><<<grid, 256, 0, stream>>>(p);
        else qsa::warp_detail::nested_small<24><<<grid, 256, 0, stream>>>(p);
        return;
    }
    if (p.h == 24) {
        launch_union<24, 5>(p, plan, stream);
    } else if (qsa::use_ten_rows(p))
        launch_union<6, 10>(p, plan, stream);
    else
        launch_union<6, 5>(p, plan, stream);
    if (qsa_flat_prefix_shape(p)) run_qsa_flat_prefix(p, plan, stream);
}
#endif
