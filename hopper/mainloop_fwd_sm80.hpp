/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>

#include "cute/tensor.hpp"

#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "pack_gqa.h"
#include "paged_kv.h"
#include "rotary.h"
#include "utils.h"
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
#include "paired_kv_fwd_sm80.hpp"
#endif
#include "fused_softmax.h"
#ifdef FLASHATTENTION_QSA_FP8
#include "qsa/fp8_mma.h"
#endif
#ifdef USE_PPU
#include "qsa/mma_sm80_m8.h"
#endif

namespace flash {

using namespace cute;

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
template<typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80_pfa2(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                                   Tensor4 const& tCsB, TiledMma tiled_mma,
                                   TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                                   ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
    Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    #pragma hggc mmatiestrictly
    {
        cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
        cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i + 1 < size<2>(tCrA)) {
                cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
                cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
            }
            if (i == 0) { fn(); }
            __ppu_sched_bound();
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
    }
}

#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
namespace decoupled_d256_detail {
template <bool Check_inf, typename TensorS, typename SoftmaxT, typename TensorP,
          typename PrefillV, typename MmaStep>
CUTLASS_DEVICE void run_masked_pv_schedule(
        TensorS &acc_s, SoftmaxT &softmax, TensorP &P,
        PrefillV const& prefill_v, MmaStep const& mma_step) {
    auto rc = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
    static_assert(decltype(size(acc_s))::value == 32);
    static_assert(decltype(size<0>(rc))::value == 2 && decltype(size<1>(rc))::value == 16);
    static_assert(decltype(size<1>(P))::value == 1 && decltype(size<2>(P))::value == 4);
    auto packed_p = recast<cutlass::Array<cutlass::bfloat16_t, 2>>(P);
    static_assert(decltype(size(packed_p))::value == 16);
    cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2> convert_pair;
    float const max_scaled[2] = {
        Check_inf && softmax.row_max(0) == -INFINITY ? 0.f : softmax.row_max(0) * softmax.softmax_scale_log2,
        Check_inf && softmax.row_max(1) == -INFINITY ? 0.f : softmax.row_max(1) * softmax.softmax_scale_log2};
    float sum0 = softmax.row_sum(0), sum1 = softmax.row_sum(1);
    constexpr int Count = sizeof(PvSchedule<Check_inf>::events) / sizeof(PvEvent);
    // Keep the scale, exp, pack and MMA events in this order. The first V
    // load starts the ring. Its later refills are driven by the MMA steps.
    static constexpr int event_order[] = {
        37, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14,
        15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
        31, 32, 33, 34, 35, 38, 36, 39, 40, 41, 42, 43, 45, 44, 46, 47,
        48, 49, 50, 52, 51, 53, 55, 54, 57, 56, 58, 77, 59, 60, 79, 61,
        63, 92, 62, 64, 94, 67, 65, 98, 69, 70, 99, 71, 72, 102, 73, 74,
        103, 75, 76, 106, 78, 80, 107, 81, 83, 110, 84, 86, 111, 87, 88, 114,
        89, 90, 115, 91, 93, 118, 95, 124, 120, 122, 125, 126, 132, 127, 135, 128,
        138, 130, 147, 131, 149, 133, 150, 134, 151, 136, 155, 137, 157, 139, 158, 141,
        159, 142, 163, 144, 165, 146, 166, 175, 167, 169, 170, 171, 173, 176, 206, 177,
        207, 179, 208, 181, 210, 184, 185, 187, 189, 192, 193, 195, 197, 200, 201, 203,
        205, 213, 214, 217, 218, 219, 223, 224, 227, 228, 229, 233, 234, 236, 237, 238,
        239,
    };
    static_assert(Count == 240, "D256/V256 PV schedule must be complete");
    #pragma hggc mmatiestrictly
    {
        for_each(make_int_sequence<sizeof(event_order) / sizeof(event_order[0])>{}, [&](auto index) {
            constexpr PvEvent e = PvSchedule<Check_inf>::events[event_order[decltype(index)::value]];
            if constexpr (e.op == PvOp::Scale) {
                rc(Int<e.a>{}, Int<e.b>{}) = fmaf(rc(Int<e.a>{}, Int<e.b>{}),
                    softmax.softmax_scale_log2, -max_scaled[e.a]);
            } else if constexpr (e.op == PvOp::Exp) {
                rc(Int<e.a>{}, Int<e.b>{}) = exp2f(rc(Int<e.a>{}, Int<e.b>{}));
            } else if constexpr (e.op == PvOp::Sum) {
                float &sum = e.a == 0 ? sum0 : sum1;
                if constexpr (e.c == 0) {
                    asm volatile("ppu.add.f32 %0, %1, %2;\n" : "=f"(sum)
                        : "f"(sum), "f"(rc(Int<e.a>{}, Int<e.b>{})));
                } else {
                    asm volatile("ppu.add.f32 %0, %1, %2;\n" : "=f"(sum)
                        : "f"(rc(Int<e.a>{}, Int<e.b>{})), "f"(sum));
                }
            } else if constexpr (e.op == PvOp::Pack) {
                cutlass::Array<float, 2> pair;
                pair[0] = rc(Int<e.b>{}, Int<e.c>{});
                pair[1] = rc(Int<e.b>{}, Int<e.c + 1>{});
                packed_p.data()[e.a] = convert_pair(pair);
            } else if constexpr (e.op == PvOp::Load) {
                // The first original load marks V-read readiness. Preload the
                // window there; later refills follow each MMA.
                if constexpr (e.a == 0 && e.b == 0) { prefill_v(); }
            } else if constexpr (e.op == PvOp::Mma) {
                if constexpr (e.a == 0 && (e.b == 0 || e.b == 2)) {
                    // Keep both running sums as explicit machine inputs
                    // before this PV slice, preserving their reduction order.
                    auto p_bits = cute::recast<uint32_t>(P);
                    static_assert(decltype(size<0>(p_bits))::value == 4);
                    // PPU LUT 0xf0 selects P bit for bit; both sum inputs
                    // retain the dependency without changing P.
                    asm volatile("ppu.lop3.b32 %0, %1, %2, %3, %4;\n"
                        : "=r"(p_bits(_0{}, _0{}, Int<e.b>{}))
                        : "r"(p_bits(_0{}, _0{}, Int<e.b>{})),
                          "r"(__float_as_uint(sum0)), "r"(__float_as_uint(sum1)), "n"(0xf0));
                }
                mma_step(Int<e.b * 16 + e.a>{});
            }
            if constexpr (e.op == PvOp::Mma) { __ppu_sched_bound(); }
        });
    }
    softmax.row_sum(0) = sum0;
    softmax.row_sum(1) = sum1;
}

}
template<typename Element, bool First, bool ReuseQ, bool EarlyPrefetch = false, bool DirectCacheQ = false, bool RotateM64 = false,
         int NPitch = 256, int DPitch = 512, typename TensorS, typename TensorQ, typename TensorK,
         typename SmemQ, typename SmemK, typename TiledMma, typename Hook, typename SyncHook,
         typename CachedQ>
CUTLASS_DEVICE void gemm_sm80_group4_paired_qk(
        TensorS &tSrS, TensorQ &tSrQ_cur, TensorK &tSrK,
        SmemQ const& sQ, SmemK const& sK, TiledMma tiled_mma_qk,
        int thread_idx, Hook qk_prefetch, SyncHook wait_k, CachedQ& cached_q) {
    int const warp_id = __ppu_read_firstlane(thread_idx >> 5);
    int const q_warp_base = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sQ.data())) >> 4) + warp_id * 256);
    int const k_base_s = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sK.data())) >> 4));
    // Read the same bijection of D for both operands in each warp, including Q fragments retained across tiles.
    constexpr bool DoRotate = (decltype(cute::size<0>(sQ))::value == 128) || RotateM64;
    int const pair_xor = (DoRotate && decltype(cute::size<0>(sQ))::value == 128) ? ((warp_id >> 2) & 1) : 0;
    int const col_xor = DoRotate ? (warp_id & 3) : 0;
    auto load_q_atom = [&](auto atom_c, auto&& q_frag) {
        constexpr int Atom = decltype(atom_c)::value;
        int const pair = (Atom / 8) ^ pair_xor;
        constexpr int sub = (Atom / 4) % 2;
        int const col = (Atom % 4) ^ col_xor;
        constexpr int Lbo = 64 + (sub == 0 ? 1 : -1);
        int const addr = q_warp_base + pair * (int(cute::size<0>(sQ)) * 16) + sub + col * 2;
        auto read_q = [&](auto&& frag) {
            auto* dst = reinterpret_cast<int*>(cute::raw_pointer_cast(frag.data()));
            cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(dst, addr, Lbo, 128, 0);
        };
        if constexpr (ReuseQ && Atom < decltype(cute::size<1>(cached_q))::value) {
            auto saved = cached_q(_, atom_c);
            if constexpr (First) { read_q(saved); }
            if constexpr (!DirectCacheQ) { cute::copy(saved, q_frag); }
        } else {
            read_q(q_frag);
        }
    };
    auto load_k_atom = [&](auto atom_c, auto ntile_c, auto&& k_frag) {
        constexpr int Atom = decltype(atom_c)::value;
        constexpr int nt = decltype(ntile_c)::value;
        int const pair = (Atom / 8) ^ pair_xor;
        constexpr int sub = (Atom / 4) % 2;
        int const col = (Atom % 4) ^ col_xor;
        constexpr int Sbo = 128 + (sub == 0 ? 1 : -1);
        int const addr = k_base_s + nt * NPitch + pair * DPitch + sub + col * 2;
        auto* dst = reinterpret_cast<int*>(cute::raw_pointer_cast(k_frag.data()));
        cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(dst, addr, 64, Sbo, 0);
    };
    #pragma hggc mmatiestrictly
    {
        load_q_atom(cute::_0{}, tSrQ_cur(_, cute::_0{}, cute::_0{}));
        wait_k();
        if constexpr (EarlyPrefetch) { qk_prefetch(); }
        load_k_atom(cute::_0{}, cute::_0{}, tSrK(_, cute::_0{}, cute::_0{}));
        load_k_atom(cute::_0{}, cute::_1{}, tSrK(_, cute::_1{}, cute::_0{}));
        if constexpr (!EarlyPrefetch) { qk_prefetch(); }
        load_q_atom(cute::_1{}, tSrQ_cur(_, cute::_0{}, cute::_1{}));
        load_k_atom(cute::_1{}, cute::_0{}, tSrK(_, cute::_0{}, cute::_1{}));
        load_k_atom(cute::_1{}, cute::_1{}, tSrK(_, cute::_1{}, cute::_1{}));
        cute::for_each(cute::make_int_sequence<16>{}, [&](auto kc) {
            constexpr int ik = decltype(kc)::value;
            if constexpr (ik + 2 < 16) {
                load_q_atom(cute::Int<ik + 2>{}, tSrQ_cur(_, cute::_0{}, cute::Int<ik + 2>{}));
                load_k_atom(cute::Int<ik + 2>{}, cute::_0{}, tSrK(_, cute::_0{}, cute::Int<ik + 2>{}));
                load_k_atom(cute::Int<ik + 2>{}, cute::_1{}, tSrK(_, cute::_1{}, cute::Int<ik + 2>{}));
            }
            __ppu_sched_bound();
            if constexpr (DirectCacheQ && ReuseQ && ik < decltype(cute::size<1>(cached_q))::value) {
                cute::gemm(tiled_mma_qk, cached_q(_, kc), tSrK(_, cute::_0{}, kc), tSrS(_, cute::_0{}, cute::_0{}));
                cute::gemm(tiled_mma_qk, cached_q(_, kc), tSrK(_, cute::_1{}, kc), tSrS(_, cute::_0{}, cute::_1{}));
            } else {
                cute::gemm(tiled_mma_qk, tSrQ_cur(_, cute::_0{}, kc), tSrK(_, cute::_0{}, kc), tSrS(_, cute::_0{}, cute::_0{}));
                cute::gemm(tiled_mma_qk, tSrQ_cur(_, cute::_0{}, kc), tSrK(_, cute::_1{}, kc), tSrS(_, cute::_0{}, cute::_1{}));
            }
        });
    }
}

// Both paths call this only after the first, fully initialized tile.
// BF16 M128,N32: a P register fragment is exactly one 16-column score tile.
template<int Phase, typename Scores, typename PAcc, typename P, typename SM>
CUTLASS_DEVICE void prepare_paired_probs(Scores& acc, PAcc& fp, P& probs, SM& sm) {
    auto score = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
    static_assert(decltype(size<0>(score))::value == 2 && decltype(size<1>(score))::value == 8);
    static_assert(decltype(size<0>(fp))::value == 8 && decltype(size<2>(fp))::value == 2);
    if constexpr (Phase == -1) {
        sm.template online_softmax<false, false, true>(acc);
        {
            auto src = fp(_, cute::_0{}, cute::Int<0>{});
            auto dst = probs(_, cute::_0{}, cute::Int<0>{});
            flash::convert_type_out(src, dst);
        }
    }
    if constexpr (Phase == 7) {
        {
            auto src = fp(_, cute::_0{}, cute::Int<1>{});
            auto dst = probs(_, cute::_0{}, cute::Int<1>{});
            flash::convert_type_out(src, dst);
        }
    }
}

// Interleaved BF16 after the first tile. Scale and exponentiate before
// the first PV. The row reduction reads the FP32 scores, which remain live
// while PV consumes a separate BF16 fragment. Positive phases are PV steps.
template<int Phase, bool MaskQuads = false, typename Scores, typename PAcc, typename P, typename SM>
CUTLASS_DEVICE void prepare_interleaved_probs(Scores& acc, PAcc& fp, P& probs, SM& sm, uint32_t mask = 0, int tid = 0) {
    auto score = make_tensor(acc.data(), flash::convert_layout_acc_rowcol(acc.layout()));
    static_assert(decltype(size<0>(score))::value == 2 && decltype(size<1>(score))::value == 8);
    static_assert(decltype(size<0>(fp))::value == 8 && decltype(size<2>(fp))::value == 2);
    if constexpr (Phase == -2) {
        float const scale = sm.softmax_scale_log2;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            float const mx = sm.row_max(i) * scale;
            #pragma unroll
            for (int k = 0; k < 8; ++k) { score(i,k) = score(i,k) * scale - mx; }
        }
    }
    if constexpr (Phase == -1) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if constexpr (MaskQuads) {
                    // Each adjacent pair belongs to the same four-token mask bit.
                    int const shift = (tid & 3) * 2 + 8 * (k / 2);
                    score(i,k) = (mask & (1u << shift)) ? exp2f(score(i,k)) : 0.f;
                } else {
                    score(i,k) = exp2f(score(i,k));
                }
            }
        }
        auto src = fp(_, cute::_0{}, cute::Int<0>{});
        auto dst = probs(_, cute::_0{}, cute::Int<0>{});
        flash::convert_type_out(src, dst);
    }
    if constexpr (Phase == 6) { flash::reduce_sum<false, false>(score, sm.row_sum); }
    if constexpr (Phase == 9) {
        auto src = fp(_, cute::_0{}, cute::Int<1>{});
        auto dst = probs(_, cute::_0{}, cute::Int<1>{});
        flash::convert_type_out(src, dst);
    }
}

template<typename Element, int VDepth, int Columns, int NPitch = 256, int DPitch = 512, typename TensorO, typename TensorP, typename TensorV,
         typename SmemV, typename TiledMma, typename Hook>
CUTLASS_DEVICE void gemm_rs_sm80_group4_paired_v(
        TensorO &tOrO, TensorP &tOrP, TensorV &tOrV,
        SmemV const& sV, TiledMma tiled_mma, Hook prepare_p) {
    int const v_base_s = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sV.data())) >> 4));
    static_assert(Columns == 8 || Columns == 16);
    // Visit both K tiles of each output stripe in order. Narrower stripes
    // reuse accumulators sooner without changing either dot product.
    auto k_tile = [](int ord) constexpr { return (ord / Columns) % 2; };
    auto n_idx = [](int ord) constexpr { return (ord / (2 * Columns)) * Columns + ord % Columns; };
    auto v_buf = cute::make_tensor<Element>(cute::make_shape(cute::shape<0>(tOrV), cute::Int<VDepth>{}));
    auto load_v_ord = [&](auto ord_c, auto&& v_frag) {
        constexpr int ord = decltype(ord_c)::value;
        constexpr int KTile = k_tile(ord);
        constexpr int NIdx = n_idx(ord);
        constexpr int band = NIdx / 4;
        constexpr int pair = band / 2;
        constexpr int sub = band & 1;
        constexpr int col = (NIdx % 4) * 2;
        int const addr = v_base_s + pair * DPitch + sub + KTile * NPitch + col;
        auto* dst = reinterpret_cast<int*>(cute::raw_pointer_cast(v_frag.data()));
        cute::PPU0015_TSM_LD_SWZL_IMPL<Element, true, false>()(dst, addr, 128, 64, 0);
    };
    #pragma hggc mmatiestrictly
    {
        cute::for_each(cute::make_int_sequence<VDepth>{}, [&](auto i) {
            load_v_ord(i, v_buf(_, i));
            // Four V fragments can be in flight during softmax and conversion.
            static_assert(VDepth >= 4);
            if constexpr (decltype(i)::value == 3) { prepare_p(cute::Int<-1>{}); }
        });
        __ppu_sched_bound();
        cute::for_each(cute::make_int_sequence<32>{}, [&](auto ord_c) {
            constexpr int ord = decltype(ord_c)::value;
            constexpr int slot = ord % VDepth;
            cute::gemm(tiled_mma, tOrP(_, cute::_0{}, cute::Int<k_tile(ord)>{}),
                       v_buf(_, cute::Int<slot>{}), tOrO(_, cute::_0{}, cute::Int<n_idx(ord)>{}));
            if constexpr (Columns == 16 && ord == 7) { prepare_p(ord_c); }
            if constexpr (ord + VDepth < 32) {
                load_v_ord(cute::Int<ord + VDepth>{}, v_buf(_, cute::Int<slot>{}));
                // Keep the MMA scheduling interval independent of the V ring depth.
                if constexpr ((ord + 1) % 4 == 0) { __ppu_sched_bound(); }
            }
        });
    }
}

template<typename Element, bool First, bool ReuseQ, int NPitch = 256, int DPitch = 512, bool DirectCacheQ = false,
         typename TensorS, typename TensorQ, typename TensorK,
         typename SmemQ, typename SmemK, typename TiledMma, typename Hook, typename SyncHook,
         typename CachedQ, typename DrainPV>
CUTLASS_DEVICE void gemm_sm80_group4_interleaved_qk(
        TensorS &tSrS, TensorQ &tSrQ_cur, TensorK &tSrK,
        SmemQ const& sQ, SmemK const& sK, TiledMma tiled_mma_qk,
        int thread_idx, Hook qk_prefetch, SyncHook wait_k, CachedQ& cached_q, DrainPV drain_pv, int plane_pitch = NPitch) {
    int const warp_id = __ppu_read_firstlane(thread_idx >> 5);
    int const q_warp_base = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sQ.data())) >> 4) + warp_id * 256);
    int const k_base_s = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sK.data())) >> 4));
    // Read the same bijection of D for both operands in each warp, including Q fragments retained across tiles.
    constexpr bool RotateQK = decltype(cute::size<0>(sQ))::value == 128;
    int const pair_xor = RotateQK ? ((warp_id >> 2) & 1) : 0;
    int const col_xor = RotateQK ? (warp_id & 3) : 0;
    auto load_q_atom = [&](auto atom_c, auto&& q_frag) {
        constexpr int Atom = decltype(atom_c)::value;
        int const pair = (Atom / 8) ^ pair_xor;
        constexpr int sub = (Atom / 4) % 2;
        int const col = (Atom % 4) ^ col_xor;
        constexpr int Lbo = 64 + (sub == 0 ? 1 : -1);
        int const addr = q_warp_base + pair * (int(cute::size<0>(sQ)) * 16) + sub + col * 2;
        auto read_q = [&](auto&& frag) {
            auto* dst = reinterpret_cast<int*>(cute::raw_pointer_cast(frag.data()));
            cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(dst, addr, Lbo, 128, 0);
        };
        // Atom zero is loaded before wait_k. Reuse the next five Q fragments across M128 tiles.
        constexpr int cache_slot = Atom - 1;
        if constexpr (ReuseQ && cache_slot >= 0 && cache_slot < decltype(cute::size<1>(cached_q))::value) {
            auto saved = cached_q(_, cute::Int<cache_slot>{});
            if constexpr (First) { read_q(saved); }
            if constexpr (!DirectCacheQ) { cute::copy(saved, q_frag); }
        } else {
            read_q(q_frag);
        }
    };
    auto load_k_atom = [&](auto atom_c, auto ntile_c, auto&& k_frag) {
        constexpr int Atom = decltype(atom_c)::value;
        constexpr int nt = decltype(ntile_c)::value;
        int const pair = (Atom / 8) ^ pair_xor;
        constexpr int sub = (Atom / 4) % 2;
        int const col = (Atom % 4) ^ col_xor;
        constexpr int Sbo = 128 + (sub == 0 ? 1 : -1);
        int const addr = k_base_s + nt * plane_pitch + pair * DPitch + sub + col * 2;
        auto* dst = reinterpret_cast<int*>(cute::raw_pointer_cast(k_frag.data()));
        cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(dst, addr, 64, Sbo, 0);
    };
    #pragma hggc mmatiestrictly
    {
        load_q_atom(cute::_0{}, tSrQ_cur(_, cute::_0{}, cute::_0{}));
        wait_k();
        qk_prefetch();
        load_k_atom(cute::Int<0>{}, cute::_0{}, tSrK(_, cute::_0{}, cute::Int<0>{}));
        load_k_atom(cute::Int<0>{}, cute::_1{}, tSrK(_, cute::_1{}, cute::Int<0>{}));
        load_q_atom(cute::_1{}, tSrQ_cur(_, cute::_0{}, cute::_1{}));
        load_k_atom(cute::Int<1>{}, cute::_0{}, tSrK(_, cute::_0{}, cute::Int<1>{}));
        cute::for_each(cute::make_int_sequence<16>{}, [&](auto kc) {
            constexpr int ik = decltype(kc)::value;
            if constexpr (ik + 2 < 16) {
                load_q_atom(cute::Int<ik + 2>{}, tSrQ_cur(_, cute::_0{}, cute::Int<ik + 2>{}));
                load_k_atom(cute::Int<ik + 2>{}, cute::_0{}, tSrK(_, cute::_0{}, cute::Int<ik + 2>{}));
            }
            if constexpr (ik + 1 < 16) {
                load_k_atom(cute::Int<ik + 1>{}, cute::_1{}, tSrK(_, cute::_1{}, cute::Int<ik + 1>{}));
            }
            __ppu_sched_bound();
            constexpr int cache_slot = ik - 1;
            if constexpr (DirectCacheQ && ReuseQ && cache_slot >= 0 && cache_slot < decltype(cute::size<1>(cached_q))::value) {
                cute::gemm(tiled_mma_qk, cached_q(_, cute::Int<ik - 1>{}), tSrK(_, cute::_0{}, kc), tSrS(_, cute::_0{}, cute::_0{}));
                cute::gemm(tiled_mma_qk, cached_q(_, cute::Int<ik - 1>{}), tSrK(_, cute::_1{}, kc), tSrS(_, cute::_0{}, cute::_1{}));
            } else {
                cute::gemm(tiled_mma_qk, tSrQ_cur(_, cute::_0{}, kc), tSrK(_, cute::_0{}, kc), tSrS(_, cute::_0{}, cute::_0{}));
                cute::gemm(tiled_mma_qk, tSrQ_cur(_, cute::_0{}, kc), tSrK(_, cute::_1{}, kc), tSrS(_, cute::_0{}, cute::_1{}));
            }
            if constexpr (!First) { drain_pv(cute::Int<ik>{}); }
        });
    }
}

template<typename Element, int VDepth, int Columns, int NPitch = 256, int DPitch = 512, bool PrivateSpan = false, typename TensorO, typename TensorP, typename TensorV,
         typename SmemV, typename TiledMma, typename Hook, typename PendingPV>
CUTLASS_DEVICE void gemm_rs_sm80_group4_interleaved_v(
        TensorO &tOrO, TensorP &tOrP, TensorV &tOrV,
        SmemV const& sV, TiledMma tiled_mma, Hook prepare_p, PendingPV& pending_pv, int plane_pitch = NPitch) {
    int const v_base_s = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(cute::raw_pointer_cast(sV.data())) >> 4));
    static_assert(Columns == 8 || Columns == 16);
    // Visit both K tiles of each output stripe in order. Narrower stripes
    // reuse accumulators sooner without changing either dot product.
    auto k_tile = [](int ord) constexpr { return (ord / Columns) % 2; };
    auto n_idx = [](int ord) constexpr { return (ord / (2 * Columns)) * Columns + ord % Columns; };
    auto v_buf = cute::make_tensor<Element>(cute::make_shape(cute::shape<0>(tOrV), cute::Int<VDepth>{}));
    auto load_v_ord = [&](auto ord_c, auto&& v_frag) {
        constexpr int ord = decltype(ord_c)::value;
        constexpr int KTile = k_tile(ord);
        constexpr int NIdx = n_idx(ord);
        constexpr int band = NIdx / 4;
        constexpr int pair = band / 2;
        constexpr int sub = band & 1;
        constexpr int col = (NIdx % 4) * 2;
        int const addr = v_base_s + pair * DPitch + sub + KTile * plane_pitch + col;
        auto* dst = reinterpret_cast<int*>(cute::raw_pointer_cast(v_frag.data()));
        cute::PPU0015_TSM_LD_SWZL_IMPL<Element, true, false>()(dst, addr, 128, 64, 0);
    };
    #pragma hggc mmatiestrictly
    {
        cute::for_each(cute::make_int_sequence<VDepth>{}, [&](auto i) {
            load_v_ord(i, v_buf(_, i));
            // Four V fragments can be in flight during softmax and conversion.
            static_assert(VDepth >= 4);
            if constexpr (decltype(i)::value == 1) { prepare_p(cute::Int<-2>{}); }
            if constexpr (decltype(i)::value == 3) { prepare_p(cute::Int<-1>{}); }
        });
        __ppu_sched_bound();
        cute::for_each(cute::make_int_sequence<32>{}, [&](auto ord_c) {
            constexpr int ord = decltype(ord_c)::value;
            constexpr int slot = ord % VDepth;
            static_assert(VDepth >= 7 && VDepth <= 9 && Columns == 16);
            if constexpr (ord >= 32 - 2) {
                if constexpr (ord == 32 - 2) {
                    cute::copy(tOrP(_, cute::_0{}, cute::_1{}), cute::get<0>(pending_pv));
                }
                cute::copy(v_buf(_, cute::Int<slot>{}),
                    cute::get<1>(pending_pv)(_, cute::Int<ord - (32 - 2)>{}));
            } else {
                cute::gemm(tiled_mma, tOrP(_, cute::_0{}, cute::Int<k_tile(ord)>{}),
                           v_buf(_, cute::Int<slot>{}), tOrO(_, cute::_0{}, cute::Int<n_idx(ord)>{}));
            }
            // The second P half is first consumed at step 16.
            if constexpr (ord == 6) { prepare_p(cute::Int<6>{}); }
            if constexpr (ord == 9) { prepare_p(cute::Int<9>{}); }
            if constexpr (ord + VDepth < 32) {
                load_v_ord(cute::Int<ord + VDepth>{}, v_buf(_, cute::Int<slot>{}));
                // Keep the MMA scheduling interval independent of the V ring depth.
                if constexpr ((ord + 1) % (PrivateSpan ? 6 : 3) == 0 && ord < 24) { __ppu_sched_bound(); }
            }
        });
    }
}
#endif
#endif

template <int kNWarps, int Stages, bool Q_in_regs, class TileShape_MNK_, int kHeadDimV, class Element_, class ElementAccum_, class ArchTag_,
#if defined(USE_PPU) && USE_AIU
        bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKV_, bool PagedKVAiu_, int kBlockNPagedPerAiuLoad_, bool AppendKV_,
#else
        bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool PagedKV_, bool AppendKV_,
#endif
        bool PackGQA_, bool Split_, class ElementSAux_, bool Is_QSA_=false
          , class QsaConfig = flash::QsaConfig
          , bool UseDecoupled = false
          >
struct CollectiveMainloopFwdSm80 {

    static constexpr int kStages = Stages;
    static_assert(kStages > 0, "kStages must be greater than 0");
    using TileShape_MNK = TileShape_MNK_;
    using TileShape_MNK_PV = Shape<decltype(get<0>(TileShape_MNK{})), Int<kHeadDimV>, decltype(get<1>(TileShape_MNK{}))>;
    using Element = Element_;
    using ElementAccum = ElementAccum_;
    using ElementSAux = ElementSAux_;
    using ArchTag = ArchTag_;
    static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static constexpr bool Has_softcap = Has_softcap_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool PagedKV = PagedKV_;
#if defined(USE_PPU) && USE_AIU
    static constexpr int kBlockNPagedPerAiuLoad = kBlockNPagedPerAiuLoad_;
    static constexpr bool PagedKVAiu = PagedKVAiu_;
#else
    static constexpr int kBlockNPagedPerAiuLoad = 1;   // not useful
    static constexpr bool PagedKVAiu = false;
#endif
    static constexpr bool AppendKV = AppendKV_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool Split = Split_;
    static constexpr bool Is_QSA = Is_QSA_;
    static constexpr bool QsaSingleTile = QsaConfig::SingleTile;
    static constexpr bool GroupPrefix = Is_QSA && QsaConfig::GroupPrefix;
#ifdef FLASHATTENTION_QSA_FP8
    static constexpr bool Is_QSA_FP8 = Is_QSA && cute::is_same_v<Element, cutlass::float_e4m3_t>;
    static constexpr bool Fp8GroupPrefix = Is_QSA_FP8 && GroupPrefix;
    static constexpr bool LegacyQsaFp8 = Is_QSA_FP8 && !GroupPrefix;
    static constexpr bool Fp8UnionQsa = cute::is_same_v<Element, cutlass::float_e4m3_t> && !Is_QSA && QsaConfig::SingleTile;
#else
    static constexpr bool Is_QSA_FP8 = false;
    static constexpr bool Fp8GroupPrefix = false;
    static constexpr bool LegacyQsaFp8 = false;
    static constexpr bool Fp8UnionQsa = false;
#endif
    // QSA topk lists are pre-filtered for causality, and their column indices are positions within
    // the sparse topk list rather than absolute token positions. Treat causal masking as a no-op.
    static constexpr bool Effective_Is_causal = Is_causal && !Is_QSA;
    static constexpr bool V_colmajor = Is_FP8 && false;  // only row-major for now
    static constexpr bool Transpose_V = Is_FP8 && !V_colmajor && !Is_QSA_FP8;
#if defined(USE_PPU) && USE_AIU && !defined(FLASHATTENTION_DISABLE_FP8)
    // FP8 V register-direct path: assemble MMA B fragments straight from the
    // raw sV tile — TSM b16.trans for non-paged / paged-AIU, plain
    // ldmatrix.x4.trans on the raw XOR-swizzle row layout for paged non-AIU
    // (gemm_rs_sm80_pv_fp8_vdirect, byte-identical per phase-5 probe) —
    // bypassing the former explicit smem transpose_V path (since removed).
    static constexpr bool Fp8VDirect = Is_FP8 && !V_colmajor && (ArchTag::kMinComputeCapability >= 89);
#else
    static constexpr bool Fp8VDirect = false;
#endif
#ifdef FLASHATTENTION_ENABLE_FUSED_SOFTMAX
    static constexpr bool Is_fused_softmax =
        Fp8VDirect && ArchTag::kMinComputeCapability == 89 && !Is_QSA && !Fp8UnionQsa
        && cute::is_same_v<Element, cutlass::float_e4m3_t>;
#else
    static constexpr bool Is_fused_softmax = false;
#endif

    // N-split PV path. The PV GEMM warps split
    // along N (kHeadDimV) instead of M, and P is all-gathered through the
    // just-consumed K stage of smem_k. Every requirement is checked here so
    // an unsupported config silently falls back to the V-direct path:
    //   * kStages == 2: a dead K stage must exist during PV;
    //   * kBlockM == 16*kNWarps: write_P_to_smem assumes the QK M-split of
    //     exactly 16 rows per warp;
    //   * kHeadDimV % (32*kNWarps) == 0: gemm_rs_sm80_pv_fp8_nsplit processes
    //     B in 32-column pairs per warp (rules out hdim192 at kNWarps=4);
    //   * !Split: packed partial-O direct stores do not support the larger
    //     number of rows per thread in the N-split accumulator.
    static constexpr bool Fp8PvNsplit = Fp8VDirect && (kStages == 2) && (kHeadDimV == 256)
                                        && (int(get<0>(TileShape_MNK{})) == 16 * kNWarps)
                                        && (kHeadDimV % (32 * kNWarps) == 0)
                                        && (kNWarps > 1) && !Split;

    static_assert(ArchTag::kMinComputeCapability >= 80);

    static constexpr bool Has_cp_async = ArchTag::kMinComputeCapability >= 80;

    static constexpr int kBlockM = get<0>(TileShape_MNK{});
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    static constexpr bool DecoupledAiu16 = UseDecoupled && PagedKVAiu && kBlockNPagedPerAiuLoad == 16;
    static constexpr bool DecoupledD256Tuning = UseDecoupled && !Is_FP8
        && kHeadDim == 256 && kHeadDimV == 256;
    // Interleave adjacent D64 bands within each K and V tile in TSM.
    static constexpr bool UseInterleavedKVLayout = DecoupledD256Tuning;
    static_assert(!DecoupledD256Tuning ||
                  (kBlockM == 256 && kBlockN == 64 && kNWarps == 16 && kStages == 3),
                  "D256 tuning requires the M256/N64/W16/S3 decoupled tile");
#else
    static constexpr bool DecoupledAiu16 = false;
    static constexpr bool DecoupledD256Tuning = false;
    static constexpr bool UseInterleavedKVLayout = false;
#endif

#ifdef USE_PPU
    // Each warp executes QK. Give every warp the same valid score
    // tile, while PV continues to distribute its output columns across warps.
    static constexpr bool QsaReplicateQK = Is_QSA && PackGQA && PagedKV
        && QsaConfig::DirectIndex && QsaConfig::SingleTile
        && std::is_same_v<Element, cutlass::bfloat16_t>
        && (kNWarps == 4 || (ArchTag::kMinComputeCapability == 80 && kNWarps == 2))
        && (kBlockM == 16 || (ArchTag::kMinComputeCapability == 80 && kBlockM == 8)) && (kBlockN == 16 || (ArchTag::kMinComputeCapability == 80 && kBlockM == 16 && kBlockN == 32 && kNWarps == 2))
        && kHeadDim == 256 && kHeadDimV == 256
        && (!Q_in_regs || ArchTag::kMinComputeCapability == 80) && !PagedKVAiu && !AppendKV && !Is_local;
#else
    static constexpr bool QsaReplicateQK = false;
#endif

#ifdef USE_PPU
#if USE_AIU
    static constexpr bool Sm80Hd128Unpacked = ArchTag::kMinComputeCapability == 80
        && kHeadDim == 128 && kHeadDimV == 128 && kBlockM == 128
        && !Is_local && !Has_softcap && !PackGQA && !Split && !PagedKV && !AppendKV
        && !Is_QSA && !Is_FP8;
    static constexpr bool PrefetchQK = Sm80Hd128Unpacked && !Is_causal && !Q_in_regs;
    static constexpr bool Sm80PrefetchV = Sm80Hd128Unpacked && Is_causal
        && kBlockN == 64 && kNWarps == 4 && kStages == 1 && !Q_in_regs;
#else
    static constexpr bool PrefetchQK = false;
    static constexpr bool Sm80PrefetchV = false;
#endif
#ifdef FLASHATTENTION_QSA_FAST_TU
    // Keep SM80 decode QSA on the standard online-softmax rescale path; SM80 GroupPrefix uses
    // FA4SkipRescaleO on !Check_inf hot tiles only to stay at 0 B stack. SM80 hdim64 local keeps it too:
#else
    // Keep SM80 QSA on the standard online-softmax rescale path. SM80 hdim64 local keeps it too:
#endif
    // with FA4SkipRescaleO it is 1-4% slower on windowed training shapes.
#ifdef FLASHATTENTION_QSA_FAST_TU
    static constexpr bool FA4SkipRescaleO = !Is_FP8 && !(Is_QSA && !GroupPrefix && ArchTag::kMinComputeCapability == 80) && (
#else
    static constexpr bool FA4SkipRescaleO = !Is_FP8 && !(Is_QSA && ArchTag::kMinComputeCapability == 80) && (
#endif
        (kBlockM >  16 && (ArchTag::kMinComputeCapability >= 89 || (kHeadDim != 64 && kHeadDim != 192) || (kHeadDim == 64 && kHeadDimV == 64 && kNWarps == 2 && !Q_in_regs && !Is_local))) ||   // prefill
        (kBlockM == 16 && (ArchTag::kMinComputeCapability >= 89 && kHeadDim == 256))  // decode
    );
#endif

    using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split, Is_QSA>;

#ifdef USE_PPU
    // For FP8 E5M2 inputs, softmax probabilities P lie in [0, 256] (Max_offset=8) and never need
    // E5M2's dynamic range, so quantizing P to E4M3 doubles mantissa precision via F32E4M3E5M2F32.
    using ElementP = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89 && cute::is_same_v<Element, cutlass::float_e5m2_t>,
        cutlass::float_e4m3_t, Element>;
#else
    using ElementP = Element;
#endif
    using MMA_Atom_Default =
#ifdef USE_PPU
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            std::conditional_t<
                std::is_same_v<Element, cutlass::half_t>,
                MMA_Atom<PPU0015_16x16x16_F32F16F16F32_TN>,
                std::conditional_t<
                    std::is_same_v<Element, cutlass::bfloat16_t>,
                    MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>,
                    std::conditional_t<
                        std::is_same_v<Element, cutlass::float_e5m2_t>,
                        MMA_Atom<PPU0015_16x16x32_F32E4M3E5M2F32_TN>,
                        MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>
                    >
                >
            >,
            std::conditional_t<
                std::is_same_v<Element, cutlass::half_t>,
                MMA_Atom<PPU0010_16x16x16_F32F16F16F32_TN>,
                MMA_Atom<PPU0010_16x16x16_F32BF16BF16F32_TN>
            >
#else
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 80,
            std::conditional_t<
            std::is_same_v<Element, cutlass::half_t>,
            MMA_Atom<PPU0010_16x16x16_F32F16F16F32_TN>,
            MMA_Atom<PPU0010_16x16x16_F32BF16BF16F32_TN>
        >,
        MMA_Atom<PPU0010_16x16x16_F32F16F16F32_TN>
#endif
    >;
#ifdef USE_PPU
    using MMA_Atom_Arch = std::conditional_t<Is_QSA && ArchTag::kMinComputeCapability == 80 && kBlockM == 8,
        MMA_Atom<QsaSM80_8x16x16_F32BF16BF16F32_TN>, MMA_Atom_Default>;
    using MMA_Atom_QK = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89 && std::is_same_v<Element, cutlass::float_e5m2_t>,
        MMA_Atom<PPU0015_16x16x32_F32E5M2E5M2F32_TN>, MMA_Atom_Arch>;
#else
    using MMA_Atom_Arch = MMA_Atom_Default;
    using MMA_Atom_QK = MMA_Atom_Arch;
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    static constexpr int kMmaM = Is_QSA ? size<0>(typename MMA_Atom_Arch::Shape_MNK{}) : 16;
#else
    static constexpr int kMmaM = 16;
#endif
    using TiledMmaDefault = TiledMMA<
        MMA_Atom_Arch,
        std::conditional_t<QsaReplicateQK,
                           Layout<Shape<_1, Int<kNWarps>, _1>>,
                           Layout<Shape<Int<kNWarps>,_1,_1>>>,
        std::conditional_t<QsaReplicateQK,
                           Tile<Int<kBlockM>, Int<16 * kNWarps>, _16>,
        std::conditional_t<Is_FP8,
                           Tile<Int<kMmaM * kNWarps>, _16, _32>,
                           Tile<Int<kMmaM * kNWarps>, _16, _16>>>>;
    using TiledMma = std::conditional_t<GroupPrefix && kNWarps == 8 && kBlockM == 64,
        TiledMMA<MMA_Atom_Arch, Layout<Shape<_4, _2, _1>>, Tile<_64, _32, _16>>,
        TiledMmaDefault>;

    // Replicated QK keeps each softmax row within a warp while PV splits columns.
    using TiledMmaQK = std::conditional_t<GroupPrefix && kNWarps == 8 && kBlockM == 64,
        TiledMMA<MMA_Atom_Arch, Layout<Shape<_4, _1, _1>>, Tile<_64, _16, _16>>,
        std::conditional_t<QsaReplicateQK && kBlockN == 32,
        TiledMMA<MMA_Atom_Arch, Layout<Shape<_1, _1, _1>>, Tile<Int<kBlockM>, _16, _16>>,
        std::conditional_t<!std::is_same_v<MMA_Atom_QK, MMA_Atom_Arch>,
        TiledMMA<MMA_Atom_QK, Layout<Shape<Int<kNWarps>, _1, _1>>, Tile<Int<kMmaM * kNWarps>, _16, _32>>,
        TiledMma>>>;

#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
    // Epilogue twin of TiledMma for the zero-shfl FP8 V-direct PV path
    // (gemm_rs_sm80_pv_fp8_vdirect in utils.h): after permute_output_fp8 the
    // accumulator register d[v0+2*v1+4*v2] of lane (q, p) holds
    // (m = p+8*v1, n = 4*q + v0 + 2*v2) instead of the standard
    // (m = p+8*v1, n = 2*q + v0 + 8*v2). The q-dependent part of pi_n is
    // cross-lane and cannot be fixed with register moves, so the epilogue
    // re-interprets accumulator coordinates through the permuted CLayout of
    // PPU0015_16x16x32_F32E4M3E4M3F32_TN_EpiPerm. Never use this for MMA.
    using TiledMmaOPerm = std::conditional_t<Fp8VDirect,
        TiledMMA<MMA_Atom<cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN_EpiPerm>,
                 Layout<Shape<Int<kNWarps>,_1,_1>>,
                 Tile<Int<16 * kNWarps>, _16, _32>>,
        TiledMma>;
#else
    using TiledMmaOPerm = TiledMma;
#endif

#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
    // Output coordinates for N-split PV. EpiPerm handles pi_n inside each
    // 16-column atom; PermutationN maps (atom_col, warp, atom_in_warp) to
    // atom_col + warp * (kHeadDimV / kNWarps) + 16 * atom_in_warp.
    // Thus each warp owns a contiguous column slab, matching the compact
    // ((2,2,2), MMA_M, MMA_N) accumulator and the common epilogue copy.
    // This is an output layout only; never execute MMA through it.
    using PvNsplitPermutationN = Layout<
        Shape<_16, Int<kNWarps>, Int<kHeadDimV / (16 * kNWarps)>>,
        Stride<_1, Int<kHeadDimV / kNWarps>, _16>>;
    using TiledMmaOPerm_Nsplit = std::conditional_t<Fp8PvNsplit,
        TiledMMA<MMA_Atom<cute::PPU0015_16x16x32_F32E4M3E4M3F32_TN_EpiPerm>,
                 Layout<Shape<_1, Int<kNWarps>, _1>>,
                 Tile<Int<kBlockM>, PvNsplitPermutationN, _32>>,
        TiledMmaOPerm>;
#else
    using TiledMmaOPerm_Nsplit = TiledMmaOPerm;
#endif

    static constexpr int NumMmaThreads = size(TiledMma{});
    static constexpr int NumProducerThreads = NumMmaThreads;  // For compatibility with TileScheduler

    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);
    static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    static constexpr int kBytePerRow = kHeadDimGCD * sizeof(Element);
    static constexpr int kBytePerBlockK = kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32);
    static_assert(!((kBytePerBlockK == 32) && Is_FP8), "kBytePerBlockK 32 not supported for FP8.");
    static constexpr int kBlockKGmem = kBytePerBlockK / sizeof(Element);

    static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
    static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);
    static constexpr int kSwizzleM = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4); // M: 16B
    // static constexpr int kSwizzleS = kBytePerBlockK == 128 ? 3 : 2;  // S: 128B / 64B
    // static constexpr int kSwizzleB = kSwizzleS;                      // B = S to max swizzle
    static constexpr int kSwizzleS = 3;  // we always want 128B swizzle
    static constexpr int kSwizzleB = kBytePerBlockK == 128 ? 3 : (kBytePerBlockK == 64 ? 2 : 1); // 8 rows in atom, so B=2 for 64B BlockK

#if defined(USE_PPU) && USE_AIU
    using SmemLayoutAtomQKV = Layout<Shape<_8, Int<kBlockKGmem>>, Stride<Int<kBlockKGmem>, _1>>;
    using SmemLayoutAtomQKVSwizzle = decltype(
        composition(Swizzle<kSwizzleB, kSwizzleM, kSwizzleS>{},
                    Layout<Shape<_8, Int<kBlockKGmem>>,
                           Stride<Int<kBlockKGmem>, _1>>{}));
#else
    using SmemLayoutAtomQKV = decltype(
        composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
                    Layout<Shape<_8, Int<kBlockKGmem>>,
                           Stride<Int<kBlockKGmem>, _1>>{}));
    using SmemLayoutAtomQKVSwizzle = SmemLayoutAtomQKV;
#endif

    using SmemLayoutQDefault = std::conditional_t<!PackGQA,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, select<0, 2>(TileShape_MNK{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, select<0, 2>(TileShape_MNK{})))>;
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
#ifdef FLASHATTENTION_QSA_FAST_TU
    static constexpr bool DenseM64Paired = ArchTag::kMinComputeCapability >= 89 && !Is_QSA && !PagedKV && !Is_FP8
#else
    static constexpr bool DenseM64Paired = !Is_QSA && !PagedKV && !Is_FP8
#endif
        && QsaConfig::M == 64 && QsaConfig::N == 32 && QsaConfig::TsmQ && QsaConfig::TsmKV
        && kHeadDim == 256 && kHeadDimV == 256 && kStages == 1;
#ifdef FLASHATTENTION_QSA_FAST_TU
    static constexpr bool Group4PairedQK = DenseM64Paired || (ArchTag::kMinComputeCapability >= 89 && GroupPrefix && !Is_FP8 && (kBlockM == 64 || kBlockM == 128) && kBlockN == 32 && kHeadDim == 256 && kStages == 1);
#else
    static constexpr bool Group4PairedQK = DenseM64Paired || (GroupPrefix && !Is_FP8 && (kBlockM == 64 || kBlockM == 128) && kBlockN == 32 && kHeadDim == 256 && kStages == 1);
#endif
    static constexpr bool Group4PairedV = Group4PairedQK;
    static constexpr bool Group4Gqa12 = Group4PairedQK && QsaConfig::FixedGroup && QsaConfig::Group == 12;
    static constexpr bool Group4EarlyIndex = [] {
        if constexpr (Group4Gqa12) { return QsaConfig::EarlyIndex; }
        else { return false; }
    }();
    using SmemLayoutQPaired64 = decltype(cute::composition(
        cute::Swizzle<3, 3, 3>{},
        cute::Layout<cute::Shape<cute::Shape<cute::_8, cute::Int<kBlockM / 8>>,
                                 cute::Shape<cute::_64, cute::_2, cute::_2>>,
                     cute::Stride<cute::Stride<cute::_64, cute::_1024>,
                                  cute::Stride<cute::_1, cute::_512, cute::Int<kBlockM * 128>>>>{}));
    using SmemLayoutVPaired32 = decltype(cute::composition(
        cute::Swizzle<3, 3, 3>{},
        cute::Layout<cute::Shape<cute::Shape<cute::_16, cute::_2>,
                                 cute::Shape<cute::_64, cute::_2, cute::_2>,
                                 cute::_1>,
                     cute::Stride<cute::Stride<cute::_64, cute::_2048>,
                                  cute::Stride<cute::_1, cute::_1024, cute::Int<32 * 128>>,
                                  cute::Int<32 * 256>>>{}));
    using SmemLayoutQ = std::conditional_t<DecoupledD256Tuning, D256PairedQLayout::Layout,
        std::conditional_t<Group4PairedQK, SmemLayoutQPaired64, SmemLayoutQDefault>>;
#else
    static constexpr bool DenseM64Paired = false;
    static constexpr bool Group4PairedQK = false;
    static constexpr bool Group4PairedV = false;
    static constexpr bool Group4Gqa12 = false;
    static constexpr bool Group4EarlyIndex = false;
    using SmemLayoutQ = SmemLayoutQDefault;
#endif
    using SmemLayoutKDefault = std::conditional_t<!PagedKV || PagedKVAiu,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})))>;
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    using SmemLayoutK = std::conditional_t<Group4PairedQK, SmemLayoutVPaired32, SmemLayoutKDefault>;
#else
    using SmemLayoutK = SmemLayoutKDefault;
#endif

#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
    using SmemLayoutV_ROW_Default = std::conditional_t<!PagedKV || PagedKVAiu,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{})))>;
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    using SmemLayoutV_ROW = std::conditional_t<Group4PairedV, SmemLayoutVPaired32, SmemLayoutV_ROW_Default>;
#else
    using SmemLayoutV_ROW = SmemLayoutV_ROW_Default;
#endif
    // Transposed view of SmemLayoutV_ROW. Under FP8 (V-direct) it only shapes
    // the tOrV B fragment and tOsVt (never consumed); BF16 uses it for the
    // tOsVt smem reads.
    using SmemLayoutVt = decltype(
        composition(SmemLayoutV_ROW{},
            make_ordered_layout(make_shape(shape<1>(TileShape_MNK_PV{}), shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
                                Step<_2, _1, _3>{})));
    using SmemLayoutV = std::conditional_t<V_colmajor, SmemLayoutVt, SmemLayoutV_ROW>;
#else
    using SmemLayoutVDefault = std::conditional_t<!PagedKV || PagedKVAiu,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{})))>;
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    using SmemLayoutV = std::conditional_t<Group4PairedV, SmemLayoutVPaired32, SmemLayoutVDefault>;
#else
    using SmemLayoutV = SmemLayoutVDefault;
#endif
    using SmemLayoutVt = decltype(
        composition(SmemLayoutV{},
                    make_ordered_layout(make_shape(shape<1>(TileShape_MNK_PV{}), shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
                                        Step<_2, _1, _3>{})));
#endif

    using SmemCopyAtom = Copy_Atom<PPU_U32x4_LDSM_N, Element>;
    using SmemCopyAtomTransposed = Copy_Atom<PPU_U16x8_LDSM_T, Element>;
#if defined(USE_PPU) && USE_AIU
    using SmemCopyOpQ = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89,
        PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, false, 1>,
        PPU0010_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, false>>;
    using SmemCopyOpKDefault = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89,
        PPU0015_TSM_LD_SWZL<Element, PagedKVAiu ? kBlockNPagedPerAiuLoad : kBlockN, kBlockKGmem, true, false, (PagedKVAiu ? kBlockN / kBlockNPagedPerAiuLoad : 1) * kHeadDim / kBlockKGmem>,
        PPU0010_TSM_LD_SWZL<Element, PagedKVAiu ? kBlockNPagedPerAiuLoad : kBlockN, kBlockKGmem, false, false, (PagedKVAiu ? kBlockN / kBlockNPagedPerAiuLoad : 1) * kHeadDim / kBlockKGmem>>;
    using SmemCopyOpKVtDefault = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89,
        PPU0015_TSM_LD_SWZL<Element, PagedKVAiu ? kBlockNPagedPerAiuLoad : kBlockN, kBlockKGmem, true, true, (PagedKVAiu ? kBlockN / kBlockNPagedPerAiuLoad : 1) * kHeadDimV / kBlockKGmem>,
        PPU0010_TSM_LD_SWZL<Element, PagedKVAiu ? kBlockNPagedPerAiuLoad : kBlockN, kBlockKGmem, false, true, (PagedKVAiu ? kBlockN / kBlockNPagedPerAiuLoad : 1) * kHeadDimV / kBlockKGmem>>;
#if FLASHATTENTION_ENABLE_DECOUPLED
    using SmemCopyOpK = std::conditional_t<UseInterleavedKVLayout, PPU0015_D256_PairedKVLoad<Element, false>, SmemCopyOpKDefault>;
    using SmemCopyOpKVt = std::conditional_t<UseInterleavedKVLayout, PPU0015_D256_PairedKVLoad<Element, true>, SmemCopyOpKVtDefault>;
#else
    using SmemCopyOpK = SmemCopyOpKDefault;
    using SmemCopyOpKVt = SmemCopyOpKVtDefault;
#endif
    // TSM reads shared memory only; global QSA K/V loads remain cp.async.
    static constexpr bool Sm80PackGqaTsmQ = ArchTag::kMinComputeCapability == 80
        && kHeadDim == 128 && kHeadDimV == 128 && !Is_FP8 && !Is_QSA
        && !AppendKV && !Split && PackGQA && !Q_in_regs && (kBlockM == 128 || kBlockM == 64);
    static constexpr bool QsaTsmQ = QsaConfig::TsmQ && (Is_QSA || DenseM64Paired) && PackGQA;
    static constexpr bool QsaTsmKV = QsaConfig::TsmKV && (Is_QSA || DenseM64Paired) && !PagedKVAiu;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    static constexpr bool QsaTsmK = QsaTsmKV || (QsaConfig::NativeK && Is_QSA && !PagedKVAiu);
    using SmemCopyAtomQ = std::conditional_t<!PackGQA || QsaTsmQ || Sm80PackGqaTsmQ, Copy_Atom<SmemCopyOpQ, Element>, std::conditional_t<Is_QSA && kBlockM == 8, Copy_Atom<PPU_U32x2_LDSM_N, Element>, SmemCopyAtom>>;
#else
    static constexpr bool QsaTsmK = QsaTsmKV;
    using SmemCopyAtomQ = std::conditional_t<!PackGQA || QsaTsmQ || Sm80PackGqaTsmQ, Copy_Atom<SmemCopyOpQ, Element>, std::conditional_t<QsaReplicateQK && kBlockM == 8, Copy_Atom<PPU_U32x2_LDSM_N, Element>, SmemCopyAtom>>;
#endif
    using SmemCopyAtomK = std::conditional_t<!PagedKV || PagedKVAiu || QsaTsmK, Copy_Atom<SmemCopyOpK, Element>, SmemCopyAtom>;
    using SmemCopyAtomKVt = std::conditional_t<LegacyQsaFp8, SmemCopyAtom,
        std::conditional_t<!PagedKV || PagedKVAiu || QsaTsmKV, Copy_Atom<SmemCopyOpKVt, Element>, SmemCopyAtomTransposed>>;
#else
    static constexpr bool Sm80PackGqaTsmQ = false;
    static constexpr bool QsaTsmQ = false, QsaTsmKV = false, QsaTsmK = false;
    using SmemCopyAtomQ = SmemCopyAtom;
    using SmemCopyAtomK = SmemCopyAtom;
    using SmemCopyAtomKVt = SmemCopyAtomTransposed;
#endif

    using GmemCopyAtom = Copy_Atom<std::conditional_t<
        Has_cp_async,
        PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>,
        AutoVectorizingCopyWithAssumedAlignment<128>
    >, Element>;

    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumMmaThreads % kGmemThreadsPerRow == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyQKV = decltype(
        make_tiled_copy(GmemCopyAtom{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per read
#if defined(USE_PPU) && USE_AIU
    static constexpr int bits_per_aiu_Q = kBlockM * kBlockKGmem * sizeof(Element) * 8;
    static constexpr int bits_per_aiu_KV = kBlockN * kBlockKGmem * sizeof(Element) * 8;
    using Gmem_copy_struct_Q = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89,
        PPU0015_AIU_LOAD<cute::C<bits_per_aiu_Q>, Element, false, kBlockM, kBlockKGmem>,
        PPU0010_AIU_LOAD<cute::C<bits_per_aiu_Q>, Element, false>>;
    using Gmem_copy_struct_KV = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89,
        PPU0015_AIU_LOAD<cute::C<bits_per_aiu_KV>, Element, false, kBlockN, kBlockKGmem>,
        PPU0010_AIU_LOAD<cute::C<bits_per_aiu_KV>, Element, false>>;
    using GmemTiledCopyQ = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_Q, Element>{},
                        Layout<Shape <_1,_1>,
                               Stride<_1,_1>>{},
                        Layout<Shape <Int<kBlockM>, Int<kBlockKGmem>>>{}));
    using GmemTiledCopyKV = std::conditional_t<DenseM64Paired,
        decltype(make_tiled_copy(Copy_Atom<PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>, Element>{},
                                GmemLayoutAtom{}, Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{})),
        decltype(make_tiled_copy(Copy_Atom<Gmem_copy_struct_KV, Element>{},
                                Layout<Shape<_1, _1>, Stride<_1, _1>>{},
                                Layout<Shape<Int<kBlockN>, Int<kBlockKGmem>>>{}))>;
#if !defined(FLASHATTENTION_DISABLE_FP8)
    static constexpr int vBytePerRow = kBlockN * sizeof(Element);
    static constexpr int vBlockKGmem = (vBytePerRow % 128 == 0 ? 128 : (vBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int bits_per_aiu_Vt = kHeadDim * vBlockKGmem * sizeof(Element) * 8 ;
    using Gmem_copy_struct_Vt = std::conditional_t<
        ArchTag::kMinComputeCapability >= 89,
        PPU0015_AIU_LOAD<cute::C<bits_per_aiu_Vt>, Element, false, kHeadDim, vBlockKGmem>,  // (128, 128)
        PPU0010_AIU_LOAD<cute::C<bits_per_aiu_Vt>, Element, false>>;
    using GmemTiledCopyVt = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_Vt, Element>{},
                    Layout<Shape <_1,_1>,
                           Stride<_1,_1>>{},
                    Layout<Shape <Int<kHeadDim>, Int<vBlockKGmem>>>{}));
    using GmemTiledCopyV = std::conditional_t<V_colmajor, GmemTiledCopyVt, GmemTiledCopyKV>;
#endif
#else
    using GmemTiledCopyQ = GmemTiledCopyQKV;
    using GmemTiledCopyKV = GmemTiledCopyQKV;
#endif
    // So that we don't have to check if we overshot kBlockM when we load Q
    static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0);

    // For AppendKV, We want each thread to have at least 2 loads in the K direction since in the case of
    // non-interleaved rotary (combining elements at indices 0 and rotary_dim/2, 1 and rotary_dim/2+1, etc),
    // each thread will load twice from the same row.
    static constexpr int kBytePerHalfRow = kHeadDim / 2 * sizeof(Element);
    static constexpr int kBlockKGmemAppend = (kBytePerHalfRow % 128 == 0 ? 128 : (kBytePerHalfRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRowAppend = kBlockKGmemAppend / kGmemElemsPerLoad;
    static_assert(NumMmaThreads % kGmemThreadsPerRowAppend == 0, "NumMmaThreads must be a multiple of kGmemThreadsPerRowAppend");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKV where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRowAppend == 0, "kGmemThreadsPerRowAppend must divide NumThreadsPerWarp");
    using GmemLayoutAtomAppend = Layout<Shape <Int<NumMmaThreads / kGmemThreadsPerRowAppend>, Int<kGmemThreadsPerRowAppend>>,
                                        Stride<Int<kGmemThreadsPerRowAppend>, _1>>;
    // If AppendKV, we'll be loading Q for rotary, and we assume divisibility to avoid predication
    static_assert(!AppendKV || kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtomAppend{})) == 0, "kBlockM must be a multiple of NumMmaThreads / kGmemThreadsPerRowAppend");
    using GmemTiledCopyAppendKV = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtomAppend{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per store

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideQK = cute::Stride<int64_t, _1, int64_t, int64_t>;
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
    using StrideV = std::conditional_t<!V_colmajor, StrideQK, cute::Stride<_1, int64_t, int64_t, int64_t>>;
#else
    using StrideV = StrideQK;
#endif
    // ((qhead_per_khead, seqlen_q), d, nheads_kv, batch, num_splits)
    using ShapeQPacked = std::conditional_t<!PackGQA, ShapeQKV, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
    using StrideQPacked = std::conditional_t<!PackGQA, StrideQK, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t>>;
    using ShapePageTable = cute::Shape<int32_t, int32_t>;  // (batch, max_num_pages_per_seq)
    using StridePageTable = cute::Stride<int64_t, _1>;
    using ShapeRotary = cute::Shape<int32_t, int32_t>;  // (seqlen_ro, rotary_dim // 2)
    using StrideRotary = cute::Stride<int64_t, _1>;
    using StrideDescale = cute::Stride<int64_t, int64_t>;

    static constexpr bool Share_QV_Smem = Q_in_regs;

    struct CUTE_ALIGNAS(128) TensorStorageSharedQV {
        union {
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        };
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    };

    struct CUTE_ALIGNAS(128) TensorStorageFp8Group64 {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV> / 2> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    };

    struct CUTE_ALIGNAS(128) TensorStorageSeparateQV {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV> * (GroupPrefix && Group4PairedQK && kBlockM == 128 ? 2 : 1)> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK> * (GroupPrefix && Group4PairedQK && kBlockM == 128 ? 2 : 1)> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    };
#ifdef FLASHATTENTION_QSA_FAST_TU
    struct CUTE_ALIGNAS(128) TensorStorageSharedQVSm80Priv {
        union {
            struct {
                union {
                    cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
                    cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
                };
                cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
            };
            cute::array_aligned<Element, 32768> smem_priv;
        };
    };
    using TensorStorageDefault = std::conditional_t<Fp8GroupPrefix,
        TensorStorageFp8Group64,
        std::conditional_t<Share_QV_Smem,
            std::conditional_t<(GroupPrefix && ArchTag::kMinComputeCapability == 80 && !Is_FP8 && Q_in_regs),
                TensorStorageSharedQVSm80Priv, TensorStorageSharedQV>,
            TensorStorageSeparateQV>>;
#else
    using TensorStorageDefault = std::conditional_t<Fp8GroupPrefix,
        TensorStorageFp8Group64,
        std::conditional_t<Share_QV_Smem, TensorStorageSharedQV, TensorStorageSeparateQV>>;
#endif
    static constexpr bool TrimHighRows = LegacyQsaFp8 && QsaConfig::TrimHighRows;
    static constexpr bool Share_KV_Smem = LegacyQsaFp8 && QsaConfig::ShareKV;
    static_assert(!Share_KV_Smem || (kStages == 1 && !Q_in_regs), "Shared KV requires serialized single-stage loads");
#ifdef FLASHATTENTION_QSA_FP8
    struct CUTE_ALIGNAS(128) QsaTensorStorageSharedQV {
        union {
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        };
        // TSM K must follow the padded Q/V tile at a tile-aligned base.
        alignas(4096) cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    };
    struct CUTE_ALIGNAS(128) QsaTensorStorageSharedKV {
        union {
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        };
        alignas(4096) cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    };
    using TensorStorageBase = std::conditional_t<LegacyQsaFp8,
        std::conditional_t<Share_QV_Smem, QsaTensorStorageSharedQV,
            std::conditional_t<Share_KV_Smem, QsaTensorStorageSharedKV, TensorStorageSeparateQV>>,
        TensorStorageDefault>;
#else
    using TensorStorageBase = TensorStorageDefault;
#endif

#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    // V reuses the second D128 pair after Q1-Q15 have been loaded into registers.
    struct CUTE_ALIGNAS(128) TensorStoragePairedQ {
        union {
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
            struct {
                cute::array_aligned<Element, D256PairedQLayout::ElementsPerPair> q_first_pair;
                cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
            };
        };
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
    };
    using TensorStorage = std::conditional_t<DecoupledD256Tuning, TensorStoragePairedQ, TensorStorageBase>;
    static_assert(!DecoupledD256Tuning || (Q_in_regs && sizeof(TensorStorage) == 256 * 1024));
#else
    using TensorStorage = TensorStorageBase;
#endif

    // Host side kernel arguments
    struct Arguments {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQK const stride_Q;
        Element* const ptr_K;  // Not Element const* since we might append to KV cache in-place
        ShapeQKV const shape_K;
        StrideQK const stride_K;
        Element* const ptr_V;
        int32_t const headdim_v;
        StrideV const stride_V;
        Element const* const ptr_K_new;
        ShapeQKV const shape_K_new;
        StrideQK const stride_K_new;
        Element const* const ptr_V_new;
        StrideV const stride_V_new;
        Element const* const ptr_Qv;
        StrideQK const stride_Qv;
        Element const* const ptr_rotary_cos;
        ShapeRotary const shape_rotary;
        StrideRotary const stride_rotary_cos;
        Element const* const ptr_rotary_sin;
        StrideRotary const stride_rotary_sin;
        bool const is_rotary_interleaved;
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
        int const* const ptr_pagetable;
#else
        int64_t const* const ptr_pagetable;
#endif
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        float const softmax_scale;
        float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
        StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
        int const window_size_left = -1, window_size_right = -1, attention_chunk = 0;
        float const softcap_val;
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const* const seqlens_rotary = nullptr;
#ifdef FA3_HLLM_BUILD
        // for holmes-llm
        bool is_generation_phase = false;
        int const* const mrope_position_deltas_ptr = nullptr;
#endif // FA3_HLLM_BUILD
        ElementSAux const* const ptr_S_aux = nullptr;
    };

    // Device side kernel params
    struct Params {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQK const stride_Q;
        ShapeQPacked const shape_Q_packed;
        StrideQPacked const stride_Q_packed;
        Element* const ptr_K;
        ShapeQKV const shape_K;
        StrideQK const stride_K;
        Element* const ptr_V;
        int32_t const headdim_v;
        StrideV const stride_V;
        Element const* const ptr_K_new;
        ShapeQKV const shape_K_new;
        StrideQK const stride_K_new;
        Element const* const ptr_V_new;
        StrideV const stride_V_new;
        Element const* const ptr_rotary_cos;
        ShapeRotary const shape_rotary;
        StrideRotary const stride_rotary_cos;
        Element const* const ptr_rotary_sin;
        StrideRotary const stride_rotary_sin;
        bool const is_rotary_interleaved;
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
        int const* const ptr_pagetable;
#else
        int64_t const* const ptr_pagetable;
#endif
        ShapePageTable const shape_pagetable;
        StridePageTable const stride_pagetable;
        cutlass::FastDivmod page_size_divmod;
        cutlass::FastDivmod qhead_per_khead_divmod;
        float const softmax_scale_log2;
        float const* ptr_q_descale, *ptr_k_descale, *ptr_v_descale;
        StrideDescale const stride_q_descale, stride_k_descale, stride_v_descale;
        float const softcap_val;
        int const window_size_left, window_size_right;
        cutlass::FastDivmod attention_chunk_divmod;
        int const num_splits;
        int const* const kv_batch_idx = nullptr;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const cu_seqlens_k_new = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
        int const* const leftpad_k = nullptr;
        int const* const seqlens_rotary = nullptr;
#ifdef FA3_HLLM_BUILD
        bool is_generation_phase = false;
        int const* const mrope_position_deltas_ptr = nullptr;
#endif // FA3_HLLM_BUILD
        ElementSAux const* const ptr_S_aux = nullptr;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        // If PackGQA, reshape Q to be ((qhead_per_khead, seqlen_q), head_size, nhead_k, batch_size)
        int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K));
        auto const shape_Q_packed = cute::conditional_return<!PackGQA>(
            args.shape_Q,
            make_shape(make_shape(qhead_per_khead, get<0>(args.shape_Q)), get<1>(args.shape_Q), get<2>(args.shape_K), get<3>(args.shape_Q))
        );
        auto const stride_Q_packed = cute::conditional_return<!PackGQA>(
            args.stride_Q,
            make_stride(make_stride(get<2>(args.stride_Q), get<0>(args.stride_Q)), get<1>(args.stride_Q), get<2>(args.stride_Q) * qhead_per_khead, get<3>(args.stride_Q))
        );
        if (get<1>(args.shape_rotary) > 0) {
            assert(args.ptr_rotary_cos != nullptr && args.ptr_rotary_sin != nullptr);
        }
        assert(args.num_splits >= 1);
        // Avoid dividing by zero
        cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
        attention_chunk_divmod.divisor = args.attention_chunk;
        // If there's tanh softcapping, we do tanh(scores * softmax_scale / softcap_val) * softcap_val.
        // Right after this, we multiply by log2(e) before applying exp2.
        // To reduce the number of instructions, we instead pre-multiply softmax_scale / softcap_val
        // (assigning it to params.softcap_val) and pre-multiply softcap_val * log2(e)
        // (assigning it to params.softmax_scale_log2).
        return {args.ptr_Q, args.shape_Q, args.stride_Q, shape_Q_packed, stride_Q_packed,
                args.ptr_K, args.shape_K, args.stride_K, args.ptr_V, args.headdim_v, args.stride_V,
                args.ptr_K_new, args.shape_K_new, args.stride_K_new, args.ptr_V_new, args.stride_V_new,
                args.ptr_rotary_cos, args.shape_rotary, args.stride_rotary_cos,
                args.ptr_rotary_sin, args.stride_rotary_sin, args.is_rotary_interleaved,
                args.ptr_pagetable, args.shape_pagetable, args.stride_pagetable,
                cutlass::FastDivmod(int(get<0>(args.shape_K))),
                cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                !Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
                args.ptr_q_descale, args.ptr_k_descale, args.ptr_v_descale,
                args.stride_q_descale, args.stride_k_descale, args.stride_v_descale,
                !Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
                args.window_size_left, args.window_size_right, attention_chunk_divmod,
                !Split ? 1 : args.num_splits,
                args.kv_batch_idx,
                args.cu_seqlens_q, args.cu_seqlens_k, args.cu_seqlens_k_new,
                args.seqused_q, args.seqused_k, args.leftpad_k, args.seqlens_rotary
#ifdef FA3_HLLM_BUILD
                , args.is_generation_phase
                , args.mrope_position_deltas_ptr
#endif // FA3_HLLM_BUILD
                , args.ptr_S_aux
                };
    }

    // Each lane owns pairs of adjacent scores in a four-token quad.
    struct QuadMask { uint32_t bits; };
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
    template <typename Scores>
    CUTLASS_DEVICE static void apply_quad_mask(Scores& scores, uint32_t mask, int tid) {
        static_assert(decltype(size<0>(scores))::value == 2 && decltype(size<1>(scores))::value == 8);
        uint32_t const bits = mask >> ((tid & 3) * 2);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bool const keep = (bits & (1u << (8 * i))) != 0;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                scores(mi, 2 * i) = keep ? scores(mi, 2 * i) : -INFINITY;
                scores(mi, 2 * i + 1) = keep ? scores(mi, 2 * i + 1) : -INFINITY;
            }
        }
    }
#endif
    struct EmptyGroupPrefixMaskState {};
    struct VerifiedSharedTile {};
    struct GroupPrefixMaskState {
        int lane_col_shift;
        uint32_t pref_m_lo;
        uint32_t pref_m_hi;
    };

    template <typename Scores>
    CUTLASS_DEVICE static void
    mask_group_prefix_hoisted(Scores& scores, GroupPrefixMaskState const& st) {
        Tensor values = make_tensor(scores.data(), flash::convert_layout_acc_rowcol(scores.layout()));
        if constexpr (kBlockN == 32 && decltype(size<0>(values))::value == 2 && decltype(size<1>(values))::value == 8) {
#ifdef FLASHATTENTION_QSA_FAST_TU
            constexpr uint32_t bitmask[8] = {
                ArchTag::kMinComputeCapability >= 89 ? 1u : 1u,
                ArchTag::kMinComputeCapability >= 89 ? 2u : (1u << 4),
                ArchTag::kMinComputeCapability >= 89 ? 0x100u : (1u << 8),
                ArchTag::kMinComputeCapability >= 89 ? 0x200u : (1u << 12),
                ArchTag::kMinComputeCapability >= 89 ? 0x10000u : (1u << 16),
                ArchTag::kMinComputeCapability >= 89 ? 0x20000u : (1u << 20),
                ArchTag::kMinComputeCapability >= 89 ? 0x1000000u : (1u << 24),
                ArchTag::kMinComputeCapability >= 89 ? 0x2000000u : (1u << 28),
            };
#else
            constexpr uint32_t bitmask[8] = {1u, 2u, 0x100u, 0x200u, 0x10000u, 0x20000u, 0x1000000u, 0x2000000u};
#endif
            uint32_t const s0 = st.pref_m_lo >> st.lane_col_shift;
            uint32_t const s1 = st.pref_m_hi >> st.lane_col_shift;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                values(_0{}, j) = (s0 & bitmask[j]) ? values(_0{}, j) : -INFINITY;
                values(_1{}, j) = (s1 & bitmask[j]) ? values(_1{}, j) : -INFINITY;
            }
        }
    }

    template <bool ApplyUnionMask = false, typename Scores, typename Lengths>
    CUTLASS_DEVICE static void
    mask_group_prefix(Scores& scores, Lengths const& lengths, int const qk_thread_idx, int const block,
                      uint32_t const* union_mask_base = nullptr, int const union_head_stride = 0,
                      cutlass::FastDivmod const& gqa_divmod = cutlass::FastDivmod(1), int const seqlen_q = 0) {
        if constexpr (ApplyUnionMask) {
            Tensor coords = TiledMmaQK{}.get_thread_slice(qk_thread_idx).partition_C(
                cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
            Tensor columns = make_tensor(coords.data(), flash::convert_layout_acc_rowcol(coords.layout()))(_0{}, _);
            Tensor values = make_tensor(scores.data(), flash::convert_layout_acc_rowcol(scores.layout()));
            if constexpr (kBlockN == 32) {
                auto const* blk_mask = union_mask_base + int64_t(block) * union_head_stride;
                if constexpr (decltype(size<0>(values))::value == 2) {
                    int const gqa = gqa_divmod.divisor;
                    if (gqa == 16) {
                        int const r0 = __ppu_read_firstlane(lengths(0));
                        uint32_t const m = r0 >= 0 ? __ppu_read_firstlane(__ldg(blk_mask + r0)) : 0u;
                        if (m != 0xFFFFFFFFu) {
                            #pragma unroll
                            for (int j = 0; j < size<1>(values); ++j) {
                                int const col = get<1>(columns(j));
                                bool const valid = ((m >> col) & 1u) != 0u;
                                values(_0{}, j) = valid ? values(_0{}, j) : -INFINITY;
                                values(_1{}, j) = valid ? values(_1{}, j) : -INFINITY;
                            }
                        }
                    } else if (gqa == 12 || gqa == 8) {
                        int const warp_id = __ppu_read_firstlane(qk_thread_idx >> 5);
                        int const q_lo = gqa_divmod.divide(warp_id * 16);
                        uint32_t const m_lo = (q_lo < seqlen_q) ? __ppu_read_firstlane(__ldg(blk_mask + q_lo)) : 0u;
                        uint32_t const m_hi = (q_lo + 1 < seqlen_q) ? __ppu_read_firstlane(__ldg(blk_mask + q_lo + 1)) : 0u;
                        if ((m_lo & m_hi) != 0xFFFFFFFFu) {
                            uint32_t const m0 = (lengths(_0{}) != q_lo) ? m_hi : m_lo;
                            uint32_t const m1 = (lengths(_1{}) != q_lo) ? m_hi : m_lo;
                            #pragma unroll
                            for (int j = 0; j < size<1>(values); ++j) {
                                int const col = get<1>(columns(j));
                                values(_0{}, j) = ((m0 >> col) & 1u) ? values(_0{}, j) : -INFINITY;
                                values(_1{}, j) = ((m1 >> col) & 1u) ? values(_1{}, j) : -INFINITY;
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int i = 0; i < size<0>(values); ++i) {
                            int const r = lengths(i);
                            uint32_t const m = r >= 0 ? __ldg(blk_mask + r) : 0u;
                            #pragma unroll
                            for (int j = 0; j < size<1>(values); ++j) {
                                values(i, j) = ((m >> get<1>(columns(j))) & 1u) ? values(i, j) : -INFINITY;
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < size<0>(values); ++i) {
                        int const r = lengths(i);
                        uint32_t const m = r >= 0 ? __ldg(blk_mask + r) : 0u;
                        #pragma unroll
                        for (int j = 0; j < size<1>(values); ++j) {
                            values(i, j) = ((m >> get<1>(columns(j))) & 1u) ? values(i, j) : -INFINITY;
                        }
                    }
                }
            }
        } else {
            Tensor coords = TiledMmaQK{}.get_thread_slice(qk_thread_idx).partition_C(
                cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
            bool needs_mask = false;
            #pragma unroll
            for (int i = 0; i < size(lengths); ++i) {
                needs_mask |= (block + 1) * kBlockN > lengths(i);
            }
            if (needs_mask) {
                Tensor columns = make_tensor(coords.data(), flash::convert_layout_acc_rowcol(coords.layout()))(_0{}, _);
                Tensor values = make_tensor(scores.data(), flash::convert_layout_acc_rowcol(scores.layout()));
                #pragma unroll
                for (int i = 0; i < size<0>(values); ++i) {
                    #pragma unroll
                    for (int j = 0; j < size<1>(values); ++j) {
                        if (block * kBlockN + get<1>(columns(j)) >= lengths(i)) { values(i, j) = -INFINITY; }
                    }
                }
            }
        }
    }

#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_QSA_FP8)
    // Dedicated FP8 Group4Prefix M64 (4-way N-split, M=64, N=64, W=4, S=2, 64 KB TSM = 4 CTAs/CU):
    // - Streamed Q from smem_q (2-slot ping-pong, frees 32 permanent VRegs -> 0 B stack)
    // - Warp-XOR K-atom rotation + 6-slot K prefetch ring
    // - SFU exp2f and packed E4M3 row sums; skip O rescale when all warp scales are one.
    // - Ping-pong buf[2][8] per-N64 FP32 promotion (0 B stack, 0 v.lop3, bit-exact IEEE FP32 add)
    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma_fp8_group_prefix_m64(Params const& params,
                             FrgTensorO& tOrO,
                             Softmax& softmax,
                             int const thread_idx,
                             SeqlenInfo_t const& seqlen_info,
                             cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
                             SharedStorage& shared_storage) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
        static_assert(kBlockM == 64 && kBlockN == 64 && kNWarps == 4 && kStages == 2
                      && kHeadDim == 256 && kHeadDimV == 256 && !Q_in_regs && Fp8PvNsplit);
        static_assert(sizeof(shared_storage.tensors) <= 64 * 1024);

        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const bidh_kv = bidh;
        int const seqlen_q = seqlen_info.seqlen_q;
        int const offset_q = seqlen_info.offset_q;
        int const seqlen_k = min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable)));
        int const n_block_max = (seqlen_k + 63) >> 6;

        int const warp_idx = __ppu_read_firstlane(thread_idx >> 5);
        int const k_xor = warp_idx & 3;

        auto* const sK_raw = shared_storage.tensors.mainloop.smem_k.data();
        auto* const sV_raw = shared_storage.tensors.mainloop.smem_v.data();
        auto* const sQ_raw = shared_storage.tensors.mainloop.smem_q.data();

        // Single non-duplicated accumulator clear + barrier before any branch;
        // always returning true also lets LLVM drop epilogue.store_zero.
        clear(tOrO);
        softmax.row_max(0) = -INFINITY;
        softmax.row_max(1) = -INFINITY;
        softmax.row_sum(0) = 0.f;
        softmax.row_sum(1) = 0.f;
        __ppu_barrier_sync(0, 128, 1u);

        if (n_block_max > 0) {
        int const bidb_kv_raw = __ppu_read_firstlane(params.kv_batch_idx == nullptr ? bidb : __ldg(params.kv_batch_idx + bidb));
        bool const use_sorted_micro_pt = (bidb_kv_raw < 0) && (params.ptr_V_new != nullptr);
        bool const use_union_bitmask = use_sorted_micro_pt && ((bidb_kv_raw & 1) != 0) && (params.ptr_K_new != nullptr);
        int const pt_row = use_sorted_micro_pt ? ((-1 - bidb_kv_raw) >> 1) : bidb_kv_raw;
        int const* const pt_base = use_sorted_micro_pt
            ? reinterpret_cast<int const*>(params.ptr_V_new) + int64_t(pt_row) * get<0>(params.stride_V_new)
            : params.ptr_pagetable + int64_t(pt_row) * get<0>(params.stride_pagetable);
        uint32_t const* const union_mask_base = use_union_bitmask
            ? reinterpret_cast<uint32_t const*>(params.ptr_K_new) + int64_t(pt_row) * get<0>(params.stride_K_new)
            : nullptr;
        int const mask_group_words = __ppu_read_firstlane(int(get<2>(params.stride_K_new)));
        uint32_t const gp_meta = union_mask_base != nullptr
            ? __ppu_read_firstlane(__ldg(union_mask_base + int(get<0>(params.stride_K_new)) - 1))
            : 0u;
        bool const has_packed_priv = (union_mask_base != nullptr) && ((gp_meta & 0x40000000u) != 0u);
        bool const first_needs_umask = (union_mask_base != nullptr) && ((gp_meta & 0x80000000u) != 0u);
        int const partial_n32 = union_mask_base != nullptr
            ? int(gp_meta & (has_packed_priv ? 255u : 0x7FFFFFFFu))
            : 0;
        int const partial_n64 = __ppu_read_firstlane(union_mask_base != nullptr ? ((partial_n32 + 1) >> 1) : 0);

        int const gqa = __ppu_read_firstlane(params.qhead_per_khead_divmod.divisor);
        auto const* const prefix_selected = reinterpret_cast<int const*>(params.ptr_rotary_cos);

        int const r0_valid = [&] {
            int const q0 = params.qhead_per_khead_divmod.divide(warp_idx * 16 + ((thread_idx & 31) >> 2));
            return (q0 < seqlen_q) ? q0 : -1;
        }();
        int const r1_valid = [&] {
            int const q1 = params.qhead_per_khead_divmod.divide(warp_idx * 16 + ((thread_idx & 31) >> 2) + 8);
            return (q1 < seqlen_q) ? q1 : -1;
        }();

        uint64_t const k_gmem_base = reinterpret_cast<uint64_t>(params.ptr_K + int64_t(bidh_kv) * get<2>(params.stride_K));
        uint64_t const v_gmem_base = reinterpret_cast<uint64_t>(params.ptr_V + int64_t(bidh_kv) * get<2>(params.stride_V));
        uint64_t const k_row_bytes = uint64_t(get<0>(params.stride_K));
        uint64_t const v_row_bytes = uint64_t(get<0>(params.stride_V));

        int const kv_row = thread_idx >> 2;
        int const kv_col = thread_idx & 3;
        int const kv_swz = kv_col ^ (kv_row & 7);
        auto load_tokens = [&](int n_blk, int (&toks)[2], bool mask_tail) {
            int const base_row = n_blk * 64 + kv_row;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                int const row = base_row + m * 32;
                toks[m] = (!mask_tail || row < seqlen_k) ? __ldg(pt_base + row) : -1;
            }
        };
        auto issue_kv = [&](auto masked, uint64_t gmem_base, uint64_t row_bytes, int const (&toks)[2], Element* smem_stage) {
            char* const dst_base = reinterpret_cast<char*>(smem_stage) + kv_row * 128;
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                int const tok = toks[m];
                bool const valid = !decltype(masked)::value || tok != -1;
                uint64_t const row_ptr = gmem_base + uint64_t(uint32_t(valid ? tok : 0)) * row_bytes + uint64_t(kv_col << 4);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int const dst_offset = m * 4096 + (k >> 1) * 8192 + ((kv_swz ^ ((k & 1) * 4)) << 4);
                    auto const* src = reinterpret_cast<cute::uint128_t const*>(row_ptr + uint64_t(k * 64));
                    auto& dst = *reinterpret_cast<cute::uint128_t*>(dst_base + dst_offset);
                    if constexpr (decltype(masked)::value) {
                        cute::PPU_CP_ASYNC_CACHEALWAYS_ZFILL<cute::uint128_t>::copy(*src, dst, valid);
                    } else {
                        cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>::copy(*src, dst);
                    }
                }
            }
        };

        // Load Q into smem_q (16 KB) and first K tile into sK[0] (16 KB).
        {
            int const row_in_pass = thread_idx >> 3;
            int const col_chunk = thread_idx & 7;
            int const swz_col_off = col_chunk ^ (row_in_pass & 7);
            uint64_t const q_gmem_base = reinterpret_cast<uint64_t>(
                params.ptr_Q + int64_t(offset_q) * get<0>(params.stride_Q)
                + (params.cu_seqlens_q == nullptr ? int64_t(bidb) * get<3>(params.stride_Q) : int64_t(0))
                + int64_t(bidh * gqa) * get<2>(params.stride_Q));
            uint64_t const q_row_bytes = uint64_t(get<0>(params.stride_Q));
            uint64_t const q_head_bytes = uint64_t(get<2>(params.stride_Q));
            char* const dst_q = reinterpret_cast<char*>(sQ_raw) + ((row_in_pass * 8 + swz_col_off) << 4);
            #pragma unroll 1
            for (int m = 0; m < 4; ++m) {
                int const r = m * 16 + row_in_pass;
                int h_local;
                int const q_idx = params.qhead_per_khead_divmod.divmod(h_local, r);
                bool const valid = (q_idx < seqlen_q);
                uint64_t const q_ptr = q_gmem_base
                    + uint64_t(uint32_t(valid ? q_idx : 0)) * q_row_bytes
                    + uint64_t(uint32_t(h_local)) * q_head_bytes
                    + uint64_t(col_chunk << 4);
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    auto const* src = reinterpret_cast<cute::uint128_t const*>(q_ptr + uint64_t(k * 128));
                    cute::PPU_CP_ASYNC_CACHEREADONLY_ZFILL<cute::uint128_t>::copy(
                        *src, *reinterpret_cast<cute::uint128_t*>(dst_q + m * 2048 + k * 8192), valid);
                }
            }
            cute::cp_async_fence();
        }
        int tok_next[2];
        load_tokens(n_block_max - 1, tok_next, !use_union_bitmask);
        issue_kv(cute::true_type{}, k_gmem_base, k_row_bytes, tok_next, sK_raw);
        cute::cp_async_fence();

        issue_kv(cute::true_type{}, v_gmem_base, v_row_bytes, tok_next, sV_raw);
        cute::cp_async_fence();
        flash::cp_async_wait<1>();
        __syncthreads();
        if (n_block_max - 2 >= 0) {
            load_tokens(n_block_max - 2, tok_next, false);
            issue_kv(cute::false_type{}, k_gmem_base, k_row_bytes, tok_next, sK_raw + 16384);
        }
        cute::cp_async_fence();

        int const q_base_16 = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(sQ_raw) >> 4) + warp_idx * 128);
        int const k_cur_16 = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(sK_raw) >> 4));
        int const v_cur_16 = __ppu_read_firstlane(int(cute::cast_smem_ptr_to_uint(sV_raw) >> 4));
        int const v_cube = __ppu_read_firstlane((warp_idx * 64) >> 7);
        int const v_w0_16 = __ppu_read_firstlane(((warp_idx * 64) & 127) >> 4);
        float const scale = softmax.softmax_scale_log2;
        bool const uniform_q = gqa == 16;
        bool const two_q = gqa == 12;
        // For GQA12 the 16 packed rows always span q_a and q_a + 1.
        int const q_a = __ppu_read_firstlane(two_q ? warp_idx * 4 / 3 : 0);
        int const q_b = __ppu_read_firstlane(q_a + 1);
        // Padded QK rows are not stored, but every warp still participates in N-split PV.
        bool const warp_has_q = warp_idx * 16 < seqlen_q * gqa;
        int len0 = 0, len1 = 0;
        int prefix_full_n64 = 0;
        if (union_mask_base == nullptr && warp_has_q) {
            if (uniform_q) {
                len0 = len1 = __ppu_read_firstlane(__ldg(prefix_selected + offset_q + warp_idx));
                prefix_full_n64 = len0 >> 6;
            } else {
                len0 = r0_valid >= 0 ? __ldg(prefix_selected + offset_q + r0_valid) : 0;
                len1 = r1_valid >= 0 ? __ldg(prefix_selected + offset_q + r1_valid) : 0;
                // The four adjacent lanes for each pair of rows have identical lengths.
                int min_len = min(len0, len1);
                min_len = min(min_len, __shfl_xor_sync(0xffffffffu, min_len, 4));
                min_len = min(min_len, __shfl_xor_sync(0xffffffffu, min_len, 8));
                min_len = min(min_len, __shfl_xor_sync(0xffffffffu, min_len, 16));
                prefix_full_n64 = __ppu_read_firstlane(min_len) >> 6;
            }
        }

        auto apply_mask_n32 = [&](float (&s_reg)[4][8], auto half, uint32_t m0, uint32_t m1) {
            int const col_shift = (thread_idx & 3) * 2;
            uint32_t const s0 = m0 >> col_shift;
            uint32_t const s1 = m1 >> col_shift;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                int const b0 = nt * 16;
                int const b1 = b0 + 8;
                auto& s = s_reg[decltype(half)::value * 2 + nt];
                s[0] = (s0 & (1u << (b0 + 0))) ? s[0] : -INFINITY;
                s[1] = (s0 & (1u << (b0 + 1))) ? s[1] : -INFINITY;
                s[4] = (s0 & (1u << (b1 + 0))) ? s[4] : -INFINITY;
                s[5] = (s0 & (1u << (b1 + 1))) ? s[5] : -INFINITY;
                s[2] = (s1 & (1u << (b0 + 0))) ? s[2] : -INFINITY;
                s[3] = (s1 & (1u << (b0 + 1))) ? s[3] : -INFINITY;
                s[6] = (s1 & (1u << (b1 + 0))) ? s[6] : -INFINITY;
                s[7] = (s1 & (1u << (b1 + 1))) ? s[7] : -INFINITY;
            }
        };
        auto quad_uniform = [](uint32_t mask) {
            // The union bitmap can also contain arbitrary per-token masks.
            return mask == ((mask & 0x11111111u) * 15u);
        };
        auto apply_quad_mask_n32 = [](float (&s_reg)[4][8], auto half, uint32_t m0, uint32_t m1, int q_lane) {
            int const shift = 2 * (q_lane & 2);
            uint32_t const bits0 = m0 >> shift;
            uint32_t const bits1 = m1 >> shift;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                auto& s = s_reg[decltype(half)::value * 2 + nt];
                bool const b00 = bits0 & (1u << (16 * nt));
                bool const b10 = bits1 & (1u << (16 * nt));
                bool const b08 = bits0 & (1u << (16 * nt + 8));
                bool const b18 = bits1 & (1u << (16 * nt + 8));
                s[0] = b00 ? s[0] : -INFINITY;
                s[1] = b00 ? s[1] : -INFINITY;
                s[2] = b10 ? s[2] : -INFINITY;
                s[3] = b10 ? s[3] : -INFINITY;
                s[4] = b08 ? s[4] : -INFINITY;
                s[5] = b08 ? s[5] : -INFINITY;
                s[6] = b18 ? s[6] : -INFINITY;
                s[7] = b18 ? s[7] : -INFINITY;
            }
        };
        auto prefix_mask_n32 = [](int d) -> uint32_t {
            return d <= 0 ? 0u : ~0u >> max(0, 32 - d);
        };

        int q_addr_16[8];
        int k_offset_16[32];
        #pragma unroll
        for (int step = 0; step < 8; ++step) {
            int const atom = (step >> 2) * 512 + ((step & 3) ^ k_xor) * 2;
            q_addr_16[step] = __ppu_read_firstlane(q_base_16 + atom);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                k_offset_16[4 * step + nt] = __ppu_read_firstlane(atom + nt * 128);
            }
        }

        int n_block = n_block_max - 1;
        int st = 0;
        #pragma unroll 1
        do {
            int const nst = st ^ 1;
            int tok_k2[2];
            bool const has_k2 = n_block >= 2;
            if (has_k2) {
                load_tokens(n_block - 2, tok_k2, false);
            }
            int const lane = thread_idx & 31;
            int const p = lane >> 2;
            int const q = lane & 3;
            bool const needs_mask = warp_has_q && (union_mask_base == nullptr ? n_block >= prefix_full_n64
                : n_block < partial_n64 || (first_needs_umask && n_block == n_block_max - 1));
            // Keep scalar words separate from lane-varying words so scalar waits can follow QK.
            uint32_t lo = 0, hi = 0, lo_b = 0, hi_b = 0;
            uint32_t m_lo0 = 0, m_hi0 = 0, m_lo1 = 0, m_hi1 = 0;
            if (union_mask_base != nullptr && needs_mask) {
                uint32_t const* const bm_lo = union_mask_base + int64_t(2 * n_block) * mask_group_words;
                uint32_t const* const bm_hi = bm_lo + mask_group_words;
                if (uniform_q) {
                    lo = __ppu_read_firstlane(__ldg(bm_lo + warp_idx));
                    hi = __ppu_read_firstlane(__ldg(bm_hi + warp_idx));
                } else if (two_q) {
                    lo = __ppu_read_firstlane(__ldg(bm_lo + q_a));
                    hi = __ppu_read_firstlane(__ldg(bm_hi + q_a));
                    if (q_b < seqlen_q) {
                        lo_b = __ppu_read_firstlane(__ldg(bm_lo + q_b));
                        hi_b = __ppu_read_firstlane(__ldg(bm_hi + q_b));
                    }
                } else {
                    m_lo0 = r0_valid >= 0 ? __ldg(bm_lo + r0_valid) : 0u;
                    m_hi0 = r0_valid >= 0 ? __ldg(bm_hi + r0_valid) : 0u;
                    m_lo1 = r1_valid >= 0 ? __ldg(bm_lo + r1_valid) : 0u;
                    m_hi1 = r1_valid >= 0 ? __ldg(bm_hi + r1_valid) : 0u;
                }
            }

            // 1) QK GEMM: streamed Q (2-slot ping-pong) + warp-XOR K-atom rotation + 6-slot K ring.
            float s_reg[4][8];
            int const k_st_16 = __ppu_read_firstlane(k_cur_16 + st * 1024);
            {
                constexpr int k_slots = 4;
                uint32_t q_buf[2][4];
                uint32_t k_ring[k_slots][4];
                auto load_q_step = [&](int step) {
                    cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>()(reinterpret_cast<int*>(q_buf[step & 1]), q_addr_16[step], 1, 64, 0);
                };
                auto load_k = [&](int idx) {
                    int const addr = __ppu_read_firstlane(k_st_16 + k_offset_16[idx]);
                    cute::PPU0015_TSM_LD_SWZL_IMPL<Element, false>()(reinterpret_cast<int*>(k_ring[idx % k_slots]), addr, 64, 1, 0);
                };
                #pragma hggc mmatiestrictly
                {
                    load_q_step(0);
                    cute::for_each(cute::make_int_sequence<k_slots>{}, [&](auto i_c) { load_k(decltype(i_c)::value); });
                    __ppu_sched_bound();
                    cute::for_each(cute::make_int_sequence<32>{}, [&](auto idx_c) {
                        constexpr int idx = decltype(idx_c)::value;
                        constexpr int step = idx >> 2;
                        constexpr int nt = idx & 3;
                        if constexpr (nt == 0 && step + 1 < 8) { load_q_step(step + 1); }
                        if constexpr (step == 0) {
                            flash::qsa_fp8_qk_mma_zero(s_reg[nt], q_buf[0], k_ring[idx % k_slots]);
                        } else {
                            flash::qsa_fp8_qk_mma_acc(s_reg[nt], q_buf[step & 1], k_ring[idx % k_slots]);
                        }
                        if constexpr (idx + k_slots < 32) { load_k(idx + k_slots); }
                    });
                }
            }

            // 2) Score masking + online softmax + packed f16x2 tree row_sum.
            if (needs_mask) {
                if (uniform_q && union_mask_base != nullptr) {
                    if (lo != ~0u) {
                        if (quad_uniform(lo)) { apply_quad_mask_n32(s_reg, Int<0>{}, lo, lo, q); }
                        else { apply_mask_n32(s_reg, Int<0>{}, lo, lo); }
                    }
                    if (hi != ~0u) {
                        if (quad_uniform(hi)) { apply_quad_mask_n32(s_reg, Int<1>{}, hi, hi, q); }
                        else { apply_mask_n32(s_reg, Int<1>{}, hi, hi); }
                    }
                } else if (two_q && union_mask_base != nullptr) {
                    bool const a0 = r0_valid == q_a;
                    bool const a1 = r1_valid == q_a;
                    if ((lo & lo_b) != ~0u) {
                        uint32_t const m0 = a0 ? lo : lo_b, m1 = a1 ? lo : lo_b;
                        if (quad_uniform(lo) && quad_uniform(lo_b)) {
                            apply_quad_mask_n32(s_reg, Int<0>{}, m0, m1, q);
                        } else { apply_mask_n32(s_reg, Int<0>{}, m0, m1); }
                    }
                    if ((hi & hi_b) != ~0u) {
                        uint32_t const m0 = a0 ? hi : hi_b, m1 = a1 ? hi : hi_b;
                        if (quad_uniform(hi) && quad_uniform(hi_b)) {
                            apply_quad_mask_n32(s_reg, Int<1>{}, m0, m1, q);
                        } else { apply_mask_n32(s_reg, Int<1>{}, m0, m1); }
                    }
                } else {
                    if (union_mask_base == nullptr) {
                        int const d0 = len0 - n_block * 64;
                        int const d1 = len1 - n_block * 64;
                        m_lo0 = prefix_mask_n32(d0);
                        m_hi0 = prefix_mask_n32(d0 - 32);
                        m_lo1 = prefix_mask_n32(d1);
                        m_hi1 = prefix_mask_n32(d1 - 32);
                    }
                    if (!__all_sync(0xffffffffu, (m_lo0 & m_lo1) == ~0u)) {
                        apply_mask_n32(s_reg, Int<0>{}, m_lo0, m_lo1);
                    }
                    if (!__all_sync(0xffffffffu, (m_hi0 & m_hi1) == ~0u)) {
                        apply_mask_n32(s_reg, Int<1>{}, m_hi0, m_hi1);
                    }
                }
            }

            float mx0 = fmaxf(fmaxf(s_reg[0][0], s_reg[0][1]), fmaxf(s_reg[0][4], s_reg[0][5]));
            float mx1 = fmaxf(fmaxf(s_reg[0][2], s_reg[0][3]), fmaxf(s_reg[0][6], s_reg[0][7]));
            #pragma unroll
            for (int nt = 1; nt < 4; ++nt) {
                mx0 = fmaxf(mx0, fmaxf(fmaxf(s_reg[nt][0], s_reg[nt][1]), fmaxf(s_reg[nt][4], s_reg[nt][5])));
                mx1 = fmaxf(mx1, fmaxf(fmaxf(s_reg[nt][2], s_reg[nt][3]), fmaxf(s_reg[nt][6], s_reg[nt][7])));
            }
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

            float const prev0 = softmax.row_max(0);
            float const prev1 = softmax.row_max(1);
            float new0 = fmaxf(prev0, mx0);
            float new1 = fmaxf(prev1, mx1);
            float sc0 = 1.f;
            float sc1 = 1.f;
            if (prev0 != -INFINITY && new0 > prev0) {
                float const diff0 = (prev0 - new0) * scale;
                if (diff0 < -0.75f) { sc0 = exp2f(diff0); }
                else { new0 = prev0; }
            }
            if (prev1 != -INFINITY && new1 > prev1) {
                float const diff1 = (prev1 - new1) * scale;
                if (diff1 < -0.75f) { sc1 = exp2f(diff1); }
                else { new1 = prev1; }
            }
            softmax.row_max(0) = new0;
            softmax.row_max(1) = new1;
            float const max_sc0 = (new0 == -INFINITY) ? 0.f : (new0 * scale - 8.f);
            float const max_sc1 = (new1 == -INFINITY) ? 0.f : (new1 * scale - 8.f);

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s_reg[nt][0] = s_reg[nt][0] * scale - max_sc0;
                s_reg[nt][1] = s_reg[nt][1] * scale - max_sc0;
                s_reg[nt][4] = s_reg[nt][4] * scale - max_sc0;
                s_reg[nt][5] = s_reg[nt][5] * scale - max_sc0;
                s_reg[nt][2] = s_reg[nt][2] * scale - max_sc1;
                s_reg[nt][3] = s_reg[nt][3] * scale - max_sc1;
                s_reg[nt][6] = s_reg[nt][6] * scale - max_sc1;
                s_reg[nt][7] = s_reg[nt][7] * scale - max_sc1;
            }
            uint4 p_pack[2];
            __half2 ps0[4], ps1[4];
            #pragma unroll
            for (int mk = 0; mk < 2; ++mk) {
                uint32_t u[4];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    int const nt = 2 * mk + sub;
                    u[2 * sub + 0] = flash::qsa_fp8_cvt_e4m3x4_f16sum(
                        exp2f(s_reg[nt][0]), exp2f(s_reg[nt][1]),
                        exp2f(s_reg[nt][4]), exp2f(s_reg[nt][5]), ps0[nt]);
                    u[2 * sub + 1] = flash::qsa_fp8_cvt_e4m3x4_f16sum(
                        exp2f(s_reg[nt][2]), exp2f(s_reg[nt][3]),
                        exp2f(s_reg[nt][6]), exp2f(s_reg[nt][7]), ps1[nt]);
                }
                p_pack[mk] = make_uint4(u[0], u[1], u[2], u[3]);
            }
            {
                __half2 const s0_tot = __hadd2(__hadd2(ps0[0], ps0[1]), __hadd2(ps0[2], ps0[3]));
                __half2 const s1_tot = __hadd2(__hadd2(ps1[0], ps1[1]), __hadd2(ps1[2], ps1[3]));
                float2 const f0 = __half22float2(s0_tot);
                float2 const f1 = __half22float2(s1_tot);
                softmax.row_sum(0) = softmax.row_sum(0) * sc0 + (f0.x + f0.y);
                softmax.row_sum(1) = softmax.row_sum(1) * sc1 + (f1.x + f1.y);
            }

            // Retire QK reads before reusing this K stage for P and scales.
            char* const bcast = reinterpret_cast<char*>(sK_raw) + st * 16384;
            __syncthreads();
            float* const scales = reinterpret_cast<float*>(bcast + 4096);
            int* const scale_flags = reinterpret_cast<int*>(scales + 64);
            bool const warp_rescale = __any_sync(0xffffffffu, sc0 != 1.f || sc1 != 1.f);
            if (lane == 0) { scale_flags[warp_idx] = warp_rescale; }
            if (warp_rescale && q == 0) {
                scales[warp_idx * 16 + p] = sc0;
                scales[warp_idx * 16 + p + 8] = sc1;
            }
            *reinterpret_cast<uint4*>(bcast + (warp_idx * 2 + 0) * 512 + lane * 16) = p_pack[0];
            *reinterpret_cast<uint4*>(bcast + (warp_idx * 2 + 1) * 512 + lane * 16) = p_pack[1];
            flash::cp_async_wait<1>();
            __syncthreads();

            if (__any_sync(0xffffffffu, scale_flags[q] != 0)) {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (scale_flags[m] == 0) { continue; }
                    float const ev = scales[16 * m + p];
                    float const od = scales[16 * m + p + 8];
                    #pragma unroll
                    for (int mn = 0; mn < 4; ++mn) {
                        tOrO(0, m, mn) *= ev; tOrO(1, m, mn) *= ev;
                        tOrO(2, m, mn) *= od; tOrO(3, m, mn) *= od;
                        tOrO(4, m, mn) *= ev; tOrO(5, m, mn) *= ev;
                        tOrO(6, m, mn) *= od; tOrO(7, m, mn) *= od;
                    }
                }
            }
            auto refill_v = [&] {
                __syncthreads();
                if (n_block > 0) {
                    issue_kv(cute::false_type{}, v_gmem_base, v_row_bytes, tok_next, sV_raw);
                }
                cute::cp_async_fence();
            };
            if (__builtin_expect(get<1>(params.shape_rotary) == 0, 1)) {
                int const v_col0_16 = __ppu_read_firstlane(v_cur_16 + v_cube * 512 + v_w0_16);
                flash::qsa_fp8_pv_pp_inter_0stack(tOrO, bcast, v_col0_16, lane, refill_v);
            } else {
                refill_v();
            }
            flash::cp_async_wait<1>();
            __syncthreads();
            if (has_k2) {
                issue_kv(cute::false_type{}, k_gmem_base, k_row_bytes, tok_k2, sK_raw + st * 16384);
                #pragma unroll
                for (int m = 0; m < 2; ++m) { tok_next[m] = tok_k2[m]; }
            }
            cute::cp_async_fence();
            st = nst;
        } while (--n_block >= 0);

        flash::cp_async_wait<0>();
        } // if (n_block_max > 0)

        int const descale_bidb = params.seqlens_rotary != nullptr
            ? __ldg(params.seqlens_rotary + (params.cu_seqlens_q ? __ldg(params.cu_seqlens_q + bidb) : bidb))
            : bidb;
        float const v_descale = params.ptr_v_descale == nullptr ? 1.0f
            : params.ptr_v_descale[descale_bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
        Tensor scores_scale = softmax.finalize(v_descale);
        float* const final_sc_ptr = reinterpret_cast<float*>(sK_raw);
        softmax.write_scales_to_smem(final_sc_ptr, warp_idx, scores_scale);
        __ppu_barrier_sync(0, 128, 1u);
        flash::rescale_o_nsplit(tOrO, final_sc_ptr);
        flash::permute_output_fp8(tOrO);
        return true;
#else
        assert(false && "Fp8Group4PrefixM64 requires PPU0015");
        return true;
#endif
    }
#endif

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    template <bool ReuseTokens=false, typename SharedStorage, typename FrgTensorO, typename Softmax>
#else
    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
#endif
    CUTLASS_DEVICE bool
    mma(Params const& params,
        FrgTensorO& tOrO,
        Softmax& softmax,
        int const thread_idx,
        SeqlenInfo_t const& seqlen_info,
        cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
        SharedStorage& shared_storage
        ) {
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_QSA_FP8)
        if constexpr (Fp8GroupPrefix) {
            return mma_fp8_group_prefix_m64(params, tOrO, softmax, thread_idx, seqlen_info, block_coord, shared_storage);
        } else {
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        if constexpr (!ReuseTokens && Is_QSA && !Is_FP8
                      && (QsaConfig::ReuseTokenIndices || (QsaConfig::QueryFirst && !Split))) {
            if (QsaConfig::ReuseTokenIndices
                || (std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) >= 2048
                && (get<0>(params.shape_Q) >= 8192
                    || int64_t(get<0>(params.shape_K)) * get<3>(params.shape_K) < 65536))) {
                return mma<true>(params, tOrO, softmax, thread_idx, seqlen_info, block_coord, shared_storage);
            }
        }
#endif
        static_assert(is_rmem<FrgTensorO>::value, "O tensor must be rmem resident.");
        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr int kBlockN = get<1>(TileShape_MNK{});

        // can't use auto [m_block, ...] = block_coord since structured binding cannot be captured in lambda
        int const m_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        int const split_idx = get<3>(block_coord);
        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        auto n_block_min_max = BlockMN_t::get_n_block_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod, Is_QSA ? int(get<1>(params.shape_pagetable)) : 0);
        int n_block_min = get<0>(n_block_min_max);
        int n_block_max = get<1>(n_block_min_max);
        // It's possible to have n_block_max <= n_block_min. We don't want to load Q or change any barrier
        if constexpr (Is_causal || Is_local || Varlen || Split || Is_QSA) {
            if (n_block_max <= n_block_min) { return false; }
        }

        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});
        // sVt shapes the tOsVt smem reads (BF16) and the tOrV B fragment;
        // FP8 V-direct assembles B from raw smem_v directly.
        Tensor sVt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});

        bool const is_varlen_q = Varlen && params.cu_seqlens_q;
        bool const is_varlen_k = Varlen && params.cu_seqlens_k;

        auto shape_V = make_shape(get<0>(params.shape_K), params.headdim_v, get<2>(params.shape_K), get<3>(params.shape_K));
        int const bidb_kv_raw = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];
        int const bidb_kv = GroupPrefix && bidb_kv_raw < 0 && params.ptr_V_new != nullptr ? 0 : bidb_kv_raw;
        auto const union_mask_base = [&]() {
            if constexpr (GroupPrefix && !Is_FP8) {
                bool const use_sorted_micro_pt = bidb_kv_raw < 0 && params.ptr_V_new != nullptr;
                bool const use_union_bitmask = use_sorted_micro_pt && ((bidb_kv_raw & 1) != 0) && params.ptr_K_new != nullptr;
                int const pt_row = use_sorted_micro_pt ? ((-1 - bidb_kv_raw) >> 1) : bidb_kv;
                return use_union_bitmask
                    ? reinterpret_cast<uint32_t const*>(params.ptr_K_new) + int64_t(pt_row) * get<0>(params.stride_K_new)
                    : static_cast<uint32_t const*>(nullptr);
            } else {
                return static_cast<uint32_t const*>(nullptr);
            }
        }();
        Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor gQ = local_tile(make_mix_tensor_like(mQ), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));  // (M, K)
        Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K + seqlen_info.offset_k * get<0>(params.stride_K)), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        Tensor gK = [&] {
            if constexpr (DenseM64Paired) {
                return local_tile(mK, select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
            } else {
                return local_tile(make_mix_tensor_like(mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
            }
        }();
        auto ptr_V = params.ptr_V;
        if constexpr (Is_QSA_FP8) { ptr_V += (blockIdx.x % QsaConfig::VParts) * kHeadDimV; }
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
        Tensor gV = [&]() -> auto {
            if constexpr (V_colmajor) {
                Tensor mV = make_tensor(make_gmem_ptr(ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), select<1, 0, 2, 3>(params.shape_K), select<1, 0, 2, 3>(params.stride_V))(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
                return local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK{}), make_coord(_0{}, _));  // (K, N, _)
            } else {
                Tensor mV = make_tensor(make_gmem_ptr(ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
                if constexpr (DenseM64Paired) {
                    return local_tile(mV, select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));
                } else {
                    return local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));
                }
            }
        }();
#else
        Tensor mV = make_tensor(make_gmem_ptr(ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        Tensor gV = [&] {
            if constexpr (DenseM64Paired) {
                return local_tile(mV, select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));
            } else {
                return local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));
            }
        }();
#endif
        Tensor gS_aux = make_tensor(make_gmem_ptr(params.ptr_S_aux), make_shape(get<2>(params.shape_Q)));

        GmemTiledCopyQ gmem_tiled_copy_Q;
        GmemTiledCopyKV gmem_tiled_copy_K;
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
        GmemTiledCopyV gmem_tiled_copy_V;
#else
        GmemTiledCopyKV gmem_tiled_copy_V;
#endif
        auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(thread_idx);
        auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(thread_idx);
        auto gmem_thr_copy_V = gmem_tiled_copy_V.get_thread_slice(thread_idx);
        auto gmem_thr0_copy_Q = gmem_tiled_copy_Q.get_thread_slice(_0{});  // For index calculation
        auto gmem_thr0_copy_KV = gmem_tiled_copy_K.get_thread_slice(_0{});  // For index calculation

        Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K, nblocksN)
        Tensor tKsK = gmem_thr_copy_K.partition_D(sK);
        Tensor tVgV = gmem_thr_copy_V.partition_S(gV);  // (VCPY, VCPY_N, VCPY_K, nblocksN)
        Tensor tVsV = gmem_thr_copy_V.partition_D(sV);

        TiledMma tiled_mma;
        TiledMmaQK tiled_mma_qk;
        auto thr_mma = tiled_mma.get_slice(thread_idx);
        int const qk_thread_idx = GroupPrefix && kNWarps == 8 && kBlockM == 64 ? (thread_idx & 127)
            : QsaReplicateQK ? (thread_idx & 31) : thread_idx;
        auto thr_mma_qk = tiled_mma_qk.get_slice(qk_thread_idx);

        // Allocate "fragments/descriptors"
        Tensor tSrQ = thr_mma_qk.partition_fragment_A(sQ);

#if defined(USE_PPU) && USE_AIU
        if constexpr (!DenseM64Paired && ArchTag::kMinComputeCapability >= 89) {
            gmem_tiled_copy_Q.desc_.init(nullptr, seqlen_info.seqlen_q, get<1>(params.shape_Q), get<0>(params.stride_Q));
            gmem_tiled_copy_K.desc_.init(nullptr, seqlen_info.seqlen_k, get<1>(params.shape_Q), get<0>(params.stride_K));
#if !defined(FLASHATTENTION_DISABLE_FP8)
            if constexpr (V_colmajor) {
                gmem_tiled_copy_V.desc_.init(nullptr, get<1>(shape_V), seqlen_info.seqlen_k, get<1>(params.stride_V));
            } else {
                gmem_tiled_copy_V.desc_.init(nullptr, seqlen_info.seqlen_k, get<1>(shape_V), get<0>(params.stride_V));
            }
#else
            gmem_tiled_copy_V.desc_.init(nullptr, seqlen_info.seqlen_k, get<1>(shape_V), get<0>(params.stride_V));
#endif
        } else if constexpr (!DenseM64Paired) {
            int aiu_offset_q = get<1>(params.shape_Q) == kHeadDim ? 0 : (get<0>(params.stride_Q) - get<1>(params.shape_Q));
            int aiu_offset_k = get<1>(params.shape_Q) == kHeadDim ? 0 : (get<0>(params.stride_K) - get<1>(params.shape_Q));
            int aiu_offset_v = get<1>(shape_V) == kHeadDimV ? 0 : (get<0>(params.stride_V) - get<1>(shape_V));
            gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_q, get<0>(params.stride_Q), kBlockM, kBlockKGmem, aiu_offset_q};
            gmem_tiled_copy_K.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_k, get<0>(params.stride_K), kBlockN, kBlockKGmem, aiu_offset_k};
            gmem_tiled_copy_V.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_k, get<0>(params.stride_V), kBlockN, kBlockKGmem, aiu_offset_v};
        }
        const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
        [[maybe_unused]] const int lane = threadIdx.x % 32;  // P3 only
        const int tid_thread_slice = warp_idx * 32;
#else
        const int tid_thread_slice = thread_idx;
#endif
        // TSM uses a warp-uniform descriptor; LDSM uses lane-local addresses.
        int const qk_tid_thread_slice = GroupPrefix && kNWarps == 8 && kBlockM == 64 ? (tid_thread_slice & 127)
            : QsaReplicateQK ? 0 : tid_thread_slice;
        // Copy Atom retiling
        auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
        auto smem_thr_copy_Q = !PackGQA || QsaTsmQ || Sm80PackGqaTsmQ ? smem_tiled_copy_Q.get_thread_slice(qk_tid_thread_slice) : smem_tiled_copy_Q.get_thread_slice(qk_thread_idx);
        auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyAtomK{}, tiled_mma_qk);
        auto smem_tiled_copy_V = make_tiled_copy_B(SmemCopyAtomKVt{}, tiled_mma);
#if defined(USE_PPU) && USE_AIU
        auto smem_thr_copy_K = !PagedKV || PagedKVAiu || QsaTsmK ? smem_tiled_copy_K.get_thread_slice(qk_tid_thread_slice) : smem_tiled_copy_K.get_thread_slice(qk_thread_idx);
        auto smem_thr_copy_V = LegacyQsaFp8 ? smem_tiled_copy_V.get_thread_slice(thread_idx)
            : (!PagedKV || PagedKVAiu || QsaTsmKV) ? smem_tiled_copy_V.get_thread_slice(tid_thread_slice) : smem_tiled_copy_V.get_thread_slice(thread_idx);
#else
        auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(qk_thread_idx);
        auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(thread_idx);
#endif
        Tensor tSsQ = [&]() -> auto {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (DecoupledD256Tuning) {
                // Paired Q addresses its swizzled storage directly.
                return sQ;
            } else
#endif
            if constexpr (Group4PairedQK) {
                return smem_thr_copy_Q.partition_S(make_mix_tensor_like(make_tensor(sQ.data(), make_layout(make_shape(Int<kBlockM>{}, Int<kHeadDim>{})))));
            } else if constexpr (QsaTsmQ) {
                return smem_thr_copy_Q.partition_S(make_mix_tensor_like(make_tensor(sQ.data(), make_layout(shape(sQ)))));
            } else if constexpr (Sm80PackGqaTsmQ) {
                auto sQ_aiu = make_tensor(sQ.data(), tile_to_shape(SmemLayoutAtomQKV{}, select<0, 2>(TileShape_MNK{})));
                return smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ_aiu));
            } else if constexpr (!PackGQA) {
                return smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));
            } else {
                return smem_thr_copy_Q.partition_S(sQ);
            }
        }();
#if defined(USE_PPU) && USE_AIU
        Tensor tSsK = [&]() -> auto {
            if constexpr (Group4PairedQK) {
                return smem_thr_copy_K.partition_S(make_mix_tensor_like(make_tensor(sK.data(), make_layout(make_shape(Int<kBlockN>{}, Int<kHeadDim>{}, Int<kStages>{})))));
            } else if constexpr (QsaTsmK) {
                return smem_thr_copy_K.partition_S(make_mix_tensor_like(make_tensor(sK.data(), make_layout(shape(sK)))));
            } else if constexpr (!PagedKV || PagedKVAiu) {
                return smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));
            } else {
                return smem_thr_copy_K.partition_S(sK);
            }
        }();
        Tensor tOsVt = [&]() -> auto {
            if constexpr (Group4PairedV) {
                return smem_thr_copy_V.partition_S(make_mix_tensor_like(make_tensor(sVt.data(), make_layout(make_shape(Int<kHeadDimV>{}, Int<kBlockN>{}, Int<kStages>{})))));
            } else if constexpr (!Is_QSA_FP8 && QsaTsmKV) {
                return smem_thr_copy_V.partition_S(make_mix_tensor_like(make_tensor(sVt.data(), make_layout(shape(sVt)))));
            } else
            if constexpr (!PagedKV || PagedKVAiu) {
                return smem_thr_copy_V.partition_S(make_mix_tensor_like(sVt));
            } else {
                return smem_thr_copy_V.partition_S(sVt);
            }
        }();
#else
        Tensor tSsK = smem_thr_copy_K.partition_S(sK);
        Tensor tOsVt = smem_thr_copy_V.partition_S(sVt);
#endif

        // Predicates
        Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));
        Tensor tKcK = gmem_thr_copy_K.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_KV.partition_S(cK);
        Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
        #pragma unroll
        for (int k = 0; k < size(tKpK); ++k) { tKpK(k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(params.shape_K); }
        Tensor cV = cute::make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));
        Tensor tVcV = gmem_thr_copy_V.partition_S(cV);
        Tensor t0VcV = gmem_thr0_copy_KV.partition_S(cV);
        Tensor tVpV = make_tensor<bool>(make_shape(size<2>(tVsV)));
        #pragma unroll
        for (int k = 0; k < size(tVpV); ++k) { tVpV(k) = get<1>(tVcV(_0{}, _0{}, k)) < get<1>(shape_V); }

        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;
        auto prefix_lengths = [&] {
            if constexpr (GroupPrefix) {
                static_assert(!Is_FP8);
                auto const* prefix_selected = reinterpret_cast<int const*>(params.ptr_rotary_cos);
                Tensor coords = tiled_mma_qk.get_thread_slice(qk_thread_idx).partition_C(
                    cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
                Tensor rows = make_tensor(coords.data(), flash::convert_layout_acc_rowcol(coords.layout()))(_, _0{});
                auto lengths = make_tensor<int>(make_shape(size(rows)));
                bool const use_union_bitmask = union_mask_base != nullptr;
                #pragma unroll
                for (int i = 0; i < size(rows); ++i) {
                    int const row = params.qhead_per_khead_divmod.divide(get<0>(rows(i)));
                    if (use_union_bitmask) {
                        lengths(i) = row < seqlen_q ? row : -1;
                    } else {
                        lengths(i) = row < seqlen_q ? __ldg(prefix_selected + seqlen_info.offset_q + row) : seqlen_k;
                    }
                }
                return lengths;
            } else { return cute::tuple<>{}; }
        }();
        uint32_t gp_meta = (GroupPrefix && !Is_FP8 && union_mask_base != nullptr)
            ? __ppu_read_firstlane(__ldg(union_mask_base + int(get<0>(params.stride_K_new)) - 1))
            : 0u;
        bool const need_check_inf = (GroupPrefix && !Is_FP8 && union_mask_base != nullptr)
            && ((gp_meta & 0x80000000u) != 0u);
        bool const first_needs_umask = need_check_inf;
        int priv_a = 0, priv_b = 0, n48_pairs = 0;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        static constexpr bool QsaTileIndexPipeline = Is_QSA && !Is_FP8 && PagedKV
            && QsaConfig::DirectIndex && !PagedKVAiu && kStages == 1
            && (!QsaTsmQ || QsaTsmKV || QsaConfig::RowBytes != 256);
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
        static constexpr bool InterleavePV = Group4PairedQK && Group4PairedV && kBlockM == 128
            && kNWarps == 8 && kBlockN == 32 && kStages == 1 && QsaTileIndexPipeline
            && !Group4Gqa12 && !Group4EarlyIndex && !Q_in_regs && !Is_causal && !Is_local
            && !Is_FP8 && QsaConfig::AdaptiveVWait && ArchTag::kMinComputeCapability >= 89;
#else
        static constexpr bool InterleavePV = false;
#endif
        if constexpr (InterleavePV) {
            if (gp_meta & 0x40000000u) {
                // Bits 24..29 count triples of N32 tiles. Only skip them
                // in the regular loop if this specialization consumes N48.
                uint32_t const packed_meta = gp_meta;
                priv_a = (gp_meta >> 8) & 255u;
                priv_b = (gp_meta >> 16) & 255u;
                gp_meta &= 255u;
                if (n_block_min == 0 && int(gp_meta) < n_block_max &&
                        params.qhead_per_khead_divmod.divisor == 16 && get<2>(params.stride_K_new) == 8) {
                    n48_pairs = (packed_meta >> 24) & 63u;
                    n_block_min = priv_a + priv_b + 3 * n48_pairs;
                } else { priv_a = priv_b = 0; }
            }
        }
#ifdef FLASHATTENTION_QSA_FAST_TU
        else if constexpr (GroupPrefix && ArchTag::kMinComputeCapability == 80 && !Is_FP8) {
            if ((gp_meta & 0x40000000u) != 0u) {
                int const pa = (gp_meta >> 8) & 255u;
                int const pb = (gp_meta >> 16) & 255u;
                gp_meta &= 255u;
                if (n_block_min == 0 && int(gp_meta) < n_block_max && pa + pb <= int(gp_meta)
                        && params.qhead_per_khead_divmod.divisor == 16 && get<2>(params.stride_K_new) == 4) {
                    n_block_min = pa + pb;
                }
            }
        }
#endif
#endif
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
        int const n_block_min_group_mask = [&] {
            if constexpr (GroupPrefix) {
                if (union_mask_base != nullptr) { return n_block_min; }
                auto const* prefix_selected = reinterpret_cast<int const*>(params.ptr_rotary_cos);
                int min_len = seqlen_k;
                #pragma unroll 1
                for (int r = 0; r < seqlen_q; ++r) {
                    min_len = min(min_len, __ldg(prefix_selected + seqlen_info.offset_q + r));
                }
                return max(n_block_min, min_len / kBlockN);
            } else { return n_block_min; }
        }();
#endif
        static constexpr bool MaskedD256 = DecoupledD256Tuning && QsaConfig::Bitmask
            && QsaConfig::SingleTile && PackGQA && Is_causal && !Is_local && !Is_QSA && !PagedKV && !Split;
        static constexpr bool Fp8MaskedM64 = Fp8UnionQsa && QsaConfig::Bitmask
            && kBlockM == 64 && kBlockN == 64 && kStages == 2 && kNWarps == 4 && Share_QV_Smem;
#ifdef FLASHATTENTION_QSA_FAST_TU
        static constexpr bool Sm80Masked = ArchTag::kMinComputeCapability == 80 && QsaConfig::Bitmask
            && !Is_FP8 && !Is_QSA && !PagedKV && (kBlockN == 32 || kBlockN == 64);
#endif
        bool const all_dense_tile = DenseM64Paired && QsaConfig::Bitmask && n_block_max <= 64;
        int sreg_bm_offset = -1;
        int sreg_bm_offset1 = -1;
        int sreg_bm_split = 16;
        int bm_off0 = -1;
        int bm_off1 = -1;
        int bm_source0 = 0, bm_source1 = 0;
        bool warp_any_bm = false;
        bool scalar_bm = false;
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        uint16_t const* sreg_bm_ptr0 = nullptr;
        uint16_t const* sreg_bm_ptr1 = nullptr;
        uint32_t sreg_bm_or0 = 0xFFFFu;
        uint32_t sreg_bm_or1 = 0xFFFFu;
#endif
#endif
        if constexpr (QsaConfig::Bitmask) {
            auto const* rows = reinterpret_cast<int32_t const*>(params.ptr_rotary_cos);
#ifdef FLASHATTENTION_QSA_FAST_TU
            if constexpr (Fp8MaskedM64 || Sm80Masked) {
#else
            if constexpr (Fp8MaskedM64) {
#endif
                if (params.ptr_K_new != nullptr) {
                    int const gqa = params.qhead_per_khead_divmod.divisor;
                    // GQA12 warp starts are aligned to four packed rows, so 16 heads span at most two tokens.
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                    if constexpr (Sm80Masked) {
                        scalar_bm = __ppu_read_firstlane((gqa & 7) == 0 || gqa == 12);
                    } else
#endif
                    {
                        scalar_bm = (gqa & 7) == 0 || gqa == 12;
                    }
#else
                    scalar_bm = (gqa & 7) == 0 || gqa == 12;
#endif
                    if (scalar_bm) {
                        int const m_base = m_block * kBlockM + (thread_idx >> 5) * 16;
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                        int const r0 = gqa == 16 ? (m_base >> 4) : (gqa == 8 ? (m_base >> 3) : params.qhead_per_khead_divmod.divide(m_base));
#else
                        int const r0 = gqa == 16 ? m_base >> 4 : params.qhead_per_khead_divmod.divide(m_base);
#endif
#else
                        int const r0 = gqa == 16 ? m_base >> 4 : params.qhead_per_khead_divmod.divide(m_base);
#endif
                        int const r1 = r0 + 1;
                        int const split = r1 * gqa - m_base;
                        sreg_bm_offset = __ppu_read_firstlane(r0 < seqlen_q
                            ? __ldg(rows + seqlen_info.offset_q + r0) : -1);
                        sreg_bm_offset1 = __ppu_read_firstlane((split < 16 && r1 < seqlen_q)
                            ? __ldg(rows + seqlen_info.offset_q + r1) : -1);
                        sreg_bm_split = __ppu_read_firstlane(split);
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                        if constexpr (Sm80Masked) {
                            warp_any_bm = __ppu_read_firstlane(sreg_bm_offset >= 0 || sreg_bm_offset1 >= 0);
                            if (warp_any_bm) {
                                auto const* mbase = reinterpret_cast<uint16_t const*>(params.ptr_K_new);
                                int const safe0 = sreg_bm_offset >= 0 ? sreg_bm_offset : sreg_bm_offset1;
                                int const safe1 = sreg_bm_offset1 >= 0 ? sreg_bm_offset1 : sreg_bm_offset;
                                sreg_bm_ptr0 = mbase + safe0;
                                sreg_bm_ptr1 = mbase + safe1;
                                sreg_bm_or0 = sreg_bm_offset >= 0 ? 0u : 0xFFFFu;
                                sreg_bm_or1 = sreg_bm_offset1 >= 0 ? 0u : 0xFFFFu;
                            }
                        } else
#endif
                        {
                            warp_any_bm = sreg_bm_offset >= 0 || sreg_bm_offset1 >= 0;
                        }
#else
                        warp_any_bm = sreg_bm_offset >= 0 || sreg_bm_offset1 >= 0;
#endif
                    } else {
                        int const warp_base = m_block * kBlockM + (thread_idx >> 5) * 16;
                        int const m0 = warp_base + ((thread_idx & 31) >> 2);
                        auto const& div = params.qhead_per_khead_divmod;
                        int const first = div.divide(warp_base);
                        int const last = min(seqlen_q - 1, div.divide(warp_base + 15));
                        int const owner_row = first + (thread_idx & 31);
                        bm_off0 = owner_row <= last ? __ldg(rows + seqlen_info.offset_q + owner_row) : -1;
                        bm_source0 = div.divide(m0) - first;
                        bm_source1 = div.divide(m0 + 8) - first;
                        warp_any_bm = __any_sync(0xffffffffu, bm_off0 >= 0);
                    }
                }
            } else if constexpr (kBlockN == 32) {
                if (!all_dense_tile) {
                    int const gqa = params.qhead_per_khead_divmod.divisor;
                    if (gqa == 16) {
                        int const row = m_block * (kBlockM / 16) + (thread_idx >> 5);
                        sreg_bm_offset = __ppu_read_firstlane(row < seqlen_q
                            ? __ldg(rows + seqlen_info.offset_q + row) : -1);
                    } else {
                        int const m_base = m_block * kBlockM + (thread_idx >> 5) * 16;
                        int const r0 = params.qhead_per_khead_divmod.divide(m_base);
                        int const r1 = r0 + 1;
                        sreg_bm_offset = __ppu_read_firstlane(r0 < seqlen_q
                            ? __ldg(rows + seqlen_info.offset_q + r0) : -1);
                        sreg_bm_offset1 = __ppu_read_firstlane(r1 < seqlen_q
                            ? __ldg(rows + seqlen_info.offset_q + r1) : -1);
                        sreg_bm_split = __ppu_read_firstlane(r1 * gqa - m_base);
                    }
                }
            } else if (params.qhead_per_khead_divmod.divisor == 16) {
                int const row = m_block * (kBlockM / 16) + (thread_idx >> 5);
                sreg_bm_offset = row < seqlen_q ? __ppu_read_firstlane(__ldg(rows + seqlen_info.offset_q + row)) : -1;
            } else if constexpr (kBlockN == 64) {
                Tensor cS = cute::make_identity_tensor(select<0, 1>(TileShape_MNK{}));
                Tensor tScS = thr_mma_qk.partition_C(cS);
                Tensor coords = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol<false>(tScS.layout()));
                static_assert(kBlockN == 64 && size<0>(coords) == 2);
                int const r0 = params.qhead_per_khead_divmod.divide(m_block * kBlockM + get<0>(coords(_0{}, _0{})));
                int const r1 = params.qhead_per_khead_divmod.divide(m_block * kBlockM + get<0>(coords(_1{}, _0{})));
                bm_off0 = r0 < seqlen_q ? __ldg(rows + seqlen_info.offset_q + r0) : -1;
                bm_off1 = r1 < seqlen_q ? __ldg(rows + seqlen_info.offset_q + r1) : -1;
                warp_any_bm = __any_sync(0xffffffffu, bm_off0 >= 0 || bm_off1 >= 0);
            }
        }
        int bm_causal_stop = 0;
        if constexpr (DenseM64Paired && QsaConfig::Bitmask) {
            static_assert(kNWarps == 4 && !Share_QV_Smem && kStages == 1);
            bm_causal_stop = BlockMN_t::get_n_block_min_causal_local_mask(
                seqlen_info, m_block, n_block_min, params.window_size_right,
                params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        }
        int n_block = n_block_max - 1;

        // Prologue: load Q, K, V
        // If persistent, we don't need to wait for the previous work_idx to finish
        // since we assume that all MMA threads sync in the epilogue before writing to smem_o.
        // So any thread gets there, all threads must have finished the previous MMA and at least started
        // writing to smem_o.
        // If persistent, need to sync to make sure all threads have finished with smem_o before writing to smem_v
        if constexpr (Share_QV_Smem) { __syncthreads(); }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
        if constexpr (DecoupledD256Tuning) {
            auto* smem_q = cute::raw_pointer_cast(sQ.data());
            auto load_q = [&](auto copy_row_group) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    copy_row_group(2 * warp_idx + half);
                }
            };
            if constexpr (!PackGQA) {
                load_q([&](int row_group) {
                    int const row = m_block * kBlockM + row_group * D256PairedQLayout::CubeRows;
                    D256PairedQLayout::copy_row_group(smem_q, cute::raw_pointer_cast(mQ.data()),
                        gmem_tiled_copy_Q.desc_, row_group, row);
                });
            } else {
                int const ratio = params.qhead_per_khead_divmod.divisor;
                constexpr int QRowsPerCopy = D256PairedQLayout::CubeRows;
                // Eight packed rows share one token when the head ratio is a multiple of eight.
                if (ratio % QRowsPerCopy == 0) {
                    cute::AiuDesc q_desc;
                    q_desc.init(nullptr, QRowsPerCopy, kHeadDim, get<0, 0>(params.stride_Q_packed));
                    load_q([&](int row_group) {
                        int head;
                        int const token = params.qhead_per_khead_divmod.divmod(
                            head, m_block * kBlockM + row_group * QRowsPerCopy);
                        bool const valid_token = token < seqlen_q;
                        auto const* src = valid_token ? &mQ(make_coord(head, token), _0{})
                            : cute::raw_pointer_cast(mQ.data());
                        // The first out-of-bounds row makes AIU zero-fill this entire group.
                        D256PairedQLayout::copy_row_group(smem_q, src, q_desc, row_group,
                            valid_token ? 0 : QRowsPerCopy);
                    });
                } else {
                    using PackGQAt = flash::PackGQAManager<kBlockM, kHeadDim, NumMmaThreads, Element, Is_QSA && !GroupPrefix, QsaConfig>;
                    PackGQAt::load_Q(mQ, sQ, params.qhead_per_khead_divmod, thread_idx, seqlen_q, m_block);
                }
            }
        } else
#endif
        if constexpr (!PackGQA) {
            Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);
            Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
            Tensor cQ = cute::make_identity_tensor(select<0, 2>(TileShape_MNK{}));
            Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);
            Tensor t0QcQ = gmem_thr0_copy_Q.partition_S(cQ);
            Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
#if defined(USE_PPU) && USE_AIU
            flash::copy</*Is_even_MN=*/true>(
                gmem_tiled_copy_Q, tQgQ, tQsQ, t0QcQ, tQpQ
            );
            // if (cute::thread0()) { print("Using AIU Load Q...\n"); }
#else
            #pragma unroll
            for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < get<1>(params.shape_Q); }
            // Instead of passing in tQcQ, we pass in t0QcQ and subtract the offset from the limit
            // (seqlen_q - m_block * kBlockM). This is because the entries of t0QcQ are known at compile time.
            // We don't need to clear the sQ smem tiles since we'll only write out the valid outputs
            flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/true>(
                gmem_tiled_copy_Q, tQgQ, tQsQ, t0QcQ, tQpQ, seqlen_info.seqlen_q - m_block * kBlockM - get<0>(tQcQ(_0{}, _0{}, _0{}))
            );
#endif
        } else {
            using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumMmaThreads, Element, Is_QSA && !GroupPrefix
            , QsaConfig
            >;
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (DenseM64Paired) {
                if (params.qhead_per_khead_divmod.divisor % 8 == 0) {
                    cute::AiuDesc q_desc;
                    q_desc.init(nullptr, 8, kHeadDim, get<0, 0>(params.stride_Q_packed));
                    using AiuQ = cute::PPU0015_AIU_LOAD<cute::Int<8 * 64 * 16>, Element, false, 8, 64>;
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        int const row_group = 2 * warp_idx + half;
                        int head;
                        int const token = params.qhead_per_khead_divmod.divmod(head, m_block * kBlockM + row_group * 8);
                        bool const valid_token = token < seqlen_q;
                        auto const* src = valid_token ? &mQ(make_coord(head, token), _0{}) : cute::raw_pointer_cast(mQ.data());
                        cute::for_each(cute::make_int_sequence<4>{}, [&](auto d64) {
                            constexpr int band = decltype(d64)::value;
                            auto* dst = cute::raw_pointer_cast(sQ.data()) + row_group * 1024 + (band >> 1) * (kBlockM * 128) + (band & 1) * 512;
                            AiuQ::copy(dst, src, q_desc, band * 64, valid_token ? 0 : 8);
                        });
                    }
                } else {
                    PackGQAt::load_Q(mQ, sQ, params.qhead_per_khead_divmod, thread_idx, seqlen_q, m_block);
                }
            } else
#endif
            {
                PackGQAt::template load_Q<Sm80PackGqaTsmQ>(mQ, sQ, params.qhead_per_khead_divmod, thread_idx, seqlen_q, m_block);
            }
        }
        cute::cp_async_fence();
        struct EmptyActiveState {};
        struct Fp8MaskedActiveState {
            uint64_t rem_lo, rem_hi;
            int next_blk, k_next_blk;
            int dense_next;
        };
        std::conditional_t<Fp8MaskedM64, Fp8MaskedActiveState, EmptyActiveState> active_state{};
        auto pop_next_active = [&]() -> int {
            if constexpr (Fp8MaskedM64) {
                if (params.ptr_K_new == nullptr) {
                    return active_state.dense_next >= n_block_min ? active_state.dense_next-- : -1;
                }
                int res = -1;
                if (active_state.rem_hi) {
                    int const p = 127 - __clzll(active_state.rem_hi);
                    active_state.rem_hi &= ~(1ULL << (p - 64));
                    res = p;
                } else if (active_state.rem_lo) {
                    int const p = 63 - __clzll(active_state.rem_lo);
                    active_state.rem_lo &= ~(1ULL << p);
                    res = p;
                }
                return __ppu_read_firstlane(res);
            } else {
                return -1;
            }
        };
        if constexpr (Fp8MaskedM64) {
            if (params.ptr_K_new != nullptr) {
                // Overlap CTA-wide 128-bit active N64 tile scan with Q cp.async load.
                auto const* rows = reinterpret_cast<int32_t const*>(params.ptr_rotary_cos);
                auto const* masks = reinterpret_cast<uint16_t const*>(params.ptr_K_new);
                int const r_start = params.qhead_per_khead_divmod.divide(m_block * kBlockM);
                int const r_end = min(seqlen_q, params.qhead_per_khead_divmod.divide(m_block * kBlockM + kBlockM - 1) + 1);
                int const n_rows_cta = max(0, r_end - r_start);
                int* smem_scratch = reinterpret_cast<int*>(shared_storage.tensors.mainloop.smem_k.data());
                if (thread_idx < n_rows_cta) {
                    smem_scratch[thread_idx] = __ldg(rows + seqlen_info.offset_q + r_start + thread_idx);
                }
                __ppu_barrier_sync(0, 128, 1u);
                bool blk_active = false;
                if (thread_idx >= n_block_min && thread_idx < n_block_max) {
                    #pragma unroll 1
                    for (int ri = 0; ri < n_rows_cta; ++ri) {
                        int const off = smem_scratch[ri];
                        if (off < 0) { blk_active = true; break; }
                        if (__ldg(masks + off + thread_idx) != 0u) { blk_active = true; break; }
                    }
                }
                uint32_t const w_mask = __ballot_sync(0xffffffffu, blk_active);
                if ((thread_idx & 31) == 0) { smem_scratch[64 + (thread_idx >> 5)] = int(w_mask); }
                __ppu_barrier_sync(0, 128, 1u);
                uint32_t const w0 = __ppu_read_firstlane(uint32_t(smem_scratch[64]));
                uint32_t const w1 = __ppu_read_firstlane(uint32_t(smem_scratch[65]));
                uint32_t const w2 = __ppu_read_firstlane(uint32_t(smem_scratch[66]));
                uint32_t const w3 = __ppu_read_firstlane(uint32_t(smem_scratch[67]));
                active_state.rem_lo = (uint64_t(w1) << 32) | uint64_t(w0);
                active_state.rem_hi = (uint64_t(w3) << 32) | uint64_t(w2);
                __ppu_barrier_sync(0, 128, 1u);
            } else {
                active_state.dense_next = n_block_max - 1;
            }
            n_block = pop_next_active();
            if (n_block < n_block_min) {
                flash::cp_async_wait<0>();
                __syncthreads();
                return false;
            }
            active_state.next_blk = pop_next_active();
            active_state.k_next_blk = -1;
        }
        if constexpr (DenseM64Paired && QsaConfig::Bitmask) {
            if (!all_dense_tile && (thread_idx & 31) == 0) {
                auto scan_bm_stop = [&](int off) -> int {
                    if (off < 0) { return bm_causal_stop; }
                    auto const* masks = reinterpret_cast<uint16_t const*>(params.ptr_K_new) + off;
                    uint32_t any = 0u;
                    #pragma unroll 1
                    for (int c = n_block_max - 1; c >= bm_causal_stop; --c) {
                        any |= (uint32_t(__ldg(masks + (c >> 1))) >> ((c & 1) * 8)) & 0xFFu;
                    }
                    if (any == 0u) {
                        int s = bm_causal_stop - 1;
                        #pragma unroll 1
                        for (; s >= n_block_min; --s) {
                            if (((uint32_t(__ldg(masks + (s >> 1))) >> ((s & 1) * 8)) & 0xFFu) != 0u) { break; }
                        }
                        return max(n_block_min, s);
                    }
                    return bm_causal_stop;
                };
                int const warp_stop = min(scan_bm_stop(sreg_bm_offset), scan_bm_stop(sreg_bm_offset1));
                reinterpret_cast<int*>(cute::raw_pointer_cast(sV.data()) + 64)[thread_idx >> 5] = warp_stop;
            }
        }

        // With AIU16, all KV copies, including the masked V tail, are partitioned among the producer warps.
        static constexpr int PagedKVThreads = DecoupledAiu16 ? 128 : NumMmaThreads;
        int const paged_kv_thread_idx = DecoupledAiu16 ? thread_idx % PagedKVThreads : thread_idx;
#if defined(USE_PPU) && USE_AIU
        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), PagedKVThreads, Element, true /*KV_Same_Iter*/, 1 /*LoadsPerRow_LB*/, PagedKVAiu, kBlockNPagedPerAiuLoad, Is_QSA
            , QsaConfig
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            , ReuseTokens
#endif
#ifndef FA3_HLLM_BUILD
            , /*UniformAiuPageIds=*/DecoupledAiu16 && kHeadDim == 192 && kHeadDimV == 128
#else
            , false /*UniformAiuPageIds*/
#endif
            , UseInterleavedKVLayout && PagedKV
            >;
#else
        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true /*KV_Same_Iter*/, 1 /*LoadsPerRow_LB*/, Is_QSA
            , QsaConfig
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            , ReuseTokens
#endif
            >;
#endif
#if defined(USE_PPU)
        auto make_paged_kv_manager = [&](auto const& stride_v) {
            if constexpr (GroupPrefix) {
                bool const use_sorted_micro_pt = bidb_kv_raw < 0 && params.ptr_V_new != nullptr;
                auto const* pt_ptr = use_sorted_micro_pt
                    ? reinterpret_cast<decltype(params.ptr_pagetable)>(params.ptr_V_new)
                    : params.ptr_pagetable;
                auto const pt_stride = use_sorted_micro_pt
                    ? make_stride(int64_t(get<0>(params.stride_V_new)), _1{})
                    : params.stride_pagetable;
                int const pt_row = use_sorted_micro_pt ? ((-1 - bidb_kv_raw) >> 1) : bidb_kv;
                return PagedKVManager_t(
                    pt_ptr, params.shape_pagetable, pt_stride,
                    params.ptr_K, params.shape_K, params.stride_K,
                    ptr_V, params.headdim_v, stride_v,
                    params.page_size_divmod, params.page_size_divmod,
                    bidb_kv, bidh_kv, paged_kv_thread_idx, Is_QSA ? std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) : seqlen_info.seqlen_k, seqlen_info.leftpad_k,
                    0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/,
                    pt_row, 0
                );
            } else {
                return PagedKVManager_t(
                    params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
                    params.ptr_K, params.shape_K, params.stride_K,
                    ptr_V, params.headdim_v, stride_v,
                    params.page_size_divmod, params.page_size_divmod,
                    bidb_kv, bidh_kv, paged_kv_thread_idx, Is_QSA ? std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) : seqlen_info.seqlen_k, seqlen_info.leftpad_k,
                    0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/,
                    seqlen_info.offset_q, m_block
                );
            }
        };
#if !defined(FLASHATTENTION_DISABLE_FP8)
        PagedKVManager_t paged_kv_manager = [&]() -> auto {
            if constexpr (PagedKV) { return make_paged_kv_manager(params.stride_V); }
            else { return make_paged_kv_manager(params.stride_K); } // not used, only for passing build check
        }();
#else
        PagedKVManager_t paged_kv_manager = make_paged_kv_manager(params.stride_V);
#endif
#else
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod,
            params.page_size_divmod /*blockN_per_page_size_divmod, not used since we don't use TMA*/,
            bidb_kv, bidh_kv, paged_kv_thread_idx, Is_QSA ? std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) : seqlen_info.seqlen_k, seqlen_info.leftpad_k,
            0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/,
            GroupPrefix ? bidb_kv : seqlen_info.offset_q, GroupPrefix ? 0 : m_block
        );
#endif

#if defined(USE_PPU) && USE_AIU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && FLASHATTENTION_ENABLE_DECOUPLED
        auto kv_aiu_descs = [&] {
            if constexpr (DenseM64Paired) {
                cute::AiuDesc kd, vd;
                kd.init(nullptr, seqlen_info.seqlen_k, get<1>(params.shape_K), get<0>(params.stride_K));
                vd.init(nullptr, seqlen_info.seqlen_k, get<1>(shape_V), get<0>(params.stride_V));
                return cute::make_tuple(kd, vd);
            } else {
                return cute::tuple<>{};
            }
        }();
#else
        auto load_paired_kv = [&](auto const& copy, auto const& gTile, auto const& tSrc,
                                  auto tDst, auto const& coords, int n_block, auto mask_tail) {
            if constexpr (decltype(mask_tail)::value) {
                int const valid_rows = seqlen_k - n_block * kBlockN;
                if (valid_rows < kBlockN) {
                    // Duplicate the last valid row: masked PV lanes must not multiply zero by stale V data.
                    using Vec = cute::uint128_t;
                    #pragma unroll
                    for (int m = 0; m < size<1>(tDst); ++m) {
                        int const row = std::min(int(get<0>(coords(_0{}, m, _0{}))), valid_rows - 1);
                        #pragma unroll
                        for (int k = 0; k < size<2>(tDst); ++k) {
                            int const col = get<1>(coords(_0{}, _0{}, k));
                            PPU_CP_ASYNC_CACHEALWAYS<Vec>::copy(
                                *reinterpret_cast<Vec const*>(&gTile(row, col)),
                                *reinterpret_cast<Vec*>(&tDst(_0{}, m, k)));
                        }
                    }
                    return;
                }
            }
            cute::copy(copy, tSrc, tDst);
        };
#endif
#endif
        auto load_K = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
            static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
#if defined(USE_PPU) && USE_AIU
            if constexpr (DenseM64Paired) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && FLASHATTENTION_ENABLE_DECOUPLED
                using Aiu = cute::PPU0015_AIU_LOAD<cute::Int<16 * 64 * 16>, Element, false, 16, 64>;
                Element const* k_aiu_base = cute::raw_pointer_cast(mK.data());
                auto* smem_base = cute::raw_pointer_cast(sK.data());
                int const band = warp_idx;
                int const band_off = (band & ~1) * 2048 + (band & 1) * 1024;
                #pragma unroll
                for (int stripe = 0; stripe < 2; ++stripe) {
                    Aiu::copy(smem_base + band_off + stripe * 2048, k_aiu_base, cute::get<0>(kv_aiu_descs), band * 64, n_block * 32 + stripe * 16);
                }
#else
                load_paired_kv(gmem_tiled_copy_K, gK(_, _, n_block), tKgK(_, _, _, n_block),
                               tKsK(_, _, _, smem_pipe_write), tKcK, n_block, need_seqlenk_masking_type);
#endif
            } else
#endif
            if constexpr (!PagedKV) {
                // Do we need bound check to make sure the row doesn't go above kBlockN
                static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
                Tensor tKsK_cur = tKsK(_, _, _, smem_pipe_write);
#if defined(USE_PPU) && USE_AIU
#if FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (UseInterleavedKVLayout) {
                    PPU0015_D256_PairedKVLoad<Element, false>::copy_stage(
                        cute::raw_pointer_cast(sK.data()), mK.data().get(), gmem_tiled_copy_K.desc_,
                        n_block, smem_pipe_write, warp_idx);
                } else
#endif
                {
                    flash::copy</*Is_even_MN=*/true>(
                        gmem_tiled_copy_K, tKgK(_, _, _, n_block), tKsK_cur, t0KcK, tKpK);
                }
#else
                // Instead of passing in tKcK, we pass in t0KcK and subtract the offset from the limit
                // (seqlen_k - n_block * kBlockN). This is because the entries of t0KcK are known at compile time.
                int const seqlenk_row_limit = -int(get<0>(tKcK(_0{}, _0{}, _0{}))) + (EvenN
                    ? seqlen_info.seqlen_k - n_block * kBlockN
                    : (!Seqlenk_mask ? kBlockN : std::min(seqlen_info.seqlen_k - n_block * kBlockN, kBlockN)));
                // We don't need to clear the sK smem tiles since we'll mask out the scores anyway.
                flash::copy</*Is_even_MN=*/!Seqlenk_mask && EvenN, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/true>(
                    gmem_tiled_copy_K, tKgK(_, _, _, n_block), tKsK_cur, t0KcK, tKpK, seqlenk_row_limit);
#endif
            } else {
                paged_kv_manager.template load_page_table<Seqlenk_mask>(n_block);
                paged_kv_manager.template load_K<Seqlenk_mask>(n_block, sK(_, _, smem_pipe_write));
#if defined(USE_PPU) && USE_AIU
                if constexpr (PagedKVAiu && kBlockM == 16) {   // only memory-bound cases care about memory loading costs.
                    paged_kv_manager.prefetch_page_table(n_block + 32);   // only long-distance prefetch works, 32 is an empirical number.
                }
#endif
            }
        };

        auto load_V = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
            static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
#if defined(USE_PPU) && USE_AIU
            if constexpr (DenseM64Paired) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && FLASHATTENTION_ENABLE_DECOUPLED
                using Aiu = cute::PPU0015_AIU_LOAD<cute::Int<16 * 64 * 16>, Element, false, 16, 64>;
                Element const* v_aiu_base = cute::raw_pointer_cast(gV.data());
                auto* smem_base = cute::raw_pointer_cast(sV.data());
                int const band = warp_idx;
                int const band_off = (band & ~1) * 2048 + (band & 1) * 1024;
                #pragma unroll
                for (int stripe = 0; stripe < 2; ++stripe) {
                    Aiu::copy(smem_base + band_off + stripe * 2048, v_aiu_base, cute::get<1>(kv_aiu_descs), band * 64, n_block * 32 + stripe * 16);
                }
#else
                load_paired_kv(gmem_tiled_copy_V, gV(_, _, n_block), tVgV(_, _, _, n_block),
                               tVsV(_, _, _, smem_pipe_write), tVcV, n_block, need_seqlenk_masking_type);
#endif
            } else
#endif
            if constexpr (!PagedKV) {
                // Do we need bound check to make sure the row doesn't go above kBlockN
                static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
                Tensor tVsV_cur = tVsV(_, _, _, smem_pipe_write);
                // We don't call flash::copy since it doesn't support bound checking
                // to not overshot kBlockN when writing to smem.
                Tensor tVgV_cur = tVgV(_, _, _, n_block);
#if defined(USE_PPU) && USE_AIU
#if FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (UseInterleavedKVLayout) {
                    PPU0015_D256_PairedKVLoad<Element, true>::copy_stage(
                        cute::raw_pointer_cast(sV.data()), gV.data().ptr_.get(), gmem_tiled_copy_V.desc_,
                        n_block, smem_pipe_write, warp_idx);
                } else
#endif
                {
                    flash::copy</*Is_even_MN=*/true>(
                        gmem_tiled_copy_V, tVgV_cur, tVsV_cur, t0VcV, tVpV);
                }
#else
                int const seqlenk_row_limit = seqlen_info.seqlen_k - n_block * kBlockN - get<0>(tVcV(_0{}, _0{}, _0{}));
                #pragma unroll
                for (int m = 0; m < size<1>(tVsV); ++m) {
                    // If kBlockN doesn't evenly divide the tiled copy, only the last `m` needs to be checked
                    if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tVcV(_0{}, m, _0{})) < kBlockN) {
                        bool const predicate_n = !Seqlenk_mask || get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
                        #pragma unroll
                        for (int k = 0; k < size<2>(tVsV); ++k) {
                            cute::copy(gmem_tiled_copy_V.with(tVpV(k) && predicate_n), tVgV_cur(_, m, k), tVsV_cur(_, m, k));
                        }
                    }
                }
#endif
            } else {
                paged_kv_manager.template load_V<Seqlenk_mask, Seqlenk_mask && UseDecoupled && PagedKVAiu>(
                    n_block, sV(_, _, smem_pipe_write));
            }
        };

        using TensorT = typename Softmax::TensorT;
        using LayoutT = typename TensorT::layout_type;
        auto softmax_finalize_dispatch = [&](float const v_descale) -> auto {
#ifdef FLASHATTENTION_QSA_FAST_TU
            if constexpr (!Fp8UnionQsa && !(GroupPrefix && ArchTag::kMinComputeCapability == 80)) {
#else
            if constexpr (!Fp8UnionQsa) {
#endif
                if (params.ptr_S_aux && (!Split || (split_idx & 0x0000FFFF) == 0)) {
                    TensorT tSrS_aux;
                    static_assert(is_static<decltype(layout(tSrS_aux))>::value);
                    static_assert(size(tSrS_aux) == size(LayoutT{}));
                    if constexpr(!PackGQA) {
                        #pragma unroll
                        for(int mi = 0; mi < size(tSrS_aux); ++mi) {
                            tSrS_aux(mi) = static_cast<float>(gS_aux(bidh));
                        }
                    } else {
                        Tensor cS = cute::make_identity_tensor(select<0, 1>(TileShape_MNK{}));
                        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
                        Tensor tScS = thread_mma.partition_C(cS);
                        Tensor tScS_rowcol = make_tensor(tScS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/false>(tScS.layout()));
                        static_assert(size<0>(tScS_rowcol) == size(tSrS_aux));
                        int const qhead_per_khead = params.qhead_per_khead_divmod.divisor;
                        #pragma unroll
                        for(int mi = 0; mi < size(tSrS_aux); ++mi) {
                            int row = m_block * kBlockM + get<0>(tScS_rowcol(mi, _0{}));
                            int bidh_mi = (row % qhead_per_khead) + bidh_kv * qhead_per_khead;
                            tSrS_aux(mi) = static_cast<float>(gS_aux(bidh_mi));
                        }
                    }
                    return softmax.finalize_aux(tSrS_aux, v_descale);
                }
            }
            return softmax.finalize(v_descale);
        };

        auto sync_threads = [] {
            if constexpr (Is_QSA_FP8 && NumMmaThreads == 32) {
                __syncwarp();
#ifdef FLASHATTENTION_QSA_FAST_TU
            } else if constexpr (Is_QSA_FP8 || ((Sm80Masked || (GroupPrefix && ArchTag::kMinComputeCapability == 80) || (Fp8PvNsplit && Fp8UnionQsa)) && NumMmaThreads == 128)) {
#else
            } else if constexpr (Is_QSA_FP8 || (Fp8PvNsplit && Fp8UnionQsa && NumMmaThreads == 128)) {
#endif
#if defined(USE_PPU) && USE_AIU
                __ppu_barrier_sync(0, NumMmaThreads, 1u);
#else
                __syncthreads();
#endif
            } else {
                __syncthreads();
            }
        };

        auto preprocess_Q = [&] {
            if constexpr (!AppendKV) {
                // AIU16 consumers wait for Q without depending on a second commit from K.
                flash::cp_async_wait<DecoupledAiu16 ? 0 : (Share_QV_Smem ? 1 : kStages * 2 - 1)>();
            } else {
                if (get<1>(params.shape_rotary) > 0) {  // Apply rotary to Q
                    using Rotary_t = Rotary<kBlockM, kHeadDim, NumMmaThreads, Element, !(Is_causal || Is_local) /*FixedPosition*/>;
                    Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
                                    params.ptr_rotary_sin, params.stride_rotary_sin,
                                    params.is_rotary_interleaved, thread_idx, seqlen_q,
#ifndef FA3_HLLM_BUILD
                                    seqlen_info.seqlen_rotary);
#else
                                    seqlen_info.seqlen_rotary + seqlen_info.mrope_delta);
#endif
                    int const qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
                    if (params.is_rotary_interleaved) {
                        auto [tRrCos, tRrSin] = cute::conditional_return<!PackGQA>(
                            rotary.template load_cos_sin<true /*kInterleaved*/>(m_block),
                            rotary.template load_cos_sin_packgqa<true /*kInterleaved*/>(m_block, params.qhead_per_khead_divmod)
                        );
                        flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
                        __syncthreads();
                        rotary.apply_Q_interleaved(sQ, tRrCos, tRrSin, m_block, qhead_per_khead);
                    } else {
                        auto [tRrCosCont, tRrSinCont] = cute::conditional_return<!PackGQA>(
                            rotary.template load_cos_sin<false /*kInterleaved*/>(m_block),
                            rotary.template load_cos_sin_packgqa<false /*kInterleaved*/>(m_block, params.qhead_per_khead_divmod)
                        );
                        flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
                        __syncthreads();
                        rotary.apply_Q_contiguous(sQ, tRrCosCont, tRrSinCont, m_block, qhead_per_khead);
                    }
                } else {
                    flash::cp_async_wait<Share_QV_Smem ? 1 : kStages * 2 - 1>();
                }
            }

            if constexpr (Q_in_regs) {
                if constexpr (Is_QSA_FP8) { sync_threads(); } else { __syncthreads(); }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (DecoupledD256Tuning) {
                    auto const* smem_q = cute::raw_pointer_cast(sQ.data());
                    // Q0 stays in the first D128 pair until each QK step needs it.
                    cute::for_each(cute::make_int_sequence<15>{}, [&](auto i) {
                        constexpr int atom = 1 + decltype(i)::value;
                        auto q = tSrQ(_, _0{}, Int<atom>{});
                        if constexpr (QsaConfig::Bitmask && atom < flash::MaskedD256StreamedQ) { clear(q); }
                        else { D256PairedQLayout::load_fragment<atom>(smem_q, warp_idx, q); }
                    });
                } else
#endif
                {
                    Tensor tSrQ_copy_view = smem_thr_copy_Q.retile_D(tSrQ);
                    cute::copy(smem_tiled_copy_Q, tSsQ, tSrQ_copy_view);
                }
            }
        };

        // If Share_QV_Smem, we load Q, then load 1 stage of K, then (optionally) rotate Q and
        // read from smem_q to registers, then load V.
        // If !Share_QV, Smem, we load Q, load all stages of K & V, then (optionally) rotate Q.

        if constexpr (Share_QV_Smem) {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if (!DecoupledAiu16 || warp_idx < PagedKVThreads / 32)
#endif
            {
                load_K(n_block, 0, cute::true_type{} /*Seqlenk_mask*/);
                cute::cp_async_fence();
            }
            preprocess_Q();
            if constexpr (Is_QSA_FP8) { sync_threads(); } else { __syncthreads(); }  // Make sure all threads have read smem_q before loading V
        }

        // For persistent, make sure all threads have finished reading smem_o
        if constexpr (!Share_QV_Smem) {
            if constexpr (Is_QSA_FP8) { sync_threads(); } else { __syncthreads(); }
        }
        if constexpr (DenseM64Paired && QsaConfig::Bitmask) {
            if (!all_dense_tile) {
                int const* smem_stops = reinterpret_cast<int const*>(cute::raw_pointer_cast(sV.data()) + 64);
                bm_causal_stop = __ppu_read_firstlane(min(min(smem_stops[0], smem_stops[1]), min(smem_stops[2], smem_stops[3])));
            }
        }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
        int const c_ready_group = UseDecoupled ? __ppu_read_firstlane(thread_idx) / 128 : 0;
        auto publish_ready = [&](int const slot) {
            if constexpr (UseDecoupled) {
                // Epilogue keeps ID1; ready 2..10/free11..13/local14 for S3.
                __ppu_sched_bound();
                #pragma unroll
                for (int consumer = 1; consumer < 4; ++consumer) {
                    __ppu_barrier_arrive(2 + (consumer - 1) * kStages + slot, 256, 15u);
                }
            }
        };
        if constexpr (UseDecoupled) {
#ifdef FLASHATTENTION_ENABLE_QSA
            if constexpr (QsaConfig::SingleTile && Is_causal) {
                if (c_ready_group == 0) {
                    flash::cp_async_wait<0>();
                    __ppu_barrier_sync(14, 128, 15u);
                    load_V(n_block, 0, cute::true_type{} /*Seqlenk_mask*/);
                    cute::cp_async_fence();
                    publish_ready(0);
                }
            } else
#endif
            {
                // First PV skips fully invalid V groups, so WG0 alone stages V.
                if (c_ready_group == 0) {
                    load_V(n_block, 0, cute::true_type{} /*Seqlenk_mask*/);
                    cute::cp_async_fence();
                    flash::cp_async_wait<0>();
                    __ppu_barrier_sync(14, 128, 15u);
                    publish_ready(0);
                }
            }
        } else
#endif
        // Note, using the for_each() function here to ensure `stage` is of type Int<x>.
        if constexpr (Is_QSA_FP8 && Fp8PvNsplit) {
            // Paired K+V per stage: 1 cp_async_fence per stage so loop has no post-PV load_K_next branch.
            for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
                static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
                if (Is_first_stage || n_block - stage >= n_block_min) {
                    load_K(n_block - stage, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                    load_V(n_block - stage, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                }
                cute::cp_async_fence();
            });
        } else {
            for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
                static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
                static constexpr bool Is_last_stage = CUTE_STATIC_V(stage) == kStages - 1;
                int const stage_blk = [&] {
                    if constexpr (Fp8MaskedM64) { return Is_first_stage ? n_block : active_state.next_blk; }
                    else { return n_block - stage; }
                }();
                if constexpr (!Share_QV_Smem || !Is_first_stage) {
                    if (Is_first_stage || stage_blk >= n_block_min) {
                        load_K(stage_blk, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                    }
                    // We want the fence outside the if statement to have a fixed number of cp.async commits.
                    // so that we can wait with the correct number of outstanding commits.
                    cute::cp_async_fence();
                }
                if constexpr (!Is_last_stage) {
                    if (Is_first_stage || stage_blk >= n_block_min) {
                        load_V(stage_blk, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                    }
                    cute::cp_async_fence();
                }
            });
        }

        if constexpr (!Share_QV_Smem) { preprocess_Q(); }

        flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK, false, Is_QSA> mask(
            qk_thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0 /*sink_token_length*/,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod
        );

        float softcap_val = params.softcap_val;
        if constexpr (Has_softcap && Is_FP8) {
            float const q_descale = params.ptr_q_descale == nullptr ? 1.0f : params.ptr_q_descale[bidb * get<0>(params.stride_q_descale) + bidh_kv * get<1>(params.stride_q_descale)];
            float const k_descale = params.ptr_k_descale == nullptr ? 1.0f : params.ptr_k_descale[bidb * get<0>(params.stride_k_descale) + bidh_kv * get<1>(params.stride_k_descale)];
            softcap_val *= q_descale * k_descale;
        }
        // Softcapping needs to happen before masking since if we apply after masking, softcapping can turn
        // -inf to e.g. -50.0, which can affect the attention softmax.
        auto scoremod_premask_fn = [&](auto& tSrS) {
            if constexpr (Has_softcap) { flash::apply_softcap(tSrS, softcap_val); }
        };

        int smem_pipe_read = 0, smem_pipe_write = kStages - 1;

        auto load_K_next = [&] {
            int const k_next_blk = [&] {
                if constexpr (Fp8MaskedM64) {
                    return active_state.k_next_blk;
                } else {
                    return n_block - kStages;
                }
            }();
            if (k_next_blk >= n_block_min) {
                load_K(k_next_blk, kStages > 1 ? smem_pipe_write : 0, cute::false_type{} /*Seqlenk_mask*/);
            }
            cute::cp_async_fence();
        };

        // All eight warps consume common tiles. Reserve a distinct CTA
        // barrier for those tiles, leaving barriers 4 and 5 to each side.
        auto sync_group = [&] {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (InterleavePV) {
                __ppu_barrier_sync(6, 256, 1u);
            } else
#endif
#ifdef FLASHATTENTION_QSA_FAST_TU
            {
                if constexpr (GroupPrefix && ArchTag::kMinComputeCapability == 80 && NumMmaThreads == 128) {
                    __ppu_barrier_sync(0, 128, 1u);
                } else {
                    __syncthreads();
                }
            }
#else
            { __syncthreads(); }
#endif
        };
        auto sync = [&] {
            flash::cp_async_wait<kStages * 2 - 2>();
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (InterleavePV) { sync_group(); }
            else
#endif
            { sync_threads(); }
        };

        clear(tOrO);
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        bool defer_v_wait = false;
        if constexpr (QsaConfig::AdaptiveVWait) {
            int64_t const cache_tokens = int64_t(get<0>(params.shape_K)) * get<3>(params.shape_K);
            defer_v_wait = DenseM64Paired || GroupPrefix || cache_tokens >= int64_t(get<0>(params.shape_Q)) * 1024;
        }
#endif


#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        std::conditional_t<QsaTileIndexPipeline,
            typename PagedKVManager_t::TensorQsaTokens, cute::tuple<>> qsa_k_next_tokens;
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
        // The Q tile is invariant across all K/V tiles in this work item.
        auto cached_q = cute::make_tensor<Element>(cute::make_shape(cute::shape<0>(tSrQ),
            cute::Int<(kBlockM == 128 ? 5 : Group4Gqa12 ? 4 : (DenseM64Paired && !QsaConfig::Bitmask ? 12 : DenseM64Paired ? 10 : 4))>{}));
        auto pending_pv = [&] {
            if constexpr (InterleavePV) {
                Tensor tmpS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                auto fp = make_tensor(tmpS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tmpS.layout()));
                auto p = make_tensor_like<Element>(fp);
                auto v = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
                return cute::make_tuple(make_tensor_like(p(_, _0{}, _1{})),
                    cute::make_tensor<Element>(cute::make_shape(cute::shape<0>(v), Int<2>{})));
            } else { return cute::tuple<>{}; }
        }();
        auto drain_pv = [&](auto qk_step) {
            if constexpr (InterleavePV) {
                auto& p = cute::get<0>(pending_pv);
                auto& v = cute::get<1>(pending_pv);
                cute::for_each(cute::make_int_sequence<2>{}, [&](auto i) {
                    constexpr int n = 16 - 2 + decltype(i)::value;
                    if constexpr (decltype(qk_step)::value < 0 || decltype(qk_step)::value == decltype(i)::value) {
                        cute::gemm(tiled_mma, p, v(_, i), tOrO(_, _0{}, Int<n>{}));
                    }
                });
            }
        };
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
        // The exact rescale test uses (prev - mx) * s < -8.
        // If 0 < s <= 1/8, a gap of at most 64 cannot trigger it.
        // Compare inclusively at the rounded bound. False positives only
        // reach the original masked reduction. Larger scales use a zero gap.
        auto const rescale_margin = [&] {
            float const s=softmax.softmax_scale_log2;
            return (s>0.f && s<=0.125f) ? 64.f : s>0.f ? 0.f : -INFINITY;
        }();
        auto may_rescale=[&](float prev,float mx) {
            return !(mx<prev+rescale_margin);
        };
#endif
        uint32_t prefetched_bm_bits = 0xFFFFu;
        uint32_t prefetched_bm_bits1 = 0xFFFFu;
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        uint32_t sreg_bm0 = 0xFFFFu;
        uint32_t sreg_bm1 = 0xFFFFu;
#endif
#endif
#if defined(USE_PPU) && !defined(FLASHATTENTION_QSA_FAST_TU)
        // Keep fwd_step inlined in non-QSA TUs so QSA-only if-constexpr branches
        // do not push it past LLVM's inline threshold and cause SGPR/stack spills.
        auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type, auto apply_union_mask_type, auto const& gp_st) __attribute__((always_inline)) {
#else
        auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type, auto apply_union_mask_type, auto const& gp_st) {
#endif
            static constexpr bool ApplyUnionMask = decltype(apply_union_mask_type)::value;
            static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            static constexpr bool UseScheduledPv = DecoupledD256Tuning && !Is_first_iter;
#endif
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
            static constexpr bool Check_inf = decltype(check_inf_type)::value || (QsaConfig::Bitmask && !DenseM64Paired);
#else
            static constexpr bool Check_inf = decltype(check_inf_type)::value || GroupPrefix || (QsaConfig::Bitmask && !DenseM64Paired);
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            // The first iteration waits for Q before filling cached_q. Later iterations
            // reuse its leading fragment before the K-ready barrier.
            static constexpr bool PrefetchQ = Group4PairedQK && !Group4EarlyIndex && !Q_in_regs && !Is_first_iter;
            static constexpr bool OverlapSoftmaxPV = PrefetchQ && !Check_inf && !(DenseM64Paired && !QsaConfig::Bitmask);
#else
            static constexpr bool PrefetchQ = false;
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            // Only a published union has been range-checked by Prepare,
            // including the page IDs substituted for all padding tokens.
#ifdef FLASHATTENTION_QSA_FAST_TU
            constexpr bool ValidatedUnion = (ApplyUnionMask || std::is_same_v<std::decay_t<decltype(gp_st)>, VerifiedSharedTile>)
                && (Group4PairedQK || (GroupPrefix && ArchTag::kMinComputeCapability == 80)) && QsaTileIndexPipeline;
#else
            constexpr bool ValidatedUnion = (ApplyUnionMask || std::is_same_v<std::decay_t<decltype(gp_st)>, VerifiedSharedTile>) && Group4PairedQK && QsaTileIndexPipeline;
#endif
            auto load_K_next_prefetched = [&] {
                if (n_block - kStages >= n_block_min) {
                    if constexpr (QsaTileIndexPipeline) {
                        if constexpr (!QsaConfig::DirectIndex) {
                            paged_kv_manager.template load_page_table<false>(n_block - kStages);
                        }
                        paged_kv_manager.template load_K<false, true, ValidatedUnion>(
                            n_block - kStages, sK(_, _, _0{}), qsa_k_next_tokens);
                    } else {
                        load_K(n_block - kStages, kStages > 1 ? smem_pipe_write : 0, cute::false_type{} /*Seqlenk_mask*/);
                    }
                }
                cute::cp_async_fence();
            };
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
            constexpr bool LateQuad = (InterleavePV || (Group4PairedQK && kBlockM == 64 && !Group4Gqa12)) && FA4SkipRescaleO && !Is_first_iter && !Check_inf &&
                ApplyUnionMask && std::is_same_v<std::decay_t<decltype(gp_st)>, QuadMask>;
#endif
            constexpr bool LateBitmask = DenseM64Paired && QsaConfig::Bitmask && FA4SkipRescaleO && !Is_first_iter && !Check_inf;
#else
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
            constexpr bool LateQuad = false;
#endif
            constexpr bool LateBitmask = false;
#endif
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            if constexpr (!Is_QSA_FP8) { clear(tSrS); }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            // The QK tail and the early PV steps share this V ring.
            auto v_window = [&] {
                if constexpr (MaskedD256 && UseScheduledPv) {
                    auto v_fragment = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
                    return make_tensor<Element>(make_shape(shape<0>(v_fragment), Int<6>{}, _1{}));
                } else { return cute::tuple<>{}; }
            }();
            auto load_v_fragment = [&](auto ord) {
                if constexpr (MaskedD256 && UseScheduledPv) {
                    constexpr int j = decltype(ord)::value;
                    auto v_copy_view = smem_thr_copy_V.retile_D(v_window);
                    auto v_stage = tOsVt(_, _, _, smem_pipe_read);
                    cute::copy(smem_tiled_copy_V, v_stage(_, Int<j % 16>{}, Int<j / 16>{}),
                        v_copy_view(_, Int<j % 6>{}, _0{}));
                }
            };
            Tensor q0_prefetched = make_tensor_like(tSrQ(_, _0{}, _0{}));
            Tensor q1_prefetched = make_tensor_like(tSrQ(_, _0{}, _0{}));
            if constexpr (DecoupledD256Tuning) {
                // Q0 is independent of the next KV stage's readiness.
                asm volatile("" ::: "memory");
                D256PairedQLayout::load_fragment<0>(cute::raw_pointer_cast(sQ.data()), warp_idx, q0_prefetched);
                if constexpr (MaskedD256) {
                    D256PairedQLayout::load_fragment<1>(cute::raw_pointer_cast(sQ.data()), warp_idx, q1_prefetched);
                }
                __ppu_sched_bound();
            }
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (UseDecoupled) {
                if (c_ready_group == 0) {
                    if (n_block > n_block_min) {
                        int const local_step = n_block_max - 1 - n_block;
                        int const next_slot = (smem_pipe_read + 1) % kStages;
                        if (local_step + 1 >= kStages) {
                            __ppu_barrier_sync(11 + next_slot, 512, 15u);
                        }
                        load_K(n_block - 1, next_slot, cute::false_type{} /*Seqlenk_mask*/);
                        load_V(n_block - 1, next_slot, cute::false_type{} /*Seqlenk_mask*/);
                        cute::cp_async_fence();
                    }
                } else {
                    __ppu_barrier_sync(2 + (c_ready_group - 1) * kStages + smem_pipe_read, 256, 15u);
                }
            } else
#endif
            {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                // Seed the first lookahead. Subsequent steps reuse the indices fetched at PV.
                if constexpr (QsaTileIndexPipeline && Group4PairedQK) {
                    if (Is_first_iter && n_block - kStages >= n_block_min) {
                        paged_kv_manager.template prefetch_K_tokens<false>(
                            n_block - kStages, qsa_k_next_tokens);
                    }
                }
#endif
                if constexpr (Is_QSA_FP8 && Fp8PvNsplit) {
                    if constexpr (!Is_first_iter) {
                        if (n_block - kStages + 1 >= n_block_min) {
                            load_K(n_block - kStages + 1, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/);
                            load_V(n_block - kStages + 1, smem_pipe_write, cute::false_type{} /*Seqlenk_mask*/);
                        }
                        cute::cp_async_fence();
                    }
                    flash::cp_async_wait<kStages - 1>();
                    sync_threads();
                } else if constexpr (!PrefetchQ) { sync(); }
            }
            auto load_V_next = [&] {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (!UseDecoupled) {
#endif
                int const v_next_blk = [&] {
                    if constexpr (Fp8MaskedM64) { return active_state.next_blk; }
                    else { return n_block - kStages + 1; }
                }();
                if (v_next_blk >= n_block_min) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (ValidatedUnion) {
                        paged_kv_manager.template load_V<false, false, true>(n_block, sV(_, _, _0{}));
                    } else
#endif
                    {
                        load_V(v_next_blk, kStages > 1 ? smem_pipe_write : 0, cute::bool_constant<Is_first_iter && kStages == 1>{} /*Seqlenk_mask*/);
                    }
                }
                cute::cp_async_fence();
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (QsaTileIndexPipeline && !Group4PairedQK) {
                    if (n_block - kStages >= n_block_min) {
                        paged_kv_manager.template prefetch_K_tokens<false>(
                            n_block - kStages, qsa_k_next_tokens);
#ifdef USE_PPU
                        __ppu_sched_bound();
#endif
                    }
                }
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                }
#endif
            };
            if constexpr (Is_QSA_FP8 && !Share_KV_Smem && !Fp8PvNsplit) { load_V_next(); }
            if constexpr (Is_QSA_FP8) { clear(tSrS); }
            auto qk_prefetch = [&] {
                if constexpr (!Is_QSA_FP8 && (!Fp8MaskedM64 || Is_first_iter)) { load_V_next(); }
            };
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
            uint32_t raw_sbm0 = 0xFFFFu, raw_sbm1 = 0xFFFFu;
#endif
#endif
            if constexpr (QsaConfig::Bitmask) {
                auto const* masks = reinterpret_cast<uint16_t const*>(params.ptr_K_new);
#ifdef FLASHATTENTION_QSA_FAST_TU
                if constexpr (Fp8MaskedM64 || Sm80Masked) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                    if constexpr (Sm80Masked) {
                        constexpr uint32_t full_bm = (kBlockN == 32) ? 0xFFu : 0xFFFFu;
                        prefetched_bm_bits = full_bm;
                        prefetched_bm_bits1 = full_bm;
                        if (warp_any_bm) {
                            int const word_idx = (kBlockN == 32) ? (n_block >> 1) : n_block;
                            int const half_shift = (kBlockN == 32) ? ((n_block & 1) * 8) : 0;
                            if (scalar_bm) {
                                raw_sbm0 = uint32_t(__ldg(sreg_bm_ptr0 + word_idx));
                                raw_sbm1 = uint32_t(__ldg(sreg_bm_ptr1 + word_idx));
                            } else {
                                uint32_t const word = bm_off0 >= 0
                                    ? ((uint32_t(__ldg(masks + bm_off0 + word_idx)) >> half_shift) & full_bm) : full_bm;
                                prefetched_bm_bits = __shfl_sync(0xffffffffu, word, bm_source0);
                                prefetched_bm_bits1 = __shfl_sync(0xffffffffu, word, bm_source1);
                            }
                        }
                    } else
#endif
                    {
                        prefetched_bm_bits = 0xFFFFu;
                        prefetched_bm_bits1 = 0xFFFFu;
                        if (warp_any_bm) {
                            if (scalar_bm) {
                                if (sreg_bm_offset >= 0) {
                                    prefetched_bm_bits = __ppu_read_firstlane(uint32_t(__ldg(masks + sreg_bm_offset + n_block)));
                                }
                                if (sreg_bm_offset1 >= 0) {
                                    prefetched_bm_bits1 = __ppu_read_firstlane(uint32_t(__ldg(masks + sreg_bm_offset1 + n_block)));
                                }
                            } else {
                                uint32_t const word = bm_off0 >= 0 ? uint32_t(__ldg(masks + bm_off0 + n_block)) : 0xFFFFu;
                                prefetched_bm_bits = __shfl_sync(0xffffffffu, word, bm_source0);
                                prefetched_bm_bits1 = __shfl_sync(0xffffffffu, word, bm_source1);
#else
                if constexpr (Fp8MaskedM64) {
                    prefetched_bm_bits = 0xFFFFu;
                    prefetched_bm_bits1 = 0xFFFFu;
                    if (warp_any_bm) {
                        if (scalar_bm) {
                            if (sreg_bm_offset >= 0) {
                                prefetched_bm_bits = __ppu_read_firstlane(uint32_t(__ldg(masks + sreg_bm_offset + n_block)));
                            }
                            if (sreg_bm_offset1 >= 0) {
                                prefetched_bm_bits1 = __ppu_read_firstlane(uint32_t(__ldg(masks + sreg_bm_offset1 + n_block)));
#endif
                            }
#ifndef FLASHATTENTION_QSA_FAST_TU
                        } else {
                            uint32_t const word = bm_off0 >= 0 ? uint32_t(__ldg(masks + bm_off0 + n_block)) : 0xFFFFu;
                            prefetched_bm_bits = __shfl_sync(0xffffffffu, word, bm_source0);
                            prefetched_bm_bits1 = __shfl_sync(0xffffffffu, word, bm_source1);
#endif
                        }
                    }
                } else if constexpr (kBlockN == 32) {
                    if (sreg_bm_offset >= 0) {
                        uint32_t const w16 = uint32_t(__ldg(masks + sreg_bm_offset + (n_block >> 1)));
                        prefetched_bm_bits = __ppu_read_firstlane((w16 >> ((n_block & 1) * 8)) & 0xFFu);
                    } else {
                        prefetched_bm_bits = 0xFFu;
                    }
                    if (sreg_bm_offset1 >= 0) {
                        uint32_t const w16 = uint32_t(__ldg(masks + sreg_bm_offset1 + (n_block >> 1)));
                        prefetched_bm_bits1 = __ppu_read_firstlane((w16 >> ((n_block & 1) * 8)) & 0xFFu);
                    } else {
                        prefetched_bm_bits1 = 0xFFu;
                    }
                } else if (params.qhead_per_khead_divmod.divisor == 16 && sreg_bm_offset >= 0) {
                    prefetched_bm_bits = __ppu_read_firstlane(uint32_t(__ldg(masks + sreg_bm_offset + n_block)));
                }
            }
            Tensor tSrQ_cur = cute::conditional_return<Q_in_regs>(tSrQ, thr_mma_qk.partition_fragment_A(sQ));
            auto tSrK = [&]() {
                if constexpr (Is_QSA_FP8) { return cute::tuple<>{}; }
                else { return thr_mma_qk.partition_fragment_B(sK(_, _, _0{})); }
            }();
#ifdef USE_PPU
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (DecoupledD256Tuning) {
                if constexpr (QsaConfig::Bitmask) {
                    if constexpr (MaskedD256) {
                        static_assert(flash::MaskedD256StreamedQ == 8);
                        auto k_copy_view = smem_thr_copy_K.retile_D(tSrK);
                        auto k_stage = tSsK(_, _, _, smem_pipe_read);
                        auto load_k_fragment = [&](auto ord) {
                            constexpr int j = decltype(ord)::value;
                            cute::copy(smem_tiled_copy_K, k_stage(_, Int<j % 4>{}, Int<j / 4>{}),
                                k_copy_view(_, Int<j % 4>{}, Int<j / 4>{}));
                        };
                        #pragma hggc mmatiestrictly
                        {
                            cute::for_each(cute::make_int_sequence<6>{}, load_k_fragment);
                            __ppu_sched_bound();
                            cute::for_each(cute::make_int_sequence<16>{}, [&](auto k) {
                                constexpr int ik = decltype(k)::value;
                                cute::for_each(cute::make_int_sequence<4>{}, [&](auto n) {
                                    constexpr int in = decltype(n)::value;
                                    if constexpr (ik >= flash::MaskedD256StreamedQ) {
                                        cute::gemm(tiled_mma_qk, tSrQ_cur(_, _0{}, k), tSrK(_, n, k), tSrS(_, _0{}, n));
                                    } else if constexpr ((ik & 1) == 0) {
                                        cute::gemm(tiled_mma_qk, q0_prefetched, tSrK(_, n, k), tSrS(_, _0{}, n));
                                    } else {
                                        cute::gemm(tiled_mma_qk, q1_prefetched, tSrK(_, n, k), tSrS(_, _0{}, n));
                                    }
                                    constexpr int next = ik * 4 + in + 6;
                                    if constexpr (next < 64) { load_k_fragment(Int<next>{}); }
                                    // Use the last QK refill slots for the first V operands.
                                    // Only a steady tile reaches this path. Its K and V
                                    // were published together at the stage barrier.
                                    if constexpr (UseScheduledPv && next >= 64 && next < 68) {
                                        load_v_fragment(Int<next - 64>{});
                                    }
                                    if constexpr (in == 3 && ik + 2 < flash::MaskedD256StreamedQ) {
                                        if constexpr ((ik & 1) == 0) {
                                            D256PairedQLayout::load_fragment<ik + 2>(cute::raw_pointer_cast(sQ.data()), warp_idx, q0_prefetched);
                                        } else {
                                            D256PairedQLayout::load_fragment<ik + 2>(cute::raw_pointer_cast(sQ.data()), warp_idx, q1_prefetched);
                                        }
                                    }
                                    __ppu_sched_bound();
                                });
                            });
                        }
                    } else {
                        flash::gemm_sm80_d256_qk_masked(
                            tSrS, tSrQ_cur, tSrK, tSsK(_, _, _, smem_pipe_read),
                            tiled_mma_qk, smem_tiled_copy_K, smem_thr_copy_K, q0_prefetched,
                            [&](auto k, auto& q) {
                                D256PairedQLayout::load_fragment<decltype(k)::value>(
                                    cute::raw_pointer_cast(sQ.data()), warp_idx, q);
                            });
                    }
                } else {
                    flash::gemm_sm80_d256_qk_prefetch4(
                        tSrS, tSrQ_cur, tSrK, tSsK(_, _, _, smem_pipe_read),
                        tiled_mma_qk, smem_tiled_copy_K, smem_thr_copy_K, q0_prefetched);
                }
            } else
#endif
            if constexpr (PagedKVAiu && (kBlockN != kBlockNPagedPerAiuLoad)) {
                flash::gemm_sm80_kv_paged_aiu<kBlockN, kBlockNPagedPerAiuLoad, kHeadDim, kBlockKGmem, Q_in_regs>(
                    tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                    tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
                );
            } else if constexpr (PrefetchQK) {
                flash::gemm_sm80<false, false, false,
#ifdef FLASHATTENTION_ENABLE_QSA
                    1,
#endif
                    /*PrefetchAB=*/true, /*Serpentine=*/Varlen>(
                    tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                    tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
                );
            } else {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (Group4PairedQK && !Q_in_regs) {
                    if constexpr (InterleavePV) {
                        flash::gemm_sm80_group4_interleaved_qk<Element, Is_first_iter, !Group4Gqa12, 256, 512, (kBlockM == 128)>(
                            tSrS, tSrQ_cur, tSrK, sQ, sK, tiled_mma_qk, thread_idx, qk_prefetch,
                            [&] { if constexpr (PrefetchQ) { sync(); } }, cached_q, drain_pv
                        );
                    } else {
                        constexpr bool RotateM64 = (DenseM64Paired && kBlockM == 64) || Group4Gqa12;
                        flash::gemm_sm80_group4_paired_qk<Element, Is_first_iter, true, true, true, RotateM64>(
                            tSrS, tSrQ_cur, tSrK, sQ, sK, tiled_mma_qk, thread_idx, qk_prefetch,
                            [&] { if constexpr (PrefetchQ) { sync(); } }, cached_q
                        );
                    }
                } else
#endif
                if constexpr (Is_QSA_FP8) {
                    // Low-VReg double-buffered K ring (2 fragments = 8 VRegs vs 512 B full tSrK)
                    // prevents tSrQ/tOrO stack spills at kBlockN=64.
                    using KProtoLayout = decltype(thr_mma_qk.partition_fragment_B(sK(_, _, _0{})).layout());
                    Tensor tCrK_ring = make_tensor<Element>(make_shape(shape<0>(KProtoLayout{}), _2{}, _1{}));
                    Tensor tCrK_copy = smem_thr_copy_K.retile_D(tCrK_ring);
                    Tensor tSsK_stage = tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0);
                    constexpr int kMmaN = decltype(size<2>(tSrS))::value;
                    constexpr int kMmaK = decltype(size<2>(tSrQ_cur))::value;
                    auto tCrQ_1k = [&]() {
                        if constexpr (!Q_in_regs) {
                            return make_tensor<Element>(make_shape(shape<0>(tSrQ_cur), shape<1>(tSrQ_cur), _1{}));
                        } else {
                            return cute::tuple<>{};
                        }
                    }();
                    #pragma unroll
                    for (int i = 0; i < kMmaK; ++i) {
                        if constexpr (!Q_in_regs) {
                            Tensor tCrQ_copy = smem_thr_copy_Q.retile_D(tCrQ_1k);
                            cute::copy(smem_tiled_copy_Q, tSsQ(_, _, i), tCrQ_copy(_, _, _0{}));
                        }
                        cute::copy(smem_tiled_copy_K, tSsK_stage(_, _0{}, i), tCrK_copy(_, _0{}, _0{}));
                        #pragma unroll
                        for (int n = 0; n < kMmaN; ++n) {
                            if (n + 1 < kMmaN) {
                                cute::copy(smem_tiled_copy_K, tSsK_stage(_, n + 1, i), tCrK_copy(_, (n + 1) & 1, _0{}));
                            }
                            #pragma unroll
                            for (int m = 0; m < size<1>(tSrS); ++m) {
                                if constexpr (Q_in_regs) {
                                    cute::gemm(tiled_mma_qk, tSrQ_cur(_, m, i), tCrK_ring(_, n & 1, _0{}), tSrS(_, m, n));
                                } else {
                                    cute::gemm(tiled_mma_qk, tCrQ_1k(_, m, _0{}), tCrK_ring(_, n & 1, _0{}), tSrS(_, m, n));
                                }
                            }
                        }
                        __ppu_sched_bound();
                    }
                } else if constexpr (GroupPrefix && !Q_in_regs) {
                    flash::gemm_sm80_pfa2(
                        tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                        tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
                    );
                } else {
                    flash::gemm_sm80<Q_in_regs, false, false,
#ifdef FLASHATTENTION_QSA_FAST_TU
                        (Sm80Masked || (Is_QSA && !QsaReplicateQK)) ? QsaConfig::PrefetchB : 1,
                        false,
                        (Sm80Masked || (GroupPrefix && ArchTag::kMinComputeCapability == 80))>(
#else
                        Is_QSA && !QsaReplicateQK ? QsaConfig::PrefetchB : 1>(
#endif
                        tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                        tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
                    );
                }
#else
                flash::gemm_sm80<Q_in_regs>(
                    tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                    tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
                );
#endif
            }
#else
            flash::gemm_sm80<Q_in_regs>(
                tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
            );
#endif
            if constexpr (Is_QSA_FP8 && !Fp8PvNsplit) {
                sync_threads();
                if constexpr (Share_KV_Smem) { load_V_next(); }
            }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (!UseDecoupled)
#endif
            smem_pipe_write = smem_pipe_write < kStages - 1 ? smem_pipe_write + 1 : 0;
            scoremod_premask_fn(tSrS);
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
            // Before the mask, each finite score bounds its masked value.
            // A warp may skip the exact reduction if every lane proves that both
            // rows remain within 8 log2 units. Otherwise use the regular path.
            bool need_scale = true;
            if constexpr (MaskedD256 && FA4SkipRescaleO && !Is_first_iter) {
                Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                static_assert(!MaskedD256 || (decltype(size<0>(scores))::value == 2 &&
                                             decltype(size<1>(scores))::value == 16));
                flash::MaxOp<float> maximum;
                float peaks[2];
                #pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float p[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        p[j] = maximum(maximum(scores(r, 4*j), scores(r, 4*j+1)),
                                       maximum(scores(r, 4*j+2), scores(r, 4*j+3)));
                    }
                    peaks[r] = maximum(maximum(p[0], p[1]), maximum(p[2], p[3]));
                }
                float const peak = maximum(peaks[0], peaks[1]);
                float const scale = softmax.softmax_scale_log2;
                float const margin = scale > 0.f && scale <= 0.125f ? 64.f : -INFINITY;
                float const limit = fminf(softmax.row_max(0), softmax.row_max(1)) + margin;
                need_scale = __ballot_sync(0xffffffffu, !(peak < limit)) != 0;
            }
#endif

            if constexpr (Is_QSA_FP8) {
                if constexpr (Share_KV_Smem) { if constexpr (!TrimHighRows) { sync(); } }
                else if constexpr (!Fp8PvNsplit) { load_K_next(); }
                mask_fn(tSrS, n_block);
                if constexpr (GroupPrefix) { mask_group_prefix(tSrS, prefix_lengths, qk_thread_idx, n_block); }
            } else {
                // Faster to load_K before gemm if we only have 1 stage
#ifdef USE_PPU
#if defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (QsaConfig::AdaptiveVWait) {
                    if (defer_v_wait) { sync_group(); }
                    else { sync(); }
                    load_K_next_prefetched();
                } else
#endif
                if constexpr (kStages == 1) {
                    // Adjust the loadV wait point according to the headdim.
                    // Smaller headdim coresponds to shorter QK gemm, and  PagedKV costs longer loading time,
                    // thus we need to move the wait point farther.
                    if constexpr (kHeadDim <= 96 || (kHeadDim <= 128 && PagedKV) || Sm80PrefetchV) {
                        // Move the waiting of load_V_next to the point before PV gemm for better performance, and need __syncthreads here to guarantee K in tsm has all been used.
                        // According to the test, it only benefits for headdim <= 128.
                        __syncthreads();
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                        if constexpr (QsaTileIndexPipeline) { load_K_next_prefetched(); }
                        else { load_K_next(); }
#else
                        load_K_next();
#endif
                    } else if constexpr (kHeadDim <= 192) {
                        __ppu_sched_bound();   // prevent compiler moving the loadV wait instruction to the middle of QK gemm, to slightly delay the wait point.
                        sync();
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                        if constexpr (QsaTileIndexPipeline) { load_K_next_prefetched(); }
                        else { load_K_next(); }
#else
                        load_K_next();
#endif
                    } else {
                        sync();
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                        if constexpr (QsaTileIndexPipeline) { load_K_next_prefetched(); }
                        else { load_K_next(); }
#else
                        load_K_next();
#endif
                    }
                }
#else
                if constexpr (kStages == 1) { sync(); load_K_next(); }
#endif
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                if constexpr (Sm80Masked) {
                    if (warp_any_bm && scalar_bm) {
                        constexpr uint32_t full_bm = (kBlockN == 32) ? 0xFFu : 0xFFFFu;
                        int const half_shift = (kBlockN == 32) ? ((n_block & 1) * 8) : 0;
                        sreg_bm0 = __ppu_read_firstlane(((raw_sbm0 | sreg_bm_or0) >> half_shift) & full_bm);
                        sreg_bm1 = __ppu_read_firstlane(((raw_sbm1 | sreg_bm_or1) >> half_shift) & full_bm);
                    }
                }
#endif
#endif
                if constexpr (!LateBitmask) { mask_fn(tSrS, n_block); }
                if constexpr (GroupPrefix && !Is_FP8) {
                    if constexpr (ApplyUnionMask) {
                        if constexpr (std::is_same_v<std::decay_t<decltype(gp_st)>, QuadMask>) {
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
                            if constexpr (!LateQuad) {
                                Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                                apply_quad_mask(scores, gp_st.bits, qk_thread_idx);
                            }
#else
                            Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                            uint32_t const bits = gp_st.bits >> ((qk_thread_idx & 3) * 2);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                bool const keep = (bits & (1u << (8 * i))) != 0;
                                #pragma unroll
                                for (int mi = 0; mi < 2; ++mi) {
                                    scores(mi, 2 * i) = keep ? scores(mi, 2 * i) : -INFINITY;
                                    scores(mi, 2 * i + 1) = keep ? scores(mi, 2 * i + 1) : -INFINITY;
                                }
                            }
#endif
#ifdef FLASHATTENTION_QSA_FAST_TU
                        } else if constexpr (kBlockN == 32 && std::is_same_v<std::decay_t<decltype(gp_st)>, GroupPrefixMaskState>) {
#else
                        } else if constexpr (kBlockN == 32 && Group4PairedQK && std::is_same_v<std::decay_t<decltype(gp_st)>, GroupPrefixMaskState>) {
#endif
                            mask_group_prefix_hoisted(tSrS, gp_st);
                        } else {
                            mask_group_prefix<true>(tSrS, prefix_lengths, qk_thread_idx, n_block,
                                union_mask_base, int(get<2>(params.stride_K_new)),
                                params.qhead_per_khead_divmod, seqlen_q);
                        }
                    } else if constexpr (Is_first_iter) {
                        if (union_mask_base == nullptr) {
                            mask_group_prefix<false>(tSrS, prefix_lengths, qk_thread_idx, n_block);
                        } else if (first_needs_umask) {
#ifdef FLASHATTENTION_QSA_FAST_TU
                            if constexpr (kBlockN == 32 && std::is_same_v<std::decay_t<decltype(gp_st)>, GroupPrefixMaskState>) {
#else
                            if constexpr (kBlockN == 32 && Group4PairedQK && std::is_same_v<std::decay_t<decltype(gp_st)>, GroupPrefixMaskState>) {
#endif
                                mask_group_prefix_hoisted(tSrS, gp_st);
                            } else {
                                mask_group_prefix<true>(tSrS, prefix_lengths, qk_thread_idx, n_block,
                                    union_mask_base, int(get<2>(params.stride_K_new)),
                                    params.qhead_per_khead_divmod, seqlen_q);
                            }
                        }
                    } else if constexpr (decltype(check_inf_type)::value) {
                        mask_group_prefix<false>(tSrS, prefix_lengths, qk_thread_idx, n_block);
                    }
                }
            }
#ifdef USE_PPU
            auto scores_scale = [&]() {
                if constexpr (Is_QSA_FP8 || Fp8UnionQsa) {
                    return softmax.template max_get_scale<Is_first_iter, Check_inf, true, TrimHighRows>(tSrS);
                } else if constexpr (FA4SkipRescaleO) {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (MaskedD256 && !Is_first_iter) {
                        if (!need_scale) {
                            softmax.need_rescale = false;
                            auto identity = make_fragment_like(softmax.row_max);
                            cute::fill(identity, 1.f);
                            return identity;
                        }
                    }
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                    if constexpr ((Sm80Masked || (GroupPrefix && ArchTag::kMinComputeCapability == 80)) && !Is_first_iter && kBlockN == 32 && decltype(size(tSrS))::value == 16) {
                        Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                        static_assert(!Sm80Masked || (decltype(size<0>(scores))::value == 2 && decltype(size<1>(scores))::value == 8));
                        flash::MaxOp<float> op;
                        float const m0 = op(op(op(scores(0, 0), scores(0, 1)), op(scores(0, 2), scores(0, 3))),
                                            op(op(scores(0, 4), scores(0, 5)), op(scores(0, 6), scores(0, 7))));
                        float const m1 = op(op(op(scores(1, 0), scores(1, 1)), op(scores(1, 2), scores(1, 3))),
                                            op(op(scores(1, 4), scores(1, 5)), op(scores(1, 6), scores(1, 7))));
                        float const prev_min = fminf(softmax.row_max(0), softmax.row_max(1));
                        if (__ballot_sync(0xffffffffu, may_rescale(prev_min, op(m0, m1))) == 0u) {
                            softmax.need_rescale = false;
                            auto identity = make_fragment_like(softmax.row_max);
                            cute::fill(identity, 1.f);
                            return identity;
                        }
                    }
#endif
#endif
#endif
                    if constexpr (Group4PairedQK && !Is_first_iter && !Check_inf) {
                        // Match max_get_scale_skip's -8 threshold. If no lane needs
                        // a rescale, the quad maximum cannot trigger one either.
                        Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                        auto local_max = softmax.row_max;
                        flash::MaxOp<float> op;
                        // The previous maximum is already on the
                        // left of the threshold comparison below.
                        if constexpr (Group4PairedQK && !Group4EarlyIndex) {
                            // Only the rescale predicate uses this tree. Keep
                            // the fallback reduction and FP32 row sum unchanged.
                            static_assert(decltype(size<1>(scores))::value == 8);
                            #pragma unroll
                            for (int i = 0; i < size(local_max); ++i) {
                                auto a = op(scores(i, 0), scores(i, 1));
                                auto b = op(scores(i, 2), scores(i, 3));
                                auto c = op(scores(i, 4), scores(i, 5));
                                auto d = op(scores(i, 6), scores(i, 7));
                                local_max(i) = op(op(a, b), op(c, d));
                            }
                        } else { flash::thread_reduce_<Group4Gqa12>(scores, local_max, op); }
                        bool update = false;
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
                        if constexpr (InterleavePV || (Group4PairedQK && kBlockM == 64 && !Group4Gqa12)) {
#else
                        if constexpr (DenseM64Paired) {
#endif
                            // Test both register rows at once. The smaller old maximum
                            // and larger new maximum bound both gaps from above.
                            // A hit still runs the original masked, per-row reduction.
                            static_assert(decltype(size(local_max))::value == 2);
                            float const prev_min = fminf(softmax.row_max(0), softmax.row_max(1));
                            update = may_rescale(prev_min, op(local_max(0), local_max(1)));
                        } else
#endif
                        {
                            #pragma unroll
                            for (int i = 0; i < size(local_max); ++i) {
                                update |= (softmax.row_max(i) - local_max(i)) * softmax.softmax_scale_log2 < -8.f;
                            }
                        }
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
                        // A raw maximum bounds the visible scores. A false positive
                        // only triggers an exact masked check. Apply the real mask
                        // before either exit and before updating any statistics.
                        if constexpr (LateQuad) {
                            apply_quad_mask(scores, gp_st.bits, qk_thread_idx);
                        }
#endif
                        if constexpr (LateBitmask) { mask_fn(tSrS, n_block); }
                        if (__ballot_sync(0xffffffffu, update) == 0u) {
                            softmax.need_rescale = false;
                            cute::fill(local_max, 1.f);
                            return local_max;
                        }
                    }
                    auto scale = softmax.template max_get_scale_skip<Is_first_iter, Check_inf>(tSrS);
                    // Finish rescaling before issuing the exponentials for PV.
#ifdef FLASHATTENTION_QSA_FAST_TU
                    if constexpr (Group4PairedQK || (GroupPrefix && ArchTag::kMinComputeCapability == 80)) {
#else
                    if constexpr (Group4PairedQK) {
#endif
                        if (softmax.need_rescale) { softmax.rescale_o(tOrO, scale); }
                    }
                    return scale;
                } else {
                    return softmax.template max_get_scale<Is_first_iter, Check_inf>(tSrS);
                }
            }();
#else
            Tensor scores_scale = softmax.template max_get_scale</*Is_first=*/Is_first_iter, Check_inf>(tSrS);
#endif
#if defined(USE_PPU) && USE_AIU
            // Consume row scales before exponentiation on the prefetched HD128 path.
            if constexpr (PrefetchQK && FA4SkipRescaleO && !Fp8PvNsplit) {
                if (softmax.need_rescale) { softmax.rescale_o(tOrO, scores_scale); }
            }
            // broadcast the per-row scales into the dead read-stage K
            // buffer immediately after they are computed. so that
            // online_softmax and rescale_o_nsplit below share a single
            // barrier-free region and the compiler can interleave the O
            // multiplies with the exp2f/FMA latency gaps of softmax.
            if constexpr (Fp8PvNsplit) {
                sync_threads();  // K safety: all warps done reading the read-stage K
                if constexpr (!Is_fused_softmax) {
                    char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data())
                                     + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                    float* scale_ptr = reinterpret_cast<float*>(bcast_base + kBlockM * kBlockN);
                    flash::write_scale_to_smem<kBlockM>(
                        reinterpret_cast<char*>(scale_ptr), scores_scale(0), scores_scale(1), warp_idx, lane);
                    sync_threads();  // scale visible to all warps
                }
            }
#endif
#ifdef FLASHATTENTION_QSA_FP8
            auto qsa_fp8_p = [&]() {
                if constexpr (Is_QSA_FP8) {
                    Tensor acc_view = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
                    return make_tensor_like<Element>(acc_view);
                } else {
                    return cute::tuple<>{};
                }
            }();
#endif
#if defined(USE_PPU) && USE_AIU
            if constexpr (Fp8MaskedM64) {
                // Masked FP8 forms probabilities directly in the packed P path below.
            } else if constexpr (Fp8PvNsplit && !Is_first_iter && !Is_QSA_FP8) {
                char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data())
                                 + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                float* scale_ptr = reinterpret_cast<float*>(bcast_base + kBlockM * kBlockN);
                if constexpr (Is_fused_softmax) {
                    softmax.template online_softmax_nsplit<Check_inf>(tSrS, scale_ptr);
                } else {
                    softmax.template online_softmax_rescale_o_nsplit<Check_inf, false, !Fp8UnionQsa>(tSrS, tOrO, scale_ptr);
                }
            } else
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (!UseScheduledPv && !OverlapSoftmaxPV)
#endif
            {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
                // For short GQA12 windows, overlap index loads with exp2 and PV.
                if constexpr (Group4EarlyIndex && QsaTileIndexPipeline) {
                    if (n_block - 2 >= n_block_min) {
                        paged_kv_manager.template prefetch_K_tokens<false>(n_block - 2, qsa_k_next_tokens);
                    }
                }
#endif
                if constexpr (Fp8PvNsplit && Fp8UnionQsa) {
                    softmax.template online_softmax<Is_first_iter, Check_inf, /*SeparateExp2=*/true, /*QsaFp8=*/false, /*ComputeSum=*/false>(tSrS);
                } else
#ifdef FLASHATTENTION_QSA_FP8
                if constexpr (Is_QSA_FP8) {
                    // Single-pass fused P quant into permute_Cregs_fp8-mapped qsa_fp8_p + exact rounded row_sum.
                    softmax.template online_softmax_qsa_fp8<Is_first_iter, Check_inf, /*SeparateExp2=*/true, TrimHighRows>(tSrS, qsa_fp8_p);
                } else
#endif
                {
                    softmax.template online_softmax</*Is_first=*/Is_first_iter, Check_inf,
#ifdef FLASHATTENTION_QSA_FAST_TU
                                                    /*SeparateExp2=*/Fp8PvNsplit || (GroupPrefix && (Group4PairedQK || ArchTag::kMinComputeCapability == 80)) || Sm80Masked>(tSrS);
#else
                                                    /*SeparateExp2=*/Fp8PvNsplit || (GroupPrefix && Group4PairedQK)>(tSrS);
#endif
                }
            }
#ifdef USE_PPU
#ifdef FLASHATTENTION_QSA_FAST_TU
            if constexpr (!PrefetchQK && FA4SkipRescaleO && !(GroupPrefix && ArchTag::kMinComputeCapability == 80) && !Fp8PvNsplit && !Group4PairedQK) {
#else
            if constexpr (!PrefetchQK && FA4SkipRescaleO && !Fp8PvNsplit && !Group4PairedQK) {
#endif
                if (softmax.need_rescale) {
                    softmax.rescale_o(tOrO, scores_scale);   // move rescale here to make mma in PV gemm interleave with exp2/add/fma
                }
            }
#endif
            if constexpr (Fp8VDirect && !Is_QSA_FP8 && !Fp8MaskedM64) {
                // perform a swap about R1/R2
                flash::permute_Cregs_fp8(tSrS);
            }
#ifdef USE_PPU
            Tensor tOrP_acc = [&]() -> auto {
                if constexpr (ArchTag::kMinComputeCapability >= 89) {
                    return make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
                } else {
                    if constexpr (Is_QSA && ArchTag::kMinComputeCapability == 80 && kBlockM == 8) { return cute::qsa_convert_m8<Element>(tSrS); }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    else if constexpr (Is_QSA) { return flash::convert_acc<Element, QsaConfig::DirectIndex
                        && std::is_same_v<Element, cutlass::bfloat16_t> && (decltype(size(tSrS))::value == 8 || (ArchTag::kMinComputeCapability == 80
                        && QsaConfig::SingleTile && kBlockN == 32 && decltype(size(tSrS))::value == 16))>(tSrS); }
#ifdef FLASHATTENTION_QSA_FAST_TU
                    else if constexpr (Sm80Masked && std::is_same_v<Element, cutlass::bfloat16_t> && decltype(size(tSrS))::value == 16) {
                        return flash::convert_acc<Element, true>(tSrS);
                    }
#endif
#endif
                    else if constexpr (PrefetchQK && Varlen && kBlockN == 64) {
                        // Avoid keeping threadIdx.x live across the QK barrier in the varlen loop.
                        return flash::convert_acc<Element>(tSrS, __ppu_read_laneid());
                    }
                    else { return flash::convert_acc<Element>(tSrS); }
                }
            }();
            auto tOrP = [&]() -> auto {
                if constexpr (Is_QSA_FP8) {
                    return cute::tuple<>{};
                } else if constexpr (ArchTag::kMinComputeCapability >= 89) {
                    return make_tensor_like<ElementP>(tOrP_acc);
                } else {
                    return make_tensor(tOrP_acc.data(), make_layout(get<0>(tSrQ.layout()), get<1>(tSrS.layout()), get<2>(tSrS.layout())));
                }
            }();
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_QSA_FP8)
            if constexpr (Fp8MaskedM64) {
                auto pack_p = [&] {
                    softmax.template prepare_masked_fp8_logits<Check_inf>(tSrS);
                    flash::permute_Cregs_fp8(tSrS);
                    Tensor packed = recast<uint32_t>(tOrP);
                    static_assert(decltype(size(packed))::value == 8);
                    #pragma unroll
                    for (int row = 0; row < 2; ++row) {
                        __half2 pairs[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int const w = row + 2 * j;
                            packed(w) = flash::qsa_fp8_cvt_e4m3x4_f16sum(
                                exp2f(tOrP_acc(4 * w + 0)), exp2f(tOrP_acc(4 * w + 1)),
                                exp2f(tOrP_acc(4 * w + 2)), exp2f(tOrP_acc(4 * w + 3)), pairs[j]);
                        }
                        auto const sum = __half22float2(__hadd2(__hadd2(pairs[0], pairs[1]), __hadd2(pairs[2], pairs[3])));
                        if constexpr (Is_first_iter) { softmax.row_sum(row) = sum.x + sum.y; }
                        else { softmax.row_sum(row) += sum.x + sum.y; }
                    }
                };
                if constexpr (Is_first_iter) {
                    pack_p();
                } else {
                    const char* bcast_base = reinterpret_cast<const char*>(shared_storage.tensors.mainloop.smem_k.data())
                                         + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                    const float* scale_ptr = reinterpret_cast<const float*>(bcast_base + kBlockM * kBlockN);
                    softmax.masked_fp8_pack_rescale_o_nsplit(tOrO, scale_ptr, pack_p);
                }
            } else
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (ArchTag::kMinComputeCapability >= 89 && !Is_QSA_FP8 && !UseScheduledPv && !OverlapSoftmaxPV) {
                if constexpr (Is_fused_softmax) {
                    flash::convert_type_out_e4m3x2(tOrP_acc, tOrP);
                } else {
                    convert_type_out(tOrP_acc, tOrP);
                }
            }
            // FIXME: Revisit the first-iteration rowsum dependency for D192/V192.
            // It reduced stack from 160 B to 16 B and latency by about 1% on fixed and packed inputs.
#else
            if constexpr (ArchTag::kMinComputeCapability >= 89 && !Is_QSA_FP8) {
                if constexpr (Is_fused_softmax) {
                    flash::convert_type_out_e4m3x2(tOrP_acc, tOrP);
                } else {
                    convert_type_out(tOrP_acc, tOrP);
                }
            }
#endif
#else
            Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
            Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
            convert_type_out(tOrP_acc, tOrP);
#endif
#ifdef USE_PPU
            if constexpr (!Fp8PvNsplit) {
                if constexpr ((!Is_first_iter) && (!FA4SkipRescaleO)) {
                    if constexpr (Is_QSA_FP8) { softmax.template rescale_o<true, TrimHighRows>(tOrO, scores_scale); }
                    else { softmax.rescale_o(tOrO, scores_scale); }
                }
            }
#else
            if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
#endif
            if constexpr (Is_QSA_FP8) {
                if constexpr (!Share_KV_Smem && !Fp8PvNsplit) {
                    flash::cp_async_wait<kStages * 2 - 1>();
                    sync_threads();
                }
                if constexpr (Share_KV_Smem && TrimHighRows) { sync(); }
            } else {
                // Fp8PvNsplit defer this sync
                if constexpr (!Fp8PvNsplit) {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                    if constexpr (kStages > 1 && !UseDecoupled) { sync(); }
#else
                    if constexpr (kStages > 1) { sync(); }
#endif
                }
            }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (UseDecoupled && QsaConfig::SingleTile && Is_causal && Is_first_iter) {
                if (c_ready_group == 0) {
                    if (n_block > n_block_min) { flash::cp_async_wait<1>(); }
                    else { flash::cp_async_wait<0>(); }
                }
                __syncthreads();
            }
#endif
            auto tOrV = [&]() {
                if constexpr (Is_QSA_FP8) { return cute::tuple<>{}; }
                else { return thr_mma.partition_fragment_B(sVt(_, _, _0{})); }
            }();
#ifdef USE_PPU
            // Move the waiting of load_V_next to the point before PV gemm for better performance.
#if defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (QsaConfig::AdaptiveVWait) {
                if (defer_v_wait) { flash::cp_async_wait<1>(); sync_group(); }
            }
#endif
            if constexpr (kStages == 1 && (kHeadDim <= 96 || (kHeadDim <= 128 && PagedKV) || Sm80PrefetchV)) { flash::cp_async_wait<kStages * 2 - 1>(); __syncthreads(); }
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (UseDecoupled) {
                constexpr int VSourceN = UseInterleavedKVLayout ? kBlockN
                    : (PagedKVAiu ? kBlockNPagedPerAiuLoad : kBlockN);
                constexpr int VWindow = (UseScheduledPv || (DecoupledAiu16 && !UseInterleavedKVLayout)) ? 4
                    : (PagedKVAiu && kHeadDim == 192 && kHeadDimV == 192 ? 2 : 0);
                int const valid_k = Is_first_iter ? seqlen_k - n_block * kBlockN : kBlockN;
#if defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (MaskedD256 && UseScheduledPv) {
                    static_assert(Check_inf && VSourceN == 64 && kHeadDimV == 256);
                    static_assert(decltype(size<1>(tOrV))::value == 16 && decltype(size<2>(tOrP))::value == 4);
                    #pragma hggc mmatiestrictly
                    {
                        auto prefill_v = [&] {
                            cute::for_each(cute::make_int_sequence<2>{}, [&](auto n) {
                                load_v_fragment(Int<4+decltype(n)::value>{});
                            });
                        };
                        auto mma_step = [&](auto ord) {
                            constexpr int j = decltype(ord)::value;
                            cute::gemm(tiled_mma, tOrP(_, _0{}, Int<j / 16>{}),
                                v_window(_, Int<j % 6>{}, _0{}), tOrO(_, _0{}, Int<j % 16>{}));
                            if constexpr (j + 6 < 64) { load_v_fragment(Int<j+6>{}); }
                        };
                        flash::decoupled_d256_detail::run_masked_pv_schedule<Check_inf>(
                            tSrS, softmax, tOrP, prefill_v, mma_step);
                    }
                } else
#endif
                {
                    flash::gemm_rs_sm80_decoupled<kBlockN, VSourceN, kBlockKGmem, kHeadDimV,
                            VWindow, UseScheduledPv, Check_inf, Is_first_iter, QsaConfig::Bitmask>(
                        tSrS, softmax, tOrP, tOrV, tOsVt(_, _, _, smem_pipe_read),
                        tOrO, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V, valid_k);
                }
            } else
#endif
#ifdef FLASHATTENTION_QSA_FP8
            if constexpr (Is_QSA_FP8) {
#if USE_AIU
                if constexpr (Fp8PvNsplit) {
                    static_assert(kBlockM * kBlockN + kBlockM * int(sizeof(float)) <= kBlockN * kHeadDim * int(sizeof(Element)),
                                  "P + scale broadcast region must fit in one K stage");
                    char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data())
                                     + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                    // Write P to smem BEFORE rescaling O: kills qsa_fp8_p (8 VRegs) early;
                    // V is already ready from top-of-step paired K+V wait, so only P visibility sync needed.
                    flash::write_P_to_smem<kBlockM, kBlockN>(bcast_base, qsa_fp8_p, warp_idx);
                    if constexpr (!Is_first_iter) {
                        const float* scale_ptr = reinterpret_cast<const float*>(bcast_base + kBlockM * kBlockN);
                        flash::rescale_o_nsplit(tOrO, scale_ptr);
                    }
                    sync_threads();
                    flash::gemm_rs_sm80_pv_fp8_nsplit<kBlockM, kBlockN, kHeadDimV, kBlockKGmem, kNWarps,
                                                      false /*UseTsmLd*/, SmemLayoutV, true /*QsaFp32Promo*/, Is_first_iter>(
                        tOrO, bcast_base, shared_storage.tensors.mainloop.smem_v.data(),
                        kStages > 1 ? smem_pipe_read : 0, warp_idx, tiled_mma);
                    sync_threads();
                } else
#endif
                {
                    // Zero-pad swizzled sV with LDSM_T + Per-N64 FP32 promo (NO .ftz, NO XOR).
                    flash::gemm_rs_sm80_pv_fp8_vdirect<kBlockN, kHeadDimV, kBlockKGmem,
                                                       false /*UseTsmLd*/, false /*WithRowSum*/, SmemLayoutV,
                                                       true /*QsaFp32Promo*/, TrimHighRows /*SixHead*/, Is_first_iter>(
                        tOrO, qsa_fp8_p, tOrV, shared_storage.tensors.mainloop.smem_v.data(),
                        kStages > 1 ? smem_pipe_read : 0, tiled_mma, nullptr);
                }
            } else
#endif
#if USE_AIU
            if constexpr (Fp8PvNsplit) {
                // === N-split PV path (fp8_pv_nsplit_design.md) ===
                // The dead read-stage K buffer serves as the P/scale
                // broadcast region; K safety was established by the barrier
                // right after max_get_scale.
                static_assert(kBlockM * kBlockN + kBlockM * int(sizeof(float)) <= kBlockN * kHeadDim * int(sizeof(Element)),
                              "P + scale broadcast region must fit in one K stage");
                char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data())
                                 + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                constexpr bool kGemmSum = flash::uses_gemm_row_sum<Softmax>::value;
                float lacc[1][4];
                if constexpr (kGemmSum) {
                    const uint32_t one8 = 0x38383838u;
                    const float zero = 0.f;
                    flash::pv_rowsum_mma</*ZeroC=*/true>(tOrP(_, 0, _0{}), lacc[0], one8, zero);
                    #pragma unroll
                    for (int mk = 1; mk < kBlockN / 32; ++mk) {
                        flash::pv_rowsum_mma</*ZeroC=*/false>(tOrP(_, 0, mk), lacc[0], one8, zero);
                    }
                }
                // All-gather P into the dead K stage and accumulate E4M3-rounded row_sum
                // from packed tOrP in the cp_async_wait shadow before the P/V barrier.
                flash::write_P_to_smem<kBlockM, kBlockN>(bcast_base, tOrP, warp_idx);
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_QSA_FP8)
                if constexpr (Fp8UnionQsa && !Fp8MaskedM64) {
                    softmax.template add_row_sum_from_tOrP<Is_first_iter>(tOrP);
                }
#endif
                // One merged barrier for P visibility and V readiness.
                flash::cp_async_wait<kStages * 2 - 2>();
                sync_threads();  // P, fused scales and V are ready
                if constexpr (Is_fused_softmax && !Is_first_iter) {
                    float* scale_ptr = reinterpret_cast<float*>(bcast_base + kBlockM * kBlockN);
                    flash::rescale_o_nsplit</*SkipUnity=*/true>(tOrO, scale_ptr);
                }
                // N-split PV: warp w accumulates its own contiguous column
                // slab { w*COLS + 16*ni + [0,16) | ni in [0, COLS/16) } with
                // COLS = kHeadDimV/kNWarps (the gemm's B smem reads select
                // this slab via j0 = warp_idx*COLS_PER_WARP + 32*np).
                auto issue_v_refill = [&] {
                    if constexpr (Fp8MaskedM64) {
                        static_assert(!PagedKV && kStages == 2);
                        active_state.k_next_blk = pop_next_active();
                        if (active_state.k_next_blk >= n_block_min) {
                            load_V(active_state.k_next_blk, smem_pipe_read, cute::false_type{});
                        }
                        cute::cp_async_fence();
                    }
                };
                if constexpr (Fp8UnionQsa && !Is_first_iter) {
                    // Uniform scalar BB fence: guarantees all O-rescale FMULs and
                    // scale VRegs finish and die before ping-pong PV allocates its
                    // 16 double-buffered tile-accumulator VRegs (0 B stack).
                    if (__builtin_expect(get<1>(params.shape_rotary) == 0, 1)) {
                        if constexpr (Fp8MaskedM64) {
                            flash::gemm_rs_sm80_pv_fp8_nsplit_fp32<kBlockM, kBlockN, kHeadDimV, kBlockKGmem, kNWarps,
                                                                   (!PagedKV || PagedKVAiu), SmemLayoutV>(
                                tOrO, bcast_base, shared_storage.tensors.mainloop.smem_v.data(),
                                smem_pipe_read, warp_idx, tiled_mma, [&] {
                                    flash::cp_async_wait<0>();
                                    sync_threads();
                                    issue_v_refill();
                                });
                        } else {
                            flash::gemm_rs_sm80_pv_fp8_nsplit_fp32<kBlockM, kBlockN, kHeadDimV, kBlockKGmem, kNWarps,
                                                                   (!PagedKV || PagedKVAiu), SmemLayoutV>(
                                tOrO, bcast_base, shared_storage.tensors.mainloop.smem_v.data(),
                                kStages > 1 ? smem_pipe_read : 0, warp_idx, tiled_mma);
                        }
                    } else if constexpr (Fp8MaskedM64) {
                        issue_v_refill();
                    }
                } else {
                    flash::gemm_rs_sm80_pv_fp8_nsplit<kBlockM, kBlockN, kHeadDimV, kBlockKGmem, kNWarps,
                                                      (!PagedKV || PagedKVAiu), SmemLayoutV>(
                        tOrO, bcast_base, shared_storage.tensors.mainloop.smem_v.data(),
                        kStages > 1 ? smem_pipe_read : 0, warp_idx, tiled_mma);
                }
                if constexpr (kGemmSum) { softmax.gemm_sum_accumulate(lacc); }
                sync_threads();  // barrier C: all P reads done, safe for load_K_next to refill this K stage
                if constexpr (Fp8MaskedM64 && Is_first_iter) { issue_v_refill(); }
            } else
#endif
            if constexpr (PagedKVAiu && (kBlockN != kBlockNPagedPerAiuLoad) && (!Is_FP8)) {
                // FIXME: Prefetching four V fragments reduced BF16 D192/V128 page16 latency by about 1%.
                flash::gemm_rs_sm80_kv_paged_aiu<kBlockN, kBlockNPagedPerAiuLoad, kHeadDimV, kBlockKGmem>(tOrO, tOrP, tOrV, tOsVt(_, _, _, kStages > 1 ? smem_pipe_read : 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
            } else if constexpr (Fp8VDirect && !Fp8PvNsplit) {
                // UseTsmLd = (!PagedKV || PagedKVAiu): TSM on the AIU
                // cube-blocked tile; else plain LDSM_T on the raw swizzled
                // row layout (for paged non-AIU FP8, SmemLayoutV is that raw
                // row layout); SmemLayoutV is passed because it is declared
                // in all build configurations.
                constexpr bool kGemmSum = flash::uses_gemm_row_sum<Softmax>::value;
                static_assert(!kGemmSum || Fp8VDirect,
                              "fused row sum needs the FP8 V-direct path");
                constexpr int kLaccM = decltype(size<1>(tOrO))::value;
                float lacc[kLaccM][4];
                flash::gemm_rs_sm80_pv_fp8_vdirect<kBlockN, kHeadDimV, kBlockKGmem,
                                                   (!PagedKV || PagedKVAiu), kGemmSum,
                                                   SmemLayoutV>(
                    tOrO, tOrP, tOrV, shared_storage.tensors.mainloop.smem_v.data(),
                    kStages > 1 ? smem_pipe_read : 0, tiled_mma, lacc);
                if constexpr (kGemmSum) { softmax.gemm_sum_accumulate(lacc); }
            } else {
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (Group4PairedV) {
                    // K for n_block - 1 is already in flight. Fetch indices for
                    // the following K tile while this tile's PV runs.
                    if constexpr (QsaTileIndexPipeline && !Group4EarlyIndex) {
                        if (n_block - 2 >= n_block_min) {
                            paged_kv_manager.template prefetch_K_tokens<false>(n_block - 2, qsa_k_next_tokens);
                        }
                    }
                    // M128 trades one V slot for extra Q reuse. The paired common and
                    // private segments use their own V queues below.
                    constexpr int VDepth = Group4Gqa12 ? 10 : (kBlockM == 128 ? 7 : (DenseM64Paired ? 8 : 10));
                    constexpr int Columns = kBlockM == 128 ? 16 : (Group4EarlyIndex ? 16 : 8);
                    if constexpr (InterleavePV) {
                        flash::gemm_rs_sm80_group4_interleaved_v<Element, VDepth, Columns>(tOrO, tOrP, tOrV, sV, tiled_mma, [&](auto phase) {
                            constexpr int pv_phase = decltype(phase)::value;
                            if constexpr (OverlapSoftmaxPV && kBlockM == 128 && !Group4Gqa12 && Columns == 16) {
                                flash::prepare_interleaved_probs<pv_phase>(tSrS, tOrP_acc, tOrP, softmax);
                            } else if constexpr (OverlapSoftmaxPV && pv_phase == -1) {
                                softmax.template online_softmax<Is_first_iter, Check_inf, true>(tSrS);
                                convert_type_out(tOrP_acc, tOrP);
                            }
                        }, pending_pv);
                    } else {
                        flash::gemm_rs_sm80_group4_paired_v<Element, VDepth, Columns>(tOrO, tOrP, tOrV, sV, tiled_mma, [&](auto phase) {
                            constexpr int pv_phase = decltype(phase)::value;
                            if constexpr (OverlapSoftmaxPV && kBlockM == 128 && !Group4Gqa12 && Columns == 16) {
                                flash::prepare_paired_probs<pv_phase>(tSrS, tOrP_acc, tOrP, softmax);
                            } else if constexpr (OverlapSoftmaxPV && pv_phase == -1) {
                                softmax.template online_softmax<Is_first_iter, Check_inf, true>(tSrS);
                                convert_type_out(tOrP_acc, tOrP);
                            }
                        });
                    }
                } else
#endif
                {
#if defined(USE_PPU) && defined(FLASHATTENTION_QSA_FAST_TU)
                    if constexpr (GroupPrefix && ArchTag::kMinComputeCapability == 80 && !Is_FP8) {
                        flash::gemm_rs_sm80_chunk<4, false>(tOrO, tOrP, tOrV, tOsVt(_, _, _, kStages > 1 ? smem_pipe_read : 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
                    } else
#endif
                    flash::gemm_rs_sm80<PrefetchQK && !Varlen, Sm80PrefetchV>(
                        tOrO, tOrP, tOrV, tOsVt(_, _, _, kStages > 1 ? smem_pipe_read : 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
                }
            }
#else
            flash::gemm_rs_sm80(tOrO, tOrP, tOrV, tOsVt(_, _, _, kStages > 1 ? smem_pipe_read : 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (UseDecoupled) {
                if (c_ready_group > 0) {
                    __syncwarp();
                    __ppu_sched_bound();
                    __ppu_barrier_arrive(11 + smem_pipe_read, 512, 15u);
                } else if (n_block > n_block_min) {
                    flash::cp_async_wait<0>();
                    __ppu_barrier_sync(14, 128, 15u);
                    publish_ready((smem_pipe_read + 1) % kStages);
                }
            } else
#endif
            if constexpr (Is_QSA_FP8) {
                if constexpr (!Fp8PvNsplit) {
                    sync_threads();
                    if constexpr (Share_KV_Smem) { load_K_next(); }
                }
            } else {
                if constexpr (kStages > 1) { load_K_next(); }
            }
            smem_pipe_read = smem_pipe_read < kStages - 1 ? smem_pipe_read + 1 : 0;
        };
        auto apply_bitmask = [&](auto& scores, int const block) {
            if constexpr (QsaConfig::Bitmask) {
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
                if constexpr (Sm80Masked) {
                    if (!warp_any_bm) { return; }
                    constexpr uint32_t full_bm = kBlockN == 32 ? 0xFFu : 0xFFFFu;
                    // On PPU0010, CLayout maps col = (tid & 3) + 4 * k, so quad index == k.
                    constexpr int kQuads = kBlockN / 4;
                    float const ninf = -INFINITY;
                    if (scalar_bm) {
                        uint32_t const sb0 = __ppu_read_firstlane(sreg_bm0);
                        uint32_t const sb1 = __ppu_read_firstlane(sreg_bm1);
                        if ((sb0 & sb1) == full_bm) { return; }
                        Tensor rowcol = make_tensor(scores.data(), flash::convert_layout_acc_rowcol<false>(scores.layout()));
                        if (__ppu_read_firstlane(sreg_bm_split == 8 || sreg_bm_split >= 16)) {
                            uint32_t const r1 = __ppu_read_firstlane(sreg_bm_split >= 16 ? sb0 : sb1);
                            if (sb0 != full_bm) {
                                #pragma unroll
                                for (int k = 0; k < kQuads; ++k) {
                                    rowcol(_0{}, k) = ((sb0 >> k) & 1u) ? rowcol(_0{}, k) : ninf;
                                }
                            }
                            if (r1 != full_bm) {
                                #pragma unroll
                                for (int k = 0; k < kQuads; ++k) {
                                    rowcol(_1{}, k) = ((r1 >> k) & 1u) ? rowcol(_1{}, k) : ninf;
                                }
                            }
                            return;
                        }
                        int const local_m0 = (thread_idx & 31) >> 2;
                        uint32_t const lb0 = (local_m0 < sreg_bm_split) ? sb0 : sb1;
                        uint32_t const lb1 = (local_m0 + 8 < sreg_bm_split) ? sb0 : sb1;
                        #pragma unroll
                        for (int k = 0; k < kQuads; ++k) {
                            rowcol(_0{}, k) = ((lb0 >> k) & 1u) ? rowcol(_0{}, k) : ninf;
                            rowcol(_1{}, k) = ((lb1 >> k) & 1u) ? rowcol(_1{}, k) : ninf;
                        }
                        return;
                    }
                    uint32_t const b0 = prefetched_bm_bits;
                    uint32_t const b1 = prefetched_bm_bits1;
                    if (__all_sync(0xffffffffu, (b0 & b1) == full_bm)) { return; }
                    Tensor rowcol = make_tensor(scores.data(), flash::convert_layout_acc_rowcol<false>(scores.layout()));
                    #pragma unroll
                    for (int k = 0; k < kQuads; ++k) {
                        rowcol(_0{}, k) = ((b0 >> k) & 1u) ? rowcol(_0{}, k) : ninf;
                        rowcol(_1{}, k) = ((b1 >> k) & 1u) ? rowcol(_1{}, k) : ninf;
                    }
                } else
#endif
#endif
                if constexpr (Fp8MaskedM64) {
                    if (!warp_any_bm) { return; }
                    uint32_t const b0 = prefetched_bm_bits;
                    uint32_t const b1 = prefetched_bm_bits1;
                    if (__all_sync(0xffffffffu, (b0 & b1) == 0xFFFFu)) { return; }
                    uint32_t const shift = (thread_idx & 2) >> 1;
                    uint32_t lb0, lb1;
                    if (scalar_bm) {
                        int const local_m0 = (thread_idx & 31) >> 2;
                        lb0 = ((local_m0 < sreg_bm_split) ? b0 : b1) >> shift;
                        lb1 = ((local_m0 + 8 < sreg_bm_split) ? b0 : b1) >> shift;
                    } else {
                        lb0 = b0 >> shift;
                        lb1 = b1 >> shift;
                    }
                    Tensor rowcol = make_tensor(scores.data(), flash::convert_layout_acc_rowcol<false>(scores.layout()));
                    float const ninf = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        bool const k0 = ((lb0 >> (2 * k)) & 1u) != 0u;
                        bool const k1 = ((lb1 >> (2 * k)) & 1u) != 0u;
                        rowcol(_0{}, 2 * k)     = k0 ? rowcol(_0{}, 2 * k) : ninf;
                        rowcol(_0{}, 2 * k + 1) = k0 ? rowcol(_0{}, 2 * k + 1) : ninf;
                        rowcol(_1{}, 2 * k)     = k1 ? rowcol(_1{}, 2 * k) : ninf;
                        rowcol(_1{}, 2 * k + 1) = k1 ? rowcol(_1{}, 2 * k + 1) : ninf;
                    }
                } else if constexpr (kBlockN == 32) {
                    if (sreg_bm_offset < 0 && sreg_bm_offset1 < 0) { return; }
                    uint32_t const bits0 = prefetched_bm_bits;
                    uint32_t const bits1 = prefetched_bm_bits1;
                    if ((bits0 & bits1) == 0xFFu) { return; }
                    Tensor rowcol = make_tensor(scores.data(), flash::convert_layout_acc_rowcol<false>(scores.layout()));
                    uint32_t const shift = (thread_idx & 2) >> 1;
                    int const local_m0 = (thread_idx & 31) >> 2;
                    uint32_t const lb0 = ((local_m0 < sreg_bm_split) ? bits0 : bits1) >> shift;
                    uint32_t const lb1 = ((local_m0 + 8 < sreg_bm_split) ? bits0 : bits1) >> shift;
                    float const ninf = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        bool const k0 = ((lb0 >> (2 * k)) & 1u) != 0u;
                        bool const k1 = ((lb1 >> (2 * k)) & 1u) != 0u;
                        rowcol(_0{}, 2 * k)     = k0 ? rowcol(_0{}, 2 * k) : ninf;
                        rowcol(_0{}, 2 * k + 1) = k0 ? rowcol(_0{}, 2 * k + 1) : ninf;
                        rowcol(_1{}, 2 * k)     = k1 ? rowcol(_1{}, 2 * k) : ninf;
                        rowcol(_1{}, 2 * k + 1) = k1 ? rowcol(_1{}, 2 * k + 1) : ninf;
                    }
                } else if (params.qhead_per_khead_divmod.divisor == 16) {
                    if (sreg_bm_offset < 0) { return; }
                    uint32_t const bits = prefetched_bm_bits;
                    if (bits == 0xFFFFu) { return; }
                    Tensor rowcol = make_tensor(scores.data(), flash::convert_layout_acc_rowcol<false>(scores.layout()));
                    uint32_t const lbits = bits >> ((thread_idx & 2) >> 1);
                    float const ninf = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        bool const keep = ((lbits >> (2 * k)) & 1u) != 0u;
                        #pragma unroll
                        for (int mi = 0; mi < 2; ++mi) {
                            rowcol(mi, 2 * k)     = keep ? rowcol(mi, 2 * k) : ninf;
                            rowcol(mi, 2 * k + 1) = keep ? rowcol(mi, 2 * k + 1) : ninf;
                        }
                    }
                } else if constexpr (kBlockN == 64) {
                    if (!warp_any_bm) { return; }
                    auto const* masks = reinterpret_cast<uint16_t const*>(params.ptr_K_new);
                    uint32_t const b0 = bm_off0 >= 0 ? uint32_t(__ldg(masks + bm_off0 + block)) : 0xFFFFu;
                    uint32_t const b1 = bm_off1 >= 0 ? uint32_t(__ldg(masks + bm_off1 + block)) : 0xFFFFu;
                    if (__all_sync(0xffffffffu, (b0 & b1) == 0xFFFFu)) { return; }
                    Tensor rowcol = make_tensor(scores.data(), flash::convert_layout_acc_rowcol<false>(scores.layout()));
                    uint32_t const shift = (thread_idx & 2) >> 1;
                    uint32_t const lb0 = b0 >> shift;
                    uint32_t const lb1 = b1 >> shift;
                    float const ninf = -INFINITY;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        bool const k0 = ((lb0 >> (2 * k)) & 1u) != 0u;
                        bool const k1 = ((lb1 >> (2 * k)) & 1u) != 0u;
                        rowcol(_0{}, 2 * k)     = k0 ? rowcol(_0{}, 2 * k) : ninf;
                        rowcol(_0{}, 2 * k + 1) = k0 ? rowcol(_0{}, 2 * k + 1) : ninf;
                        rowcol(_1{}, 2 * k)     = k1 ? rowcol(_1{}, 2 * k) : ninf;
                        rowcol(_1{}, 2 * k + 1) = k1 ? rowcol(_1{}, 2 * k + 1) : ninf;
                    }
                }
            }
        };
        auto first_iter_mask_fn = [&](auto& tSrS, int n_block) {
            if constexpr (Is_QSA && (Is_causal || QsaConfig::DirectIndex)) {
                flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK, false, Is_QSA> topk_mask(
                    qk_thread_idx, seqlen_q, int(get<1>(params.shape_pagetable)), params.window_size_left, params.window_size_right, 0,
                    params.attention_chunk_divmod, params.qhead_per_khead_divmod);
                topk_mask.template apply<true, false, false>(tSrS, m_block, n_block);
            }
            mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
            if constexpr (QsaConfig::Bitmask) { apply_bitmask(tSrS, n_block); }
        };
        int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
            seqlen_info, m_block, n_block_min, params.window_size_left,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        auto no_mask_fn = [&](auto& tSrS, int n_block) {
            if constexpr (QsaConfig::Bitmask) { apply_bitmask(tSrS, n_block); }
        };
        EmptyGroupPrefixMaskState const empty_st{};
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
        if constexpr (GroupPrefix && !Is_FP8 && !Is_causal && !Is_local) {
            if (union_mask_base == nullptr) {
                fwd_step(n_block, first_iter_mask_fn, cute::true_type{}, cute::true_type{}, cute::false_type{}, empty_st);
                --n_block;
                #pragma unroll 1
                for (; n_block >= n_block_min_group_mask; --n_block) {
                    fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::true_type{}, cute::false_type{}, empty_st);
                }
                #pragma unroll 1
                for (; n_block >= n_block_min_before_local_mask; --n_block) {
#ifdef FLASHATTENTION_QSA_FAST_TU
                    if constexpr (ArchTag::kMinComputeCapability == 80) {
                        fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::false_type{}, VerifiedSharedTile{});
                    } else {
                        fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::false_type{}, empty_st);
                    }
#else
                    fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::false_type{}, empty_st);
#endif
                }

#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (InterleavePV) { drain_pv(cute::Int<-1>{}); }
#endif
            } else {
                auto um_st = [&]() {
#ifdef FLASHATTENTION_QSA_FAST_TU
                    if constexpr (kBlockN == 32 && (Group4PairedQK || (GroupPrefix && ArchTag::kMinComputeCapability == 80))) {
                        int const lane_col_shift = ArchTag::kMinComputeCapability >= 89 ? (qk_thread_idx & 3) * 2 : (qk_thread_idx & 3);
#else
                    if constexpr (kBlockN == 32 && Group4PairedQK) {
                        int const lane_col_shift = (qk_thread_idx & 3) * 2;
#endif
                        return GroupPrefixMaskState{lane_col_shift, 0u, 0u};
                    } else {
                        return EmptyGroupPrefixMaskState{};
                    }
                }();
                auto prefetch_um = [&](int const blk) {
#ifdef FLASHATTENTION_QSA_FAST_TU
                    if constexpr (kBlockN == 32 && (Group4PairedQK || (GroupPrefix && ArchTag::kMinComputeCapability == 80))) {
#else
                    if constexpr (kBlockN == 32 && Group4PairedQK) {
#endif
                        // Fetch the mask words needed by both score rows before QK.
                        auto const* blk_mask = reinterpret_cast<int const*>(
                            union_mask_base + int64_t(blk) * int(get<2>(params.stride_K_new)));
                        // Padded rows can read row zero because their outputs are discarded.
                        int const r0 = max(0, prefix_lengths(_0{}));
                        int const r1 = max(0, prefix_lengths(_1{}));
#if defined(USE_PPU) && defined(FLASHATTENTION_QSA_FAST_TU)
                        if constexpr (ArchTag::kMinComputeCapability == 80) {
                            if (!Group4Gqa12 && params.qhead_per_khead_divmod.divisor == 16) {
                                uint32_t const mw = __ppu_read_firstlane(uint32_t(__ldg(blk_mask + (qk_thread_idx >> 5))));
                                um_st.pref_m_lo = mw;
                                um_st.pref_m_hi = mw;
                            } else {
                                um_st.pref_m_lo = uint32_t(__ldg(blk_mask + r0));
                                um_st.pref_m_hi = uint32_t(__ldg(blk_mask + r1));
                            }
                        } else
#endif
                        if (kBlockM == 128 && !Group4Gqa12 && params.qhead_per_khead_divmod.divisor == 16) {
                            um_st.pref_m_lo = um_st.pref_m_hi = uint32_t(__ldg(blk_mask + (qk_thread_idx >> 5)));
                        } else {
                        um_st.pref_m_lo = uint32_t(__ldg(blk_mask + r0));
                        um_st.pref_m_hi = uint32_t(__ldg(blk_mask + r1));
                        }
                    }
                };
                if (first_needs_umask) { prefetch_um(n_block); }
                fwd_step(n_block, first_iter_mask_fn, cute::true_type{}, cute::true_type{}, cute::false_type{}, um_st);
                --n_block;
                int const partial_nblocks = max(n_block_min_before_local_mask, min(n_block_max, int(gp_meta & 0x7FFFFFFFu)));
                #pragma unroll 1
                for (; n_block >= partial_nblocks; --n_block) {
                    fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::false_type{}, VerifiedSharedTile{});
                }
                if (need_check_inf) {
                    #pragma unroll 1
                    for (; n_block >= n_block_min_before_local_mask; --n_block) {
                        prefetch_um(n_block);
                        fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::true_type{}, cute::true_type{}, um_st);
                    }
                } else if (Group4PairedQK && (kNWarps == 4 || (kBlockM == 128 && kNWarps == 8 && get<2>(params.stride_K_new) == 8)) && !Group4Gqa12
                           && params.qhead_per_khead_divmod.divisor == 16) {
                    // GQA16 uses four mask words per tile, one per warp.
                    // Up to 4 * 3 individual tail tokens,
                    // followed by tile padding, can touch the last two partial
                    // tiles. The remaining masks cover whole aligned quads.
                    auto const* row = reinterpret_cast<int const*>(union_mask_base) + (qk_thread_idx >> 5);
                    auto read_mask = [&](int b) { return uint32_t(__ldg(row + int64_t(b) * kNWarps)); };
                    #pragma unroll 1
                    for (; n_block >= max(n_block_min_before_local_mask, partial_nblocks - 2); --n_block) {
                        um_st.pref_m_lo = um_st.pref_m_hi = read_mask(n_block);
                        fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::true_type{}, um_st);
                    }
                    #pragma unroll 1
                    for (; n_block >= n_block_min_before_local_mask; --n_block) {
                        fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::true_type{}, QuadMask{read_mask(n_block)});
                    }
                } else {
                    #pragma unroll 1
                    for (; n_block >= n_block_min_before_local_mask; --n_block) {
                        prefetch_um(n_block);
                        fwd_step(n_block, no_mask_fn, cute::false_type{}, cute::false_type{}, cute::true_type{}, um_st);
                    }
                }

#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (InterleavePV) {
                    if (n48_pairs > 0) {
                        // Warp bands 0..1, 2..5 and 6..7 read N16 windows
                        // {1,2}, {0,1} and {0,2}. Only the outside bands
                        // read the edge-only quads packed into window 2.
                        int const warp_id = __ppu_read_firstlane(thread_idx >> 5);
                        int const first_plane = int(warp_id < 2);
                        int const last_plane = 1 + int(unsigned(warp_id - 2) >= 4u);
                        int const plane_pitch = 256 * (last_plane - first_plane);
                        Tensor localK = make_tensor(sK.data() + 2048 * first_plane, SmemLayoutK{});
                        Tensor localV = make_tensor(sV.data() + 2048 * first_plane, SmemLayoutV{});
                        auto wait_local = [&] { flash::cp_async_wait<0>(); sync_group(); };
                        wait_local();
                        // Two crossing streams form N32 pairs, followed by N16 edge slices.
                        int const lo = 0, hi = 2 * n48_pairs;
                        auto& mgr = paged_kv_manager;
                        int const shared_start = (priv_a + priv_b) * 32;
                        auto token_ids = mgr.template union_indices<true>(shared_start + 32 * (hi - 1),
                            shared_start + 32 * hi + 16 * (hi - 1));
                        mgr.template load_union_tile<true, true>(token_ids, sK(_, _, _0{}));
                        cute::cp_async_fence();
                        auto const* row_masks = reinterpret_cast<int const*>(union_mask_base)
                            + (qk_thread_idx >> 5) + (priv_a + priv_b) * 8;
                        #pragma unroll 1
                        for (int j = hi - 1; j >= lo; --j) {
                            auto const next_ids = j > lo ? mgr.template union_indices<true>(shared_start + 32 * (j - 1),
                                shared_start + 32 * hi + 16 * (j - 1)) : int2{};
                            uint32_t const side_mask = __ldg(row_masks + 8 * j);
                            uint32_t const edge_mask = __ldg(row_masks + 8 * (hi + (j >> 1)));
                            uint32_t const upper_mask = last_plane == 1 ? side_mask : edge_mask << ((1 - (j & 1)) * 16);
                            uint32_t const mask = ((side_mask >> (16 * first_plane)) & 0xffffu) | (upper_mask & 0xffff0000u);
                            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                            Tensor tSrK = thr_mma_qk.partition_fragment_B(sK(_, _, _0{}));
                            Tensor tOrV = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
                            clear(tSrS);
                            flash::gemm_sm80_group4_interleaved_qk<Element, false, true, 256, 1024, (kBlockM == 128)>(
                                tSrS, tSrQ, tSrK, sQ, localK, tiled_mma_qk, thread_idx, [&] {
                                    mgr.template load_union_tile<true, false>(token_ids, sV(_, _, _0{}));
                                    cute::cp_async_fence();
                                }, wait_local, cached_q, drain_pv, plane_pitch);
                            sync_group();
                            if (j > lo) {
                                mgr.template load_union_tile<true, true>(next_ids, sK(_, _, _0{}));
                            }
                            cute::cp_async_fence();
                            Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                            // Pair both rows by column for a single conservative rescale test;
                            // apply quad masking lazily at exp2 unless rescaling triggers.
                            float const prev_min = fminf(softmax.row_max(0), softmax.row_max(1));
                            flash::MaxOp<float> op;
                            float col_max[8];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) { col_max[i] = op(scores(0, i), scores(1, i)); }
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) { col_max[i] = op(col_max[i], col_max[i + 4]); }
                            bool const need = may_rescale(prev_min, op(op(col_max[0], col_max[1]),
                                                                  op(col_max[2], col_max[3])));
                            if (__ballot_sync(0xffffffffu, need)) {
                                apply_quad_mask(scores, mask, qk_thread_idx);
                                auto scale = softmax.template max_get_scale_skip<false, false>(tSrS);
                                if (softmax.need_rescale) { softmax.rescale_o(tOrO, scale); }
                            } else { softmax.need_rescale = false; }
                            Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
                            Tensor tOrP = make_tensor_like<Element>(tOrP_acc);

                            // Prepare the first probability fragments while V is in flight.
                            flash::prepare_interleaved_probs<-2>(tSrS, tOrP_acc, tOrP, softmax);
                            flash::cp_async_wait<1>(); sync_group();
                            flash::gemm_rs_sm80_group4_interleaved_v<Element, 7, 16, 256, 1024, false>(tOrO, tOrP, tOrV, localV, tiled_mma, [&](auto phase) {
                                if constexpr (decltype(phase)::value >= -1) {
                                    flash::prepare_interleaved_probs<decltype(phase)::value, true>(tSrS, tOrP_acc, tOrP, softmax, mask, qk_thread_idx);
                                }
                            }, pending_pv, plane_pitch);
                            token_ids = next_ids;
                        }
                    }
                    if (priv_a || priv_b) {
                        flash::cp_async_wait<0>();
                        __syncthreads();
                        auto run_private = [&] {
                            int const Side = __ppu_read_firstlane(thread_idx >> 7);
                            int const lo = Side ? priv_a : 0;
                            int const hi = Side ? priv_a + priv_b : priv_a;
                            if (lo == hi) { return; }
                            Tensor localK = make_tensor(sK.data() + 2048 * Side, SmemLayoutK{});
                            Tensor localV = make_tensor(sV.data() + 8192 * Side, SmemLayoutV{});
                            auto wait_local = [&] {
                                flash::cp_async_wait<0>();
                                __ppu_barrier_sync(4 + Side, 128, 1u);
                            };
                            auto& mgr = paged_kv_manager;
                            auto token_ids = mgr.template union_indices<false>(32 * (hi - 1));
                            mgr.template load_union_tile<false, true>(token_ids, localK(_, _, _0{}));
                            cute::cp_async_fence();
                            #pragma unroll 1
                            for (int j = hi - 1; j >= lo; --j) {
                                auto const next_ids = j > lo ? mgr.template union_indices<false>(32 * (j - 1)) : int2{};
                                auto const* row = reinterpret_cast<int const*>(union_mask_base) + (qk_thread_idx >> 5);
                                uint32_t const mask = uint32_t(__ldg(row + int64_t(j) * 8));
                                Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                                Tensor tSrK = thr_mma_qk.partition_fragment_B(sK(_, _, _0{}));
                                Tensor tOrV = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
                                clear(tSrS);
                                flash::gemm_sm80_group4_interleaved_qk<Element, false, true, 512, 1024, (kBlockM == 128)>(
                                    tSrS, tSrQ, tSrK, sQ, localK, tiled_mma_qk, thread_idx, [&] {
                                        mgr.template load_union_tile<false, false>(token_ids, localV(_, _, _0{}));
                                        cute::cp_async_fence();
                                    }, wait_local, cached_q, drain_pv);
                                Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                                // Pair the two rows by column. Only the conservative
                                // rescale predicate is shared. P, O and LSE stay independent.
                                float const prev_min = fminf(softmax.row_max(0), softmax.row_max(1));
                                flash::MaxOp<float> op;
                                float col_max[8];
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) { col_max[i] = op(scores(0,i), scores(1,i)); }
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) { col_max[i] = op(col_max[i], col_max[i+4]); }
                                bool const need = may_rescale(prev_min, op(op(col_max[0], col_max[1]),
                                                                      op(col_max[2], col_max[3])));
                                // The exact maximum still requires masked scores. The
                                // interleaved path can otherwise mask at the exponential.
                                if (__ballot_sync(0xffffffffu, need)) {
                                    apply_quad_mask(scores, mask, qk_thread_idx);
                                    auto scale = softmax.template max_get_scale_skip<false, false>(tSrS);
                                    if (softmax.need_rescale) { softmax.rescale_o(tOrO, scale); }
                                } else { softmax.need_rescale = false; }
                                Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
                                Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
                                // Each four-warp group scales its own scores before waiting
                                // for V. The next K is issued before the exponentials.
                                flash::prepare_interleaved_probs<-2>(tSrS, tOrP_acc, tOrP, softmax);
                                wait_local();
                                if (j > lo) {
                                    mgr.template load_union_tile<false, true>(next_ids, localK(_, _, _0{}));
                                    cute::cp_async_fence();
                                }
                                flash::gemm_rs_sm80_group4_interleaved_v<Element, 7, 16, 256, 512, true>(tOrO, tOrP, tOrV, localV, tiled_mma, [&](auto phase) {
                                    if constexpr (decltype(phase)::value >= -1) {
                                        flash::prepare_interleaved_probs<decltype(phase)::value, true>(tSrS, tOrP_acc, tOrP, softmax, mask, qk_thread_idx);
                                    }
                                }, pending_pv);
                                token_ids = next_ids;
                            }
                        };
                        run_private();
                        flash::cp_async_wait<0>();
                        __syncthreads();
                    }
                }
                if constexpr (InterleavePV) { drain_pv(cute::Int<-1>{}); }
#endif
            }
        } else
#endif
        {
            auto advance_block = [&] {
                if constexpr (Fp8MaskedM64) {
                    n_block = active_state.next_blk;
                    active_state.next_blk = active_state.k_next_blk;
                } else {
                    --n_block;
                }
            };
            fwd_step(n_block, first_iter_mask_fn, cute::true_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/, cute::false_type{}, empty_st);
            advance_block();
            if constexpr ((Is_causal && !Is_QSA_FP8) || Is_local) { // Separate iterations with causal or local masking
                auto mask_fn = [&](auto& tSrS, int n_block) {
                    mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
                    if constexpr (QsaConfig::Bitmask) { apply_bitmask(tSrS, n_block); }
                };
                int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
                    seqlen_info, m_block, n_block_min, params.window_size_right,
                    params.attention_chunk_divmod, params.qhead_per_khead_divmod);
                int const n_block_min_causal_loop = [&] {
                    if constexpr (DenseM64Paired && QsaConfig::Bitmask) {
                        return bm_causal_stop;
                    } else {
                        return n_block_min_causal_local_mask;
                    }
                }();
                #pragma unroll 1
                for (; n_block >= n_block_min_causal_loop; advance_block()) {
                    fwd_step(n_block, mask_fn, cute::false_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/, cute::false_type{}, empty_st);
                }
            }
#ifdef FLASHATTENTION_QSA_GROUP4_FAST
            if constexpr (GroupPrefix) {
                #pragma unroll 1
                for (; n_block >= n_block_min_group_mask; --n_block) {
                    fwd_step(n_block, no_mask_fn, cute::false_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/, cute::false_type{}, empty_st);
                }
            }
#endif
            #pragma unroll 1
            for (; n_block >= n_block_min_before_local_mask; advance_block()) {
                fwd_step(n_block, no_mask_fn, cute::false_type{} /*is_first_iter*/, cute::false_type{} /*check_inf*/, cute::false_type{}, empty_st);
            }
            // Separate masking iterations on the left for local attention
            if constexpr (Is_local) {
                auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
                #pragma unroll 1
                for (; n_block >= n_block_min; --n_block) {
                    fwd_step(n_block, local_mask_fn, cute::false_type{} /*is_first_iter*/, cute::bool_constant<Is_local>{} /*check_inf*/, cute::false_type{}, empty_st);
                }
            }
        }
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100
        if constexpr (GroupPrefix && ArchTag::kMinComputeCapability == 80 && !Is_FP8 && Q_in_regs) {
            if (n_block_min > 0 && union_mask_base != nullptr) {
                uint32_t const pm = __ppu_read_firstlane(__ldg(union_mask_base + int(get<0>(params.stride_K_new)) - 1));
                if ((pm & 0x40000000u) != 0u) {
                    int const pa = int((pm >> 8) & 255u);
                    int const pb = int((pm >> 16) & 255u);
                    int const side = __ppu_read_firstlane((thread_idx >> 6) & 1);
                    int const lo = side ? pa : 0;
                    int const hi = side ? (pa + pb) : pa;
                    flash::cp_async_wait<0>();
                    __ppu_barrier_sync(0, 128, 1u);
                    if (lo < hi) {
                        uint32_t const l_lane = uint32_t(thread_idx & 31);
                        uint32_t const l_warp = uint32_t(__ppu_read_firstlane((thread_idx >> 5) & 1));
                        uint32_t const p_base = (l_lane & 6u) * 256u
                            | ((((l_lane >> 3) + (l_lane & 2u) + ((l_lane >> 2) & 1u)) & 3u) << 4)
                            | ((l_lane & 1u) << 3);
                        uint32_t const row_off0 = (p_base ^ ((l_warp & 1u) << 3)) + (l_warp << 6);

                        Element* const smem_raw = shared_storage.tensors.mainloop.smem_priv.data();
                        Element* const k_smem = smem_raw + side * 16384;
                        Element* const v_smem = smem_raw + side * 16384 + 8192;
                        Tensor psK = make_tensor(make_smem_ptr(k_smem), SmemLayoutK{});
                        Tensor psVt = make_tensor(make_smem_ptr(v_smem), SmemLayoutVt{});
                        auto priv_tSsK = smem_thr_copy_K.partition_S(make_mix_tensor_like(make_tensor(psK.data(), make_layout(shape(psK)))))(_, _, _, _0{});
                        auto priv_tOsVt = smem_thr_copy_V.partition_S(make_mix_tensor_like(make_tensor(psVt.data(), make_layout(shape(psVt)))))(_, _, _, _0{});

                        int const pt_row = (-1 - bidb_kv_raw) >> 1;
                        int const* const pt_row_base = reinterpret_cast<int const*>(params.ptr_V_new) + int64_t(pt_row) * int64_t(get<0>(params.stride_V_new));
                        uint64_t const k_head_addr = reinterpret_cast<uint64_t>(
                            params.ptr_K + int64_t(bidh_kv) * int64_t(get<2>(params.stride_K)));
                        uint64_t const v_head_addr = reinterpret_cast<uint64_t>(
                            params.ptr_V + int64_t(bidh_kv) * int64_t(get<2>(params.stride_V)));
                        uint64_t const k_sb = uint64_t(get<0>(params.stride_K)) * sizeof(Element);
                        uint64_t const v_sb = uint64_t(get<0>(params.stride_V)) * sizeof(Element);
                        float const scale_log2 = softmax.softmax_scale_log2;

                        auto load_kv_tile = [&](int blk, uint64_t head_addr, uint64_t sb, Element* dst_smem) {
                            using Atom = cute::Copy_Atom<cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>, Element>;
                            int const l_row = (thread_idx & 63) >> 3;
                            int const l_col = (thread_idx & 7) * 8;
                            int blk_off = __ppu_read_firstlane(blk * 32);
                            asm volatile("" : "+s"(blk_off));
                            int const* const p_blk = pt_row_base + blk_off;
                            #pragma unroll
                            for (int m = 0; m < 4; ++m) {
                                int const tok = __ldg(p_blk + m * 8 + l_row);
                                Element const* const src_row = reinterpret_cast<Element const*>(head_addr + uint64_t(uint32_t(tok)) * sb);
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    cute::copy(Atom{},
                                        make_tensor(make_gmem_ptr(src_row + k * 64 + l_col), Shape<_8>{}),
                                        make_tensor(make_smem_ptr(dst_smem + row_off0 + uint32_t(m * 128 + k * 2048)), Shape<_8>{}));
                                }
                            }
                        };

                        load_kv_tile(hi - 1, k_head_addr, k_sb, k_smem);
                        cute::cp_async_fence();
                        uint32_t const* const row_mask_ptr = union_mask_base + __ppu_read_firstlane(thread_idx >> 5);
                        Tensor cS = tiled_mma_qk.get_thread_slice(qk_thread_idx).partition_C(make_identity_tensor(Shape<_64, _32>{}));
                        Tensor cols = make_tensor(cS.data(), flash::convert_layout_acc_rowcol(cS.layout()))(_0{}, _);

                        #pragma unroll 1
                        for (int j = hi - 1; j >= lo; --j) {
                            uint32_t const m_word = __ppu_read_firstlane(__ldg(row_mask_ptr + int64_t(j) * 4));
                            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
                            clear(tSrS);
                            auto tSrK = thr_mma_qk.partition_fragment_B(psK(_, _, _0{}));
                            flash::cp_async_wait<0>();
                            __ppu_barrier_sync(1 + side, 64, 1u);
                            auto pv_pref = [&] { load_kv_tile(j, v_head_addr, v_sb, v_smem); cute::cp_async_fence(); };
                            flash::gemm_sm80<true, false, false, 2, false, true>(
                                tSrS, tSrQ, tSrK, tSsQ, priv_tSsK,
                                tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, pv_pref
                            );
                            flash::cp_async_wait<0>();
                            __ppu_barrier_sync(1 + side, 64, 1u);
                            if (j - 1 >= lo) { load_kv_tile(j - 1, k_head_addr, k_sb, k_smem); }
                            cute::cp_async_fence();

                            if (m_word != 0xFFFFFFFFu) {
                                Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                                #pragma unroll
                                for (int n = 0; n < 8; ++n) {
                                    if (((m_word >> (4 * n)) & 1u) == 0u) {
                                        scores(_0{}, n) = -INFINITY;
                                        scores(_1{}, n) = -INFINITY;
                                    }
                                }
                            }
                            {
                                Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol(tSrS.layout()));
                                flash::MaxOp<float> op;
                                float const m0 = op(op(op(scores(0, 0), scores(0, 1)), op(scores(0, 2), scores(0, 3))),
                                                    op(op(scores(0, 4), scores(0, 5)), op(scores(0, 6), scores(0, 7))));
                                float const m1 = op(op(op(scores(1, 0), scores(1, 1)), op(scores(1, 2), scores(1, 3))),
                                                    op(op(scores(1, 4), scores(1, 5)), op(scores(1, 6), scores(1, 7))));
                                float const prev_min = fminf(softmax.row_max(0), softmax.row_max(1));
                                if (__ballot_sync(0xffffffffu, (prev_min - op(m0, m1)) * scale_log2 < -8.0f) != 0u) {
                                    auto sc = softmax.template max_get_scale_skip<false, true>(tSrS);
                                    if (softmax.need_rescale) { softmax.rescale_o(tOrO, sc); }
                                }
                                softmax.template online_softmax<false, true, true>(tSrS);
                            }
                            Tensor tOrP_acc = flash::convert_acc<Element, true>(tSrS);
                            auto tOrP = make_tensor(tOrP_acc.data(), make_layout(get<0>(tSrQ.layout()), get<1>(tSrS.layout()), get<2>(tSrS.layout())));
                            auto tOrV = thr_mma.partition_fragment_B(psVt(_, _, _0{}));
                            flash::gemm_rs_sm80_chunk<4, false>(tOrO, tOrP, tOrV, priv_tOsVt, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
                        }
                        flash::cp_async_wait<0>();
                    }
                    __ppu_barrier_sync(0, 128, 1u);
                }
            }
        }
#endif
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
        if constexpr (UseDecoupled) {
            if (c_ready_group == 0) {
                int const total_tiles = n_block_max - n_block_min;
                for (int step = std::max(0, total_tiles - kStages); step < total_tiles; ++step) {
                    __ppu_barrier_sync(11 + step % kStages, 512, 15u);
                }
            }
        }
#endif
        int descale_bidb = bidb;
        if constexpr (Is_FP8 && !AppendKV && (Is_QSA || QsaConfig::SingleTile)) {
            if (params.seqlens_rotary != nullptr) {
                int const row0 = params.cu_seqlens_q ? __ldg(params.cu_seqlens_q + bidb) : bidb;
                descale_bidb = __ldg(params.seqlens_rotary + row0);
            }
        }
        float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[descale_bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
        Tensor scores_scale = softmax_finalize_dispatch(v_descale);
#if defined(USE_PPU) && USE_AIU
        if constexpr (Fp8PvNsplit) {
            // all-gather the final per-row scales through the K buffer,
            // then rescale the N-split O accumulator.
            char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data());
            float* scale_ptr = reinterpret_cast<float*>(bcast_base + kBlockM * kBlockN);
            softmax.write_scales_to_smem(scale_ptr, warp_idx, scores_scale);
            sync_threads();
            flash::rescale_o_nsplit(tOrO, scale_ptr);
        } else
#endif
        {
            softmax.rescale_o(tOrO, scores_scale);
        }
        if constexpr (Fp8VDirect) {
            // Fp8VDirect: undo the lane-local part of pi_n (d1<->d4, d3<->d6).
            // The remaining cross-lane part is resolved by the epilogue
            // through TiledMmaOPerm's permuted CLayout.
            flash::permute_output_fp8(tOrO);
        }
        return true;
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_QSA_FP8)
        }
#endif
    }

#if defined(USE_PPU) && USE_AIU
    template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4,
              typename TiledMma_, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB>
    CUTLASS_DEVICE static void
    gemm_sm80_hd128_team(Tensor0& acc, Tensor1& tCrA, Tensor2& tCrB, Tensor3 const& tCsA, Tensor4 const& tCsB,
                         TiledMma_ tiled_mma, TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                         ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
        cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i + 1 < size<2>(tCrA)) {
                cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
                cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
            __ppu_sched_bound();
        }
    }

#ifdef FLASHATTENTION_ENABLE_HD128_SOFTMAX_SKIP
    template<int N, class Get, class Op>
    CUTLASS_DEVICE static float hd128_reduce(Get get_value, Op op) {
        if constexpr (N == 1) { return get_value(0); }
        else {
            return op(hd128_reduce<N / 2>(get_value, op),
                      hd128_reduce<N / 2>([&](int i) { return get_value(i + N / 2); }, op));
        }
    }
#endif

    template <typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma_hd128_team(Params const& params, FrgTensorO& output, Softmax& softmax, int tid,
                   SeqlenInfo_t const& lengths, cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
                   SharedStorage& storage, int team, int partner_m, bool odd_head) {
        static_assert(kBlockM == 128 && kBlockN == 64 && kHeadDim == 128 && NumMmaThreads == 128);
        int const m = get<0>(block_coord), head = get<1>(block_coord), batch = get<2>(block_coord);
        int const sq = lengths.seqlen_q, sk = lengths.seqlen_k;
        int const kv_head = params.qhead_per_khead_divmod.divide(head);
        int const warp = __ppu_read_firstlane((threadIdx.x / 32) & 3);
        int const first = 8 + 2 * (team & 1);
        auto const range = BlockMN_t::get_n_block_min_max(lengths, m, batch, 0, 1, params.window_size_left,
            params.window_size_right, params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        int const n_min = Is_local ? get<0>(range) : 0;
        int const n_max = get<1>(range);
        int const n_tiles = Is_local ? std::max(0, n_max - n_min) : n_max;
        if (n_tiles <= 0) { return false; }
        int partner_n_tiles = n_tiles;
        if (odd_head) {
            if (partner_m < 0 || partner_m * kBlockM >= sq) {
                partner_n_tiles = 0;
            } else {
                auto const prange = BlockMN_t::get_n_block_min_max(lengths, partner_m, batch, 0, 1,
                    params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
                    params.qhead_per_khead_divmod);
                int const pmin = Is_local ? get<0>(prange) : 0;
                partner_n_tiles = std::max(0, get<1>(prange) - pmin);
            }
        }
        bool const sync_partner = !odd_head || (partner_n_tiles > 0);

        Tensor sQ = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});
        Tensor sVt = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
        int const batch_q = Varlen && params.cu_seqlens_q ? 0 : batch;
        int const batch_k = Varlen && params.cu_seqlens_k ? 0 : batch;
        Tensor q = make_tensor(make_gmem_ptr(params.ptr_Q + lengths.offset_q * get<0>(params.stride_Q)),
                               params.shape_Q_packed, params.stride_Q_packed)(_, _, head, batch_q);
        Tensor gQ = local_tile(make_mix_tensor_like(q), select<0, 2>(TileShape_MNK{}), make_coord(m, _0{}));

        GmemTiledCopyQ copy_q;
        copy_q.desc_.init(nullptr, sq, kHeadDim, get<0>(params.stride_Q));
        auto gQ_copy = copy_q.get_thread_slice(tid);

        // For PagedKV (16-row AIU stripes), four stacked 16x64 swizzled stripes in sK/sV
        // have the EXACT same TSM byte layout as a single 64x64 swizzled cube (8-row swizzle period),
        // so QK and PV reuse the exact same PPU0015_TSM_LD_SWZL path.
        using GmemCopyStructPaged = PPU0015_AIU_LOAD<cute::C<16 * kBlockKGmem * sizeof(Element) * 8>, Element, false, 16, kBlockKGmem>;
        using GmemTiledCopyPaged = decltype(make_tiled_copy(
            Copy_Atom<GmemCopyStructPaged, Element>{},
            Layout<Shape<_1, _1>, Stride<_1, _1>>{},
            Layout<Shape<_16, Int<kBlockKGmem>>>{}));
        std::conditional_t<PagedKV, GmemTiledCopyPaged, GmemTiledCopyKV> copy_k, copy_v;
        if constexpr (PagedKV) {
            copy_k.desc_.init(nullptr, 16, kHeadDim, get<0>(params.stride_K));
            copy_v.desc_.init(nullptr, 16, kHeadDimV, get<0>(params.stride_V));
        } else {
            copy_k.desc_.init(nullptr, sk, kHeadDim, get<0>(params.stride_K));
            copy_v.desc_.init(nullptr, sk, kHeadDim, get<0>(params.stride_V));
        }
        auto tKsK_p = copy_k.get_thread_slice(PagedKV ? warp * 32 : tid).partition_D(sK(_, _, _0{}));
        auto tVsV_p = copy_v.get_thread_slice(PagedKV ? warp * 32 : tid).partition_D(sV(_, _, _0{}));
        Element const* k_base_p = PagedKV ? (params.ptr_K + int64_t(kv_head) * get<2>(params.stride_K)) : nullptr;
        Element const* v_base_p = PagedKV ? (params.ptr_V + int64_t(kv_head) * get<2>(params.stride_V)) : nullptr;
        int64_t const k_page_stride = get<3>(params.stride_K);
        int64_t const v_page_stride = get<3>(params.stride_V);
        int64_t const k_row_stride = get<0>(params.stride_K);
        int64_t const v_row_stride = get<0>(params.stride_V);
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
        int const* page_table_b = PagedKV ? (params.ptr_pagetable + batch * get<0>(params.stride_pagetable)) : nullptr;
#else
        static_assert(!PagedKV, "HD128 paged team does not support FA3_HLLM_USE_ADDR");
        int const* page_table_b = nullptr;
#endif
        int cur_page = 0, cur_page_off = 0;

        auto load_k = [&](int n) {
            if constexpr (PagedKV) {
                int const token = n * kBlockN + warp * 16;
                int const page_idx = params.page_size_divmod.divmod(cur_page_off, token);
                cur_page = __ld_smem(&page_table_b[page_idx]);
                Element const* k_ptr = k_base_p + int64_t(cur_page) * k_page_stride + int64_t(cur_page_off) * k_row_stride;
                Tensor mK_cur = make_tensor(make_gmem_ptr(k_ptr), make_shape(Int<16>{}, Int<kHeadDim>{}), make_stride(k_row_stride, _1{}));
                Tensor mK_cur_copy = cute::tiled_divide(make_mix_tensor_like(mK_cur), Shape<_16, Int<kBlockKGmem>>{})(_, _0{}, _);
                cute::copy(copy_k, mK_cur_copy, tKsK_p(_, warp, _));
            } else {
                if (warp == 0) {
                    Tensor k_d = make_tensor(make_gmem_ptr(params.ptr_K + lengths.offset_k * get<0>(params.stride_K)),
                                             params.shape_K, params.stride_K)(_, _, kv_head, batch_k);
                    Tensor gK = local_tile(make_mix_tensor_like(k_d), select<1, 2>(TileShape_MNK{}), make_coord(n, _0{}));
                    cute::copy(copy_k, copy_k.get_thread_slice(tid).partition_S(gK), tKsK_p);
                }
            }
        };
        auto load_v = [&](int n) {
            if constexpr (PagedKV) {
                Element const* v_ptr = v_base_p + int64_t(cur_page) * v_page_stride + int64_t(cur_page_off) * v_row_stride;
                Tensor mV_cur = make_tensor(make_gmem_ptr(v_ptr), make_shape(Int<16>{}, Int<kHeadDimV>{}), make_stride(v_row_stride, _1{}));
                Tensor mV_cur_copy = cute::tiled_divide(make_mix_tensor_like(mV_cur), Shape<_16, Int<kBlockKGmem>>{})(_, _0{}, _);
                cute::copy(copy_v, mV_cur_copy, tVsV_p(_, warp, _));
            } else {
                if (warp == 0) {
                    Tensor v_d = make_tensor(make_gmem_ptr(params.ptr_V + lengths.offset_k * get<0>(params.stride_V)),
                                             params.shape_K, params.stride_V)(_, _, kv_head, batch_k);
                    Tensor gV = local_tile(make_mix_tensor_like(v_d), select<2, 1>(TileShape_MNK_PV{}), make_coord(n, _0{}));
                    cute::copy(copy_v, copy_v.get_thread_slice(tid).partition_S(gV), tVsV_p);
                }
            }
        };
        if (warp == 0) { cute::copy(copy_q, gQ_copy.partition_S(gQ), gQ_copy.partition_D(sQ)); }
        cute::cp_async_fence();
        if constexpr (PagedKV) {
            // Branchless prologue for the first (highest-index) K/V tile:
            // If tok0 >= sk, clamp to token 0 (always a valid allocated page) with dim_h = min(16, sk),
            // so AIU loads finite values and hardware zero-pads any remaining rows without any branch or SMEM clear loop!
            int const tok0 = (n_max - 1) * kBlockN + warp * 16;
            bool const in_bounds = tok0 < sk;
            int const tok_safe = in_bounds ? tok0 : 0;
            int const page_idx0 = params.page_size_divmod.divmod(cur_page_off, tok_safe);
            cur_page = __ld_smem(&page_table_b[page_idx0]);
            Element const* k_ptr0 = k_base_p + int64_t(cur_page) * k_page_stride + int64_t(cur_page_off) * k_row_stride;
            Tensor mK_cur0 = make_tensor(make_gmem_ptr(k_ptr0), make_shape(Int<16>{}, Int<kHeadDim>{}), make_stride(k_row_stride, _1{}));
            cute::copy(copy_k, cute::tiled_divide(make_mix_tensor_like(mK_cur0), Shape<_16, Int<kBlockKGmem>>{})(_, _0{}, _), tKsK_p(_, warp, _));
            cute::cp_async_fence();
            copy_v.desc_.dim_h = in_bounds ? std::min(16, sk - tok0) : std::min(16, sk);
            load_v(n_max - 1);
            copy_v.desc_.dim_h = 16;
            cute::cp_async_fence();
        } else {
            load_k(n_max - 1);
            cute::cp_async_fence();
            load_v(n_max - 1);
            cute::cp_async_fence();
        }

        TiledMma tiled_mma;
        auto thr = tiled_mma.get_slice(tid);
        using QLoad = PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, false, 1>;
        using KLoad = PPU0015_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, true, false, kHeadDim / kBlockKGmem>;
        auto q_copy = make_tiled_copy_A(Copy_Atom<QLoad, Element>{}, tiled_mma);
        auto k_copy = make_tiled_copy_B(Copy_Atom<KLoad, Element>{}, tiled_mma);
        auto q_slice = q_copy.get_thread_slice(warp * 32);
        auto k_slice = k_copy.get_thread_slice(warp * 32);
        Tensor tQsQ = q_slice.partition_S(make_mix_tensor_like(sQ));
        Tensor tKs = k_slice.partition_S(make_mix_tensor_like(sK));
        Tensor q_frag = thr.partition_fragment_A(sQ);
        Tensor k_frag = thr.partition_fragment_B(sK(_, _, _0{}));
        Tensor v_frag = thr.partition_fragment_B(sVt(_, _, _0{}));
        Tensor scores = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
        Tensor p_frag = make_tensor_like<Element>(make_tensor(scores.data(), convert_layout_acc_Aregs<TiledMma>(scores.layout())));
        auto qk = [&] {
            clear(scores);
            gemm_sm80_hd128_team(scores, q_frag, k_frag, tQsQ, tKs(_, _, _, 0),
                tiled_mma, q_copy, k_copy, q_slice, k_slice);
        };
        using VLoad = PPU0015_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, true, true, kHeadDimV / kBlockKGmem>;
        auto v_copy = make_tiled_copy_B(Copy_Atom<VLoad, Element>{}, tiled_mma);
        auto v_slice = v_copy.get_thread_slice(warp * 32);
        Tensor tVs = v_slice.partition_S(make_mix_tensor_like(sVt));
        auto pv = [&] {
            // Let the compiler schedule V TSM->VReg loads generally across all shapes/dtypes.
            flash::gemm_rs_sm80(output, p_frag, v_frag, tVs(_, _, _, 0), tiled_mma, v_copy, v_slice);
        };

        auto convert_p = [&] {
            Tensor probs = make_tensor(scores.data(), convert_layout_acc_Aregs<TiledMma>(scores.layout()));
            convert_type_out(probs, p_frag);
        };
#ifdef FLASHATTENTION_ENABLE_HD128_SOFTMAX_SKIP
        auto exact_skip_softmax = [&] {
            // Speculatively reuse row_max on unmasked interior tiles without a pre-max reduction.
            // Check per-thread row sum <= 256 (= 2^8): since all terms are >= 0, sum <= 256 guarantees
            // every element satisfies z <= 8.0, so rescaling cannot trigger. On the rare fallback,
            // compute the exact warp-reduced max_x and only update/rescale when max_x > 8.0f (or
            // old_max == -INFINITY), matching Softmax::max_get_scale_skip for both BF16 and FP16.
            Tensor x = make_tensor(scores.data(), convert_layout_acc_rowcol(scores.layout()));
            constexpr int Rows = decltype(size<0>(x))::value, Cols = decltype(size<1>(x))::value;
            constexpr int Parts = decltype(size<2>(p_frag))::value;
            constexpr int Width = Cols / Parts;
            static_assert(Cols % Parts == 0 && Width % 2 == 0);
            float const scale = softmax.softmax_scale_log2;
            float offsets[Rows], shifted[Rows], sums[Rows];
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                offsets[row] = softmax.row_max(row) == -INFINITY ? 0.f : softmax.row_max(row) * scale;
                #pragma unroll
                for (int col = 0; col < Cols; ++col) { x(row, col) = __fmaf_rn(x(row, col), scale, -offsets[row]); }
            }
            auto p_frag_rc = make_tensor(p_frag.data(),
                make_layout(make_layout(get<0, 1>(p_frag.layout()), get<1>(p_frag.layout())),
                            make_layout(get<0, 0>(p_frag.layout()), get<0, 2>(p_frag.layout())),
                            get<2>(p_frag.layout())));
            auto probabilities = [&](auto rare) {
                cutlass::NumericArrayConverter<Element, float, 2> cvt2;
                #pragma unroll
                for (int row = 0; row < Rows; ++row) { sums[row] = 0.f; }
                #pragma unroll
                for (int k = 0; k < Parts; ++k) {
                    #pragma unroll
                    for (int row = 0; row < Rows; ++row) {
                        float p_row[Width];
                        #pragma unroll
                        for (int col = 0; col < Width; ++col) {
                            float const z = x(row, k * Width + col);
                            if constexpr (decltype(rare)::value) { p_row[col] = exp2f(z - shifted[row]); }
                            else { p_row[col] = exp2f(z); }
                        }
                        #pragma unroll
                        for (int pair = 0; pair < Width / 2; ++pair) {
                            cutlass::Array<float, 2> src2;
                            src2[0] = p_row[2 * pair];
                            src2[1] = p_row[2 * pair + 1];
                            *reinterpret_cast<cutlass::Array<Element, 2>*>(&p_frag_rc(row, 2 * pair, k)) = cvt2(src2);
                        }
                        sums[row] += hd128_reduce<Width>([&](int i) { return p_row[i]; }, SumOp<float>{});
                    }
                }
                bool maybe = false;
                #pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    maybe |= !(sums[row] <= 256.f) || (softmax.row_max(row) == -INFINITY);
                }
                return maybe;
            };
            if (__builtin_expect(__ballot_sync(0xffffffff, probabilities(false_type{})) != 0, 0)) {
                __ppu_sched_bound();
                typename Softmax::TensorT scales;
                MaxOp<float> max_op;
                bool need = false;
                #pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    float local = hd128_reduce<Cols>([&](int col) { return x(row, col); }, MaxOp<float>{});
                    float max_x = Allreduce<4>::run(local, max_op);
                    shifted[row] = max_x;
                    need |= (softmax.row_max(row) == -INFINITY) || (max_x > 8.0f);
                }
                if (need) {
                    #pragma unroll
                    for (int row = 0; row < Rows; ++row) {
                        float const old_max = softmax.row_max(row);
                        float const max_x = shifted[row];
                        float const new_max = old_max == -INFINITY ? (max_x / scale) : fmaxf(old_max, (max_x + offsets[row]) / scale);
                        float const cur_safe = new_max == -INFINITY ? 0.f : new_max;
                        scales(row) = old_max == -INFINITY ? 0.f : (new_max > old_max ? exp2f((old_max - cur_safe) * scale) : 1.f);
                        shifted[row] = new_max > old_max ? (cur_safe * scale - offsets[row]) : 0.f;
                        softmax.row_max(row) = new_max;
                        softmax.row_sum(row) = __fmul_rn(softmax.row_sum(row), scales(row));
                    }
                    softmax.rescale_o(output, scales);
                    probabilities(true_type{});
                }
            }
            #pragma unroll
            for (int row = 0; row < Rows; ++row) { softmax.row_sum(row) += sums[row]; }
        };
#endif
        // Teams t and t^2 share tensor units. Their MMA and softmax phases alternate.
        auto sync = [&] { __ppu_barrier_sync(4 + team, NumMmaThreads, 1); };
        auto begin = [&](int phase) {
            if (sync_partner && (team >= 2 || phase > 0)) { __ppu_barrier_sync(first + (team >= 2), 2 * NumMmaThreads, 0); }
        };
        auto end = [&](int phase) {
            if (sync_partner && (team < 2 || phase < n_tiles)) { __ppu_barrier_arrive(first + (team < 2), 2 * NumMmaThreads, 0); }
        };
        int n = n_max - 1;
        clear(output);
        begin(0);
        flash::cp_async_wait<1>();
        sync();
        qk();
        sync();
        if (n > n_min) { load_k(n - 1); }
        cute::cp_async_fence();
        end(0);
        flash::Mask<kBlockM, kBlockN, false, TiledMma> mask(
            tid, sq, sk, params.window_size_left, params.window_size_right, 0,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        auto apply_mask = [&](int n_block) {
            if constexpr (Is_local) {
                Tensor cS = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{});
                Tensor tScS = thr.partition_C(cS);
                Tensor t0ScS = tiled_mma.get_slice(_0{}).partition_C(cS);
                Tensor tScS_rc = make_tensor(tScS.data(), convert_layout_acc_rowcol(tScS.layout()));
                Tensor t0ScS_rc = make_tensor(t0ScS.data(), convert_layout_acc_rowcol(t0ScS.layout()));
                Tensor scores_rc = make_tensor(scores.data(), convert_layout_acc_rowcol(scores.layout()));
                int const col_off = get<1>(tScS_rc(_0{}, _0{}));
                int const sk_lim = sk - n_block * kBlockN - col_off;
                int const base = 1 + sk_lim - sq;
                #pragma unroll
                for (int r = 0; r < size<0>(scores_rc); ++r) {
                    int const row = get<0>(tScS_rc(r, _0{})) + m * kBlockM;
                    int const lim_r = __viaddmin_s32(row, base + params.window_size_right, sk_lim);
                    int const lim_l = row + base - 1 - params.window_size_left;
                    #pragma unroll
                    for (int c = 0; c < size<1>(scores_rc); ++c) {
                        int const col = int(get<1>(t0ScS_rc(r, c)));
                        if (col >= lim_r || col < lim_l) { scores_rc(r, c) = -INFINITY; }
                    }
                }
            } else {
                mask.template apply<true, Is_causal, false>(scores, m, n_block);
            }
        };
        apply_mask(n);
        softmax.template max_get_scale_skip<true, true>(scores);
        softmax.template online_softmax<true, true>(scores);
        convert_p();
        int const masked_right = !(Is_causal || Is_local) ? n_max : BlockMN_t::get_n_block_min_causal_local_mask(
            lengths, m, n_min, params.window_size_right, params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        int const masked_left = !Is_local ? n_min : BlockMN_t::get_n_block_min_before_local_mask(
            lengths, m, n_min, params.window_size_left, params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        CUTLASS_PRAGMA_NO_UNROLL
        for (--n; n >= n_min; --n) {
            int const phase = n_max - 1 - n;
            flash::cp_async_wait<1>();
            begin(phase);
            if constexpr (!PagedKV) {
                // Without a partner, no phase barrier publishes warp 0's V
                // load to the other three warps before they read the tile.
                if (!sync_partner) { sync(); }
            }
            pv();
            flash::cp_async_wait<0>();
            sync();
            load_v(n);
            cute::cp_async_fence();
            qk();
            sync();
            if (n > n_min) { load_k(n - 1); }
            cute::cp_async_fence();
            end(phase);
            if constexpr (Is_causal || Is_local) {
                if (n >= masked_right || (Is_local && n < masked_left)) {
                    apply_mask(n);
                    auto scales = softmax.template max_get_scale<false, true>(scores);
                    softmax.template online_softmax<false, true>(scores);
                    softmax.rescale_o(output, scales);
                    convert_p();
                    continue;
                }
            }
#ifdef FLASHATTENTION_ENABLE_HD128_SOFTMAX_SKIP
            exact_skip_softmax();
#else
            auto scales = softmax.template max_get_scale_skip<false, true>(scores);
            softmax.template online_softmax<false, true>(scores);
            if (softmax.need_rescale) { softmax.rescale_o(output, scales); }
            convert_p();
#endif
        }
        begin(n_tiles);
        flash::cp_async_wait<1>();
        sync();
        pv();
        end(n_tiles);
        if (odd_head) {
            if (sync_partner && n_tiles < partner_n_tiles) {
                if (team < 2) {
                    for (int p = n_tiles + 1; p <= partner_n_tiles; ++p) {
                        __ppu_barrier_sync(first, 2 * NumMmaThreads, 0);
                        __ppu_barrier_arrive(first + 1, 2 * NumMmaThreads, 0);
                    }
                } else {
                    for (int p = n_tiles; p < partner_n_tiles; ++p) {
                        __ppu_barrier_arrive(first, 2 * NumMmaThreads, 0);
                        __ppu_barrier_sync(first + 1, 2 * NumMmaThreads, 0);
                    }
                }
            }
        }
        softmax.rescale_o(output, softmax.finalize());
        return true;
    }
#endif

    template <typename SharedStorage>
    CUTLASS_DEVICE bool
    store_kv_new(Params const& params,
                 int const thread_idx,
                 SharedStorage &shared_storage,
                 SeqlenInfo_t const& seqlen_info,
                 cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord
    ) {
        static_assert(!(Is_QSA && AppendKV), "QSA mode does not support KV append");
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        auto n_block_new_min_max = BlockMN_t::get_n_block_k_new_min_max(
            seqlen_info, m_block, bidb, split_idx, params.num_splits,
            params.window_size_left, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);
        int const n_block_new_min = get<0>(n_block_new_min_max);
        int const n_block_new_max = get<1>(n_block_new_min_max);
        if (n_block_new_max <= n_block_new_min) { return false; }

        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});

        int const bidh_kv = !PackGQA ? params.qhead_per_khead_divmod.divide(bidh) : bidh;
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];

        bool const is_varlen_k_new = Varlen && params.cu_seqlens_k_new;
        Tensor mKnew = make_tensor(make_gmem_ptr(params.ptr_K_new), params.shape_K_new, params.stride_K_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);
        auto shape_Vnew = make_shape(get<0>(params.shape_K_new), params.headdim_v, get<2>(params.shape_K_new), get<3>(params.shape_K_new));
        Tensor mVnew = make_tensor(make_gmem_ptr(params.ptr_V_new), shape_Vnew, params.stride_V_new)(_, _, bidh_kv, !is_varlen_k_new ? bidb : 0);

        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        auto shape_V = make_shape(get<0>(params.shape_K), params.headdim_v, get<2>(params.shape_K), get<3>(params.shape_K));
        Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);

        Tensor gKnew = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mKnew), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        Tensor gVnew = local_tile(domain_offset(make_coord(seqlen_info.offset_k_new, _0{}), mVnew), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K, _)
        int const offset_k = seqlen_info.offset_k + seqlen_info.seqlen_k_og;
        Tensor gK = local_tile(domain_offset(make_coord(offset_k, _0{}), mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        Tensor gV = local_tile(domain_offset(make_coord(offset_k, _0{}), mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K, _)

        static constexpr int kBlockN = get<1>(TileShape_MNK{});
        static constexpr int kHeadDim = get<2>(TileShape_MNK{});
        int const seqlen_k_new = seqlen_info.seqlen_k_new;
#ifndef FA3_HLLM_BUILD
        using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element>;
#else
        // add FixedPosition option can reduce register used by cos/sin tensor, and has better performance
        // FixedPosition is already added in rope_q, and rope of q and k is all same in known models.
        using Rotary_t = Rotary<kBlockN, kHeadDim, NumMmaThreads, Element, !(Is_causal || Is_local) /*FixedPosition*/>;
#endif
        Rotary_t rotary(params.ptr_rotary_cos, params.shape_rotary, params.stride_rotary_cos,
                        params.ptr_rotary_sin, params.stride_rotary_sin,
                        params.is_rotary_interleaved, thread_idx, seqlen_k_new,
#ifndef FA3_HLLM_BUILD
                        seqlen_info.seqlen_rotary);
#else
                        seqlen_info.seqlen_rotary + seqlen_info.mrope_delta);
#endif

        using PagedKVManager_t = PagedKVManager<get<1>(TileShape_MNK{}), get<2>(TileShape_MNK{}), get<1>(TileShape_MNK_PV{}), NumMmaThreads, Element, true /*KV_Same_Iter*/, 2 /*LoadsPerRow_LB*/>;
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            params.ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod,
            params.page_size_divmod /*blockN_per_page_size_divmod, not used since we don't use TMA*/,
            bidb_kv, bidh_kv, thread_idx, seqlen_k_new, offset_k,
            // passing offset_k instead of leftpad_k will move the PageTable pointer to the right position
            0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/
        );

        static_assert(std::is_same_v<GmemLayoutAtomAppend, typename Rotary_t::LayoutAtom>);
        static_assert(!PagedKV || std::is_same_v<GmemLayoutAtomAppend, typename PagedKVManager_t::GmemLayoutAtomKVCpAsync>);
        GmemTiledCopyQKV gmem_tiled_copy_kv_g2s;
        auto gmem_thr_copy_kv_g2s = gmem_tiled_copy_kv_g2s.get_thread_slice(thread_idx);
        auto gmem_thr0_copy_kv_g2s = gmem_tiled_copy_kv_g2s.get_thread_slice(_0{});  // Only for index calculation
        GmemTiledCopyAppendKV gmem_tiled_copy_kv_s2g;
        auto gmem_thr_copy_kv_s2g = gmem_tiled_copy_kv_s2g.get_thread_slice(thread_idx);
        auto gmem_thr0_copy_kv_s2g = gmem_tiled_copy_kv_s2g.get_thread_slice(_0{});  // Only for index calculation
        Tensor tKgKnew = gmem_thr_copy_kv_g2s.partition_S(gKnew);
        Tensor tKsKg2s = gmem_thr_copy_kv_g2s.partition_S(sK);
        Tensor tKsKs2g = gmem_thr_copy_kv_s2g.partition_S(sK);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tKgK = gmem_thr_copy_kv_s2g.partition_D(gK);
        Tensor tVgVnew = gmem_thr_copy_kv_g2s.partition_S(gVnew);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tVsVg2s = gmem_thr_copy_kv_g2s.partition_S(sV);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tVsVs2g = gmem_thr_copy_kv_s2g.partition_S(sV);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tVgV = gmem_thr_copy_kv_s2g.partition_D(gV);
        Tensor cK = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcKg2s = gmem_thr_copy_kv_g2s.partition_D(cK);
        Tensor t0KcKg2s = gmem_thr0_copy_kv_g2s.partition_D(cK);
        Tensor tKpKg2s = make_tensor<bool>(make_shape(size<2>(tKsKg2s)));
        Tensor tKcKs2g = gmem_thr_copy_kv_s2g.partition_D(cK);
        Tensor t0KcKs2g = gmem_thr0_copy_kv_s2g.partition_D(cK);
        Tensor tKpKs2g = make_tensor<bool>(make_shape(size<2>(tKsKs2g)));
        #pragma unroll
        for (int k = 0; k < size(tKpKg2s); ++k) { tKpKg2s(k) = get<1>(tKcKg2s(_0{}, _0{}, k)) < get<1>(params.shape_K); }
        #pragma unroll
        for (int k = 0; k < size(tKpKs2g); ++k) { tKpKs2g(k) = get<1>(tKcKs2g(_0{}, _0{}, k)) < get<1>(params.shape_K); }
        Tensor cV = cute::make_identity_tensor(select<2, 1>(TileShape_MNK_PV{}));  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tVcVg2s = gmem_thr_copy_kv_g2s.partition_D(cV);
        Tensor t0VcVg2s = gmem_thr0_copy_kv_g2s.partition_D(cV);
        Tensor tVpVg2s = make_tensor<bool>(make_shape(size<2>(tVsVg2s)));
        Tensor tVcVs2g = gmem_thr_copy_kv_s2g.partition_D(cV);
        Tensor t0VcVs2g = gmem_thr0_copy_kv_s2g.partition_D(cV);
        Tensor tVpVs2g = make_tensor<bool>(make_shape(size<2>(tVsVs2g)));
        #pragma unroll
        for (int k = 0; k < size(tVpVg2s); ++k) { tVpVg2s(k) = get<1>(tVcVg2s(_0{}, _0{}, k)) < get<1>(shape_V); }
        #pragma unroll
        for (int k = 0; k < size(tVpVs2g); ++k) { tVpVs2g(k) = get<1>(tVcVs2g(_0{}, _0{}, k)) < get<1>(shape_V); }

        auto load_K_new = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
            static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
            static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
            Tensor tKsK_cur = tKsKg2s(_, _, _, smem_pipe_write);
            int const seqlenk_row_limit = -int(get<0>(tKcKg2s(_0{}, _0{}, _0{}))) + (EvenN
                ? seqlen_k_new - n_block * kBlockN
                : (!Seqlenk_mask ? kBlockN : std::min(seqlen_k_new - n_block * kBlockN, kBlockN)));
            // We don't need to clear the sK smem tiles since we won't write them out
            flash::copy</*Is_even_MN=*/!Seqlenk_mask && EvenN, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/true>(
                gmem_tiled_copy_kv_g2s, tKgKnew(_, _, _, n_block), tKsK_cur, t0KcKg2s, tKpKg2s, seqlenk_row_limit);
        };

        auto load_V_new = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
            static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
            static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
            Tensor tVsV_cur = tVsVg2s(_, _, _, smem_pipe_write);
            int const seqlenk_row_limit = -int(get<0>(tVcVg2s(_0{}, _0{}, _0{}))) + (EvenN
                ? seqlen_k_new - n_block * kBlockN
                : (!Seqlenk_mask ? kBlockN : std::min(seqlen_k_new - n_block * kBlockN, kBlockN)));
            // We don't need to clear the sV smem tiles since we won't write them out
            flash::copy</*Is_even_MN=*/!Seqlenk_mask && EvenN, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/true>(
                gmem_tiled_copy_kv_g2s, tVgVnew(_, _, _, n_block), tVsV_cur, t0VcVg2s, tVpVg2s, seqlenk_row_limit);
        };

        auto store_K = [&] (int const n_block, int const smem_pipe_read) {
            int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
            if (get<1>(params.shape_rotary) <= 0) {
                Tensor tKsK_cur = tKsKs2g(_, _, _, smem_pipe_read);
                if constexpr (!PagedKV) {
                    Tensor tKgK_cur = tKgK(_, _, _, n_block);
                    // Clear_OOB_K must be false since we don't want to write zeros to gmem
                    flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                        gmem_tiled_copy_kv_s2g, tKsK_cur, tKgK_cur, tKcKs2g, tKpKs2g, std::min(seqlen_k_new - n_block * kBlockN, kBlockN)
                    );
                } else {
                    paged_kv_manager.store_K(n_block, tKsK_cur);
                }
            } else {
                Tensor gK_cur = gK(_, _, n_block);
                auto tPrKPtr = cute::conditional_return<PagedKV>(paged_kv_manager.compute_K_ptr(), nullptr);
                if (params.is_rotary_interleaved) {
                    auto [tRrCos, tRrSin] = rotary.template load_cos_sin<true /*kInterleaved*/>(n_block);
                    rotary.template apply_K_interleaved<PagedKV>(sK(_, _, smem_pipe_read), gK_cur, tKpKs2g, tRrCos, tRrSin, tPrKPtr, n_block);
                } else {
                    auto [tRrCosCont, tRrSinCont] = rotary.template load_cos_sin<false /*kInterleaved*/>(n_block);
                    rotary.template apply_K_contiguous<PagedKV>(sK(_, _, smem_pipe_read), gK_cur, tKpKs2g, tRrCosCont, tRrSinCont, tPrKPtr, n_block, get<1>(params.shape_K));
                }
            }
        };

        auto store_V = [&] (int const n_block, int const smem_pipe_read) {
            int const n_limit = std::min(seqlen_k_new - n_block * kBlockN, kBlockN);
            Tensor tVsV_cur = tVsVs2g(_, _, _, smem_pipe_read);
            if constexpr (!PagedKV) {
                Tensor tVgV_cur = tVgV(_, _, _, n_block);
                // Clear_OOB_K must be false since we don't want to write zeros to gmem
                flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                    gmem_tiled_copy_kv_s2g, tVsV_cur, tVgV_cur, tVcVs2g, tVpVs2g, n_limit);
            } else {
                paged_kv_manager.store_V(n_block, tVsV_cur);
            }
        };

        int n_block = n_block_new_max - 1;
        // Note, using the for_each() function here to ensure `stage` is of type Int<x>.
        for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
            static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
            static constexpr bool Is_last_stage = CUTE_STATIC_V(stage) == kStages - 1;
            if (Is_first_stage || n_block - stage >= n_block_new_min) {
                load_K_new(n_block - stage, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
            }
            cute::cp_async_fence();
            // If persistent, need to sync to make sure all threads have finished with smem_o before writing to smem_v
            if constexpr (Is_first_stage) { __syncthreads(); }
            if constexpr (!Is_last_stage) {
                if (Is_first_stage || n_block - stage >= n_block_new_min) {
                    load_V_new(n_block - stage, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                }
                cute::cp_async_fence();
            }
        });

        int smem_pipe_read = 0, smem_pipe_write = kStages - 1;
        #pragma unroll 1
        for (; n_block >= n_block_new_min; --n_block) {
            if constexpr (PagedKV) { paged_kv_manager.template load_page_table<true /*Seqlenk_mask*/>(n_block); }
            flash::cp_async_wait<kStages * 2 - 2>();
            __syncthreads();
            store_K(n_block, kStages > 1 ? smem_pipe_read : 0);
            if (n_block - kStages + 1 >= n_block_new_min) {
                load_V_new(n_block - kStages + 1, kStages > 1 ? smem_pipe_write : 0, cute::bool_constant<kStages == 1>{} /*Seqlenk_mask*/);
            }
            cute::cp_async_fence();
            smem_pipe_write = smem_pipe_write < kStages - 1 ? smem_pipe_write + 1 : 0;
            flash::cp_async_wait<kStages * 2 - 2>();
            __syncthreads();
            store_V(n_block, kStages > 1 ? smem_pipe_read : 0);
            smem_pipe_read = smem_pipe_read < kStages - 1 ? smem_pipe_read + 1 : 0;
            if (n_block - kStages >= n_block_new_min) {
                load_K_new(n_block - kStages, kStages > 1 ? smem_pipe_write : 0, cute::false_type{} /*Seqlenk_mask*/);
            }
            cute::cp_async_fence();
        }

        return true;

    }

};

} // namespace flash
