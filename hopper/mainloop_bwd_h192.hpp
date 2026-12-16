/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

/******************************************************************************
 * PPU 1.5 (sm89) hd=192 backward main loop (FA3_BWD192).
 *
 * Tile 128 (M) x 128 (N) x 192 (d), 16 warps, 1 CTA / CU, 256 KB smem (K, V, Q, dO 48 KB each, P and dS 32 KB each).
 * Warp tiles: S / dP 32 x 32 (4 x 4 warps), dK / dV 32 x 48 (keys x d), dQ 32 x 48 (rows x d): 240 MMAs and 216
 * x4 fragment loads per warp and m-block (0.9 loads / MMA). Every x4 load is exactly one MMA operand (no register
 * shuffling) and its four 8 x 8 matrices sit in the four 1 KB tsm groups (no group conflicts).
 *
 * Head-dim order: the GEMMs see the head dim as 12 "atoms" of 16 logical columns, atom a = two 8-column gmem chunks
 *   a < 8:  gmem columns 8a..8a+7 (cube 0) and 64+8a..64+8a+7 (cube 1)
 *   a >= 8: gmem columns 128+8(a-8).. (half 2a) and 160+8(a-8).. (half 2b)
 * S / dP sum over it (any order); dQ / dK / dV come out in this order and are written back in gmem order through the
 * ColPermL4 path of the epilogue / postprocess (h192_gcol in vit_l4.h).
 *
 * smem layout of Q / dO / K / V (128 rows x 192 columns, 48 KB):
 *   part A (gmem columns 0..127): row pair p (16 rows) at p * 4 KB = [cube 0 rows 0-7 | cube 0 rows 8-15 | cube 1 rows 0-7 |
 *     cube 1 rows 8-15], 1 KB each, 128 B rows, AIU / ldmatrix swizzle mode 0; one 16 x 64 AIU request per (p, cube);
 *   part B (gmem columns 128..191): row quad q (32 rows) at 32 KB + q * 4 KB, 8 x 32 pieces (512 B, 64 B rows, swizzle
 *     mode 1) of half h / row block b at h * 2 KB + (b & 1) * 1 KB + (b >> 1) * 512; one 8 x 32 AIU request per piece.
 *   An operand quad (16 rows x 16 logical columns) = {rows 0-7, rows 8-15} x {first chunk, second chunk} at +0, +1 KB, +2 KB,
 *   +3 KB. Zero-filled by the AIU past the sequence and past d (no host padding for d in (128, 192]).
 * P / dS (128 x 128, 32 KB each): PDS4 order, element (m, n) at n0 + 8 m0 + 64 n2 + 512 m1 + 1024 n1 + 2048 m2 (m = m0 + 8 m1
 *   + 16 m2, n likewise): every 8 x 8 matrix is 128 contiguous bytes, the four matrices of a 16 x 16 block are 1 KB apart.
 *
 * Per m-block iteration (program order of every warp; E, D, B = full barriers with fence control 1):
 *   dQ(m-1) GEMM [dS(m-1), K^T]   (dO loaders: sync DOFREE, request dO[m])
 *   Q loaders wait Q[m]; E
 *   S(m) GEMM [Q, K]              (hooks: the 48 dQaccum atomics of m-1)
 *   mask; dO loaders wait dO[m]; D
 *   dP(m) GEMM [dO, V]            (hooks: the 32 softmax exp2)
 *   dS = P (dP - dPsum); P, dS -> smem; B
 *   dK(m) += dS^T Q               then arrive QFREE (Q[m] dead in this warp)
 *   dV(m) += P^T dO               (Q loaders: sync QFREE, request Q[m+1]); then arrive DOFREE
 * after the loop: dQ(m_last) GEMM and its atomics.
 ******************************************************************************/
#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/barrier.h>

#include "cute/tensor.hpp"

#include "bwd_ppu_config.h"
#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "softmax.h"
#include "utils.h"

#ifndef FA3_B192_DEPTH_S
#define FA3_B192_DEPTH_S 1      // S GEMM operand prefetch depth (k-steps)
#endif
#ifndef FA3_B192_DEPTH_DP
#define FA3_B192_DEPTH_DP 1     // dP GEMM operand prefetch depth (k-steps)
#endif
#ifndef FA3_B192_DEPTH_KV
#define FA3_B192_DEPTH_KV 1     // dK / dV GEMM operand prefetch depth (k-steps)
#endif
#ifndef FA3_B192_DEPTH_DQ
#define FA3_B192_DEPTH_DQ 1     // dQ GEMM operand prefetch depth (k-steps)
#endif
#ifndef FA3_B192_QSTEP
#define FA3_B192_QSTEP 0        // dV k-step whose hook requests Q[m+1] (after the QFREE sync)
#endif
#ifndef FA3_B192_DOSTEP
#define FA3_B192_DOSTEP 0       // dQ k-step whose hook requests dO[m] (after the DOFREE sync)
#endif
#ifndef FA3_B192_NLDR
#define FA3_B192_NLDR 8         // Q loader warps [0, N), dO loader warps [16 - N, 16); 48 AIU requests per tile
#endif
#ifndef FA3_B192_EXPDP
#define FA3_B192_EXPDP 1        // 1: the softmax exp2 from the dP GEMM hooks; 0: one burst before the dP GEMM
#endif
#ifndef FA3_B192_FC
#define FA3_B192_FC 1           // fence control of the E / D / B barriers and the QFREE / DOFREE arrivals
#endif
#ifndef FA3_B192_ATM
#define FA3_B192_ATM 1          // dQ(m-1) atomics: 0 = S hooks (4 / k-step), 1 = S + dP hooks (2 + 2), 2 = burst after the dQ GEMM,
#endif                          // 3 = dP hooks (4 / k-step)
#ifndef FA3_B192_PSB
#define FA3_B192_PSB 1          // 1: pack all 32 P / dS words, sched bound, then the 32 stores (distinct source registers;
#endif                          //    0 = the compiler packs into one register per store and each pack waits for the last store)
#ifndef FA3_B192_RED
#define FA3_B192_RED 0          // 1: dQ atomics as inline-asm red.global.add.f32 (no returned value)
#endif
#ifndef FA3_B192_DQLAST
#define FA3_B192_DQLAST 1       // 1: dQ(m) GEMM at the end of iteration m (after dV), its atomics in S(m+1); 0: at the top of m+1
#endif
#ifndef FA3_B192_AIUSPREAD
#define FA3_B192_AIUSPREAD 1    // 1: the in-loop Q / dO requests one per GEMM k-step (from QSTEP / DOSTEP on) instead of a burst
#endif
#ifndef FA3_B192_PSTORE
#define FA3_B192_PSTORE 1       // 1: exp2 over dP k-steps 0..7, P packed / stored from k-steps 8..11 (P's buffer is free since E)
#endif
#ifndef FA3_B192_AIUCOPY
#define FA3_B192_AIUCOPY 1      // 1: separate GEMM copies for the loader / non-loader warps (no per-k-step branch in dV / dQ)
#endif
#ifndef FA3_B192_KPRO
#define FA3_B192_KPRO 0         // 1: the S GEMM's K fragments of k-step 0 loaded before barrier E (K is read-only in the loop)
#endif
#ifndef FA3_B192_DPSUM_INIT
#define FA3_B192_DPSUM_INIT 0   // 1: the dP accumulator starts at -dPsum (dS = P * acc)
#endif
#ifndef FA3_B192_QTPRE
#define FA3_B192_QTPRE 0        // n > 0: dK's Q^T fragments of its first n k-steps loaded before barrier B (Q[m] is stable since E)
#endif
#ifndef FA3_B192_EXP12
#define FA3_B192_EXP12 0        // 1 (with PSTORE): exp2 over all 12 dP k-steps, each P word stored at the k-step after its exp2
#endif
#ifndef FA3_B192_NOD
#define FA3_B192_NOD 0          // 1: no barrier D; the dO loaders wait for dO[m] before E (DQLAST only: D then only orders dO)
#endif
#ifndef FA3_B192_FC_E
#define FA3_B192_FC_E FA3_B192_FC   // fence control of E (its smem ordering: AIU writes waited for by their commit group)
#endif
#ifndef FA3_B192_FC_D
#define FA3_B192_FC_D FA3_B192_FC
#endif
#ifndef FA3_B192_PROBE_B
#define FA3_B192_PROBE_B 0      // timing probe (results WRONG): part-B fragment loads read part-A addresses (mode 0)
#endif
#ifndef FA3_B192_PRO2
#define FA3_B192_PRO2 0         // 1: prologue in two commit groups (K + Q, then V + dO); the first E waits for the first only
#endif
#ifndef FA3_B192_PROBE_P
#define FA3_B192_PROBE_P 0      // timing probe (results WRONG): 1 = the P / dS operand loads of dK / dV / dQ as swizzled loads of
#endif                          // the K tile (no lane addresses); 2 = the lane-address loads with all four matrices at +0
#ifndef FA3_B192_ONECOPY
#define FA3_B192_ONECOPY 1      // 1 (DQLAST, ATM 0 / 1): one S / dP GEMM copy; the deferred atomics are issued in every iteration,
#endif                          //    the first one adds the zero-initialised accumulator into its own m-block rows
#ifndef FA3_B192_PREFMA
#define FA3_B192_PREFMA 1       // 1: x = S * scale - LSE for all 32 values right after the S GEMM (the dP hooks only run exp2)
#endif
#ifndef FA3_B192_PROBE_NOLD
#define FA3_B192_PROBE_NOLD 0   // timing probe (results WRONG): bit 0 = no in-loop Q requests, bit 1 = no in-loop dO requests
#endif
#ifndef FA3_B192_EXPSTEPS
#define FA3_B192_EXPSTEPS 10    // PSTORE: exp2 over dP k-steps [0, N), the 16 P words stored over k-steps [N, 12)
#endif
#ifndef FA3_B192_REBASE
#define FA3_B192_REBASE 1       // 1: operand bases + a loop-variant zero per m-block (the ~300 fragment addresses are not
#endif                          //    hoisted out of the m-loop into scalar registers: 500+ B spill without it)

namespace flash {

using namespace cute;

template <class TileShape_MNK_, class Element_, class ElementAccum_, class ArchTag_,
          bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool Deterministic, bool GQA_>
struct CollectiveMainloopBwdH192 {

    using TileShape_MNK = TileShape_MNK_;
    using Element = Element_;
    using ElementAccum = ElementAccum_;
    using ArchTag = ArchTag_;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static constexpr bool Has_softcap = Has_softcap_;
    static constexpr bool Varlen = Varlen_;

    static constexpr int kBlockM = get<0>(TileShape_MNK{});
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});
    static_assert(kBlockM == 128 && kBlockN == 128 && kHeadDim == 192, "hd192 PPU backward: tile 128 x 128 x 192");
    static_assert(!Is_local && !Has_softcap, "hd192 PPU backward: causal / non-causal only");
    static_assert(sizeof(Element) == 2);

    static constexpr int NumMmaWarps = 16;
    static constexpr int NumMmaThreads = NumMmaWarps * cutlass::NumThreadsPerWarp;
    static constexpr int NumProducerThreads = NumMmaThreads;
    static constexpr int kStages = 1, kStages_dO = 1;

    // interface constants used by the kernel / epilogue / pre- and postprocess. kL4: the dQ / dK / dV head-dim columns
    // come out in the permuted (logical) order and go through the ColPermL4 store (h192_gcol).
    static constexpr bool SdP_swapAB = false, dKV_swapAB = false, dQ_swapAB = false;
    static constexpr bool Use_CVT_SWZL_LD = false;
    static constexpr bool kL4 = true, Share_QV_Smem = false;
    static constexpr bool AliasPdS = false;
    static constexpr bool HeadMajorDqFlags = false;
    // The 256 KB TensorStorage fills the whole per-CTA smem: the kernel must not append the
    // scheduler slot (the single-tile schedulers do not use it).
    static constexpr bool kNoSchedulerSmem = true;

    using SeqlenInfo_t = flash::SeqlenInfoQK<Varlen, kBlockM>;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local>;

    using MmaOp = std::conditional_t<std::is_same_v<Element, cutlass::half_t>,
                                     PPU0015_16x16x16_F32F16F16F32_TN, PPU0015_16x16x16_F32BF16BF16F32_TN>;
    using MMA_Atom_Arch = MMA_Atom<MmaOp>;
    // every warp owns 32 contiguous rows / keys (two 16-row atoms): tiled index l + 16 w + 64 i -> l + 32 w + 16 i
    using PermM32 = Layout<Shape<_16, _4, _2>, Stride<_1, _32, _16>>;
    // S / dP (rows x keys): warp w = wm + 4 wn -> rows 32 wm + [0, 32), keys 32 wn + [0, 32)
    using TiledMmaSdP = TiledMMA<MMA_Atom_Arch, Layout<Shape<_4, _4, _1>>, Tile<PermM32, PermM32, _16>>;
    // dK / dV (keys x logical d): warp w = wk + 4 wd -> key atoms 16 wk + 64 i (i < 2), d atoms wd + 4 j (j < 3)
    using TiledMmadKV = TiledMMA<MMA_Atom_Arch, Layout<Shape<_4, _4, _1>>, Tile<_64, _64, _16>>;
    // dQ (rows x logical d): warp w = wm + 4 wd -> rows 32 wm + [0, 32), d atoms wd + 4 j
    using TiledMmadQ = TiledMMA<MMA_Atom_Arch, Layout<Shape<_4, _4, _1>>, Tile<PermM32, _64, _16>>;

    static constexpr int kTileElems = 128 * kHeadDim;         // Q / dO / K / V tile, 48 KB
    static constexpr int kPdSElems = kBlockM * kBlockN;       // P / dS, 32 KB
    static constexpr int kPartB = 32768;                      // byte offset of part B (gmem columns 128..191)

    struct CUTE_ALIGNAS(1024) TensorStorage {
        cute::array_aligned<Element, kTileElems, 1024> smem_k;
        cute::array_aligned<Element, kTileElems, 1024> smem_v;
        cute::array_aligned<Element, kTileElems, 1024> smem_q;
        cute::array_aligned<Element, kTileElems, 1024> smem_do;
        cute::array_aligned<Element, kPdSElems, 1024> smem_p;
        cute::array_aligned<Element, kPdSElems, 1024> smem_ds;
    };

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideQKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeLSE = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen, head, batch)
    using StrideLSE = cute::Stride<_1, int64_t, int64_t>;  // (seqlen, head, batch)
    using ShapedQaccum = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen_q * d, head, batch)
    using StridedQaccum = cute::Stride<_1, int64_t, int64_t>;

    struct Arguments {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQKV const stride_Q;
        Element const* const ptr_K;
        ShapeQKV const shape_K;
        StrideQKV const stride_K;
        Element const* const ptr_V;
        ShapeQKV const shape_V;
        StrideQKV const stride_V;
        Element const* const ptr_dO;
        ShapeQKV const shape_dO;
        StrideQKV const stride_dO;
        ElementAccum* const ptr_dQaccum;
        ShapedQaccum const shape_dQaccum;
        StridedQaccum const stride_dQaccum;
        float const* const ptr_LSE_log2;
        ShapeLSE const shape_LSE;
        StrideLSE const stride_LSE_log2;
        float const* const ptr_dPsum;
        StrideLSE const stride_dPsum;
        float const softmax_scale;
        int const window_size_left, window_size_right, attention_chunk;
        float const softcap_val;
        int const num_batch;
        int* const dq_semaphore;
        int const* const cu_seqlens_q = nullptr;
        int const* const cu_seqlens_k = nullptr;
        int const* const seqused_q = nullptr;
        int const* const seqused_k = nullptr;
    };

    struct Params {
        Element const* const ptr_Q;
        ShapeQKV const shape_Q;
        StrideQKV const stride_Q;
        Element const* const ptr_K;
        ShapeQKV const shape_K;
        StrideQKV const stride_K;
        Element const* const ptr_V;
        ShapeQKV const shape_V;
        StrideQKV const stride_V;
        Element const* const ptr_dO;
        ShapeQKV const shape_dO;
        StrideQKV const stride_dO;
        ElementAccum* const ptr_dQaccum;
        ShapedQaccum const shape_dQaccum;
        StridedQaccum stride_dQaccum;
        cutlass::FastDivmod qhead_per_khead_divmod;
        float const* const ptr_LSE_log2;
        ShapeLSE const shape_LSE;
        StrideLSE const stride_LSE_log2;
        float const* const ptr_dPsum;
        StrideLSE const stride_dPsum;
        float const softmax_scale, softmax_scale_log2;
        int const window_size_left, window_size_right;
        cutlass::FastDivmod attention_chunk_divmod;
        float const softcap_val;
        int const num_batch;
        int *const dq_semaphore;
        int const *const cu_seqlens_q = nullptr;
        int const *const cu_seqlens_k = nullptr;
        int const *const seqused_q = nullptr;
        int const *const seqused_k = nullptr;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
        attention_chunk_divmod.divisor = args.attention_chunk;
        return {args.ptr_Q, args.shape_Q, args.stride_Q,
                args.ptr_K, args.shape_K, args.stride_K,
                args.ptr_V, args.shape_V, args.stride_V,
                args.ptr_dO, args.shape_dO, args.stride_dO,
                args.ptr_dQaccum, args.shape_dQaccum, args.stride_dQaccum,
                cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                args.ptr_LSE_log2, args.shape_LSE, args.stride_LSE_log2, args.ptr_dPsum, args.stride_dPsum,
                args.softmax_scale,
                float(args.softmax_scale * M_LOG2E),
                args.window_size_left, args.window_size_right, attention_chunk_divmod,
                0.f,
                args.num_batch, args.dq_semaphore,
                args.cu_seqlens_q, args.cu_seqlens_k, args.seqused_q, args.seqused_k};
    }

    // ---- fragment loads / MMA ------------------------------------------------------------------------------------
    // Q / dO / K / V operand quad (swizzled ldmatrix): v0 = a16, v1 = a16 + sbo, v2 = a16 + lbo, v3 = both (16 B units);
    // row halves are 1 KB (64) apart, chunk halves 2 KB (128). Mode 0 = part A (128 B rows), 1 = part B (64 B rows).
    template <bool Trans, int Lbo, int Sbo, int Mode>
    CUTLASS_DEVICE static void ldq(uint32_t (&v)[4], int a16) {
        PPU0015_TSM_LD_SWZL_IMPL<Element, Trans>()(reinterpret_cast<int*>(v), a16, Lbo, Sbo, Mode);
    }
    // P / dS operand quad (plain ldmatrix, per-lane 16-byte row addresses)
    CUTLASS_DEVICE static void lds_n(uint32_t (&v)[4], Element const* p) {
        if constexpr (FA3_B192_PROBE_P == 1) { ldq<false, 128, 64, 0>(v, int(reinterpret_cast<uintptr_t>(p) / 16) & ~0x7ff); }
        else { PPU_U32x4_LDSM_N::copy(*reinterpret_cast<cute::uint128_t const*>(p), v[0], v[1], v[2], v[3]); }
    }
    CUTLASS_DEVICE static void lds_t(uint32_t (&v)[4], Element const* p) {
        if constexpr (FA3_B192_PROBE_P == 1) { ldq<true, 128, 64, 0>(v, int(reinterpret_cast<uintptr_t>(p) / 16) & ~0x7ff); }
        else { PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(p), v[0], v[1], v[2], v[3]); }
    }
    // two fp32 -> one register of two 16-bit values (lo in the low half), without an addressable array
    CUTLASS_DEVICE static uint32_t pack2(float lo, float hi) {
        uint32_t d;
        if constexpr (std::is_same_v<Element, cutlass::half_t>) { asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); }
        else { asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(d) : "f"(hi), "f"(lo)); }
        return d;
    }
    template <class Acc>
    CUTLASS_DEVICE static void mma16(Acc& acc, int i, int j, uint32_t const (&a)[4], uint32_t const (&b)[4]) {
        MmaOp::fma(acc(0, i, j), acc(1, i, j), acc(2, i, j), acc(3, i, j), acc(4, i, j), acc(5, i, j), acc(6, i, j), acc(7, i, j),
                   a[0], a[1], a[2], a[3], b[0], b[1], b[2], b[3],
                   acc(0, i, j), acc(1, i, j), acc(2, i, j), acc(3, i, j), acc(4, i, j), acc(5, i, j), acc(6, i, j), acc(7, i, j));
    }

    // S / dP: acc (2 x 2 atoms) += A B^T over the 12 head-dim atoms. aA / aB: A's 16 B unit of (row pair 2 wm, atom 0) in
    // part A / of (row quad wm, atom 8) in part B; bA / bB the same for B's keys (row pair 2 wn / row quad wn).
    template <int D, class Acc, class Hook>
    CUTLASS_DEVICE static void gemm_sdp(Acc& acc, int aA, int aB, int bA, int bB, Hook&& hook) {
        uint32_t Bpre[2][4];
        gemm_sdp<D, false>(acc, aA, aB, bA, bB, hook, Bpre);
    }
    // S-KPRO: B fragments of k-step 0 in Bpre (requires chunk 0 in part A)
    CUTLASS_DEVICE static void ld_sdp_b0(uint32_t (&Bpre)[2][4], int bA) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) { ldq<false, 64, 128, 0>(Bpre[i], bA + 256 * i); }
    }
    template <int D, bool kPreB, class Acc, class Hook>
    CUTLASS_DEVICE static void gemm_sdp(Acc& acc, int aA, int aB, int bA, int bB, Hook&& hook, uint32_t (&Bpre)[2][4]) {
        static constexpr int KS = 12;
        uint32_t A[D + 1][2][4], B[D + 1][2][4];
        auto ld = [&](int s, int buf) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                if (s < 8) {
                    ldq<false, 128, 64, 0>(A[buf][i], aA + 256 * i + s);    // row halves (sbo), chunk halves (lbo)
                    if (kPreB && s == 0) { B[buf][i][0] = Bpre[i][0]; B[buf][i][1] = Bpre[i][1]; B[buf][i][2] = Bpre[i][2]; B[buf][i][3] = Bpre[i][3]; }
                    else { ldq<false, 64, 128, 0>(B[buf][i], bA + 256 * i + s); }    // B order: k halves (sbo), row halves (lbo)
                } else if constexpr (FA3_B192_PROBE_B) {
                    ldq<false, 128, 64, 0>(A[buf][i], aA + 256 * i + (s - 8));
                    ldq<false, 64, 128, 0>(B[buf][i], bA + 256 * i + (s - 8));
                } else {
                    ldq<false, 128, 64, 1>(A[buf][i], aB + 32 * i + (s - 8));
                    ldq<false, 64, 128, 1>(B[buf][i], bB + 32 * i + (s - 8));
                }
            }
        };
        #pragma unroll
        for (int s = 0; s < D; ++s) { ld(s, s); }
        #pragma unroll
        for (int s = 0; s < KS; ++s) {
            if (s + D < KS) { ld(s + D, (s + D) % (D + 1)); }
            hook(s);
            int const b = s % (D + 1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) { mma16(acc, i, j, A[b][i], B[b][j]); }
            }
        }
    }

    // dK / dV: acc (2 key atoms x 3 d atoms) += A B^T over the 128 rows (8 k-steps). A = P^T / dS^T (pa: this lane's row
    // address of the (k-step 0, key atom 16 wk) quad); B = Q^T / dO^T (xA / xB: 16 B unit of (row pair 0, atom wd) in
    // part A / (row quad 0, atom 8 + wd) in part B).
    CUTLASS_DEVICE static void ld_kv_b(uint32_t (&b)[3][4], int xA, int xB, int s) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) { ldq<true, 128, 64, 0>(b[j], xA + 256 * s + 4 * j); }
        if constexpr (FA3_B192_PROBE_B) { ldq<true, 128, 64, 0>(b[2], xA + 256 * s + 2); }
        else { ldq<true, 128, 64, 1>(b[2], xB + 256 * (s >> 1) + 32 * (s & 1)); }
    }
    template <int D, class Acc, class Hook>
    CUTLASS_DEVICE static void gemm_kv(Acc& acc, Element const* pa, int xA, int xB, Hook&& hook) {
        uint32_t Bpre[1][3][4];
        gemm_kv<D, 0>(acc, pa, xA, xB, hook, Bpre);
    }
    // NPre > 0: the B fragments of k-steps 0 .. NPre - 1 are in Bpre (loaded by the caller)
    template <int D, int NPre, class Acc, class Hook, int NB>
    CUTLASS_DEVICE static void gemm_kv(Acc& acc, Element const* pa, int xA, int xB, Hook&& hook, uint32_t (&Bpre)[NB][3][4]) {
        static constexpr int KS = kBlockM / 16;
        uint32_t A[D + 1][2][4], B[D + 1][3][4];
        auto ld = [&](int s, int buf) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) { lds_t(A[buf][i], pa + 2048 * s + 256 * i); }   // m2 = s, n2 = wk + 4 i (elements)
            if (s < NPre) {
                #pragma unroll
                for (int j = 0; j < 3; ++j) {
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) { B[buf][j][r] = Bpre[s < NB ? s : 0][j][r]; }
                }
            } else { ld_kv_b(B[buf], xA, xB, s); }
        };
        #pragma unroll
        for (int s = 0; s < D; ++s) { ld(s, s); }
        #pragma unroll
        for (int s = 0; s < KS; ++s) {
            if (s + D < KS) { ld(s + D, (s + D) % (D + 1)); }
            hook(s);
            int const b = s % (D + 1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 3; ++j) { mma16(acc, i, j, A[b][i], B[b][j]); }
            }
        }
    }

    // dQ: acc (2 row atoms x 3 d atoms) += dS K over the 128 keys (8 k-steps). A = dS (pa: this lane's row address of the
    // (row pair 2 wm, key atom 0) quad); B = K^T (xA / xB as in gemm_kv, rows = keys).
    template <int D, class Acc, class Hook>
    CUTLASS_DEVICE static void gemm_dq(Acc& acc, Element const* pa, int xA, int xB, Hook&& hook) {
        static constexpr int KS = kBlockN / 16;
        uint32_t A[D + 1][2][4], B[D + 1][3][4];
        auto ld = [&](int s, int buf) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) { lds_n(A[buf][i], pa + 64 * s + 2048 * i); }   // n2 = s, m2 = 2 wm + i (elements)
            ld_kv_b(B[buf], xA, xB, s);
        };
        #pragma unroll
        for (int s = 0; s < D; ++s) { ld(s, s); }
        #pragma unroll
        for (int s = 0; s < KS; ++s) {
            if (s + D < KS) { ld(s + D, (s + D) % (D + 1)); }
            hook(s);
            int const b = s % (D + 1);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 3; ++j) { mma16(acc, i, j, A[b][i], B[b][j]); }
            }
        }
    }

    template <bool kPrologueOnly = false, typename SharedStorage, typename FrgTensordKV>
    CUTLASS_DEVICE bool
    mma(Params const& params,
        FrgTensordKV& tdKrdK,
        FrgTensordKV& tdVrdV,
        int thread_idx,
        cute::tuple<int32_t, int32_t, int32_t> block_coord,
        SharedStorage& shared_storage,
        bool const prologue_done = false
        ) {
        static_assert(!kPrologueOnly, "hd192: no persistent / pair scheduler");
        static_assert(is_rmem<FrgTensordKV>::value, "dK and dV tensor must be rmem resident.");
        static_assert(decltype(size(tdKrdK))::value == 48);

        int const n_block = get<0>(block_coord);
        int const bidh = get<1>(block_coord);
        int const bidb = get<2>(block_coord);
        SeqlenInfo_t seqlen_info{
            bidb, get<0>(params.shape_Q), size<0>(params.shape_K),
            params.cu_seqlens_q, params.cu_seqlens_k, params.seqused_q, params.seqused_k
        };
        auto m_block_min_max = BlockMN_t::get_m_block_min_max(
            seqlen_info, n_block, bidb, params.window_size_left, params.window_size_right, 0 /*sink_token_length*/);
        int const m_block_min = get<0>(m_block_min_max);
        int const m_block_max = get<1>(m_block_min_max);
        if constexpr (Is_causal || Is_local || Varlen) {
            if (m_block_max <= m_block_min) { return false; }
        }

        int const warp = __ppu_read_firstlane(thread_idx / 32);
        int const lane = thread_idx % 32;
        int const t0 = lane % 4, t1 = lane / 4;
        int const wlo = warp & 3, whi = warp >> 2;
        static constexpr int NL = FA3_B192_NLDR;
        static_assert(NL == 4 || NL == 8, "Q / dO loader warps: 4 or 8 (disjoint sets)");
        bool const q_ldr = warp < NL;
        bool const do_ldr = warp >= NumMmaWarps - NL;

        Element* const sK = shared_storage.tensors.mainloop.smem_k.data();
        Element* const sV = shared_storage.tensors.mainloop.smem_v.data();
        Element* const sQ = shared_storage.tensors.mainloop.smem_q.data();
        Element* const sdO = shared_storage.tensors.mainloop.smem_do.data();
        Element* const sP = shared_storage.tensors.mainloop.smem_p.data();
        Element* const sdS = shared_storage.tensors.mainloop.smem_ds.data();
        auto a16_of = [](Element* p) { return int(reinterpret_cast<uintptr_t>(p) / 16); };

        bool const is_varlen_q = Varlen && params.cu_seqlens_q;
        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        int const bidh_kv = params.qhead_per_khead_divmod.divide(bidh);
        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;

        // AIU sources: row 0 / column 0 of this sequence and head; descriptors (rows, d, row stride) zero-fill past both
        Element const* const gQ = params.ptr_Q + int64_t(seqlen_info.offset_q) * get<0>(params.stride_Q) + int64_t(bidh) * get<2>(params.stride_Q)
                                  + (is_varlen_q ? 0 : int64_t(bidb) * get<3>(params.stride_Q));
        Element const* const gdO = params.ptr_dO + int64_t(seqlen_info.offset_q) * get<0>(params.stride_dO) + int64_t(bidh) * get<2>(params.stride_dO)
                                   + (is_varlen_q ? 0 : int64_t(bidb) * get<3>(params.stride_dO));
        Element const* const gK = params.ptr_K + int64_t(seqlen_info.offset_k) * get<0>(params.stride_K) + int64_t(bidh_kv) * get<2>(params.stride_K)
                                  + (is_varlen_k ? 0 : int64_t(bidb) * get<3>(params.stride_K));
        Element const* const gV = params.ptr_V + int64_t(seqlen_info.offset_k) * get<0>(params.stride_V) + int64_t(bidh_kv) * get<2>(params.stride_V)
                                  + (is_varlen_k ? 0 : int64_t(bidb) * get<3>(params.stride_V));
        AiuDesc desc_q, desc_do, desc_k, desc_v;
        desc_q.init(nullptr, seqlen_q, int(get<1>(params.shape_Q)), int(get<0>(params.stride_Q)));
        desc_do.init(nullptr, seqlen_q, int(get<1>(params.shape_dO)), int(get<0>(params.stride_dO)));
        desc_k.init(nullptr, seqlen_k, int(get<1>(params.shape_K)), int(get<0>(params.stride_K)));
        desc_v.init(nullptr, seqlen_k, int(get<1>(params.shape_V)), int(get<0>(params.stride_V)));
        using AiuA = PPU0015_AIU_LOAD<cute::C<16 * 64 * 16>, Element, false, 16, 64>;   // 16 x 64, swizzle mode 0
        using AiuB = PPU0015_AIU_LOAD<cute::C<8 * 32 * 16>, Element, false, 8, 32>;     // 8 x 32, swizzle mode 1
        // request r (0..47) of the 128-row tile starting at gmem row row0: r < 16 -> part A (row pair r / 2, cube r % 2),
        // else part B (row quad, half, row block)
        auto aiu_req = [&](Element* s, Element const* g, AiuDesc const& desc, int row0, int r) {
            if (r < 16) {
                int const p = r >> 1, c = r & 1;
                AiuA::copy(s + (p * 4096 + c * 2048) / 2, g, desc, 64 * c, row0 + 16 * p);
            } else {
                int const t = r - 16, q = t >> 3, h = (t >> 2) & 1, b = t & 3;
                AiuB::copy(s + (kPartB + q * 4096 + h * 2048 + (b & 1) * 1024 + (b >> 1) * 512) / 2, g, desc, 128 + 32 * h, row0 + 32 * q + 8 * b);
            }
        };
        // loader warp w (of nl) issues requests w, w + nl, ... (compile-time part A / B split per unrolled index)
        auto aiu_tile = [&](Element* s, Element const* g, AiuDesc const& desc, int row0, int w, auto nl) {
            static constexpr int kNL = decltype(nl)::value;
            #pragma unroll
            for (int t = 0; t < 48 / kNL; ++t) {
                if (t * kNL + kNL <= 16) {   // every warp's request of this round is in part A
                    int const r = w + t * kNL, p = r >> 1, c = r & 1;
                    AiuA::copy(s + (p * 4096 + c * 2048) / 2, g, desc, 64 * c, row0 + 16 * p);
                } else if (t * kNL >= 16) {
                    int const tt = w + t * kNL - 16, q = tt >> 3, h = (tt >> 2) & 1, b = tt & 3;
                    AiuB::copy(s + (kPartB + q * 4096 + h * 2048 + (b & 1) * 1024 + (b >> 1) * 512) / 2, g, desc, 128 + 32 * h, row0 + 32 * q + 8 * b);
                } else {
                    aiu_req(s, g, desc, row0, w + t * kNL);
                }
            }
        };

        // rounds [t * kRPS, (t + 1) * kRPS) of aiu_tile (requests of this loader warp issued at spread step t)
        static constexpr int kRPS = 48 / NL / 6;   // requests per k-step, 6 k-steps
        static_assert(kRPS * 6 * NL == 48);
        auto aiu_round = [&](Element* s, Element const* g, AiuDesc const& desc, int row0, int w, int t) {
            #pragma unroll
            for (int u = 0; u < kRPS; ++u) { aiu_req(s, g, desc, row0, w + (t * kRPS + u) * NL); }
        };
        // ---- prologue: K, V (all warps), Q[m_min] (Q loaders), dO[m_min] (dO loaders) ----
        if (!prologue_done) {
            aiu_tile(sK, gK, desc_k, n_block * kBlockN, warp, Int<NumMmaWarps>{});
            if constexpr (FA3_B192_PRO2) {
                if (q_ldr) { aiu_tile(sQ, gQ, desc_q, m_block_min * kBlockM, warp, Int<NL>{}); }
                cute::cp_async_fence();   // group 1: K + Q[m_min]
            }
            aiu_tile(sV, gV, desc_v, n_block * kBlockN, warp, Int<NumMmaWarps>{});
            if (!FA3_B192_PRO2 && q_ldr) { aiu_tile(sQ, gQ, desc_q, m_block_min * kBlockM, warp, Int<NL>{}); }
            if (do_ldr) { aiu_tile(sdO, gdO, desc_do, m_block_min * kBlockM, warp - (NumMmaWarps - NL), Int<NL>{}); }
            cute::cp_async_fence();       // (PRO2: group 2: V + dO[m_min])
        }

        // LSE / dPsum rows of this thread (S / dP accumulator rows 32 wlo + 16 i + t1 + 8 f), padded per sequence
        Tensor mLSE = make_tensor(make_gmem_ptr(params.ptr_LSE_log2), params.shape_LSE, params.stride_LSE_log2)(_, bidh, !is_varlen_q ? bidb : 0);
        Tensor mdPsum = make_tensor(make_gmem_ptr(params.ptr_dPsum), params.shape_LSE, params.stride_dPsum)(_, bidh, !is_varlen_q ? bidb : 0);
        float const* const lse_base = &mLSE(seqlen_info.offset_q_padded + 32 * wlo + t1);
        float const* const dps_base = &mdPsum(seqlen_info.offset_q_padded + 32 * wlo + t1);
        // dQaccum: value i of thread t of m-block m at tile(m) + i * NumMmaThreads + t (the postprocess reads this order)
        Tensor mdQaccum = make_tensor(make_gmem_ptr(params.ptr_dQaccum), params.shape_dQaccum, params.stride_dQaccum)(_, bidh, !is_varlen_q ? bidb : 0);
        ElementAccum* const dqacc_base = &mdQaccum(int64_t(seqlen_info.offset_q_padded) * kHeadDim) + thread_idx;

        TiledMmaSdP tiled_mma_SdP;
        TiledMmadQ tiled_mma_dQ;
        Tensor tSrS = partition_fragment_C(tiled_mma_SdP, Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tdPrdP = partition_fragment_C(tiled_mma_SdP, Shape<Int<kBlockM>, Int<kBlockN>>{});
        Tensor tdQrdQ = partition_fragment_C(tiled_mma_dQ, Shape<Int<kBlockM>, Int<kHeadDim>>{});
        static_assert(decltype(size(tSrS))::value == 32 && decltype(size(tdQrdQ))::value == 48);

        flash::Mask<kBlockM, kBlockN, false /*PackGQA*/, TiledMmaSdP, false> mask(
            thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0 /*sink_token_length*/,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        bool const seqlenk_partial = seqlen_k - n_block * kBlockN < kBlockN;
        int const m_block_diag_max = !Is_causal ? 0 : ((n_block + 1) * kBlockN - 1 + seqlen_q - seqlen_k - params.window_size_right) / kBlockM + 1;

        // per-warp operand bases (16 B units): S / dP A (rows 32 wlo) and B (keys 32 whi); dK / dV / dQ B (d atom whi)
        int const q16 = a16_of(sQ), do16 = a16_of(sdO), k16 = a16_of(sK), v16 = a16_of(sV);
        int const S_aA0 = q16 + 512 * wlo, S_aB0 = q16 + 2048 + 256 * wlo, S_bA0 = k16 + 512 * whi, S_bB0 = k16 + 2048 + 256 * whi;
        int const P_aA0 = do16 + 512 * wlo, P_aB0 = do16 + 2048 + 256 * wlo, P_bA0 = v16 + 512 * whi, P_bB0 = v16 + 2048 + 256 * whi;
        int const K_xA0 = q16 + whi, K_xB0 = q16 + 2048 + whi;      // dK B = Q^T
        int const V_xA0 = do16 + whi, V_xB0 = do16 + 2048 + whi;    // dV B = dO^T
        int const Q_xA0 = k16 + whi, Q_xB0 = k16 + 2048 + whi;      // dQ B = K^T
        // P / dS lane addresses (elements): lane l reads row l % 8 of matrix l / 8 of a quad
        int const lr = lane % 8, lm = lane / 8;
        int const kv_lane = 8 * lr + (FA3_B192_PROBE_P == 2 ? 0 : (lm == 1 ? 1024 : lm == 2 ? 512 : lm == 3 ? 1536 : 0)) + 64 * wlo;    // .trans A: (n1, m1) = (lm & 1, lm >> 1)
        int const dq_lane = 8 * lr + (FA3_B192_PROBE_P == 2 ? 0 : 512 * lm) + 4096 * wlo;                                                   // A: (m1, n1) = (lm & 1, lm >> 1)
        // P / dS stores (elements): value pair (v, v + 1) of atom (i, j) of warp (wlo, whi) at
        // 2 t0 + 8 t1 + 64 (2 whi + j) + 512 f + 1024 e + 2048 (2 wlo + i), v = 2 f + 4 e
        int const st_base0 = 2 * t0 + 8 * t1 + 128 * whi + 4096 * wlo;

        clear(tdKrdK);
        clear(tdVrdV);
        static constexpr bool kOneCopy = FA3_B192_ONECOPY && FA3_B192_DQLAST && (FA3_B192_ATM == 0 || FA3_B192_ATM == 1);
        if constexpr (kOneCopy) { clear(tdQrdQ); }

        auto noop = [](int) {};
        auto dq_atomics = [&](ElementAccum* base, int i0, int i1) {
            #pragma unroll
            for (int i = i0; i < i1; ++i) {
                if constexpr (FA3_B192_RED) { asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(base + i * NumMmaThreads), "f"(tdQrdQ(i))); }
                else { atomicAdd(base + i * NumMmaThreads, tdQrdQ(i)); }
            }
        };
        static constexpr int kQFree = 8, kDOFree = 9;

        CUTLASS_PRAGMA_NO_UNROLL
        for (int m_block = m_block_min; m_block < m_block_max; ++m_block) {
            // FA3_B192_REBASE: m_block >= 0, so zz == 0; the compiler cannot prove it and forms each fragment address as
            // (per-iteration base) + immediate next to its load instead of keeping all of them live across the loop
            int const zz = FA3_B192_REBASE ? (m_block >> 30) : 0;
            int const S_aA = S_aA0 + zz, S_aB = S_aB0 + zz, S_bA = S_bA0 + zz, S_bB = S_bB0 + zz;
            int const P_aA = P_aA0 + zz, P_aB = P_aB0 + zz, P_bA = P_bA0 + zz, P_bB = P_bB0 + zz;
            int const K_xA = K_xA0 + zz, K_xB = K_xB0 + zz, V_xA = V_xA0 + zz, V_xB = V_xB0 + zz, Q_xA = Q_xA0 + zz, Q_xB = Q_xB0 + zz;
            Element* const sP_kv = sP + (kv_lane + zz);
            Element* const sdS_kv = sdS + (kv_lane + zz);
            Element* const sdS_dq = sdS + (dq_lane + zz);
            int const st_base = st_base0 + zz;
            bool const has_prev = m_block > m_block_min;
            bool const has_next = m_block + 1 < m_block_max;
            float lse[2][2], dps[2][2];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int f = 0; f < 2; ++f) {
                    lse[i][f] = lse_base[m_block * kBlockM + 16 * i + 8 * f];
                    dps[i][f] = dps_base[m_block * kBlockM + 16 * i + 8 * f];
                }
            }
            // dQ(m-1) = dS(m-1) K; the dO loaders request dO[m] once every warp is past its dV(m-1) GEMM
            if (!FA3_B192_DQLAST && has_prev) {
                clear(tdQrdQ);
                gemm_dq<FA3_B192_DEPTH_DQ>(tdQrdQ, sdS_dq, Q_xA, Q_xB, [&](int s) {
                    if (s == FA3_B192_DOSTEP && do_ldr) {
                        __ppu_barrier_sync(kDOFree, NumMmaThreads, FA3_B192_FC);
                        aiu_tile(sdO, gdO, desc_do, m_block * kBlockM, warp - (NumMmaWarps - NL), Int<NL>{});
                        cute::cp_async_fence();
                    }
                });
            }
            // E: Q[m] (and, first iteration, K / V / dO[m]; PRO2: K only) visible. FA3_B192_KPRO: K fragments of S k-step 0 first (K is
            // never written in the loop; the first iteration issues them after E, when K has landed)
            uint32_t Kpre[2][4];
            if constexpr (FA3_B192_KPRO) { if (has_prev) { ld_sdp_b0(Kpre, S_bA); } }
            static_assert(!FA3_B192_NOD || FA3_B192_DQLAST, "NOD needs DQLAST");
            if (FA3_B192_PRO2 && !has_prev) { flash::cp_async_wait<1>(); }   // K, Q[m_min] (V, dO[m_min] waited at D)
            else if (q_ldr || !has_prev || (FA3_B192_NOD && do_ldr)) { flash::cp_async_wait<0>(); }
            __ppu_barrier_sync(0, NumMmaThreads, FA3_B192_FC_E);
            if constexpr (FA3_B192_KPRO) { if (!has_prev) { ld_sdp_b0(Kpre, S_bA); } }
            // S = Q K^T, with the dQ(m-1) atomics spread over its 12 k-steps
            clear(tSrS);
            // kOneCopy: the first iteration adds zeros into its own m-block rows (a valid, zero-initialised tile)
            ElementAccum* const dq_prev = dqacc_base + int64_t(kOneCopy && !has_prev ? m_block : m_block - 1) * (kBlockM * kHeadDim);
            if constexpr (FA3_B192_ATM == 2) { if (has_prev) { dq_atomics(dq_prev, 0, 48); } }
            if ((kOneCopy || has_prev) && (FA3_B192_ATM == 0 || FA3_B192_ATM == 1)) {
                gemm_sdp<FA3_B192_DEPTH_S, bool(FA3_B192_KPRO)>(tSrS, S_aA, S_aB, S_bA, S_bB, [&](int s) {
                    if constexpr (FA3_B192_ATM == 0) { dq_atomics(dq_prev, 4 * s, 4 * s + 4); }
                    else { dq_atomics(dq_prev, 2 * s, 2 * s + 2); }
                }, Kpre);
            } else {
                gemm_sdp<FA3_B192_DEPTH_S, bool(FA3_B192_KPRO)>(tSrS, S_aA, S_aB, S_bA, S_bB, noop, Kpre);
            }
            if (seqlenk_partial || m_block < m_block_diag_max) {
                mask.template apply<true /*Seqlenk_mask*/, Is_causal, false>(tSrS, m_block, n_block);
            }
            if constexpr (FA3_B192_PREFMA) {
                #pragma unroll
                for (int idx = 0; idx < 32; ++idx) {
                    int const v = idx & 7, i = (idx >> 3) & 1, j = idx >> 4;
                    tSrS(v, i, j) = tSrS(v, i, j) * params.softmax_scale_log2 - lse[i][(v >> 1) & 1];
                }
            }
            auto exp_one = [&](int idx) {   // value idx = v + 8 (i + 2 j), row (i, f = bit 1 of v)
                int const v = idx & 7, i = (idx >> 3) & 1, j = idx >> 4;
                if constexpr (FA3_B192_PREFMA) { tSrS(v, i, j) = exp2f(tSrS(v, i, j)); }
                else { tSrS(v, i, j) = exp2f(tSrS(v, i, j) * params.softmax_scale_log2 - lse[i][(v >> 1) & 1]); }
            };
            if constexpr (!FA3_B192_EXPDP && !FA3_B192_PSTORE) {
                #pragma unroll
                for (int idx = 0; idx < 32; ++idx) { exp_one(idx); }
            }
            // D: dO[m] visible
            if constexpr (!FA3_B192_NOD) {
                if ((do_ldr && has_prev) || (FA3_B192_PRO2 && !has_prev)) { flash::cp_async_wait<0>(); }
                __ppu_barrier_sync(0, NumMmaThreads, FA3_B192_FC_D);
            }
            // dP = dO V^T (hooks: exp2, values idx * 12 / 32 == k-step)
            if constexpr (FA3_B192_DPSUM_INIT) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        #pragma unroll
                        for (int v = 0; v < 8; ++v) { tdPrdP(v, i, j) = -dps[i][(v >> 1) & 1]; }
                    }
                }
            } else { clear(tdPrdP); }
            auto dp_gemm = [&](auto with_atm) {
            gemm_sdp<FA3_B192_DEPTH_DP>(tdPrdP, P_aA, P_aB, P_bA, P_bB, [&](int s) {
                if constexpr (decltype(with_atm)::value) {
                    if constexpr (FA3_B192_ATM == 1) { dq_atomics(dq_prev, 24 + 2 * s, 24 + 2 * s + 2); }
                    if constexpr (FA3_B192_ATM == 3) { dq_atomics(dq_prev, 4 * s, 4 * s + 4); }
                }
                if constexpr (FA3_B192_PSTORE && FA3_B192_EXP12) {
                    // word w = values 2 w, 2 w + 1 (exp2 at k-step idx * 12 / 32), stored one k-step later (or after the GEMM)
                    #pragma unroll
                    for (int idx = 0; idx < 32; ++idx) { if (idx * 12 / 32 == s) { exp_one(idx); } }
                    #pragma unroll
                    for (int w = 0; w < 16; ++w) {
                        if ((2 * w + 1) * 12 / 32 + 1 == s) {
                            int const f = w & 1, e = (w >> 1) & 1, i = (w >> 2) & 1, j = w >> 3, v = 2 * f + 4 * e;
                            *reinterpret_cast<uint32_t*>(sP + (st_base + 64 * j + 512 * f + 1024 * e + 2048 * i)) = pack2(tSrS(v, i, j), tSrS(v + 1, i, j));
                        }
                    }
                } else
                if constexpr (FA3_B192_PSTORE) {
                    #pragma unroll
                    static constexpr int kE = FA3_B192_EXPSTEPS;
                    static_assert(kE >= 4 && kE <= 11);
                    for (int idx = 0; idx < 32; ++idx) { if (idx * kE / 32 == s) { exp_one(idx); } }
                    #pragma unroll
                    for (int w = 0; w < 16; ++w) {
                        if (kE + w * (12 - kE) / 16 == s) {
                            int const f = w & 1, e = (w >> 1) & 1, i = (w >> 2) & 1, j = w >> 3, v = 2 * f + 4 * e;
                            *reinterpret_cast<uint32_t*>(sP + (st_base + 64 * j + 512 * f + 1024 * e + 2048 * i)) = pack2(tSrS(v, i, j), tSrS(v + 1, i, j));
                        }
                    }
                } else
                if constexpr (FA3_B192_EXPDP) {
                    #pragma unroll
                    for (int idx = 0; idx < 32; ++idx) { if (idx * 12 / 32 == s) { exp_one(idx); } }
                }
            });
            };
            if constexpr (kOneCopy && FA3_B192_ATM == 1) { dp_gemm(cute::true_type{}); }
            else if (has_prev && (FA3_B192_ATM == 1 || FA3_B192_ATM == 3)) { dp_gemm(cute::true_type{}); } else { dp_gemm(cute::false_type{}); }
            if constexpr (FA3_B192_PSTORE && FA3_B192_EXP12) {
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    if ((2 * w + 1) * 12 / 32 + 1 >= 12) {
                        int const f = w & 1, e = (w >> 1) & 1, i = (w >> 2) & 1, j = w >> 3, v = 2 * f + 4 * e;
                        *reinterpret_cast<uint32_t*>(sP + (st_base + 64 * j + 512 * f + 1024 * e + 2048 * i)) = pack2(tSrS(v, i, j), tSrS(v + 1, i, j));
                    }
                }
            }
            // FA3_B192_QTPRE: dK's Q^T fragments of its first k-steps (Q[m] is visible since E and not rewritten before QFREE)
            static constexpr int kQtPre = FA3_B192_QTPRE;
            uint32_t Qtpre[kQtPre > 0 ? kQtPre : 1][3][4];
            if constexpr (kQtPre > 0) {
                #pragma unroll
                for (int s2 = 0; s2 < kQtPre; ++s2) { ld_kv_b(Qtpre[s2], K_xA, K_xB, s2); }
            }
            // dS = P (dP - dPsum); P, dS -> bf16 -> smem (PDS4)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        if constexpr (FA3_B192_DPSUM_INIT) { tdPrdP(v, i, j) = tSrS(v, i, j) * tdPrdP(v, i, j); }
                        else { tdPrdP(v, i, j) = tSrS(v, i, j) * (tdPrdP(v, i, j) - dps[i][(v >> 1) & 1]); }
                    }
                }
            }
            {
                uint32_t pw[16], dw[16];   // word w = f + 2 e + 4 (i + 2 j): values (2 f + 4 e, + 1) of atom (i, j)
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    int const f = w & 1, e = (w >> 1) & 1, i = (w >> 2) & 1, j = w >> 3, v = 2 * f + 4 * e;
                    if constexpr (!FA3_B192_PSTORE) { pw[w] = pack2(tSrS(v, i, j), tSrS(v + 1, i, j)); }
                    dw[w] = pack2(tdPrdP(v, i, j), tdPrdP(v + 1, i, j));
                }
                if constexpr (FA3_B192_PSB) { __ppu_sched_bound(); }
                #pragma unroll
                for (int w = 0; w < 16; ++w) {
                    int const f = w & 1, e = (w >> 1) & 1, i = (w >> 2) & 1, j = w >> 3;
                    int const off = st_base + 64 * j + 512 * f + 1024 * e + 2048 * i;
                    if constexpr (!FA3_B192_PSTORE) { *reinterpret_cast<uint32_t*>(sP + off) = pw[w]; }
                    *reinterpret_cast<uint32_t*>(sdS + off) = dw[w];
                }
            }
            // B: P / dS visible
            __ppu_barrier_sync(0, NumMmaThreads, FA3_B192_FC);
            // dK += dS^T Q; this warp's Q[m] reads are done after it
            gemm_kv<FA3_B192_DEPTH_KV, kQtPre>(tdKrdK, sdS_kv, K_xA, K_xB, noop, Qtpre);
            if (has_next && !q_ldr) { __ppu_barrier_arrive(kQFree, NumMmaThreads, FA3_B192_FC); }
            // dV += P^T dO; the Q loaders request Q[m+1] once every warp is past its dK(m) GEMM
            auto dv_hook = [&](int s) {
                if constexpr (FA3_B192_AIUSPREAD) {
                    static_assert(FA3_B192_QSTEP + 6 <= 8, "Q requests must fit the dV k-steps");
                    if (s >= FA3_B192_QSTEP && s < FA3_B192_QSTEP + 6 && has_next && q_ldr) {
                        if (s == FA3_B192_QSTEP) { __ppu_barrier_sync(kQFree, NumMmaThreads, FA3_B192_FC); }
                        if constexpr (!(FA3_B192_PROBE_NOLD & 1)) { aiu_round(sQ, gQ, desc_q, (m_block + 1) * kBlockM, warp, s - FA3_B192_QSTEP); }
                        if (s == FA3_B192_QSTEP + 6 - 1) { cute::cp_async_fence(); }
                    }
                } else
                if (s == FA3_B192_QSTEP && has_next && q_ldr) {
                    __ppu_barrier_sync(kQFree, NumMmaThreads, FA3_B192_FC);
                    aiu_tile(sQ, gQ, desc_q, (m_block + 1) * kBlockM, warp, Int<NL>{});
                    cute::cp_async_fence();
                }
            };
            if constexpr (FA3_B192_AIUCOPY) {
                if (q_ldr && has_next) { gemm_kv<FA3_B192_DEPTH_KV>(tdVrdV, sP_kv, V_xA, V_xB, dv_hook); }
                else { gemm_kv<FA3_B192_DEPTH_KV>(tdVrdV, sP_kv, V_xA, V_xB, noop); }
            } else {
                gemm_kv<FA3_B192_DEPTH_KV>(tdVrdV, sP_kv, V_xA, V_xB, dv_hook);
            }
            if (has_next && !do_ldr) { __ppu_barrier_arrive(kDOFree, NumMmaThreads, FA3_B192_FC); }
            if constexpr (FA3_B192_DQLAST) {
                // dQ(m) = dS(m) K (dS(m) visible since barrier B); the dO loaders request dO[m+1] once every warp is past
                // its dV(m) GEMM. The atomics go out from the next iteration's S GEMM (or after the loop).
                clear(tdQrdQ);
                auto dq_hook = [&](int s) {
                    if constexpr (FA3_B192_AIUSPREAD) {
                        static_assert(FA3_B192_DOSTEP + 6 <= 8, "dO requests must fit the dQ k-steps");
                        if (s >= FA3_B192_DOSTEP && s < FA3_B192_DOSTEP + 6 && do_ldr && has_next) {
                            if (s == FA3_B192_DOSTEP) { __ppu_barrier_sync(kDOFree, NumMmaThreads, FA3_B192_FC); }
                            if constexpr (!(FA3_B192_PROBE_NOLD & 2)) { aiu_round(sdO, gdO, desc_do, (m_block + 1) * kBlockM, warp - (NumMmaWarps - NL), s - FA3_B192_DOSTEP); }
                            if (s == FA3_B192_DOSTEP + 6 - 1) { cute::cp_async_fence(); }
                        }
                    } else
                    if (s == FA3_B192_DOSTEP && do_ldr && has_next) {
                        __ppu_barrier_sync(kDOFree, NumMmaThreads, FA3_B192_FC);
                        aiu_tile(sdO, gdO, desc_do, (m_block + 1) * kBlockM, warp - (NumMmaWarps - NL), Int<NL>{});
                        cute::cp_async_fence();
                    }
                };
                if constexpr (FA3_B192_AIUCOPY) {
                    if (do_ldr && has_next) { gemm_dq<FA3_B192_DEPTH_DQ>(tdQrdQ, sdS_dq, Q_xA, Q_xB, dq_hook); }
                    else { gemm_dq<FA3_B192_DEPTH_DQ>(tdQrdQ, sdS_dq, Q_xA, Q_xB, noop); }
                } else {
                    gemm_dq<FA3_B192_DEPTH_DQ>(tdQrdQ, sdS_dq, Q_xA, Q_xB, dq_hook);
                }
            }
        }
        if constexpr (!FA3_B192_DQLAST) {
            // the last m-block's dQ (dS of m_block_max - 1 is visible: barrier B of the last iteration)
            clear(tdQrdQ);
            gemm_dq<FA3_B192_DEPTH_DQ>(tdQrdQ, sdS + dq_lane, Q_xA0, Q_xB0, noop);
        }
        dq_atomics(dqacc_base + int64_t(m_block_max - 1) * (kBlockM * kHeadDim), 0, 48);
        #pragma unroll
        for (int i = 0; i < size(tdKrdK); ++i) { tdKrdK(i) *= params.softmax_scale; }
        return true;
    }
};

}  // namespace flash
