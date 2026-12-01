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
#ifdef FLASHATTENTION_QSA_FP8
#include "qsa/fp8_mma.h"
#endif
#ifdef USE_PPU
#include "qsa/mma_sm80_m8.h"
#endif

#if defined(USE_PPU) && USE_AIU
namespace cute {

template<class Element, int Rows, int Cols, bool Swap, bool Transpose, int Stages>
struct HD128TeamTsmLoad : PPU0015_TSM_LD_SWZL<Element, Rows, Cols, Swap, Transpose, Stages> {
    using Base = PPU0015_TSM_LD_SWZL<Element, Rows, Cols, Swap, Transpose, Stages>;

    CUTE_HOST_DEVICE static int offset(int a, int b, int cube = 0, int stage = 0) {
        return Rows * Cols * (cube + stage * Stages) + (Transpose ? a * Cols + b : b * Cols + a);
    }

    CUTE_HOST_DEVICE static void issue(void* dst, int address) {
        PPU0015_TSM_LD_SWZL_IMPL<Element, Transpose, Base::Swap32>()(
            reinterpret_cast<int*>(dst), address, Base::lbo, Base::sbo, Base::swzl_mode);
    }
};

template<class Element, int Rows, int Cols, bool Swap, bool Transpose, int Stages>
struct Copy_Traits<HD128TeamTsmLoad<Element, Rows, Cols, Swap, Transpose, Stages>>
    : Copy_Traits<PPU0015_TSM_LD_SWZL<Element, Rows, Cols, Swap, Transpose, Stages>> {
    using Op = HD128TeamTsmLoad<Element, Rows, Cols, Swap, Transpose, Stages>;

    template<class Coord, int... I>
    CUTE_HOST_DEVICE static int offset(Coord const& coord, seq<I...>) {
        return Op::offset(int(get<I>(coord))...);
    }

    template<class TS, class SL, class TD, class DL>
    CUTE_HOST_DEVICE friend void copy_unpack(Copy_Traits const&, Tensor<TS, SL> const& src, Tensor<TD, DL>& dst) {
        auto const& it = src.data();
        Op::issue(raw_pointer_cast(dst.data()), tsm_load_address(it.ptr_.address, offset(it.coord_, tuple_seq<decltype(it.coord_)>{})));
    }
};

} // namespace cute
#endif

namespace flash {

using namespace cute;

#if defined(USE_PPU) && USE_AIU
// The last K tile supplies the initial row max. Use online softmax for a short tail.
CUTLASS_HOST_DEVICE constexpr bool hd128_use_fixed_reference(int seqlen_k) {
    int const tail = seqlen_k % 64;
    return tail == 0 || tail >= 16;
}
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
#ifdef FLASHATTENTION_QSA_FP8
    static constexpr bool Is_QSA_FP8 = Is_QSA && Is_FP8;
#else
    static constexpr bool Is_QSA_FP8 = false;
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
    static constexpr int PvPrefetch = ArchTag::kMinComputeCapability == 89
        && std::is_same_v<Element, cutlass::bfloat16_t> && kHeadDim == 128 && kHeadDimV == 128
        && kBlockN == 64 && kNWarps == 4 && kStages == 1 && !Q_in_regs
        && !PagedKV && !AppendKV && !Split && !Is_QSA && !Is_causal && !Is_local && !Has_softcap ? 2 : 0;
    static constexpr bool DelayVWait = kStages == 1 && (kHeadDim <= 96 || (kHeadDim <= 128 && PagedKV));

    // Keep SM80 QSA on the standard online-softmax rescale path. SM80 hdim64 local keeps it too:
    // with FA4SkipRescaleO it is 1-4% slower on windowed training shapes.
    static constexpr bool FA4SkipRescaleO = !Is_FP8 && !(Is_QSA && ArchTag::kMinComputeCapability == 80) && (
        (kBlockM >  16 && (ArchTag::kMinComputeCapability >= 89 || (kHeadDim != 64 && kHeadDim != 192) || (kHeadDim == 64 && kHeadDimV == 64 && kNWarps == 2 && !Q_in_regs && !Is_local))) ||   // prefill
        (kBlockM == 16 && (ArchTag::kMinComputeCapability >= 89 && kHeadDim == 256))  // decode
    );
#endif

    using SeqlenInfo_t = flash::SeqlenInfoQKNewK<Varlen, AppendKV>;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local, PackGQA, Split, Is_QSA>;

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
                    MMA_Atom<PPU0015_16x16x32_F32E4M3E4M3F32_TN>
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
#else
    using MMA_Atom_Arch = MMA_Atom_Default;
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    static constexpr int kMmaM = Is_QSA ? size<0>(typename MMA_Atom_Arch::Shape_MNK{}) : 16;
#else
    static constexpr int kMmaM = 16;
#endif
    using TiledMma = TiledMMA<
        MMA_Atom_Arch,
        std::conditional_t<QsaReplicateQK,
                           Layout<Shape<_1, Int<kNWarps>, _1>>,
                           Layout<Shape<Int<kNWarps>,_1,_1>>>,
        std::conditional_t<QsaReplicateQK,
                           Tile<Int<kBlockM>, Int<16 * kNWarps>, _16>,
        std::conditional_t<std::is_same_v<Element, cutlass::float_e4m3_t>,
                           Tile<Int<kMmaM * kNWarps>, _16, _32>,
                           Tile<Int<kMmaM * kNWarps>, _16, _16>>>>;

    // Replicate a complete wider QK tile; PV still partitions output columns.
    using TiledMmaQK = std::conditional_t<QsaReplicateQK && kBlockN == 32,
        TiledMMA<MMA_Atom_Arch, Layout<Shape<_1, _1, _1>>, Tile<Int<kBlockM>, _16, _16>>,
        TiledMma>;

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
    using SmemLayoutQ = std::conditional_t<DecoupledD256Tuning, D256PairedQLayout::Layout, SmemLayoutQDefault>;
#else
    using SmemLayoutQ = SmemLayoutQDefault;
#endif
    using SmemLayoutK = std::conditional_t<!PagedKV || PagedKVAiu,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, make_shape(shape<1>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})))>;

#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
    using SmemLayoutV_ROW_Default = std::conditional_t<!PagedKV || PagedKVAiu,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{})))>;
    // FP8 QSA alone uses padded row-major V.
    static constexpr int VSmemStride = kHeadDimV + 16;
    using SmemLayoutV_ROW = std::conditional_t<Is_QSA_FP8,
        Layout<Shape<Int<kBlockN>,Int<kHeadDimV>,Int<kStages>>, Stride<Int<VSmemStride>,_1,Int<kBlockN*VSmemStride>>>, SmemLayoutV_ROW_Default>;
    // Transposed view of SmemLayoutV_ROW. Under FP8 (V-direct) it only shapes
    // the tOrV B fragment and tOsVt (never consumed); BF16 uses it for the
    // tOsVt smem reads.
    static constexpr auto make_smem_layout_vt() {
        if constexpr (Is_QSA_FP8) {
            static_assert(kBlockN == 32);
            return tile_to_shape(
                composition(Swizzle<1, 4, 3>{}, Layout<Shape<_8, _32>, Stride<_32, _1>>{}),
                make_shape(Int<kHeadDimV>{}, Int<kBlockN>{}, Int<kStages>{}));
        } else {
            return composition(SmemLayoutV_ROW{},
                make_ordered_layout(make_shape(shape<1>(TileShape_MNK_PV{}), shape<2>(TileShape_MNK_PV{}), Int<kStages>{}),
                                    Step<_2, _1, _3>{}));
        }
    }
    using SmemLayoutVt = decltype(make_smem_layout_vt());
    using SmemLayoutV = std::conditional_t<V_colmajor, SmemLayoutVt, SmemLayoutV_ROW>;
#else
    using SmemLayoutV = std::conditional_t<!PagedKV || PagedKVAiu,
        decltype(tile_to_shape(SmemLayoutAtomQKV{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{}))),
        decltype(tile_to_shape(SmemLayoutAtomQKVSwizzle{}, make_shape(shape<2>(TileShape_MNK_PV{}), shape<1>(TileShape_MNK_PV{}), Int<kStages>{})))>;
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
    static constexpr bool QsaTsmQ = QsaConfig::TsmQ && Is_QSA && PackGQA;
    static constexpr bool QsaTsmKV = QsaConfig::TsmKV && Is_QSA && !PagedKVAiu;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    static constexpr bool QsaTsmK = (QsaConfig::TsmKV || QsaConfig::NativeK) && Is_QSA && !PagedKVAiu;
    using SmemCopyAtomQ = std::conditional_t<!PackGQA || QsaTsmQ, Copy_Atom<SmemCopyOpQ, Element>, std::conditional_t<Is_QSA && kBlockM == 8, Copy_Atom<PPU_U32x2_LDSM_N, Element>, SmemCopyAtom>>;
#else
    static constexpr bool QsaTsmK = QsaTsmKV;
    using SmemCopyAtomQ = std::conditional_t<!PackGQA || QsaTsmQ, Copy_Atom<SmemCopyOpQ, Element>, std::conditional_t<QsaReplicateQK && kBlockM == 8, Copy_Atom<PPU_U32x2_LDSM_N, Element>, SmemCopyAtom>>;
#endif
    using SmemCopyAtomK = std::conditional_t<!PagedKV || PagedKVAiu || QsaTsmK, Copy_Atom<SmemCopyOpK, Element>, SmemCopyAtom>;
    using SmemCopyAtomKVt = std::conditional_t<Is_QSA_FP8, SmemCopyAtom,
        std::conditional_t<!PagedKV || PagedKVAiu || QsaTsmKV, Copy_Atom<SmemCopyOpKVt, Element>, SmemCopyAtomTransposed>>;
#else
    static constexpr bool QsaTsmQ = false, QsaTsmKV = false, QsaTsmK = false;
    using SmemCopyAtomQ = SmemCopyAtom;
    using SmemCopyAtomK = SmemCopyAtom;
    using SmemCopyAtomKVt = SmemCopyAtomTransposed;
#endif

    // We use CACHEGLOBAL instead of CACHEALWAYS for both Q and K/V, since we won't be reading
    // from the same address by the same threadblock. This is slightly faster.
    using GmemCopyAtom = Copy_Atom<std::conditional_t<
        Has_cp_async,
        PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>,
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
    using GmemTiledCopyKV = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_KV, Element>{},
                        Layout<Shape <_1,_1>,
                               Stride<_1,_1>>{},
                        Layout<Shape <Int<kBlockN>, Int<kBlockKGmem>>>{}));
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

    struct CUTE_ALIGNAS(128) TensorStorageSeparateQV {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
    };
    using TensorStorageDefault = std::conditional_t<Share_QV_Smem, TensorStorageSharedQV, TensorStorageSeparateQV>;
    static constexpr bool Share_KV_Smem = Is_QSA_FP8 && QsaConfig::ShareKV;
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
    using TensorStorageBase = std::conditional_t<Is_QSA_FP8,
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
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        if constexpr (!ReuseTokens && Is_QSA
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
        int const n_block_min = get<0>(n_block_min_max);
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
        int const bidb_kv = params.kv_batch_idx == nullptr ? bidb : params.kv_batch_idx[bidb];
        Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen_info.offset_q * get<0>(params.stride_Q)), params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor gQ = local_tile(make_mix_tensor_like(mQ), select<0, 2>(TileShape_MNK{}), make_coord(m_block, _0{}));  // (M, K)
        Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K + seqlen_info.offset_k * get<0>(params.stride_K)), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        Tensor gK = local_tile(make_mix_tensor_like(mK), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (N, K, _)
        auto ptr_V = params.ptr_V;
        if constexpr (Is_QSA_FP8) { ptr_V += (blockIdx.x % QsaConfig::VParts) * kHeadDimV; }
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
        Tensor gV = [&]() -> auto {
            if constexpr (V_colmajor) {
                Tensor mV = make_tensor(make_gmem_ptr(ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), select<1, 0, 2, 3>(params.shape_K), select<1, 0, 2, 3>(params.stride_V))(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
                return local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK{}), make_coord(_0{}, _));  // (K, N, _)
            } else {
                Tensor mV = make_tensor(make_gmem_ptr(ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
                return local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K, _)
            }
        }();
#else
        Tensor mV = make_tensor(make_gmem_ptr(ptr_V + seqlen_info.offset_k * get<0>(params.stride_V)), shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb_kv : 0);
        Tensor gV = local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));  // (N, K, _)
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
        int const qk_thread_idx = QsaReplicateQK ? (thread_idx & 31) : thread_idx;
        auto thr_mma_qk = tiled_mma_qk.get_slice(qk_thread_idx);

        // Allocate "fragments/descriptors"
        Tensor tSrQ = thr_mma_qk.partition_fragment_A(sQ);

#if defined(USE_PPU) && USE_AIU
        if constexpr (ArchTag::kMinComputeCapability >= 89) {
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
        } else {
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
        int const qk_tid_thread_slice = QsaReplicateQK ? 0 : tid_thread_slice;
        // Copy Atom retiling
        auto smem_tiled_copy_Q = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_qk);
        auto smem_thr_copy_Q = !PackGQA || QsaTsmQ ? smem_tiled_copy_Q.get_thread_slice(qk_tid_thread_slice) : smem_tiled_copy_Q.get_thread_slice(qk_thread_idx);
        auto smem_tiled_copy_K = make_tiled_copy_B(SmemCopyAtomK{}, tiled_mma_qk);
        auto smem_tiled_copy_V = make_tiled_copy_B(SmemCopyAtomKVt{}, tiled_mma);
#if defined(USE_PPU) && USE_AIU
        auto smem_thr_copy_K = !PagedKV || PagedKVAiu || QsaTsmK ? smem_tiled_copy_K.get_thread_slice(qk_tid_thread_slice) : smem_tiled_copy_K.get_thread_slice(qk_thread_idx);
        auto smem_thr_copy_V = Is_QSA_FP8 ? smem_tiled_copy_V.get_thread_slice(thread_idx)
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
            if constexpr (QsaTsmQ) {
                return smem_thr_copy_Q.partition_S(make_mix_tensor_like(make_tensor(sQ.data(), make_layout(shape(sQ)))));
            } else if constexpr (!PackGQA) {
                return smem_thr_copy_Q.partition_S(make_mix_tensor_like(sQ));
            } else {
                return smem_thr_copy_Q.partition_S(sQ);
            }
        }();
#if defined(USE_PPU) && USE_AIU
        Tensor tSsK = [&]() -> auto {
            if constexpr (QsaTsmK) {
                return smem_thr_copy_K.partition_S(make_mix_tensor_like(make_tensor(sK.data(), make_layout(shape(sK)))));
            } else if constexpr (!PagedKV || PagedKVAiu) {
                return smem_thr_copy_K.partition_S(make_mix_tensor_like(sK));
            } else {
                return smem_thr_copy_K.partition_S(sK);
            }
        }();
        Tensor tOsVt = [&]() -> auto {
            if constexpr (QsaTsmKV) {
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
                    using PackGQAt = flash::PackGQAManager<kBlockM, kHeadDim, NumMmaThreads, Element, Is_QSA, QsaConfig>;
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
            using PackGQAt = flash::PackGQAManager<get<0>(TileShape_MNK{}), get<2>(TileShape_MNK{}), NumMmaThreads, Element, Is_QSA
            , QsaConfig
            >;
            PackGQAt::load_Q(mQ, sQ, params.qhead_per_khead_divmod, thread_idx, seqlen_q, m_block);
        }
        cute::cp_async_fence();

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
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
        PagedKVManager_t paged_kv_manager = [&]() -> auto {
            if constexpr (PagedKV) {
                return PagedKVManager_t(
                    params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
                    params.ptr_K, params.shape_K, params.stride_K,
                    ptr_V, params.headdim_v, params.stride_V,
                    params.page_size_divmod, params.page_size_divmod,
                    bidb_kv, bidh_kv, paged_kv_thread_idx, Is_QSA ? std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) : seqlen_info.seqlen_k, seqlen_info.leftpad_k,
                    0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/,
                    seqlen_info.offset_q, m_block
                );
            } else {// not used, only for passing build check
                return PagedKVManager_t(
                    params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
                    params.ptr_K, params.shape_K, params.stride_K,
                    ptr_V, params.headdim_v, params.stride_K,
                    params.page_size_divmod, params.page_size_divmod,
                    bidb_kv, bidh_kv, paged_kv_thread_idx, Is_QSA ? std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) : seqlen_info.seqlen_k, seqlen_info.leftpad_k,
                    0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/,
                    seqlen_info.offset_q, m_block
                );
            }
        }();
#else
        PagedKVManager_t paged_kv_manager(
            params.ptr_pagetable, params.shape_pagetable, params.stride_pagetable,
            params.ptr_K, params.shape_K, params.stride_K,
            ptr_V, params.headdim_v, params.stride_V,
            params.page_size_divmod,
            params.page_size_divmod /*blockN_per_page_size_divmod, not used since we don't use TMA*/,
            bidb_kv, bidh_kv, paged_kv_thread_idx, Is_QSA ? std::min(seqlen_info.seqlen_k, int(get<1>(params.shape_pagetable))) : seqlen_info.seqlen_k, seqlen_info.leftpad_k,
            0 /*bidb_kv_idx, not used since we don't use TMA for Sm8x*/,
            seqlen_info.offset_q, m_block
        );
#endif

        auto load_K = [&] (int const n_block, int const smem_pipe_write, auto need_seqlenk_masking_type) {
            static constexpr bool Seqlenk_mask = decltype(need_seqlenk_masking_type)::value;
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
            } else {
                return softmax.finalize(v_descale);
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
                __syncthreads();
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (DecoupledD256Tuning) {
                    auto const* smem_q = cute::raw_pointer_cast(sQ.data());
                    // Q0 stays in the first D128 pair until each QK step needs it.
                    cute::for_each(cute::make_int_sequence<15>{}, [&](auto i) {
                        constexpr int atom = 1 + decltype(i)::value;
                        auto q = tSrQ(_, _0{}, Int<atom>{});
                        D256PairedQLayout::load_fragment<atom>(smem_q, warp_idx, q);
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
            __syncthreads();  // Make sure all threads have read smem_q before loading V
        }

        // For persistent, make sure all threads have finished reading smem_o
        if constexpr (!Share_QV_Smem) { __syncthreads(); }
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
            // First PV skips fully invalid V groups, so WG0 alone stages V.
            if (c_ready_group == 0) {
                load_V(n_block, 0, cute::true_type{} /*Seqlenk_mask*/);
                cute::cp_async_fence();
                flash::cp_async_wait<0>();
                __ppu_barrier_sync(14, 128, 15u);
                publish_ready(0);
            }
        } else
#endif
        // Note, using the for_each() function here to ensure `stage` is of type Int<x>.
        for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
            static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
            static constexpr bool Is_last_stage = CUTE_STATIC_V(stage) == kStages - 1;
            if constexpr (!Share_QV_Smem || !Is_first_stage) {
                if (Is_first_stage || n_block - stage >= n_block_min) {
                    load_K(n_block - stage, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                }
                // We want the fence outside the if statement to have a fixed number of cp.async commits.
                // so that we can wait with the correct number of outstanding commits.
                cute::cp_async_fence();
            }
            if constexpr (!Is_last_stage) {
                if (Is_first_stage || n_block - stage >= n_block_min) {
                    load_V(n_block - stage, stage, cute::bool_constant<Is_first_stage>{} /*Seqlenk_mask*/);
                }
                cute::cp_async_fence();
            }
        });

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
            if (n_block - kStages >= n_block_min) {
                load_K(n_block - kStages, kStages > 1 ? smem_pipe_write : 0, cute::false_type{} /*Seqlenk_mask*/);
            }
            cute::cp_async_fence();
        };

        auto sync_threads = [] {
            if constexpr (Is_QSA_FP8 && QsaConfig::FixedGroup && QsaConfig::Group == 6) {
                static_assert(NumMmaThreads == 32);
                __syncwarp();
            } else
#if defined(USE_PPU) && USE_AIU
            if constexpr (PvPrefetch > 0) {
                // Async copies have their own wait, and preceding TSM reads
                // have already been consumed by the QK or PV MMA.
                __ppu_barrier_sync(0, NumMmaThreads, 0);
            } else
#endif
            {
                __syncthreads();
            }
        };

        auto sync = [&] {
            flash::cp_async_wait<kStages * 2 - 2>();
            sync_threads();
        };

        clear(tOrO);
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        bool defer_v_wait = false;
        if constexpr (QsaConfig::AdaptiveVWait) {
            int64_t const cache_tokens = int64_t(get<0>(params.shape_K)) * get<3>(params.shape_K);
            defer_v_wait = cache_tokens >= int64_t(get<0>(params.shape_Q)) * 1024;
        }
#endif

        auto fwd_step = [&](int const n_block, auto mask_fn, auto is_first_iter_type, auto check_inf_type) {
            static constexpr bool Is_first_iter = decltype(is_first_iter_type)::value;
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            static constexpr bool UseScheduledPv = DecoupledD256Tuning && !Is_first_iter;
#endif
            static constexpr bool TrimHighRows = Is_QSA_FP8 && QsaConfig::FixedGroup && QsaConfig::Group == 6;
            static constexpr bool Check_inf = decltype(check_inf_type)::value || TrimHighRows;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            static constexpr bool QsaTileIndexPipeline = Is_QSA && PagedKV
                && QsaConfig::DirectIndex && !PagedKVAiu && kStages == 1
                && (!QsaTsmQ || QsaTsmKV || QsaConfig::RowBytes != 256);
            std::conditional_t<QsaTileIndexPipeline,
                typename PagedKVManager_t::TensorQsaTokens, cute::tuple<>> qsa_k_next_tokens;
            auto load_K_next_prefetched = [&] {
                if (n_block - kStages >= n_block_min) {
                    if constexpr (QsaTileIndexPipeline) {
                        paged_kv_manager.template load_page_table<false>(n_block - kStages);
                        paged_kv_manager.template load_K<false, true>(
                            n_block - kStages, sK(_, _, _0{}), qsa_k_next_tokens);
                    } else {
                        load_K(n_block - kStages, kStages > 1 ? smem_pipe_write : 0, cute::false_type{} /*Seqlenk_mask*/);
                    }
                }
                cute::cp_async_fence();
            };
#endif
            Tensor tSrS = partition_fragment_C(tiled_mma_qk, select<0, 1>(TileShape_MNK{}));
            clear(tSrS);
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            Tensor q0_prefetched = make_tensor_like(tSrQ(_, _0{}, _0{}));
            if constexpr (DecoupledD256Tuning) {
                // Q0 is independent of the next KV stage's readiness.
                asm volatile("" ::: "memory");
                D256PairedQLayout::load_fragment<0>(cute::raw_pointer_cast(sQ.data()), warp_idx, q0_prefetched);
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
            sync();
            auto load_V_next = [&] {
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
                if constexpr (!UseDecoupled) {
#endif
                if (n_block - kStages + 1 >= n_block_min) {
                    load_V(n_block - kStages + 1, kStages > 1 ? smem_pipe_write : 0, cute::bool_constant<Is_first_iter && kStages == 1>{} /*Seqlenk_mask*/);
                }
                cute::cp_async_fence();
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (QsaTileIndexPipeline) {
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
            if constexpr (Is_QSA_FP8 && !Share_KV_Smem) { load_V_next(); }
            auto qk_prefetch = [&] {
                if constexpr (!Is_QSA_FP8) { load_V_next(); }
            };
            Tensor tSrQ_cur = cute::conditional_return<Q_in_regs>(tSrQ, thr_mma_qk.partition_fragment_A(sQ));
            Tensor tSrK = thr_mma_qk.partition_fragment_B(sK(_, _, _0{}));
#ifdef USE_PPU
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (DecoupledD256Tuning) {
                flash::gemm_sm80_d256_qk_prefetch4(
                    tSrS, tSrQ_cur, tSrK, tSsK(_, _, _, smem_pipe_read),
                    tiled_mma_qk, smem_tiled_copy_K, smem_thr_copy_K, q0_prefetched);
            } else
#endif
            if constexpr (PagedKVAiu && (kBlockN != kBlockNPagedPerAiuLoad)) {
                flash::gemm_sm80_kv_paged_aiu<kBlockN, kBlockNPagedPerAiuLoad, kHeadDim, kBlockKGmem, Q_in_regs>(
                    tSrS, tSrQ_cur, tSrK, tSsQ, tSsK(_, _, _, kStages > 1 ? smem_pipe_read : 0),
                    tiled_mma_qk, smem_tiled_copy_Q, smem_tiled_copy_K, smem_thr_copy_Q, smem_thr_copy_K, qk_prefetch
                );
            } else {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                flash::gemm_sm80<Q_in_regs, false, false,
                    Is_QSA && !QsaReplicateQK ? QsaConfig::PrefetchB : 1>(
#else
                flash::gemm_sm80<Q_in_regs>(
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
            if constexpr (Is_QSA_FP8) {
                sync_threads();
                if constexpr (Share_KV_Smem) { load_V_next(); }
            }
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (!UseDecoupled)
#endif
            smem_pipe_write = smem_pipe_write < kStages - 1 ? smem_pipe_write + 1 : 0;
            scoremod_premask_fn(tSrS);
            if constexpr (Is_QSA_FP8) {
                if constexpr (Share_KV_Smem) { if constexpr (!TrimHighRows) { sync(); } }
                else { load_K_next(); }
                mask_fn(tSrS, n_block);
                if constexpr (TrimHighRows) {
                    // Padded high rows have no observable output. Make their
                    // probability mass identically zero, keeping the six live rows unchanged.
                #pragma unroll
                    for (int i = 0; i < size(tSrS); ++i) {
                        if ((i % 8) & 2) tSrS(i) = -INFINITY;
                    }
                }
            } else {
                // Faster to load_K before gemm if we only have 1 stage
#ifdef USE_PPU
#if defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (QsaConfig::AdaptiveVWait) {
                    if (defer_v_wait) { __syncthreads(); }
                    else { sync(); }
                    load_K_next_prefetched();
                } else
#endif
                if constexpr (kStages == 1) {
                    // Adjust the loadV wait point according to the headdim.
                    // Smaller headdim coresponds to shorter QK gemm, and  PagedKV costs longer loading time,
                    // thus we need to move the wait point farther.
                    if constexpr (DelayVWait) {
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
                mask_fn(tSrS, n_block);
            }
#ifdef USE_PPU
            auto scores_scale = [&]() {
                if constexpr (Is_QSA_FP8) {
                    return softmax.template max_get_scale<Is_first_iter, Check_inf, true>(tSrS);
                } else if constexpr (FA4SkipRescaleO) {
                    return softmax.template max_get_scale_skip<Is_first_iter, Check_inf>(tSrS);
                } else {
                    return softmax.template max_get_scale<Is_first_iter, Check_inf>(tSrS);
                }
            }();
#else
            Tensor scores_scale = softmax.template max_get_scale</*Is_first=*/Is_first_iter, Check_inf>(tSrS);
#endif
#if defined(USE_PPU) && USE_AIU
            // broadcast the per-row scales into the dead read-stage K
            // buffer immediately after they are computed. so that
            // online_softmax and rescale_o_nsplit below share a single
            // barrier-free region and the compiler can interleave the O
            // multiplies with the exp2f/FMA latency gaps of softmax.
            if constexpr (Fp8PvNsplit) {
                __syncthreads();  // K safety: all warps done reading the read-stage K
                char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data())
                                 + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                float* scale_ptr = reinterpret_cast<float*>(bcast_base + kBlockM * kBlockN);
                flash::write_scale_to_smem<kBlockM>(
                    reinterpret_cast<char*>(scale_ptr), scores_scale(0), scores_scale(1), warp_idx, lane);
                __syncthreads();  // scale visible to all warps
            }
#endif
#if defined(USE_PPU) && USE_AIU
            if constexpr (Fp8PvNsplit && !Is_first_iter) {
                char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data())
                                 + (kStages > 1 ? smem_pipe_read : 0) * (kBlockN * kHeadDim * sizeof(Element));
                const float* scale_ptr = reinterpret_cast<const float*>(bcast_base + kBlockM * kBlockN);
                softmax.template online_softmax_rescale_o_nsplit<Check_inf>(tSrS, tOrO, scale_ptr);
            } else
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (!UseScheduledPv)
#endif
            {
                if constexpr (Is_QSA_FP8) {
                    // Keep the validated QSA schedule; upstream leaves other paths opt-in.
                    softmax.template online_softmax<Is_first_iter, Check_inf, /*SeparateExp2=*/true, /*QsaFp8=*/true>(tSrS);
                } else {
                    softmax.template online_softmax</*Is_first=*/Is_first_iter, Check_inf,
                                                    /*SeparateExp2=*/Fp8PvNsplit>(tSrS);
                }
            }
#ifdef USE_PPU
            if constexpr (FA4SkipRescaleO && !Fp8PvNsplit) {
                if (softmax.need_rescale) {
                    softmax.rescale_o(tOrO, scores_scale);   // move rescale here to make mma in PV gemm interleave with exp2/add/fma
                }
            }
#endif
            if constexpr (Fp8VDirect) {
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
#endif
                    else { return flash::convert_acc<Element>(tSrS); }
                }
            }();
            Tensor tOrP = [&]() -> auto {
                if constexpr (ArchTag::kMinComputeCapability >= 89) {
                    return make_tensor_like<Element>(tOrP_acc);
                } else {
                    return make_tensor(tOrP_acc.data(), make_layout(get<0>(tSrQ.layout()), get<1>(tSrS.layout()), get<2>(tSrS.layout())));
                }
            }();
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (ArchTag::kMinComputeCapability >= 89 && !UseScheduledPv) { convert_type_out(tOrP_acc, tOrP); }
            // FIXME: Revisit the first-iteration rowsum dependency for D192/V192.
            // It reduced stack from 160 B to 16 B and latency by about 1% on fixed and packed inputs.
#else
            if constexpr (ArchTag::kMinComputeCapability >= 89) { convert_type_out(tOrP_acc, tOrP); }
#endif
#else
            Tensor tOrP_acc = make_tensor(tSrS.data(), flash::convert_layout_acc_Aregs<TiledMma>(tSrS.layout()));
            Tensor tOrP = make_tensor_like<Element>(tOrP_acc);
            convert_type_out(tOrP_acc, tOrP);
#endif
#ifdef USE_PPU
            if constexpr (!Fp8PvNsplit) {
                if constexpr ((!Is_first_iter) && (!FA4SkipRescaleO)) {
                    if constexpr (Is_QSA_FP8) { softmax.template rescale_o<true>(tOrO, scores_scale); }
                    else { softmax.rescale_o(tOrO, scores_scale); }
                }
            }
#else
            if constexpr (!Is_first_iter) { softmax.rescale_o(tOrO, scores_scale); }
#endif
            if constexpr (Is_QSA_FP8) {
                if constexpr (!Share_KV_Smem && kStages == 1) { flash::cp_async_wait<1>(); sync_threads(); }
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
            Tensor tOrV = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
#ifdef USE_PPU
            // Move the waiting of load_V_next to the point before PV gemm for better performance.
#if defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (QsaConfig::AdaptiveVWait) {
                if (defer_v_wait) { flash::cp_async_wait<1>(); __syncthreads(); }
            }
#endif
            if constexpr (DelayVWait) { flash::cp_async_wait<1>(); __syncthreads(); }
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
            if constexpr (UseDecoupled) {
                constexpr int VSourceN = UseInterleavedKVLayout ? kBlockN
                    : (PagedKVAiu ? kBlockNPagedPerAiuLoad : kBlockN);
                constexpr int VWindow = (UseScheduledPv || (DecoupledAiu16 && !UseInterleavedKVLayout)) ? 4
                    : (PagedKVAiu && kHeadDim == 192 && kHeadDimV == 192 ? 2 : 0);
                int const valid_k = Is_first_iter ? seqlen_k - n_block * kBlockN : kBlockN;
                flash::gemm_rs_sm80_decoupled<kBlockN, VSourceN, kBlockKGmem, kHeadDimV,
                        VWindow, UseScheduledPv, Check_inf, Is_first_iter>(
                    tSrS, softmax, tOrP, tOrV, tOsVt(_, _, _, smem_pipe_read),
                    tOrO, tiled_mma, smem_tiled_copy_V, smem_thr_copy_V, valid_k);
            } else
#endif
#ifdef FLASHATTENTION_QSA_FP8
            if constexpr (Is_QSA_FP8) {
                // Use FA's hardware b16 V-direct load and pi_k/pi_n mapping.
                // Preserve the QSA FP32 add and shared-tile ownership schedule.
                // The causal API sets window_size_right=0. Mask prior accumulator
                // bits with this runtime zero to keep a compiler-visible dependency
                // across six PV products without changing their operands.
                if constexpr (TrimHighRows && Share_KV_Smem) {
                    static_assert(kBlockN == 32 && kHeadDimV == 256 && kStages == 1);
                    auto load_v_fragment = [&](int nn) {
                        const auto* base = shared_storage.tensors.mainloop.smem_v.data() + nn * 16;
                        return qsa_fp8_load_v_direct<VSmemStride>(base);
                    };
                    auto pv = [&](auto &vb, int nn) {
                        auto rb = make_tensor(reinterpret_cast<Element*>(&vb), Layout<Shape<_16>>{});
                        #pragma unroll
                        for (int mm = 0; mm < size<1>(tOrO); ++mm) {
                            auto ap = tOrP(_, mm, 0);
                            auto cp = tOrO(_, mm, nn);
                            qsa_fp8_mma_fp32_add_sixhead(ap, rb, cp, 0U);
                        }
                    };
                    decltype(load_v_fragment(0)) v_fragments[16];
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) v_fragments[i] = load_v_fragment(i);
                    // Every lane has read all V operands. K may now
                    // overwrite the shared tile while PV uses registers.
                    sync_threads();
                    load_K_next();
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) pv(v_fragments[i], i);
                } else {
                    unsigned pv_dependencies[6] = {0};
                    #pragma unroll
                    for (int kk = 0; kk < kBlockN / 32; ++kk) {
                        auto load_v_fragment = [&](int nn) {
                            const auto* base = shared_storage.tensors.mainloop.smem_v.data()
                                + (kStages > 1 ? smem_pipe_read : 0)*kBlockN*VSmemStride
                                + kk*32*VSmemStride + nn*16;
                            return qsa_fp8_load_v_direct<VSmemStride>(base);
                        };
                        decltype(load_v_fragment(0)) fragments[2];
                        fragments[0] = load_v_fragment(0);
                        #pragma unroll
                        for (int nn = 0; nn < kHeadDimV / 16; ++nn) {
                            if (nn + 1 < kHeadDimV / 16) fragments[(nn + 1) % 2] = load_v_fragment(nn + 1);
                            auto rb = make_tensor(reinterpret_cast<Element*>(&fragments[nn % 2]), Layout<Shape<_16>>{});
                            #pragma unroll
                            for (int mm = 0; mm < size<1>(tOrO); ++mm) {
                                auto ap = tOrP(_,mm,kk);
                                auto cp = tOrO(_,mm,nn);
                                if constexpr (Is_QSA && QsaConfig::FixedGroup && QsaConfig::Group == 6) {
                                    qsa_fp8_mma_fp32_add_sixhead(ap, rb, cp, 0U);
                                } else {
                                    qsa_fp8_mma_fp32_add(ap, rb, cp,
                                        (pv_dependencies[nn % 6] & unsigned(params.window_size_right)));
                                }
                                unsigned dep = __float_as_uint(cp(0));
                                #pragma unroll
                                for (int ci=1; ci<8; ++ci) dep ^= __float_as_uint(cp(ci));
                                pv_dependencies[nn % 6] = dep;
                            }
                        }
                    }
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
                // All-gather P into the K stage.
                flash::write_P_to_smem<kBlockM, kBlockN>(bcast_base, tOrP, warp_idx);
                // One merged barrier for P visibility and V readiness.
                flash::cp_async_wait<kStages * 2 - 2>();
                __syncthreads();  // P visible to all warps + read-stage V g2s complete
                // N-split PV: warp w accumulates its own contiguous column
                // slab { w*COLS + 16*ni + [0,16) | ni in [0, COLS/16) } with
                // COLS = kHeadDimV/kNWarps (the gemm's B smem reads select
                // this slab via j0 = warp_idx*COLS_PER_WARP + 32*np). The
                // epilogue writes the accumulator back through a matching
                // per-warp slab partition: a multi-warp cute TiledMMA
                // partition_C cannot express contiguous per-warp column
                // slabs (AtomLayoutN interleaves 16-column atom blocks).
                flash::gemm_rs_sm80_pv_fp8_nsplit<kBlockM, kBlockN, kHeadDimV, kBlockKGmem, kNWarps,
                                                  (!PagedKV || PagedKVAiu), SmemLayoutV>(
                    tOrO, bcast_base, shared_storage.tensors.mainloop.smem_v.data(),
                    kStages > 1 ? smem_pipe_read : 0, warp_idx, tiled_mma);
                __syncthreads();  // barrier C: all P reads done, safe for load_K_next to refill this K stage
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
                flash::gemm_rs_sm80_pv_fp8_vdirect<kBlockN, kHeadDimV, kBlockKGmem,
                                                   (!PagedKV || PagedKVAiu), SmemLayoutV>(
                    tOrO, tOrP, tOrV, shared_storage.tensors.mainloop.smem_v.data(),
                    kStages > 1 ? smem_pipe_read : 0, tiled_mma);
            } else {
                flash::gemm_rs_sm80<PvPrefetch>(
                    tOrO, tOrP, tOrV, tOsVt(_, _, _, kStages > 1 ? smem_pipe_read : 0), tiled_mma, smem_tiled_copy_V, smem_thr_copy_V);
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
                sync_threads();
                if constexpr (Share_KV_Smem && !TrimHighRows) { load_K_next(); } // The six-head path prefetched K after its final V read.
            } else {
                if constexpr (kStages > 1) { load_K_next(); }
            }
            smem_pipe_read = smem_pipe_read < kStages - 1 ? smem_pipe_read + 1 : 0;
        };

        auto first_iter_mask_fn = [&](auto& tSrS, int n_block) {
            if constexpr (Is_QSA && (Is_causal || QsaConfig::DirectIndex)) {
                flash::Mask<kBlockM, kBlockN, PackGQA, TiledMmaQK, false, Is_QSA> topk_mask(
                    qk_thread_idx, seqlen_q, int(get<1>(params.shape_pagetable)), params.window_size_left, params.window_size_right, 0,
                    params.attention_chunk_divmod, params.qhead_per_khead_divmod);
                topk_mask.template apply<true, false, false>(tSrS, m_block, n_block);
            }
            mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block);
        };
        fwd_step(n_block, first_iter_mask_fn, cute::true_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/);
        --n_block;
        if constexpr (Is_causal || Is_local) { // Separate iterations with causal or local masking
            auto mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block); };
            int const n_block_min_causal_local_mask = BlockMN_t::get_n_block_min_causal_local_mask(
                seqlen_info, m_block, n_block_min, params.window_size_right,
                params.attention_chunk_divmod, params.qhead_per_khead_divmod);
            #pragma unroll 1
            for (; n_block >= n_block_min_causal_local_mask; --n_block) {
                fwd_step(n_block, mask_fn, cute::false_type{} /*is_first_iter*/, cute::true_type{} /*check_inf*/);
            }
        }
        int const n_block_min_before_local_mask = BlockMN_t::get_n_block_min_before_local_mask(
            seqlen_info, m_block, n_block_min, params.window_size_left,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        auto no_mask_fn = [](auto& tSrS, int n_block) { };
        #pragma unroll 1
        for (; n_block >= n_block_min_before_local_mask; --n_block) {
            fwd_step(n_block, no_mask_fn, cute::false_type{} /*is_first_iter*/, cute::false_type{} /*check_inf*/);
        }
        // Separate masking iterations on the left for local attention
        if constexpr (Is_local) {
            auto local_mask_fn = [&](auto& tSrS, int n_block) { mask.template apply<false /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
            #pragma unroll 1
            for (; n_block >= n_block_min; --n_block) {
                fwd_step(n_block, local_mask_fn, cute::false_type{} /*is_first_iter*/, cute::bool_constant<Is_local>{} /*check_inf*/);
            }
        }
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
        float const v_descale = !Is_FP8 || params.ptr_v_descale == nullptr ? 1.0f : params.ptr_v_descale[bidb * get<0>(params.stride_v_descale) + bidh_kv * get<1>(params.stride_v_descale)];
        Tensor scores_scale = softmax_finalize_dispatch(v_descale);
#if defined(USE_PPU) && USE_AIU
        if constexpr (Fp8PvNsplit) {
            // all-gather the final per-row scales through the K buffer,
            // then rescale the N-split O accumulator.
            char* bcast_base = reinterpret_cast<char*>(shared_storage.tensors.mainloop.smem_k.data());
            float* scale_ptr = reinterpret_cast<float*>(bcast_base + kBlockM * kBlockN);
            softmax.write_scales_to_smem(scale_ptr, warp_idx, scores_scale);
            __syncthreads();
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
    }

#if defined(USE_PPU) && USE_AIU
    template<int N, class Get, class Op>
    CUTLASS_DEVICE static float hd128_reduce(Get get_value, Op op) {
        if constexpr (N == 1) { return get_value(0); }
        else {
            return op(hd128_reduce<N / 2>(get_value, op),
                      hd128_reduce<N / 2>([&](int i) { return get_value(i + N / 2); }, op));
        }
    }

    template <bool FixedReference, bool CheckRowPairs, typename SharedStorage, typename FrgTensorO, typename Softmax>
    CUTLASS_DEVICE bool
    mma_hd128_team(Params const& params, FrgTensorO& output, Softmax& softmax, int tid,
                   SeqlenInfo_t const& lengths, cute::tuple<int32_t, int32_t, int32_t, int32_t> block_coord,
                   SharedStorage& storage, int team, int* recompute_tiles, int tile) {
        static_assert(kBlockM == 128 && kBlockN == 64 && kHeadDim == 128 && NumMmaThreads == 128);
        int const m = get<0>(block_coord), head = get<1>(block_coord), batch = get<2>(block_coord);
        int const sq = lengths.seqlen_q, sk = lengths.seqlen_k;
        int const kv_head = params.qhead_per_khead_divmod.divide(head);
        int const warp = __ppu_read_firstlane((threadIdx.x / 32) & 3);
        auto const range = BlockMN_t::get_n_block_min_max(lengths, m, batch, 0, 1, params.window_size_left,
            params.window_size_right, params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        int const n_tiles = get<1>(range);
        if (n_tiles <= 0) { return false; }

        Tensor sQ = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sK = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});
        Tensor sVt = make_tensor(make_smem_ptr(storage.tensors.mainloop.smem_v.data()), SmemLayoutVt{});
        int const batch_q = Varlen && params.cu_seqlens_q ? 0 : batch;
        int const batch_k = Varlen && params.cu_seqlens_k ? 0 : batch;
        Tensor q = make_tensor(make_gmem_ptr(params.ptr_Q + lengths.offset_q * get<0>(params.stride_Q)),
                               params.shape_Q_packed, params.stride_Q_packed)(_, _, head, batch_q);
        Tensor k = make_tensor(make_gmem_ptr(params.ptr_K + lengths.offset_k * get<0>(params.stride_K)),
                               params.shape_K, params.stride_K)(_, _, kv_head, batch_k);
        Tensor v = make_tensor(make_gmem_ptr(params.ptr_V + lengths.offset_k * get<0>(params.stride_V)),
                               params.shape_K, params.stride_V)(_, _, kv_head, batch_k);
        Tensor gQ = local_tile(make_mix_tensor_like(q), select<0, 2>(TileShape_MNK{}), make_coord(m, _0{}));
        Tensor gK = local_tile(make_mix_tensor_like(k), select<1, 2>(TileShape_MNK{}), make_coord(_, _0{}));
        Tensor gV = local_tile(make_mix_tensor_like(v), select<2, 1>(TileShape_MNK_PV{}), make_coord(_, _0{}));

        GmemTiledCopyQ copy_q;
        GmemTiledCopyKV copy_k, copy_v;
        copy_q.desc_.init(nullptr, sq, kHeadDim, get<0>(params.stride_Q));
        copy_k.desc_.init(nullptr, sk, kHeadDim, get<0>(params.stride_K));
        copy_v.desc_.init(nullptr, sk, kHeadDim, get<0>(params.stride_V));
        auto gQ_copy = copy_q.get_thread_slice(tid);
        auto gK_copy = copy_k.get_thread_slice(tid);
        auto gV_copy = copy_v.get_thread_slice(tid);
        auto tKgK = gK_copy.partition_S(gK);
        auto tVgV = gV_copy.partition_S(gV);
        auto tKsK = gK_copy.partition_D(sK)(_, _, _, 0);
        auto tVsV = gV_copy.partition_D(sV)(_, _, _, 0);
        auto load_k = [&](int n) { if (warp == 0) { cute::copy(copy_k, tKgK(_, _, _, n), tKsK); } };
        auto load_v = [&](int n) { if (warp == 0) { cute::copy(copy_v, tVgV(_, _, _, n), tVsV); } };
        if (warp == 0) { cute::copy(copy_q, gQ_copy.partition_S(gQ), gQ_copy.partition_D(sQ)); }
        cute::cp_async_fence();
        load_k(n_tiles - 1);
        cute::cp_async_fence();
        load_v(n_tiles - 1);
        cute::cp_async_fence();

        TiledMma tiled_mma;
        auto thr = tiled_mma.get_slice(tid);
        using QLoad = HD128TeamTsmLoad<Element, kBlockM, kBlockKGmem, false, false, 1>;
        using KLoad = HD128TeamTsmLoad<Element, kBlockN, kBlockKGmem, true, false, kHeadDim / kBlockKGmem>;
        using VLoad = HD128TeamTsmLoad<Element, kBlockN, kBlockKGmem, true, true, kHeadDim / kBlockKGmem>;
        auto q_copy = make_tiled_copy_A(Copy_Atom<QLoad, Element>{}, tiled_mma);
        auto k_copy = make_tiled_copy_B(Copy_Atom<KLoad, Element>{}, tiled_mma);
        auto v_copy = make_tiled_copy_B(Copy_Atom<VLoad, Element>{}, tiled_mma);
        auto q_slice = q_copy.get_thread_slice(warp * 32);
        auto k_slice = k_copy.get_thread_slice(warp * 32);
        auto v_slice = v_copy.get_thread_slice(warp * 32);
        Tensor tQsQ = hd128_rebase_tsm<QLoad>(q_slice.partition_S(make_mix_tensor_like(sQ)));
        Tensor tKs = hd128_rebase_tsm<KLoad>(k_slice.partition_S(make_mix_tensor_like(sK)));
        Tensor tVs = hd128_rebase_tsm<VLoad>(v_slice.partition_S(make_mix_tensor_like(sVt)));
        Tensor q_frag = thr.partition_fragment_A(sQ);
        Tensor k_frag = thr.partition_fragment_B(sK(_, _, _0{}));
        Tensor v_frag = thr.partition_fragment_B(sVt(_, _, _0{}));
        Tensor scores = partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK{}));
        Tensor p_frag = make_tensor_like<Element>(make_tensor(scores.data(), convert_layout_acc_Aregs<TiledMma>(scores.layout())));
        auto qk = [&] {
            clear(scores);
            gemm_sm80<false, false, false, 1, 1, true>(scores, q_frag, k_frag, tQsQ, tKs(_, _, _, 0),
                tiled_mma, q_copy, k_copy, q_slice, k_slice, nullptr);
        };
        auto pv = [&] {
            Tensor dst = v_slice.retile_D(v_frag);
            constexpr int cols = decltype(size<1>(v_frag))::value;
            constexpr int slices = decltype(size<2>(v_frag))::value;
            static_assert(cols * slices % 4 == 0);
            // Dense BF16 reuses the same output column across consecutive K slices.
            constexpr bool n_major = !Is_causal && !Varlen && std::is_same_v<Element, cutlass::bfloat16_t>;
            auto column = [](int i) { return n_major ? i / slices : i % cols; };
            auto k_slice_idx = [](int i) { return n_major ? i % slices : i / cols; };
            auto load_group = [&](auto g) {
                constexpr int group = decltype(g)::value;
                if constexpr (group * 4 < cols * slices) {
                    for_each(make_int_sequence<4>{}, [&](auto t) {
                        constexpr int i = group * 4 + decltype(t)::value;
                        cute::copy(v_copy, tVs(_, column(i), k_slice_idx(i), 0), dst(_, column(i), k_slice_idx(i)));
                    });
                }
            };
            #pragma hggc mmatiestrictly
            {
                load_group(Int<0>{});
                for_each(make_int_sequence<cols * slices / 4>{}, [&](auto g) {
                    constexpr int group = decltype(g)::value;
                    for_each(make_int_sequence<4>{}, [&](auto t) {
                        constexpr int i = group * 4 + decltype(t)::value;
                        Tensor regs = recast<uint32_t>(v_frag(_, column(i), k_slice_idx(i)));
                        #pragma unroll
                        for (int r = 0; r < size(regs); ++r) { asm volatile("" : "+r"(regs(r))); }
                    });
                    load_group(Int<group + 1>{});
                    for_each(make_int_sequence<4>{}, [&](auto t) {
                        constexpr int i = group * 4 + decltype(t)::value;
                        #pragma unroll
                        for (int row = 0; row < size<1>(p_frag); ++row) {
                            cute::gemm(tiled_mma, p_frag(_, row, k_slice_idx(i)), v_frag(_, column(i), k_slice_idx(i)), output(_, row, column(i)));
                        }
                    });
                });
            }
        };

        auto convert_p = [&] {
            Tensor probs = make_tensor(scores.data(), convert_layout_acc_Aregs<TiledMma>(scores.layout()));
            convert_type_out(probs, p_frag);
        };
        bool check_scores = false;
        float score_cutoff = -INFINITY;
        constexpr int probability_groups = CheckRowPairs ? 2 : 1;
        float probability_limits[probability_groups] = {};
        auto probability_sum = [&](int group) {
            if constexpr (CheckRowPairs) {
                return softmax.row_sum(2 * group) + softmax.row_sum(2 * group + 1);
            } else {
                return (softmax.row_sum(0) + softmax.row_sum(1)) + (softmax.row_sum(2) + softmax.row_sum(3));
            }
        };
        auto softmax_fp16 = [&](auto first, auto masked) {
            constexpr bool First = decltype(first)::value, Masked = decltype(masked)::value;
            auto scales = [&] {
                if constexpr (FixedReference && !First && !Masked) {
                    softmax.need_rescale = false;
                    typename Softmax::TensorT scale;
                    cute::fill(scale, 1.f);
                    return scale;
                }
                if constexpr (!Is_causal && !First && !Masked) {
                    if (check_scores) {
                        constexpr int count = decltype(size(scores))::value;
                        float const peak = hd128_reduce<count>([&](int i) { return scores(i); }, MaxOp<float>{});
                        if (__ballot_sync(0xffffffff, !(peak <= score_cutoff)) == 0) {
                            softmax.need_rescale = false;
                            typename Softmax::TensorT scale;
                            cute::fill(scale, 1.f);
                            return scale;
                        }
                    }
                }
                auto scale = softmax.template max_get_scale_skip<First, /*Check_inf=*/true>(scores);
                if constexpr (!Is_causal && First) {
                    float const c = softmax.softmax_scale_log2;
                    float lower = softmax.row_max(0);
                    bool eligible = get<2>(params.shape_Q) == get<2>(params.shape_K)
                        && isfinite(c) && c > 0.f;
                    #pragma unroll
                    for (int r = 0; r < size(softmax.row_max); ++r) {
                        float const ref = softmax.row_max(r);
                        lower = fminf(lower, ref);
                        eligible &= isfinite(ref) && fabsf(ref * c) <= 12.f;
                    }
                    // Verify the rounded cutoff with the original rescale predicate.
                    // Every row reference is at least lower; any score at or below
                    // this cutoff therefore leaves all four references unchanged.
                    float const cutoff = lower + 7.875f / c;
                    score_cutoff = cutoff;
                    eligible &= isfinite(cutoff) && (lower - cutoff) * c >= -8.f;
                    check_scores = __ballot_sync(0xffffffff, !eligible) == 0;
                }
                return scale;
            }();
            Tensor x = make_tensor(scores.data(), convert_layout_acc_rowcol(scores.layout()));
            constexpr int NR = decltype(size<0>(x))::value;
            constexpr int NC = decltype(size<1>(x))::value;
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                float const m = softmax.row_max(r) == -INFINITY ? 0.f : softmax.row_max(r) * softmax.softmax_scale_log2;
                #pragma unroll
                for (int i = 0; i < NC; ++i) {
                    x(r, i) = __fmaf_rn(x(r, i), softmax.softmax_scale_log2, -m);
                }
            }
            #pragma unroll
            for (int i = 0; i < NC; ++i) {
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    float const p = exp2f(x(r, i));
                    x(r, i) = p;
                    softmax.row_sum(r) = First && i == 0 ? p : softmax.row_sum(r) + p;
                }
            }
            if constexpr (!First) { if (softmax.need_rescale) { softmax.rescale_o(output, scales); } }
        };
        auto lag_softmax = [&] {
            // Reuse the preceding maximum when the new probabilities remain bounded.
            Tensor x = make_tensor(scores.data(), convert_layout_acc_rowcol(scores.layout()));
            Tensor pp = make_fragment_like(scores);
            Tensor p = make_tensor(pp.data(), x.layout());
            Tensor p_src = make_tensor(pp.data(), convert_layout_acc_Aregs<TiledMma>(scores.layout()));
            constexpr int Rows = decltype(size<0>(x))::value, Cols = decltype(size<1>(x))::value;
            constexpr int Parts = decltype(size<2>(p_src))::value;
            constexpr int Width = Cols / Parts;
            static_assert(Cols % Parts == 0);
            float const scale = softmax.softmax_scale_log2;
            float offsets[Rows], shifted[Rows], sums[Rows];
            #pragma unroll
            for (int row = 0; row < Rows; ++row) {
                offsets[row] = softmax.row_max(row) == -INFINITY ? 0.f : softmax.row_max(row) * scale;
                #pragma unroll
                for (int col = 0; col < Cols; ++col) { x(row, col) = __fmaf_rn(x(row, col), scale, -offsets[row]); }
            }
            auto probabilities = [&](auto rare) {
                float parts[Rows][Parts];
                #pragma unroll
                for (int k = 0; k < Parts; ++k) {
                    #pragma unroll
                    for (int row = 0; row < Rows; ++row) {
                        #pragma unroll
                        for (int col = 0; col < Width; ++col) {
                            float const z = x(row, k * Width + col);
                            if constexpr (decltype(rare)::value) { p(row, k * Width + col) = exp2f(z - shifted[row]); }
                            else { p(row, k * Width + col) = exp2f(z); }
                        }
                        parts[row][k] = hd128_reduce<Width>([&](int i) { return p(row, k * Width + i); }, SumOp<float>{});
                    }
                    Tensor src = p_src(_, _, k);
                    Tensor dst = p_frag(_, _, k);
                    convert_type_out(src, dst);
                }
                bool overflow = false;
                #pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    sums[row] = hd128_reduce<Parts>([&](int k) { return parts[row][k]; }, SumOp<float>{});
                    overflow |= !(sums[row] <= 256.f) || softmax.row_max(row) == -INFINITY;
                }
                return overflow;
            };
            if (__builtin_expect(__ballot_sync(0xffffffff, probabilities(false_type{})) != 0, 0)) {
                __ppu_sched_bound();
                typename Softmax::TensorT scales;
                MaxOp<float> max_op;
                #pragma unroll
                for (int row = 0; row < Rows; ++row) {
                    float local = hd128_reduce<Cols>([&](int col) { return x(row, col); }, MaxOp<float>{});
                    float max_x = Allreduce<4>::run(local, max_op);
                    float const old_max = softmax.row_max(row);
                    float const new_max = fmaxf(old_max, (max_x + offsets[row]) / scale);
                    scales(row) = new_max > old_max ? exp2f((old_max - new_max) * scale) : 1.f;
                    shifted[row] = new_max > old_max ? new_max * scale - offsets[row] : 0.f;
                    softmax.row_max(row) = new_max;
                    softmax.row_sum(row) *= scales(row);
                }
                softmax.rescale_o(output, scales);
                probabilities(true_type{});
            }
            #pragma unroll
            for (int row = 0; row < Rows; ++row) { softmax.row_sum(row) += sums[row]; }
        };

        // Teams t and t^2 share tensor units. Their MMA and softmax phases alternate.
        int const first = 8 + 2 * (team & 1);
        auto sync = [&] { __ppu_barrier_sync(4 + team, NumMmaThreads, 1); };
        auto begin = [&](int phase) {
            if (team >= 2 || phase > 0) { __ppu_barrier_sync(first + (team >= 2), 2 * NumMmaThreads, 0); }
        };
        auto end = [&](int phase) {
            if (team < 2 || phase < n_tiles) { __ppu_barrier_arrive(first + (team < 2), 2 * NumMmaThreads, 0); }
        };
        int n = n_tiles - 1;
        clear(output);
        begin(0);
        flash::cp_async_wait<1>();
        sync();
        qk();
        sync();
        if (n > 0) { load_k(n - 1); }
        cute::cp_async_fence();
        end(0);
        flash::Mask<kBlockM, kBlockN, false, TiledMma> mask(
            tid, sq, sk, params.window_size_left, params.window_size_right, 0,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        mask.template apply<true, Is_causal, false>(scores, m, n);
        if constexpr (std::is_same_v<Element, cutlass::half_t>) {
            softmax_fp16(cute::true_type{}, cute::true_type{});
        } else {
            softmax.template max_get_scale_skip<true, true>(scores);
            softmax.template online_softmax<true, true>(scores);
        }
        convert_p();
        if constexpr (FixedReference) {
            static_assert(!Is_causal && kBlockN == 64 && std::is_same_v<Element, cutlass::half_t>);
            static_assert(decltype(size(softmax.row_sum))::value == 4);
            float const c = softmax.softmax_scale_log2;
            bool valid = isfinite(c) && c > 0.f && hd128_use_fixed_reference(sk);
            #pragma unroll
            for (int r = 0; r < size(softmax.row_max); ++r) {
                float const ref = softmax.row_max(r);
                float const hi = ref + 7.96875f / c;
                // Check the rounded boundary with the original rescale predicate.
                // Any score that requires rescaling has exp2(score*c - ref*c) > 245.
                valid &= isfinite(ref) && fabsf(ref * c) <= 12.f && isfinite(hi)
                    && (ref - hi) * c >= -8.f && __fmaf_rn(hi, c, -(ref * c)) >= 7.9375f;
            }
            unsigned const reject = __ballot_sync(0xffffffff, !valid);
            if (reject && (tid & 31) == 0) { atomicExch(recompute_tiles + tile, 1); }
            __syncthreads();
            if (reinterpret_cast<volatile int const*>(recompute_tiles)[tile]) {
                flash::cp_async_wait<0>();
                __syncthreads();
                return false;
            }
            #pragma unroll
            for (int g = 0; g < probability_groups; ++g) { probability_limits[g] = probability_sum(g) + 232.f; }
        }

        int const masked_tiles = !Is_causal ? n_tiles : BlockMN_t::get_n_block_min_causal_local_mask(
            lengths, m, 0, params.window_size_right, params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        CUTLASS_PRAGMA_NO_UNROLL
        for (--n; n >= 0; --n) {
            int const phase = n_tiles - 1 - n;
            flash::cp_async_wait<1>();
            begin(phase);
            pv();
            flash::cp_async_wait<0>();
            sync();
            load_v(n);
            cute::cp_async_fence();
            qk();
            sync();
            if (n > 0) { load_k(n - 1); }
            cute::cp_async_fence();
            end(phase);
            if constexpr (Is_causal) {
                if (n >= masked_tiles) {
                    mask.template apply<true, true, false>(scores, m, n);
                    if constexpr (std::is_same_v<Element, cutlass::half_t>) {
                        softmax_fp16(cute::false_type{}, cute::true_type{});
                    } else {
                        auto scales = softmax.template max_get_scale<false, true>(scores);
                        softmax.template online_softmax<false, true>(scores);
                        softmax.rescale_o(output, scales);
                    }
                    convert_p();
                    continue;
                }
            }
            if constexpr (std::is_same_v<Element, cutlass::half_t>) {
                softmax_fp16(cute::false_type{}, cute::false_type{});
                convert_p();
            } else {
                lag_softmax();  // Writes the converted probabilities directly to p_frag.
            }
            if constexpr (FixedReference) {
                if (CheckRowPairs || n % 2 == 0) {
                    // The row sums are monotone. Below 2^20, rounding the group totals
                    // cannot hide a contribution above 245 in a delta of at most 232.
                    #pragma unroll
                    for (int g = 0; g < probability_groups; ++g) {
                        float const total = probability_sum(g);
                        probability_limits[g] = total <= probability_limits[g] ? total + 232.f : -INFINITY;
                    }
                }
            }
        }
        begin(n_tiles);
        flash::cp_async_wait<1>();
        sync();
        pv();
        end(n_tiles);
        if constexpr (FixedReference) {
            bool valid = true;
            #pragma unroll
            for (int g = 0; g < probability_groups; ++g) {
                valid &= probability_limits[g] >= 0.f && probability_limits[g] <= 1048576.f;
            }
            unsigned const reject = __ballot_sync(0xffffffff, !valid);
            if (reject && (tid & 31) == 0) { atomicExch(recompute_tiles + tile, 1); }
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
