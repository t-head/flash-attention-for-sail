/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/barrier.h>

#include "cute/tensor.hpp"

#include "seqlen.h"
#include "block.h"
#include "mask.h"
#include "softmax.h"
#include "utils.h"

// ============================================================================
// Local override of PPU0015_TSM_LD_SWZL_CVT for rapid iteration without
// modifying the actlize submodule. Placed in namespace cute so that
// SmemCopyOp / Copy_Atom<> can reference it directly.
// Only compiled when PPU AIU headers are available.
// ============================================================================
#if defined(USE_PPU) && USE_AIU
namespace cute {

// Forward declaration (primary template)
template <typename Element, int CUBE_H, int CUBE_W, int BlockH, int BlockW,
          bool Swap, bool Trans, int InstNum, bool Cvt,
          int LBO, int SBO, bool SHUFFLING_GAIT = false>
struct PPU0015_TSM_LD_SWZL_CVT_BWD;

// Trans=false specialization
template <typename Element, int CUBE_H, int CUBE_W, int BlockH, int BlockW,
          bool Swap, int InstNum, bool Cvt, int LBO, int SBO, bool SHUFFLING_GAIT>
struct PPU0015_TSM_LD_SWZL_CVT_BWD<Element, CUBE_H, CUBE_W, BlockH, BlockW,
                                      Swap, false, InstNum, Cvt, LBO, SBO, SHUFFLING_GAIT> {
  static_assert(sizeof(Element) == 2 && CUBE_H == 8 && CUBE_W == 64);
  static_assert(BlockH % CUBE_H == 0 && BlockW % (2*CUBE_W) == 0);
  static_assert(Cvt);
  static constexpr int swzl_mode = 0;
  CUTE_HOST_DEVICE static void
  copy(void *frag_ptr, void *smem_base, int coord_w, int coord_h, int cube_in_stage = 0, int stage = 0)
  {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    const int lbo = SHUFFLING_GAIT ? (cube_in_stage & 1 ? LBO-1 : LBO+1) : LBO;
    // Accumulate the element offset in 32-bit, then form the address once, so the
    // hoisted per-copy addresses cost one sreg instead of an sreg pair.
    int offset_elems = 0;
    {
      offset_elems += CUBE_H * CUBE_W * InstNum * stage;
      offset_elems += (cube_in_stage >> 1) * (CUBE_H * CUBE_W * (InstNum >> 1));
      offset_elems += (cube_in_stage & 1) << 3;
      offset_elems += coord_h * BlockW + coord_w;
    }
    int tsm_add = reinterpret_cast<uintptr_t>(reinterpret_cast<Element*>(smem_base) + offset_elems) / 16;
    int *vreg = reinterpret_cast<int *>(frag_ptr);
    PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(vreg, tsm_add, lbo, SBO, swzl_mode);
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled");
#endif
  }
};

// Trans=true specialization
template <typename Element, int CUBE_H, int CUBE_W, int BlockH, int BlockW,
          bool Swap, int InstNum, bool Cvt, int LBO, int SBO, bool SHUFFLING_GAIT>
struct PPU0015_TSM_LD_SWZL_CVT_BWD<Element, CUBE_H, CUBE_W, BlockH, BlockW,
                                      Swap, true, InstNum, Cvt, LBO, SBO, SHUFFLING_GAIT> {
  static_assert(sizeof(Element) == 2 && CUBE_H == 8 && CUBE_W == 64);
  static_assert(BlockH % CUBE_H == 0);
  static constexpr int swzl_mode = 0;
  CUTE_HOST_DEVICE static void
  copy(void *frag_ptr, void *smem_base, int coord_h, int coord_w, int cube_in_stage = 0, int stage = 0)
  {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    const int sbo = SHUFFLING_GAIT ? (coord_h >= 64 ? SBO - (CUBE_H * BlockW * (int)sizeof(Element) >> 4) : SBO + (CUBE_H * BlockW * (int)sizeof(Element) >> 4)) : SBO;
    // Accumulate the element offset in 32-bit, then form the address once, so the
    // hoisted per-copy addresses cost one sreg instead of an sreg pair.
    int offset_elems = 0;
    if constexpr (Cvt) {
      {
        if constexpr (BlockH == 128) {
          offset_elems += CUBE_H * CUBE_W * (stage * InstNum);
          offset_elems += (cube_in_stage >> 1) * (CUBE_H * CUBE_W * (InstNum >> 1));
          offset_elems += (cube_in_stage & 1) << 3;
          offset_elems += ((coord_h & 63) + ((coord_h >> 3) & 8)) * BlockW + coord_w;
        } else {
          offset_elems += CUBE_H * CUBE_W * InstNum * stage;
          offset_elems += (cube_in_stage >> 1) * (CUBE_H * CUBE_W * (InstNum >> 1));
          offset_elems += (cube_in_stage & 1) << 3;
          offset_elems += coord_h * BlockW + coord_w;
        }
      }
    } else {
      offset_elems += CUBE_H * CUBE_W * (cube_in_stage + stage * InstNum);
      offset_elems += coord_h * BlockW + coord_w;
    }
    int tsm_add = reinterpret_cast<uintptr_t>(reinterpret_cast<Element*>(smem_base) + offset_elems) / 16;
    int *vreg = reinterpret_cast<int *>(frag_ptr);
    PPU0015_TSM_LD_SWZL_IMPL<Element, true, false>()(vreg, tsm_add, LBO, sbo, swzl_mode);
#else
    CUTE_INVALID_CONTROL_PATH("Support for TSM_LD_SWZL has not been enabled");
#endif
  }
};

// Copy_Traits specialization for PPU0015_TSM_LD_SWZL_CVT_BWD
template <typename Element, int CUBE_H, int CUBE_W, int BlockH, int BlockW,
          bool Swap, bool Trans, int InstNum, bool last_blk_cvt,
          int LBO, int SBO, bool SHUFFLING_GAIT>
struct Copy_Traits<PPU0015_TSM_LD_SWZL_CVT_BWD<Element, CUBE_H, CUBE_W, BlockH, BlockW,
                                                  Swap, Trans, InstNum, last_blk_cvt, LBO, SBO, SHUFFLING_GAIT>>
{
  using ThrID = Layout<_32>;
  using SrcLayout = Layout<Shape < _32,_128>,
                           Stride<_128,  _1>>;
  using DstLayout = Layout<Shape <_32,Shape <_32,   _4>>,
                           Stride<_32,Stride< _1,_1024>>>;
  using RefLayout = DstLayout;

  void *smem_base_;
  template <class Coord, int... Is>
  CUTE_HOST_DEVICE constexpr
  void
  copy_unpack_(void *dst_ptr, void* src_ptr,
               Coord const& src_coord, seq<Is...>) const
  {
    PPU0015_TSM_LD_SWZL_CVT_BWD<Element, CUBE_H, CUBE_W, BlockH, BlockW,
                                   Swap, Trans, InstNum, last_blk_cvt, LBO, SBO, SHUFFLING_GAIT>::copy(dst_ptr, src_ptr, get<Is>(src_coord)...);
  }
  template <class TS, class SLayout,
          class TD, class DLayout>
  CUTE_HOST_DEVICE friend constexpr
  void
  copy_unpack(Copy_Traits        const& traits,
              Tensor<TS,SLayout> const& src,
              Tensor<TD,DLayout>      & dst)
  {
    if constexpr (is_mix_iterator<typename TS::iterator>::value) {
      traits.copy_unpack_(cute::raw_pointer_cast(dst.data()), src.data().ptr_.get(), src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    } else {
      traits.copy_unpack_(cute::raw_pointer_cast(dst.data()), traits.smem_base_, src.data().coord_, tuple_seq<decltype(src.data().coord_)>{});
    }
  }
};

} // namespace cute (local overrides)
#endif // defined(USE_PPU) && USE_AIU
// ============================================================================


#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100) && defined(USE_PPU) && USE_AIU
#define PPU1v0_R2S_SLICE_LAYOUT 1
#else
#define PPU1v0_R2S_SLICE_LAYOUT 0
#endif

#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 150) && defined(USE_PPU) && USE_AIU
#define PPU1v5_R2S_SLICE_LAYOUT 1
#else
#define PPU1v5_R2S_SLICE_LAYOUT 0
#endif


namespace flash {

using namespace cute;

#if defined(USE_PPU) && USE_AIU
template<bool Bounded, class Copy, class Element, class Descriptor>
CUTLASS_DEVICE void copy_cvt_piece(Element* smem, Element const* gmem, Descriptor desc, int rows) {
    if constexpr (!Bounded) {
        Copy::copy(smem, gmem, desc, 0, 0);
    } else {
        if (rows > 0) {
            desc.dim_h = cute::min(rows, 8);
            Copy::copy(smem, gmem, desc, 0, 0);
        } else {
            // Each warp owns one 8 x 64 piece of 16-bit elements, including fully inactive pieces.
            auto* dst = reinterpret_cast<cute::uint128_t*>(smem);
            int const lane = threadIdx.x % 32;
            dst[lane] = cute::uint128_t{};
            dst[lane + 32] = cute::uint128_t{};
        }
    }
}
#endif

template <int Stages, int Stages_dO, class TileShape_MNK_, class Element_, class ElementAccum_, class ArchTag_,
        bool Is_causal_, bool Is_local_, bool Has_softcap_, bool Varlen_, bool Deterministic,
        bool SdP_swapAB_, bool dKV_swapAB_, bool dQ_swapAB_,
        int NumMmaWarpGroups=2, int AtomLayoutMSdP=1, int AtomLayoutNdKV=8, int AtomLayoutMdQ=1,
        bool V_in_regs=false>
struct CollectiveMainloopBwdSm80 {

    static constexpr int kStages = Stages;
    static constexpr int kStages_dO = Stages_dO;
    static_assert(kStages >= kStages_dO);
    using TileShape_MNK = TileShape_MNK_;
    using Element = Element_;
    using ElementAccum = ElementAccum_;
    using ArchTag = ArchTag_;
    static constexpr bool Is_causal = Is_causal_;
    static constexpr bool Is_local = Is_local_;
    static constexpr bool Has_softcap = Has_softcap_;
    static constexpr bool Varlen = Varlen_;
    static constexpr int NumMmaWarps = NumMmaWarpGroups * cutlass::NumWarpsPerWarpGroup;

    static constexpr bool SdP_swapAB = SdP_swapAB_;
    static constexpr bool dKV_swapAB = dKV_swapAB_;
    static constexpr bool dQ_swapAB = dQ_swapAB_;

    static constexpr bool Q_dO_same_stages = kStages == kStages_dO;

    static constexpr int kBlockM = get<0>(TileShape_MNK{});
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});
    static constexpr bool HeadMajorDqFlags = Deterministic && !Is_local
        && ArchTag::kMinComputeCapability == 89 && kBlockM == 64 && kBlockN == 128
        && ((Varlen && kHeadDim == 256 && std::is_same_v<Element, cutlass::bfloat16_t>)
            || (kHeadDim == 128 && !Has_softcap));

    using SeqlenInfo_t = flash::SeqlenInfoQK<Varlen, kBlockM>;
    using BlockMN_t = flash::BlockMN<SeqlenInfo_t, kBlockM, kBlockN, Is_causal, Is_local>;

    static_assert(ArchTag::kMinComputeCapability >= 80);

    static constexpr bool Has_cp_async = ArchTag::kMinComputeCapability >= 80;

    // The CVT + swizzled smem load fast path (8x64 AIU gmem tiles fed to PPU0015_TSM_LD_SWZL_CVT)
    // is only implemented for kHeadDim == 128 on compute capability >= 89.
#if defined(USE_PPU) && USE_AIU
    // The CVT + swizzled path requires kBlockN >= 128 because:
    //  1. PdS copy atoms (Trans=false) need BlockW >= 2*CUBE_W = 128
    //  2. Epilogue register permutation assumes 64 accumulator elements/thread (= kBlockN*kHeadDim/NumThreads with kBlockN=128)
    // kHeadDim == 256 is excluded: the permuted accumulator layout is not undone correctly on the dQ
    // path there (dQ comes out wrong by O(1) while dK/dV stay correct).
    static constexpr bool Use_CVT_SWZL_LD = ArchTag::kMinComputeCapability >= 89 && (kHeadDim == 128) && (kBlockN >= 128);
#else
    static constexpr bool Use_CVT_SWZL_LD = false;
#endif

    // The PPU 64x128 HD128 tiles fit two CTAs per CU by sharing the P/dS
    // buffer and reading the padded LSE and dPsum directly from global memory.
#ifdef USE_PPU
    static constexpr bool AliasPdS = kBlockM == 64 && kBlockN == 128 && kHeadDim == 128
        && (Use_CVT_SWZL_LD || ArchTag::kMinComputeCapability == 80);
#else
    static constexpr bool AliasPdS = false;
#endif
    static_assert(!AliasPdS || (!SdP_swapAB && !dKV_swapAB && !dQ_swapAB && !V_in_regs
                               && (!Use_CVT_SWZL_LD || AtomLayoutMdQ == 2)));
    static constexpr bool CombineQdOCopy = AliasPdS && !Has_softcap && (!Varlen || !Use_CVT_SWZL_LD || !Deterministic) && kStages == 2 && kStages_dO == 1;
    static constexpr bool OverlapExpInDP = AliasPdS && !Has_softcap && kStages == 2 && kStages_dO == 1;
    static constexpr bool OverlapDSInDV = AliasPdS && !Use_CVT_SWZL_LD && !Has_softcap && kStages == 2 && kStages_dO == 1;
    static constexpr bool MoveQToDQ = OverlapDSInDV && !Is_causal && !Is_local;
    static constexpr bool Sm80TightDetLock = OverlapDSInDV && Deterministic;
    static constexpr bool TightDetLock = Use_CVT_SWZL_LD && AliasPdS && !Has_softcap && !Is_local && Deterministic;
    static constexpr bool PrefetchSdQ = (OverlapDSInDV && !Is_local)
        || (Use_CVT_SWZL_LD && AliasPdS && !Has_softcap && !Is_local && (!Is_causal || !Deterministic));
    template <typename Storage>
    static constexpr bool PrefetchMma = PrefetchSdQ || (AliasPdS && Is_local && !Varlen
        && !Has_softcap && Storage::GQA && ArchTag::kMinComputeCapability == 89);
    static constexpr bool PrefetchStats = PrefetchSdQ && ArchTag::kMinComputeCapability == 89
        && kStages == 2 && kStages_dO == 1;

    // Fixed local GQA uses the same wide Q/dO copies as dense attention,
    // but reads the row statistics at loop entry to reduce register pressure.
    template <typename Storage>
    static constexpr bool BulkCopy = PrefetchMma<Storage> && ArchTag::kMinComputeCapability == 89
        && kStages == 2 && kStages_dO == 1;

    // ArchTag-aware gating for the R2S slice-layout fast paths.
    // The file-scope PPU1v0_R2S_SLICE_LAYOUT / PPU1v5_R2S_SLICE_LAYOUT macros only inspect
    // __CUDA_ARCH__, which cannot see the enclosing template's ArchTag. On the PPU a single
    // sm_80 compile pass emits code for BOTH ppu001 (__CUDA_ARCH__==800) and ppu0015
    // (__CUDA_ARCH__==890) targets, so in the ppu001 pass PPU1v0_R2S_SLICE_LAYOUT==1 would
    // otherwise leak into the Arch=89 template (kBlockM=48) and trip tile_to_shape/shape_div
    // static_asserts. ANDing each macro with ArchTag::kMinComputeCapability keeps every template
    // on its intended path. These reduce to the original macro values in the SM89-only build.
    static constexpr bool kUse_PPU1v0_SliceLayout = (PPU1v0_R2S_SLICE_LAYOUT != 0) && (ArchTag::kMinComputeCapability == 80);
    static constexpr bool kUse_PPU1v5_SliceLayout = (PPU1v5_R2S_SLICE_LAYOUT != 0) && (ArchTag::kMinComputeCapability == 89);
    static constexpr bool kUse_R2S_SliceLayout    = kUse_PPU1v0_SliceLayout || kUse_PPU1v5_SliceLayout;

    static constexpr int NumMmaThreads = NumMmaWarps * cutlass::NumThreadsPerWarp;
    static constexpr int NumProducerThreads = NumMmaThreads;  // For compatibility with TileScheduler

    using MMA_Atom_Arch =
#ifdef USE_PPU
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            std::conditional_t<
                std::is_same_v<Element, cutlass::half_t>,
                MMA_Atom<PPU0015_16x16x16_F32F16F16F32_TN>,
                MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>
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

    static_assert(NumMmaWarps % AtomLayoutMSdP == 0);
    static_assert(NumMmaWarps % AtomLayoutNdKV == 0);
    static_assert(NumMmaWarps % AtomLayoutMdQ == 0);
    static constexpr bool Mma_dKV_is_RS = AtomLayoutMSdP == 1 && AtomLayoutNdKV == NumMmaWarps && SdP_swapAB && !dKV_swapAB;
    static constexpr bool Mma_dQ_is_RS = AtomLayoutMSdP == NumMmaWarps && AtomLayoutMdQ == NumMmaWarps && !SdP_swapAB && !dQ_swapAB;  // If dQ_swapAB we can't use RS

    // Reorder the gemms to [dK][dQ][dV] and run dQ against dV on the two halves of the MMA warps in
    // opposite order. Each MMA accumulator is private to its warp, so the staggering only reorders
    // instructions: every thread ends up with the exact same values.
    //
    // What the reorder buys is prefetch cover, not mma-core overlap. dK is the last reader of sQ,
    // so hoisting it to the front means the Q load for the next iteration -- issued from dQ's hook --
    // is no longer trailing the last gemm: it gets the rest of dQ plus the whole of dV to land in.
    // dV moves to the tail; it is the last reader of sdO, and Load_dO_in_S below covers the dO load
    // that would otherwise be stranded there. The two are a matched pair, so the reorder asserts
    // Load_dO_in_S. Only relevant when the mma core is saturated by all warps at once, i.e.
    // headdim 256.
    //
    // Gated to PPU1.5 (PPU0015, cc 89): the same hdim256 tile also instantiates for PPU1.0
    // (PPU0010, Arch 80/86), and only there the schedule was never a win. On PPU1.0 this falls
    // back to the original [dV][dK][dQ] order (Load_dO_in_S stays on, so the tail dO load is still
    // covered and the static_assert below is satisfied).
    static constexpr bool Stagger_dQ_dV =
        ArchTag::kMinComputeCapability >= 89 && kHeadDim == 256 && kStages == 1 && NumMmaWarps == 16 && !Mma_dKV_is_RS;

    // Load the dO that this iteration's dP gemm will consume from this iteration's S-gemm hook,
    // instead of prefetching the next iteration's dO from the tail. With single-buffered sdO
    // (kStages_dO == 1) "issue from the next iter's Gemm0" is the same as "issue this iter's own dO
    // from Gemm0": the hook fires at i==0 of the S gemm, so the load's address calc and issue
    // overhead overlap the rest of that gemm's smem loads instead of sitting exposed at the tail
    // while the mma core idles across the iteration boundary.
    //
    // The write to buffer 0 is separated from the previous iteration's dV (the last reader of the
    // old contents) by the loop-top barrier, so it stays WAR-safe with no extra smem. Q and dO are
    // then never simultaneously outstanding, so both the loop-top wait and the pre-dP wait fall back
    // to wait<0>. hdim256-only, same saturated mma-core regime as the reorder above.
    static constexpr bool Load_dO_in_S =
        kHeadDim == 256 && kStages == 1 && kStages_dO == 1 && NumMmaWarps == 16 && !Mma_dKV_is_RS;

    // The reorder moves dV (the last reader of sdO) to the tail, which is only legal because the dO
    // it would strand is instead loaded from the S-gemm hook. Keep the two locked together.
    static_assert(!Stagger_dQ_dV || Load_dO_in_S,
                  "the [dK][dQ][dV] reorder assumes dO is loaded from the S-gemm hook (single-buffered sdO)");

    // hdim64 64x128 tile: K and V are the same for every m_block of the CTA, so copy them to
    // registers once instead of re-reading them from smem in the S and dP gemms. The dQ atomics
    // are then issued from the k-steps of the dK gemm, so they overlap the MMA instead of
    // trailing the iteration. Local masking needs the registers back (it spills otherwise).
    static constexpr bool KV_in_regs =
        kHeadDim == 64 && kBlockM == 64 && kBlockN == 128 && kStages > 1 && !SdP_swapAB && !V_in_regs && !Is_local;
    static constexpr bool InterleaveDQAtomics = KV_in_regs || (CombineQdOCopy && !Deterministic) || TightDetLock;
    // The next LSE and dPsum are loaded from the dK hook.
    static_assert(!PrefetchStats || InterleaveDQAtomics);

    using AtomLayoutSdP = std::conditional_t<
        !SdP_swapAB,
        Layout<Shape<Int<AtomLayoutMSdP>, Int<NumMmaWarps / AtomLayoutMSdP>, _1>>,
        Layout<Shape<Int<NumMmaWarps / AtomLayoutMSdP>, Int<AtomLayoutMSdP>, _1>>
    >;
    static constexpr bool MmaSdPEvenN = ((!SdP_swapAB ? kBlockN : kBlockM) / size<1>(AtomLayoutSdP{})) % 16 == 0;
#ifdef USE_PPU
    static_assert(MmaSdPEvenN, "MmaSdPEvenN: MMA N must be a multiple of 16 for PPU.");
#endif
    using TiledMmaSdP = TiledMMA<
        MMA_Atom_Arch,
        AtomLayoutSdP,
        Tile<Int<16 * CUTE_STATIC_V(size<0>(AtomLayoutSdP{}))>, Int<(MmaSdPEvenN ? 16 : 8) * CUTE_STATIC_V(size<1>(AtomLayoutSdP{}))>, _16>>;

    using AtomLayoutdKV = std::conditional_t<
        !dKV_swapAB,
        Layout<Shape<Int<AtomLayoutNdKV>, Int<NumMmaWarps / AtomLayoutNdKV>, _1>>,
        Layout<Shape<Int<NumMmaWarps / AtomLayoutNdKV>, Int<AtomLayoutNdKV>, _1>>
    >;
    static constexpr bool MmadKVEvenN = ((!dKV_swapAB ? kHeadDim : kBlockN) / size<1>(AtomLayoutdKV{})) % 16 == 0;
#ifdef USE_PPU
    static_assert(MmadKVEvenN, "MmadKVEvenN: MMA N must be a multiple of 16 for PPU.");
#endif
    using TiledMmadKV = TiledMMA<
        MMA_Atom_Arch,
        AtomLayoutdKV,
        Tile<Int<16 * CUTE_STATIC_V(size<0>(AtomLayoutdKV{}))>, Int<(MmadKVEvenN ? 16 : 8) * CUTE_STATIC_V(size<1>(AtomLayoutdKV{}))>, _16>>;

    using AtomLayoutdQ = std::conditional_t<
        !dQ_swapAB,
        Layout<Shape<Int<AtomLayoutMdQ>, Int<NumMmaWarps / AtomLayoutMdQ>, _1>>,
        Layout<Shape<Int<NumMmaWarps / AtomLayoutMdQ>, Int<AtomLayoutMdQ>, _1>>
    >;
    static constexpr bool MmadQEvenN = ((!dQ_swapAB ? kHeadDim : kBlockM) / size<1>(AtomLayoutdQ{})) % 16 == 0;
#ifdef USE_PPU
    static_assert(MmadQEvenN, "MmadQEvenN: MMA N must be a multiple of 16 for PPU.");
#endif
    using TiledMmadQ = TiledMMA<
        MMA_Atom_Arch,
        AtomLayoutdQ,
        Tile<Int<16 * CUTE_STATIC_V(size<0>(AtomLayoutdQ{}))>, Int<(MmadQEvenN ? 16 : 8) * CUTE_STATIC_V(size<1>(AtomLayoutdQ{}))>, _16>>;

    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int nBytePerRow = kBlockN * sizeof(Element);// 192
    // Channel-slice geometry for the PPU1v0 R2S slice layout. These are arch-agnostic ints
    // (always defined) but only consumed on the kUse_PPU1v0_SliceLayout path.
    static constexpr int PPUChannelSliceSize = 16;
    static constexpr int PPUChannelSliceCount = 2;
    static constexpr int PPUChannelSlice2Size = PPUChannelSliceSize * PPUChannelSliceCount;
    static constexpr int kBlockNGmem = kUse_PPU1v0_SliceLayout
        ? PPUChannelSlice2Size
        : (nBytePerRow % 128 == 0 ? 128 : (nBytePerRow % 64 == 0 ? 64 : 32)) / int(sizeof(Element));
    static constexpr int mBytePerRow = kBlockM * sizeof(Element);
    static constexpr int kBlockMGmem = kUse_PPU1v0_SliceLayout
        ? PPUChannelSlice2Size
        : (mBytePerRow % 128 == 0 ? 128 : (mBytePerRow % 64 == 0 ? 64 : 32)) / int(sizeof(Element));

    static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
    static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);

    // We need to accommodate both Q and Q^T (and dO and dO^T) in shared memory.
    // Q & dO are used in the SdP Mma and Q^T and dO^T are used in the dKV Mma.
    // Since this is GMMA::Major::K, the M dimension (kBlockM) doesn't matter for the layout, only the K dimension
    // changes the layout.
#if defined(USE_PPU) && USE_AIU
    using SmemLayoutAtomQdO = Layout<Shape<_8, Int<kBlockKGmem>>, Stride<Int<kBlockKGmem>, _1>>;
#else
    using SmemLayoutAtomQdO = decltype(
        composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
                    Layout<Shape<_8, Int<kBlockKGmem>>,
                           Stride<Int<kBlockKGmem>, _1>>{}));
#endif
    using SmemLayoutQ =
        decltype(tile_to_shape(SmemLayoutAtomQdO{},
                 make_shape(shape<0>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{})));
    using SmemLayoutQ_AIU_COPY =
        decltype(tile_to_shape(SmemLayoutAtomQdO{},
                 make_shape(shape<0>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages>{}), LayoutRight{}));
    using SmemLayoutdO =
        decltype(tile_to_shape(SmemLayoutAtomQdO{},
                 make_shape(shape<0>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages_dO>{})));
    using SmemLayoutdO_AIU_COPY =
        decltype(tile_to_shape(SmemLayoutAtomQdO{},
                 make_shape(shape<0>(TileShape_MNK{}), shape<2>(TileShape_MNK{}), Int<kStages_dO>{}), LayoutRight{}));

#if defined(USE_PPU) && USE_AIU
    using SmemLayoutAtomKV = Layout<Shape<_8, Int<kBlockKGmem>>, Stride<Int<kBlockKGmem>, _1>>;
#else
    using SmemLayoutAtomKV = decltype(
        composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
                    // TODO: FA2 has a slightly different layout, does it matter?
                    Layout<Shape<_8, Int<kBlockKGmem>>,
                           Stride<Int<kBlockKGmem>, _1>>{}));
#endif

    using SmemLayoutK = decltype(tile_to_shape(SmemLayoutAtomKV{}, select<1, 2>(TileShape_MNK{})));
    using SmemLayoutK_AIU_COPY = decltype(tile_to_shape(SmemLayoutAtomKV{}, select<1, 2>(TileShape_MNK{}), LayoutRight{}));
    using SmemLayoutV = decltype(tile_to_shape(SmemLayoutAtomKV{}, select<1, 2>(TileShape_MNK{})));
    using SmemLayoutV_AIU_COPY = decltype(tile_to_shape(SmemLayoutAtomKV{}, select<1, 2>(TileShape_MNK{}), LayoutRight{}));

    // TD [2023-03-19]: Idk why kPBlockN = 16 and kSwizzlePdS=3 is the fastest.
    static constexpr int kPBlockN = kBlockN % 64 == 0 ? 64 : (kBlockN % 32 == 0 ? 32 : 16);
    static_assert(kPBlockN == 16 || kPBlockN == 32 || kPBlockN == 64);
    // static constexpr int kSwizzlePdS = kPBlockN == 16 ? 1 : (kPBlockN == 32 ? 2 : 3);

#if defined(USE_PPU) && USE_AIU
    // Intermediate atoms for PdS R2Slice layout dispatch
    static constexpr int Swizzle_Slice = kBlockNGmem == 64 ? 3 : (kBlockNGmem == 32 ? 2 : 1);
    using SmemLayoutAtomPdS_CVT = Layout<Shape<_8, Int<kBlockNGmem>>, Stride<Int<kBlockNGmem>, _1>>;
    using SmemLayoutAtomPdS_Slice = Layout<Shape<Int<kBlockM>, Int<kBlockNGmem>>, Stride<Int<kBlockNGmem>, Int<1>>>;

    using SmemLayoutPdS_R2Slice = std::conditional_t<
        Use_CVT_SWZL_LD,
        decltype(tile_to_shape(
            composition(Swizzle<Swizzle_Slice, kSwizzleBase, kSwizzleBase>{},
                        SmemLayoutAtomPdS_CVT{}),
            make_shape(Int<kBlockM>{}, Int<kBlockN>{}), LayoutRight{})),
        std::conditional_t<
            (ArchTag::kMinComputeCapability >= 89),
            decltype(tile_to_shape(
                composition(Swizzle<Swizzle_Slice, kSwizzleBase, kSwizzleBase>{},
                            SmemLayoutAtomPdS_Slice{}),
                Layout<Shape<Int<kBlockM>, Int<kBlockN>>>{})),
            // PPU1v0 atom: 16×16 swizzled, tiled to 16×kBlockN
            decltype(tile_to_shape(
                tile_to_shape(
                    composition(Swizzle<1, kSwizzleBase, kSwizzleBase>{},
                                Layout<Shape<Int<16>, Int<16>>, Stride<Int<1>, Int<16>>>{}),
                    Layout<Shape<Int<16>, Int<kBlockN>>>{}),
                make_layout(make_shape(Int<kBlockM>{}, Int<kBlockN>{}), make_stride(Int<kBlockN>{}, _1{}))))>
    >;
    using SmemLayoutPdSt_R2Slice = decltype(composition(
        SmemLayoutPdS_R2Slice{},
        make_layout(make_shape(Int<kBlockN>{}, Int<kBlockM>{}),
                    make_stride(Int<kBlockM>{}, Int<1>{}))));
#endif
    static constexpr int kSwizzlePdS = 3;
    using SmemLayoutAtomPdS = decltype(
        composition(Swizzle<kSwizzlePdS, kSwizzleBase, kSwizzleBase>{},
                    Layout<Shape<Int<kBlockM>, Int<kPBlockN>>,
                           Stride<Int<kPBlockN>, _1>>{}));
    // ArchTag-aware selection of SmemLayoutPdS/SmemLayoutPdSt.
    // The v0 (PPU1v0) branch tiles with a (kBlockN, PPUChannelSlice2Size) block; on kBlockM=48
    // (Arch=89 hdim128) that block does not divide the target shape, so the branch must not
    // be instantiated for Arch!=80. Using `if constexpr` in a template context ensures the
    // discarded branch is not instantiated when kUse_PPU1v0_SliceLayout is false.
    static constexpr auto compute_SmemLayoutPdS() {
        if constexpr (kUse_PPU1v0_SliceLayout) {
            auto PdSt = tile_to_shape(
                Layout<Shape<Int<kBlockN>, Int<PPUChannelSlice2Size>>, Stride<Int<PPUChannelSlice2Size>, _1>>{},
                make_shape(Int<kBlockN>{}, Int<kBlockM>{}));
            return cute::composition(PdSt,
                make_layout(make_shape(Int<kBlockM>{}, Int<kBlockN>{}),
                            make_stride(Int<kBlockN>{}, _1{})));
        } else {
            return tile_to_shape(
                SmemLayoutAtomPdS{},
                make_shape(Int<kBlockM>{}, Int<kBlockN>{}));
        }
    }
    static constexpr auto compute_SmemLayoutPdSt() {
        if constexpr (kUse_PPU1v0_SliceLayout) {
            return tile_to_shape(
                Layout<Shape<Int<kBlockN>, Int<PPUChannelSlice2Size>>, Stride<Int<PPUChannelSlice2Size>, _1>>{},
                make_shape(Int<kBlockN>{}, Int<kBlockM>{}));
        } else {
            auto PdS = tile_to_shape(
                SmemLayoutAtomPdS{},
                make_shape(Int<kBlockM>{}, Int<kBlockN>{}));
            return cute::composition(PdS,
                make_layout(make_shape(Int<kBlockN>{}, Int<kBlockM>{}),
                            make_stride(Int<kBlockM>{}, _1{})));
        }
    }
    using SmemLayoutPdS  = decltype(compute_SmemLayoutPdS());
    using SmemLayoutPdSt = decltype(compute_SmemLayoutPdSt());

    // We set stride to be multiple of 64 so that if ShuffleLSE, even if threads read from sLSE but out of bounds,
    // it's still a valid smem address.
    using SmemLayoutLSE = cute::Layout<cute::Shape<Int<kBlockM>, Int<kStages>>, cute::Stride<_1, Int<cute::round_up(kBlockM, 64)>>>;
    using SmemLayoutLSEMma = std::conditional_t<
        SdP_swapAB,
        cute::Layout<cute::Shape<Int<kBlockN>, Int<kBlockM>, Int<kStages>>, cute::Stride<_0, _1, Int<cute::round_up(kBlockM, 64)>>>,
        cute::Layout<cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kStages>>, cute::Stride<_1, _0, Int<cute::round_up(kBlockM, 64)>>>
    >;

    // Note this is the transpose in terms of the view, not in terms of memory.
    using SmemLayoutQt =
        decltype(cute::composition(SmemLayoutQ{},
                                   make_layout(make_shape(get<2>(TileShape_MNK{}), get<0>(TileShape_MNK{}), Int<kStages>{}),
                                               make_stride(Int<kBlockM>{}, _1{}, Int<kBlockM * kHeadDim>{}))));
    using SmemLayoutdOt =
        decltype(cute::composition(SmemLayoutdO{},
                                   make_layout(make_shape(get<2>(TileShape_MNK{}), get<0>(TileShape_MNK{}), Int<kStages_dO>{}),
                                               make_stride(Int<kBlockM>{}, _1{}, Int<kBlockM * kHeadDim>{}))));
    using SmemLayoutKt =
        decltype(cute::composition(SmemLayoutK{},
                                   make_layout(make_shape(get<2>(TileShape_MNK{}), get<1>(TileShape_MNK{})),
                                               make_stride(Int<kBlockN>{}, _1{}))));
    // Thread layout, 256 or 384 threads per row
    using R2SLayoutAtomdQaccum = Layout<Shape<Int<NumMmaThreads>>>;
    using R2STiledCopydQaccum = decltype(make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementAccum>{}, R2SLayoutAtomdQaccum{},
                                                         Layout<Shape < _1>>{}));  // Val layout, 1 vals per store

    using SmemCopyAtom = Copy_Atom<PPU_U32x4_LDSM_N, Element>;
#if defined(USE_PPU) && USE_AIU
    // Use a safe BlockN (>= 128) for CVT_LOCAL template instantiation to avoid its internal
    // static_assert(BlockW % 128 == 0) firing, even when the CVT branch is never selected.
    static constexpr int kBlockN_PdS = (kBlockN >= 128) ? kBlockN : 128;
    // PdSt: pre-transpose P in shared memory and load in non-transpose fashion
    using SmemCopyAtomPdSt_AIU = Copy_Atom<std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_TSM_LD_SWZL_CVT_BWD<Element, 8, 64, kBlockM, kBlockN_PdS, dKV_swapAB, true, kBlockM / 8 * kBlockN_PdS / 64, true, 128, 64>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockNGmem, dKV_swapAB, true, kBlockN / kBlockNGmem>,
            PPU0010_TSM_LD_SWZL<Element, kBlockN, kBlockMGmem, false, false, kBlockM / kBlockMGmem>>>, Element>;
    using SmemCopyAtomdS_AIU = Copy_Atom<std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_TSM_LD_SWZL_CVT_BWD<Element, 8, 64, kBlockM, kBlockN_PdS, dQ_swapAB, false, kBlockM / 8 * kBlockN_PdS / 64, true, 64, 128, true>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockNGmem, dQ_swapAB, false, kBlockN / kBlockNGmem>,
            PPU0010_TSM_LD_SWZL<Element, kBlockN, kBlockMGmem, false, true, kBlockM / kBlockMGmem>>>, Element>;
#endif
    using SmemCopyAtomTransposed = Copy_Atom<PPU_U16x8_LDSM_T, Element>;
    // For the case where the N dimension of MmaSdP is divisible by 8 but not by 16
    using SmemCopyAtomHalf = Copy_Atom<PPU_U32x2_LDSM_N, Element>;
    // For the case where the N dimension of MmadQ is divisible by 8 but not by 16
    using SmemCopyAtomTransposedHalf = Copy_Atom<PPU_U16x4_LDSM_T, Element>;
#if defined(USE_PPU) && USE_AIU
    // The CVT copy ops always address a headdim tile padded to 128 elements.
    static constexpr int kHeadDimPadding = 128;
    using SmemCopyOpQ = std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_TSM_LD_SWZL_CVT_BWD<Element, 8, 64, kBlockM, kHeadDimPadding, SdP_swapAB, false, kBlockM / 8 * kHeadDim / 64, true, 128, 64>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, SdP_swapAB, false, kHeadDim / kBlockKGmem>,
            PPU0010_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, false, kHeadDim / kBlockKGmem>>>;
    using SmemCopyOpQt = std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_TSM_LD_SWZL_CVT_BWD<Element, 8, 64, kBlockM, kHeadDimPadding, !dKV_swapAB, true, kBlockM / 8 * kHeadDim / 64, true, 128, 64>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, !dKV_swapAB, true, kHeadDim / kBlockKGmem>,
            PPU0010_TSM_LD_SWZL<Element, kBlockM, kBlockKGmem, false, true, kHeadDim / kBlockKGmem>>>;
    using SmemCopyOpK = std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_TSM_LD_SWZL_CVT_BWD<Element, 8, 64, kBlockN, kHeadDimPadding, !SdP_swapAB, false, kBlockN / 8 * kHeadDim / 64, true, 128, 64>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, !SdP_swapAB, false, kHeadDim / kBlockKGmem>,
            PPU0010_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, false, false, kHeadDim / kBlockKGmem>>>;
    using SmemCopyOpKVt = std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_TSM_LD_SWZL_CVT_BWD<Element, 8, 64, kBlockN, kHeadDimPadding, !dQ_swapAB, true,  kBlockN / 8 * kHeadDim / 64, true, 64, 1024, true>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, !dQ_swapAB, true, kHeadDim / kBlockKGmem>,
            PPU0010_TSM_LD_SWZL<Element, kBlockN, kBlockKGmem, false, true, kHeadDim / kBlockKGmem>>>;
    using SmemCopyAtomQ = Copy_Atom<SmemCopyOpQ, Element>;
    using SmemCopyAtomQt = Copy_Atom<SmemCopyOpQt, Element>;
    using SmemCopyAtomK = Copy_Atom<SmemCopyOpK, Element>;
    using SmemCopyAtomKVt = Copy_Atom<SmemCopyOpKVt, Element>;
#else
    using SmemCopyAtomQ = SmemCopyAtom;
    using SmemCopyAtomQt = SmemCopyAtomTransposed;
    using SmemCopyAtomK = SmemCopyAtom;
    using SmemCopyAtomKVt = SmemCopyAtomTransposed;
#endif
    // If !SdP_swapAB, the accum registers hold P / dS, otherwise they hold Pt / dSt.
    // If PdS_major is MN, then we need to "transpose" the write.
    // TODO: check this write
    using R2SCopyAtomPdS = Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>;

    // We use CACHEGLOBAL instead of CACHEALWAYS for both Q and K/V, since we won't be reading
    // from the same address by the same threadblock. This is slightly faster.
    using GmemCopyStruct = std::conditional_t<
        Has_cp_async,
        PPU_CP_ASYNC_CACHEGLOBAL_ZFILL<cute::uint128_t>,
        AutoVectorizingCopyWithAssumedAlignment<128>
    >;
    using GmemCopyAtom = Copy_Atom<GmemCopyStruct, Element>;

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
    static constexpr int bits_per_aiu_Q_Cvt = 8 * kBlockKGmem * sizeof(Element) * 8;
    static constexpr int bits_per_aiu_KV_Cvt = 8 * kBlockKGmem * sizeof(Element) * 8;
    using Gmem_copy_struct_Q = std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_AIU_LOAD<cute::C<bits_per_aiu_Q_Cvt>, Element, false, 8, kBlockKGmem>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_AIU_LOAD<cute::C<bits_per_aiu_Q>, Element, false, kBlockM, kBlockKGmem>,
            PPU0010_AIU_LOAD<cute::C<bits_per_aiu_Q>, Element, false>>>;
    using Gmem_copy_struct_KV = std::conditional_t<
        Use_CVT_SWZL_LD,
        PPU0015_AIU_LOAD<cute::C<bits_per_aiu_KV_Cvt>, Element, false, 8, kBlockKGmem>,
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 89,
            PPU0015_AIU_LOAD<cute::C<bits_per_aiu_KV>, Element, false, kBlockN, kBlockKGmem>,
            PPU0010_AIU_LOAD<cute::C<bits_per_aiu_KV>, Element, false>>>;
    // CVT path loads 8 x kBlockKGmem gmem tiles, the other paths load a full kBlockM/kBlockN block.
    using GmemTiledCopyQ = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_Q, Element>{},
                        Layout<Shape <_1,_1>,
                               Stride<_1,_1>>{},
                        std::conditional_t<Use_CVT_SWZL_LD,
                            Layout<Shape <Int<8>, Int<kBlockKGmem>>>,
                            Layout<Shape <Int<kBlockM>, Int<kBlockKGmem>>>>{}));
    using GmemTiledCopyKV = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_KV, Element>{},
                        Layout<Shape <_1,_1>,
                               Stride<_1,_1>>{},
                        std::conditional_t<Use_CVT_SWZL_LD,
                            Layout<Shape <Int<8>, Int<kBlockKGmem>>>,
                            Layout<Shape <Int<kBlockN>, Int<kBlockKGmem>>>>{}));
#else
    using GmemTiledCopyQ = GmemTiledCopyQKV;
    using GmemTiledCopyKV = GmemTiledCopyQKV;
#endif
    using GmemCopyAtomLSE = Copy_Atom<GmemCopyStruct, float>;
    using GmemLayoutAtomLSE = Layout<Shape<Int<NumMmaThreads>>>;
    using GmemTiledCopyLSE = decltype(make_tiled_copy(GmemCopyAtomLSE{}, GmemLayoutAtomLSE{},
                                                      Layout<Shape<_4>>{}));  // Val layout, 4 vals per store
    // So that we don't have to check if we overshot kBlockM when we load Q
    // static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0);

    using ShapeQKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideQKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapeLSE = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen, head, batch)
    using StrideLSE = cute::Stride<_1, int64_t, int64_t>;  // (seqlen, head, batch)
    using ShapedQaccum = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen_q * d, head, batch)
    using StridedQaccum = cute::Stride<_1, int64_t, int64_t>;

    // These are tuned for speed. They don't affect correctness.
    // We have separate iterations with causal masking. Not necessary for hdim 128 but for hdim 64
    // this helps quite a bit to not have to do causal masking for most of the iterations.
    // For hdim 192, separating masking iterations results in register spills.
    // static constexpr bool SeparateMaskingIterations = kHeadDim <= 64;
    static constexpr bool SeparateMaskingIterations = false;
    // Do we keep the LSE and dPsum in each thread, or split them across 8 threads that share them and then
    // shuffle to get the value whenever we need? This can reduce register pressure when SdP_swapAB, where each
    // thread needs to keep statistics for (kBlockM / 4) rows. If !SdP_swapAB, each thread only needs to keep
    // statistic for 2 rows.
    // static constexpr bool ShuffleLSE = SdP_swapAB && kHeadDim <= 64;
    // static constexpr bool ShuffledPsum = SdP_swapAB && kHeadDim <= 64;
    static constexpr bool ShuffleLSE = SdP_swapAB && false;
    static constexpr bool ShuffledPsum = SdP_swapAB && false;

    static constexpr bool Share_QV_Smem = V_in_regs;
    using SmemP_t = std::conditional_t<Mma_dKV_is_RS, cute::array<Element, 0>, cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>>>;

    struct CUTE_ALIGNAS(128) TensorStorageSharedQV {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        union {
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
            cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        };
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdO>> smem_do;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_ds;
        SmemP_t smem_p;
        cute::array_aligned<ElementAccum, cute::cosize_v<SmemLayoutLSE>> smem_lse;
        cute::array_aligned<ElementAccum, cute::cosize_v<SmemLayoutLSE>> smem_dpsum;
    };

    struct CUTE_ALIGNAS(128) TensorStorageSeparateQV {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdO>> smem_do;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_ds;
        SmemP_t smem_p;
        cute::array_aligned<ElementAccum, cute::cosize_v<SmemLayoutLSE>> smem_lse;
        cute::array_aligned<ElementAccum, cute::cosize_v<SmemLayoutLSE>> smem_dpsum;
    };

    struct CUTE_ALIGNAS(128) TensorStorageAliasPdS {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdO>> smem_do;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_ds;
    };

    using TensorStorage = std::conditional_t<Share_QV_Smem, TensorStorageSharedQV,
        std::conditional_t<AliasPdS, TensorStorageAliasPdS, TensorStorageSeparateQV>>;

    // Host side kernel arguments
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
        int dq_flag_m_blocks = 0;
    };

    // Device side kernel params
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
        int dq_flag_m_blocks = 0;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        if constexpr (Deterministic) { assert(args.dq_semaphore != nullptr); }
        // Avoid dividing by zero
        cutlass::FastDivmod attention_chunk_divmod(args.attention_chunk >= 1 ? args.attention_chunk : 1);
        attention_chunk_divmod.divisor = args.attention_chunk;
        // If there's tanh softcapping, we do tanh(scores * softmax_scale / softcap_val) * softcap_val.
        // Right after this, we multiply by log2(e) before applying exp2.
        // To reduce the number of instructions, we instead pre-multiply softmax_scale / softcap_val
        // (assigning it to params.softcap_val) and pre-multiply softcap_val * log2(e)
        // (assigning it to params.softmax_scale_log2).
        // In the backward, we need to multiply by
        // (1 - tanh^2) * softmax_scale / softcap_val * softcap_val = (1 - tanh^2) * softmax_scale.
        // Instead we multiply by (1 - tanh^2) and multiply dK and dV by params.softmax_scale
        // (the original softmax_scale) at the end.
        return {args.ptr_Q, args.shape_Q, args.stride_Q,
                args.ptr_K, args.shape_K, args.stride_K,
                args.ptr_V, args.shape_V, args.stride_V,
                args.ptr_dO, args.shape_dO, args.stride_dO,
                args.ptr_dQaccum, args.shape_dQaccum, args.stride_dQaccum,
                cutlass::FastDivmod(cute::ceil_div(get<2>(args.shape_Q), get<2>(args.shape_K))),
                args.ptr_LSE_log2, args.shape_LSE, args.stride_LSE_log2, args.ptr_dPsum, args.stride_dPsum,
                args.softmax_scale,
                !Has_softcap ? float(args.softmax_scale * M_LOG2E) : float(args.softcap_val * M_LOG2E),
                args.window_size_left, args.window_size_right, attention_chunk_divmod,
                !Has_softcap ? 0.f : args.softmax_scale / args.softcap_val,
                args.num_batch, args.dq_semaphore,
                args.cu_seqlens_q, args.cu_seqlens_k, args.seqused_q, args.seqused_k, args.dq_flag_m_blocks};
    }

    CUTLASS_DEVICE static void acquire_dq(int* dq_lock_ptr, int offset, int n_block, int thread_idx) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        if (thread_idx == 0) {
            int const* flag = dq_lock_ptr + offset;
            int val;
            do {
                asm volatile ("ppu.ld.global.acquire.gpu.b32 %0, [%1];\n"
                              : "=r"(val) : "l"(flag) : "memory");
            } while (val != n_block);
        }
        // Every warp must observe the acquire before updating dQ.
        __syncthreads();
#else
        using DqBarrier = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;
        DqBarrier::wait_eq(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                           offset, n_block);
#endif
    }

    template <bool Segments = false, bool SeparateDQ = false, typename SharedStorage, typename FrgTensordKV>
    CUTLASS_DEVICE bool
    mma(Params const& params,
        FrgTensordKV& tdKrdK,
        FrgTensordKV& tdVrdV,
        int thread_idx,
        cute::tuple<int32_t, int32_t, int32_t> block_coord,
        SharedStorage& shared_storage,
        // The prefix and suffix share the same ordered dK/dV recurrence.
        // A positive cut offers a handoff. A negative cut resumes a saved prefix.
        int cut = 0, float* carry = nullptr, int* flag = nullptr
        ) {
        static_assert(is_rmem<FrgTensordKV>::value, "dK and dV tensor must be rmem resident.");

        int n_block = get<0>(block_coord);
        int bidh = get<1>(block_coord);
        int bidb = get<2>(block_coord);
        SeqlenInfo_t seqlen_info{
            bidb, get<0>(params.shape_Q), size<0>(params.shape_K),
            params.cu_seqlens_q, params.cu_seqlens_k, params.seqused_q, params.seqused_k
        };
        auto m_block_min_max = BlockMN_t::get_m_block_min_max(
            seqlen_info, n_block, bidb,
            params.window_size_left, params.window_size_right, 0 /*sink_token_length*/);
        int const m_block_min = Segments && cut < 0 ? -cut : get<0>(m_block_min_max);
        int const m_block_max = get<1>(m_block_min_max);
        // It's possible to have m_block_max <= m_block_min. Exit early
        if constexpr (Is_causal || Is_local || Varlen) {
            if (m_block_max <= m_block_min) { return false; }
        }

        // Deterministic dQ: backward tiles are tiled along KV (n_block), so every n_block CTA
        // atomically accumulates into the same dQ. Serialize those accumulations in n_block order
        // per (m_block, batch, head), mirroring the SM90 mainloop. The semaphore is zeroed by the
        // backward preprocess kernel and indexed exactly the same way there.
        //
        // With a full window every valid KV block contributes to every Q tile.
        // For causal attention m_block_min is monotonic in n_block, so every predecessor of a
        // participating CTA also participates in that m_block and the counter can reach n_block.
        int const dq_num_batch = params.num_batch;
        int const dq_num_head = get<2>(params.shape_Q);
        using DqBarrier = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;
        int const dq_m_stride = HeadMajorDqFlags ? 1 : dq_num_batch * dq_num_head;
        auto const dq_bh = static_cast<int64_t>(bidb) * dq_num_head + bidh;
        int *dq_lock_ptr = !Deterministic ? nullptr
            : params.dq_semaphore + dq_bh * (HeadMajorDqFlags ? params.dq_flag_m_blocks : 1);

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
        static constexpr bool UseCursor = !Varlen && Stagger_dQ_dV && Deterministic && !Is_local
            && ArchTag::kMinComputeCapability == 89 && kHeadDim == 256 && kBlockM == 64 && kBlockN == 128
            && std::is_same_v<Element, cutlass::bfloat16_t>;
#else
        static constexpr bool UseCursor = false;
#endif
        int64_t const cursor_stride = int64_t(dq_num_batch) * dq_num_head;
        int64_t const cursor_index = int64_t(n_block) * cursor_stride + bidb * dq_num_head + bidh;
        int covered_until = 0;  // Only lane 0 of warp 0 consumes this value.
        Tensor sQ = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ{});
        Tensor sdO = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_do.data()), SmemLayoutdO{});
        Tensor sK = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK{});
        // R2S copy view: AIU_LOAD writes 8x64 tiles in row-major (LayoutRight) order.
        // The compute path still uses sQ/sdO/sK/sV (LayoutLeft) for partition_S.
        // PPU copy atoms compute smem addresses internally, so both views share the
        // same physical buffer as long as swzl_mode is consistent.
        // Only referenced on the Use_CVT_SWZL_LD path.
        Tensor sQ_AIU_COPY_CVT = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQ_AIU_COPY{});
        Tensor sdO_AIU_COPY_CVT = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_do.data()), SmemLayoutdO_AIU_COPY{});
        Tensor sK_AIU_COPY_CVT = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutK_AIU_COPY{});
        Tensor sV_AIU_COPY_CVT = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutV_AIU_COPY{});
        Tensor sV = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_v.data()), SmemLayoutV{});
        Tensor sQt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_q.data()), SmemLayoutQt{});
        Tensor sdOt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_do.data()), SmemLayoutdOt{});
        Tensor sKt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_k.data()), SmemLayoutKt{});
        auto* smem_p = [&] {
            if constexpr (AliasPdS) { return shared_storage.tensors.mainloop.smem_ds.data(); }
            else { return shared_storage.tensors.mainloop.smem_p.data(); }
        }();
        Tensor sP = make_tensor(make_smem_ptr(smem_p), SmemLayoutPdS{});
        Tensor sPt = make_tensor(make_smem_ptr(smem_p), SmemLayoutPdSt{});
        Tensor sdS = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_ds.data()), SmemLayoutPdS{});

#if defined(USE_PPU) && USE_AIU
        // Always declare slice-layout smem views in PPU builds; the layout types are
        // ArchTag-aware (use std::conditional_t internally) and valid for all archs.
        // They are consumed only when kUse_R2S_SliceLayout is true.
        Tensor sdS_slice = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_ds.data()), SmemLayoutPdS_R2Slice{});
        Tensor sdSt_slice = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_ds.data()), SmemLayoutPdSt_R2Slice{});
        Tensor sP_slice = make_tensor(make_smem_ptr(smem_p), SmemLayoutPdS_R2Slice{});
        Tensor sPt_slice = make_tensor(make_smem_ptr(smem_p), SmemLayoutPdSt_R2Slice{});
#endif
        Tensor sdSt = make_tensor(make_smem_ptr(shared_storage.tensors.mainloop.smem_ds.data()), SmemLayoutPdSt{});
        auto smem_stats = [&](auto is_lse, auto layout) {
            if constexpr (AliasPdS) { return nullptr; }
            else {
                auto* ptr = decltype(is_lse)::value ? shared_storage.tensors.mainloop.smem_lse.data()
                                                   : shared_storage.tensors.mainloop.smem_dpsum.data();
                return make_tensor(make_smem_ptr(ptr), layout);
            }
        };
        auto sLSE = smem_stats(cute::true_type{}, SmemLayoutLSE{});
        auto sdPsum = smem_stats(cute::false_type{}, SmemLayoutLSE{});
        auto sLSEMmaStaged = smem_stats(cute::true_type{}, SmemLayoutLSEMma{});
        auto sdPsumMmaStaged = smem_stats(cute::false_type{}, SmemLayoutLSEMma{});

        bool const is_varlen_q = Varlen && params.cu_seqlens_q;
        bool const is_varlen_k = Varlen && params.cu_seqlens_k;
        int bidh_kv = params.qhead_per_khead_divmod.divide(bidh);
        Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q), params.shape_Q, params.stride_Q)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor mdO = make_tensor(make_gmem_ptr(params.ptr_dO), params.shape_dO, params.stride_dO)(_, _, bidh, !is_varlen_q ? bidb : 0);
        Tensor mK = make_tensor(make_gmem_ptr(params.ptr_K), params.shape_K, params.stride_K)(_, _, bidh_kv, !is_varlen_k ? bidb : 0);
        Tensor mV = make_tensor(make_gmem_ptr(params.ptr_V), params.shape_V, params.stride_V)(_, _, bidh_kv, !is_varlen_k ? bidb : 0);
        Tensor mLSE = make_tensor(make_gmem_ptr(params.ptr_LSE_log2), params.shape_LSE, params.stride_LSE_log2)(_, bidh, !is_varlen_q ? bidb : 0);
        Tensor mdPsum = make_tensor(make_gmem_ptr(params.ptr_dPsum), params.shape_LSE, params.stride_dPsum)(_, bidh, !is_varlen_q ? bidb : 0);
        auto* dq_base = params.ptr_dQaccum;
        if constexpr (SeparateDQ) {
            static_assert(TightDetLock && !Is_causal && !Varlen && kBlockN == 128);
            dq_base += int64_t(n_block) * dq_num_head * dq_num_batch * get<0>(params.shape_dQaccum);
        }
        Tensor mdQaccum = make_tensor(make_gmem_ptr(dq_base),
                                      params.shape_dQaccum, params.stride_dQaccum)(_, bidh, !is_varlen_q ? bidb : 0);

        Tensor gQ = local_tile(make_mix_tensor_like(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mQ)), select<0, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (M, K, _)
        Tensor gdO = local_tile(make_mix_tensor_like(domain_offset(make_coord(seqlen_info.offset_q, _0{}), mdO)), select<0, 2>(TileShape_MNK{}), make_coord(_, _0{}));  // (M, K, _)
        Tensor gK = local_tile(make_mix_tensor_like(domain_offset(make_coord(seqlen_info.offset_k, _0{}), mK)), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (N, K)
        Tensor gV = local_tile(make_mix_tensor_like(domain_offset(make_coord(seqlen_info.offset_k, _0{}), mV)), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (N, K)
        Tensor gLSE = local_tile(domain_offset(make_coord(seqlen_info.offset_q_padded), mLSE), select<0>(TileShape_MNK{}), make_coord(_));  // (M, _)
        Tensor gdPsum = local_tile(domain_offset(make_coord(seqlen_info.offset_q_padded), mdPsum), select<0>(TileShape_MNK{}), make_coord(_));  // (M, _)
        auto stats_mma = [&](auto const& global, auto const& staged) {
            if constexpr (AliasPdS) {
                return make_tensor(global.data(), make_layout(
                    make_shape(Int<kBlockM>{}, Int<kBlockN>{}, size<1>(global)),
                    make_stride(stride<0>(global), _0{}, stride<1>(global))));
            } else { return staged; }
        };
        Tensor sLSEMma = stats_mma(gLSE, sLSEMmaStaged);
        Tensor sdPsumMma = stats_mma(gdPsum, sdPsumMmaStaged);
        Tensor gdQaccum = local_tile(domain_offset(make_coord(seqlen_info.offset_q_padded * kHeadDim), mdQaccum), Shape<Int<kBlockM * kHeadDim>>{}, make_coord(_));  // (M * K, _)

        GmemTiledCopyQ gmem_tiled_copy_Q;
        GmemTiledCopyKV gmem_tiled_copy_K;
        GmemTiledCopyKV gmem_tiled_copy_V;
        GmemTiledCopyQ gmem_tiled_copy_dO;
        auto gmem_thr_copy_Q = gmem_tiled_copy_Q.get_thread_slice(thread_idx);
        auto gmem_thr_copy_K = gmem_tiled_copy_K.get_thread_slice(thread_idx);
        auto gmem_thr_copy_V = gmem_tiled_copy_V.get_thread_slice(thread_idx);
        auto gmem_thr_copy_dO = gmem_tiled_copy_dO.get_thread_slice(thread_idx);
        auto gmem_thr0_copy_Q = gmem_tiled_copy_Q.get_thread_slice(_0{});  // For index calculation
        auto gmem_thr0_copy_KV = gmem_tiled_copy_K.get_thread_slice(_0{});  // For index calculation
        GmemTiledCopyLSE gmem_tiled_copy_lse;
        auto gmem_thr_copy_lse = gmem_tiled_copy_lse.get_thread_slice(thread_idx);
        R2STiledCopydQaccum r2s_tiled_copy_dQaccum;
        auto r2s_thr_copy_dQaccum = r2s_tiled_copy_dQaccum.get_thread_slice(thread_idx);

        Tensor tQgQ = gmem_thr_copy_Q.partition_S(gQ);
        Tensor tQsQ = gmem_thr_copy_Q.partition_D(sQ);
        Tensor tdOgdO = gmem_thr_copy_dO.partition_S(gdO);
        Tensor tdOsdO = gmem_thr_copy_dO.partition_D(sdO);
        auto partition_stats = [&](auto const& stats) {
            if constexpr (AliasPdS) { return nullptr; }
            else { return gmem_thr_copy_lse.partition_D(stats); }
        };
        Tensor tLSEgLSE = gmem_thr_copy_lse.partition_S(gLSE);
        auto tLSEsLSE = partition_stats(sLSE);
        Tensor tLSEgdPsum = gmem_thr_copy_lse.partition_S(gdPsum);
        auto tLSEsdPsum = partition_stats(sdPsum);
        // We can reuse r2s_thr_copy_dQaccum for this partitioning
        Tensor tdQgdQaccum = r2s_thr_copy_dQaccum.partition_D(gdQaccum);
        // if (blockIdx.x == 0 && threadIdx.x == 128) { print(mdQaccum); printf("\n"); print(gdQaccum_); printf("\n"); print(gdQaccum); printf("\n"); print(tdQgdQaccum); printf("\n"); }

        TiledMmaSdP tiled_mma_SdP;
        TiledMmadKV tiled_mma_dKV;
        TiledMmadQ tiled_mma_dQ;

        auto thr_mma_SdP = tiled_mma_SdP.get_thread_slice(thread_idx);
        auto thr_mma_dKV = tiled_mma_dKV.get_thread_slice(thread_idx);
        auto thr_mma_dQ = tiled_mma_dQ.get_thread_slice(thread_idx);

        // Allocate "fragments/descriptors"
        // We have to use the templated mma_partition_fragment_AB instead of cute::conditional_return or lambda,
        // because some partition_fragment_A/B don't compile.
        // https://stackoverflow.com/questions/50051473/if-constexpr-in-c17-does-not-work-in-a-non-templated-function
        Tensor tdPrV = mma_partition_fragment_AB</*A=*/SdP_swapAB>(thr_mma_SdP, sV);

#if defined(USE_PPU) && USE_AIU
        if constexpr (ArchTag::kMinComputeCapability >= 89) {
            if constexpr (Use_CVT_SWZL_LD) {
                // CVT path: 8x64 tile desc for direct AIU copy loops.
                // gmem block offset is handled by the direct AIU copy loop.
                static constexpr int kBlockNPerAiuLoad = 8;
                gmem_tiled_copy_Q.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockKGmem, get<0>(params.stride_Q));
                gmem_tiled_copy_K.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockNGmem, get<0>(params.stride_K));
                gmem_tiled_copy_V.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockNGmem, get<0>(params.stride_V));
                gmem_tiled_copy_dO.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockKGmem, get<0>(params.stride_dO));
            } else {
                gmem_tiled_copy_Q.desc_.init(nullptr, seqlen_info.seqlen_q, get<1>(params.shape_Q), get<0>(params.stride_Q));
                gmem_tiled_copy_K.desc_.init(nullptr, seqlen_info.seqlen_k, get<1>(params.shape_Q), get<0>(params.stride_K));
                gmem_tiled_copy_V.desc_.init(nullptr, seqlen_info.seqlen_k, get<1>(params.shape_V), get<0>(params.stride_V));
                gmem_tiled_copy_dO.desc_.init(nullptr, seqlen_info.seqlen_q, get<1>(params.shape_V), get<0>(params.stride_dO));
            }
        } else {
            int aiu_offset_q = get<1>(params.shape_Q) == kHeadDim ? 0 : (get<0>(params.stride_Q) - get<1>(params.shape_Q));
            int aiu_offset_k = get<1>(params.shape_Q) == kHeadDim ? 0 : (get<0>(params.stride_K) - get<1>(params.shape_Q));
            int aiu_offset_v = get<1>(params.shape_V) == kHeadDim ? 0 : (get<0>(params.stride_V) - get<1>(params.shape_V));
            int aiu_offset_do = get<1>(params.shape_V) == kHeadDim ? 0 : (get<0>(params.stride_dO) - get<1>(params.shape_V));
            gmem_tiled_copy_Q.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_q, get<0>(params.stride_Q), kBlockM, kBlockKGmem, aiu_offset_q};
            gmem_tiled_copy_K.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_k, get<0>(params.stride_K), kBlockN, kBlockKGmem, aiu_offset_k};
            gmem_tiled_copy_V.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_k, get<0>(params.stride_V), kBlockN, kBlockKGmem, aiu_offset_v};
            gmem_tiled_copy_dO.desc_ = AiuDesc{nullptr, seqlen_info.seqlen_q, get<0>(params.stride_dO), kBlockM, kBlockKGmem, aiu_offset_do};
        }
        const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
        const int tid_thread_slice = warp_idx * 32;
        // r2S thread index for the slice layout. Only the PPU1v0 (Arch=80) slice path performs
        // the warp-pair shuffle; the PPU1v5 (Arch=89) path and all non-slice paths use thread_idx.
        auto r2S_thread_idx_PdS = thread_idx;
        if constexpr (kUse_PPU1v0_SliceLayout) {
            if (warp_idx % 2) { // keep slice0 layout
                r2S_thread_idx_PdS = __shfl_sync(0xffffffff, r2S_thread_idx_PdS, (r2S_thread_idx_PdS & 31) ^ PPUChannelSliceCount); // simulate slice1 layout: exchage t0~3 with t4~7, t8~11 with t12~15, t16~19 with t20~23, t24~27 with t28~t31
            }
        }
#else
        const int tid_thread_slice = thread_idx;
#endif
        // Copy Atom retiling
        auto smem_copy_atom_SdP_B = cute::conditional_return<MmaSdPEvenN>(SmemCopyAtom{}, SmemCopyAtomHalf{});
#if defined(USE_PPU) && USE_AIU
        auto smem_tiled_copy_QdO = cute::conditional_return<!SdP_swapAB>(make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_SdP), make_tiled_copy_B(SmemCopyAtomQ{}, tiled_mma_SdP));
#else
        auto smem_tiled_copy_QdO = cute::conditional_return<!SdP_swapAB>(make_tiled_copy_A(SmemCopyAtom{}, tiled_mma_SdP), make_tiled_copy_B(smem_copy_atom_SdP_B, tiled_mma_SdP));
#endif
        auto smem_thr_copy_QdO = smem_tiled_copy_QdO.get_thread_slice(tid_thread_slice);
        Tensor tSsQ = smem_thr_copy_QdO.partition_S(make_mix_tensor_like(sQ));
        Tensor tdPsdO = smem_thr_copy_QdO.partition_S(make_mix_tensor_like(sdO));

#if defined(USE_PPU) && USE_AIU
        auto smem_tiled_copy_KV = cute::conditional_return<!SdP_swapAB>(make_tiled_copy_B(SmemCopyAtomK{}, tiled_mma_SdP), make_tiled_copy_A(SmemCopyAtomK{}, tiled_mma_SdP));
#else
        auto smem_tiled_copy_KV = cute::conditional_return<!SdP_swapAB>(make_tiled_copy_B(smem_copy_atom_SdP_B, tiled_mma_SdP), make_tiled_copy_A(SmemCopyAtom{}, tiled_mma_SdP));
#endif
        auto smem_thr_copy_KV = smem_tiled_copy_KV.get_thread_slice(tid_thread_slice);
        Tensor tSsK = smem_thr_copy_KV.partition_S(make_mix_tensor_like(sK));
        Tensor tdPsV = smem_thr_copy_KV.partition_S(make_mix_tensor_like(sV));

        auto r2s_tiled_copy_PdS = make_tiled_copy_C(R2SCopyAtomPdS{}, tiled_mma_SdP);
#if defined(USE_PPU) && USE_AIU
        // ArchTag-gated slice layout selection. Wrapped in a USE_PPU guard because the *_slice
        // smem views are only declared in PPU builds; `if constexpr` picks the right branch per
        // enclosing template's ArchTag so ppu001-pass compilation of Arch=89 templates does not
        // instantiate the slice-layout branch.
        auto r2s_thr_copy_PdS = [&] {
            if constexpr (kUse_R2S_SliceLayout) {
                return r2s_tiled_copy_PdS.get_thread_slice(r2S_thread_idx_PdS);
            } else {
                return r2s_tiled_copy_PdS.get_thread_slice(thread_idx);
            }
        }();
        Tensor tdSsdS = [&] {
            if constexpr (kUse_R2S_SliceLayout) {
                return r2s_thr_copy_PdS.partition_D(cute::conditional_return<!SdP_swapAB>(sdS_slice, sdSt_slice));  // ((Atom,AtomNum),PIPE_M,PIPE_N)
            } else {
                return r2s_thr_copy_PdS.partition_D(cute::conditional_return<!SdP_swapAB>(sdS, sdSt));              // ((Atom,AtomNum),PIPE_M,PIPE_N)
            }
        }();
        Tensor tPsP = [&] {
            if constexpr (kUse_R2S_SliceLayout) {
                return r2s_thr_copy_PdS.partition_D(cute::conditional_return<!SdP_swapAB>(sP_slice, sPt_slice));    // ((Atom,AtomNum),PIPE_M,PIPE_N)
            } else {
                return r2s_thr_copy_PdS.partition_D(cute::conditional_return<!SdP_swapAB>(sP, sPt));                // ((Atom,AtomNum),PIPE_M,PIPE_N)
            }
        }();
#else
        auto r2s_thr_copy_PdS = r2s_tiled_copy_PdS.get_thread_slice(thread_idx);
        Tensor tdSsdS = r2s_thr_copy_PdS.partition_D(cute::conditional_return<!SdP_swapAB>(sdS, sdSt));      // ((Atom,AtomNum),PIPE_M,PIPE_N)
        Tensor tPsP = r2s_thr_copy_PdS.partition_D(cute::conditional_return<!SdP_swapAB>(sP, sPt));      // ((Atom,AtomNum),PIPE_M,PIPE_N)
#endif
        // if (blockIdx.x == 0 && threadIdx.x == 128) { print(r2s_thr_copy_PdS); print(sP); printf("\n"); print(sPt); printf("\n"); print(tPsP); printf("\n"); print(tdSsdS); printf("\n"); }

#if defined(USE_PPU) && USE_AIU
        // TODO: Adapt SmemCopyAtomTransposedHalf
        auto smem_copy_atom_dKV_B = [&] {
            if constexpr (kUse_R2S_SliceLayout) {
                return cute::conditional_return<MmadKVEvenN>(SmemCopyAtomPdSt_AIU{}, SmemCopyAtomTransposedHalf{});
            } else {
                return cute::conditional_return<MmadKVEvenN>(SmemCopyAtomTransposed{}, SmemCopyAtomTransposedHalf{});
            }
        }();
        auto smem_tiled_copy_PdSt = [&] {
            if constexpr (kUse_R2S_SliceLayout) {
                return cute::conditional_return<!dKV_swapAB>(make_tiled_copy_A(SmemCopyAtomPdSt_AIU{}, tiled_mma_dKV), make_tiled_copy_B(smem_copy_atom_dKV_B, tiled_mma_dKV));
            } else {
                return cute::conditional_return<!dKV_swapAB>(make_tiled_copy_A(SmemCopyAtomTransposed{}, tiled_mma_dKV), make_tiled_copy_B(smem_copy_atom_dKV_B, tiled_mma_dKV));
            }
        }();
        auto smem_thr_copy_PdSt = smem_tiled_copy_PdSt.get_thread_slice(kUse_R2S_SliceLayout ? tid_thread_slice : thread_idx);
        Tensor tdVsPt = [&] {
            if constexpr (kUse_R2S_SliceLayout) { return smem_thr_copy_PdSt.partition_S(make_mix_tensor_like(sPt)); }
            else { return smem_thr_copy_PdSt.partition_S(sPt); }
        }();
        Tensor tdKsdSt = [&] {
            if constexpr (kUse_R2S_SliceLayout) { return smem_thr_copy_PdSt.partition_S(make_mix_tensor_like(sdSt)); }
            else { return smem_thr_copy_PdSt.partition_S(sdSt); }
        }();
#else
        auto smem_copy_atom_dKV_B = cute::conditional_return<MmadKVEvenN>(SmemCopyAtomTransposed{}, SmemCopyAtomTransposedHalf{});
        auto smem_tiled_copy_PdSt = cute::conditional_return<!dKV_swapAB>(make_tiled_copy_A(SmemCopyAtomTransposed{}, tiled_mma_dKV), make_tiled_copy_B(smem_copy_atom_dKV_B, tiled_mma_dKV));
        auto smem_thr_copy_PdSt = smem_tiled_copy_PdSt.get_thread_slice(thread_idx);
        Tensor tdVsPt = smem_thr_copy_PdSt.partition_S(sPt);
        Tensor tdKsdSt = smem_thr_copy_PdSt.partition_S(sdSt);
#endif

#if defined(USE_PPU) && USE_AIU
        auto smem_tiled_copy_QdOt = cute::conditional_return<!dKV_swapAB>(make_tiled_copy_B(SmemCopyAtomQt{}, tiled_mma_dKV), make_tiled_copy_A(SmemCopyAtomQt{}, tiled_mma_dKV));
#else
        auto smem_tiled_copy_QdOt = cute::conditional_return<!dKV_swapAB>(make_tiled_copy_B(smem_copy_atom_dKV_B, tiled_mma_dKV), make_tiled_copy_A(SmemCopyAtomTransposed{}, tiled_mma_dKV));
#endif
        auto smem_thr_copy_QdOt = smem_tiled_copy_QdOt.get_thread_slice(tid_thread_slice);
        Tensor tdVsdOt = smem_thr_copy_QdOt.partition_S(make_mix_tensor_like(sdOt));
        Tensor tdKsQt = smem_thr_copy_QdOt.partition_S(make_mix_tensor_like(sQt));

#if defined(USE_PPU) && USE_AIU
        auto smem_tiled_copy_dS = [&] {
            if constexpr (kUse_R2S_SliceLayout) {
                return cute::conditional_return<!dQ_swapAB>(
                    make_tiled_copy_A(SmemCopyAtomdS_AIU{}, tiled_mma_dQ),
                    make_tiled_copy_B(cute::conditional_return<MmadQEvenN>(SmemCopyAtom{}, SmemCopyAtomHalf{}), tiled_mma_dQ));
            } else {
                return cute::conditional_return<!dQ_swapAB>(
                    make_tiled_copy_A(SmemCopyAtom{}, tiled_mma_dQ),
                    make_tiled_copy_B(cute::conditional_return<MmadQEvenN>(SmemCopyAtom{}, SmemCopyAtomHalf{}), tiled_mma_dQ));
            }
        }();
        auto smem_thr_copy_dS = smem_tiled_copy_dS.get_thread_slice(kUse_R2S_SliceLayout ? tid_thread_slice : thread_idx);
        Tensor tdQsdS = [&] {
            if constexpr (kUse_R2S_SliceLayout) { return smem_thr_copy_dS.partition_S(make_mix_tensor_like(sdS)); }
            else { return smem_thr_copy_dS.partition_S(sdS); }
        }();
#else
        auto smem_tiled_copy_dS = cute::conditional_return<!dQ_swapAB>(
            make_tiled_copy_A(SmemCopyAtom{}, tiled_mma_dQ),
            make_tiled_copy_B(cute::conditional_return<MmadQEvenN>(SmemCopyAtom{}, SmemCopyAtomHalf{}), tiled_mma_dQ));
        auto smem_thr_copy_dS = smem_tiled_copy_dS.get_thread_slice(thread_idx);
        Tensor tdQsdS = smem_thr_copy_dS.partition_S(sdS);
#endif

        auto smem_tiled_copy_Kt = cute::conditional_return<!dQ_swapAB>(
#if defined(USE_PPU) && USE_AIU
            make_tiled_copy_B(SmemCopyAtomKVt{}, tiled_mma_dQ),
            make_tiled_copy_A(SmemCopyAtomKVt{}, tiled_mma_dQ));
#else
            make_tiled_copy_B(cute::conditional_return<MmadQEvenN>(SmemCopyAtomTransposed{}, SmemCopyAtomTransposedHalf{}), tiled_mma_dQ),
            make_tiled_copy_A(SmemCopyAtomTransposed{}, tiled_mma_dQ));
#endif
        auto smem_thr_copy_Kt = smem_tiled_copy_Kt.get_thread_slice(tid_thread_slice);
        Tensor tdQsKt = smem_thr_copy_Kt.partition_S(make_mix_tensor_like(sKt));

        // thr_mma_SdP.partition_C(sLSEMma) has shape (MMA=4, MMA_M, MMA_N, PIPE), we only take the col indices
        // or row indices, depending on whether SdP_swapAB.
#ifdef USE_PPU
        Tensor tSsLSEMma = [&]() -> auto {
            if constexpr (ArchTag::kMinComputeCapability >= 89) {
                return group_modes<0, 2>(logical_divide(thr_mma_SdP.partition_C(sLSEMma), Shape<_2>{})(make_coord(_, make_coord(_, _0{})), _, _, _));
            } else {
                return logical_divide(thr_mma_SdP.partition_C(sLSEMma), Shape<_4>{});  // (4, 2, MMA_M, MMA_N, PIPE)
            }
        }();
#else
        Tensor tSsLSEMma = logical_divide(thr_mma_SdP.partition_C(sLSEMma), Shape<_2>{});  // (2, 2, MMA_M, MMA_N, PIPE)
#endif
        Tensor tSsLSE = group_modes<0, 2>(cute::conditional_return<!SdP_swapAB>(
            tSsLSEMma(make_coord(_0{}, _), _, _0{}, _),  // (2, MMA_M, PIPE)
            tSsLSEMma(make_coord(_, _0{}), _0{}, _, _)));  // (2, MMA_N, PIPE)
#ifdef USE_PPU
        Tensor tSsdPsumMma = [&]() -> auto {
            if constexpr (ArchTag::kMinComputeCapability >= 89) {
                return group_modes<0, 2>(logical_divide(thr_mma_SdP.partition_C(sdPsumMma), Shape<_2>{})(make_coord(_, make_coord(_, _0{})), _, _, _));
            } else {
                return logical_divide(thr_mma_SdP.partition_C(sdPsumMma), Shape<_4>{});
            }
        }();
#else
        Tensor tSsdPsumMma = logical_divide(thr_mma_SdP.partition_C(sdPsumMma), Shape<_2>{});
#endif
        Tensor tSsdPsum = group_modes<0, 2>(cute::conditional_return<!SdP_swapAB>(
            tSsdPsumMma(make_coord(_0{}, _), _, _0{}, _),  // (2, MMA_M, PIPE)
            tSsdPsumMma(make_coord(_, _0{}), _0{}, _, _)));  // (2, MMA_N, PIPE)
        // if (blockIdx.x == 0 && threadIdx.x == 128) { print(sLSEMma); printf("\n"); print(tLSEsLSE); printf("\n"); }
        // If we want to split the stats among the 8 threads that share the same rows.
        static constexpr int kStatsPerThread = cute::ceil_div(decltype(size<0>(tSsLSE))::value * kStages, 8);

        // Predicates
        Tensor cQ = cute::make_identity_tensor(select<0, 2>(TileShape_MNK{}));
        Tensor tQcQ = gmem_thr_copy_Q.partition_S(cQ);
        Tensor t0QcQ = gmem_thr0_copy_Q.partition_S(cQ);
        Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < get<1>(params.shape_Q); }
        Tensor cLSE = cute::make_identity_tensor(select<0>(TileShape_MNK{}));
        Tensor tLSEcLSE = gmem_thr_copy_lse.partition_S(cLSE);
        Tensor tdOpdO = make_tensor<bool>(make_shape(size<2>(tdOsdO)));
        #pragma unroll
        for (int k = 0; k < size(tdOpdO); ++k) { tdOpdO(k) = get<1>(tQcQ(_0{}, _0{}, k)) < get<1>(params.shape_dO); }

        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;

        flash::Mask<kBlockM, kBlockN, false /*PackGQA*/, TiledMmaSdP, SdP_swapAB> mask(
            thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0 /*sink_token_length*/,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod
        );

        {
            Tensor tKsK = [&]() -> auto {
                if constexpr (Use_CVT_SWZL_LD) {
                    return gmem_thr_copy_K.partition_D(sK_AIU_COPY_CVT);
                } else {
                    return gmem_thr_copy_K.partition_D(sK);
                }
            }();

            Tensor tKgK = gmem_thr_copy_K.partition_S(gK);  // (KCPY, KCPY_N, KCPY_K, nblocksN)
            Tensor tVgV = gmem_thr_copy_V.partition_S(gV);  // (VCPY, VCPY_N, VCPY_K, nblocksN)
            Tensor tVsV = gmem_thr_copy_V.partition_D(sV);
            // Predicates
            Tensor cKV = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));
            Tensor tKVcKV = gmem_thr_copy_K.partition_S(cKV);
            Tensor t0KVcKV = gmem_thr0_copy_KV.partition_S(cKV);
            Tensor tKpK = make_tensor<bool>(make_shape(size<2>(tKsK)));
            Tensor tVpV = make_tensor<bool>(make_shape(size<2>(tVsV)));
            #pragma unroll
            for (int k = 0; k < size(tKpK); ++k) { tKpK(k) = get<1>(tKVcKV(_0{}, _0{}, k)) < get<1>(params.shape_K); }
            #pragma unroll
            for (int k = 0; k < size(tVpV); ++k) { tVpV(k) = get<1>(tKVcKV(_0{}, _0{}, k)) < get<1>(params.shape_V); }
            // Do we need bound check to make sure the row doesn't go above kBlockN
            static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;
            // static_assert(EvenN);  // It simplifies the loading of K and V
            // Instead of passing in tKVcKV, we pass in t0KVcKV and subtract the offset from the limit
            // (seqlen_k - n_block * kBlockN). This is because the entries of t0KVcKV are known at compile time.
            // int const seqlenk_row_limit = -int(get<0>(tKVcKV(_0{}, _0{}, _0{}))) + (EvenN
            //     ? seqlen_info.seqlen_k - n_block * kBlockN
            //     : std::min(seqlen_info.seqlen_k - n_block * kBlockN, kBlockN));
            // // Need Clear_OOB_MN to be true here since the gemm will sum over the kBlockN dimension
            // flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
            //     gmem_tiled_copy_QKV, tVgV, tVsV, t0KVcKV, tKVpKV, seqlenk_row_limit);
            int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tKVcKV(_0{}, _0{}, _0{}));
#if defined(USE_PPU) && USE_AIU
            if constexpr (BulkCopy<SharedStorage> && !Deterministic) {
                // Four warps per tensor. Each warp covers a 32-row band
                // with eight 8x64 transfers into the existing CVT layout.
                static_assert(NumMmaWarps == 8 && kBlockN == 128 && kHeadDim == 128);
                int const start = n_block * kBlockN;
                int64_t const base_row = int64_t(seqlen_info.offset_k) + start;
                auto *sk = cute::raw_pointer_cast(sK_AIU_COPY_CVT.data());
                auto *sv = cute::raw_pointer_cast(sV_AIU_COPY_CVT.data());
                auto const *gk = mK.data().get() + base_row * get<0>(params.stride_K);
                auto const *gv = mV.data().get() + base_row * get<0>(params.stride_V);
                auto dk = gmem_tiled_copy_K.desc_;
                auto dv = gmem_tiled_copy_V.desc_;
                dk.dim_w = dv.dim_w = kHeadDim;
                dk.dim_h = dv.dim_h = cute::min(kBlockN, seqlen_k - start);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int const piece = (warp_idx & 3) * 8 + j;
                    int const row = (piece >> 1) * 8, col = (piece & 1) * 64;
                    if (warp_idx < 4) {
                        Gmem_copy_struct_KV::copy(sv + piece * 512, gv, dv, col, row);
                    } else {
                        Gmem_copy_struct_KV::copy(sk + piece * 512, gk, dk, col, row);
                    }
                }
            } else if constexpr (Use_CVT_SWZL_LD) {
                // Direct 8x64 tile-granularity AIU copy for V.
                // Hierarchical tiling: 8x64 -> 8x128 (horizontal x2) -> blockN x128 (vertical)
                //                      -> blockN x headdim (horizontal)
                // offset(n,k) = (k/2)*kHalfSize + n*kTile8x128 + (k%2)*kAtomSize
                const Element* block_v_ptr = mV.data().get()
                    + (seqlen_info.offset_k + n_block * kBlockN) * get<0>(params.stride_V);
                static constexpr int kAiuTileH = 8;
                static constexpr int kAiuTileW = 64;                                     // AIU atom width
                static constexpr int kNumKTilesTotal = kHeadDim / kAiuTileW;             // 4 for hdim256, 2 for hdim128
                static constexpr int kNumNTiles = kBlockN / kAiuTileH;                   // 128/8=16
                static constexpr int kTotalTiles = kNumNTiles * kNumKTilesTotal;          // 64 or 32
                static constexpr int kAtomSize = kAiuTileH * kAiuTileW;                  // 8x64 = 512
                static constexpr int kTile8x128 = kAiuTileH * 2 * kAiuTileW;             // 8x128 = 1024
                static constexpr int kHalfSize = kBlockN * 2 * kAiuTileW;                // blockN x 128
                int const rows_left = seqlen_k - n_block * kBlockN;
                auto copy_pieces = [&](auto bounded) {
                    #pragma unroll
                    for (int tile_linear = warp_idx; tile_linear < kTotalTiles; tile_linear += NumMmaWarps) {
                        int const n = tile_linear / kNumKTilesTotal;
                        int const k = tile_linear % kNumKTilesTotal;
                        const Element* tile_gmem = block_v_ptr
                            + n * kAiuTileH * get<0>(params.stride_V)
                            + k * kBlockKGmem;
                        auto tile_smem = sV_AIU_COPY_CVT.data()
                            + (k / 2) * kHalfSize + n * kTile8x128 + (k % 2) * kAtomSize;
                        flash::copy_cvt_piece<decltype(bounded)::value, Gmem_copy_struct_KV>(
                            cute::raw_pointer_cast(tile_smem), tile_gmem, gmem_tiled_copy_V.desc_,
                            rows_left - n * kAiuTileH);
                    }
                };
                if constexpr (AliasPdS) {
                    if (rows_left < kBlockN) { copy_pieces(cute::true_type{}); }
                    else { copy_pieces(cute::false_type{}); }
                } else { copy_pieces(cute::false_type{}); }
            } else {
                flash::copy</*Is_even_MN=*/true>(
                    gmem_tiled_copy_V, tVgV, tVsV, t0KVcKV, tVpV);
            }
#else
            #pragma unroll
            for (int m = 0; m < size<1>(tVsV); ++m) {
                // If kBlockN doesn't evenly divide the tiled copy, only the last `m` needs to be checked
                if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tKVcKV(_0{}, m, _0{})) < kBlockN) {
                    bool const predicate_n = get<0>(t0KVcKV(_0{}, m, _0{})) < seqlenk_row_limit;
                    #pragma unroll
                    for (int k = 0; k < size<2>(tVsV); ++k) {
                        cute::copy(gmem_tiled_copy_V.with(tVpV(k) && predicate_n), tVgV(_, m, k), tVsV(_, m, k));
                    }
                }
            }
#endif
            if constexpr (V_in_regs) { flash::cp_async_fence(); }
            // flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
            //     gmem_tiled_copy_QKV, tKgK, tKsK, t0KVcKV, tKVpKV, seqlenk_row_limit);
#if defined(USE_PPU) && USE_AIU
            if constexpr (BulkCopy<SharedStorage> && !Deterministic) {
                // K and V were issued together.
            } else if constexpr (Use_CVT_SWZL_LD) {
                // Direct 8x64 tile-granularity AIU copy for K.
                // Hierarchical tiling: 8x64 -> 8x128 (horizontal x2) -> blockN x128 (vertical)
                //                      -> blockN x headdim (horizontal)
                // offset(n,k) = (k/2)*kHalfSize + n*kTile8x128 + (k%2)*kAtomSize
                const Element* block_k_ptr = mK.data().get()
                    + (seqlen_info.offset_k + n_block * kBlockN) * get<0>(params.stride_K);
                static constexpr int kAiuTileH = 8;
                static constexpr int kAiuTileW = 64;                                     // AIU atom width
                static constexpr int kNumKTilesTotal = kHeadDim / kAiuTileW;             // 4 for hdim256, 2 for hdim128
                static constexpr int kNumNTiles = kBlockN / kAiuTileH;                   // 128/8=16
                static constexpr int kTotalTiles = kNumNTiles * kNumKTilesTotal;          // 64 or 32
                static constexpr int kAtomSize = kAiuTileH * kAiuTileW;                  // 8x64 = 512
                static constexpr int kTile8x128 = kAiuTileH * 2 * kAiuTileW;             // 8x128 = 1024
                static constexpr int kHalfSize = kBlockN * 2 * kAiuTileW;                // blockN x 128
                int const rows_left = seqlen_k - n_block * kBlockN;
                auto copy_pieces = [&](auto bounded) {
                    #pragma unroll
                    for (int tile_linear = warp_idx; tile_linear < kTotalTiles; tile_linear += NumMmaWarps) {
                        int const n = tile_linear / kNumKTilesTotal;
                        int const k = tile_linear % kNumKTilesTotal;
                        const Element* tile_gmem = block_k_ptr
                            + n * kAiuTileH * get<0>(params.stride_K)
                            + k * kBlockKGmem;
                        auto tile_smem = sK_AIU_COPY_CVT.data()
                            + (k / 2) * kHalfSize + n * kTile8x128 + (k % 2) * kAtomSize;
                        flash::copy_cvt_piece<decltype(bounded)::value, Gmem_copy_struct_KV>(
                            cute::raw_pointer_cast(tile_smem), tile_gmem, gmem_tiled_copy_K.desc_,
                            rows_left - n * kAiuTileH);
                    }
                };
                if constexpr (AliasPdS) {
                    if (rows_left < kBlockN) { copy_pieces(cute::true_type{}); }
                    else { copy_pieces(cute::false_type{}); }
                } else { copy_pieces(cute::false_type{}); }
            } else {
                flash::copy</*Is_even_MN=*/true>(
                    gmem_tiled_copy_K, tKgK, tKsK, t0KVcKV, tKpK);
            }
#else
            #pragma unroll
            for (int m = 0; m < size<1>(tKsK); ++m) {
                if (EvenN || m < size<1>(tKsK) - 1 || get<0>(tKVcKV(_0{}, m, _0{})) < kBlockN) {
                    bool const predicate_n = get<0>(t0KVcKV(_0{}, m, _0{})) < seqlenk_row_limit;
                    #pragma unroll
                    for (int k = 0; k < size<2>(tKsK); ++k) {
                        cute::copy(gmem_tiled_copy_K.with(tKpK(k) && predicate_n), tKgK(_, m, k), tKsK(_, m, k));
                    }
                }
            }
#endif
            flash::cp_async_fence();
        }

        if constexpr (V_in_regs) {
            flash::cp_async_wait<1>();
            __syncthreads();
            Tensor tdPrV_copy_view = smem_thr_copy_KV.retile_D(tdPrV);
            Tensor tdPsV_copy_view = smem_thr_copy_KV.partition_S(make_mix_tensor_like(sV));
            cute::copy(smem_tiled_copy_KV, tdPsV_copy_view, tdPrV_copy_view);
            __syncthreads();  // Sync to avoid loading Q to smem_q, which overlaps with smem_v
        }

        // Do we need bound check to make sure the row doesn't go above kBlockM
        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr bool EvenM = kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0;

#if defined(USE_PPU) && USE_AIU
        // On SM89 the 64x128 CVT layout puts consecutive 8x64 row
        // stripes together. A 16-row load keeps the same 8-row swizzle
        // period and fills one contiguous 2 KiB piece per warp.
        auto load_qdo_piece = [&](auto const& src, auto const& dst, auto desc,
                                  int64_t stride, int block, int stage) {
            if constexpr (BulkCopy<SharedStorage>) {
                static_assert(kBlockM == 64 && kBlockN == 128
                              && kHeadDim == 128 && NumMmaWarps == 8);
                static constexpr bool FixedBase = !Deterministic && !Varlen;
                constexpr int kPieceSize = 16 * 64;
                using Copy = PPU0015_AIU_LOAD<cute::C<kPieceSize * sizeof(Element) * 8>,
                                              Element, false, 16, 64>;
                // Pair adjacent halves on ordered, fixed MHA and local grids.
                // Keep the descending issue order for packed inputs.
                int const piece = Deterministic || (FixedBase && (Is_local || !SharedStorage::GQA)) ? warp_idx
                                : Varlen && !Is_causal ? (warp_idx ^ 7)
                                : ((warp_idx & 3) * 2 + (warp_idx >> 2));
                int const row = (piece >> 1) * 16;
                int const col = (piece & 1) * 64;
                int const start = block * kBlockM;
                auto* smem = cute::raw_pointer_cast(dst.data()) + stage * kBlockM * kHeadDim
                    + piece * kPieceSize;
                auto const* gmem = src.data().get() + seqlen_info.offset_q * stride;
                // A full query tile has no inactive stripes. Reuse the segment
                // base and issue a warp-uniform copy. Bound the tail as before.
                if (Varlen && !Is_causal && !Deterministic && !SharedStorage::GQA
                    && __builtin_expect(start + kBlockM <= seqlen_info.seqlen_q, 1)) {
                    desc.dim_w = kHeadDim;
                    desc.dim_h = seqlen_info.seqlen_q;
                    Copy::copy(smem, gmem, desc, col, start + row);
                } else if (Deterministic || FixedBase ? __builtin_expect(start + row < seqlen_info.seqlen_q, 1)
                                              : start + row < seqlen_info.seqlen_q) {
                    desc.dim_w = kHeadDim;
                    if constexpr (FixedBase) {
                        // Keep the descriptor and base address invariant across Q tiles.
                        desc.dim_h = seqlen_info.seqlen_q;
                        Copy::copy(smem, gmem, desc, col, start + row);
                    } else {
                        desc.dim_h = cute::min(seqlen_info.seqlen_q - start, kBlockM);
                        Copy::copy(smem, gmem + start * stride, desc, col, row);
                    }
                } else {
                    // A partial stripe uses AIU padding. Clear a fully inactive stripe here.
                    auto* p = reinterpret_cast<cute::uint128_t*>(smem);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        p[(thread_idx & 31) + j * 32] = cute::uint128_t{};
                    }
                }
            }
        };
#endif

        auto load_Q_LSE = [&] (int const m_block, int const smem_pipe_write) {
            // if (cute::thread0()) { printf("Inside load_Q_LSE, m_block = %d, smem_pipe_write = %d\n", m_block, smem_pipe_write); }
            Tensor tQsQ_cur = tQsQ(_, _, _, smem_pipe_write);
            Tensor tQgQ_cur = tQgQ(_, _, _, m_block);
            // Instead of passing in tQcQ, we pass in t0QcQ and subtract the offset from the limit
            // (seqlen_q - m_block * kBlockM). This is because the entries of t0QcQ are known at compile time.
            // int const seqlenq_row_limit = -int(get<0>(tQcQ(_0{}, _0{}, _0{}))) + (EvenM
            //     ? seqlen_info.seqlen_q - m_block * kBlockM
            //     : std::min(seqlen_info.seqlen_q - m_block * kBlockM, kBlockM));
            // Need Clear_OOB_MN to be true here since the gemm will sum over the kBlockM dimension
            // flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
            //     gmem_tiled_copy_QKV, tQgQ(_, _, _, m_block), tQsQ_cur, t0QcQ, tQpQ, seqlenq_row_limit);
            int const seqlenq_row_limit = seqlen_info.seqlen_q - m_block * kBlockM - get<0>(tQcQ(_0{}, _0{}, _0{}));
#if defined(USE_PPU) && USE_AIU
            if constexpr (BulkCopy<SharedStorage>) {
                load_qdo_piece(mQ, sQ_AIU_COPY_CVT, gmem_tiled_copy_Q.desc_,
                               get<0>(params.stride_Q), m_block, smem_pipe_write);
            } else if constexpr (Use_CVT_SWZL_LD) {
                // Direct 8x64 tile-granularity AIU copy for Q.
                // Hierarchical tiling: 8x64 -> 16x64 (vertical x2) -> 16x128 (horizontal x2)
                //                      -> blockM x128 (vertical) -> blockM x headdim (horizontal)
                // offset(m,k) = (k/2)*kHalfSize + (m/2)*kTile16x128 + (k%2)*kTile16x64 + (m%2)*kAtomSize
                static_assert(kBlockKGmem == 64, "AIU hierarchical layout assumes 8x64 atom");
                const Element* block_q_ptr = mQ.data().get()
                    + (seqlen_info.offset_q + m_block * kBlockM) * get<0>(params.stride_Q);
                static constexpr int kAiuTileH = 8;
                static constexpr int kAiuTileW = 64;                                     // AIU atom width
                static constexpr int kNumKTilesTotal = kHeadDim / kAiuTileW;             // 4 for hdim256, 2 for hdim128
                static constexpr int kNumMTiles = kBlockM / kAiuTileH;                   // 64/8=8
                static constexpr int kTotalTiles = kNumMTiles * kNumKTilesTotal;          // 32 or 16
                static constexpr int kAtomSize = kAiuTileH * kAiuTileW;                  // 8x64 = 512
                static constexpr int kTile16x64 = 2 * kAtomSize;                         // 16x64 = 1024
                static constexpr int kTile16x128 = 2 * kTile16x64;                       // 16x128 = 2048
                static constexpr int kHalfSize = kBlockM * 2 * kAiuTileW;                // blockM x 128
                static constexpr int kLog2NumKTiles = __builtin_ctz(kNumKTilesTotal);
                static constexpr int kLog2BlockKGmem = __builtin_ctz(kBlockKGmem);
                static constexpr int kLog2AtomSize = __builtin_ctz(kAtomSize);
                static constexpr int kLog2Tile16x64 = __builtin_ctz(kTile16x64);
                static constexpr int kLog2Tile16x128 = __builtin_ctz(kTile16x128);
                // NumMmaWarps is always a multiple of kNumKTilesTotal, so k is loop-invariant
                // and m increments by kMStride (always even) => m&1 is also loop-invariant.
                static constexpr int kMStride = NumMmaWarps >> kLog2NumKTiles;
                static_assert(kMStride % 2 == 0, "kMStride must be even for m&1 loop-invariance");
                static constexpr int kSmemMHalfDelta = (kMStride >> 1) << kLog2Tile16x128;

                auto const gmem_m_stride_Q = kAiuTileH * get<0>(params.stride_Q);

                // Precompute loop-invariant offsets; scope k/m_init to free registers
                auto smem_loop_base = sQ_AIU_COPY_CVT.data() + smem_pipe_write * kBlockM * kHeadDim;
                int smem_m_half_offset;
                const Element* tile_gmem;
                {
                    int const k = warp_idx & (kNumKTilesTotal - 1);
                    int const m_init = warp_idx >> kLog2NumKTiles;
                    smem_loop_base = smem_loop_base + ((k >> 1) * kHalfSize + ((k & 1) << kLog2Tile16x64) + ((m_init & 1) << kLog2AtomSize));
                    smem_m_half_offset = (m_init >> 1) << kLog2Tile16x128;
                    tile_gmem = block_q_ptr
                        + (k << kLog2BlockKGmem)
                        + static_cast<int64_t>(m_init) * gmem_m_stride_Q;
                }

                // Loop body: only 1 smem add + copy + 2 constant increments
                int const rows_left = seqlen_info.seqlen_q - m_block * kBlockM;
                auto copy_pieces = [&](auto bounded) {
                    auto gmem = tile_gmem;
                    int offset = smem_m_half_offset;
                    #pragma unroll
                    for (int tile_linear = warp_idx; tile_linear < kTotalTiles; tile_linear += NumMmaWarps) {
                        auto tile_smem = smem_loop_base + offset;
                        flash::copy_cvt_piece<decltype(bounded)::value, Gmem_copy_struct_Q>(
                            cute::raw_pointer_cast(tile_smem), gmem, gmem_tiled_copy_Q.desc_,
                            rows_left - (tile_linear >> kLog2NumKTiles) * kAiuTileH);
                        gmem += static_cast<int64_t>(kMStride) * gmem_m_stride_Q;
                        offset += kSmemMHalfDelta;
                    }
                };
                if constexpr (AliasPdS) {
                    if (rows_left < kBlockM) { copy_pieces(cute::true_type{}); }
                    else { copy_pieces(cute::false_type{}); }
                } else { copy_pieces(cute::false_type{}); }
            } else {
                flash::copy</*Is_even_MN=*/true>(
                    gmem_tiled_copy_Q, tQgQ_cur, tQsQ_cur, t0QcQ, tQpQ);
            }
#else
            #pragma unroll
            for (int m = 0; m < size<1>(tQsQ); ++m) {
                // If kBlockM doesn't evenly divide the tiled copy, only the last `m` needs to be checked
                if (EvenM || m < size<1>(tQsQ) - 1 || get<0>(tQcQ(_0{}, m, _0{})) < kBlockM) {
                    bool const predicate_m = get<0>(t0QcQ(_0{}, m, _0{})) < seqlenq_row_limit;
                    #pragma unroll
                    for (int k = 0; k < size<2>(tQsQ); ++k) {
                        cute::copy(gmem_tiled_copy_Q.with(tQpQ(k) && predicate_m), tQgQ_cur(_, m, k), tQsQ_cur(_, m, k));
                    }
                }
            }
#endif
            if constexpr (!AliasPdS) {
                Tensor tLSEgLSE_cur = tLSEgLSE(_, _, m_block);
                Tensor tLSEsLSE_cur = tLSEsLSE(_, _, smem_pipe_write);
                #pragma unroll
                for (int m = 0; m < size<1>(tLSEsLSE); ++m) {
                    if (get<0>(tLSEcLSE(_0{}, m)) < kBlockM) {
                        cute::copy(gmem_tiled_copy_lse, tLSEgLSE_cur(_, m), tLSEsLSE_cur(_, m));
                    }
                }
            }
        };

        auto load_dO_dPsum = [&] (int const m_block, int const smem_pipe_write) {
            // if (cute::thread0()) { printf("Inside load_dO_dPsum, m_block = %d, smem_pipe_write = %d\n", m_block, smem_pipe_write); }
            Tensor tdOsdO_cur = tdOsdO(_, _, _, smem_pipe_write);
            Tensor tdOgdO_cur = tdOgdO(_, _, _, m_block);
            // int const seqlenq_row_limit = -int(get<0>(tQcQ(_0{}, _0{}, _0{}))) + (EvenM
            //     ? seqlen_info.seqlen_q - m_block * kBlockM
            //     : std::min(seqlen_info.seqlen_q - m_block * kBlockM, kBlockM));
            // flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/true, /*Clear_OOB_K=*/true>(
            //     gmem_tiled_copy_QKV, tdOgdO(_, _, _, m_block), tdOsdO_cur, t0QcQ, tQpQ, seqlenq_row_limit);
            int const seqlenq_row_limit = seqlen_info.seqlen_q - m_block * kBlockM - get<0>(tQcQ(_0{}, _0{}, _0{}));
#if defined(USE_PPU) && USE_AIU
            if constexpr (BulkCopy<SharedStorage>) {
                load_qdo_piece(mdO, sdO_AIU_COPY_CVT, gmem_tiled_copy_dO.desc_,
                               get<0>(params.stride_dO), m_block, smem_pipe_write);
            } else if constexpr (Use_CVT_SWZL_LD) {
                // Direct 8x64 tile-granularity AIU copy for dO.
                // Hierarchical tiling: 8x64 -> 16x64 (vertical x2) -> 16x128 (horizontal x2)
                //                      -> blockM x128 (vertical) -> blockM x headdim (horizontal)
                // offset(m,k) = (k/2)*kHalfSize + (m/2)*kTile16x128 + (k%2)*kTile16x64 + (m%2)*kAtomSize
                const Element* block_do_ptr = mdO.data().get()
                    + (seqlen_info.offset_q + m_block * kBlockM) * get<0>(params.stride_dO);
                static constexpr int kAiuTileH = 8;
                static constexpr int kAiuTileW = 64;                                     // AIU atom width
                static constexpr int kNumKTilesTotal = kHeadDim / kAiuTileW;             // 4 for hdim256, 2 for hdim128
                static constexpr int kNumMTiles = kBlockM / kAiuTileH;                   // 64/8=8
                static constexpr int kTotalTiles = kNumMTiles * kNumKTilesTotal;          // 32 or 16
                static constexpr int kAtomSize = kAiuTileH * kAiuTileW;                  // 8x64 = 512
                static constexpr int kTile16x64 = 2 * kAtomSize;                         // 16x64 = 1024
                static constexpr int kTile16x128 = 2 * kTile16x64;                       // 16x128 = 2048
                static constexpr int kHalfSize = kBlockM * 2 * kAiuTileW;                // blockM x 128
                static constexpr int kLog2NumKTiles = __builtin_ctz(kNumKTilesTotal);
                static constexpr int kLog2BlockKGmem = __builtin_ctz(kBlockKGmem);
                static constexpr int kLog2AtomSize = __builtin_ctz(kAtomSize);
                static constexpr int kLog2Tile16x64 = __builtin_ctz(kTile16x64);
                static constexpr int kLog2Tile16x128 = __builtin_ctz(kTile16x128);
                // NumMmaWarps is always a multiple of kNumKTilesTotal, so k is loop-invariant
                // and m increments by kMStride (always even) => m&1 is also loop-invariant.
                static constexpr int kMStride = NumMmaWarps >> kLog2NumKTiles;
                static_assert(kMStride % 2 == 0, "kMStride must be even for m&1 loop-invariance");
                static constexpr int kSmemMHalfDelta = (kMStride >> 1) << kLog2Tile16x128;

                auto const gmem_m_stride_dO = kAiuTileH * get<0>(params.stride_dO);

                // Precompute loop-invariant offsets; scope k/m_init to free registers
                auto smem_loop_base = sdO_AIU_COPY_CVT.data() + smem_pipe_write * kBlockM * kHeadDim;
                int smem_m_half_offset;
                const Element* tile_gmem;
                {
                    int const k = warp_idx & (kNumKTilesTotal - 1);
                    int const m_init = warp_idx >> kLog2NumKTiles;
                    smem_loop_base = smem_loop_base + ((k >> 1) * kHalfSize + ((k & 1) << kLog2Tile16x64) + ((m_init & 1) << kLog2AtomSize));
                    smem_m_half_offset = (m_init >> 1) << kLog2Tile16x128;
                    tile_gmem = block_do_ptr
                        + (k << kLog2BlockKGmem)
                        + static_cast<int64_t>(m_init) * gmem_m_stride_dO;
                }

                // Loop body: only 1 smem add + copy + 2 constant increments
                int const rows_left = seqlen_info.seqlen_q - m_block * kBlockM;
                auto copy_pieces = [&](auto bounded) {
                    auto gmem = tile_gmem;
                    int offset = smem_m_half_offset;
                    #pragma unroll
                    for (int tile_linear = warp_idx; tile_linear < kTotalTiles; tile_linear += NumMmaWarps) {
                        auto tile_smem = smem_loop_base + offset;
                        flash::copy_cvt_piece<decltype(bounded)::value, Gmem_copy_struct_Q>(
                            cute::raw_pointer_cast(tile_smem), gmem, gmem_tiled_copy_dO.desc_,
                            rows_left - (tile_linear >> kLog2NumKTiles) * kAiuTileH);
                        gmem += static_cast<int64_t>(kMStride) * gmem_m_stride_dO;
                        offset += kSmemMHalfDelta;
                    }
                };
                if constexpr (AliasPdS) {
                    if (rows_left < kBlockM) { copy_pieces(cute::true_type{}); }
                    else { copy_pieces(cute::false_type{}); }
                } else { copy_pieces(cute::false_type{}); }
            } else {
                flash::copy</*Is_even_MN=*/true>(
                    gmem_tiled_copy_dO, tdOgdO_cur, tdOsdO_cur, t0QcQ, tQpQ);
            }
#else
            #pragma unroll
            for (int m = 0; m < size<1>(tdOsdO); ++m) {
                // If kBlockM doesn't evenly divide the tiled copy, only the last `m` needs to be checked
                if (EvenM || m < size<1>(tdOsdO) - 1 || get<0>(tQcQ(_0{}, m, _0{})) < kBlockM) {
                    bool const predicate_m = get<0>(t0QcQ(_0{}, m, _0{})) < seqlenq_row_limit;
                    #pragma unroll
                    for (int k = 0; k < size<2>(tdOsdO); ++k) {
                        cute::copy(gmem_tiled_copy_dO.with(tdOpdO(k) && predicate_m), tdOgdO_cur(_, m, k), tdOsdO_cur(_, m, k));
                    }
                }
            }
#endif
            if constexpr (!AliasPdS) {
                Tensor tLSEgdPsum_cur = tLSEgdPsum(_, _, m_block);
                Tensor tLSEsdPsum_cur = tLSEsdPsum(_, _, smem_pipe_write);
                #pragma unroll
                for (int m = 0; m < size<1>(tLSEsdPsum); ++m) {
                    if (get<0>(tLSEcLSE(_0{}, m)) < kBlockM) {
                        cute::copy(gmem_tiled_copy_lse, tLSEgdPsum_cur(_, m), tLSEsdPsum_cur(_, m));
                    }
                }
            }
        };

        int m_block = m_block_min;

        // Note, using the for_each() function here to ensure `stage` is of type Int<x>.
        for_each(make_int_sequence<kStages>{}, [&] (auto stage) {
            static constexpr bool Is_first_stage = CUTE_STATIC_V(stage) == 0;
            static constexpr bool Is_last_stage = CUTE_STATIC_V(stage) == kStages - 1;
            if constexpr (!Is_last_stage || kStages == 1) {
                if (Is_first_stage || m_block + stage < m_block_max) {
                    load_Q_LSE(m_block + stage, stage);
                }
            }
            // We want the fence outside the if statement to have a fixed number of cp.async commits.
            // so that we can wait with the correct number of outstanding commits.
            cute::cp_async_fence();
            if constexpr (stage < kStages_dO && !Load_dO_in_S) {
                if (Is_first_stage || m_block + stage < m_block_max) {
                    load_dO_dPsum(m_block + stage, stage);
                }
                cute::cp_async_fence();
            }
        });

        int smem_pipe_read = 0, smem_pipe_read_do = 0, smem_pipe_write = kStages - 1, smem_pipe_write_do = 0;

        auto load_Q_next = [&] {
            // if (cute::thread0()) { printf("m_block = %d, m_block_max = %d, smem_pipe_write = %d\n", m_block, m_block_max, smem_pipe_write); }
            if (m_block + (kStages > 1 ? kStages - 1 : 1) < m_block_max) {
                load_Q_LSE(m_block + (kStages > 1 ? kStages - 1 : 1), kStages > 1 ? smem_pipe_write : 0);
            }
            if constexpr (!CombineQdOCopy) { cute::cp_async_fence(); }
        };

        auto load_dO_next = [&] {
            if constexpr (MoveQToDQ) {
                if (m_block + (kStages > 1 ? kStages - 1 : 1) < m_block_max) {
                    load_Q_LSE(m_block + (kStages > 1 ? kStages - 1 : 1), kStages > 1 ? smem_pipe_write : 0);
                }
            }
            // int smem_pipe_write_do_cur = Q_dO_same_stages ? smem_pipe_write : smem_pipe_write_do;
            if (m_block + kStages_dO < m_block_max) {
                load_dO_dPsum(m_block + kStages_dO, kStages_dO > 1 ? smem_pipe_write_do : 0);
            }
            if constexpr (!CombineQdOCopy) { cute::cp_async_fence(); }
        };

        // With Load_dO_in_S, each iteration loads the dO its own dP gemm consumes (block m_block)
        // into the single sdO buffer from the S-gemm hook. No guard: m_block is always < m_block_max.
        auto load_dO_cur = [&] {
            load_dO_dPsum(m_block, 0);
            cute::cp_async_fence();
        };

        clear(tdKrdK);
        clear(tdVrdV);
        if constexpr (Segments) {
            if (cut < 0) {
                static_assert(kBlockN == 128 && kHeadDim == 128 && NumMmaThreads == 256);
                #pragma unroll
                for (int j = 0; j < size(tdKrdK); ++j) {
                    tdKrdK(j) = carry[j * NumMmaThreads + thread_idx];
                    tdVrdV(j) = carry[kBlockN * kHeadDim + j * NumMmaThreads + thread_idx];
                }
            }
        }

        auto tSrK_kv = cute::conditional_return<KV_in_regs>(mma_partition_fragment_AB</*A=*/SdP_swapAB>(thr_mma_SdP, sK), nullptr);
        if constexpr (KV_in_regs) {
            flash::cp_async_wait<0>();
            __syncthreads();
            Tensor tSrK_copy_view = smem_thr_copy_KV.retile_D(tSrK_kv);
            Tensor tdPrV_copy_view = smem_thr_copy_KV.retile_D(tdPrV);
            cute::copy(smem_tiled_copy_KV, tSsK, tSrK_copy_view);
            cute::copy(smem_tiled_copy_KV, tdPsV, tdPrV_copy_view);
        }

        // With MdQ=2 the CVT column permutation stays within each thread.
        auto dq_accum_index = [](int i) {
            if constexpr (AliasPdS && Use_CVT_SWZL_LD) { return (i & ~0x14) | ((i & 0x4) << 2) | ((i & 0x10) >> 2); }
            else { return i; }
        };

        // The 64x128 loop reads padded row statistics directly from global
        // memory. Fetch the next tile during dK, after consuming this tile.
        Tensor nextLSE = make_fragment_like(tSsLSE(_, _0{}));
        Tensor nextdPsum = make_fragment_like(tSsdPsum(_, _0{}));
        if constexpr (PrefetchStats) {
            cute::copy(tSsLSE(_, m_block_min), nextLSE);
            cute::copy(tSsdPsum(_, m_block_min), nextdPsum);
        }

        // Each flag orders one group of consecutive Q tiles across K tiles.
        // Causal columns can start inside a group, so use one flag per tile.
        int lock_length = 1;
        if constexpr (TightDetLock && !Is_causal && !SeparateDQ) {
            // With few independent heads, one group can hold up most of
            // the resident K tiles. Shorten their wait on narrow grids.
            int64_t const head_tiles = int64_t(m_block_max) * dq_num_head;
            bool const short_groups = dq_num_head <= 2 || (dq_num_head <= 8
                && int64_t(seqlen_k) * dq_num_head <= 160 * kBlockN);
            lock_length = m_block_max >= 128 && !short_groups ? 6
                        : head_tiles >= 256 ? 2 : 1;
        }
        bool const has_successor = (n_block + 1) * int64_t(kBlockN) < seqlen_k;
        auto publish_dq = [&](int first_m) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
            if (thread_idx == 0) {
                int* flag = dq_lock_ptr + first_m * dq_m_stride;
                int const next = n_block + 1;
                asm volatile ("ppu.st.release.gpu.b32 [%0], %1;\n"
                              :: "l"(flag), "r"(next) : "memory");
            }
#else
            if (thread_idx < cutlass::NumThreadsPerWarp) {
                DqBarrier::arrive_inc(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                                      first_m * dq_m_stride);
            }
#endif
        };

        // Carry the next boundary so non-power-of-two groups need no divide.
        int next_group = m_block_min;
        auto bwd_step = [&](int m_block, auto mask_fn) {
            Tensor tSrS = partition_fragment_C(tiled_mma_SdP, select<!SdP_swapAB ? 0 : 1, !SdP_swapAB ? 1 : 0>(TileShape_MNK{}));
            clear(tSrS);
            // Single-buffered head dims (hdim256) drain everything here: dO is loaded from the
            // S-gemm hook (Load_dO_in_S), not prefetched at the tail, so it is never outstanding at
            // the loop top. Multi-stage head dims keep one Q group in flight, hence wait<1>.
            Tensor tLSErLSE = cute::conditional_return<!ShuffleLSE>(make_fragment_like(tSsLSE(_, _0{})), make_tensor<ElementAccum>(Int<kStatsPerThread>{}));
            Tensor tLSErdPsum = cute::conditional_return<!ShuffledPsum>(make_fragment_like(tSsdPsum(_, _0{})), make_tensor<ElementAccum>(Int<kStatsPerThread>{}));
            if constexpr (PrefetchStats) {
                cute::copy(nextLSE, tLSErLSE);
                cute::copy(nextdPsum, tLSErdPsum);
            } else if constexpr (OverlapExpInDP) {
                cute::copy(tSsLSE(_, m_block), tLSErLSE);
                if constexpr (!OverlapDSInDV) { cute::copy(tSsdPsum(_, m_block), tLSErdPsum); }
            }
            flash::cp_async_wait<(kStages > 1 && !CombineQdOCopy && !AliasPdS) ? 1 : 0>();
            if constexpr (TightDetLock && !SeparateDQ) {
                if (m_block == next_group) { next_group += lock_length; }
            }
            int const first_m = next_group - lock_length;
            bool release_prev = false;
            if constexpr (TightDetLock && !SeparateDQ) {
                release_prev = has_successor && m_block > m_block_min && m_block == first_m;
            }
#if defined(USE_PPU) && USE_AIU
            if constexpr (AliasPdS && Use_CVT_SWZL_LD) {
                // A cross-CTA publication must include all warps' global
                // atomics. Other entries only guard the shared-memory tiles.
                if (release_prev) { __syncthreads(); }
                else { __ppu_barrier_sync(0, NumMmaThreads, 1); }
            }
            else
#endif
            { __syncthreads(); }
            if constexpr (TightDetLock && !SeparateDQ) {
                // The entry barrier covers all warps' atomics in the preceding group.
                if (release_prev) { publish_dq(first_m - lock_length); }
            }
            Tensor tSrQ = mma_partition_fragment_AB</*A=*/!SdP_swapAB>(thr_mma_SdP, sQ(_, _, _0{}));
            Tensor tSrK = cute::conditional_return<KV_in_regs>(tSrK_kv, mma_partition_fragment_AB</*A=*/SdP_swapAB>(thr_mma_SdP, sK));
            // if (cute::thread0()) { print(tiled_mma_SdP); print(tSrS); printf("\n"); print(tSrQ); printf("\n"); print(tSrK); printf("\n"); print(tSsQ); printf("\n"); print(tSsK); printf("\n"); }
            /** recompute s=Q*K^T */
            flash::gemm_sm80<false /*A_in_regs*/, KV_in_regs /*B_in_regs*/, SdP_swapAB
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                , 1 /*PrefetchB*/
#endif
#ifdef USE_PPU
                , PrefetchMma<SharedStorage>
#endif
            >(
                tSrS, tSrQ, tSrK, tSsQ(_, _, _, kStages > 1 ? smem_pipe_read : 0), tSsK,
                tiled_mma_SdP, smem_tiled_copy_QdO, smem_tiled_copy_KV, smem_thr_copy_QdO, smem_thr_copy_KV, cute::conditional_return<Load_dO_in_S>(load_dO_cur, nullptr) /*hook*/);
            if constexpr (!OverlapExpInDP && !ShuffleLSE) {
                cute::copy(tSsLSE(_, AliasPdS ? m_block : (kStages > 1 ? smem_pipe_read : 0)), tLSErLSE);
            } else if constexpr (ShuffleLSE) {
                #pragma unroll
                for (int i = 0; i < kStatsPerThread; ++i) {
                    // It's ok to read OOB, since we made sure sLSE is large enough and we won't use the OOB values
                    tLSErLSE(i) = tSsLSE((thread_idx % 32) / 4 + i * 8, kStages > 1 ? smem_pipe_read : 0);
                }
            }
            if constexpr (Has_softcap) { flash::apply_softcap(tSrS, params.softcap_val); }

            // Reshape tSrS from (4, MMA_N, MMA_M) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
            Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol</*Transposed=*/SdP_swapAB>(tSrS.layout()));
            // dtanh needs to happen before masking, otherwise we get 1 - (-inf)^2 = NaN in the dtanh
            // if (cute::thread0()) { print_tensor(scores); }
            auto dtanh = [&] { if constexpr (Has_softcap) return flash::calculate_dtanh(scores); else return nullptr; }();
            mask_fn(tSrS, m_block);

            /** recompute P = softmax(S)*/
            auto exp_scores = [&](int step, int steps) {
                constexpr int values = decltype(size(scores))::value;
                constexpr int columns = decltype(size<1>(scores))::value;
                #pragma unroll
                for (int i = 0; i < values; ++i) {
                    if (i * steps / values == step) {
                        int const mi = i / columns, ni = i % columns;
                        scores(mi, ni) = exp2f(scores(mi, ni) * params.softmax_scale_log2 - tLSErLSE(mi));
                    }
                }
            };
            if constexpr (!OverlapExpInDP) {
                #pragma unroll
                for (int mi = 0; mi < size<0>(scores); ++mi) {
                    float const lse_scaled = [&] {
                        if constexpr (!ShuffleLSE) return tLSErLSE(mi);
                        else return __shfl_sync(0xffffffff, tLSErLSE(mi / 8), (mi % 8) * 4 + (thread_idx % 4));
                    }();
                    #pragma unroll
                    for (int ni = 0; ni < size<1>(scores); ++ni) {
                        scores(mi, ni) = exp2f(scores(mi, ni) * params.softmax_scale_log2 - lse_scaled);
                    }
                }
            }

            /** dP = dO*V^T  */
            Tensor tdPrdP = partition_fragment_C(tiled_mma_SdP, select<!SdP_swapAB ? 0 : 1, !SdP_swapAB ? 1 : 0>(TileShape_MNK{}));
            clear(tdPrdP);
            if constexpr (OverlapDSInDV) {
                cute::copy(tSsdPsum(_, m_block), tLSErdPsum);
            }
            int smem_pipe_read_do_cur = Q_dO_same_stages ? smem_pipe_read : smem_pipe_read_do;
            if constexpr (!CombineQdOCopy && !AliasPdS) {
                flash::cp_async_wait<(kStages_dO > 1) ? 1 : 0>();
                __syncthreads();
            }
            auto rP = cute::conditional_return<!OverlapDSInDV>(make_tensor_like<Element>(tSrS), nullptr);
            auto hook = [&] {
                if constexpr (OverlapExpInDP && Use_CVT_SWZL_LD) {
                    return [&](int step, int steps) {
                        if (step == 0) { load_Q_next(); }
                        Tensor p = r2s_thr_copy_PdS.retile_S(rP);
                        constexpr int rows = decltype(size<1>(p))::value;
                        constexpr int pieces = rows * decltype(size<2>(p))::value;
                        int const exp_steps = steps - pieces - 1;
                        if (step < exp_steps) { exp_scores(step, exp_steps); }
                        else if (step == exp_steps) { flash::convert_type_out(tSrS, rP); }
                        else {
                            int const piece = step - exp_steps - 1;
                            cute::copy(r2s_tiled_copy_PdS, p(_, piece % rows, piece / rows),
                                                           tPsP(_, piece % rows, piece / rows));
                        }
                    };
                } else if constexpr (OverlapExpInDP) {
                    return [&](int step, int steps) {
                        if constexpr (!MoveQToDQ) {
                            if (step == 0) { load_Q_next(); }
                        }
                        constexpr int n_m = decltype(size<1>(tSrS))::value;
                        constexpr int n_n = decltype(size<2>(tSrS))::value;
                        constexpr int pieces = n_m * n_n;
                        int const exp_steps = steps - pieces;
                        if (step < exp_steps) {
                            exp_scores(step, exp_steps);
                        } else {
                            int const piece = step - exp_steps;
                            int const pm = piece % n_m;
                            int const pn = piece / n_m;
                            Tensor rP_tile = make_tensor<Element>(make_shape(shape<0>(tSrS), _1{}, _1{}));
                            Tensor rP_slice = rP_tile(_, _0{}, _0{});
                            flash::convert_type_out(tSrS(_, pm, pn), rP_slice);
                            Tensor tPaP_tile = r2s_thr_copy_PdS.retile_S(rP_tile);
                            cute::copy(r2s_tiled_copy_PdS, tPaP_tile(_, _0{}, _0{}), tPsP(_, pm, pn));
                        }
                    };
                } else { return cute::conditional_return<(kStages > 1)>(load_Q_next, nullptr); }
            }();
            Tensor tdPrdO = mma_partition_fragment_AB</*A=*/!SdP_swapAB>(thr_mma_SdP, sdO(_, _, _0{}));
            Tensor tdPrV_cur = cute::conditional_return<V_in_regs || KV_in_regs>(tdPrV, mma_partition_fragment_AB</*A=*/SdP_swapAB>(thr_mma_SdP, sV));
            flash::gemm_sm80<false /*A_in_regs*/, V_in_regs || KV_in_regs, SdP_swapAB
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                , 1 /*PrefetchB*/
#endif
#ifdef USE_PPU
                , false /*PrefetchSerpentine*/, BulkCopy<SharedStorage> && !Deterministic /*Serpentine*/
#endif
            >(
                tdPrdP, tdPrdO, tdPrV_cur, tdPsdO(_, _, _, kStages_dO > 1 ? smem_pipe_read_do_cur : 0), tdPsV,
                tiled_mma_SdP, smem_tiled_copy_QdO, smem_tiled_copy_KV, smem_thr_copy_QdO, smem_thr_copy_KV, hook);
            /** D=rowsum(dO) step1: reduce row data inside a warp range*/
            if constexpr (!OverlapExpInDP && !ShuffledPsum) {
                cute::copy(tSsdPsum(_, AliasPdS ? m_block : (kStages_dO > 1 ? smem_pipe_read_do_cur : 0)), tLSErdPsum);
            } else if constexpr (ShuffledPsum) {
                #pragma unroll
                for (int i = 0; i < kStatsPerThread; ++i) {
                    tLSErdPsum(i) = tSsdPsum((thread_idx % 32) / 4 + i * 8, kStages_dO > 1 ? smem_pipe_read_do_cur : 0);
                }
            }

            // Reshape tdPrdP from (4, MMA_N, MMA_M) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
             /** D=rowsum(dO) step2: __shfl_sync warp dreduce*/
            Tensor dS = make_tensor(tdPrdP.data(), scores.layout());
            if constexpr (!OverlapDSInDV) {
                #pragma unroll
                for (int mi = 0; mi < size<0>(dS); ++mi) {
                    float const dP_sum_cur = [&] {
                        if constexpr (!ShuffledPsum) return tLSErdPsum(mi);
                        else return __shfl_sync(0xffffffff, tLSErdPsum(mi / 8), (mi % 8) * 4 + (thread_idx % 4));
                    }();
                    #pragma unroll
                    for (int ni = 0; ni < size<1>(dS); ++ni) {
                        dS(mi, ni) = scores(mi, ni) * (dS(mi, ni) - dP_sum_cur);
                        if constexpr (Has_softcap) { dS(mi, ni) *= dtanh(mi, ni); }
                    }
                }
            }

            // Convert scores from fp32 to fp16/bf16
            if constexpr (!OverlapExpInDP) {
                flash::convert_type_out(tSrS, rP);
                if constexpr (!Mma_dKV_is_RS) {
                    Tensor tPaP = r2s_thr_copy_PdS.retile_S(rP);  // ((Atom,AtomNum), MMA_N, MMA_N)
                    cute::copy(r2s_tiled_copy_PdS, tPaP, tPsP);
                }
            }
            Tensor rdS = make_tensor_like<Element>(tdPrdP);
            if constexpr (!OverlapDSInDV) {
                flash::convert_type_out(tdPrdP, rdS);
            }
#if defined(USE_PPU) && USE_AIU
            if constexpr (AliasPdS && Use_CVT_SWZL_LD) { __ppu_barrier_sync(0, NumMmaThreads, 1); }
            else
#endif
            if constexpr (!Mma_dKV_is_RS && !Stagger_dQ_dV) { __syncthreads(); }  // Make sure P is written
            Tensor tdSadS = r2s_thr_copy_PdS.retile_S(rdS);   // ((Atom,AtomNum), MMA_N, MMA_N)
            if constexpr (!AliasPdS) { cute::copy(r2s_tiled_copy_PdS, tdSadS, tdSsdS); }
            // sP and sdS live in separate smem arrays, so one barrier can cover both. We need it here
            // rather than after the dV gemm because dK now runs first and reads sdS.
            if constexpr (Stagger_dQ_dV) { __syncthreads(); }

            /** dV = P^T*dO */
            auto do_mma_dV = [&] (auto hook) {
                Tensor tdVrdO = mma_partition_fragment_AB</*A=*/dKV_swapAB>(thr_mma_dKV, sdOt(_, _, _0{}));
                Tensor tdVsdO_cur = tdVsdOt(_, _, _, kStages_dO > 1 ? smem_pipe_read_do_cur : 0);
                if constexpr (Mma_dKV_is_RS) {
#ifdef USE_PPU
                    Tensor tdVrP_acc = [&]() -> auto {
                        if constexpr (ArchTag::kMinComputeCapability >= 89) {
                            return make_tensor_like<Element>(tSrS);
                        } else {
                            return flash::convert_acc<Element>(tSrS);
                        }
                    }();
                    Tensor tdVrP = [&]() -> auto {
                        if constexpr (ArchTag::kMinComputeCapability >= 89) {
                            return make_tensor(rP.data(), convert_layout_acc_Aregs<TiledMmadKV>(tSrS.layout()));
                        } else {
                            return make_tensor(tdVrP_acc.data(), make_layout(get<0>(tSrQ.layout()), get<1>(tSrS.layout()), get<2>(tSrS.layout())));
                        }
                    }();
#else
                    Tensor tdVrP = make_tensor(rP.data(), convert_layout_acc_Aregs<TiledMmadKV>(tSrS.layout()));
#endif
                    flash::gemm_rs_sm80(tdVrdV, tdVrP, tdVrdO, tdVsdO_cur, tiled_mma_dKV, smem_tiled_copy_QdOt, smem_thr_copy_QdOt);
                } else {
                    Tensor tdVrP = mma_partition_fragment_AB</*A=*/!dKV_swapAB>(thr_mma_dKV, sPt);
                    flash::gemm_sm80<false /*A_in_regs*/, false /*B_in_regs*/, /*SwapAB=*/dKV_swapAB>(
                        tdVrdV, tdVrP, tdVrdO, tdVsPt, tdVsdO_cur,
                        tiled_mma_dKV, smem_tiled_copy_PdSt, smem_tiled_copy_QdOt, smem_thr_copy_PdSt, smem_thr_copy_QdOt, hook);
                }
                // if (cute::thread0()) { print_tensor(tdVrdV); }
            };
            /** dQ = dS*K */
            auto do_mma_dQ = [&] (auto hook) {
                if constexpr (Deterministic && !Sm80TightDetLock && !TightDetLock && !(Stagger_dQ_dV && !Is_local && std::is_same_v<Element, cutlass::bfloat16_t>)) {
                    // DqBarrier uses SyncwarpSync: only the lane-0 of each warp spins and the
                    // wait is then propagated inside that warp, so the per-warp lane index has
                    // to be passed. Passing the CTA-wide thread_idx lets warps 1..N run ahead
                    // and race on the dQ atomicAdd.
                    DqBarrier::wait_eq(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                                       m_block * dq_m_stride, n_block);
                }
                Tensor tdQrdQ = partition_fragment_C(tiled_mma_dQ, select<!dQ_swapAB ? 0 : 2, !dQ_swapAB ? 2 : 0>(TileShape_MNK{}));
                clear(tdQrdQ);
                Tensor tdQrdS = mma_partition_fragment_AB</*A=*/!dQ_swapAB>(thr_mma_dQ, sdS);
                Tensor tdQrK = mma_partition_fragment_AB</*A=*/dQ_swapAB>(thr_mma_dQ, sKt);
                flash::gemm_sm80<false /*A_in_regs*/, false /*B_in_regs*/, /*SwapAB=*/dQ_swapAB
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    , 1 /*PrefetchB*/
#endif
#ifdef USE_PPU
                    , PrefetchMma<SharedStorage>
#endif
                >(
                    tdQrdQ, tdQrdS, tdQrK, tdQsdS, tdQsKt, tiled_mma_dQ,
                    // smem_tiled_copy_dS, smem_tiled_copy_Kt, smem_thr_copy_dS, smem_thr_copy_Kt, load_dO_next);
                    smem_tiled_copy_dS, smem_tiled_copy_Kt, smem_thr_copy_dS, smem_thr_copy_Kt, hook);
                // if (cute::thread0()) { print_tensor(tdQrdQ); }
                // We can reuse r2s_thr_copy_dQaccum for this partitioning
                Tensor tdQrdQ_atomic = r2s_thr_copy_dQaccum.retile_S(tdQrdQ);
                static_assert(CUTE_STATIC_V(size(tdQrdQ_atomic)) == CUTE_STATIC_V(size(tdQgdQaccum(_, _, 0))));
                if constexpr (InterleaveDQAtomics) {
                    return tdQrdQ;  // the caller issues the atomics from the dK gemm
                } else if constexpr (Use_CVT_SWZL_LD && !AliasPdS) {
                    // SHUFFLING_GAIT causes bit3<->bit6 headdim swap in K's SMEM load.
                    // MMA acc[0..3] (first half after retile_S) belongs to one 48x8 tile,
                    // acc[4..7] (second half) belongs to the partner warp's 48x8 tile.
                    // Use two thread_slices to write each half to its correct destination.
                    // Partner warp: XOR with 4 (warp 0<->4, 1<->5, 2<->6, 3<->7)
                    constexpr int partner_warp_mask = kHeadDim == 256 ? 256 : 128;
                    int partner_tid = thread_idx ^ partner_warp_mask;  // same lane, partner warp = warp^4

                    auto r2s_thr_copy_partner = r2s_tiled_copy_dQaccum.get_thread_slice(partner_tid);
                    Tensor tdQgdQaccum_partner = r2s_thr_copy_partner.partition_D(gdQaccum);

                    Tensor tdQgdQaccum_atomic_own = tdQgdQaccum(_, _, m_block);
                    Tensor tdQgdQaccum_atomic_partner = tdQgdQaccum_partner(_, _, m_block);

                    constexpr int kTotal = CUTE_STATIC_V(size(decltype(tdQrdQ_atomic){}));

                    if ((thread_idx & partner_warp_mask) == 0) {
                        // Low N-warps (n<4): acc[0..3] (i%8<4) -> own, acc[4..7] (i%8>=4) -> partner
                        #pragma unroll
                        for (int i = 0; i < kTotal; ++i) {
                            if ((i % 8) < 4) {
                                atomicAdd(&tdQgdQaccum_atomic_own(i), tdQrdQ_atomic(i));
                            } else {
                                atomicAdd(&tdQgdQaccum_atomic_partner(i - 4), tdQrdQ_atomic(i));
                            }
                        }
                    } else {
                        // High N-warps (n>=4): acc[0..3] (i%8<4) -> partner, acc[4..7] (i%8>=4) -> own
                        #pragma unroll
                        for (int i = 0; i < kTotal; ++i) {
                            if ((i % 8) < 4) {
                                atomicAdd(&tdQgdQaccum_atomic_partner(i + 4), tdQrdQ_atomic(i));
                            } else {
                                atomicAdd(&tdQgdQaccum_atomic_own(i), tdQrdQ_atomic(i));
                            }
                        }
                    }
                } else {
                    if constexpr (Sm80TightDetLock) {
                        DqBarrier::wait_eq(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                                           m_block * dq_m_stride, n_block);
                    }
                    Tensor tdQgdQaccum_atomic = tdQgdQaccum(_, _, m_block);
                    #pragma unroll
                    for (int i = 0; i < size(tdQrdQ_atomic); ++i) {
                        atomicAdd(&tdQgdQaccum_atomic(dq_accum_index(i)), tdQrdQ_atomic(i));
                    }
                    if constexpr (Sm80TightDetLock) {
                        __syncthreads();
                        if (thread_idx < cutlass::NumThreadsPerWarp) {
                            DqBarrier::arrive_inc(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                                                  m_block * dq_m_stride);
                        }
                    }
                }
            };
            /** dK = dS^T * Q */
            auto do_mma_dK = [&] (auto hook) {
                Tensor tdKrQ = mma_partition_fragment_AB</*A=*/dKV_swapAB>(thr_mma_dKV, sQt(_, _, _0{}));
                Tensor tdKsQ_cur = tdKsQt(_, _, _, kStages > 1 ? smem_pipe_read : 0);
                if constexpr (Mma_dKV_is_RS) {
#ifdef USE_PPU
                    Tensor tdKrdS_acc = [&]() -> auto {
                        if constexpr (ArchTag::kMinComputeCapability >= 89) {
                            return make_tensor_like<Element>(tdPrdP);
                        } else {
                            return flash::convert_acc<Element>(tdPrdP);
                        }
                    }();
                    Tensor tdKrdS = [&]() -> auto {
                        if constexpr (ArchTag::kMinComputeCapability >= 89) {
                            return make_tensor(rdS.data(), convert_layout_acc_Aregs<TiledMmadKV>(tdPrdP.layout()));
                        } else {
                            return make_tensor(tdKrdS_acc.data(), make_layout(get<0>(tdPrdO.layout()), get<1>(tdPrdP.layout()), get<2>(tdPrdP.layout())));
                        }
                    }();
#else
                    Tensor tdKrdS = make_tensor(rdS.data(), convert_layout_acc_Aregs<TiledMmadKV>(tdPrdP.layout()));
#endif
                    flash::gemm_rs_sm80(tdKrdK, tdKrdS, tdKrQ, tdKsQ_cur, tiled_mma_dKV, smem_tiled_copy_QdOt, smem_thr_copy_QdOt);
                } else {
                    Tensor tdKrdS = mma_partition_fragment_AB</*A=*/!dKV_swapAB>(thr_mma_dKV, sdSt);
                    flash::gemm_sm80<false /*A_in_regs*/, false /*B_in_regs*/, /*SwapAB=*/dKV_swapAB>(
                        tdKrdK, tdKrdS, tdKrQ, tdKsdSt, tdKsQ_cur,
                        tiled_mma_dKV, smem_tiled_copy_PdSt, smem_tiled_copy_QdOt, smem_thr_copy_PdSt, smem_thr_copy_QdOt, hook);
                }
            };
            if constexpr (Stagger_dQ_dV) {
                // dK first: it is the last reader of sQ, so once every warp is past it the Q load for
                // the next iteration can be issued from inside the staggered region's first gemm.
                do_mma_dK(nullptr);
                __syncthreads();
                if constexpr (Deterministic && !Is_local && std::is_same_v<Element, cutlass::bfloat16_t>) {
                    // One acquiring poller per CTA. The full-CTA barrier is outside
                    // the staggered region, so both halves have matching barriers.
                    // dQ still commits in exactly the original n_block order.
                    if constexpr (UseCursor) {
                        if (thread_idx == 0 && n_block > 0) {
                            int const needed = m_block + 1;
                            if (covered_until < needed) {
                                int const* pred = params.dq_semaphore + cursor_index - cursor_stride;
                                do {
                                    asm volatile ("ppu.ld.global.acquire.gpu.b32 %0, [%1];\n"
                                                  : "=r"(covered_until) : "l"(pred) : "memory");
                                } while (covered_until < needed);
                            }
                        }
                        __syncthreads();
                    } else {
                        cutlass::GenericBarrier<cutlass::detail::SyncthreadsSync>::wait_eq(
                            dq_lock_ptr, thread_idx, m_block * dq_m_stride, n_block);
                    }
                }
                if (thread_idx >= NumMmaThreads / 2) {
                    do_mma_dQ(load_Q_next);
                    do_mma_dV(nullptr);
                } else {
                    do_mma_dV(load_Q_next);
                    do_mma_dQ(nullptr);
                }
                // Both halves are done reading sdO before the next iteration reuses the buffer. dO
                // itself is loaded from the S-gemm hook (Load_dO_in_S), not prefetched here.
                __syncthreads();
            } else {
                if constexpr (OverlapDSInDV) {
                    do_mma_dV([&](int step, int steps) {
                        constexpr int n_m = decltype(size<1>(tdPrdP))::value;
                        constexpr int n_n = decltype(size<2>(tdPrdP))::value;
                        constexpr int pieces = n_m * n_n;
                        constexpr int rows_per_tile = decltype(size<0>(dS))::value / n_m;
                        constexpr int cols_per_tile = decltype(size<1>(dS))::value / n_n;
                        #pragma unroll
                        for (int p = 0; p < pieces; ++p) {
                            if (p * steps / pieces == step) {
                                int const pm = p % n_m;
                                int const pn = p / n_m;
                                #pragma unroll
                                for (int rm = 0; rm < rows_per_tile; ++rm) {
                                    int const mi = pm * rows_per_tile + rm;
                                    float const dP_sum_cur = tLSErdPsum(mi);
                                    #pragma unroll
                                    for (int rn = 0; rn < cols_per_tile; ++rn) {
                                        int const ni = pn * cols_per_tile + rn;
                                        dS(mi, ni) = scores(mi, ni) * (dS(mi, ni) - dP_sum_cur);
                                    }
                                }
                                Tensor rdS_slice = rdS(_, pm, pn);
                                flash::convert_type_out(tdPrdP(_, pm, pn), rdS_slice);
                            }
                        }
                    });
                } else {
                    do_mma_dV(nullptr);
                }
                if constexpr (AliasPdS) {
#if defined(USE_PPU) && USE_AIU
                    if constexpr (Use_CVT_SWZL_LD) { __ppu_barrier_sync(0, NumMmaThreads, 1); }  // All warps have finished reading P and dO.
                    else
#endif
                    { __syncthreads(); }  // make sure dV finished reading sP before sdS overwrites it
                    cute::copy(r2s_tiled_copy_PdS, tdSadS, tdSsdS);
                }
#if defined(USE_PPU) && USE_AIU
                if constexpr (AliasPdS && Use_CVT_SWZL_LD) {
                    __ppu_barrier_sync(0, NumMmaThreads, 1);  // dS is visible to dQ and dK.
                } else
#endif
                {
                    __syncthreads();  // make sure sdS is written
                }
                // If kStages == 1, we want to do Mma_dK first so we can start loading Q for the next iteration
                if constexpr (InterleaveDQAtomics) {
                    Tensor tdQrdQ = do_mma_dQ(load_dO_next);
                    Tensor tdQrdQ_atomic = r2s_thr_copy_dQaccum.retile_S(tdQrdQ);
                    Tensor tdQgdQaccum_atomic = tdQgdQaccum(_, _, m_block);
                    // If the entire column has one query tile, publish its
                    // dQ update before dK so the next column can start.
                    constexpr bool EarlyDQ = TightDetLock && !Is_causal && !SeparateDQ;
                    bool const early = EarlyDQ && m_block_max == 1;
                    if constexpr (EarlyDQ) {
                        if (early) {
                            if (n_block > 0) {
                                acquire_dq(dq_lock_ptr, first_m * dq_m_stride, n_block, thread_idx);
                            }
                            #pragma unroll
                            for (int i = 0; i < size(tdQrdQ_atomic); ++i) {
                                atomicAdd(&tdQgdQaccum_atomic(dq_accum_index(i)), tdQrdQ_atomic(i));
                            }
                            if (has_successor) {
                                __syncthreads();
                                publish_dq(first_m);
                            }
                        }
                    }
                    do_mma_dK([&] (int k, int num_k) {
                        if (early) { return; }
                        if constexpr (TightDetLock && !SeparateDQ) {
                            if (k == 0 && m_block == first_m && n_block > 0) {
                                acquire_dq(dq_lock_ptr, first_m * dq_m_stride, n_block, thread_idx);
                            }
                        }
                        if constexpr (PrefetchStats) {
                            if (k == 1 && m_block + 1 < m_block_max) {
                                cute::copy(tSsLSE(_, m_block + 1), nextLSE);
                                cute::copy(tSsdPsum(_, m_block + 1), nextdPsum);
                            }
                        }
                        #pragma unroll
                        for (int i = k * size(tdQrdQ_atomic) / num_k; i < (k + 1) * size(tdQrdQ_atomic) / num_k; ++i) {
                            // dq_accum_index swaps two bits and is its own inverse.
                            // Visit consecutive destinations in the unordered loop.
                            if constexpr (SeparateDQ) {
                                tdQgdQaccum_atomic(i) = tdQrdQ_atomic(dq_accum_index(i));
                            } else if constexpr (BulkCopy<SharedStorage> && !Deterministic) {
                                atomicAdd(&tdQgdQaccum_atomic(i), tdQrdQ_atomic(dq_accum_index(i)));
                            } else {
                                atomicAdd(&tdQgdQaccum_atomic(dq_accum_index(i)), tdQrdQ_atomic(i));
                            }
                        }
                    });
                    if constexpr (TightDetLock && !SeparateDQ) {
                        // The last group has no subsequent entry barrier.
                        if (!early && has_successor && m_block + 1 == m_block_max) {
                            __syncthreads();
                            publish_dq(first_m);
                        }
                    }
                } else {
                    if constexpr (kStages > 1) { do_mma_dQ(load_dO_next); }
                    do_mma_dK(cute::conditional_return<(kStages > 1)>(nullptr, load_dO_next));
                }
                if constexpr (kStages == 1) {
                    __syncthreads();
                    do_mma_dQ(load_Q_next);
                }
            }
            if constexpr (CombineQdOCopy) { cute::cp_async_fence(); }

            smem_pipe_read = smem_pipe_read < kStages - 1 ? smem_pipe_read + 1 : 0;
            smem_pipe_read_do = smem_pipe_read_do < kStages_dO - 1 ? smem_pipe_read_do + 1 : 0;
            smem_pipe_write = smem_pipe_write < kStages - 1 ? smem_pipe_write + 1 : 0;
            smem_pipe_write_do = smem_pipe_write_do < kStages_dO - 1 ? smem_pipe_write_do + 1 : 0;

        };

        // Publish this CTA's dQ contribution for `mb` so that the next n_block CTA may accumulate
        // into the same dQ tile. The CTA-wide barrier guarantees every warp has issued its
        // atomicAdd before the electing thread releases the semaphore (same pattern as the
        // deterministic dK/dV epilogue).
        auto dq_deterministic_arrive = [&](int mb) {
            if constexpr (Deterministic && !Sm80TightDetLock && !TightDetLock) {
                __syncthreads();
                // arrive_inc() starts with Sync::sync(), i.e. a full-mask __syncwarp(), so it has
                // to be entered by a complete warp. The first warp takes part in that __syncwarp()
                // and only its lane 0 elects to bump the counter.
                if (thread_idx < cutlass::NumThreadsPerWarp) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
                    if constexpr (Stagger_dQ_dV && !Is_local
                                   && ArchTag::kMinComputeCapability == 89
                                   && kHeadDim == 256 && kBlockM == 64 && kBlockN == 128
                                   && std::is_same_v<Element, cutlass::bfloat16_t>) {
                        // Same full first-warp synchronization as arrive_inc().
                        cutlass::detail::SyncwarpSync::sync();
                        if (thread_idx == 0) {
                            int* flag = UseCursor ? params.dq_semaphore + cursor_index : dq_lock_ptr + mb * dq_m_stride;
                            int const next = UseCursor ? mb + 1 : n_block + 1;
                            // Dense publishes the last completed Q tile plus one. Packed
                            // publishes the next KV contributor to this Q tile. The GPU
                            // fence orders all writes preceding the full-CTA barrier.
                            asm volatile ("ppu.fence.acq_rel.gpu;\n" ::: "memory");
                            asm volatile ("ppu.st.relaxed.gpu.b32 [%0], %1;\n"
                                          :: "l"(flag), "r"(next) : "memory");
                        }
                    } else {
                        DqBarrier::arrive_inc(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                                              mb * dq_m_stride);
                    }
#else
                    DqBarrier::arrive_inc(dq_lock_ptr, thread_idx % cutlass::NumThreadsPerWarp,
                                          mb * dq_m_stride);
#endif
                }
            }
        };

        // We have separate iterations with causal masking. Not necessary for hdim 128 but for hdim 64
        // this helps quite a bit to not have to do causal masking for most of the iterations.
        if constexpr ((Is_causal || Is_local) && SeparateMaskingIterations) {
            auto mask_fn = [&](auto& tSrS, int m_block) { mask.template apply<true /*Seqlenk_mask*/, Is_causal, Is_local>(tSrS, m_block, n_block); };
            int const m_block_masking_max = ((n_block + 1) * kBlockN - 1 + seqlen_q - seqlen_k - params.window_size_right) / kBlockM + 1;
            CUTLASS_PRAGMA_NO_UNROLL
            for (; m_block < std::min(m_block_max, m_block_masking_max); ++m_block) {
                bwd_step(m_block, mask_fn);
                dq_deterministic_arrive(m_block);
            }
        }

        static constexpr int kBlockN = get<1>(TileShape_MNK{});
        int const m_block_max_before_local_mask = !Is_local || !SeparateMaskingIterations
            ? m_block_max
            : std::min(m_block_max, (n_block * kBlockN + seqlen_q - seqlen_k + params.window_size_left) / kBlockM);

        bool const partial_k = seqlen_k < (n_block + 1) * kBlockN;
        int const diag_num = (Is_causal || Is_local)
            ? ((n_block + 1) * kBlockN - 1 + seqlen_q - seqlen_k - params.window_size_right) : -1;
        int const diagonal_end = (Is_causal || Is_local) && diag_num >= 0 ? (diag_num / kBlockM + 1) : 0;
        int const left_num = Is_local ? (n_block * kBlockN + seqlen_q - seqlen_k + params.window_size_left) : 0;
        int const local_left_start = Is_local ? (left_num <= 0 ? 0 : left_num / kBlockM) : m_block_max;
        auto mask_fn = [&](auto& tSrS, int m_block) {
            if constexpr (AliasPdS) {
                if (partial_k || ((Is_causal || Is_local) && m_block < diagonal_end)
                    || (Is_local && m_block >= local_left_start)) {
                    if constexpr (Is_local && BulkCopy<SharedStorage>) {
                        // Backward has no sink tokens or attention chunks. A
                        // single unsigned comparison covers both band edges
                        // and the last (possibly partial) K tile. Clip both
                        // bounds so even a fully masked row has an empty range.
                        auto coord = TiledMmaSdP{}.get_thread_slice(thread_idx).partition_C(
                            cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kBlockN>>{}));
                        auto xy = make_tensor(coord.data(), flash::convert_layout_acc_rowcol<false>(coord.layout()));
                        auto score = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol<false>(tSrS.layout()));
                        #pragma unroll
                        for (int i = 0; i < size<0>(score); ++i) {
                            int const row = m_block * kBlockM + int(get<0>(xy(i, _0{}))) + (seqlen_k - seqlen_q);
                            int const left = cute::min(row - params.window_size_left, seqlen_k);
                            int const right = cute::min(row + params.window_size_right + 1, seqlen_k);
                            #pragma unroll
                            for (int j = 0; j < size<1>(score); ++j) {
                                int const col = n_block * kBlockN + int(get<1>(xy(_0{}, j)));
                                if (unsigned(col - left) >= unsigned(right - left)) {
                                    score(i, j) = -INFINITY;
                                }
                            }
                        }
                    } else {
                        mask.template apply<true, Is_causal, Is_local>(tSrS, m_block, n_block);
                    }
                }
                return;
            }
            if constexpr (Deterministic && Is_causal && !Is_local && !Has_softcap
                          && ArchTag::kMinComputeCapability == 89 && kHeadDim == 256
                          && kBlockM == 64 && kBlockN == 128 && Stagger_dQ_dV && !SdP_swapAB
                          && std::is_same_v<Element, cutlass::bfloat16_t>) {
                // All columns are valid and even the first query row can see
                // the last key. Mask::apply would leave every score unchanged.
                // Keep the original mask for partial K tiles and unequal-length
                // causal boundaries, and avoid duplicating the full bwd_step.
                if ((n_block + 1) * kBlockN <= seqlen_k
                    && m_block * kBlockM >= (n_block + 1) * kBlockN - 1 + seqlen_q - seqlen_k) {
                    return;
                }
            }
            mask.template apply<true /*Seqlenk_mask*/, Is_causal && !SeparateMaskingIterations,
                                Is_local && !SeparateMaskingIterations>(tSrS, m_block, n_block);
        };
        CUTLASS_PRAGMA_NO_UNROLL
        for (; m_block < m_block_max_before_local_mask; ++m_block) {
            bwd_step(m_block, mask_fn);
            dq_deterministic_arrive(m_block);
            if constexpr (Segments) {
                if (m_block + 1 == cut) {
                    // Drain outstanding writes before publishing and reusing dS.
                    flash::cp_async_wait<0>();
                    static_assert(kBlockN == 128 && kHeadDim == 128 && NumMmaThreads == 256);
                    #pragma unroll
                    for (int j = 0; j < size(tdKrdK); ++j) {
                        carry[j * NumMmaThreads + thread_idx] = tdKrdK(j);
                        carry[kBlockN * kHeadDim + j * NumMmaThreads + thread_idx] = tdVrdV(j);
                    }
                    // Publish all accumulator words before lane zero exchanges
                    // the flag. Only the second arrival computes the remaining
                    // rows, and the first arrival never waits for a peer CTA.
                    __threadfence();
                    __syncthreads();
                    int* tail = reinterpret_cast<int*>(shared_storage.tensors.mainloop.smem_ds.data());
                    if (thread_idx == 0) { *tail = atomicExch(flag, 1); }
                    __syncthreads();
                    bool const local = *tail != 0;
                    __syncthreads();
                    if (!local) { return false; }
                }
            }
        }

        if constexpr (Is_local && SeparateMaskingIterations) {
            auto mask_fn = [&](auto& tSrS, int m_block) { mask.template apply<true /*Seqlenk_mask*/, false /*Causal_mask*/, Is_local>(tSrS, m_block, n_block); };
            CUTLASS_PRAGMA_NO_UNROLL
            for (; m_block < m_block_max; ++m_block) {
                bwd_step(m_block, mask_fn);
                dq_deterministic_arrive(m_block);
            }
        }

        // if (blockIdx.x == 0 && threadIdx.x == 128) { print_tensor(tdVrdV); }
        #pragma unroll
        for (int i = 0; i < size(tdKrdK); ++i) { tdKrdK(i) *= params.softmax_scale; }

        return true;
    }

};

} // namespace flash
