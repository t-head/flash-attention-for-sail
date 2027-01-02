/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>  // For FastDivMod
#include "cute/tensor.hpp"

#ifndef FLASHATTENTION_DISABLE_SM90
#include "cutlass/gemm/collective/builders/sm90_common.inl"
#include "cutlass/epilogue/collective/builders/sm90_common.inl"
#endif

#include "seqlen.h"
#include "named_barrier.hpp"
#include "pack_gqa.h"
#include "utils.h"

namespace flash {

using namespace cute;

template<bool Enabled>
struct QsaCombineParams {};

template<>
struct QsaCombineParams<true> {
    void const* qsa_combine_priv_ptr = nullptr;
    float const* qsa_combine_priv_lse_ptr = nullptr;
    int const* qsa_combine_routes_ptr = nullptr;
    int const* qsa_any_private_ptr = nullptr;
};

template <class TileShape_MNK_PV_, class ClusterShape_, class Element_, class ArchTag_,
          int NumEpilogueThreads_, bool Varlen_, bool PackGQA_, bool Split_, bool FP8PermuteCol=false, bool Is_QSA_=false
          , class QsaConfig = flash::QsaConfig
          >
struct CollectiveEpilogueFwd {

    using TileShape_MNK_PV = TileShape_MNK_PV_;
    using ClusterShape = ClusterShape_;
    using Element = Element_;
    using ElementPartial = float;
    using ArchTag = ArchTag_;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool PackGQA = PackGQA_;
    static constexpr bool Split = Split_;
    static constexpr bool Is_QSA = Is_QSA_;
    static constexpr bool Use_smem = !(Split && !Varlen);
    static constexpr bool Use_TMA_O = ArchTag::kMinComputeCapability >= 90 && !Varlen && !Split && !PackGQA;

    static_assert(ArchTag::kMinComputeCapability >= 80);
    static_assert(ArchTag::kMinComputeCapability >= 90 || CUTE_STATIC_V(size(ClusterShape{})) == 1);
    static_assert(sizeof(Element) <= 2);

    static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
    static constexpr int kHeadDimV = get<1>(TileShape_MNK_PV{});
    static constexpr bool StaticBf16Mtp5 = cute::is_same_v<QsaConfig, flash::Bf16Mtp5StaticConfig>;
    static_assert(!StaticBf16Mtp5 || (Split && PackGQA && !Is_QSA && kBlockM == 80 && kHeadDimV == 256));

    static constexpr bool LargeHeadDimV = kHeadDimV > 256;

#ifndef FLASHATTENTION_DISABLE_SM90
    using GmemTiledCopyOTMA = cute::SM90_TMA_STORE;
#endif

    // These are for storing the output tensor without TMA (e.g., for setting output to zero)
    static constexpr int kGmemElemsPerStore = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimV % kGmemElemsPerStore == 0, "Headdim must be a multiple of kGmemElemsPerStore");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). We want each thread to have 4 elements
    // in the M direction and 2 elements in the K direction. In the case of PackGQA, this reduces the number of times
    // we need to call divmod.
    static constexpr int kBytePerRow = kHeadDimV * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = flash::packed_threads_per_row(
        kBlockM, kHeadDimV, NumEpilogueThreads, kBlockKGmem / kGmemElemsPerStore);
    // If PackGQA, we split the work of compute O_ptr among threads in the same row, so we need this to within a warp
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0);
    static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0, "NumEpilogueThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    static_assert(kBlockM % CUTE_STATIC_V(shape<0>(GmemLayoutAtom{})) == 0, "kBlockM must be a multiple of NumEpilogueThreads / kGmemThreadsPerRow");
    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));  // Val layout, 8 or 16 vals per store

#ifndef FLASHATTENTION_DISABLE_SM90
    using SmemLayoutAtomOTMA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
        decltype(cute::get<0>(TileShape_MNK_PV{})), decltype(cute::get<1>(TileShape_MNK_PV{}))>());
    using SmemLayoutOTMA = decltype(tile_to_shape(SmemLayoutAtomOTMA{}, select<0, 1>(TileShape_MNK_PV{})));
#endif
    static constexpr int kSwizzle = kBlockKGmem == 128 ? 4 : (kBlockKGmem == 64 ? 3 : (kBlockKGmem == 32 ? 2 : 1));
    static constexpr int kSwizzleBase = sizeof(Element) == 4 ? 2 : (sizeof(Element) == 2 ? 3 : 4);
    using SmemLayoutAtomO = decltype(
        composition(Swizzle<kSwizzle, kSwizzleBase, kSwizzleBase>{},
                    Layout<Shape<_8, Int<kBlockKGmem>>,
                           Stride<Int<kBlockKGmem>, _1>>{}));
    using SmemLayoutOSTS = decltype(tile_to_shape(SmemLayoutAtomO{}, select<0, 1>(TileShape_MNK_PV{})));
#ifndef FLASHATTENTION_DISABLE_SM90
    using SmemLayoutO = std::conditional_t<ArchTag::kMinComputeCapability >= 90, SmemLayoutOTMA, SmemLayoutOSTS>;
#else
    using SmemLayoutO = SmemLayoutOSTS;
#endif

    using ShapeO = cute::Shape<int32_t, int32_t, int32_t, int32_t, int32_t>;  // (seqlen_q, d, head, batch, num_splits)
    using StrideO = cute::Stride<int64_t, _1, int64_t, int64_t, int64_t>;
    using StrideLSE = cute::Stride<_1, int64_t, int64_t, int64_t>;            // (seqlen_q, head, batch, num_splits)
    // ((qhead_per_khead, seqlen_q), d, nheads_kv, batch, num_splits)
    using ShapeOPacked = std::conditional_t<!PackGQA, ShapeO, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t, int32_t>>;
    using StrideOPacked = std::conditional_t<!PackGQA, StrideO, cute::Stride<cute::Stride<int64_t, int64_t>, _1, int64_t, int64_t, int64_t>>;
    // ((qhead_per_khead, seqlen_q), nheads_kv, batch, num_splits)
    using ShapeLSEPacked = std::conditional_t<!PackGQA, cute::Shape<int32_t, int32_t, int32_t, int32_t>, cute::Shape<cute::Shape<int32_t, int32_t>, int32_t, int32_t, int32_t>>;
    using StrideLSEPacked = std::conditional_t<!PackGQA, StrideLSE, cute::Stride<cute::Stride<int64_t, _1>, int64_t, int64_t, int64_t>>;

    using EpilogueTile_MN = decltype(select<0, 1>(TileShape_MNK_PV{}));
#ifndef FLASHATTENTION_DISABLE_SM90
    using CopyOpR2S = std::conditional_t<
        ArchTag::kMinComputeCapability >= 90,
        // cute::SM90_U32x4_STSM_N if Element size is 2 bytes (fp16, bf16)
        decltype(cutlass::epilogue::collective::detail::sm90_get_smem_store_op_for_accumulator<StrideO, Element, EpilogueTile_MN>()),
        AutoVectorizingCopyWithAssumedAlignment<128>
    >;
#else
    using CopyOpR2S = AutoVectorizingCopyWithAssumedAlignment<128>;
#endif
    using SmemCopyAtomO = Copy_Atom<CopyOpR2S, Element>;

    // static constexpr size_t SmemAlignmentO = cutlass::detail::alignment_for_swizzle(SmemLayoutO{});
    // static_assert(SmemAlignmentO >= 128, "Require at least 128B alignment");
    // struct TensorStorage : cute::aligned_struct<SmemAlignmentO> {
    //     cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0, SmemAlignmentO> smem_o;
    // };
    struct CUTE_ALIGNAS(128) TensorStorage {
        cute::array_aligned<Element, Use_smem ? cute::cosize_v<SmemLayoutO> : 0> smem_o;
    };

#ifndef FLASHATTENTION_DISABLE_SM90
    using TMA_O = std::conditional_t<
        Use_TMA_O,
        decltype(make_tma_copy(
            GmemTiledCopyOTMA{},
            make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeO{}, StrideO{}),
            SmemLayoutOTMA{},
            select<0, 1>(TileShape_MNK_PV{}),
            _1{})),  // no mcast for O
        std::nullptr_t
    >;
#else
    using TMA_O = std::nullptr_t;
#endif

    // Host side kernel arguments
    struct Arguments : QsaCombineParams<QsaConfig::CombinePrivate> {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
        ElementPartial* ptr_O_partial;
        StrideO const stride_O_partial;
        float* ptr_LSE;
        StrideLSE const stride_LSE;
        float* ptr_LSE_partial;
        StrideLSE const stride_LSE_partial;
        int32_t const nheads_kv;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
    };

    // Device side kernel params
    struct Params : QsaCombineParams<QsaConfig::CombinePrivate> {
        Element* ptr_O;
        ShapeO const shape_O;
        StrideO const stride_O;
        ShapeOPacked const shape_O_packed;
        StrideOPacked const stride_O_packed;
        ElementPartial* ptr_O_partial;
        StrideO const stride_O_partial;
        StrideOPacked const stride_O_partial_packed;
        float* ptr_LSE;
        StrideLSE const stride_LSE;
        ShapeLSEPacked const shape_LSE_packed;
        StrideLSEPacked const stride_LSE_packed;
        float* ptr_LSE_partial;
        StrideLSE const stride_LSE_partial;
        StrideLSEPacked const stride_LSE_partial_packed;
        cutlass::FastDivmod qhead_per_khead_divmod;
        TMA_O tma_store_O;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        Tensor mO = make_tensor(make_gmem_ptr(args.ptr_O), args.shape_O, args.stride_O);
        TMA_O tma_store_O = [&]{
#ifndef FLASHATTENTION_DISABLE_SM90
            if constexpr (Use_TMA_O) {
                return make_tma_copy(GmemTiledCopyOTMA{}, mO, SmemLayoutO{}, select<0, 1>(TileShape_MNK_PV{}), _1{}); // no mcast
            } else {
                return nullptr;
            }
#else
            return nullptr;
#endif
        }();
        // If PackGQA, reshape O to be ((qhead_per_khead, seqlen_q), head_size, nhead_k, batch_size, num_splits)
        int const qhead_per_khead = !PackGQA ? 1 : cute::ceil_div(get<2>(args.shape_O), args.nheads_kv);
        auto const shape_O_packed = cute::conditional_return<!PackGQA>(
            args.shape_O,
            make_shape(make_shape(qhead_per_khead, get<0>(args.shape_O)), get<1>(args.shape_O), args.nheads_kv, get<3>(args.shape_O), get<4>(args.shape_O))
        );
        auto const stride_O_packed = cute::conditional_return<!PackGQA>(
            args.stride_O,
            make_stride(make_stride(get<2>(args.stride_O), get<0>(args.stride_O)), get<1>(args.stride_O), get<2>(args.stride_O) * qhead_per_khead, get<3>(args.stride_O), get<4>(args.stride_O))
        );
        auto const stride_O_partial_packed = cute::conditional_return<!PackGQA>(
            args.stride_O_partial,
            make_stride(make_stride(get<2>(args.stride_O_partial), get<0>(args.stride_O_partial)), get<1>(args.stride_O_partial), get<2>(args.stride_O_partial) * qhead_per_khead, get<3>(args.stride_O_partial), get<4>(args.stride_O_partial))
        );
        // If PackGQA, Reshape LSE to be ((qhead_per_khead, seqlen_q), nhead_k, batch_size, num_splits)
        auto const shape_LSE_packed = cute::conditional_return<!PackGQA>(
            select<0, 2, 3, 4>(args.shape_O),
            make_shape(make_shape(qhead_per_khead, get<0>(args.shape_O)), args.nheads_kv, get<3>(args.shape_O), get<4>(args.shape_O))
        );
        auto const stride_LSE_packed = cute::conditional_return<!PackGQA>(
            args.stride_LSE,
            make_stride(make_stride(get<1>(args.stride_LSE), get<0>(args.stride_LSE)), get<1>(args.stride_LSE) * qhead_per_khead, get<2>(args.stride_LSE), get<3>(args.stride_LSE))
        );
        auto const stride_LSE_partial_packed = cute::conditional_return<!PackGQA>(
            args.stride_LSE_partial,
            make_stride(make_stride(get<1>(args.stride_LSE_partial), get<0>(args.stride_LSE_partial)), get<1>(args.stride_LSE_partial) * qhead_per_khead, get<2>(args.stride_LSE_partial), get<3>(args.stride_LSE_partial))
        );
        return {static_cast<QsaCombineParams<QsaConfig::CombinePrivate> const&>(args),
                args.ptr_O, args.shape_O, args.stride_O, shape_O_packed, stride_O_packed,
                args.ptr_O_partial, args.stride_O_partial, stride_O_partial_packed,
                args.ptr_LSE, args.stride_LSE, shape_LSE_packed, stride_LSE_packed,
                args.ptr_LSE_partial, args.stride_LSE_partial, stride_LSE_partial_packed,
                cutlass::FastDivmod(qhead_per_khead),
                tma_store_O, args.cu_seqlens, args.seqused};
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
#ifndef FLASHATTENTION_DISABLE_SM90
        if constexpr (Use_TMA_O) {
            cute::prefetch_tma_descriptor(params.tma_store_O.get_tma_descriptor());
        }
#endif
    }

#ifdef FLASHATTENTION_QSA_FP8
    CUTLASS_DEVICE static decltype(auto) output_part_params(Params const& original) {
        if constexpr (Is_QSA && QsaConfig::VParts > 1) {
            Params p = original;
            int const part = blockIdx.x % QsaConfig::VParts;
            constexpr int PartDim = 256 / QsaConfig::VParts;
            p.ptr_O += part * PartDim;
            if (p.ptr_O_partial) { p.ptr_O_partial += part * PartDim; }
            int64_t const lse_size = int64_t(get<0>(p.shape_O)) * get<2>(p.shape_O) * get<3>(p.shape_O);
            p.ptr_LSE += part * lse_size;
            if (p.ptr_LSE_partial) { p.ptr_LSE_partial += part * lse_size * get<4>(p.shape_O); }
            return p;
        } else {
            return (original);
        }
    }

#endif  // FLASHATTENTION_QSA_FP8
    template <bool PairedVColumns = false, bool TeamStorage = false, typename SharedStorage, typename FrgTensorO,
              typename FrgTensorLSE, typename TiledMma, typename TiledMmaLSE = TiledMma>
    CUTLASS_DEVICE void
#ifdef FLASHATTENTION_QSA_FP8
    store(Params const& original,
#else
    store(Params const& params,
#endif
          FrgTensorO& tOrO,
          FrgTensorLSE const& lse,
          SharedStorage& shared_storage,
          TiledMma tiled_mma,
          int thread_idx,
          cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord,
          TiledMmaLSE tiled_mma_lse = {}, int team_barrier = 0
          ) {
        static_assert(!PairedVColumns || (Use_smem && !Split && sizeof(Element) == 2));
#ifdef FLASHATTENTION_QSA_FP8
        auto const& params = output_part_params(original);
#endif

        auto [m_block, bidh, bidb, split_idx] = block_coord;
        int num_splits = get<4>(params.shape_O_packed);
        if constexpr (Split && Varlen) {
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16; // first 16 bits are for num_splits
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            split_idx &= 0x0000FFFF;  // Only use the lower 16 bits of split_idx
        }
#ifdef USE_PPU
        if constexpr (StaticBf16Mtp5 || std::is_base_of_v<flash::Bf16Mtp5LongConfig, QsaConfig>) {
            // Only multi-part requests use the contiguous FP32 workspace.
            // Its 1 GiB bound keeps float2 offsets within 32 bits.
            if (StaticBf16Mtp5 || num_splits > 1) {
                if constexpr (!StaticBf16Mtp5) {
                    // Finish reading V before the persistent CTA reuses shared memory.
                    flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                }
                static_assert(NumEpilogueThreads == 160 && QsaConfig::Group == 16);
                int const rows = get<0>(params.shape_O);
                int const lane = thread_idx % 32;
                int const token = __ldg(params.cu_seqlens + bidb) + thread_idx / 32;
                if (token >= __ldg(params.cu_seqlens + bidb + 1)) { return; }
                int const base = (split_idx * 32 + bidh * 16 + lane / 4) * rows + token;
                auto rc = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
                auto* dst = reinterpret_cast<float2*>(params.ptr_O_partial);
                if (lane % 4 == 0) {
                    params.ptr_LSE_partial[base] = lse(0);
                    params.ptr_LSE_partial[base + 8 * rows] = lse(1);
                }
                // Each MMA lane owns a pair of columns per eight columns
                // for two heads of the warp's token.
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    #pragma unroll
                    for (int j = 0; j < kHeadDimV / 8; ++j) {
                        int const row = base + m * 8 * rows;
                        dst[row * (kHeadDimV / 2) + lane % 4 + 4 * j] = make_float2(rc(m, 2*j), rc(m, 2*j+1));
                    }
                }
                return;
            }
        }
#endif
        bool const is_split = Split && (!Varlen || num_splits > 1);

        Tensor sO = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_o.data()), SmemLayoutO{});
        // Tensor sO_pi = cute::as_position_independent_swizzle_tensor(sO);

        static constexpr bool NeedFP8Permute = FP8PermuteCol && (sizeof(Element) == 2 || sizeof(Element) == 4);
        // If we will possibly need tOrO in FP32, we'd want to permute tOrO before type conversion.
        // Otherwise we can permute after conversion.
        if constexpr (NeedFP8Permute && Split) { flash::permute_output_fp8_Vcolmajor(tOrO); }
        if constexpr (PackGQA && QsaConfig::CombinePrivate) {
            static_assert(Use_smem && !Split);
            if (params.qsa_any_private_ptr && __ldg(params.qsa_any_private_ptr)) {
                flash::SeqlenInfo<Varlen, kBlockM> lengths{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
                int const ratio = params.qhead_per_khead_divmod.divisor;
                auto* row_lse = reinterpret_cast<float*>(shared_storage.tensors.epilogue.smem_o.data());
                auto mma_lse = tiled_mma_lse.get_thread_slice(thread_idx);
                Tensor coords_lse = mma_lse.partition_C(make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
                Tensor coords_lse_rc = make_tensor(coords_lse.data(), flash::convert_layout_acc_rowcol(coords_lse.layout()));
                // Wait for all warps (including WG0 in decoupled mainloops) to finish reading Q/V before reusing smem_o.
                flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                #pragma unroll
                for (int mi = 0; mi < size(lse); ++mi) {
                    int const row = get<0>(coords_lse_rc(mi, _0{}));
                    if (get<1>(coords_lse_rc(_0{}, _0{})) == 0) { row_lse[row] = lse(mi); }
                }
                flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                auto mma_o = tiled_mma.get_thread_slice(thread_idx);
                Tensor coords_o = mma_o.partition_C(make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
                Tensor coords_o_rc = make_tensor(coords_o.data(), flash::convert_layout_acc_rowcol(coords_o.layout()));
                Tensor output_rc = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
                #pragma unroll
                for (int mi = 0; mi < size<0>(output_rc); ++mi) {
                    int const local_row = get<0>(coords_o_rc(mi, _0{}));
                    int const packed_row = m_block * kBlockM + local_row;
                    int const row = lengths.offset + packed_row / ratio;
                    int const head = bidh * ratio + packed_row % ratio;
                    if (packed_row < lengths.seqlen * ratio && __ldg(params.qsa_combine_routes_ptr + row) == 2) {
                        float const a = row_lse[local_row];
                        float const b = __ldg(params.qsa_combine_priv_lse_ptr + int64_t(head) * get<1>(params.stride_LSE) + row);
                        float const maximum = fmaxf(a, b);
                        float const ea = a == -INFINITY ? 0.f : expf(a - maximum);
                        float const eb = b == -INFINITY ? 0.f : expf(b - maximum);
                        float const sum = ea + eb;
                        auto const* priv = static_cast<Element const*>(params.qsa_combine_priv_ptr)
                            + int64_t(row) * get<0>(params.stride_O) + int64_t(head) * get<2>(params.stride_O);
                        #pragma unroll
                        for (int ni = 0; ni < size<1>(output_rc); ++ni) {
                            int col = get<1>(coords_o_rc(_0{}, ni));
                            if constexpr (PairedVColumns) { col = (col & ~72) | ((col & 8) << 3) | ((col & 64) >> 3); }
                            output_rc(mi, ni) = sum > 0.f ? (ea * output_rc(mi, ni) + eb * float(priv[col])) / sum : 0.f;
                        }
                    }
                }
            }
        }
        Tensor tOrO_out = make_tensor_like<Element>(tOrO);
        // SplitKV stores FP32 partials directly; the BF16 smem output is unused.
        static constexpr bool IsQsaFp8 = Is_QSA && QsaConfig::Fp8DirectSplit;
        static constexpr bool QsaSplitStore = Is_QSA
            && (ArchTag::kMinComputeCapability == 80 || QsaConfig::Fp8DirectSplit) && QsaConfig::SingleTile;
        static constexpr bool Mtp5Direct = !Is_QSA && Split && PackGQA && kBlockM == 80
            && kHeadDimV == 128 && QsaConfig::FixedGroup;
        static constexpr bool SplitNoSmem = QsaSplitStore || Mtp5Direct || (IsQsaFp8 && Split);
        if (!SplitNoSmem || !is_split) { flash::convert_type_out(tOrO, tOrO_out); }
        if constexpr (NeedFP8Permute && !Split) { flash::permute_output_fp8_Vcolmajor(tOrO_out); }

        // Make sure all WGs have finished reading V
        // Technically we don't need this if we're not using smem, but the mainloop makes the assumption that
        // all epilogue threads sync at least once during the epilogue (so that we can start loading Q with
        // cp.async if we need).
        auto sync_output = [&] {
#if defined(USE_PPU) && USE_AIU
            if constexpr (TeamStorage) { __ppu_barrier_sync(team_barrier, NumEpilogueThreads, 1); }
            else if constexpr (IsQsaFp8 && NumEpilogueThreads == 32) { __syncwarp(); }
            else
#endif
            { flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier); }
        };
        // A single-tile CTA writing register partials never reuses V.
        // Persistent schedulers still need the barrier for CTA tickets.
        static constexpr bool SingleTileMtp5 = std::is_base_of_v<flash::Mtp5TinyConfig, QsaConfig>;
        if (!(QsaSplitStore || SingleTileMtp5) || !is_split) { sync_output(); }

        // Step 1: Write O from rmem -> smem
        if constexpr (Use_smem) {
            if (!SplitNoSmem || !is_split) {
                auto smem_tiled_copy_O = make_tiled_copy_C(SmemCopyAtomO{}, tiled_mma);
                auto smem_thr_copy_O = smem_tiled_copy_O.get_thread_slice(thread_idx);
                Tensor taccOrO = smem_thr_copy_O.retile_S(tOrO_out);        // ((Atom,AtomNum), MMA_M, MMA_N)
                Tensor taccOsO = smem_thr_copy_O.partition_D(sO);     // ((Atom,AtomNum),PIPE_M,PIPE_N)
                // Tensor taccOsO = smem_thr_copy_O.partition_D(sO_pi);     // ((Atom,AtomNum),PIPE_M,PIPE_N)
                if constexpr (PairedVColumns) {
                    // The V layout used to eliminate group conflicts permutes the columns of O.
                    // Undo the V permutation as O is written to shared memory.
                    // Swapping column bits 3 and 6 preserves each adjacent BF16 pair.
                    auto src = cute::recast<uint32_t>(taccOrO);
                    auto dst = cute::recast<uint32_t>(taccOsO);
                    static_assert(decltype(size<0>(src))::value == 4);
                    static_assert(decltype(size<1>(src))::value == 1);
                    static_assert(decltype(size<2>(src))::value == 16);
                    cute::for_each(cute::make_int_sequence<16>{}, [&](auto n) {
                        constexpr int col = decltype(n)::value;
                        cute::for_each(cute::make_int_sequence<4>{}, [&](auto word) {
                            constexpr int pair = decltype(word)::value;
                            constexpr int source_pair = (pair & 1) | ((col & 4) >> 1);
                            constexpr int source_col = (col & ~4) | ((pair & 2) << 1);
                            dst(word, cute::_0{}, n) = src(cute::Int<source_pair>{}, cute::_0{}, cute::Int<source_col>{});
                        });
                    });
                } else {
                    cute::copy(smem_tiled_copy_O, taccOrO, taccOsO);
                }
                if constexpr (Use_TMA_O) {
                    cutlass::arch::fence_view_async_shared(); // ensure smem writes are visible to TMA
                    cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                        cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
                } else {
                    sync_output();
                }
            }
        } else {
            if constexpr (ArchTag::kMinComputeCapability >= 90) {
                #pragma unroll
                for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                    shared_storage.pipelines.barrier_O.arrive(cta_id);
                }
            }
        }

        flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
        bool is_varlen = Varlen && params.cu_seqlens;
        int offset_o = seqlen_info.offset;
        int seqlen_o = seqlen_info.seqlen;
        int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / cutlass::NumThreadsPerWarpGroup, 0);

        // Step 2: Write LSE from rmem -> gmem
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        // (MMA,MMA_M,MMA_K)
        Tensor taccOcO = thread_mma.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
#ifdef USE_PPU
        static_assert(decltype(size<0, 0>(taccOcO))::value == (ArchTag::kMinComputeCapability >= 89 ? 2 : 4));
#else
        static_assert(decltype(size<0, 0>(taccOcO))::value == 2);
#endif
        static_assert(decltype(size<0, 1>(taccOcO))::value == (Is_QSA && ArchTag::kMinComputeCapability == 80 && kBlockM == 8 ? 1 : 2));
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        // lse is produced on the QK M-split layout (2 rows/lane), which
        // differs from tiled_mma on the FP8 PV N-split path. Use
        // tiled_mma_lse (the M-split mainloop TiledMma) for LSE coordinates
        auto thread_mma_lse = tiled_mma_lse.get_thread_slice(thread_idx);
        Tensor taccOcO_lse = thread_mma_lse.partition_C(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
        Tensor taccOcO_lse_rowcol = make_tensor(taccOcO_lse.data(), flash::convert_layout_acc_rowcol(taccOcO_lse.layout()));
        Tensor taccOcO_lse_row = taccOcO_lse_rowcol(_, _0{});
        CUTE_STATIC_ASSERT_V(size(lse) == size(taccOcO_lse_row));               // MMA_M

        using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element, Is_QSA && !QsaConfig::GroupPrefix
            , QsaConfig
            >;
        using PackGQApartial_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, ElementPartial, Is_QSA && !QsaConfig::GroupPrefix
            , QsaConfig
            >;

        Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
                                  params.shape_LSE_packed,
                                  !is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
        // if (thread_idx == 0) { printf("Before LSE write, m_block: %d, bidh: %d, bidb: %d, split_idx: %d, offset_o: %d, seqlen_o: %d\n", m_block, bidh, bidb, split_idx, offset_o, seqlen_o); print(mLSE); printf("\n"); }
        if (!LargeHeadDimV || warp_group_idx == 0) {
            if constexpr (!PackGQA) {
                #pragma unroll
                for (int mi = 0; mi < size(lse); ++mi) {
                    int const row = m_block * kBlockM + get<0>(taccOcO_lse_row(mi));
                    if (get<1>(taccOcO_lse_row(_0{})) == 0 && row < seqlen_o) { mLSE(row) = lse(mi); }
                }
            } else {
                if constexpr (QsaConfig::CombinePrivate) {
                    auto combined_lse = make_tensor_like<float>(lse);
                    #pragma unroll
                    for (int mi = 0; mi < size(lse); ++mi) { combined_lse(mi) = lse(mi); }
                    if (params.qsa_any_private_ptr && __ldg(params.qsa_any_private_ptr)) {
                        int const ratio = params.qhead_per_khead_divmod.divisor;
                        #pragma unroll
                        for (int mi = 0; mi < size(lse); ++mi) {
                            int const packed_row = m_block * kBlockM + get<0>(taccOcO_lse_row(mi));
                            int const row = offset_o + packed_row / ratio;
                            int const head = bidh * ratio + packed_row % ratio;
                            if (packed_row < seqlen_o * ratio && __ldg(params.qsa_combine_routes_ptr + row) == 2) {
                                float const a = lse(mi);
                                float const b = __ldg(params.qsa_combine_priv_lse_ptr + int64_t(head) * get<1>(params.stride_LSE) + row);
                                float const maximum = fmaxf(a, b);
                                float const sum = (a == -INFINITY ? 0.f : expf(a - maximum)) + (b == -INFINITY ? 0.f : expf(b - maximum));
                                combined_lse(mi) = sum > 0.f ? maximum + logf(sum) : -INFINITY;
                            }
                        }
                    }
                    PackGQA_t::store_LSE(mLSE, combined_lse, tiled_mma_lse, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
                } else if constexpr (SingleTileMtp5) {
                    // Same (head, token) ownership as the direct FP32 store.
                    static_assert(Mtp5Direct && NumEpilogueThreads == 160 && QsaConfig::Group == 16);
                    if (thread_idx % 4 == 0 && thread_idx / 32 < seqlen_o) {
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            int const head = (thread_idx % 32) / 4 + m * 8;
                            mLSE(make_coord(make_coord(head, thread_idx / 32))) = lse(m);
                        }
                    }
                } else {
                    PackGQA_t::store_LSE(mLSE, lse, tiled_mma_lse, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
                }
            }
        }

        // Step 3: Write O from smem -> gmem
        if constexpr (Use_TMA_O) {
            Tensor mO = params.tma_store_O.get_tma_tensor(params.shape_O)(_, _, bidh, bidb, split_idx);
            Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
            auto block_tma_O = params.tma_store_O.get_slice(_0{});
            Tensor tOgO = block_tma_O.partition_D(gO);  // (TMA, TMA_M, TMA_K)
            Tensor tOsO = block_tma_O.partition_S(sO); // (TMA, TMA_M, TMA_K)
            int warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
            if (warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1) {
                cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                  cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
#ifndef USE_PPU
                if (cute::elect_one_sync()) {
                    cute::copy(params.tma_store_O, tOsO, tOgO);
                    tma_store_arrive();
                    tma_store_wait<0>();
                    #pragma unroll
                    for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                        shared_storage.pipelines.barrier_O.arrive(cta_id);
                    }
                }
#endif
            }
        } else {  // Don't use TMA in Varlen case since we don't want to overwrite the output of another sequence
            if (!is_split) {
                Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});
                Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
                // if (thread_idx == 0) { printf("Before O write, m_block: %d, bidh: %d, bidb: %d, split_idx: %d, offset_o: %d, seqlen_o: %d, mO_addr = %p, addr diff = %d\n", m_block, bidh, bidb, split_idx, offset_o, seqlen_o, mO.data(), reinterpret_cast<int>(&mO(0)) - reinterpret_cast<int>(params.ptr_O)); }
                GmemTiledCopyO gmem_tiled_copy_O;
                auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
                Tensor tOsO = gmem_thr_copy_O.partition_S(sO);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
                // Tensor tOsO = gmem_thr_copy_O.partition_S(sO_pi);        // ((Atom,AtomNum),ATOM_M,ATOM_N)
                Tensor tOrO = make_fragment_like(tOsO);
#ifdef USE_PPU
                // compiler concerned adjustment : to avoid stack involved by memset(make_fragment_like), which is caused by unreasonable copy order in cute::copy.
                #pragma unroll
                for (int k = 0; k < size(tOrO); ++k) { tOrO(k) = tOsO(k); }
#else
                cute::copy(gmem_tiled_copy_O, tOsO, tOrO);
#endif
                if constexpr (ArchTag::kMinComputeCapability >= 90) {
                    cutlass::arch::fence_view_async_shared(); // ensure smem reads are done before next TMA to smem_v
                    #pragma unroll
                    for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                        shared_storage.pipelines.barrier_O.arrive(cta_id);
                    }
                }
                if constexpr (!PackGQA) {
                    // (BLK_M,BLK_K) -> (blk_m,blk_k)
                    Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
                    Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOsO)));
                    #pragma unroll
                    for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
                    Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
                    // Clear_OOB_K must be false since we don't want to write zeros to gmem
                    flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                        gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
                    );
                } else {
                    // If PackGQA, we split the work of compute O_ptr among threads in the same row
                    int m_block_epi = m_block;
                    int thread_idx_epi = thread_idx;
#ifdef USE_PPU
                    // Break prologue/epilogue CSE on FP8 SingleTile so PackGQA::store_O
                    // doesn't spill 3-4 address temps across the entire mainloop.
                    if constexpr (IsQsaFp8 && QsaConfig::SingleTile && !Split) {
                        asm volatile("" : "+r"(m_block_epi), "+r"(thread_idx_epi));
                    }
#endif
                    PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx_epi, seqlen_o, m_block_epi);
                }
            } else if constexpr (Split) {
                Tensor mOpartial = make_tensor(make_gmem_ptr(params.ptr_O_partial + offset_o * get<0>(params.stride_O_partial)), params.shape_O_packed, params.stride_O_partial_packed)(_, _, bidh, !is_varlen ? bidb : 0, split_idx);
                Tensor gOpartial = local_tile(mOpartial, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
                // We already arrived on barrier_O earlier if !Use_smem
                if constexpr (Use_smem) {
                    if constexpr (ArchTag::kMinComputeCapability >= 90) {
                        #pragma unroll
                        for (uint32_t cta_id = 0; cta_id < size(ClusterShape{}); ++cta_id) {
                            shared_storage.pipelines.barrier_O.arrive(cta_id);
                        }
                    }
                }
                if constexpr (!PackGQA) {
#ifdef USE_PPU
                    static constexpr int kGmemElemsPerStoreDirect = ArchTag::kMinComputeCapability >= 89 ? 2 : 1;
                    cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<ArchTag::kMinComputeCapability >= 89 ? 128 : sizeof(ElementPartial) * 8>, ElementPartial> gmem_copy_direct;
#else
                    static constexpr int kGmemElemsPerStoreDirect = 2;
                    cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementPartial> gmem_copy_direct;
#endif
                    // Reshape acc from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
                    Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
                    Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
                    Tensor tOgO = thread_mma.partition_C(gOpartial);
                    Tensor tOgO_rowcol = make_tensor(tOgO.data(), flash::convert_layout_acc_rowcol(tOgO.layout()));
                    Tensor tOgO_copy = cute::tiled_divide(tOgO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});
                    Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);
                    #pragma unroll
                    for (int m = 0; m < size(taccOcO_row); ++m) {
                        if (get<0>(taccOcO_row(m)) < seqlen_o - m_block * kBlockM) {
                            #pragma unroll
                            for (int k = 0; k < size(taccOcO_col) / kGmemElemsPerStoreDirect; ++k) {
                                if (get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect)) < get<1>(params.shape_O)) {
                                    cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), tOgO_copy(_, m, k));
                                }
                            }
                        }
                    }
                } else {
#ifdef USE_PPU
                    if constexpr (Mtp5Direct) {
                        // One warp owns the 16 heads of one token. FP32
                        // partials are contiguous and aligned for float4.
                        static_assert(kHeadDimV == 128 && NumEpilogueThreads == 160 && QsaConfig::Group == 16);
                        if (thread_idx / 32 >= seqlen_o) { return; }
                        auto rc = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
                        #pragma unroll
                        for (int m = 0; m < 2; ++m) {
                            int const head = (thread_idx % 32) / 4 + m * 8;
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                int const col = j * 16 + (thread_idx % 4) * 4;
                                auto* dst = &mOpartial(make_coord(head, thread_idx / 32), col);
                                *reinterpret_cast<float4*>(dst) = make_float4(
                                    rc(m, 4*j), rc(m, 4*j+1), rc(m, 4*j+2), rc(m, 4*j+3));
                            }
                        }
                    } else
#endif
                    {
                        PackGQApartial_t::store_O_direct(mOpartial, tOrO, tiled_mma, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
                    }
                }
            }
        }
    }

    CUTLASS_DEVICE void
    store_tail() {
        // Don't need to do tma_store_wait<0>() here since we already did in @store
    }

    // Write 0 to output and -inf to LSE
    CUTLASS_DEVICE void
    store_zero(
#ifdef FLASHATTENTION_QSA_FP8
         Params const& original,
#else
         Params const& params,
#endif  // FLASHATTENTION_QSA_FP8
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t, int32_t> const& block_coord
         ) {
#ifdef FLASHATTENTION_QSA_FP8
        auto const& params = output_part_params(original);
#endif  // FLASHATTENTION_QSA_FP8
        static constexpr int kBlockM = get<0>(TileShape_MNK_PV{});
        auto [m_block, bidh, bidb, split_idx] = block_coord;
        int num_splits = get<4>(params.shape_O_packed);
        if constexpr (Split && Varlen) {
            uint32_t num_splits_dynamic_u = reinterpret_cast<uint32_t const&>(split_idx) >> 16; // first 16 bits are for num_splits
            int num_splits_dynamic = reinterpret_cast<int&>(num_splits_dynamic_u);
            num_splits = num_splits_dynamic > 0 ? num_splits_dynamic : num_splits;
            split_idx &= 0x0000FFFF;  // Only use the lower 16 bits of split_idx
        }
        bool const is_split = !Split ? false : (!Varlen ? true : num_splits > 1);

        flash::SeqlenInfo<Varlen, kBlockM> seqlen_info{bidb, size<0>(params.shape_O), params.cu_seqlens, params.seqused};
        bool const is_varlen = Varlen && params.cu_seqlens;
        int offset_o = seqlen_info.offset;
        int seqlen_o = seqlen_info.seqlen;
        int qhead_per_khead = !PackGQA ? 1 : params.qhead_per_khead_divmod.divisor;
        Tensor mLSE = make_tensor(make_gmem_ptr((!is_split ? params.ptr_LSE : params.ptr_LSE_partial) + offset_o * get<0>(!is_split ? params.stride_LSE : params.stride_LSE_partial)),
                                  params.shape_LSE_packed,
                                  !is_split ? params.stride_LSE_packed : params.stride_LSE_partial_packed)(_, bidh, !is_varlen ? bidb : 0, !is_split ? 0 : split_idx);
        Tensor gLSE = local_tile(mLSE, Shape<Int<kBlockM>>{}, make_coord(m_block));

        static_assert(kBlockM <= NumEpilogueThreads);
        if (thread_idx < kBlockM) {
            const int row = m_block * kBlockM + thread_idx;
            if constexpr (!PackGQA) {
                if (row < seqlen_o) { mLSE(row) = -INFINITY; }
            } else if constexpr (Is_QSA && !QsaConfig::GroupPrefix) {
                if (m_block < seqlen_o && thread_idx < qhead_per_khead) {
                    mLSE(make_coord(make_coord(thread_idx, m_block))) = -INFINITY;
                }
            } else {
                if (row < seqlen_o * qhead_per_khead) {
                    int m_idx, h_idx;
                    m_idx = params.qhead_per_khead_divmod.divmod(h_idx, row);
                    // mLSE has shape ((qhead_per_khead, seqlen_q)) and it's unhappy with just 1 "make_coord"
                    mLSE(make_coord(make_coord(h_idx, m_idx))) = -INFINITY;
                }
            }
        }

        // If split, we don't have to write 0 to mOpartial if the mha_combine kernel is used,
        // since it will not use the value of O if LSE is -inf.
        if (!is_split) {
            Tensor mO = make_tensor(make_gmem_ptr(params.ptr_O + offset_o * get<0>(params.stride_O)), params.shape_O_packed, params.stride_O_packed)(_, _, bidh, !is_varlen ? bidb : 0, _0{});

            GmemTiledCopyO gmem_tiled_copy_O;
            auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
            Tensor tOcO = gmem_thr_copy_O.partition_D(cute::make_identity_tensor(select<0, 1>(TileShape_MNK_PV{})));
            if constexpr (!PackGQA) {
                Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
                #pragma unroll
                for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < get<1>(params.shape_O); }
                Tensor gO = local_tile(mO, select<0, 1>(TileShape_MNK_PV{}), make_coord(m_block, _0{}));  // (M, K)
                Tensor tOgO = gmem_thr_copy_O.partition_D(gO);
                Tensor tOrO = make_fragment_like(tOgO);
                cute::clear(tOrO);
                // Clear_OOB_K must be false since we don't want to write zeros to gmem
                flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                    gmem_tiled_copy_O, tOrO, tOgO, tOcO, tOpO, seqlen_o - m_block * kBlockM
                );
            } else {
                // If PackGQA, we split the work of compute O_ptr among threads in the same row
                using PackGQA_t = flash::PackGQAManager<get<0>(TileShape_MNK_PV{}), get<1>(TileShape_MNK_PV{}), NumEpilogueThreads, Element, Is_QSA && !QsaConfig::GroupPrefix
            , QsaConfig
            >;
                Tensor tOrO = make_tensor<Element>(make_shape(Shape<_1, Int<kGmemElemsPerStore>>{}, size<1>(tOcO), size<2>(tOcO)));
                cute::clear(tOrO);
                PackGQA_t::store_O(mO, tOrO, params.qhead_per_khead_divmod, thread_idx, seqlen_o, m_block);
            }
        }

    }

};

} // namespace flash
