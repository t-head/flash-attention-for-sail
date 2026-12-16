/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cutlass/cutlass.h"
#include "cutlass/barrier.h"
#include "cute/tensor.hpp"

#ifndef FLASHATTENTION_DISABLE_SM90
#include "cutlass/gemm/collective/builders/sm90_common.inl"
#endif

#include "seqlen.h"
#include "named_barrier.hpp"
#include "utils.h"


namespace flash {

using namespace cute;

// The mainloop CVT + swizzled smem load path leaves the dK/dV accumulators in a permuted register
// layout: swap(v1, m1) and swap(v2, n) relative to the baseline acc layout. Maps a fragment flat
// index (v + m*8 + n*32, with v < 8, m < 4, n < 2) to its baseline position.
CUTLASS_DEVICE int cvt_swzl_acc_permute_index(int i) {
    int const v = i & 7;
    int const m = (i >> 3) & 3;
    int const n = (i >> 5) & 1;
    int const dst_v = (v & 1) | (m & 2) | (n << 2);
    int const dst_m = (m & 1) | (((v >> 1) & 1) << 1);
    int const dst_n = (v >> 2) & 1;
    return dst_v + dst_m * 8 + dst_n * 32;
}

// hdim256 variant: acc layout ((_2,_2,_2),_4,_2) with flat index
// i = m0 + 2*m1 + 4*m2 + 8*n0 + 16*n1 + 32*k (print indices m = m0+2*m1+4*m2, n = n0+2*n1).
// Log comparison (256.log vs 256_baseline.log, dKV GEMM) shows the optimized layout is obtained
// from baseline by swapping the m1 and n1 bits, i.e. exchange bit1 <-> bit4 of the flat index
// (an involution, so the same formula inverts it).
CUTLASS_DEVICE int cvt_swzl_acc_permute_index_hdim256(int i) {
    return (i & ~0x12) | ((i & 0x02) << 3) | ((i & 0x10) >> 3);
}

template <class TileShape_MNK_, class Element_, class ArchTag_,
          int NumEpilogueThreads_, bool Varlen_, bool dKV_swapAB_, int AtomLayoutKdKV=1>
struct CollectiveEpilogueBwd {

    using TileShape_MNK = TileShape_MNK_;
    using Element = Element_;
    using ArchTag = ArchTag_;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool dKV_swapAB = dKV_swapAB_;
    static constexpr bool Use_TMA = !Varlen && ArchTag::kMinComputeCapability >= 90;

    static_assert(ArchTag::kMinComputeCapability >= 80);

#ifndef FLASHATTENTION_DISABLE_SM90
    using GmemTiledCopydKVTMA = cute::SM90_TMA_STORE;
#endif

    // These are for storing the output tensor without TMA (e.g., for setting output to zero)
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(get<2>(TileShape_MNK{}) % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});
    static constexpr int kGmemThreadsPerRow = cutlass::gcd(kHeadDim / kGmemElemsPerLoad, NumEpilogueThreads);
    static_assert(NumEpilogueThreads % kGmemThreadsPerRow == 0, "NumEpilogueThreads must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<NumEpilogueThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopydKV = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per store

    // The mainloop CVT + swizzled smem load fast path produces a permuted accumulator layout that
    // has to be undone here. It is only implemented for kHeadDim == 128 on compute capability >= 89.
    // Also requires kBlockN >= 128 (the CVT register permutation assumes 64 accum elements/thread).
    static constexpr int kBlockN = get<1>(TileShape_MNK{});
#if defined(USE_PPU) && USE_AIU
#ifndef FLASHATTENTION_D256_BWD
    // Must stay in sync with CollectiveMainloopBwdSm80::Use_CVT_SWZL_LD (kHeadDim == 256 excluded there).
#endif
    static constexpr bool Use_CVT_SWZL_LD = ArchTag::kMinComputeCapability >= 89 && (kHeadDim == 128) && (kBlockN >= 128);
#else
    static constexpr bool Use_CVT_SWZL_LD = false;
#endif

#ifndef FLASHATTENTION_DISABLE_SM90
    using SmemLayoutAtomdKVTMA = decltype(cutlass::gemm::collective::detail::ss_smem_selector<GMMA::Major::K, Element,
                                          // TODO: do we have to change this if dKV_swapAB is true?
                                          decltype(cute::get<1>(TileShape_MNK{})), Int<CUTE_STATIC_V(cute::get<2>(TileShape_MNK{})) / AtomLayoutKdKV>>());
    using SmemLayoutdKVTMA = decltype(tile_to_shape(SmemLayoutAtomdKVTMA{}, select<1, 2>(TileShape_MNK{})));
    using SmemLayoutdKVtTMA =
        decltype(cute::composition(SmemLayoutdKVTMA{},
                                   make_layout(make_shape(get<2>(TileShape_MNK{}), get<1>(TileShape_MNK{})),
                                               make_stride(decltype(get<1>(TileShape_MNK{})){}, _1{}))));
#endif

    // If we don't use TMA
    static constexpr int kBlockKSmem = kHeadDim % 64 == 0 ? 64 : (kHeadDim % 32 == 0 ? 32 : 16);
    static constexpr int kSwizzle = kBlockKSmem == 64 ? 3 : (kBlockKSmem == 32 ? 2 : 1);
    using SmemLayoutAtomdKVSTG =
        decltype(composition(Swizzle<kSwizzle, 3, 3>{},
                             Layout<Shape<Int<8>, Int<kBlockKSmem>>,
                             Stride<Int<kBlockKSmem>, _1>>{}));

#ifndef FLASHATTENTION_DISABLE_SM90
    using SmemLayoutAtomdKV = std::conditional_t<Use_TMA, SmemLayoutAtomdKVTMA, SmemLayoutAtomdKVSTG>;
#else
    using SmemLayoutAtomdKV = SmemLayoutAtomdKVSTG;
#endif
    using SmemLayoutdKV = decltype(tile_to_shape(SmemLayoutAtomdKV{}, select<1, 2>(TileShape_MNK{})));
    using SmemLayoutdKVt =
        decltype(cute::composition(SmemLayoutdKV{},
                                   make_layout(make_shape(get<2>(TileShape_MNK{}), get<1>(TileShape_MNK{})),
                                               make_stride(decltype(get<1>(TileShape_MNK{})){}, _1{}))));

    using SmemCopyAtomdKV = Copy_Atom<
#ifndef FLASHATTENTION_DISABLE_SM90
        std::conditional_t<
            ArchTag::kMinComputeCapability >= 90,
            std::conditional_t<!dKV_swapAB, cute::SM90_U32x4_STSM_N, cute::SM90_U16x8_STSM_T>,
            AutoVectorizingCopyWithAssumedAlignment<128>
        >,
#else
        AutoVectorizingCopyWithAssumedAlignment<128>,
#endif
        Element>;

    static constexpr size_t SmemAlignmentdKV = ArchTag::kMinComputeCapability >= 90 ? cutlass::detail::alignment_for_swizzle(SmemLayoutdKV{}) : 128;
    static_assert(SmemAlignmentdKV >= 128, "Require at least 128B alignment");

    struct CUTE_ALIGNAS(SmemAlignmentdKV) TensorStorage {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdKV>, SmemAlignmentdKV> smem_dk;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdKV>, SmemAlignmentdKV> smem_dv;
    };

    using ShapedKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen_k, d, head, batch)
    using StridedKV = cute::Stride<int64_t, _1, int64_t, int64_t>;

#ifndef FLASHATTENTION_DISABLE_SM90
    using TMA_dKV = std::conditional_t<
        Use_TMA,
        decltype(make_tma_copy(
            GmemTiledCopydKVTMA{},
            make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapedKV{}, StridedKV{}),
            SmemLayoutdKVTMA{},
            select<1, 2>(TileShape_MNK{}),
            _1{})),  // no mcast for dKV
        std::nullptr_t
        >;
#else
    using TMA_dKV = std::nullptr_t;
#endif

    // Host side kernel arguments
    struct Arguments {
        Element* ptr_dK;
        ShapedKV const shape_dK;
        StridedKV const stride_dK;
        Element* ptr_dV;
        ShapedKV const shape_dV;
        StridedKV const stride_dV;
        int const num_heads_q;
        // Kept in sync with CollectiveEpilogueBwdGQA: the launch template builds both
        // Arguments with the same initializer list. Only the GQA epilogue consumes it.
        int const num_batch;
        int* dk_semaphore;
        int* dv_semaphore;
        int const* cu_seqlens;
        int const* seqused;
    };

    // Device side kernel params
    struct Params {
        Element* ptr_dK;
        ShapedKV const shape_dK;
        StridedKV const stride_dK;
        Element* ptr_dV;
        ShapedKV const shape_dV;
        StridedKV const stride_dV;
        TMA_dKV tma_store_dK, tma_store_dV;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        Tensor mdK = make_tensor(make_gmem_ptr(args.ptr_dK), args.shape_dK, args.stride_dK);
        Tensor mdV = make_tensor(make_gmem_ptr(args.ptr_dV), args.shape_dV, args.stride_dV);
        TMA_dKV tma_store_dK = [&] {
#ifndef FLASHATTENTION_DISABLE_SM90
            if constexpr (Use_TMA) {
                return make_tma_copy(GmemTiledCopydKVTMA{}, mdK, SmemLayoutdKVTMA{}, select<1, 2>(TileShape_MNK{}), _1{}); // no mcast for dKV
            } else {
                return nullptr;
            }
#else
            return nullptr;
#endif
        }();
        TMA_dKV tma_store_dV = [&] {
#ifndef FLASHATTENTION_DISABLE_SM90
            if constexpr (Use_TMA) {
                return make_tma_copy(GmemTiledCopydKVTMA{}, mdV, SmemLayoutdKVTMA{}, select<1, 2>(TileShape_MNK{}), _1{}); // no mcast for dKV
            } else {
                return nullptr;
            }
#else
            return nullptr;
#endif
        }();
        return {args.ptr_dK, args.shape_dK, args.stride_dK, args.ptr_dV, args.shape_dV, args.stride_dV,
                tma_store_dK, tma_store_dV, args.cu_seqlens, args.seqused};
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
#ifndef FLASHATTENTION_DISABLE_SM90
        if constexpr (Use_TMA) {
            cute::prefetch_tma_descriptor(params.tma_store_dK.get_tma_descriptor());
            cute::prefetch_tma_descriptor(params.tma_store_dV.get_tma_descriptor());
        }
#endif
    }

    template <typename SharedStorage, typename FrgTensorO, typename TiledMma>
    CUTLASS_DEVICE void
    store(Params const& params,
          FrgTensorO const& tdKrdK,
          FrgTensorO const& tdVrdV,
          SharedStorage& shared_storage,
          TiledMma tiled_mma,
          int thread_idx,
          cute::tuple<int32_t, int32_t, int32_t> const& block_coord
          ) {

        auto [n_block, bidh, bidb] = block_coord;
        Tensor sdK = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_dk.data()), SmemLayoutdKV{}));
        Tensor sdV = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_dv.data()), SmemLayoutdKV{}));
        Tensor sdKt = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_dk.data()), SmemLayoutdKVt{}));
        Tensor sdVt = cute::as_position_independent_swizzle_tensor(make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_dv.data()), SmemLayoutdKVt{}));
        auto smem_tiled_copy_dKV = make_tiled_copy_C(SmemCopyAtomdKV{}, tiled_mma);
        auto smem_thr_copy_dKV = smem_tiled_copy_dKV.get_thread_slice(thread_idx);

        Tensor tdVrdV_out = make_tensor_like<Element>(tdVrdV);
        flash::convert_type_out(tdVrdV, tdVrdV_out);
        Tensor tdKrdK_out = make_tensor_like<Element>(tdKrdK);
        flash::convert_type_out(tdKrdK, tdKrdK_out);

        // Register permutation for CVT path: swap(v1, m1) and swap(v2, n)
        // Transforms QK.log acc layout to baseline acc layout
        if constexpr (Use_CVT_SWZL_LD) {
            // taccdKrdK / taccdVrdV layout after retile: (8, 4, 2) stride (1, 8, 32), flat = v + m*8 + n*32
            static_assert(CUTE_STATIC_V(size(tdVrdV_out)) == 64,
                          "The CVT register permutation assumes 64 accumulator elements per thread");
            auto permute_acc = [](auto& tensor) {
                Element tmp[64];
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < 64; i++) {
                    int const dst = (kHeadDim == 256) ? cvt_swzl_acc_permute_index_hdim256(i)
                                                      : cvt_swzl_acc_permute_index(i);
                    tmp[dst] = tensor(i);
                }
                CUTLASS_PRAGMA_UNROLL
                for (int i = 0; i < 64; i++) {
                    tensor(i) = tmp[i];
                }
            };
            permute_acc(tdVrdV_out);
            permute_acc(tdKrdK_out);
        }

        Tensor taccdKrdK = smem_thr_copy_dKV.retile_S(tdKrdK_out);        // ((Atom,AtomNum), MMA_M, MMA_N)
        Tensor taccdVrdV = smem_thr_copy_dKV.retile_S(tdVrdV_out);        // ((Atom,AtomNum), MMA_M, MMA_N)
        // if (blockIdx.x == 0 && threadIdx.x == 128) { print(smem_thr_copy_dKV); print(sdK); printf("\n"); print(sdKt); printf("\n"); }
        Tensor taccdKsdK = smem_thr_copy_dKV.partition_D(cute::conditional_return<!dKV_swapAB>(sdK, sdKt));     // ((Atom,AtomNum),PIPE_M,PIPE_N)
        Tensor taccdVsdV = smem_thr_copy_dKV.partition_D(cute::conditional_return<!dKV_swapAB>(sdV, sdVt));     // ((Atom,AtomNum),PIPE_M,PIPE_N)

        // Make sure all WGs have finished reading K and V
        flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        cute::copy(smem_tiled_copy_dKV, taccdVrdV, taccdVsdV);
        cute::copy(smem_tiled_copy_dKV, taccdKrdK, taccdKsdK);
        if constexpr (Use_TMA) {
            cutlass::arch::fence_view_async_shared(); // ensure smem writes are visible to TMA
            cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);

            Tensor mdK = params.tma_store_dK.get_tma_tensor(params.shape_dK);
            Tensor mdV = params.tma_store_dV.get_tma_tensor(params.shape_dV);
            Tensor gdK = local_tile(mdK(_, _, bidh, bidb), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (M, K)
            Tensor gdV = local_tile(mdV(_, _, bidh, bidb), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (M, K)
            auto block_tma_dK = params.tma_store_dK.get_slice(_0{});
            auto block_tma_dV = params.tma_store_dV.get_slice(_0{});
            Tensor tdKgdK = block_tma_dK.partition_D(gdK);  // (TMA, TMA_M, TMA_K)
            Tensor tdKsdK = block_tma_dK.partition_S(sdK); // (TMA, TMA_M, TMA_K)
            Tensor tdVgdV = block_tma_dV.partition_D(gdV);  // (TMA, TMA_M, TMA_K)
            Tensor tdVsdV = block_tma_dV.partition_S(sdV); // (TMA, TMA_M, TMA_K)
            int warp_idx_sync = __shfl_sync(0xffffffff, thread_idx / cutlass::NumThreadsPerWarp, 0);
            if (warp_idx_sync == NumEpilogueThreads / cutlass::NumThreadsPerWarp - 1) {
                cutlass::arch::NamedBarrier::sync(NumEpilogueThreads + cutlass::NumThreadsPerWarp,
                                                cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
// for build with ppu
#ifndef USE_PPU
                if (cute::elect_one_sync()) {
                    cute::copy(params.tma_store_dV, tdVsdV, tdVgdV);
                    cute::copy(params.tma_store_dK, tdKsdK, tdKgdK);
                    tma_store_arrive();
                }
#endif
            }
#ifndef USE_PPU
            tma_store_wait<0>();
            // // Tell warp 0 that smem_k and smem_v are ready
            // cutlass::arch::NamedBarrier::arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(BwdNamedBarriers::KVEmpty) /*id*/);
#endif
        } else {
            flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            static constexpr int kBlockN = get<1>(TileShape_MNK{});
            flash::SeqlenInfo<Varlen, kBlockN> seqlen_info{bidb, size<0>(params.shape_dK), params.cu_seqlens, params.seqused};
            bool const is_varlen = Varlen && params.cu_seqlens;
            Tensor mdK = make_tensor(make_gmem_ptr(params.ptr_dK), params.shape_dK, params.stride_dK)(_, _, bidh, !is_varlen ? bidb : 0);
            Tensor gdK = local_tile(cute::domain_offset(make_coord(seqlen_info.offset, _0{}), mdK), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (M, K)
            Tensor mdV = make_tensor(make_gmem_ptr(params.ptr_dV), params.shape_dV, params.stride_dV)(_, _, bidh, !is_varlen ? bidb : 0);
            Tensor gdV = local_tile(cute::domain_offset(make_coord(seqlen_info.offset, _0{}), mdV), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (M, K)

            GmemTiledCopydKV gmem_tiled_copy_dKV;
            auto gmem_thr_copy_dKV = gmem_tiled_copy_dKV.get_thread_slice(thread_idx);
            // For hdim256 CVT path: the smem data has headdim columns permuted by bit3<->bit6.
            // Fix by reading from the permuted smem position (partition_S with partner_tid)
            // so that correct data is delivered to each thread for the standard gmem write.
            auto gmem_thr_copy_dKV_src = [&]() {
                if constexpr (Use_CVT_SWZL_LD && kHeadDim == 256) {
                    int partner_tid = (thread_idx & ~0x09) | ((thread_idx & 0x01) << 3) | ((thread_idx & 0x08) >> 3);
                    return gmem_tiled_copy_dKV.get_thread_slice(partner_tid);
                } else {
                    return gmem_tiled_copy_dKV.get_thread_slice(thread_idx);
                }
            }();
            Tensor tdKVgdV = gmem_thr_copy_dKV.partition_D(gdV);
            Tensor tdKVsdV = gmem_thr_copy_dKV_src.partition_S(sdV); // (TMA, TMA_M, TMA_K)
            Tensor tdKVgdK = gmem_thr_copy_dKV.partition_D(gdK);
            Tensor tdKVsdK = gmem_thr_copy_dKV_src.partition_S(sdK); // (TMA, TMA_M, TMA_K)
            Tensor tdKVrdV = make_fragment_like(tdKVgdV);
            Tensor tdKVrdK = make_fragment_like(tdKVgdK);
            Tensor cdKV = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));  // (BLK_N,BLK_K) -> (blk_n,blk_k)
            // Repeat the partitioning with identity layouts
            Tensor tdKVcdKV = gmem_thr_copy_dKV.partition_D(cdKV);
            Tensor tdKVpdV = make_tensor<bool>(make_shape(size<2>(tdKVgdV)));
            Tensor tdKVpdK = make_tensor<bool>(make_shape(size<2>(tdKVgdK)));
            #pragma unroll
            for (int k = 0; k < size(tdKVpdV); ++k) { tdKVpdV(k) = get<1>(tdKVcdKV(_0{}, _0{}, k)) < get<1>(params.shape_dV); }
            #pragma unroll
            for (int k = 0; k < size(tdKVpdK); ++k) { tdKVpdK(k) = get<1>(tdKVcdKV(_0{}, _0{}, k)) < get<1>(params.shape_dK); }
            // Need to check OOB when reading from smem if kBlockN isn't evenly tiled
            static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(size<0>(GmemLayoutAtom{})) == 0;
            flash::copy</*Is_even_MN=*/EvenN, /*Is_even_K=*/true, /*Clear_OOB_MN=*/false>(
                gmem_tiled_copy_dKV, tdKVsdV, tdKVrdV, tdKVcdKV, tdKVpdV, kBlockN);
            flash::copy</*Is_even_MN=*/EvenN, /*Is_even_K=*/true, /*Clear_OOB_MN=*/false>(
                gmem_tiled_copy_dKV, tdKVsdK, tdKVrdK, tdKVcdKV, tdKVpdK, kBlockN);
            // // Tell warp 0 that smem_k and smem_v are ready
            // cutlass::arch::fence_view_async_shared(); // ensure smem reads are done before next TMA to smem_k/v
            // flash::named_barrier_arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(BwdNamedBarriers::KVEmpty) /*id*/);
            // Construct identity layout for gdKV
            // Clear_OOB_K must be false since we don't want to write zeros to gmem
            flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                gmem_tiled_copy_dKV, tdKVrdV, tdKVgdV, tdKVcdKV, tdKVpdV, std::min(seqlen_info.seqlen - n_block * kBlockN, kBlockN)
            );
            flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
                gmem_tiled_copy_dKV, tdKVrdK, tdKVgdK, tdKVcdKV, tdKVpdK, std::min(seqlen_info.seqlen - n_block * kBlockN, kBlockN)
            );
        }
    }

    CUTLASS_DEVICE void
    store_tail() {
        // if constexpr (Use_TMA) { tma_store_wait<0>(); }
    }

    // Write 0 to dK and dV
    CUTLASS_DEVICE void
    store_zero(
         Params const& params,
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t> const& block_coord
         ) {
        static constexpr int kBlockN = get<1>(TileShape_MNK{});
        auto [n_block, bidh, bidb] = block_coord;
        flash::SeqlenInfo<Varlen, kBlockN> seqlen_info{bidb, size<0>(params.shape_dK), params.cu_seqlens, params.seqused};
        bool const is_varlen = Varlen && params.cu_seqlens;
        Tensor mdK = make_tensor(make_gmem_ptr(params.ptr_dK), params.shape_dK, params.stride_dK)(_, _, bidh, !is_varlen ? bidb : 0);
        Tensor gdK = local_tile(cute::domain_offset(make_coord(seqlen_info.offset, _0{}), mdK), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (M, K)
        Tensor mdV = make_tensor(make_gmem_ptr(params.ptr_dV), params.shape_dV, params.stride_dV)(_, _, bidh, !is_varlen ? bidb : 0);
        Tensor gdV = local_tile(cute::domain_offset(make_coord(seqlen_info.offset, _0{}), mdV), select<1, 2>(TileShape_MNK{}), make_coord(n_block, _0{}));  // (M, K)

        GmemTiledCopydKV gmem_tiled_copy_dKV;
        auto gmem_thr_copy_dKV = gmem_tiled_copy_dKV.get_thread_slice(thread_idx);
        Tensor tdKVgdK = gmem_thr_copy_dKV.partition_D(gdK);
        Tensor tdKVgdV = gmem_thr_copy_dKV.partition_D(gdV);
        Tensor tdKVrdKV = make_fragment_like(tdKVgdK);
        clear(tdKVrdKV);
        // Construct identity layout for gdKV
        Tensor cdKV = cute::make_identity_tensor(select<1, 2>(TileShape_MNK{}));  // (BLK_M,BLK_K) -> (blk_m,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tdKVcdKV = gmem_thr_copy_dKV.partition_D(cdKV);
        Tensor tdKVpdK = make_tensor<bool>(make_shape(size<2>(tdKVgdK)));
        Tensor tdKVpdV = make_tensor<bool>(make_shape(size<2>(tdKVgdV)));
        #pragma unroll
        for (int k = 0; k < size(tdKVpdK); ++k) { tdKVpdK(k) = get<1>(tdKVcdKV(_0{}, _0{}, k)) < get<1>(params.shape_dK); }
        #pragma unroll
        for (int k = 0; k < size(tdKVpdV); ++k) { tdKVpdV(k) = get<1>(tdKVcdKV(_0{}, _0{}, k)) < get<1>(params.shape_dV); }
        // Clear_OOB_K must be false since we don't want to write zeros to gmem
        flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_dKV, tdKVrdKV, tdKVgdK, tdKVcdKV, tdKVpdK, seqlen_info.seqlen - n_block * kBlockN
        );
        flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_dKV, tdKVrdKV, tdKVgdV, tdKVcdKV, tdKVpdV, seqlen_info.seqlen - n_block * kBlockN
        );
    }

};

#ifdef FLASHATTENTION_D256_BWD
namespace d256_bwd {
#endif

template <class TileShape_MNK_, class ElementAccum, class ArchTag_,
#ifdef FLASHATTENTION_D256_BWD
          int NumEpilogueThreads_, bool Varlen_, bool Deterministic, bool D256Cvt=false,
          bool UniqueKVOwner=false, bool LocalKVAccum=true, bool LocalDkvOrder=false>
#else
          int NumEpilogueThreads_, bool Varlen_, bool Deterministic>
#endif
struct CollectiveEpilogueBwdGQA {

    using TileShape_MNK = TileShape_MNK_;
    using Element = ElementAccum;
    using ArchTag = ArchTag_;
    static constexpr int NumEpilogueThreads = NumEpilogueThreads_;
    static constexpr bool Varlen = Varlen_;
    static constexpr bool Use_TMA = ArchTag::kMinComputeCapability >= 90;
#ifndef FLASHATTENTION_D256_BWD
    static constexpr bool LocalDkvOrder = false;
#endif

    static_assert(ArchTag::kMinComputeCapability >= 80);

    static constexpr int kBlockN = get<1>(TileShape_MNK{});
    static constexpr int kHeadDim = get<2>(TileShape_MNK{});

    // Same CVT fast path condition as the mainloop / non-GQA epilogue: the dK/dV accumulators
    // come back in the permuted CVT register layout and have to be un-permuted before the
    // (baseline layout) r2g partitioning is used to write dKaccum / dVaccum.
    // Also requires kBlockN >= 128 (the CVT register permutation assumes 64 accum elements/thread).
#if defined(USE_PPU) && USE_AIU
#ifdef FLASHATTENTION_D256_BWD
    // The launch selects D256Cvt from the mainloop to use the matching dKV layout.
    static constexpr bool Use_CVT_SWZL_LD = ArchTag::kMinComputeCapability >= 89 && (kHeadDim == 128 || D256Cvt) && (kBlockN >= 128);
#else
    // Must stay in sync with CollectiveMainloopBwdSm80::Use_CVT_SWZL_LD (kHeadDim == 256 excluded there).
    static constexpr bool Use_CVT_SWZL_LD = ArchTag::kMinComputeCapability >= 89 && (kHeadDim == 128) && (kBlockN >= 128);
#endif
#else
    static constexpr bool Use_CVT_SWZL_LD = false;
#endif
    static_assert(NumEpilogueThreads % cutlass::NumThreadsPerWarp == 0, "NumEpilogueThreads must be a multiple of NumThreadsPerWarp");
    static constexpr int NumWarpGroups = NumEpilogueThreads / cutlass::NumThreadsPerWarpGroup;
    // Thread layout, 256 or 384 threads per row
    // We split into NumWarpGroups so that we can use the same postprocessing kernel as dQ
    using R2SLayoutAtomdKVaccum = Layout<Shape<Int<cutlass::NumThreadsPerWarpGroup>, Int<NumWarpGroups>>>;
    using R2STiledCopydKVaccum = decltype(make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementAccum>{}, R2SLayoutAtomdKVaccum{},
                                                         Layout<Shape < _4>>{}));  // Val layout, 4 vals per store
    // For Sm80
    using R2GLayoutAtomdKVaccum = Layout<Shape<Int<NumEpilogueThreads>>>;
    using R2GTiledCopydKVaccum = decltype(make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementAccum>{}, R2GLayoutAtomdKVaccum{},
                                                         Layout<Shape < _1>>{}));  // Val layout, 1 vals per store

    using SmemLayoutdKVaccum = Layout<Shape<Int<kBlockN * kHeadDim / NumWarpGroups>, Int<NumWarpGroups>>>;
    using SmemLayoutdKVaccumFlat = Layout<Shape<Int<kBlockN * kHeadDim>>>;

    // Strangely without this SmemAlignment, the total smem for hdim 128 (80 x 128) is 228KB even though we
    // only need 227KB. We use the same alignment as the non-GQA epilogue to avoid this issue.
    static constexpr int SmemAlignment = kHeadDim % 64 == 0 ? 1024 : (kHeadDim % 32 == 0 ? 512 : 256);
    struct CUTE_ALIGNAS(SmemAlignment) TensorStorageTMA {
        cute::array_aligned<ElementAccum, cute::cosize_v<SmemLayoutdKVaccum>, SmemAlignment> smem_dkv;
    };
    struct TensorStorageSTG {
        cute::array<ElementAccum, 0> smem_dkv;
    };
    using TensorStorage = std::conditional_t<Use_TMA, TensorStorageTMA, TensorStorageSTG>;

    using ShapedKV = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen_k_rounded * d, head, batch)
    using StridedKV = cute::Stride<_1, int64_t, int64_t>;

    // Host side kernel arguments
    struct Arguments {
        ElementAccum* ptr_dKaccum;
        ShapedKV const shape_dKaccum;
        StridedKV const stride_dKaccum;
        ElementAccum* ptr_dVaccum;
        ShapedKV const shape_dVaccum;
        StridedKV const stride_dVaccum;
        int num_heads_q;
        // Number of sequences. The dk/dv semaphores are laid out as
        // (num_n_blocks, num_batch, num_heads_kv), so this has to be the real batch count even
        // for varlen, where shape_dKaccum's batch dim is collapsed to 1.
        int num_batch;
        int* dk_semaphore;
        int* dv_semaphore;
        int const* cu_seqlens;
        int const* seqused;
    };

    // Device side kernel params
    struct Params {
        ElementAccum* ptr_dKaccum;
        ShapedKV const shape_dKaccum;
        StridedKV const stride_dKaccum;
        ElementAccum* ptr_dVaccum;
        ShapedKV const shape_dVaccum;
        StridedKV const stride_dVaccum;
        cutlass::FastDivmod qhead_per_khead_divmod;
        int num_batch;
        int* dk_semaphore;
        int* dv_semaphore;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
#ifdef FLASHATTENTION_D256_BWD
        struct NoKVAccumulation {};
        [[no_unique_address]] std::conditional_t<UniqueKVOwner && !LocalKVAccum, bool, NoKVAccumulation> accumulate_kv{};
#endif
    };

    static Params
    to_underlying_arguments(Arguments const& args) {
        if constexpr (Deterministic) {
            assert(args.dk_semaphore != nullptr);
            assert(args.dv_semaphore != nullptr);
        }
        return {args.ptr_dKaccum, args.shape_dKaccum, args.stride_dKaccum, args.ptr_dVaccum, args.shape_dVaccum, args.stride_dVaccum,
                cutlass::FastDivmod(cute::ceil_div(args.num_heads_q, get<1>(args.shape_dKaccum))),
                args.num_batch,
                args.dk_semaphore, args.dv_semaphore,
                args.cu_seqlens, args.seqused};
    }

    /// Issue Tma Descriptor Prefetch -- ideally from a single thread for best performance
    CUTLASS_DEVICE
    static void prefetch_tma_descriptors(Params const& params) {
    }

    template <typename SharedStorage, typename FrgTensorO, typename TiledMma>
    CUTLASS_DEVICE void
    store(Params const& params,
          FrgTensorO const& tdKrdK,
          FrgTensorO const& tdVrdV,
          SharedStorage& shared_storage,
          TiledMma tiled_mma,
          int thread_idx,
          cute::tuple<int32_t, int32_t, int32_t> const& block_coord
          ) {

        auto [n_block, bidh, bidb] = block_coord;
        int bidh_idx_in_group;
        int bidh_kv = params.qhead_per_khead_divmod.divmod(bidh_idx_in_group, bidh);
        Tensor sdKV = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_dkv.data()), SmemLayoutdKVaccum{});
        Tensor sdKV_flat = make_tensor(make_smem_ptr(shared_storage.tensors.epilogue.smem_dkv.data()), SmemLayoutdKVaccumFlat{});
        static constexpr int dKV_TMA_num_bytes = CUTE_STATIC_V(size(sdKV_flat)) * sizeof(ElementAccum);

        flash::SeqlenInfo<Varlen, kBlockN> seqlen_info{bidb, size<0>(params.shape_dKaccum), params.cu_seqlens, params.seqused};
        bool const is_varlen = Varlen && params.cu_seqlens;
        Tensor mdKaccum = make_tensor(make_gmem_ptr(params.ptr_dKaccum), params.shape_dKaccum, params.stride_dKaccum)(_, bidh_kv, !is_varlen ? bidb : 0);
        Tensor mdVaccum = make_tensor(make_gmem_ptr(params.ptr_dVaccum), params.shape_dVaccum, params.stride_dVaccum)(_, bidh_kv, !is_varlen ? bidb : 0);
        int const accum_offset =
#ifdef FLASHATTENTION_D256_BWD
            UniqueKVOwner && LocalKVAccum ? 0 :
#endif
            seqlen_info.offset_padded;
        Tensor gdKaccum = local_tile(domain_offset(make_coord(accum_offset * kHeadDim), mdKaccum), Shape<Int<kBlockN * kHeadDim>>{}, make_coord(n_block));  // (M * K)
        Tensor gdVaccum = local_tile(domain_offset(make_coord(accum_offset * kHeadDim), mdVaccum), Shape<Int<kBlockN * kHeadDim>>{}, make_coord(n_block));  // (M * K)

        R2STiledCopydKVaccum r2s_tiled_copy_dKVaccum;
        auto r2s_thr_copy_dKVaccum = r2s_tiled_copy_dKVaccum.get_thread_slice(thread_idx);
        Tensor tdKVsdKVaccum = r2s_thr_copy_dKVaccum.partition_D(sdKV);

        // Only used if !Use_TMA
        R2GTiledCopydKVaccum r2g_tiled_copy_dKVaccum;
        auto r2g_thr_copy_dKVaccum = r2g_tiled_copy_dKVaccum.get_thread_slice(thread_idx);

        // Make sure all WGs have finished reading K and V, otherwise we get racy dQ
        // because smem_q could be changed.
        if constexpr (!LocalDkvOrder) {
            flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
        }
        if constexpr (Use_TMA) {
            Tensor taccdKVrdV = r2s_thr_copy_dKVaccum.retile_S(tdVrdV); // ((Atom,AtomNum), MMA_M, MMA_N)
            cute::copy(r2s_tiled_copy_dKVaccum, taccdKVrdV, tdKVsdKVaccum);
        }

#ifdef FLASHATTENTION_D256_BWD
        auto store_dkv = [&](auto& output, auto const& values) {
            auto publish = [&](auto add) {
                #pragma unroll
                for (int i = 0; i < size(values); ++i) {
                    int const dst = !Use_CVT_SWZL_LD ? i
                        : (kHeadDim == 256) ? cvt_swzl_acc_permute_index_hdim256(i)
                                           : cvt_swzl_acc_permute_index(i);
                    if constexpr (UniqueKVOwner && !decltype(add)::value) { output(dst) = values(i); }
                    else { atomicAdd(&output(dst), values(i)); }
                }
            };
            if constexpr (UniqueKVOwner && !LocalKVAccum) {
                if (bidh == 0 && params.accumulate_kv) {
                    publish(cute::true_type{});
                    return;
                }
            }
            publish(cute::false_type{});
        };
#endif

        int const num_batch = params.num_batch;
        int const num_head_kv = get<1>(params.shape_dKaccum);
        int *lock_ptr = !Deterministic ? nullptr : params.dv_semaphore + bidb * num_head_kv + bidh_kv;
        // SyncwarpSync propagates the wait inside a warp only, so the lane index (not the
        // CTA-wide thread index) has to be passed or warps 1..N run ahead of the release.
        using Barrier = cutlass::GenericBarrier<cutlass::detail::SyncwarpSync>;
        int const lane_idx = thread_idx % cutlass::NumThreadsPerWarp;
        int const lock_index = n_block * num_batch * num_head_kv;
        auto wait_dkv = [&] {
            if constexpr (LocalDkvOrder) {
                if (bidh_idx_in_group > 0) {
                    cutlass::GenericBarrier<cutlass::detail::SyncthreadsSync>::wait_eq(
                        lock_ptr, thread_idx, lock_index, bidh_idx_in_group);
                }
            } else {
                Barrier::wait_eq(lock_ptr, lane_idx, lock_index, bidh_idx_in_group);
            }
        };
        auto arrive_dkv = [&] {
            if constexpr (LocalDkvOrder) {
                if (bidh_idx_in_group + 1 >= params.qhead_per_khead_divmod.divisor) { return; }
            }
            // Every warp has issued its additions before publishing the next head's turn.
            flash::named_barrier_sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
            if constexpr (LocalDkvOrder) {
                if (thread_idx == 0) {
                    asm volatile ("ppu.fence.acq_rel.gpu;\n" ::: "memory");
                    asm volatile ("ppu.st.relaxed.gpu.b32 [%0], %1;\n"
                                  :: "l"(lock_ptr + lock_index), "r"(bidh_idx_in_group + 1) : "memory");
                }
            } else
#endif
            if (thread_idx < cutlass::NumThreadsPerWarp) {
                Barrier::arrive_inc(lock_ptr, lane_idx, lock_index);
            }
        };

        // if (thread_idx == 0) { printf("blockIdx.x = %d, blockIdx.y = %d, blockIdx.z = %d, bidb = %d, bidh_kv = %d, lock_ptr = %p, dv_semaphore = %p, num_batch = %d, num_head_kv = %d, n_block = %d, bihd_idx_in_group = %d\n", blockIdx.x, blockIdx.y, blockIdx.z, bidb, bidh_kv, lock_ptr, params.dv_semaphore, num_batch, num_head_kv, n_block, bidh_idx_in_group);}

        if constexpr (Deterministic) {
            wait_dkv();
        }
        // if (thread_idx == 0) { printf("After barrier blockIdx.x = %d, blockIdx.y = %d, blockIdx.z = %d, bidb = %d, bidh_kv = %d, lock_ptr = %p, dv_semaphore = %p\n", blockIdx.x, blockIdx.y, blockIdx.z, bidb, bidh_kv, lock_ptr, params.dv_semaphore);}
#ifndef FLASHATTENTION_DISABLE_SM90
        if constexpr (Use_TMA) {
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier::sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            if (thread_idx == 0) {
                SM90_BULK_REDUCE_ADD::copy(raw_pointer_cast(sdKV_flat.data()), raw_pointer_cast(gdVaccum.data()), dKV_TMA_num_bytes, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_LAST));
                tma_store_arrive();
                tma_store_wait<0>();
            }
        } else {
#endif
            // dVaccum has to be written in the same fragment-major order that
            // FlashAttnBwdPostprocessConvertdQ reads it back in (flat = thread_idx + j * NumEpilogueThreads),
            // so go through the r2g partitioning instead of computing row-major (row, col) positions.
            // On the CVT path only the *register* order is fixed up here; the residual headdim
            // bit3<->bit6 column permutation is left in dVaccum and undone by PostprocessKerneldKV
            // (Defer_CVT_HeaddimSwap).  Redirecting the atomicAdd to another thread's slice does not
            // work: this r2g copy is a flat 1D layout over the fragment-major buffer, where thread bits
            // index the fragment, not the headdim column.
            Tensor tdVrdV_atomic = r2g_thr_copy_dKVaccum.retile_S(tdVrdV);
            Tensor tdVgdV_atomic = r2g_thr_copy_dKVaccum.partition_D(gdVaccum);
            static_assert(CUTE_STATIC_V(size(tdVrdV_atomic)) == CUTE_STATIC_V(size(tdVgdV_atomic)));
            static_assert(!Use_CVT_SWZL_LD || CUTE_STATIC_V(size(tdVrdV_atomic)) == 64,
                          "The CVT register permutation assumes 64 accumulator elements per thread");
#ifdef FLASHATTENTION_D256_BWD
            store_dkv(tdVgdV_atomic, tdVrdV_atomic);
#else
            #pragma unroll
            for (int i = 0; i < size(tdVrdV_atomic); ++i) {
                int const dst = !Use_CVT_SWZL_LD ? i
                              : (kHeadDim == 256) ? cvt_swzl_acc_permute_index_hdim256(i)
                              : cvt_swzl_acc_permute_index(i);
                atomicAdd(&tdVgdV_atomic(dst), tdVrdV_atomic(i));
            }
#endif
#ifndef FLASHATTENTION_DISABLE_SM90
        }
#endif
        if constexpr (Deterministic) {
            arrive_dkv();
        }

        if constexpr (Use_TMA) {
            cutlass::arch::NamedBarrier::sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            Tensor taccdKVrdK = r2s_thr_copy_dKVaccum.retile_S(tdKrdK); // ((Atom,AtomNum), MMA_M, MMA_N)
            cute::copy(r2s_tiled_copy_dKVaccum, taccdKVrdK, tdKVsdKVaccum);
        }
        lock_ptr = !Deterministic ? nullptr : params.dk_semaphore + bidb * num_head_kv + bidh_kv;
        // if (thread_idx == 0) { printf("blockIdx.x = %d, blockIdx.y = %d, blockIdx.z = %d, bidb = %d, bidh_kv = %d, lock_ptr = %p, dk_semaphore = %p, num_batch = %d, num_head_kv = %d, n_block = %d, bihd_idx_in_group = %d\n", blockIdx.x, blockIdx.y, blockIdx.z, bidb, bidh_kv, lock_ptr, params.dk_semaphore, num_batch, num_head_kv, n_block, bidh_idx_in_group);}

        if constexpr (Deterministic) {
            wait_dkv();
        }
        // if (thread_idx == 0) { printf("After barrier blockIdx.x = %d, blockIdx.y = %d, blockIdx.z = %d, bidb = %d, bidh_kv = %d, lock_ptr = %p, dk_semaphore = %p\n", blockIdx.x, blockIdx.y, blockIdx.z, bidb, bidh_kv, lock_ptr, params.dk_semaphore);}
#ifndef FLASHATTENTION_DISABLE_SM90
        if constexpr (Use_TMA) {
            cutlass::arch::fence_view_async_shared();
            cutlass::arch::NamedBarrier::sync(NumEpilogueThreads, cutlass::arch::ReservedNamedBarriers::EpilogueBarrier);
            if (thread_idx == 0) {
                SM90_BULK_REDUCE_ADD::copy(raw_pointer_cast(sdKV_flat.data()), raw_pointer_cast(gdKaccum.data()), dKV_TMA_num_bytes, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_LAST));
                tma_store_arrive();
                tma_store_wait<0>();
            }
        } else {
#endif
            // Same fragment-major order requirement as dVaccum above; the residual headdim
            // bit3<->bit6 permutation is likewise undone in PostprocessKerneldKV.
            Tensor tdKrdK_atomic = r2g_thr_copy_dKVaccum.retile_S(tdKrdK);
            Tensor tdKgdK_atomic = r2g_thr_copy_dKVaccum.partition_D(gdKaccum);
            static_assert(CUTE_STATIC_V(size(tdKrdK_atomic)) == CUTE_STATIC_V(size(tdKgdK_atomic)));
#ifdef FLASHATTENTION_D256_BWD
            store_dkv(tdKgdK_atomic, tdKrdK_atomic);
#else
            #pragma unroll
            for (int i = 0; i < size(tdKrdK_atomic); ++i) {
                int const dst = !Use_CVT_SWZL_LD ? i
                              : (kHeadDim == 256) ? cvt_swzl_acc_permute_index_hdim256(i)
                              : cvt_swzl_acc_permute_index(i);
                atomicAdd(&tdKgdK_atomic(dst), tdKrdK_atomic(i));
            }
#endif
#ifndef FLASHATTENTION_DISABLE_SM90
        }
#endif
        if constexpr (Deterministic) {
            arrive_dkv();
        }
        // // Tell warp 0 that smem_k and smem_v are ready
        // flash::named_barrier_arrive(NumEpilogueThreads + cutlass::NumThreadsPerWarp, static_cast<uint32_t>(BwdNamedBarriers::KVEmpty) /*id*/);
    }

    CUTLASS_DEVICE void
    store_tail() {
    }

    // Write 0 to dK and dV
    CUTLASS_DEVICE void
    store_zero(
         Params const& params,
         int thread_idx,
         cute::tuple<int32_t, int32_t, int32_t> const& block_coord
         ) {
        // Don't need to do anything since dKaccum and dVaccum are already zero-initialized
    }

};

#ifdef FLASHATTENTION_D256_BWD
template <class Output, int GroupSize>
struct CollectiveEpilogueBwdGQAGroup {
    static_assert(GroupSize == 2 || GroupSize == 4);
    using Element = typename Output::Element;
    using TensorStorage = typename Output::TensorStorage;
    static constexpr int NumEpilogueThreads = Output::NumEpilogueThreads;
    static constexpr bool Varlen = false;
    static constexpr bool Use_CVT_SWZL_LD = Output::Use_CVT_SWZL_LD;
    static constexpr int TileElements = Output::kBlockN * Output::kHeadDim;
    static_assert(!Output::Varlen && !Output::Use_TMA);

    struct Arguments {
        typename Output::Arguments output;
        float* first_dk;
        float* first_dv;
        int* ready;
        int64_t elements_per_head;
        int kv_heads;
    };

    struct Params {
        typename Output::Params output;
        float* first_dk;
        float* first_dv;
        int* ready;
        int64_t elements_per_head;
        int kv_heads;
    };

    static Params to_underlying_arguments(Arguments const& args) {
        return {Output::to_underlying_arguments(args.output), args.first_dk, args.first_dv,
                args.ready, args.elements_per_head, args.kv_heads};
    }

    CUTLASS_DEVICE static void prefetch_tma_descriptors(Params const&) {}

    template <class SharedStorage, class Fragment, class TiledMma>
    CUTLASS_DEVICE void store(Params const& params, Fragment& dk, Fragment& dv,
                              SharedStorage& shared_storage, TiledMma tiled_mma, int thread_idx,
                              cute::tuple<int32_t, int32_t, int32_t> const& coord) {
        auto [n_block, q_head, batch] = coord;
        int const kv_head = q_head / GroupSize;
        int const rank = GroupSize == 2 ? (q_head & 1) : q_head % GroupSize;
        int64_t const offset = kv_head * params.elements_per_head + int64_t(n_block) * TileElements;
        auto* const first_k = reinterpret_cast<float4*>(params.first_dk + offset) + thread_idx;
        auto* const first_v = reinterpret_cast<float4*>(params.first_dv + offset) + thread_idx;
        int* const ready = params.ready + int64_t(n_block) * params.kv_heads + kv_head;
        static_assert(CUTE_STATIC_V(size(dk)) * NumEpilogueThreads == TileElements);

        // The first addition starts from +0, matching the zero-initialized atomics.
        auto accumulate = [&](int previous) {
            using Barrier = cutlass::GenericBarrier<cutlass::detail::SyncthreadsSync>;
            Barrier::wait_eq(ready, thread_idx, 0, previous);
            auto reduce = [&](float4 const* tile, Fragment& values) {
                #pragma unroll
                for (int group = 0; group < size(values) / 4; ++group) {
                    auto const first = tile[group * NumEpilogueThreads];
                    int const i = group * 4;
                    values(i  ) = __fadd_rn((previous == 1 ? __fadd_rn(0.f, first.x) : first.x), values(i  ));
                    values(i+1) = __fadd_rn((previous == 1 ? __fadd_rn(0.f, first.y) : first.y), values(i+1));
                    values(i+2) = __fadd_rn((previous == 1 ? __fadd_rn(0.f, first.z) : first.z), values(i+2));
                    values(i+3) = __fadd_rn((previous == 1 ? __fadd_rn(0.f, first.w) : first.w), values(i+3));
                }
            };
            reduce(first_k, dk);
            reduce(first_v, dv);
        };
        // Four-head groups republish intermediate FP32 sums in head order.
        // A pair only needs to wait on the final store path.
        if constexpr (GroupSize == 4) {
            if (rank != 0) { accumulate(rank); }
        }
        if (rank != GroupSize - 1) {
            auto publish = [&](float4* tile, Fragment const& values) {
                #pragma unroll
                for (int group = 0; group < size(values) / 4; ++group) {
                    int const i = group * 4;
                    tile[group * NumEpilogueThreads] = make_float4(
                        values(i), values(i+1), values(i+2), values(i+3));
                }
            };
            publish(first_k, dk);
            publish(first_v, dv);
            __syncthreads();
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
            if (thread_idx == 0) {
                asm volatile ("ppu.st.release.gpu.b32 [%0], %1;\n"
                              :: "l"(ready), "r"(GroupSize == 2 ? 1 : rank + 1) : "memory");
            }
#endif
        } else {
            if constexpr (GroupSize == 2) { accumulate(1); }
            Output{}.store(params.output, dk, dv, shared_storage, tiled_mma, thread_idx,
                           {n_block, kv_head, batch});
        }
    }

    CUTLASS_DEVICE void store_zero(Params const& params, int thread_idx,
                                   cute::tuple<int32_t, int32_t, int32_t> const& coord) {
        auto [n_block, q_head, batch] = coord;
        if ((q_head & (GroupSize - 1)) == GroupSize - 1) {
            Output{}.store_zero(params.output, thread_idx, {n_block, q_head / GroupSize, batch});
        }
    }
};

} // namespace d256_bwd
#endif

} // namespace flash
