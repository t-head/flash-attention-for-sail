/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cute/tensor.hpp"

#include "cutlass/device_kernel.h"  // For device_kernel
#include "cutlass/kernel_launch.h"  // For kernel_launch
#ifndef FLASHATTENTION_DISABLE_SM90
#include "cutlass/cluster_launch.hpp"  // For ClusterLauncher
#endif

#include "static_switch.h"
#include "flash.h"
#include "flash_bwd_preprocess_kernel.h"
#include "flash_bwd_postprocess_kernel.h"
#include "tile_scheduler.hpp"
#include "deterministic_bwd_group_scheduler.hpp"
#ifndef FLASHATTENTION_DISABLE_SM90
#include "mainloop_bwd_sm90_tma_gmma_ws.hpp"
#endif
#include "mainloop_bwd_sm80.hpp"
#include "epilogue_bwd.hpp"
#ifndef FLASHATTENTION_DISABLE_SM90
#include "flash_bwd_kernel_sm90.h"
#endif
#include "flash_bwd_kernel_sm80.h"

using namespace cute;

template <int Arch, int kHeadDim, int kBlockM, int kBlockN, typename Element,
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool Deterministic, bool GQA,
          int Stages_dO=2, int Stages_dS_or_QSm80=2,
          bool SdP_swapAB=true, bool dKV_swapAB=false, bool dQ_swapAB=false,
          int NumMmaWarpGroups=2, int AtomLayoutMSdP=1, int AtomLayoutNdKV=2, int AtomLayoutMdQ=1,
          bool V_in_regs=false, bool BalanceM48=false>
void run_flash_bwd(Flash_bwd_params &params, hggcStream_t stream) {
    static_assert(!(Is_causal && Is_local), "Is_causal and Is_local cannot be true at the same time.");
    using ElementAccum = float;
#ifdef USE_PPU
    using ArchTag = std::conditional_t<Arch == 89, cutlass::arch::PPU0015, cutlass::arch::PPU0010>;
#else
    using ArchTag = std::conditional_t<Arch >= 90, cutlass::arch::PPU0015, cutlass::arch::PPU0010>;
#endif

    int const total_q_padded_rounded = cute::round_up(params.total_q + params.b * kBlockM, kBlockM);
    int const total_k_padded_rounded = cute::round_up(params.total_k + params.b * kBlockN, kBlockN);
    bool const is_varlen_q = params.cu_seqlens_q;
    bool const is_varlen_k = params.cu_seqlens_k;
    int seqlen_q = !is_varlen_q ? params.seqlen_q : params.total_q;
    int seqlen_k = !is_varlen_k ? params.seqlen_k : params.total_k;
    int seqlen_q_rounded = !is_varlen_q ? params.seqlen_q_rounded : total_q_padded_rounded;
    int seqlen_k_rounded = !is_varlen_k ? params.seqlen_k_rounded : total_k_padded_rounded;
    int batch_q = !is_varlen_q ? params.b : 1;
    int batch_k = !is_varlen_k ? params.b : 1;

    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using ClusterShape = cute::Shape<_1, Int<1>, _1>;  // Currently doesn't not support cluster
    // Stages_dS_or_QSm80 is Stages_dS if Sm90 and Stages if Sm80
    static constexpr int Stages = Arch >= 90 ? 2 : Stages_dS_or_QSm80;
    static constexpr int Stages_dS = Arch >= 90 ? Stages_dS_or_QSm80 : 1;
#ifndef FLASHATTENTION_DISABLE_SM90
    using CollectiveMainloop = std::conditional_t<
        Arch >= 90,
        flash::CollectiveMainloopBwdSm90<Stages, Stages_dO, Stages_dS, ClusterShape, TileShape_MNK, Element, ElementAccum, cutlass::arch::PPU0015,
            Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
            SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs>,
        flash::CollectiveMainloopBwdSm80<Stages, Stages_dO, TileShape_MNK, Element, ElementAccum, ArchTag,
            Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
            SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs>
    >;
#else
    using CollectiveMainloop =
        flash::CollectiveMainloopBwdSm80<Stages, Stages_dO, TileShape_MNK, Element, ElementAccum, ArchTag,
            Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
            SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs>;
#endif
    constexpr bool HeadMajorDqFlags = CollectiveMainloop::HeadMajorDqFlags;
    using TileShape_MK = cute::Shape<Int<kBlockM>, Int<kHeadDim>>;
    // The API sizes row statistics and dQ accumulation in units of 64 rows.
    constexpr bool Sm89M48 = Arch == 89 && kHeadDim == 128 && kBlockM == 48;
    using PreprocessTile = cute::Shape<Int<Sm89M48 ? 64 : kBlockM>, Int<kHeadDim>>;
    using PreprocessKernel = flash::FlashAttnBwdPreprocess<PreprocessTile, Element, ElementAccum, ArchTag, /*Clear_dQaccum=*/true, Varlen, HeadMajorDqFlags>;
    typename PreprocessKernel::Arguments preprocess_args {
        static_cast<Element const*>(params.o_ptr),
        {seqlen_q, params.dv, params.h, batch_q},  // shape_O
        {params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0},  // stride_O
        static_cast<Element const*>(params.do_ptr),
        {params.do_row_stride, _1{}, params.do_head_stride, !is_varlen_q ? params.do_batch_stride : 0},  // stride_dO
        static_cast<float*>(params.dsoftmax_sum),
        {seqlen_q_rounded, params.h, batch_q},  // shape_dPsum
        {_1{}, seqlen_q_rounded, !is_varlen_q ? params.h * params.seqlen_q_rounded : 0},  // stride_dPsum
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, seqlen_q, !is_varlen_q ? params.h * params.seqlen_q : 0},  // stride_LSE
        static_cast<float*>(params.softmax_lse_log2_ptr),
        {_1{}, seqlen_q_rounded, !is_varlen_q ? params.h * params.seqlen_q_rounded : 0},  // stride_LSE_log2
        static_cast<ElementAccum*>(params.dq_accum_ptr),
        {seqlen_q_rounded * params.d_rounded, params.h, batch_q},  // shape_dQaccum
        {_1{}, seqlen_q_rounded * params.d_rounded, !is_varlen_q ? params.d_rounded * seqlen_q_rounded * params.h : 0},  // stride_dQaccum
        params.b,
        params.dq_semaphore,
        params.cu_seqlens_q,
        params.seqused_q
    };
    typename PreprocessKernel::Params preprocess_params = PreprocessKernel::to_underlying_arguments(preprocess_args);
#ifdef USE_PPU
    if constexpr (PreprocessKernel::Hd128 && !Varlen && GQA && kBlockN == 128) {
        auto& init = preprocess_params.init_kv;
        init.k = static_cast<cute::uint128_t*>(params.dk_accum_ptr);
        init.v = static_cast<cute::uint128_t*>(params.dv_accum_ptr);
        init.vectors = params.kv_init_rows * sizeof(float) * kHeadDim / sizeof(cute::uint128_t);
        init.dk_flag = params.deterministic ? params.dk_semaphore : nullptr;
        init.dv_flag = params.deterministic ? params.dv_semaphore : nullptr;
        init.flag_count = params.deterministic ? params.kv_init_rows / kBlockN : 0;
    }
#endif
    int num_m_block = cute::ceil_div(params.seqlen_q, get<0>(PreprocessTile{}));
    dim3 grid_m(num_m_block, params.h, params.b);
    cutlass::kernel_launch<PreprocessKernel>(grid_m, PreprocessKernel::MaxThreadsPerBlock, PreprocessKernel::SharedStorageSize, stream, preprocess_params, false /*launch_with_pdl*/);
    CHECK_CUDA_KERNEL_LAUNCH();

    using CollectiveEpilogue = std::conditional_t<
        !GQA,
        flash::CollectiveEpilogueBwd<TileShape_MNK, Element, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, dKV_swapAB, NumMmaWarpGroups * (Arch >= 90 ? 1 : cutlass::NumWarpsPerWarpGroup) / AtomLayoutNdKV>,
        flash::CollectiveEpilogueBwdGQA<TileShape_MNK, ElementAccum, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, Deterministic>
    >;
#ifdef USE_PPU
    // Schedule independent heads on the inner grid axis for SM80 HD128 non-softcap tiles
    // outside fixed dense deterministic GQA, and for SM89 HD128 non-causal deterministic or short-query tiles
    // with batch kept outer to bound L2 working set across multi-batch inputs.
    constexpr bool Hd128Sm89Det = Deterministic && !Is_local && !Has_softcap
        && Arch == 89 && kHeadDim == 128 && kBlockM == 64 && kBlockN == 128;
    constexpr bool HeadInnerBatchOuter = (Hd128Sm89Det && !Is_causal) || (Sm89M48 && (Deterministic || GQA));
    constexpr bool HeadInner = (Arch == 80 && kHeadDim == 128 && !Has_softcap && (!Deterministic || (Is_causal && !Is_local)))
        || HeadInnerBatchOuter;
    constexpr bool UseLPTScheduler = Is_causal && !Varlen && !(Arch == 80 && kHeadDim == 128 && Deterministic && !Has_softcap);
#else
    constexpr bool Hd128Sm89Det = false;
    constexpr bool HeadInner = false;
    constexpr bool HeadInnerBatchOuter = false;
    constexpr bool UseLPTScheduler = Is_causal && !Varlen;
#endif
    // Short active Q ranges can process adjacent K tiles together.
    using DefaultScheduler = std::conditional_t<
        UseLPTScheduler && (!Sm89M48 || BalanceM48),
        flash::SingleTileBwdLPTScheduler,
        flash::SingleTileScheduler<Varlen, false /*Split*/, false /*PackGQA*/, kBlockN, HeadInner, HeadInnerBatchOuter>
    >;
    using Scheduler = std::conditional_t<
        (Deterministic && Is_causal && !Is_local && (GQA || !Varlen) && Arch == 89 && kHeadDim == 256
         && kBlockM == 64 && kBlockN == 128 && std::is_same_v<Element, cutlass::bfloat16_t>)
        || (Hd128Sm89Det && Is_causal && (GQA || Varlen)),
        flash::SingleTileBwdGroupScheduler<Varlen, kBlockN>, DefaultScheduler>;
#ifndef FLASHATTENTION_DISABLE_SM90
    using AttnKernel = std::conditional_t<
        Arch >= 90,
        flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>,
        flash::enable_sm80_to_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>
    >;
#else
#ifdef USE_PPU
    using AttnKernel = std::conditional_t<
        Arch >= 89,
        flash::enable_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>,
        flash::enable_sm80<flash::FlashAttnBwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>
    >;
#else
    using AttnKernel = flash::enable_sm80_to_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;
#endif
#endif

    auto* dq_storage = static_cast<ElementAccum*>(params.dq_accum_ptr);
#ifdef USE_PPU
    using Workspace = flash::Hd128BwdWorkspace;
    constexpr bool CanSeparateDQ = Hd128Sm89Det && !Varlen && !Is_causal && !GQA;
    bool separate_dq = false;
    if constexpr (CanSeparateDQ) {
        separate_dq = Workspace::plane_words(params, Arch) > 0;
        if (separate_dq) {
            dq_storage = reinterpret_cast<ElementAccum*>(params.dq_semaphore + Workspace::kHeader);
        }
    }
#endif
    typename CollectiveMainloop::Arguments mainloop_args {
        static_cast<Element const*>(params.q_ptr),
        {seqlen_q, params.d, params.h, batch_q},  // shape_Q
        {params.q_row_stride, _1{}, params.q_head_stride, !is_varlen_q ? params.q_batch_stride : 0},  // stride_Q
        static_cast<Element const*>(params.k_ptr),
        {seqlen_k, params.d, params.h_k, batch_k},  // shape_K
        {params.k_row_stride, _1{}, params.k_head_stride, !is_varlen_k ? params.k_batch_stride : 0},  // stride_K
        static_cast<Element const*>(params.v_ptr),
        {seqlen_k, params.dv, params.h_k, batch_k},  // shape_V
        {params.v_row_stride, _1{}, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0},  // stride_V
        static_cast<Element const*>(params.do_ptr),
        {seqlen_q, params.dv, params.h, batch_q},  // shape_dO
        {params.do_row_stride, _1{}, params.do_head_stride, !is_varlen_q ? params.do_batch_stride : 0},  // stride_dO
        dq_storage,
        {seqlen_q_rounded * params.d_rounded, params.h, batch_q},  // shape_dQaccum
        {_1{}, seqlen_q_rounded * params.d_rounded, !is_varlen_q ? params.d_rounded * params.seqlen_q_rounded * params.h : 0}, // stride_dQaccum
        static_cast<float*>(params.softmax_lse_log2_ptr),
        {seqlen_q_rounded, params.h, batch_q},  // shape_LSE
        {_1{}, seqlen_q_rounded, !is_varlen_q ? params.h * params.seqlen_q_rounded : 0},  // stride_LSE_log2
        static_cast<float*>(params.dsoftmax_sum),
        {_1{}, seqlen_q_rounded, !is_varlen_q ? params.h * params.seqlen_q_rounded : 0},  // stride_dPsum
        params.scale_softmax,
        params.window_size_left, params.window_size_right, 0 /*attention_chunk*/,
        params.softcap,
        params.b,
        params.dq_semaphore,
        params.cu_seqlens_q, params.cu_seqlens_k,
        params.seqused_q, params.seqused_k
    };
    if constexpr (HeadMajorDqFlags) {
        // For packed Q the logical maximum bounds each sequence's flags, independently of total_q.
        mainloop_args.dq_flag_m_blocks = num_m_block;
    }
    // The case work with GQA is ugly but idk how to fix it.
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<typename CollectiveEpilogue::Element*>(!GQA ? params.dk_ptr : params.dk_accum_ptr),
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::ShapedKV {seqlen_k, params.d, params.h, batch_k};  // shape_dK
            } else {
                return typename CollectiveEpilogue::ShapedKV {seqlen_k_rounded * params.d_rounded, params.h_k, batch_k};  // shape_dKaccum
            }
        }(),
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::StridedKV {params.dk_row_stride, _1{}, params.dk_head_stride, !is_varlen_k ? params.dk_batch_stride : 0};  // stride_dK
            } else {
                return typename CollectiveEpilogue::StridedKV {_1{}, params.d_rounded * seqlen_k_rounded, !is_varlen_k ? params.h_k * params.d_rounded * params.seqlen_k_rounded : 0};  // stride_dKaccum
            }
        }(),
        static_cast<typename CollectiveEpilogue::Element*>(!GQA ? params.dv_ptr : params.dv_accum_ptr),
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::ShapedKV {seqlen_k, params.dv, params.h, batch_k};  // shape_dV
            } else {
                return typename CollectiveEpilogue::ShapedKV {seqlen_k_rounded * params.dv_rounded, params.h_k, batch_k};  // shape_dVaccum
            }
        }(),
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::StridedKV {params.dv_row_stride, _1{}, params.dv_head_stride, !is_varlen_k ? params.dv_batch_stride : 0};  // stride_dV
            } else {
                return typename CollectiveEpilogue::StridedKV {_1{}, params.dv_rounded * seqlen_k_rounded, !is_varlen_k ? params.h_k * params.dv_rounded * params.seqlen_k_rounded : 0};  // stride_dVaccum
            }
        }(),
        params.h,
        params.b,  // num_batch for the dk/dv semaphore layout (see epilogue Arguments)
        params.dk_semaphore,
        params.dv_semaphore,
        params.cu_seqlens_k,
        params.seqused_k,
    };

    int num_blocks_n = cutlass::ceil_div(params.seqlen_k, get<1>(TileShape_MNK{}));
    num_blocks_n = cutlass::round_up(num_blocks_n, size<1>(ClusterShape{}));
    typename flash::TileSchedulerArguments scheduler_args {
#ifdef USE_PPU
        false /* varlen_q */, false /* extreme_varlen_q */,
#endif
        num_blocks_n, params.h, params.b, 1 /*num_splits*/,
        params.h / params.h_k,
        params.seqlen_k,
        params.seqlen_q, params.d, params.dv, sizeof(Element),
        params.tile_count_semaphore, params.cu_seqlens_k, params.seqused_k
    };

    int device;
    hggcGetDevice(&device);
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
        mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
    });

    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
    dim3 block_dims = AttnKernel::get_block_shape();
    int smem_size = AttnKernel::SharedStorageSize;
    // int smem_size_q = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_q));
    // int smem_size_do = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_do));
    // int smem_size_ds = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_ds));
    // int smem_size_dqacc = [&] {
    //     if constexpr (Arch >= 90) {
    //         return sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_dqacc));
    //     } else {
    //         return 0;
    //     }
    // }();
    // int smem_size_k = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_k));
    // int smem_size_v = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v));
    // int smem_size_lse = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_lse));
    // int smem_size_dpsum = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_dpsum));
    // printf("smem_size = %d, q = %d, k = %d, v = %d, do = %d, ds = %d, dqacc = %d, lse = %d, dpsum = %d\n", smem_size, smem_size_q, smem_size_k, smem_size_v, smem_size_do, smem_size_ds, smem_size_dqacc, smem_size_lse, smem_size_dpsum);
    if constexpr (size(ClusterShape{}) > 1) {
#ifndef FLASHATTENTION_DISABLE_SM90
        void const* kernel = (void const*) cutlass::device_kernel<AttnKernel>;
        if (smem_size >= 48 * 1024) {
            CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
        cutlass::ClusterLauncher::launch(
            grid_dims, cluster_dims, block_dims, smem_size, stream, kernel, kernel_params, false /*launch_with_pdl*/);
#endif
    } else {
#if defined(USE_PPU)
        bool launched = false;
        if constexpr (CanSeparateDQ) {
            if (separate_dq) {
                using Base = flash::FlashAttnBwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>;
                using Kernel = flash::enable_sm89<flash::FlashAttnBwdPrivateDQ<Base>>;
                CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<Kernel>,
                                                hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                dim3 const work(num_blocks_n, params.h, params.b);
                cutlass::kernel_launch<Kernel>(work, block_dims, smem_size, stream, kernel_params, false);
                CHECK_CUDA_KERNEL_LAUNCH();
                using Reduce = flash::enable_sm89<flash::ReducePrivateDQ<ArchTag>>;
                int const words = params.seqlen_q_rounded * 128 * params.h * params.b;
                typename Reduce::Params args {
                    dq_storage, static_cast<float*>(params.dq_accum_ptr), words, num_blocks_n
                };
                cutlass::kernel_launch<Reduce>(dim3(words / Reduce::MaxThreadsPerBlock),
                    dim3(Reduce::MaxThreadsPerBlock), 0, stream, args, false);
                launched = true;
            }
        }
        if constexpr (Arch == 89 && !GQA && !Deterministic && !Varlen && !Is_causal && !Is_local &&
                      !Has_softcap && kHeadDim == 128 && kBlockM == 64 && kBlockN == 128) {
            if (Workspace::split_q(params, Arch)) {
                using Base = flash::FlashAttnBwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>;
                using Kernel = flash::enable_sm89<flash::FlashAttnBwdQSegments<Base>>;
                CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<Kernel>,
                                                hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
                constexpr unsigned parts = Workspace::kPieces;
                dim3 const work(params.h * num_blocks_n + parts, 1, 1);
                cutlass::kernel_launch<Kernel>(work, block_dims, smem_size, stream, kernel_params, false);
                launched = true;
            }
        }
        if (!launched)
#endif
        {
            if (smem_size >= 48 * 1024) {
                CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<AttnKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
            }
            cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params, false /*launch_with_pdl*/);
        }
    }
    CHECK_CUDA_KERNEL_LAUNCH();

    using PostprocessKernel = flash::FlashAttnBwdPostprocessConvertdQ<TileShape_MK, Element, ElementAccum, ArchTag,
        AttnKernel::CollectiveMainloop::NumMmaThreads,
        typename AttnKernel::CollectiveMainloop::TiledMmadQ,
        AttnKernel::CollectiveMainloop::dQ_swapAB
        >;
    typename PostprocessKernel::Arguments postprocess_args {
        static_cast<ElementAccum const*>(params.dq_accum_ptr),
        {seqlen_q_rounded * params.d_rounded, params.h, batch_q},  // shape_dQaccum
        {_1{}, seqlen_q_rounded * params.d_rounded, !is_varlen_q ? params.d_rounded * params.seqlen_q_rounded * params.h : 0}, // stride_dQaccum
        static_cast<Element*>(params.dq_ptr),
        {seqlen_q, params.d, params.h, batch_q},  // shape_dQ
        {params.dq_row_stride, _1{}, params.dq_head_stride, params.dq_batch_stride},  // stride_dQ
        params.scale_softmax,
        params.cu_seqlens_q,
        params.seqused_q
    };
    typename PostprocessKernel::Params postprocess_params = PostprocessKernel::to_underlying_arguments(postprocess_args);
    int num_m_block_postprocess = cute::ceil_div(params.seqlen_q, get<0>(TileShape_MK{}));
    dim3 grid_m_postprocess(num_m_block_postprocess, params.h, params.b);
    int smem_size_postprocess = PostprocessKernel::SharedStorageSize;
    if (smem_size_postprocess >= 48 * 1024) {
        CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PostprocessKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size_postprocess));
    }
    auto launch_dq = [&] {
        cutlass::kernel_launch<PostprocessKernel>(grid_m_postprocess, PostprocessKernel::MaxThreadsPerBlock,
            smem_size_postprocess, stream, postprocess_params, false /*launch_with_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    };
    if constexpr (GQA) {
        using TileShape_NK = cute::Shape<Int<kBlockN>, Int<kHeadDim>>;
        using PostprocessKerneldKV = flash::FlashAttnBwdPostprocessConvertdQ<TileShape_NK, Element, ElementAccum, ArchTag,
            AttnKernel::CollectiveEpilogue::NumEpilogueThreads,
            typename AttnKernel::CollectiveMainloop::TiledMmadKV,
            AttnKernel::CollectiveMainloop::dKV_swapAB,
            // The GQA epilogue leaves the headdim bit3<->bit6 CVT permutation in dKaccum/dVaccum for
            // hdim256; undo it here, on the read side.
            AttnKernel::CollectiveEpilogue::Use_CVT_SWZL_LD && kHeadDim == 256
            >;
        typename PostprocessKerneldKV::Arguments postprocess_dK_args {
            static_cast<ElementAccum const*>(params.dk_accum_ptr),
            {seqlen_k_rounded * params.d_rounded, params.h_k, batch_k},  // shape_dKaccum
            {_1{}, seqlen_k_rounded * params.d_rounded, !is_varlen_k ? params.d_rounded * params.seqlen_k_rounded * params.h_k : 0},  // stride_dKaccum
            static_cast<Element*>(params.dk_ptr),
            {seqlen_k, params.d, params.h_k, batch_k},  // shape_dK
            {params.dk_row_stride, _1{}, params.dk_head_stride, params.dk_batch_stride},  // stride_dK
            1.f,
            params.cu_seqlens_k,
            params.seqused_k
        };
        typename PostprocessKerneldKV::Params postprocess_dK_params = PostprocessKerneldKV::to_underlying_arguments(postprocess_dK_args);
        typename PostprocessKerneldKV::Arguments postprocess_dV_args {
            static_cast<ElementAccum const*>(params.dv_accum_ptr),
            {seqlen_k_rounded * params.dv_rounded, params.h_k, batch_k},  // shape_dVaccum
            {_1{}, seqlen_k_rounded * params.dv_rounded, !is_varlen_k ? params.dv_rounded * params.seqlen_k_rounded * params.h_k : 0},  // stride_dVaccum
            static_cast<Element*>(params.dv_ptr),
            {seqlen_k, params.dv, params.h_k, batch_k},  // shape_dV
            {params.dv_row_stride, _1{}, params.dv_head_stride, params.dv_batch_stride},  // stride_dV
            1.f,
            params.cu_seqlens_k,
            params.seqused_k
        };
        typename PostprocessKerneldKV::Params postprocess_dV_params = PostprocessKerneldKV::to_underlying_arguments(postprocess_dV_args);
        int num_n_block_postprocess = cute::ceil_div(params.seqlen_k, get<0>(TileShape_NK{}));
        dim3 grid_n_postprocess(num_n_block_postprocess, params.h_k, params.b);
        int smem_size_postprocess = PostprocessKerneldKV::SharedStorageSize;
        if (smem_size_postprocess >= 48 * 1024) {
            CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PostprocessKerneldKV>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size_postprocess));
        }
#ifdef USE_PPU
        // The fused GQA conversion expects a 64-row query tile.
        if constexpr (PostprocessKerneldKV::PairKV && !Varlen && !Sm89M48) {
            static_assert(std::is_same_v<PostprocessKernel, typename PostprocessKerneldKV::QueryKernel>);
            if (params.kv_init_rows > 0) {
                int const ratio = params.h / params.h_k;
                int64_t const q_blocks = int64_t(num_m_block_postprocess) * ratio;
                // The separate launches have a defined order even for overlapping
                // caller buffers. Only combine disjoint, possibly strided outputs.
                uintptr_t const q = reinterpret_cast<uintptr_t>(params.dq_ptr);
                uintptr_t const k = reinterpret_cast<uintptr_t>(params.dk_ptr);
                uintptr_t const v = reinterpret_cast<uintptr_t>(params.dv_ptr);
                auto span = [&](int rows, int heads, int64_t sb, int64_t sr, int64_t sh) {
                    return sizeof(Element) * ((params.b - 1) * sb + (rows - 1) * sr
                                                + (heads - 1) * sh + kHeadDim);
                };
                auto separate = [](uintptr_t x, size_t xs, uintptr_t y, size_t ys) {
                    return x < y ? y - x >= xs : x - y >= ys;
                };
                size_t const qs = span(params.seqlen_q, params.h, params.dq_batch_stride, params.dq_row_stride, params.dq_head_stride);
                size_t const ks = span(params.seqlen_k, params.h_k, params.dk_batch_stride, params.dk_row_stride, params.dk_head_stride);
                size_t const vs = span(params.seqlen_k, params.h_k, params.dv_batch_stride, params.dv_row_stride, params.dv_head_stride);
                if (q_blocks + 2LL * num_n_block_postprocess < (1LL << 30)
                    && separate(q, qs, k, ks) && separate(q, qs, v, vs) && separate(k, ks, v, vs)) {
                    // One x-grid covers Q heads sharing this KV head, followed by
                    // interleaved K and V tiles. The conversion math is unchanged.
                    auto all = PostprocessKerneldKV::to_underlying_arguments(postprocess_dK_args, {
                        postprocess_dV_params.ptr_dQaccum, postprocess_dV_params.ptr_dQ,
                        postprocess_dV_params.stride_dQ, int(q_blocks), ratio, postprocess_params
                    });
                    grid_n_postprocess.x = q_blocks + 2 * num_n_block_postprocess;
                    cutlass::kernel_launch<PostprocessKerneldKV>(grid_n_postprocess, PostprocessKerneldKV::MaxThreadsPerBlock,
                        smem_size_postprocess, stream, all, false);
                    CHECK_CUDA_KERNEL_LAUNCH();
                    return;
                }
            }
        }
#endif
        launch_dq();
        cutlass::kernel_launch<PostprocessKerneldKV>(grid_n_postprocess, PostprocessKerneldKV::MaxThreadsPerBlock, smem_size_postprocess, stream, postprocess_dK_params, false /*launch_with_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
        cutlass::kernel_launch<PostprocessKerneldKV>(grid_n_postprocess, PostprocessKerneldKV::MaxThreadsPerBlock, smem_size_postprocess, stream, postprocess_dV_params, false /*launch_with_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    } else {
        launch_dq();
    }

}

template<int Arch, typename T, int kBlockM, int kBlockN, int kHeadDim, bool Is_causal, bool Is_local, bool Has_softcap,
         int Stages_dO=2, int Stages_dS_or_QSm80=2,
         bool SdP_swapAB=true, bool dKV_swapAB=false, bool dQ_swapAB=false,
         int NumMmaWarpGroups=2, int AtomLayoutMSdP=1, int AtomLayoutNdKV=2, int AtomLayoutMdQ=1,
         bool V_in_regs=false>
void run_mha_bwd_dispatch(Flash_bwd_params &params, hggcStream_t stream) {
    VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k, Varlen, [&] {
        BOOL_SWITCH(params.h != params.h_k, GQA, [&] {
            // Sliding-window (local) tiles skip a different m_block range per n_block, which the
            // n_block-ordered dQ semaphore protocol cannot represent without extra arrives; keep
            // local attention non-deterministic until that is implemented.
            BOOL_SWITCH(params.deterministic && !Is_local, Deterministic, [&] {
#if defined(USE_PPU) && USE_AIU
                if constexpr (Arch == 89 && kHeadDim == 128 && kBlockN == 128
                              && !Is_local && !Has_softcap && !Varlen
                              && (Is_causal ? !(GQA && Deterministic) : !(GQA || Deterministic))) {
                    int const q = params.seqlen_q, k = params.seqlen_k;
                    int const m48 = cute::ceil_div(q, 48);
                    int const m64 = params.seqlen_q_rounded / 64;
                    int64_t const heads = int64_t(params.b) * params.h;
                    bool use_m48 = false;
                    if constexpr (Deterministic || GQA) {
                        // Reuse the existing dQ flags, one per Q tile. Keep K
                        // in grid.y and schedule independent heads first.
                        use_m48 = m48 == m64 && heads >= params.num_sm
                            && k >= 16 * kBlockN && k <= 65535 * kBlockN;
                    } else if constexpr (!Is_causal) {
                        // Extra unmasked iterations repeat on every K tile.
                        // At Q=192, K=768, M48 took 208 us vs 170 us at M64.
                        use_m48 = k == kBlockN && q % 48 == 0 && m48 <= 2 && heads >= params.num_sm;
                    } else if (m48 <= params.seqlen_q_rounded / 48) {
                        // Each additional 128 keys skips >=2 tiles for both M.
                        // Compare the first K tile. With only 32 heads, M48
                        // took 51 vs 43 us at Q=K=129 due to the partial tiles.
                        int const skip = std::max(0, q - k);
                        bool const aligned = q % 48 == 0 && k % kBlockN == 0;
                        bool const small_grid = heads >= 8 && m48 <= 3
                            && ((aligned && k <= 2 * kBlockN) || k >= 16 * kBlockN);
                        use_m48 = (heads >= 2LL * params.num_sm || small_grid)
                            && m48 - skip / 48 <= m64 - skip / 64;
                        // Balance extra iterations only when padding savings
                        // cover the cost. At Q=336, K=8192, seven M48 tiles
                        // took 2606 vs 2347 us for six M64 tiles on SM89.
                        int const saved = params.seqlen_q_rounded - q;
                        if (!use_m48 && aligned && saved > 0
                            && heads >= (k <= 2 * kBlockN ? 2LL : 3LL) * params.num_sm
                            && (k <= 3 * kBlockN || (m48 <= 6 && saved >= 32))) {
                            return run_flash_bwd<Arch, 128, 48, 128, T, true, false, false, false,
                                false, false, 1, 2, false, false, false, 2, 1, 2, 1, false, true>(params, stream);
                        }
                    }
                    if (use_m48) {
                        return run_flash_bwd<Arch, 128, 48, 128, T, Is_causal, false, false, false,
                            Deterministic, GQA, 1, 2, false, false, false, 2, 1, 2, 1, false>(params, stream);
                    }
                }
#endif
                run_flash_bwd<Arch, kHeadDim, kBlockM, kBlockN, T, Is_causal, Is_local, Has_softcap, Varlen /*Varlen*/, Deterministic /*Deterministic*/, GQA, Stages_dO, Stages_dS_or_QSm80, SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs>(params, stream);
            });
        });
    });
}


template<int Arch, typename T, bool Has_softcap>
void run_mha_bwd_hdim64(Flash_bwd_params &params, hggcStream_t stream) {
    CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
#ifdef USE_PPU
        // 64 x 128 keeps K/V in registers across the m_blocks (see KV_in_regs). Softcap keeps
        // the 128 x 64 tile: at 64 x 128 its dtanh fragment hits the 256 VReg limit and spills,
        // and the backward is 3-22% slower. mha_bwd and the fake op mirror this choice.
        if constexpr (Has_softcap) {
            run_mha_bwd_dispatch<Arch, T, 128, 64, 64, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 4, 4, 4, false>(params, stream);
        } else if constexpr (Arch == 80) {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 64, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 2, 4, 4, false>(params, stream);
        } else {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 64, Is_causal, Is_local, Has_softcap, 2, 2, false, false, false, 2, 2, 4, 4, false>(params, stream);
        }
#else
        if constexpr (Arch >= 90) {
            if constexpr (Is_causal && Has_softcap) {
                // register spill with 128 x 128
                run_mha_bwd_dispatch<Arch, T, 96, 128, 64, Is_causal, Is_local, Has_softcap, 2, 2, true, false, true, 2, 1, 2, 2, false>(params, stream);
            } else {
                // With ShuffleStats we no longer have register spilling when Has_softcap and using 128 x 128 block.
                run_mha_bwd_dispatch<Arch, T, 128, 128, 64, Is_causal, Is_local, Has_softcap, 2, 2, true, false, false, 2, 1, 2, 2, false>(params, stream);
            }
        } else if constexpr (Arch == 86 || Arch == 89) {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 64, Is_causal, Is_local, Has_softcap, 2, 2, false, false, false, 2, 2, 4, 2, true>(params, stream);
            // run_mha_bwd_dispatch<Arch, T, 96, 96, 64, Is_causal, Is_local, Has_softcap, 1, 2, false, true, true, 2, 2, 4, 4, false>(params, stream);
            // run_mha_bwd_dispatch<Arch, T, 80, 128, 64, Is_causal, Is_local, Has_softcap, 1, 2, true, false, true, 2, 2, 4, 2, true>(params, stream);
            // run_mha_bwd_dispatch<Arch, T, 96, 128, 64, Is_causal, Is_local, Has_softcap, 1, 2, true, false, true, 2, 1, 8, 4, false>(params, stream);
        } else {
            run_mha_bwd_dispatch<Arch, T, 128, 128, 64, Is_causal, Is_local, Has_softcap, 2, 2, false, false, false, 2, 4, 4, 4, false>(params, stream);
        }
#endif
    });
}

template<int Arch, typename T, bool Has_softcap>
void run_mha_bwd_hdim96(Flash_bwd_params &params, hggcStream_t stream) {
    CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
#ifdef USE_PPU
        if constexpr (Arch == 80) {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 96, Is_causal, Is_local, Has_softcap, 2, 2, false, false, false, 2, 2, 4, 4, false>(params, stream);   // (96 / (8 / 2)) % 16 != 0, MmadQEvenN = false
        } else {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 96, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 2, 4, 4, false>(params, stream);
        }
#else
        if constexpr (Arch >= 90) {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 96, Is_causal, Is_local, Has_softcap, 2, 2, true, false, false, 2, 1, 2, 1, true>(params, stream);
        } else if constexpr (Arch == 86 || Arch == 89) {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 96, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 2, 4, 2, true>(params, stream);
        } else {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 96, Is_causal, Is_local, Has_softcap, 2, 2, false, false, false, 2, 2, 4, 2, false>(params, stream);
        }
#endif
    });
}

template<int Arch, typename T, bool Has_softcap>
void run_mha_bwd_hdim128(Flash_bwd_params &params, hggcStream_t stream) {
    CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
#ifdef USE_PPU
        if constexpr (Arch == 80) {
            // Softcap keeps the 64x96 tile: at 64x128 its extra dtanh fragment hits the 256 VReg
            // limit and spills (8-20 B in 20/48 kernels), regressing SM80 softcap backward by 6-11%.
            if constexpr (!Has_softcap) {
                run_mha_bwd_dispatch<Arch, T, 64, 128, 128, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 2, 4, 2, false>(params, stream);
            } else {
                run_mha_bwd_dispatch<Arch, T, 64, 96, 128, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 4, 2, 2, false>(params, stream);
            }
        } else {
            // The kBlockN=128 tile turns on the CVT + swizzled smem load path (Use_CVT_SWZL_LD in
            // mainloop_bwd_sm80.hpp), whose 8x64 AIU tile descriptor carries no headdim boundary:
            // it always reads kHeadDim columns per row.  That is only correct when the real headdim
            // of Q/K (params.d) and of dO/V (params.dv) both equal kHeadDim, otherwise the copy
            // bleeds into the neighbouring heads.  Fall back to the CVT-off tile in that case
            // (e.g. headdim 64 with headdim_v 128).  flash_api.cpp mirrors this condition when it
            // computes kBlockM / kBlockN.
            if (params.d == 128 && params.dv == 128) {
                run_mha_bwd_dispatch<Arch, T, 64, 128, 128, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 2, 2, 2, false>(params, stream);
            } else {
                run_mha_bwd_dispatch<Arch, T, 64, 96, 128, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 4, 2, 2, false>(params, stream);
            }
        }
#else
        if constexpr (Arch >= 90) {
            if constexpr (Is_causal || Is_local || Has_softcap) {
                run_mha_bwd_dispatch<Arch, T, 64, 128, 128, Is_causal, Is_local, Has_softcap, 2, 2, true, false, false, 2, 1, 2, 1, false>(params, stream);
            } else {
                run_mha_bwd_dispatch<Arch, T, 80, 128, 128, Is_causal, Is_local, Has_softcap, 2, 2, true, false, true, 2, 1, 2, 1, false>(params, stream);
            }
        } else if constexpr (Arch == 86 || Arch == 89) {
            run_mha_bwd_dispatch<Arch, T, 64, 96, 128, Is_causal, Is_local, Has_softcap, 1, 2, false, false, false, 2, 2, 2, 2, true>(params, stream);
        } else {
            run_mha_bwd_dispatch<Arch, T, 64, 128, 128, Is_causal, Is_local, Has_softcap, 2, 2, false, false, false, 2, 2, 2, 2, false>(params, stream);
        }
#endif
    });
}

template<int Arch, typename T, bool Has_softcap>
void run_mha_bwd_hdim192(Flash_bwd_params &params, hggcStream_t stream) {
    CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
#ifdef USE_PPU
        if constexpr (Arch == 80) {
            run_mha_bwd_dispatch<Arch, T, 64, 64, 192, Is_causal, Is_local, Has_softcap, 1, 2, false, true, false, 2, 4, 2, 2, false>(params, stream);   // (80 / (8 / 4)) % 16 != 0, MmaSdPEvenN = false
        } else {
            run_mha_bwd_dispatch<Arch, T, 128, 128, 192, Is_causal, Is_local, Has_softcap, 1, 1, false, true, false, 4, 2, 4, 4, true>(params, stream);
        }
#else
        if constexpr (Arch >= 90) {
            run_mha_bwd_dispatch<Arch, T, 64, 96, 192, Is_causal, Is_local, Has_softcap, 1, 1, false, true, false, 3, 1, 1, 1, false>(params, stream);
        } else if constexpr (Arch == 86 || Arch == 89) {
            run_mha_bwd_dispatch<Arch, T, 64, 64, 192, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 2, 2, 2, 2, true>(params, stream);
        } else {
            run_mha_bwd_dispatch<Arch, T, 64, 80, 192, Is_causal, Is_local, Has_softcap, 1, 2, false, true, false, 2, 4, 2, 2, false>(params, stream);
        }
#endif
    });
}

template<int Arch, typename T, bool Has_softcap>
void run_mha_bwd_hdim256(Flash_bwd_params &params, hggcStream_t stream) {
    CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
#ifdef USE_PPU
        if constexpr (Arch == 80) {
            run_mha_bwd_dispatch<Arch, T, 64, 64, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 2, 4, 2, 2, false>(params, stream);
        } else {
            // Same CVT headdim requirement as hdim128 above: the kBlockN=128 tile only works when
            // params.d == params.dv == kHeadDim, so fall back to the CVT-off tile otherwise
            // (e.g. headdim 64 with headdim_v 256).
            if (params.d == 256 && params.dv == 256) {
                run_mha_bwd_dispatch<Arch, T, 64, 128, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 4, 2, 2, 2, false>(params, stream);
            } else {
                run_mha_bwd_dispatch<Arch, T, 64, 64, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 2, 4, 2, 2, false>(params, stream);
            }
        }
#else
        if constexpr (Arch >= 90) {
            run_mha_bwd_dispatch<Arch, T, 64, 80, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, true, true, 2, 1, 1, 1, false>(params, stream);
        } else if constexpr (Arch == 86 || Arch == 89) {
            run_mha_bwd_dispatch<Arch, T, 32, 64, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 2, 2, 2, 1, true>(params, stream);
            // run_mha_bwd_dispatch<Arch, T, 64, 32, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 2, 4, 1, 2, true>(params, stream);
        } else {
            run_mha_bwd_dispatch<Arch, T, 64, 64, 256, Is_causal, Is_local, Has_softcap, 1, 1, false, false, false, 2, 4, 2, 2, false>(params, stream);
        }
#endif
    });
}
