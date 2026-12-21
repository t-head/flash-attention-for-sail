/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

// Only the four existing SM80-family HD256 backward instantiations set this marker.
#if defined(FLASHATTENTION_BWD_HDIM256) && defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) \
    && defined(USE_PPU) && USE_AIU && !defined(FLASHATTENTION_DISABLE_SM8x) \
    && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_VARLEN) \
    && !defined(FLASHATTENTION_DISABLE_BACKWARD)
#define FLASHATTENTION_D256_BWD
#endif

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

#ifdef FLASHATTENTION_D256_BWD
namespace flash::d256_bwd {
#endif

template <int Arch, int kHeadDim, int kBlockM, int kBlockN, typename Element,
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool Deterministic, bool GQA,
          int Stages_dO=2, int Stages_dS_or_QSm80=2,
          bool SdP_swapAB=true, bool dKV_swapAB=false, bool dQ_swapAB=false,
          int NumMmaWarpGroups=2, int AtomLayoutMSdP=1, int AtomLayoutNdKV=2, int AtomLayoutMdQ=1,
#ifdef FLASHATTENTION_D256_BWD
          bool V_in_regs=false, bool OrderedD256=false, bool D256Batched=false, bool CompactPack=false,
          bool PackedD256=false, bool ParallelD256=false, int LocalKvGroup=0, bool RawLocalDq=false, bool StripedD256=false>
void run_flash_bwd(Flash_bwd_params &params, hggcStream_t stream
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
                   , D256OrderedBwdWorkspace const* ordered = nullptr
#endif
                   ) {
#else
          bool V_in_regs=false>
void run_flash_bwd(Flash_bwd_params &params, hggcStream_t stream) {
#endif
    static_assert(!(Is_causal && Is_local), "Is_causal and Is_local cannot be true at the same time.");
#ifdef FLASHATTENTION_D256_BWD
    static constexpr bool FusedLocalKv = LocalKvGroup != 0;
    if constexpr (!RawLocalDq && !FusedLocalKv && Arch == 89 && kHeadDim == 256 && kBlockM == 64 && kBlockN == 128
                  && std::is_same_v<Element, cutlass::bfloat16_t> && Is_local
                  && Deterministic && !Varlen && !Has_softcap) {
        if (params.local_dq.stripe_shift == D256LocalDqWorkspace::RawContributions) {
            return run_flash_bwd<Arch, kHeadDim, kBlockM, kBlockN, Element,
                Is_causal, Is_local, Has_softcap, Varlen, Deterministic, GQA,
                Stages_dO, Stages_dS_or_QSm80, SdP_swapAB, dKV_swapAB, dQ_swapAB,
                NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ,
                V_in_regs, OrderedD256, D256Batched, CompactPack, PackedD256, ParallelD256, 0, true>(
                    params, stream, ordered);
        }
    }
    if constexpr (!RawLocalDq && !FusedLocalKv && Arch == 89 && kHeadDim == 256 && kBlockM == 64 && kBlockN == 128
                  && std::is_same_v<Element, cutlass::bfloat16_t> && Is_local && GQA && Deterministic && !Varlen
                  && !Has_softcap) {
        if (params.d256_fused_local_kv) {
            auto run_group = [&](auto group) {
                run_flash_bwd<Arch, kHeadDim, kBlockM, kBlockN, Element,
                    Is_causal, Is_local, Has_softcap, Varlen, Deterministic, GQA,
                    Stages_dO, Stages_dS_or_QSm80, SdP_swapAB, dKV_swapAB, dQ_swapAB,
                    NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ,
                    V_in_regs, OrderedD256, D256Batched, CompactPack, PackedD256, ParallelD256, decltype(group)::value>(
                        params, stream, ordered);
            };
            if (params.h == 2 * params.h_k) { return run_group(cute::Int<2>{}); }
            if (params.h == 4 * params.h_k) { return run_group(cute::Int<4>{}); }
        }
    }
#endif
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
#ifdef FLASHATTENTION_D256_BWD
    if constexpr (OrderedD256) {
        seqlen_q_rounded = params.seqlen_q_rounded;
        seqlen_k_rounded = params.seqlen_k_rounded;
    }
#endif
    int batch_q = !is_varlen_q ? params.b : 1;
    int batch_k = !is_varlen_k ? params.b : 1;
    // The dense FP32 workspace can span more than INT_MAX elements per batch.
    int64_t const dq_accum_batch_stride = is_varlen_q ? 0 : int64_t(seqlen_q_rounded) * params.d_rounded * params.h;
    int64_t const dk_accum_batch_stride = is_varlen_k ? 0 : int64_t(seqlen_k_rounded) * params.d_rounded * params.h_k;
    int64_t const dv_accum_batch_stride = is_varlen_k ? 0 : int64_t(seqlen_k_rounded) * params.dv_rounded * params.h_k;

    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using ClusterShape = cute::Shape<_1, Int<1>, _1>;  // Currently doesn't not support cluster
    // Stages_dS_or_QSm80 is Stages_dS if Sm90 and Stages if Sm80
    static constexpr int Stages = Arch >= 90 ? 2 : Stages_dS_or_QSm80;
    static constexpr int Stages_dS = Arch >= 90 ? Stages_dS_or_QSm80 : 1;
#ifdef FLASHATTENTION_D256_BWD
    using MainloopSm80 = CollectiveMainloopBwdSm80<Stages, Stages_dO, TileShape_MNK, Element, ElementAccum, ArchTag,
        Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
        SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ,
        V_in_regs, OrderedD256, PackedD256, ParallelD256, RawLocalDq, StripedD256>;
#else
    using MainloopSm80 = flash::CollectiveMainloopBwdSm80<Stages, Stages_dO, TileShape_MNK, Element, ElementAccum, ArchTag,
        Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
        SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs>;
#endif
#ifndef FLASHATTENTION_DISABLE_SM90
    using CollectiveMainloop = std::conditional_t<
        Arch >= 90,
        flash::CollectiveMainloopBwdSm90<Stages, Stages_dO, Stages_dS, ClusterShape, TileShape_MNK, Element, ElementAccum, cutlass::arch::PPU0015,
            Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
            SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs>,
        MainloopSm80
    >;
#else
    using CollectiveMainloop = MainloopSm80;
#endif
    constexpr bool HeadMajorDqFlags = CollectiveMainloop::HeadMajorDqFlags;
    using TileShape_MK = cute::Shape<Int<kBlockM>, Int<kHeadDim>>;
    int const num_m_block = cute::ceil_div(params.seqlen_q, kBlockM);

#ifdef FLASHATTENTION_D256_BWD
    int lse_head_stride = seqlen_q;
    int stats_head_stride = seqlen_q_rounded;
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    if constexpr (OrderedD256) {
        lse_head_stride = ordered->lse_head_stride;
        stats_head_stride = ordered->stats_head_stride;
    }
#endif

    auto prepare_with = [&](auto clear_dq, auto full_tile) {
        using PreprocessKernel = FlashAttnBwdPreprocess<TileShape_MK, Element, ElementAccum,
            ArchTag, decltype(clear_dq)::value, Varlen, HeadMajorDqFlags, OrderedD256 && !ParallelD256,
            decltype(full_tile)::value>;
        typename PreprocessKernel::Arguments preprocess_args {
            static_cast<Element const*>(params.o_ptr),
            {seqlen_q, params.dv, params.h, batch_q},  // shape_O
            {params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0},  // stride_O
            static_cast<Element const*>(params.do_ptr),
            {params.do_row_stride, _1{}, params.do_head_stride, !is_varlen_q ? params.do_batch_stride : 0},  // stride_dO
            static_cast<float*>(params.dsoftmax_sum),
            {seqlen_q_rounded, params.h, batch_q},  // shape_dPsum
            {_1{}, stats_head_stride, !is_varlen_q ? int64_t(params.h) * stats_head_stride : 0},  // stride_dPsum
            static_cast<float*>(params.softmax_lse_ptr),
            {_1{}, lse_head_stride, !is_varlen_q ? int64_t(params.h) * lse_head_stride : 0},  // stride_LSE
            static_cast<float*>(params.softmax_lse_log2_ptr),
            {_1{}, stats_head_stride, !is_varlen_q ? int64_t(params.h) * stats_head_stride : 0},  // stride_LSE_log2
            static_cast<ElementAccum*>(params.dq_accum_ptr),
            {seqlen_q_rounded * params.d_rounded, params.h, batch_q},  // shape_dQaccum
            {_1{}, seqlen_q_rounded * params.d_rounded, dq_accum_batch_stride},  // stride_dQaccum
            params.b,
            RawLocalDq ? nullptr : params.dq_semaphore,
            params.cu_seqlens_q,
            params.seqused_q
        };
        typename PreprocessKernel::Params preprocess_params = PreprocessKernel::to_underlying_arguments(preprocess_args);
        dim3 grid_m(num_m_block, params.h, params.b);
        if constexpr (FusedLocalKv) {
            using Paired = FlashAttnBwdPreprocessKvGroup<PreprocessKernel, decltype(full_tile)::value>;
            typename Paired::Params paired {preprocess_params, params.dk_semaphore,
                cute::ceil_div(params.seqlen_k, kBlockN), params.h_k};
            if constexpr (decltype(full_tile)::value) { grid_m = dim3(params.h, num_m_block, params.b); }
            cutlass::kernel_launch<Paired>(grid_m, Paired::MaxThreadsPerBlock, Paired::SharedStorageSize, stream, paired, false /*launch_with_pdl*/);
        } else {
            cutlass::kernel_launch<PreprocessKernel>(grid_m, PreprocessKernel::MaxThreadsPerBlock, PreprocessKernel::SharedStorageSize, stream, preprocess_params, false /*launch_with_pdl*/);
        }
        CHECK_CUDA_KERNEL_LAUNCH();
    };
    auto launch_preprocess = [&](auto clear_dq) {
        if constexpr (FusedLocalKv || RawLocalDq || MainloopSm80::UseLocalDqStripes) {
            static_assert(!Varlen && !HeadMajorDqFlags);
            // Full Q tiles need no bounds checks for the O and dO reads.
            if (params.d == kHeadDim && params.dv == kHeadDim && !params.seqused_q
                && params.seqlen_q % kBlockM == 0 && num_m_block <= 65535) {
                return prepare_with(clear_dq, std::true_type{});
            }
        }
        prepare_with(clear_dq, std::false_type{});
    };
    if constexpr (D256Batched) {
        // The first K tile initializes every Q tile when the full query
        // sequence has visible keys. Clear scratch if this cannot be proven.
        bool const first_tile_covers_rows = is_varlen_q
            ? params.cu_seqlens_q == params.cu_seqlens_k
            : params.seqlen_q <= params.seqlen_k;
        if (first_tile_covers_rows) { launch_preprocess(std::false_type{}); }
        else { launch_preprocess(std::true_type{}); }
    } else if constexpr (StripedD256) {
        // The first stripe computes dot(O, dO) and base-2 LSE for every row in this head group.
        if (ordered->first_m == 0) { launch_preprocess(std::false_type{}); }
    } else {
        launch_preprocess(std::bool_constant<!OrderedD256>{});
    }
#else

    using PreprocessKernel = flash::FlashAttnBwdPreprocess<TileShape_MK, Element, ElementAccum, ArchTag, /*Clear_dQaccum=*/true, Varlen, HeadMajorDqFlags>;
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
        {_1{}, seqlen_q_rounded * params.d_rounded, dq_accum_batch_stride},  // stride_dQaccum
        params.b,
        params.dq_semaphore,
        params.cu_seqlens_q,
        params.seqused_q
    };
    typename PreprocessKernel::Params preprocess_params = PreprocessKernel::to_underlying_arguments(preprocess_args);
    dim3 grid_m(num_m_block, params.h, params.b);
    cutlass::kernel_launch<PreprocessKernel>(grid_m, PreprocessKernel::MaxThreadsPerBlock, PreprocessKernel::SharedStorageSize, stream, preprocess_params, false /*launch_with_pdl*/);
    CHECK_CUDA_KERNEL_LAUNCH();
#endif

#ifdef FLASHATTENTION_D256_BWD
    static constexpr bool UseSwizzledDkvAccum = [] {
        if constexpr (Arch < 90 && kHeadDim == 256) {
            return CollectiveMainloop::Use_CVT_SWZL_LD;
        } else {
            return false;
        }
    }();
    // RawLocalDq is dispatched for GQA only for two Q heads sharing one
    // KV head. Two additions into zero commute, so no KV turn counter is needed.
    using CollectiveEpilogue = std::conditional_t<
        !GQA,
        flash::CollectiveEpilogueBwd<TileShape_MNK, Element, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, dKV_swapAB, NumMmaWarpGroups * (Arch >= 90 ? 1 : cutlass::NumWarpsPerWarpGroup) / AtomLayoutNdKV>,
        CollectiveEpilogueBwdGQA<TileShape_MNK, ElementAccum, ArchTag, CollectiveMainloop::NumMmaThreads,
             Varlen, Deterministic && !OrderedD256 && !FusedLocalKv && !RawLocalDq, UseSwizzledDkvAccum,
             OrderedD256, !ParallelD256, MainloopSm80::UseLocalDqStripes && !UseSwizzledDkvAccum && !FusedLocalKv>
    >;
    using GroupOutputEpilogue = flash::CollectiveEpilogueBwd<TileShape_MNK, Element, ArchTag,
        CollectiveMainloop::NumMmaThreads, Varlen, dKV_swapAB,
        NumMmaWarpGroups * (Arch >= 90 ? 1 : cutlass::NumWarpsPerWarpGroup) / AtomLayoutNdKV>;
    using KernelEpilogue = std::conditional_t<FusedLocalKv,
        CollectiveEpilogueBwdGQAGroup<GroupOutputEpilogue, LocalKvGroup>, CollectiveEpilogue>;
    // Interleave independent query heads so a wave of local CTAs does not
    // queue behind a single head's ordered dQ writes.
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD)
    static constexpr bool HeadFirst = Arch == 89 && kHeadDim == 256 && Is_local && Deterministic && !RawLocalDq;
#else
    static constexpr bool HeadFirst = false;
#endif
    using DefaultScheduler = std::conditional_t<
        Is_causal && (!Varlen || D256Batched),
        flash::SingleTileBwdLPTScheduler,
        std::conditional_t<HeadFirst, HeadFirstBwdTileScheduler<Varlen, kBlockN>,
            flash::SingleTileScheduler<Varlen, false /*Split*/, false /*PackGQA*/, kBlockN>>
    >;
#else
    using CollectiveEpilogue = std::conditional_t<
        !GQA,
        flash::CollectiveEpilogueBwd<TileShape_MNK, Element, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, dKV_swapAB, NumMmaWarpGroups * (Arch >= 90 ? 1 : cutlass::NumWarpsPerWarpGroup) / AtomLayoutNdKV>,
        flash::CollectiveEpilogueBwdGQA<TileShape_MNK, ElementAccum, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, Deterministic>
    >;
    using KernelEpilogue = CollectiveEpilogue;
#ifdef USE_PPU
    // Schedule independent heads on the inner grid axis for SM80 HD128 non-softcap tiles
    // outside fixed dense deterministic GQA so heads advance the same key tile concurrently.
    constexpr bool HeadInner = Arch == 80 && kHeadDim == 128 && !Has_softcap && (!Deterministic || (Is_causal && !Is_local));
    constexpr bool UseLPTScheduler = Is_causal && !Varlen && !(Arch == 80 && kHeadDim == 128 && Deterministic && !Has_softcap);
#else
    constexpr bool HeadInner = false;
    constexpr bool UseLPTScheduler = Is_causal && !Varlen;
#endif
    using DefaultScheduler = std::conditional_t<
        UseLPTScheduler,
        flash::SingleTileBwdLPTScheduler,
        flash::SingleTileScheduler<Varlen, false /*Split*/, false /*PackGQA*/, kBlockN, HeadInner>
    >;
#endif
    using GroupOrDefaultScheduler = std::conditional_t<
        Deterministic && Is_causal && !Is_local && (GQA || !Varlen) && Arch == 89 && kHeadDim == 256
        && kBlockM == 64 && kBlockN == 128 && std::is_same_v<Element, cutlass::bfloat16_t>
#ifdef FLASHATTENTION_D256_BWD
        && (!MainloopSm80::DirectRowStats || PackedD256)
#endif
        , flash::SingleTileBwdGroupScheduler<Varlen, kBlockN>, DefaultScheduler>;
#ifdef FLASHATTENTION_D256_BWD
    static_assert(!CompactPack || (Varlen && Is_causal && !Deterministic));
    using Scheduler = std::conditional_t<ParallelD256, D256PackedPartitionScheduler,
        std::conditional_t<CompactPack, PackedBwdTileScheduler<kBlockN>,
        std::conditional_t<OrderedD256, BwdKeyPartitionScheduler<kBlockN>, GroupOrDefaultScheduler>>>;
#else
    using Scheduler = GroupOrDefaultScheduler;
#endif
#ifndef FLASHATTENTION_DISABLE_SM90
    using AttnKernel = std::conditional_t<
        Arch >= 90,
        flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<CollectiveMainloop, KernelEpilogue, Scheduler>>,
#ifdef FLASHATTENTION_D256_BWD
        flash::enable_sm80_to_sm89<FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>
#else
        flash::enable_sm80_to_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>
#endif
    >;
#else
#ifdef USE_PPU
    using AttnKernel = std::conditional_t<
        Arch >= 89,
#ifdef FLASHATTENTION_D256_BWD
        flash::enable_sm89<FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>,
        flash::enable_sm80<FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>
#else
        flash::enable_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>,
        flash::enable_sm80<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>
#endif
    >;
#else
#ifdef FLASHATTENTION_D256_BWD
    using AttnKernel = flash::enable_sm80_to_sm89<FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>;
#else
    using AttnKernel = flash::enable_sm80_to_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>;
#endif
#endif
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
        static_cast<ElementAccum*>(params.dq_accum_ptr),
        {seqlen_q_rounded * params.d_rounded, params.h, batch_q},  // shape_dQaccum
        {_1{}, seqlen_q_rounded * params.d_rounded, dq_accum_batch_stride}, // stride_dQaccum
        static_cast<float*>(params.softmax_lse_log2_ptr),
        {seqlen_q_rounded, params.h, batch_q},  // shape_LSE
#ifdef FLASHATTENTION_D256_BWD
        {_1{}, stats_head_stride, !is_varlen_q ? int64_t(params.h) * stats_head_stride : 0},  // stride_LSE_log2
        static_cast<float*>(params.dsoftmax_sum),
        {_1{}, stats_head_stride, !is_varlen_q ? int64_t(params.h) * stats_head_stride : 0},  // stride_dPsum
#else
        {_1{}, seqlen_q_rounded, !is_varlen_q ? params.h * params.seqlen_q_rounded : 0},  // stride_LSE_log2
        static_cast<float*>(params.dsoftmax_sum),
        {_1{}, seqlen_q_rounded, !is_varlen_q ? params.h * params.seqlen_q_rounded : 0},  // stride_dPsum
#endif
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
#ifdef FLASHATTENTION_D256_BWD
    void* dk_accum = params.dk_accum_ptr;
    void* dv_accum = params.dv_accum_ptr;
    int const k_accum_heads = OrderedD256 ? params.h : params.h_k;
    int partitions = 1;
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    if constexpr (OrderedD256) {
        dk_accum = ordered->dk_partials;
        dv_accum = ordered->dv_partials;
        partitions = ordered->partitions;
    }
#endif
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<typename CollectiveEpilogue::Element*>(!GQA ? params.dk_ptr : dk_accum),
#else
    // The case work with GQA is ugly but idk how to fix it.
    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<typename CollectiveEpilogue::Element*>(!GQA ? params.dk_ptr : params.dk_accum_ptr),
#endif
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::ShapedKV {seqlen_k, params.d, params.h, batch_k};  // shape_dK
            } else {
#ifdef FLASHATTENTION_D256_BWD
                return typename CollectiveEpilogue::ShapedKV {seqlen_k_rounded * params.d_rounded, k_accum_heads, batch_k};  // shape_dKaccum
#else
                return typename CollectiveEpilogue::ShapedKV {seqlen_k_rounded * params.d_rounded, params.h_k, batch_k};  // shape_dKaccum
#endif
            }
        }(),
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::StridedKV {params.dk_row_stride, _1{}, params.dk_head_stride, !is_varlen_k ? params.dk_batch_stride : 0};  // stride_dK
            } else {
                return typename CollectiveEpilogue::StridedKV {_1{}, params.d_rounded * seqlen_k_rounded, dk_accum_batch_stride};  // stride_dKaccum
            }
        }(),
#ifdef FLASHATTENTION_D256_BWD
        static_cast<typename CollectiveEpilogue::Element*>(!GQA ? params.dv_ptr : dv_accum),
#else
        static_cast<typename CollectiveEpilogue::Element*>(!GQA ? params.dv_ptr : params.dv_accum_ptr),
#endif
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::ShapedKV {seqlen_k, params.dv, params.h, batch_k};  // shape_dV
            } else {
#ifdef FLASHATTENTION_D256_BWD
                return typename CollectiveEpilogue::ShapedKV {seqlen_k_rounded * params.dv_rounded, k_accum_heads, batch_k};  // shape_dVaccum
#else
                return typename CollectiveEpilogue::ShapedKV {seqlen_k_rounded * params.dv_rounded, params.h_k, batch_k};  // shape_dVaccum
#endif
            }
        }(),
        [&] {
            if constexpr (!GQA) {
                return typename CollectiveEpilogue::StridedKV {params.dv_row_stride, _1{}, params.dv_head_stride, !is_varlen_k ? params.dv_batch_stride : 0};  // stride_dV
            } else {
                return typename CollectiveEpilogue::StridedKV {_1{}, params.dv_rounded * seqlen_k_rounded, dv_accum_batch_stride};  // stride_dVaccum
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
#ifdef FLASHATTENTION_D256_BWD
    if constexpr (CompactPack) {
        // Rounding each sequence separately adds at most one tile per boundary.
        num_blocks_n = cutlass::ceil_div(params.total_k, kBlockN) + params.b - 1;
    }
#endif
    typename flash::TileSchedulerArguments scheduler_args {
#ifdef USE_PPU
        false /* varlen_q */, false /* extreme_varlen_q */,
#endif
#ifdef FLASHATTENTION_D256_BWD
        num_blocks_n, params.h, params.b, partitions,
#else
        num_blocks_n, params.h, params.b, 1 /*num_splits*/,
#endif
        params.h / params.h_k,
        params.seqlen_k,
        params.seqlen_q, params.d, params.dv, sizeof(Element),
#ifdef FLASHATTENTION_D256_BWD
        // The LPT scheduler checks the pointer without reading a tile counter.
        std::is_same_v<Scheduler, flash::SingleTileBwdLPTScheduler>
            ? params.dq_semaphore : params.tile_count_semaphore,
#else
        params.tile_count_semaphore,
#endif
        params.cu_seqlens_k, params.seqused_k
    };

    int device;
    hggcGetDevice(&device);
#ifdef FLASHATTENTION_D256_BWD
    auto kernel_epilogue_args = [&] {
        if constexpr (FusedLocalKv) {
            typename GroupOutputEpilogue::Arguments output {
                static_cast<Element*>(params.dk_ptr),
                {seqlen_k, params.d, params.h_k, batch_k},
                {params.dk_row_stride, _1{}, params.dk_head_stride, params.dk_batch_stride},
                static_cast<Element*>(params.dv_ptr),
                {seqlen_k, params.dv, params.h_k, batch_k},
                {params.dv_row_stride, _1{}, params.dv_head_stride, params.dv_batch_stride},
                params.h, params.b, nullptr, nullptr, nullptr, nullptr
            };
            return typename KernelEpilogue::Arguments {output, static_cast<float*>(dk_accum),
                static_cast<float*>(dv_accum), params.dk_semaphore, int64_t(seqlen_k_rounded) * kHeadDim, params.h_k};
        } else {
            return epilogue_args;
        }
    }();
#else
    auto const& kernel_epilogue_args = epilogue_args;
#endif
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
        mainloop_args, kernel_epilogue_args, {device, params.num_sm}, scheduler_args
    });

#ifdef FLASHATTENTION_D256_BWD
    if constexpr (RawLocalDq) {
        kernel_params.mainloop.local_dq = params.local_dq;
    }
    if constexpr (MainloopSm80::UseLocalDqStripes && std::is_same_v<Scheduler, HeadFirstBwdTileScheduler<Varlen, kBlockN>>) {
        kernel_params.mainloop.local_dq = params.local_dq;
        if (params.local_dq.partials) {
            kernel_params.scheduler.stripe_tiles = 1 << params.local_dq.stripe_shift;
        } else if constexpr (GQA) {
            bool const wide_window = int64_t(params.window_size_left) + params.window_size_right == 1024;
            kernel_params.scheduler.group_k_tiles = params.b == 1
                && params.h == Scheduler::GroupedHeadCount && params.h == 2 * params.h_k
                && params.seqlen_q == params.seqlen_k && params.seqlen_k >= 2048
                && wide_window && num_blocks_n <= Scheduler::MaxGroupedKeyTiles
                && !params.seqused_q && !params.seqused_k;
        }
    }
    if constexpr (ParallelD256) {
        kernel_params.mainloop.pack_plan = ordered->pack_plan;
        if constexpr (StripedD256) {
            kernel_params.mainloop.stripe = {ordered->first_m, ordered->end_m};
        }
        kernel_params.epilogue.accumulate_kv = ordered->accumulate_kv;
        kernel_params.scheduler = {ordered->pack_plan, ordered->pack_ctas};
    }
#endif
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
        if (smem_size >= 48 * 1024) {
            CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<AttnKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params, false /*launch_with_pdl*/);
    }
    CHECK_CUDA_KERNEL_LAUNCH();

#ifdef FLASHATTENTION_D256_BWD
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    if constexpr (OrderedD256) {
        int const group = params.h / params.h_k;
        // In the packed path the first plane already includes the preceding phase.
        bool const accumulate = !ParallelD256 && ordered->accumulate_kv;
        if (!ParallelD256 || group > 1) {
            // A padded THD sequence can end before the advertised final Q chunk.
            int const* live_q = ParallelD256 ? nullptr : params.cu_seqlens_q;
            launch_d256_ordered_sum(static_cast<float*>(params.dk_accum_ptr), ordered->dk_partials,
                                    seqlen_k_rounded * kHeadDim, params.h_k, group, stream, accumulate, live_q);
            launch_d256_ordered_sum(static_cast<float*>(params.dv_accum_ptr), ordered->dv_partials,
                                    seqlen_k_rounded * kHeadDim, params.h_k, group, stream, accumulate, live_q);
        }
    }
#endif
    using PostprocessKernel = FlashAttnBwdPostprocessConvertdQ<TileShape_MK, Element, ElementAccum, ArchTag,
        AttnKernel::CollectiveMainloop::NumMmaThreads,
        typename AttnKernel::CollectiveMainloop::TiledMmadQ,
        AttnKernel::CollectiveMainloop::dQ_swapAB
        , false, OrderedD256, false, ParallelD256, Is_causal || !ParallelD256,
        MainloopSm80::UseLocalDqStripes || RawLocalDq, RawLocalDq
#else
    using PostprocessKernel = flash::FlashAttnBwdPostprocessConvertdQ<TileShape_MK, Element, ElementAccum, ArchTag,
        AttnKernel::CollectiveMainloop::NumMmaThreads,
        typename AttnKernel::CollectiveMainloop::TiledMmadQ,
        AttnKernel::CollectiveMainloop::dQ_swapAB
#endif
        >;
    typename PostprocessKernel::Arguments postprocess_args {
        static_cast<ElementAccum const*>(params.dq_accum_ptr),
        {seqlen_q_rounded * params.d_rounded, params.h, batch_q},  // shape_dQaccum
        {_1{}, seqlen_q_rounded * params.d_rounded, dq_accum_batch_stride}, // stride_dQaccum
        static_cast<Element*>(params.dq_ptr),
        {seqlen_q, params.d, params.h, batch_q},  // shape_dQ
        {params.dq_row_stride, _1{}, params.dq_head_stride, params.dq_batch_stride},  // stride_dQ
        params.scale_softmax,
        params.cu_seqlens_q,
        params.seqused_q
    };
    typename PostprocessKernel::Params postprocess_params = PostprocessKernel::to_underlying_arguments(postprocess_args);
    int num_m_block_postprocess = cute::ceil_div(params.seqlen_q, get<0>(TileShape_MK{}));
#ifdef FLASHATTENTION_D256_BWD
    if constexpr (ParallelD256) {
        postprocess_params.pack_plan = ordered->pack_plan;
        if constexpr (StripedD256) {
            postprocess_params.first_m = ordered->first_m;
            num_m_block_postprocess = ordered->end_m - ordered->first_m;
        }
    } else if constexpr (OrderedD256) {
        postprocess_params.causal_offset = params.seqlen_k - params.seqlen_q;
    }
    if constexpr (RawLocalDq || (MainloopSm80::UseLocalDqStripes
                  && std::is_same_v<Scheduler, HeadFirstBwdTileScheduler<Varlen, kBlockN>>)) {
        postprocess_params.local_dq = params.local_dq;
    }
#endif
    dim3 grid_m_postprocess(num_m_block_postprocess, params.h, params.b);
    int smem_size_postprocess = PostprocessKernel::SharedStorageSize;
    if (smem_size_postprocess >= 48 * 1024) {
        CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PostprocessKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size_postprocess));
    }
    cutlass::kernel_launch<PostprocessKernel>(grid_m_postprocess, PostprocessKernel::MaxThreadsPerBlock, smem_size_postprocess, stream, postprocess_params, false /*launch_with_pdl*/);
    CHECK_CUDA_KERNEL_LAUNCH();

#ifdef FLASHATTENTION_D256_BWD
    if constexpr (GQA && !FusedLocalKv) {
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
        if constexpr (OrderedD256) {
            if (!ordered->final_kv) { return; }
        }
#endif
        using TileShape_NK = cute::Shape<Int<kBlockN>, Int<kHeadDim>>;
        using PostprocessKerneldKV = FlashAttnBwdPostprocessConvertdQ<TileShape_NK, Element, ElementAccum, ArchTag,
#else
    if constexpr (GQA) {
        using TileShape_NK = cute::Shape<Int<kBlockN>, Int<kHeadDim>>;
        using PostprocessKerneldKV = flash::FlashAttnBwdPostprocessConvertdQ<TileShape_NK, Element, ElementAccum, ArchTag,
#endif
            AttnKernel::CollectiveEpilogue::NumEpilogueThreads,
            typename AttnKernel::CollectiveMainloop::TiledMmadKV,
            AttnKernel::CollectiveMainloop::dKV_swapAB,
            // The GQA epilogue leaves the headdim bit3<->bit6 CVT permutation in dKaccum/dVaccum for
            // hdim256; undo it here, on the read side.
            AttnKernel::CollectiveEpilogue::Use_CVT_SWZL_LD && kHeadDim == 256
#ifdef FLASHATTENTION_D256_BWD
            , false /*OrderedDq*/, OrderedD256 && !ParallelD256 /*LocalAccum*/
#endif
            >;
        typename PostprocessKerneldKV::Arguments postprocess_dK_args {
            static_cast<ElementAccum const*>(params.dk_accum_ptr),
            {seqlen_k_rounded * params.d_rounded, params.h_k, batch_k},  // shape_dKaccum
            {_1{}, seqlen_k_rounded * params.d_rounded, dk_accum_batch_stride},  // stride_dKaccum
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
            {_1{}, seqlen_k_rounded * params.dv_rounded, dv_accum_batch_stride},  // stride_dVaccum
            static_cast<Element*>(params.dv_ptr),
            {seqlen_k, params.dv, params.h_k, batch_k},  // shape_dV
            {params.dv_row_stride, _1{}, params.dv_head_stride, params.dv_batch_stride},  // stride_dV
            1.f,
            params.cu_seqlens_k,
            params.seqused_k
        };
        typename PostprocessKerneldKV::Params postprocess_dV_params = PostprocessKerneldKV::to_underlying_arguments(postprocess_dV_args);
        int num_n_block_postprocess = cute::ceil_div(params.seqlen_k, get<0>(TileShape_NK{}));
#ifdef FLASHATTENTION_D256_BWD
        if constexpr (RawLocalDq) {
            using PairKernel = FlashAttnBwdPostprocessKvPair<PostprocessKerneldKV>;
            typename PairKernel::Params const pair{postprocess_dK_params, postprocess_dV_params};
            dim3 const grid(num_n_block_postprocess, params.h_k, params.b * 2);
            int const smem = PairKernel::SharedStorageSize;
            CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PairKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
            cutlass::kernel_launch<PairKernel>(grid, PairKernel::MaxThreadsPerBlock, smem, stream, pair, false /*launch_with_pdl*/);
            CHECK_CUDA_KERNEL_LAUNCH();
            return;
        }
#endif
        dim3 grid_n_postprocess(num_n_block_postprocess, params.h_k, params.b);
        int smem_size_postprocess = PostprocessKerneldKV::SharedStorageSize;
        if (smem_size_postprocess >= 48 * 1024) {
            CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PostprocessKerneldKV>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size_postprocess));
        }
        cutlass::kernel_launch<PostprocessKerneldKV>(grid_n_postprocess, PostprocessKerneldKV::MaxThreadsPerBlock, smem_size_postprocess, stream, postprocess_dK_params, false /*launch_with_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
        cutlass::kernel_launch<PostprocessKerneldKV>(grid_n_postprocess, PostprocessKerneldKV::MaxThreadsPerBlock, smem_size_postprocess, stream, postprocess_dV_params, false /*launch_with_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    }

}

template<int Arch, typename T, int kBlockM, int kBlockN, int kHeadDim, bool Is_causal, bool Is_local, bool Has_softcap,
         int Stages_dO=2, int Stages_dS_or_QSm80=2,
         bool SdP_swapAB=true, bool dKV_swapAB=false, bool dQ_swapAB=false,
         int NumMmaWarpGroups=2, int AtomLayoutMSdP=1, int AtomLayoutNdKV=2, int AtomLayoutMdQ=1,
         bool V_in_regs=false>
void run_mha_bwd_dispatch(Flash_bwd_params &params, hggcStream_t stream) {
#ifdef FLASHATTENTION_D256_BWD
    static constexpr bool SupportsLocalDeterminism = Arch == 89 && kHeadDim == 256;
    VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k, Varlen, [&] {
        BOOL_SWITCH(params.h != params.h_k, GQA, [&] {
            BOOL_SWITCH(params.deterministic && (!Is_local || SupportsLocalDeterminism), Deterministic, [&] {
#else
    VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k, Varlen, [&] {
        BOOL_SWITCH(params.h != params.h_k, GQA, [&] {
            // Sliding-window (local) tiles skip a different m_block range per n_block, which the
            // n_block-ordered dQ semaphore protocol cannot represent without extra arrives; keep
            // local attention non-deterministic until that is implemented.
            BOOL_SWITCH(params.deterministic && !Is_local, Deterministic, [&] {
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

#ifdef FLASHATTENTION_D256_BWD
} // namespace flash::d256_bwd
using flash::d256_bwd::run_mha_bwd_hdim256;

// Emit the non-template launchers in exactly one generated translation unit.
#ifdef FLASHATTENTION_D256_BWD_IMPL
// The FP32 planes are laid out contiguously, and each thread owns one vector.
static __global__ void reduce_d256_ordered_partials(
        float4* destination, float4 const* source, int vectors, int parts, bool accumulate,
        int const* cu_seqlens_q) {
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors || (cu_seqlens_q && __ld_smem(cu_seqlens_q + 1) == __ld_smem(cu_seqlens_q))) { return; }
    int const group = blockIdx.y;
    float4 const* input = source + int64_t(group) * vectors * parts;
    float4 sum = accumulate ? destination[int64_t(group) * vectors + i] : input[i];
    for (int part = accumulate ? 0 : 1; part < parts; ++part) {
        float4 const value = input[int64_t(part) * vectors + i];
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
    }
    destination[int64_t(group) * vectors + i] = sum;
}


void launch_d256_ordered_sum(float* destination, float const* source,
                             int elements, int groups, int parts, hggcStream_t stream, bool accumulate,
                             int const* cu_seqlens_q) {
    int const vectors = elements / 4;
    constexpr int threads = 256;
    dim3 const grid(cutlass::ceil_div(vectors, threads), groups);
    reduce_d256_ordered_partials<<<grid, threads, 0, stream>>>(
        reinterpret_cast<float4*>(destination), reinterpret_cast<float4 const*>(source),
        vectors, parts, accumulate, cu_seqlens_q);
    CHECK_CUDA_KERNEL_LAUNCH();
}

// A full-window K tile visits every Q tile. A causal tile n only visits
// m_tiles - 2 * n Q tiles. Both costs include the dK/dV epilogue.
static __host__ __device__ int64_t d256_packed_tile_work(int m_tiles, int n_tiles, bool causal, int first_m = 0) {
    int64_t const work = int64_t(n_tiles) * (int64_t(m_tiles) + (causal ? 5 - n_tiles : 4));
    // Account for Q tiles before this stripe that causal masking would otherwise visit.
    int const prefix = std::min(n_tiles, first_m / 2);
    return work - int64_t(prefix) * (first_m - prefix + 1);
}

static __host__ __device__ int d256_packed_cut(int m_tiles, int lo, int hi, int64_t work, bool causal, int first_m = 0) {
    if (!causal) {
        int const n = (work + m_tiles + 3) / (m_tiles + 4);
        return n < lo ? lo : (n > hi ? hi : n);
    }
    while (lo < hi) {
        int const mid = lo + (hi - lo) / 2;
        if (d256_packed_tile_work(m_tiles, mid, true, first_m) < work) { lo = mid + 1; }
        else { hi = mid; }
    }
    return lo;
}

int64_t d256_packed_dq_workspace_rows(int total_q, int max_q, int batches, int heads, int ctas, bool causal) {
    constexpr int block_m = 64, block_n = 128;
    int const max_m = cute::ceil_div(max_q, block_m);
    int const max_n = cute::ceil_div(max_q, block_n);
    int const groups = batches * heads;
    if (total_q == int64_t(batches) * max_q) {
        // All lengths are known. Count the active Q rows at the same cuts as the device plan.
        int64_t const group_work = d256_packed_tile_work(max_m, max_n, causal);
        int64_t tiles = int64_t(groups) * max_m;
        for (int cta = 1; cta < ctas; ++cta) {
            int64_t const work = (group_work * groups * cta / ctas) % group_work;
            if (work == 0) { continue; }
            int const n = d256_packed_cut(max_m, 1, max_n, work, causal);
            if (n < max_n) { tiles += causal ? max_m - 2 * n : max_m; }
        }
        return tiles * block_m;
    }

    int64_t const min_m_sum = cute::ceil_div(total_q, block_m);
    int64_t const max_m_sum = std::min(min_m_sum + batches - 1, int64_t(batches) * max_m);
    if (!causal) {
        // A boundary can add one plane, but a group cannot have more
        // planes than K tiles. The latter bound matters for short packs
        // replayed with a large max_seqlen.
        int64_t const rows = max_m_sum * heads;
        int64_t const extra = std::min(int64_t(ctas - 1) * max_m, rows * (max_n - 1));
        return (rows + extra) * block_m;
    }
    // A causal group of height m costs at least m * (m + 10) / 4. Convexity bounds
    // the total work and therefore the spacing of successive cuts.
    int64_t const min_spacing = heads * min_m_sum * (min_m_sum + 10 * batches) / (4 * batches) / ctas;
    int skipped_rows[D256PackedBwdPlan::MaxCtas - 1];
    for (int cut = 0; cut < ctas - 1; ++cut) {
        // Using the largest height bounds how early the cut can be in any group.
        skipped_rows[cut] = 2 * d256_packed_cut(max_m, 1, max_n, cut * min_spacing, true);
    }

    // Select the largest possible suffixes subject to the total length bound.
    // Their sum is convex in the heights, so its maximum fills the longest
    // groups first, with at most one shorter sequence.
    int const full_groups = int(max_m_sum / max_m) * heads;
    int const tail_m = int(max_m_sum % max_m);
    int64_t tiles = max_m_sum * heads;
    int full = 0, tail = 0;
    for (int cut = 0; cut < ctas - 1; ++cut) {
        int const full_suffix = full_groups ? max_m - skipped_rows[full / full_groups] : 0;
        int const tail_suffix = tail_m - skipped_rows[tail / heads];
        if (full_suffix <= 0 && tail_suffix <= 0) { break; }
        if (full_suffix >= tail_suffix) {
            tiles += full_suffix;
            ++full;
        } else {
            tiles += tail_suffix;
            ++tail;
        }
    }
    return tiles * block_m;
}

static __global__ void prepare_d256_packed_bwd_plan(
        D256PackedBwdPlan* plan, int const* cu_seqlens, int batches, int heads, int ctas, bool causal,
        int first_m, int end_m, int spare_tiles) {
    int m_tiles[8], n_tiles[8];
    int64_t total = 0;
    int begin = __ld_smem(cu_seqlens);
    for (int b = 0; b < batches; ++b) {
        int const end = __ld_smem(cu_seqlens + b + 1);
        m_tiles[b] = std::min(cute::ceil_div(end - begin, 64), end_m);
        n_tiles[b] = m_tiles[b] > first_m ? cute::ceil_div(m_tiles[b], 2) : 0;
        // Keep one dQ plane for each nonempty group before splitting any K range.
        spare_tiles -= heads * std::max(0, m_tiles[b] - first_m);
        total += heads * d256_packed_tile_work(m_tiles[b], n_tiles[b], causal, first_m);
        begin = end;
    }

    int const groups = batches * heads;
    int group = 0, n = 0, parts = 0, first_job = 0, jobs = 0, dq_tiles = 0;
    int64_t prefix = 0;
    for (int cta = 0; cta < ctas; ++cta) {
        plan->cta_jobs[cta] = jobs;
        int64_t const target = (total / ctas) * (cta + 1) + (total % ctas) * (cta + 1) / ctas;
        while (group < groups) {
            int const batch = group / heads;
            int const m = m_tiles[batch], end = n_tiles[batch];
            if (end == 0) {
                plan->groups[group++] = {jobs, 0};
                continue;
            }
            if (prefix + d256_packed_tile_work(m, n, causal, first_m) >= target) { break; }
            int next = end;
            int64_t const group_work = d256_packed_tile_work(m, end, causal, first_m);
            if (prefix + group_work > target) {
                // Round to the next whole K tile, preserving a disjoint range for each CTA.
                next = d256_packed_cut(m, n + 1, end, target - prefix, causal, first_m);
            }
            if (next < end) {
                // A padded or replayed input can have fewer live rows than its
                // capacity. Only split when the new suffix fits in scratch.
                int const suffix = m - (causal ? std::max(first_m, 2 * next) : 0);
                if (suffix <= spare_tiles) { spare_tiles -= suffix; }
                else { next = end; }
            }
            if (parts == 0) { first_job = jobs; }
            // The kernel addresses each plane relative to the causal diagonal.
            int const diagonal = causal ? 2 * n : 0;
            int const first = std::max(first_m, diagonal);
            plan->jobs[jobs++] = {batch, group % heads, n, next, parts++, dq_tiles + diagonal - first};
            dq_tiles += m - first;
            n = next;
            if (n == end) {
                plan->groups[group++] = {first_job, parts};
                prefix += group_work;
                n = parts = 0;
            }
        }
    }
    plan->cta_jobs[ctas] = jobs;
}

void prepare_d256_packed_bwd(D256PackedBwdPlan* plan, int const* cu_seqlens,
                           int batches, int heads, int ctas, bool causal, int first_m, int end_m,
                           int workspace_tiles, hggcStream_t stream) {
    prepare_d256_packed_bwd_plan<<<1, 1, 0, stream>>>(plan, cu_seqlens, batches, heads, ctas, causal, first_m, end_m, workspace_tiles);
    CHECK_CUDA_KERNEL_LAUNCH();
}

static __global__ void prepare_d256_thd_chunks_kernel(int* chunks, int const* cu_seqlens,
                                                          int count, int chunk_rows) {
    int const chunk = threadIdx.x;
    if (chunk >= count) { return; }
    int const live_rows = __ld_smem(cu_seqlens + 1);
    int const start = chunk * chunk_rows;
    int const end = int(std::min<int64_t>(live_rows, int64_t(start) + chunk_rows));
    int* seq = chunks + 4 * chunk;
    seq[0] = seq[2] = 0;
    seq[1] = std::max(0, end - start);
    seq[3] = end;
}

void prepare_d256_thd_chunks(int* chunks, int const* cu_seqlens, int count, int chunk_rows,
                            hggcStream_t stream) {
    prepare_d256_thd_chunks_kernel<<<1, 32, 0, stream>>>(chunks, cu_seqlens, count, chunk_rows);
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_d256_ordered_bwd(Flash_bwd_params& params, D256OrderedBwdWorkspace const& workspace,
                         hggcStream_t stream) {
    if (workspace.pack_plan) {
        auto launch_packed = [&](auto causal, auto striped) {
            flash::d256_bwd::run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                          decltype(causal)::value, false, false, true, true, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false, true,
                          false /*D256Batched*/, false /*CompactPack*/, false /*PackedD256*/,
                          true /*ParallelD256*/, 0, false, decltype(striped)::value>(params, stream, &workspace);
        };
        // Keep stripe bounds out of the full-range K tile loop.
        if (workspace.end_m > 0) { launch_packed(std::true_type{}, std::true_type{}); }
        else if (params.is_causal) { launch_packed(std::true_type{}, std::false_type{}); }
        else { launch_packed(std::false_type{}, std::false_type{}); }
        return;
    }
    flash::d256_bwd::run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                  true, false, false, true, true, true,
                  1, 2, false, false, false, 4, 4, 2, 2, false, true>(params, stream, &workspace);
}

void run_d256_pipelined_bwd(Flash_bwd_params& params, hggcStream_t stream) {
    bool const packed = params.cu_seqlens_q && params.cu_seqlens_k;
    // Interleave independent batch/head groups for short fixed-length batches as well.
    bool const short_batch = !params.cu_seqlens_q && !params.cu_seqlens_k
        && params.b > 1 && params.seqlen_q == params.seqlen_k && params.seqlen_q <= 4096;
    if (params.deterministic && (packed || short_batch)) {
        flash::d256_bwd::run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, true, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false,
                      false /*OrderedD256*/, true /*D256Batched*/, false /*CompactPack*/, true /*PackedD256*/>(params, stream);
    } else if (params.deterministic && (params.cu_seqlens_q || params.b > 1)) {
        flash::d256_bwd::run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, true, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false,
                      false /*OrderedD256*/, true /*D256Batched*/>(params, stream);
    } else if (params.deterministic) {
        flash::d256_bwd::run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, false, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false>(params, stream);
    } else {
        constexpr int kBlockN = 128;
        // Keep the per-CTA sequence scan short and compact only sparse grids.
        bool const compact_pack = params.cu_seqlens_k && params.b > 1 && params.b <= 8
            && params.seqlen_q <= 4096 && params.seqlen_k <= 4096
            && 2 * (cutlass::ceil_div(params.total_k, kBlockN) + params.b - 1)
                <= params.b * cutlass::ceil_div(params.seqlen_k, kBlockN);
        if (compact_pack) {
            flash::d256_bwd::run_flash_bwd<89, 256, 64, kBlockN, cutlass::bfloat16_t,
                          true, false, false, true, false, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false,
                          false /*OrderedD256*/, false /*D256Batched*/, true /*CompactPack*/>(params, stream);
        } else {
            flash::d256_bwd::run_flash_bwd<89, 256, 64, kBlockN, cutlass::bfloat16_t,
                          true, false, false, true, false, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false>(params, stream);
        }
    }
}
#endif
#endif
