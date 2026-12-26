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

// Give each (K tile, query head within a KV group) a phase. Two
// contributors to the same dQ tile or dK/dV tile must have distinct phases.
template<bool Varlen, int kBlockN>
struct LocalBwdScheduler : flash::SingleTileScheduler<Varlen, false, false, kBlockN> {
    using Base = flash::SingleTileScheduler<Varlen, false, false, kBlockN>;
    using Base::Base;
    using WorkTileInfo = typename Base::WorkTileInfo;
    struct Params : Base::Params { int phase = 0, phases = 1; };
    static Params to_underlying_arguments(flash::TileSchedulerArguments const& a) {
        return {Base::to_underlying_arguments(a)};
    }
    template<bool Producer>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        if (p.phases == 1) { return Base::template get_initial_work<Producer>(p); }
        // Colour by (n - head_in_group) mod phases. If the group is
        // wider than the window, enumerate K instead of query heads.
        int const ratio = p.qhead_per_khead;
        int const batch = blockIdx.z;
        int n, head;
        if (p.phases == ratio) {
            n = blockIdx.x;
            head = int(blockIdx.y) * ratio + (n + ratio - p.phase) % ratio;
        } else {
            head = blockIdx.y;
            n = int(blockIdx.x) * p.phases + (p.phase + head % ratio) % p.phases;
        }
        int const length = !Varlen ? p.seqlen : p.seqused ? p.seqused[batch]
            : p.cu_seqlens ? p.cu_seqlens[batch + 1] - p.cu_seqlens[batch] : p.seqlen;
        return {n, head, n < cute::ceil_div(length, kBlockN) ? batch : -1, 0};
    }
};

template <int Arch, int kHeadDim, int kBlockM, int kBlockN, typename Element,
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool Deterministic, bool GQA,
          int Stages_dO=2, int Stages_dS_or_QSm80=2,
          bool SdP_swapAB=true, bool dKV_swapAB=false, bool dQ_swapAB=false,
          int NumMmaWarpGroups=2, int AtomLayoutMSdP=1, int AtomLayoutNdKV=2, int AtomLayoutMdQ=1,
          bool V_in_regs=false, bool FusedLocalKv=false, bool RawLocalDq=false, bool ReverseQ=false>
void run_flash_bwd(Flash_bwd_params &params, hggcStream_t stream) {
    static_assert(!(Is_causal && Is_local), "Is_causal and Is_local cannot be true at the same time.");
    // Only HD256 instantiations need the window-specific dQ workspace
    // and ordered writes. Keep unrelated head dimensions on the original code.
    // Raw contributions use only two additions per location before the
    // ordered replay. They share the existing zeroed dK/dV buffers for GQA pairs.
    static constexpr bool OrderedWindow = Arch == 89 && kHeadDim == 256 && Is_local && Deterministic
        && kBlockM == 64 && kBlockN == 128 && !Has_softcap;
    static constexpr bool LocalOrdered = OrderedWindow && !Varlen;
    // Specialize the Q sweep so the inner loop and prefetch have
    // compile-time strides. Both directions keep K in increasing order.
    if constexpr (OrderedWindow
                  && !RawLocalDq && !FusedLocalKv && !ReverseQ) {
        if (params.d256_reverse_q) {
            return run_flash_bwd<Arch, kHeadDim, kBlockM, kBlockN, Element,
                Is_causal, Is_local, Has_softcap, Varlen, Deterministic, GQA,
                Stages_dO, Stages_dS_or_QSm80, SdP_swapAB, dKV_swapAB, dQ_swapAB,
                NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ,
                V_in_regs, false, false, true>(params, stream);
        }
    }
    if constexpr (LocalOrdered && !RawLocalDq && !FusedLocalKv && !ReverseQ && std::is_same_v<Element, cutlass::bfloat16_t>) {
        if (params.local_dq.stripe_shift == D256LocalDqWorkspace::RawContributions) {
            return run_flash_bwd<Arch, kHeadDim, kBlockM, kBlockN, Element,
                Is_causal, Is_local, Has_softcap, Varlen, Deterministic, GQA,
                Stages_dO, Stages_dS_or_QSm80, SdP_swapAB, dKV_swapAB, dQ_swapAB,
                NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ,
                V_in_regs, false, true>(
                    params, stream);
        }
        if constexpr (GQA) {
            if (params.d256_fused_local_kv) {
                return run_flash_bwd<Arch, kHeadDim, kBlockM, kBlockN, Element,
                    Is_causal, Is_local, Has_softcap, Varlen, Deterministic, GQA,
                    Stages_dO, Stages_dS_or_QSm80, SdP_swapAB, dKV_swapAB, dQ_swapAB,
                    NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ,
                    V_in_regs, true>(params, stream);
            }
        }
    }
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
            SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs, RawLocalDq, FusedLocalKv, ReverseQ>
    >;
#else
    using CollectiveMainloop =
        flash::CollectiveMainloopBwdSm80<Stages, Stages_dO, TileShape_MNK, Element, ElementAccum, ArchTag,
            Is_causal, Is_local, Has_softcap, Varlen, Deterministic,
            SdP_swapAB, dKV_swapAB, dQ_swapAB, NumMmaWarpGroups, AtomLayoutMSdP, AtomLayoutNdKV, AtomLayoutMdQ, V_in_regs, RawLocalDq, FusedLocalKv, ReverseQ>;
#endif
    constexpr bool HeadMajorDqFlags = CollectiveMainloop::HeadMajorDqFlags;
    using TileShape_MK = cute::Shape<Int<kBlockM>, Int<kHeadDim>>;
    int num_m_block = cute::ceil_div(params.seqlen_q, kBlockM);
    // The last segment needs no trailing gap. Use a prefix lookup when it
    // eliminates at least one wave of padded blocks on this device.
    int const packed_m = cute::ceil_div(params.total_q, kBlockM) + params.b - 1;
    int const packed_n = cute::ceil_div(params.total_k, kBlockN) + params.b - 1;
    // Prefix gaps are address space only. Count full-tile equivalents
    // independently of empty samples and caller-provided maxima.
    int64_t const key_tiles = is_varlen_k ? cute::ceil_div(params.total_k, kBlockN)
        : int64_t(params.b) * cute::ceil_div(params.seqlen_k, kBlockN);
    auto saves_wave = [&](int dense, int packed) {
        return params.num_sm > 0 && int64_t(params.b) * dense - packed >= cute::ceil_div(params.num_sm, params.h);
    };
    bool const compact_q = ReverseQ && Varlen && GQA && is_varlen_q && saves_wave(num_m_block, packed_m);
    auto prepare_with = [&](auto full_tile) {
        // On a full square grid, defer the initial dQ store to its
        // first K contributor. Partial and packed grids keep the clear.
        constexpr bool init_dq = ReverseQ && !Varlen && decltype(full_tile)::value;
        using PreprocessKernel = flash::FlashAttnBwdPreprocess<TileShape_MK, Element, ElementAccum, ArchTag,
            !init_dq, Varlen, HeadMajorDqFlags, decltype(full_tile)::value>;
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
            RawLocalDq ? nullptr : params.dq_semaphore,
            params.cu_seqlens_q,
            params.seqused_q
        };
        typename PreprocessKernel::Params preprocess_params = PreprocessKernel::to_underlying_arguments(preprocess_args);
        dim3 grid_m(num_m_block, params.h, params.b);
        if constexpr (FusedLocalKv) {
            using Paired = flash::FlashAttnBwdPreprocessKvGroup<PreprocessKernel, decltype(full_tile)::value>;
            typename Paired::Params paired {preprocess_params, params.dk_semaphore,
                cute::ceil_div(params.seqlen_k, kBlockN), params.h_k,
                // Pre-clear only the Q prefix shared by ordered K tiles without replay.
                (params.seqlen_k <= kBlockN || params.local_dq.partials) ? 0
                    : kBlockN / kBlockM + cute::ceil_div(params.window_size_left, kBlockM)};
            if constexpr (decltype(full_tile)::value) { grid_m = dim3(params.h, num_m_block, params.b); }
            cutlass::kernel_launch<Paired>(grid_m, Paired::MaxThreadsPerBlock, Paired::SharedStorageSize, stream, paired, false /*launch_with_pdl*/);
        } else if constexpr (ReverseQ && Varlen && GQA) {
            using Packed = flash::FlashAttnBwdPreprocessPackedKv<PreprocessKernel>;
            if (compact_q) { grid_m = dim3(packed_m, params.h, 1); }
            typename Packed::Params const packed{preprocess_params,
                static_cast<float4*>(params.dk_accum_ptr), static_cast<float4*>(params.dv_accum_ptr),
                int64_t(total_k_padded_rounded) * params.h_k * (kHeadDim / 4),
                params.dk_semaphore, 2LL * params.b * params.h_k * cute::ceil_div(params.seqlen_k, kBlockN)};
            cutlass::kernel_launch<Packed>(grid_m, Packed::MaxThreadsPerBlock, Packed::SharedStorageSize,
                                           stream, packed, false /*launch_with_pdl*/);
        } else {
            cutlass::kernel_launch<PreprocessKernel>(grid_m, PreprocessKernel::MaxThreadsPerBlock, PreprocessKernel::SharedStorageSize, stream, preprocess_params, false /*launch_with_pdl*/);
        }
        CHECK_CUDA_KERNEL_LAUNCH();
    };
    if constexpr (LocalOrdered) {
        if (params.d == kHeadDim && params.dv == kHeadDim && !params.seqused_q
            && params.seqlen_q % kBlockM == 0 && num_m_block <= 65535) {
            prepare_with(std::true_type{});
        } else {
            prepare_with(std::false_type{});
        }
    } else {
        prepare_with(std::false_type{});
    }

    using CollectiveEpilogue = std::conditional_t<
        !GQA,
        flash::CollectiveEpilogueBwd<TileShape_MNK, Element, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, dKV_swapAB, NumMmaWarpGroups * (Arch >= 90 ? 1 : cutlass::NumWarpsPerWarpGroup) / AtomLayoutNdKV>,
        flash::CollectiveEpilogueBwdGQA<TileShape_MNK, ElementAccum, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen,
            Deterministic && !RawLocalDq && !FusedLocalKv, OrderedWindow && !RawLocalDq && !FusedLocalKv>
    >;
#if defined(USE_PPU) && USE_AIU
    using GroupOutputEpilogue = flash::CollectiveEpilogueBwd<TileShape_MNK, Element, ArchTag,
        CollectiveMainloop::NumMmaThreads, Varlen, dKV_swapAB,
        NumMmaWarpGroups * (Arch >= 90 ? 1 : cutlass::NumWarpsPerWarpGroup) / AtomLayoutNdKV>;
    using KernelEpilogue = std::conditional_t<FusedLocalKv,
        flash::CollectiveEpilogueBwdGQAGroup<GroupOutputEpilogue>, CollectiveEpilogue>;
#else
    using KernelEpilogue = CollectiveEpilogue;
#endif
#ifdef USE_PPU
    // Schedule independent heads on the inner grid axis for SM80 HD128 non-softcap tiles
    // outside fixed dense deterministic GQA so heads advance the same key tile concurrently.
    constexpr bool HeadInner = Arch == 80 && kHeadDim == 128 && !Has_softcap && (!Deterministic || (Is_causal && !Is_local));
    constexpr bool UseLPTScheduler = Is_causal && !Varlen && !(Arch == 80 && kHeadDim == 128 && Deterministic && !Has_softcap);
#else
    constexpr bool HeadInner = false;
    constexpr bool UseLPTScheduler = Is_causal && !Varlen;
#endif
    using StandardScheduler = std::conditional_t<
        UseLPTScheduler,
        flash::SingleTileBwdLPTScheduler,
        flash::SingleTileScheduler<Varlen, false /*Split*/, false /*PackGQA*/, kBlockN, HeadInner>
    >;
#ifdef USE_PPU
    static constexpr bool OrderWindow = !Deterministic && Is_local && Arch == 89 && kHeadDim == 256;
#else
    static constexpr bool OrderWindow = false;
#endif
#if defined(USE_PPU) && USE_AIU
    using LocalScheduler = std::conditional_t<Arch == 89 && kHeadDim == 256 && Is_local && Deterministic && !RawLocalDq,
        flash::HeadFirstBwdTileScheduler<Varlen, kBlockN, FusedLocalKv>, StandardScheduler>;
#else
    using LocalScheduler = StandardScheduler;
#endif
    using DefaultScheduler = std::conditional_t<OrderWindow, LocalBwdScheduler<Varlen, kBlockN>, LocalScheduler>;
    using Scheduler = std::conditional_t<
        Deterministic && Is_causal && !Is_local && (GQA || !Varlen) && Arch == 89 && kHeadDim == 256
        && kBlockM == 64 && kBlockN == 128 && std::is_same_v<Element, cutlass::bfloat16_t>,
        flash::SingleTileBwdGroupScheduler<Varlen, kBlockN>, DefaultScheduler>;
#ifndef FLASHATTENTION_DISABLE_SM90
    using AttnKernel = std::conditional_t<
        Arch >= 90,
        flash::enable_sm90_or_later<flash::FlashAttnBwdSm90<CollectiveMainloop, KernelEpilogue, Scheduler>>,
        flash::enable_sm80_to_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>
    >;
#else
#ifdef USE_PPU
    using AttnKernel = std::conditional_t<
        Arch >= 89,
        flash::enable_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>,
        flash::enable_sm80<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>
    >;
#else
    using AttnKernel = flash::enable_sm80_to_sm89<flash::FlashAttnBwdSm80<CollectiveMainloop, KernelEpilogue, Scheduler>>;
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
        // Limit the packed launch only. Keep the original semaphore strides.
        ReverseQ && Varlen ? std::min(num_blocks_n, cute::ceil_div(params.total_k, kBlockN)) : num_blocks_n,
        params.h, params.b, 1 /*num_splits*/,
        params.h / params.h_k,
        params.seqlen_k,
        params.seqlen_q, params.d, params.dv, sizeof(Element),
        params.tile_count_semaphore, params.cu_seqlens_k, params.seqused_k
    };

    int device;
    hggcGetDevice(&device);
#if defined(USE_PPU) && USE_AIU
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
            return typename KernelEpilogue::Arguments {output, static_cast<float*>(params.dk_accum_ptr),
                static_cast<float*>(params.dv_accum_ptr), params.dk_semaphore, num_blocks_n, params.h_k};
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

    if constexpr (LocalOrdered) {
        kernel_params.mainloop.local_dq = params.local_dq;
    }
    if constexpr (OrderedWindow && GQA && !RawLocalDq && !FusedLocalKv && !ReverseQ) {
        kernel_params.scheduler.key_first = params.h <= 65535
            && int64_t(params.window_size_left) + params.window_size_right <= kBlockN;
    }
    if constexpr (LocalOrdered && !RawLocalDq && !ReverseQ) {
        auto& schedule = kernel_params.scheduler;
        int64_t const planes = int64_t(params.b) * params.h;
        // Interleave batches while a single wave lacks independent work.
        // Longer, unfused reductions benefit from keeping one sample in cache.
        schedule.batch_first = params.seqlen_q == params.seqlen_k
            && (FusedLocalKv || 2 * planes < params.num_sm);
        if (params.local_dq.partials) {
            schedule.stripe_tiles = 1 << params.local_dq.stripe_shift;
        } else {
            // A partial head group costs idle CTAs and can stall the next
            // reduction. Only accept that cost with a fused store and enough
            // window overlap to reuse Q and dO across two K groups.
            constexpr int span = Scheduler::KeysPerGroup * kBlockN;
            int64_t const band = int64_t(params.window_size_left) + params.window_size_right;
            int64_t const rounded = cute::round_up(params.h, Scheduler::HeadsPerGroup);
            bool const dense = params.h == rounded
                || (FusedLocalKv && band >= 2 * span && int64_t(params.h) * 4 >= rounded * 3);
            // Adjacent K tiles reuse Q and dO in broad MHA bands. With
            // only two dQ contributors, spreading heads across the same
            // grid also shortens the ordered dK/dV queue on long grids.
            bool const groupable = params.seqlen_q == params.seqlen_k
                && num_blocks_n <= Scheduler::MaxGroupedKeyTiles;
            schedule.wide_tiles = groupable && ((!GQA && band >= 8 * span && num_blocks_n >= 2 * params.num_sm)
                || (schedule.key_first && num_blocks_n >= params.num_sm));
            // Interleave K tiles before a long reduction can fill the wave
            // with heads waiting on a single KV block.
            schedule.group_k_tiles = groupable && dense && GQA && band >= span
                && (planes * 4 >= 3 * params.num_sm || params.h / params.h_k > Scheduler::HeadsPerGroup);
        }
    }
    if constexpr (ReverseQ && Varlen) {
        auto& order = kernel_params.scheduler;
        // Prefix gaps bound addresses, not work. Count the two clipped
        // window edges separately when estimating the independent interior.
        int64_t const group = params.h / params.h_k;
        int64_t const waits = group * (group - 1) / 2;
        int64_t const frontier = key_tiles - 1;
        int64_t const full = is_varlen_k ? params.total_k / kBlockN
            : int64_t(params.b) * (params.seqlen_k / kBlockN);
        int64_t const overlap = 1LL + cute::ceil_div(params.window_size_left, kBlockN)
            + cute::ceil_div(params.window_size_right, kBlockN);
        int64_t const band = (int64_t(params.window_size_left) + params.window_size_right + kBlockN - 1) / kBlockN;
        bool const interior_wave = (full - overlap) * params.h >= params.num_sm;
        bool const kv_wave = key_tiles * params.h_k >= params.num_sm;
        bool const pool_kv = !kv_wave && frontier * group < params.num_sm;
        // Each hand-off involves a publisher and a waiter. Count both
        // across independent KV heads only if each group fills a wave.
        int64_t const handoffs = 2 * waits;
        bool const congested = params.d256_interleave_keys || handoffs >= params.num_sm
            || (handoffs * params.h_k >= params.num_sm && frontier * group >= params.num_sm);
        // A partial K tile can start work, but cannot hide a full wave
        // of hand-offs. Under contention require complete K intervals.
        int64_t const ready = congested ? full - 1 : frontier;
        bool const spread = params.h <= 65535 && (params.d256_interleave_keys || kv_wave || interior_wave
            || (ready * params.h >= params.num_sm && 2 * band < key_tiles && (pool_kv || waits >= overlap)));
        // Price prefix search separately from the order. A saturated
        // interior can hide the lookup while KV publishers underfill
        // the SMs. Otherwise pay for a wave and the segment gaps.
        int64_t const dense = int64_t(params.b) * order.num_blocks;
        int64_t const wave = cute::ceil_div(params.num_sm, params.h);
        bool const span_batches = congested && key_tiles < handoffs;
        // With a full wave of keys per head, switching from adjacent K
        // blocks to prefix lookups has to save at least that wave.
        int64_t const lookup = interior_wave && !kv_wave ? 0 : std::max<int64_t>(params.b - 1,
            congested && key_tiles >= params.num_sm ? params.num_sm : wave);
        bool const compact = is_varlen_k && packed_n <= 65535 && packed_n <= dense
            && ((span_batches && spread) || dense - packed_n >= wave + lookup);
        if (compact) { order.packed_tiles = packed_n; }
        if (spread && (compact || (congested && params.b <= 65535))) {
            order.key_first = !compact && !span_batches;
            order.batch_first = !order.key_first;
            if (pool_kv) { order.packed_group = order.qhead_per_khead; }
        }
    }
    if constexpr (ReverseQ && !Varlen) {
        auto& order = kernel_params.scheduler;
        int64_t const planes = int64_t(params.h) * params.b;
        // Spread small MHA frontiers across batches. Adjacent K groups
        // reuse Q and dO only when those groups can fill a wave, or
        // when they separate dependent heads of the same KV reduction.
        order.batch_first = params.d256_interleave_keys;
        order.wide_tiles = params.d256_interleave_keys && num_blocks_n <= Scheduler::MaxGroupedKeyTiles
            && (GQA || planes * Scheduler::KeysPerGroup >= params.num_sm);
    }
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
        int phases = 1;
        if constexpr (OrderWindow) {
            if (params.deterministic) {
                // A Q tile spans at most this many K tiles, including both partial ends.
                int const span = (int64_t(params.window_size_left) + params.window_size_right
                                  + kBlockM + 2 * kBlockN - 2) / kBlockN;
                int const ratio = params.h / params.h_k;
                phases = std::max(ratio, std::min(num_blocks_n, span));
                kernel_params.scheduler.phases = phases;
                if (phases == ratio) { grid_dims.y = params.h_k; }
                else { grid_dims.x = cutlass::ceil_div(num_blocks_n, phases); }
            }
        }
        // The stream orders the phases. No CTA waits for a masked predecessor.
        for (int phase = 0; phase < phases; ++phase) {
            if constexpr (OrderWindow) { kernel_params.scheduler.phase = phase; }
            cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params, false /*launch_with_pdl*/);
        }
    }
    CHECK_CUDA_KERNEL_LAUNCH();

    using PostprocessKernel = flash::FlashAttnBwdPostprocessConvertdQ<TileShape_MK, Element, ElementAccum, ArchTag,
        AttnKernel::CollectiveMainloop::NumMmaThreads,
        typename AttnKernel::CollectiveMainloop::TiledMmadQ,
        AttnKernel::CollectiveMainloop::dQ_swapAB, false, LocalOrdered, RawLocalDq, FusedLocalKv, ReverseQ && Varlen
        >;
    typename PostprocessKernel::Arguments postprocess_args {
        static_cast<ElementAccum*>(params.dq_accum_ptr),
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
    if constexpr (LocalOrdered) { postprocess_params.local_dq = params.local_dq; }
    int num_m_block_postprocess = cute::ceil_div(params.seqlen_q, get<0>(TileShape_MK{}));
    dim3 grid_m_postprocess(num_m_block_postprocess, params.h, params.b);
    // Lay out a KV group's Q, K and V tiles end to end. This also avoids
    // launching the longest dimension's padding for every other head.
    bool const compact = is_varlen_k && (compact_q || (is_varlen_q
        && int64_t(packed_m) <= int64_t(params.b) * num_m_block_postprocess
        && saves_wave(num_blocks_n, packed_n)))
        && int64_t(packed_n) <= int64_t(params.b) * num_blocks_n;
    int64_t const q_tiles = ReverseQ && Varlen ? int64_t(compact ? packed_m : num_m_block_postprocess) * (params.h / params.h_k) : 0;
    int64_t const group_tiles = q_tiles + 2LL * (compact ? packed_n : num_blocks_n);
    // A joint grid charges every dQ tile the larger KV shared memory
    // footprint. Amortize that cost when KV underfills a wave, or when
    // compaction halves the Q grid or KV carries most of the traffic.
    bool const joint = ReverseQ && Varlen && GQA && group_tiles <= 0x7fffffff
        && (params.h_k * key_tiles < params.num_sm
            || (compact && (2LL * packed_m <= int64_t(params.b) * num_m_block_postprocess
                || int64_t(params.total_q) * (params.h / params.h_k) <= 2LL * params.total_k)));
    if (!joint) {
        int smem_size_postprocess = PostprocessKernel::SharedStorageSize;
        if (smem_size_postprocess >= 48 * 1024) {
            CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PostprocessKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size_postprocess));
        }
        cutlass::kernel_launch<PostprocessKernel>(grid_m_postprocess, PostprocessKernel::MaxThreadsPerBlock, smem_size_postprocess, stream, postprocess_params, false /*launch_with_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    }

    if constexpr (GQA && !FusedLocalKv) {
        using TileShape_NK = cute::Shape<Int<kBlockN>, Int<kHeadDim>>;
        using PostprocessKerneldKV = flash::FlashAttnBwdPostprocessConvertdQ<TileShape_NK, Element, ElementAccum, ArchTag,
            AttnKernel::CollectiveEpilogue::NumEpilogueThreads,
            typename AttnKernel::CollectiveMainloop::TiledMmadKV,
            AttnKernel::CollectiveMainloop::dKV_swapAB,
            // The GQA epilogue leaves the headdim bit3<->bit6 CVT permutation in dKaccum/dVaccum for
            // hdim256; undo it here, on the read side.
            AttnKernel::CollectiveEpilogue::Use_CVT_SWZL_LD && kHeadDim == 256,
            false, false, false, ReverseQ && Varlen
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
        if constexpr (ReverseQ && Varlen) {
            if (joint) {
                using Group = flash::FlashAttnBwdPostprocessGroup<PostprocessKernel, PostprocessKerneldKV>;
                typename Group::Params const grouped{postprocess_params, postprocess_dK_params,
                    postprocess_dV_params, int(q_tiles), params.h / params.h_k,
                    compact ? packed_n : num_n_block_postprocess, compact ? params.b : 0};
                dim3 const grid(unsigned(group_tiles), params.h_k, compact ? 1 : params.b);
                int const smem = Group::SharedStorageSize;
                if (smem >= 48 * 1024) {
                    CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<Group>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
                }
                cutlass::kernel_launch<Group>(grid, Group::MaxThreadsPerBlock, smem, stream, grouped, false /*launch_with_pdl*/);
                CHECK_CUDA_KERNEL_LAUNCH();
                return;
            }
        }
        if constexpr (OrderedWindow) {
            // Pair small conversions only when both grids fit in one wave.
            // Keep the existing raw replay path and respect the grid Z limit.
            int64_t const tiles = int64_t(num_n_block_postprocess) * params.h_k * params.b;
            if (params.b <= 65535 / 2 && (RawLocalDq || tiles <= params.num_sm / 2)) {
                using PairKernel = flash::FlashAttnBwdPostprocessKvPair<PostprocessKerneldKV>;
                typename PairKernel::Params const pair{postprocess_dK_params, postprocess_dV_params};
                dim3 const grid(num_n_block_postprocess, params.h_k, params.b * 2);
                int const smem = PairKernel::SharedStorageSize;
                CHECK_CUDA(hggcFuncSetAttribute(cutlass::device_kernel<PairKernel>, hggcFuncAttributeMaxDynamicSharedMemorySize, smem));
                cutlass::kernel_launch<PairKernel>(grid, PairKernel::MaxThreadsPerBlock, smem, stream, pair, false /*launch_with_pdl*/);
                CHECK_CUDA_KERNEL_LAUNCH();
                return;
            }
        }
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
    VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k, Varlen, [&] {
        BOOL_SWITCH(params.h != params.h_k, GQA, [&] {
            // Other local layouts use disjoint tiles in stream-ordered phases.
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_BWD_HDIM256)
            static constexpr bool Ordered = Arch == 89 && kHeadDim == 256 && kBlockM == 64 && kBlockN == 128;
#else
            static constexpr bool Ordered = false;
#endif
            BOOL_SWITCH(params.deterministic && (!Is_local || Ordered), Deterministic, [&] {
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
