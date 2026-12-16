/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <algorithm>

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/device_kernel.h"  // For device_kernel
#include <cutlass/kernel_hardware_info.h>
#ifndef FLASHATTENTION_DISABLE_SM90
#include "cutlass/cluster_launch.hpp"
#endif
#include "cutlass/kernel_launch.h"

#include "static_switch.h"
#include "flash.h"
#ifdef USE_PPU
#include "flash_fwd_dispatch.h"
#endif
#include "tile_size.h"
#include "tile_scheduler.hpp"
#ifdef USE_PPU
#include "qsa/tile_scheduler.hpp"
#endif
#ifndef FLASHATTENTION_DISABLE_SM90
#include "flash_fwd_kernel_sm90.h"
#endif
#include "flash_fwd_kernel_sm80.h"
#ifndef FLASHATTENTION_DISABLE_SM90
#include "mainloop_fwd_sm90_tma_gmma_ws.hpp"
#endif
#include "mainloop_fwd_sm80.hpp"
#include "epilogue_fwd.hpp"

using namespace cute;

#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
namespace flash {

inline bool should_use_decoupled_pipeline(Flash_fwd_params const& p) {
    // The decode worklist was built for the selected M16/M64/M128 tile.
    if (p.prepared_decode_tiles) { return false; }
    bool const paged = p.page_table != nullptr;
    bool const has_cu_q = p.cu_seqlens_q != nullptr;
    bool const has_cu_k = p.cu_seqlens_k != nullptr;
#ifndef FA3_HLLM_BUILD
    bool const aligned_page = ((p.d == 192 && p.dv == 128) || (p.d == 256 && p.dv == 256)) && p.page_size > 0 && p.page_size % 16 == 0;
#else
    constexpr bool aligned_page = false;
#endif
    bool const has_seqused_k = p.seqused_k != nullptr;
    if (p.seqused_q || has_seqused_k != paged) { return false; }
    if (paged ? !has_cu_q || has_cu_k || (p.page_size != 64 && !aligned_page)
              : has_cu_q != has_cu_k) { return false; }
    if (p.b <= 0 || p.h <= 0 || p.h_k <= 0) { return false; }

    int const tile_m = std::get<0>(tile_size_fwd_ppu_decoupled(p.d, p.dv));
    if (p.d == 256 && p.dv == 256) {
        // FIXME: Retune short Q and mixed paged batches with warp staggering.
        if (paged && (p.page_size == 16 || p.page_size == 272)
            && (p.b != 1 || p.total_q < 24576)) { return false; }
        if (!paged && !has_cu_q) {
            // Require at least 1.5 CU waves of Q tiles with valid causal rows.
            int64_t const heads = p.pack_gqa ? p.h_k : p.h;
            int64_t const ratio = p.h / heads;
            int64_t const tiles = int64_t(p.b) * heads
                * ((p.seqlen_q * ratio + tile_m - 1) / tile_m
                   - std::max(int64_t{0}, int64_t(p.seqlen_q) - p.seqlen_k) * ratio / tile_m);
            if (2 * tiles < 3LL * p.num_sm) { return false; }
        }
    }

    // FIXME: Revisit PackGQA for D192/V192.
    // This fallback also covers MHA when the caller explicitly requests PackGQA.
    if (p.pack_gqa && p.d == 192 && p.dv == 192) { return false; }

    // MHA skips the GQA checks below.
    if (p.h != p.h_k) {
        if (paged) {
            // D256/V256 accepts any valid GQA ratio. The other paged tiles require ratio 16.
            bool const supported_ratio = (p.d == 256 && p.dv == 256) ? p.h > p.h_k : p.h == 16 * p.h_k;
            if (!supported_ratio) { return false; }
            if (p.d == 192 && p.dv == 128 && p.page_size == 16) {
                // FIXME: Revisit this fallback after tuning smaller page-table capacities.
                // For paged KV, seqlen_k is the page-table capacity.
                if (p.seqlen_k < 24576) { return false; }
                // FIXME: Retune shorter prefill and mixed prefill/decode batches after adding warp staggering.
                if (p.b != 1 || p.total_q < 32768) { return false; }
            }
        } else if (!p.pack_gqa && !(p.d == 256 && p.dv == 256 && p.h > p.h_k)) {
            // Only D256/V256 supports nonpaged GQA with packing disabled.
            return false;
        }
    }

    // FIXME: Revisit the D192/V128 fixed-length 8K fallback after tuning.
    bool const fixed_8k_regression = p.d == 192 && p.dv == 128 && !paged && !has_cu_q && p.b == 1
        && p.seqlen_q == 8192 && p.seqlen_k == 8192
        && (p.h == 16 || p.h == 32 || p.h == 64 || p.h == 128);
    return p.arch == 89 && p.is_bf16
        && tile_m != 0
        && p.seqlen_q >= 4096 && p.seqlen_k >= 8192
        && !fixed_8k_regression
        && !p.use_kblockm_16 && !p.leftpad_k && !p.kv_batch_idx
        && !p.is_qsa && !p.knew_ptr && !p.vnew_ptr && !p.qv_ptr
        && !p.rotary_cos_ptr && !p.rotary_sin_ptr && !p.s_aux_ptr
        && p.num_splits == 1 && p.is_causal && !p.is_local
        && !p.attention_chunk && p.window_size_left == p.seqlen_k - 1
        && p.window_size_right == 0 && p.softcap == 0.f && p.p_dropout == 1.f
        && p.v_dim_stride == 1;
}

} // namespace flash
#endif

template <int Arch, int kHeadDim, int kHeadDimV, int ClusterM, typename Element, typename ElementOut,
#if defined(USE_PPU) && USE_AIU
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool PagedKVNonTMA, bool PagedKVAiu, int kBlockNPagedPerAiuLoad_, bool AppendKV, bool HasQv,   // PagedKVNonTMA means PagedKV for PPU
#else
          bool Is_causal, bool Is_local, bool Has_softcap, bool Varlen, bool PagedKVNonTMA, bool AppendKV, bool HasQv,
#endif
#ifdef USE_PPU
          bool PackGQA, bool Split, bool V_colmajor, bool kBlockM128, bool kBlockM16, bool kBlockN16, bool Is_QSA=false
          , class QsaConfig = flash::QsaConfig
          , bool UseDecoupled = false
          , bool TeamPingPong = false
          , bool PreparedDecode = false
          , bool WideQ = false
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
          , bool D256Team = false
          , bool D256Packed = false
          , bool D256LateQkRelease = false
          , bool D256HeadPairs = false
#endif
          >
#else
          bool PackGQA, bool Split, bool V_colmajor>
#endif
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
std::conditional_t<D256Team, bool, void>
#else
void
#endif
run_flash_fwd(Flash_fwd_params &params, hggcStream_t stream) {
#ifdef USE_PPU
    // Only the opted-in BF16 hd256 decode call carries a compact worklist.
    // Other phases instantiate their existing scheduler.
    if constexpr (!PreparedDecode && Arch == 89 && kHeadDim == 256 && kHeadDimV == 256
                  && cute::is_same_v<Element, cutlass::bfloat16_t> && Varlen && PackGQA
                  && PagedKVNonTMA && !Is_QSA && !AppendKV && !Has_softcap && !Is_local && !UseDecoupled) {
        if (params.prepared_decode_tiles) {
            return run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, Element, ElementOut,
                Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA,
#if USE_AIU
                PagedKVAiu, kBlockNPagedPerAiuLoad_,
#endif
                AppendKV, HasQv, PackGQA, Split, V_colmajor, kBlockM128, kBlockM16, kBlockN16,
                Is_QSA, QsaConfig, UseDecoupled, TeamPingPong, true>(params, stream);
        }
    }
    static_assert(!QsaConfig::M || (Is_QSA && kHeadDim == 256
                  && kHeadDimV * QsaConfig::VParts == 256 && PackGQA),
                  "QSA configurations require packed hdim256 QSA");
#endif
    static_assert(!(Is_causal && Is_local), "Causal and Local cannot be enabled at the same time");
    static_assert(!(AppendKV && V_colmajor), "AppendKV and V_colmajor cannot be enabled at the same time");
    static_assert(!(AppendKV && !Varlen), "AppendKV requires Varlen");
    static constexpr bool Is_FP8 = cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>;
    static constexpr bool FP8_TransposeV = Is_FP8 && !V_colmajor;
#ifdef USE_PPU
    using ArchTag = std::conditional_t<Arch == 89, cutlass::arch::PPU0015, cutlass::arch::PPU0010>;
#else
    using ArchTag = std::conditional_t<Arch >= 90, cutlass::arch::PPU0015, cutlass::arch::PPU0010>;
#endif
    using ElementS = cutlass::bfloat16_t;

#ifdef USE_PPU
    // Using PackGQA=true routine (using cp.aync) has impact on tiling (concerning vreg amount).
    static constexpr auto kBlockMN_kNWarps_Stages_RS = [] {
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
        if constexpr (D256Team) {
            static_assert(Arch == 89 && kHeadDim == 256 && kHeadDimV == 256 && ClusterM == 1
                && (Is_causal || !Varlen) && (!D256Packed || Varlen)
                && !PackGQA && !PagedKVNonTMA && !Split && !Has_softcap && !AppendKV);
            return std::tuple<int, int, int, int, bool>{64, 48, 4, 1, true};
        } else
#endif
        if constexpr (WideQ) {
            return std::tuple<int, int, int, int, bool>{128, 96, 4, 1, false};
        } else if constexpr (QsaConfig::M) {
            return std::tuple<int, int, int, int, bool>{QsaConfig::M, QsaConfig::N,
                QsaConfig::Warps, QsaConfig::Stages, QsaConfig::QRegs};
        } else if constexpr (Arch == 89 && kHeadDim == 256 && kHeadDimV == 256
                             && cute::is_same_v<Element, cutlass::bfloat16_t>
                             && kBlockM128 && PagedKVNonTMA && Varlen && PackGQA
                             && !Is_QSA && !AppendKV && !Has_softcap && !Is_local && !UseDecoupled) {
            // The same eight-warp tile accepts both Split and NoSplit.
            // Keeping N=48 preserves the paged hd256 KV load layout.
            return std::tuple<int, int, int, int, bool>{128, 48, 8, 1, true};
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
        } else if constexpr (UseDecoupled) {
            return tile_size_fwd_ppu_decoupled(kHeadDim, kHeadDimV);
#endif
        } else {
            return tile_size_fwd_ppu(Arch, kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element),
                PagedKVNonTMA, Varlen, Split, Has_softcap, AppendKV, PackGQA,
                kBlockM128, kBlockM16, kBlockN16, PagedKVAiu, Is_QSA);
        }
    }();
#else
    // Can't use structured binding since it's not compatible with constexpr
    static constexpr std::tuple<int, int, bool, bool> kBlockMN_RS_IntraWGOverlap = tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element) /*element_size*/, V_colmajor, PagedKVNonTMA, Has_softcap);
    static constexpr std::tuple<int, int, int, int, bool> kBlockMN_kNWarps_Stages_RS = tile_size_fwd_sm8x(Arch == 86 || Arch == 89, kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(Element) /*element_size*/, PagedKVNonTMA, Varlen && Split, Has_softcap, AppendKV);
#endif
#ifndef FLASHATTENTION_DISABLE_SM90
    static constexpr int kBlockM = Arch >= 90 ? std::get<0>(kBlockMN_RS_IntraWGOverlap) : std::get<0>(kBlockMN_kNWarps_Stages_RS);
    static constexpr int kBlockN = Arch >= 90 ? std::get<1>(kBlockMN_RS_IntraWGOverlap) : std::get<1>(kBlockMN_kNWarps_Stages_RS);
    static constexpr bool MmaPV_is_RS = std::get<2>(kBlockMN_RS_IntraWGOverlap);
    static constexpr bool IntraWGOverlap = std::get<3>(kBlockMN_RS_IntraWGOverlap);
#else
    static constexpr int kBlockM = std::get<0>(kBlockMN_kNWarps_Stages_RS);
    static constexpr int kBlockN = std::get<1>(kBlockMN_kNWarps_Stages_RS);
#endif
    static constexpr int kNWarps = std::get<2>(kBlockMN_kNWarps_Stages_RS);
    static constexpr int kStages = Arch >= 90 ? 2 : std::get<3>(kBlockMN_kNWarps_Stages_RS);
    static constexpr bool Q_in_regs = Arch >= 90 ? false : std::get<4>(kBlockMN_kNWarps_Stages_RS);
#ifdef USE_PPU
    // The two-warp SM89 tile is the unpacked, non-causal HD64 path.
    if constexpr (Arch == 89 && kHeadDim == 64 && kHeadDimV == 64 && kNWarps == 2
                  && !Has_softcap && sizeof(Element) == 2) {
        if (should_use_hd64_wide_q(params)) {
            return run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, Element, ElementOut,
                Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA,
#if USE_AIU
                PagedKVAiu, kBlockNPagedPerAiuLoad_,
#endif
                AppendKV, HasQv, PackGQA, Split, V_colmajor, kBlockM128, kBlockM16, kBlockN16,
                Is_QSA, QsaConfig, UseDecoupled, TeamPingPong, PreparedDecode, true>(params, stream);
        }
    }
#endif

    using TileShape_MNK = cute::Shape<Int<kBlockM>, Int<kBlockN>, Int<kHeadDim>>;
    using TileShape_MNK_PV = cute::Shape<Int<kBlockM>, Int<kHeadDimV>, Int<kBlockN>>;
    using ClusterShape = cute::Shape<Int<ClusterM>, _1, _1>;
#ifndef FLASHATTENTION_DISABLE_SM90
    using CollectiveMainloop = std::conditional_t<
        Arch >= 90,
        flash::CollectiveMainloopFwdSm90<kStages, ClusterShape, TileShape_MNK, kHeadDimV, Element, float, cutlass::arch::PPU0015, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, HasQv, MmaPV_is_RS, IntraWGOverlap, PackGQA, Split, V_colmajor>,
        flash::CollectiveMainloopFwdSm80<kNWarps, kStages, Q_in_regs, TileShape_MNK, kHeadDimV, Element, float, ArchTag, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, PackGQA, Split>
    >;
#else
#if defined(USE_PPU) && USE_AIU
    static constexpr int kBlockNPagedPerAiuLoad = kBlockN % kBlockNPagedPerAiuLoad_ == 0 ? kBlockNPagedPerAiuLoad_ : 16;   // kBlockNPagedPerAiuLoad_ = 64 or 16
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm80<kNWarps, kStages, Q_in_regs, TileShape_MNK, kHeadDimV, Element, float, ArchTag, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, PagedKVAiu, kBlockNPagedPerAiuLoad, AppendKV, PackGQA, Split, ElementS, Is_QSA
            , QsaConfig, UseDecoupled
            >;
#else
    using CollectiveMainloop = flash::CollectiveMainloopFwdSm80<kNWarps, kStages, Q_in_regs, TileShape_MNK, kHeadDimV, Element, float, ArchTag, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV, PackGQA, Split, ElementS, Is_QSA
            , QsaConfig, UseDecoupled
            >;
#endif
#endif
#if defined(USE_PPU)
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, false, Is_QSA
            , QsaConfig
            >;
#else
    using CollectiveEpilogue = flash::CollectiveEpilogueFwd<TileShape_MNK_PV, ClusterShape, ElementOut, ArchTag, CollectiveMainloop::NumMmaThreads, Varlen, PackGQA, Split, FP8_TransposeV>;
#endif

#ifndef FLASHATTENTION_DISABLE_SM90
    static constexpr int NumProducerThreads = Arch >= 90 ? CollectiveMainloop::NumProducerThreads : CollectiveMainloop::NumMmaThreads;
#else
    static constexpr int NumProducerThreads = CollectiveMainloop::NumMmaThreads;
#endif
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    using SchedulerPersistent = std::conditional_t<Varlen || UseDecoupled,
#else
    using SchedulerPersistent = std::conditional_t<Varlen,
#endif
#ifdef USE_PPU
        // on PPU, we implement DynamicPersistentTileSchedulerSM80 for Varlen situation, with much simpler logic and less vreg usage,
        // which solved the vreg spill problem caused by FA3 original VarlenDynamicPersistentTileScheduler.
        std::conditional_t<PreparedDecode, flash::PreparedDecodeScheduler<Split, kBlockM>,
            flash::DynamicPersistentTileSchedulerSM80<Varlen, Split, PackGQA, kBlockM, Is_QSA>>,
#else
        flash::VarlenDynamicPersistentTileScheduler<kBlockM, CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90 /*WarpSpecialized*/>,
#endif
        std::conditional_t<!Is_causal && !Is_local,
            flash::StaticPersistentTileScheduler<Split>,
            flash::DynamicPersistentTileScheduler<CollectiveMainloop::NumMmaThreads, NumProducerThreads, Split, PackGQA, Arch >= 90 /*WarpSpecialized*/>
        >
    >;
    using SchedulerSingleTile = flash::SingleTileScheduler<Varlen, Split, PackGQA, kBlockM>;
    // If Split then we probably don't have enough work for PersistentScheduler to be useful.
    // However, if Varlen (e.g., during decode where we have max_seqlens), using PersistentScheduler is better
    // since we'll avoid launching a bunch of thread blocks that immediately exit.
    // On Sm80, noncausal persistent seems a bit slower.
#ifndef FLASHATTENTION_DISABLE_SM90
    static constexpr bool UsePersistentScheduler = Arch >= 90 ? !(Split && !Varlen) : ((Is_causal && !Varlen) || (Varlen && Split));
    using Scheduler = std::conditional_t<!UsePersistentScheduler, SchedulerSingleTile, SchedulerPersistent>;
    using RegularAttnKernel = std::conditional_t<
        Arch >= 90,
        flash::enable_sm90_or_later<flash::FlashAttnFwdSm90<CollectiveMainloop, CollectiveEpilogue, Scheduler>>,
        flash::enable_sm80_to_sm89<flash::FlashAttnFwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>
    >;
#else
#ifdef USE_PPU
    static constexpr bool UsePersistentScheduler = !TeamPingPong && (Is_QSA || Varlen || Is_causal);
    using Scheduler = std::conditional_t<Is_QSA && (QsaConfig::SingleTile || Arch == 80),
        flash::QsaSingleTileScheduler<Varlen, Split,
            QsaConfig::QueryFirst, Arch == 80, QsaConfig::VParts>,
        std::conditional_t<UsePersistentScheduler, SchedulerPersistent, SchedulerSingleTile>>;
    using RegularAttnKernel = std::conditional_t<
        Arch >= 89,
        flash::enable_sm89<flash::FlashAttnFwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler, TeamPingPong>>,
        flash::enable_sm80<flash::FlashAttnFwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>
    >;
#else
    static constexpr bool UsePersistentScheduler = (Is_causal && !Varlen) || (Varlen && Split);
    using Scheduler = std::conditional_t<!UsePersistentScheduler, SchedulerSingleTile, SchedulerPersistent>;
    using RegularAttnKernel = flash::enable_sm80_to_sm89<flash::FlashAttnFwdSm80<CollectiveMainloop, CollectiveEpilogue, Scheduler>>;
#endif
#endif
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
    using AttnKernel = std::conditional_t<D256Team,
        flash::enable_sm89<flash::FlashAttnFwdD256Team<CollectiveMainloop, CollectiveEpilogue, SchedulerSingleTile, D256Packed, D256LateQkRelease, D256HeadPairs>>,
        RegularAttnKernel>;
#else
    using AttnKernel = RegularAttnKernel;
#endif

    bool const is_varlen_q = params.cu_seqlens_q;
    bool const is_varlen_k = params.cu_seqlens_k;
    bool const is_varlen_k_new = params.cu_seqlens_knew;
    int seqlen_q = !is_varlen_q ? params.seqlen_q : params.total_q;
    int batch_q = !is_varlen_q ? params.b : 1;
    int batch_k = !is_varlen_k ? (params.kv_batch_idx ? params.b_k : params.b) : 1;
    typename CollectiveMainloop::StrideV v_strides =
        cute::conditional_return<!V_colmajor>(
            make_stride(params.v_row_stride, _1{}, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0),
            make_stride(_1{}, params.v_dim_stride, params.v_head_stride, !is_varlen_k ? params.v_batch_stride : 0));
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
    typename CollectiveMainloop::StrideV v_new_strides =
        cute::conditional_return<!V_colmajor>(
            make_stride(params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0),
            make_stride(_1{}, params.v_dim_stride, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0));
#endif
    typename CollectiveMainloop::Arguments mainloop_args {
        static_cast<Element const*>(params.q_ptr),
        {seqlen_q, params.d, params.h, batch_q},  // shape_Q
        {params.q_row_stride, _1{}, params.q_head_stride, !is_varlen_q ? params.q_batch_stride : 0},  // stride_Q
        static_cast<Element*>(params.k_ptr),
        {!params.page_table ? (!is_varlen_k ? params.seqlen_k : params.total_k) : params.page_size,
         params.d, params.h_k, !params.page_table ? batch_k : params.num_pages},  // shape_K
        {params.k_row_stride, _1{}, params.k_head_stride, !is_varlen_k ? params.k_batch_stride : 0},  // stride_K
        static_cast<Element*>(params.v_ptr),
        params.dv,  // headdim_v
        v_strides,  // stride_V
        static_cast<Element const*>(params.knew_ptr),
        {!is_varlen_k_new ? params.seqlen_knew : params.total_knew, params.d, params.h_k, !is_varlen_k_new ? params.b : 1},  // shape_K_new
        {params.knew_row_stride, _1{}, params.knew_head_stride, !is_varlen_k_new ? params.knew_batch_stride : 0},  // stride_K_new
        static_cast<Element const*>(params.vnew_ptr),
#if defined(USE_PPU) && !defined(FLASHATTENTION_DISABLE_FP8)
        v_new_strides,
#else
        {params.vnew_row_stride, _1{}, params.vnew_head_stride, !is_varlen_k_new ? params.vnew_batch_stride : 0}, // stride_V_new
#endif
        static_cast<Element const*>(params.qv_ptr),
        {params.qv_row_stride, _1{}, params.qv_head_stride, !is_varlen_q ? params.qv_batch_stride : 0},  // stride_Qv
        static_cast<Element const*>(params.rotary_cos_ptr),
        {params.seqlen_k, params.rotary_dim / 2},  // shape_rotary, the seqlen shape doesn't matter
        {params.rotary_dim / 2, _1{}},  // stride_rotary_cos
        static_cast<Element const*>(params.rotary_sin_ptr),
        {params.rotary_dim / 2, _1{}},  // stride_rotary_sin
        params.is_rotary_interleaved,
        params.page_table,
        // if page_size is not set, avoid dividing by zero
#ifdef USE_PPU
        {Is_QSA ? seqlen_q : (params.kv_batch_idx ? params.b_k : params.b), !params.page_table ? 0 : (Is_QSA ? params.seqlen_k : params.seqlen_k / params.page_size)}, // shape_page_table
#else
        {params.kv_batch_idx ? params.b_k : params.b, !params.page_table ? 0 : params.seqlen_k / params.page_size}, // shape_page_table
#endif
        {params.page_table_batch_stride, _1{}},  // stride_page_table
        params.scale_softmax,
        params.q_descale_ptr, params.k_descale_ptr, params.v_descale_ptr,
        {params.q_descale_batch_stride, params.q_descale_head_stride},
        {params.k_descale_batch_stride, params.k_descale_head_stride},
        {params.v_descale_batch_stride, params.v_descale_head_stride},
        params.window_size_left, params.window_size_right, params.attention_chunk,
        params.softcap,
        params.num_splits,
        params.kv_batch_idx,
        params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
        params.seqused_q, params.seqused_k,
        params.leftpad_k, params.seqlens_rotary
#ifdef FA3_HLLM_BUILD
        , params.is_generation_phase
        , static_cast<int const*>(params.mrope_position_deltas_ptr)
#endif // FA3_HLLM_BUILD
        , static_cast<ElementS const*>(params.s_aux_ptr)
    };

    typename CollectiveEpilogue::Arguments epilogue_args {
        static_cast<ElementOut*>(params.o_ptr),
        {seqlen_q, params.dv, params.h, batch_q, params.num_splits},  // shape_O
        {params.o_row_stride, _1{}, params.o_head_stride, !is_varlen_q ? params.o_batch_stride : 0, 0}, // stride_O
        static_cast<float*>(params.oaccum_ptr),
        {params.oaccum_row_stride, _1{}, params.oaccum_head_stride, !is_varlen_q ? params.oaccum_batch_stride : 0, params.oaccum_split_stride}, // stride_O_partial
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, seqlen_q, !is_varlen_q ? params.h * seqlen_q : 0, 0},  // stride_LSE
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {_1{}, params.lseaccum_head_stride, !is_varlen_q ? params.lseaccum_batch_stride : 0, params.lseaccum_split_stride},  // stride_LSE_partial
        params.h_k,
        params.cu_seqlens_q, params.seqused_q
    };

    int qhead_per_khead = !PackGQA ? 1 : cutlass::ceil_div(params.h, params.h_k);
#ifdef USE_PPU
    int num_blocks_m = Is_QSA ? params.seqlen_q : cutlass::ceil_div(params.seqlen_q * qhead_per_khead, get<0>(TileShape_MNK{}));
#else
    int num_blocks_m = cutlass::ceil_div(params.seqlen_q * qhead_per_khead, get<0>(TileShape_MNK{}));
#endif
    num_blocks_m = cutlass::round_up(num_blocks_m, size<0>(ClusterShape{}));
    typename flash::TileSchedulerArguments scheduler_args {
#ifdef USE_PPU
        params.is_varlen_q /* varlen_q */, params.total_q / params.b < 0.5 * params.seqlen_q /* extreme_varlen_q */,
#endif
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
        num_blocks_m, D256Team ? params.h / (D256HeadPairs ? 2 : 4) : (!PackGQA ? params.h : params.h_k), params.b, params.num_splits,
#else
        num_blocks_m, !PackGQA ? params.h : params.h_k, params.b, params.num_splits,
#endif
        params.h / params.h_k,
        params.seqlen_q,
        params.seqlen_k, params.d, params.dv, sizeof(Element),
        params.tile_count_semaphore, params.cu_seqlens_q, params.seqused_q,
        // params.num_m_blocks_ptr,
#ifdef USE_PPU
        // Unsplit QueryFirst reuses this slot for selected lengths.
        Is_QSA && QsaConfig::QueryFirst && !Split ? params.seqused_k :
#endif
        params.num_splits_dynamic_ptr,
    };

    if (Varlen && params.num_splits_dynamic_ptr && !params.skip_scheduler_metadata_computation) {
        prepare_varlen_num_blocks(params, stream, PackGQA, kBlockM, kBlockN, Arch >= 90 /*enable_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    }

    int device;
    CHECK_CUDA(hggcGetDevice(&device));
    typename AttnKernel::Params kernel_params = AttnKernel::to_underlying_arguments({
        mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
    });

    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
    if constexpr (D256Team) {
        // Packed grids can compact to z=1. Larger non-compacted grids need the general scheduler.
        if (grid_dims.y > 65535 || grid_dims.z > 65535) { return false; }
    }
#endif
    dim3 block_dims = AttnKernel::get_block_shape();
    int smem_size = AttnKernel::SharedStorageSize;
    // int smem_size_q = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_q));
    // int smem_size_k = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_k));
    // int smem_size_v = sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v));
    // printf("smem_size = %d, q = %d, k = %d, v = %d\n", smem_size, smem_size_q, smem_size_k, smem_size_v);
    // Get the ptr to kernel function.
    if constexpr (size(ClusterShape{}) > 1) {
#ifndef FLASHATTENTION_DISABLE_SM90
        void const* kernel = (void const*) cutlass::device_kernel<AttnKernel>;
        if (smem_size >= 48 * 1024) {
            CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
        dim3 cluster_dims(size<0>(ClusterShape{}), size<1>(ClusterShape{}), size<2>(ClusterShape{}));
        cutlass::ClusterLaunchParams launch_params{grid_dims, block_dims, cluster_dims, smem_size, stream};
        cutlass::launch_kernel_on_cluster(launch_params, kernel, kernel_params);
#endif
    } else {
        auto kernel = cutlass::device_kernel<AttnKernel>;
        if (smem_size >= 48 * 1024) {
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
            auto const status = hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size);
            if constexpr (D256Team) {
                // The CUDA compatibility SDK aliases hggcSuccess to cudaSuccess.
#ifdef hggcSuccess
                bool const unsupported = status == cudaErrorInvalidValue || status == cudaErrorNotSupported;
#else
                bool const unsupported = status == hggcErrorInvalidValue || status == hggcErrorNotSupported;
#endif
                if (unsupported) {
                    // Let the caller use the general kernel when this kernel cannot opt in.
                    auto const last_status = hggcGetLastError();
                    if (last_status != status) { CHECK_CUDA(last_status); }
                    return false;
                }
            }
            CHECK_CUDA(status);
#else
            CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
#endif
        }
#ifdef USE_PPU
        int blocks_per_sm;
        if constexpr (QsaConfig::DirectIndex && (QsaConfig::KVStride == 512
                      || (Arch == 89 && QsaConfig::KVStride == 0))) {
            qsa::cached_occupancy(device, &blocks_per_sm, reinterpret_cast<const void*>(kernel),
                                  block_dims.x * block_dims.y * block_dims.z, smem_size, 0);
        } else {
            hggcError_t status_ = hggcOccupancyMaxActiveBlocksPerMultiprocessor(
                &blocks_per_sm, kernel, block_dims.x * block_dims.y * block_dims.z, smem_size);
        }
        grid_dims = AttnKernel::get_grid_shape(kernel_params, blocks_per_sm);

        // hggcFuncAttributes attr;
        // hggcFuncGetAttributes(&attr, kernel);
        // printf("vreg:%d, stack:%d\n", int(attr.numRegs), int(attr.localSizeBytes));
#endif
        // kernel<<<grid_dims, block_dims, smem_size, stream>>>(kernel_params);
        cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params,
                                           Arch >= 90 && Varlen && params.num_splits_dynamic_ptr && !params.skip_scheduler_metadata_computation /*launch_with_pdl*/);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU
    if constexpr (D256Team) { return true; }
#endif
}

template<int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA, bool Is_QSA>
void run_mha_fwd_(Flash_fwd_params &params, hggcStream_t stream) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 1, "Only 16bit and 8bit are supported");
    static constexpr bool Is_FP8 = cute::is_same_v<T, cutlass::float_e4m3_t> || cute::is_same_v<T, cutlass::float_e5m2_t>;
    using T_out = std::conditional_t<!Is_FP8, T, cutlass::bfloat16_t>;
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    if constexpr (Arch == 89 && cute::is_same_v<T, cutlass::bfloat16_t>
                  && !Is_QSA && !Split && !Has_softcap
                  && std::get<0>(tile_size_fwd_ppu_decoupled(kHeadDim, kHeadDimV)) != 0) {
        if (flash::should_use_decoupled_pipeline(params)) {
            if constexpr (PagedKVNonTMA) {
                auto run_paged = [&](auto load_tokens) {
                    run_flash_fwd<Arch, kHeadDim, kHeadDimV, 1, T, T_out,
                        true, false, false, true /*Varlen: seqused_k*/,
                        true /*PagedKV*/, true /*PagedKVAiu*/, decltype(load_tokens)::value,
                        false, false, PackGQA, false /*Split*/,
                        false, false, false, false, false, flash::QsaConfig, true>(params, stream);
                };
                if constexpr (kHeadDim == 256 && kHeadDimV == 256) {
                    // Paired KV uses one 16-token stripe per producer warp.
                    run_paged(Int<16>{});
                } else {
#ifndef FA3_HLLM_BUILD
                    if constexpr (kHeadDim == 192 && kHeadDimV == 128) {
                        PAGEDKVAIU_SWITCH(true, params.page_size, PagedKVAiu, LoadTokens, [&] {
                            if constexpr (PagedKVAiu) { run_paged(Int<LoadTokens>{}); }
                        });
                        return;
                    }
#endif
                    run_paged(Int<64>{});
                }
            } else {
                BOOL_SWITCH(params.cu_seqlens_q != nullptr, DecoupledVarlen, [&] {
                    run_flash_fwd<Arch, kHeadDim, kHeadDimV, 1, T, T_out,
                        true, false, false, DecoupledVarlen,
                        false, false, 1, false, false, PackGQA, false /*Split*/,
                        false, false, false, false, false, flash::QsaConfig, true>(params, stream);
                });
            }
            return;
        }
    }
#endif
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_DISABLE_SM90)
    if constexpr (Arch == 89 && kHeadDim == 128 && kHeadDimV == 128
                  && !Is_QSA && !Split && !Has_softcap && !PackGQA
                  && (cute::is_same_v<T, cutlass::bfloat16_t> || cute::is_same_v<T, cutlass::half_t>)) {
        if constexpr (PagedKVNonTMA) {
#if !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_VARLEN) \
    && !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
            if (should_use_hd128_paged_team(params)) {
                run_flash_fwd<89, 128, 128, 1, T, T, true /*Is_causal*/, false /*Is_local*/, false, true /*Varlen*/,
                    true /*PagedKV*/, true /*PagedKVAiu*/, 16 /*kBlockNPagedPerAiuLoad*/,
                    false, false, false /*PackGQA*/, false /*Split*/, false, true /*kBlockM128*/,
                    false, false, false, flash::QsaConfig, false, true /*TeamPingPong*/>(params, stream);
                return;
            }
#endif
        } else {
            if (should_use_hd128_team(params)) {
                CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
                    run_flash_fwd<89, 128, 128, 1, T, T, Is_causal, Is_local, false, true /*Varlen*/,
                        false, false, 1, false, false, false, false, false, true /*kBlockM128*/,
                        false, false, false, flash::QsaConfig, false, true /*TeamPingPong*/>(params, stream);
                });
                return;
            }
        }
    }
#endif
#if defined(USE_PPU)
    if constexpr (Is_QSA && PagedKVNonTMA) {
        // QSA always has unpadded queries, per-token pages, and no KV append.
        CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
            BOOL_SWITCH(params.h <= 16 * params.h_k, SmallQsaTile, [&] {
#if USE_AIU
                BOOL_SWITCH(params.qsa_allow_aiu && params.page_size % 16 == 0, QsaAiu, [&] {
                    run_flash_fwd<Arch, kHeadDim, kHeadDimV, 1, T, T_out,
                        Is_causal, Is_local, Has_softcap, true, true, QsaAiu, 16, false, false,
                        PackGQA, Split, false, false, SmallQsaTile, false, true>(params, stream);
                });
#else
                run_flash_fwd<Arch, kHeadDim, kHeadDimV, 1, T, T_out,
                    Is_causal, Is_local, Has_softcap, true, true, false, false,
                    PackGQA, Split, false, false, SmallQsaTile, false, true>(params, stream);
#endif
            });
        });
    } else
#endif
    if constexpr (!Is_QSA) {
    CAUSAL_LOCAL_SWITCH(params.is_causal, params.is_local, Is_causal, Is_local, [&] {
        VCOLMAJOR_SWITCH(params.v_dim_stride != 1, V_colmajor_, [&] {
            static constexpr bool V_colmajor = V_colmajor_ && sizeof(T) == 1;
            VARLEN_SWITCH(params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k || params.leftpad_k, Varlen, [&] {
                // Only needed here to decide if we should use cluster
                static constexpr int kBlockM = Arch >= 90 ? std::get<0>(tile_size_fwd_sm90(kHeadDim, kHeadDimV, Is_causal, Is_local, sizeof(T) /*element_size*/, V_colmajor, PagedKVNonTMA, Has_softcap)) : 128;

                static constexpr bool Enable_cluster = Arch == 90 && (sizeof(T) == 2 ? (kHeadDim >= 128) : (kHeadDim == 192)) && !Is_causal && !Is_local && !Split && !PagedKVNonTMA && !Varlen;
                BOOL_SWITCH(params.qv_ptr, HasQV_, [&] {
                    static constexpr bool HasQv = HasQV_ && Arch == 90 && !Is_FP8 && kHeadDim == 64 && kHeadDimV >= 256;
                    APPENDKV_SWITCH(params.knew_ptr, AppendKV, [&] {
                        // Only use Cluster if number of tiles along seqlen_q is even and not varlen
                        CLUSTER_SWITCH(cutlass::ceil_div(params.seqlen_q * (!PackGQA ? 1 : params.h / params.h_k), kBlockM) % 2 == 0, Use_cluster, [&] {
                            static constexpr int ClusterM = Enable_cluster && Use_cluster ? 2 : 1;
#ifdef USE_PPU
                            KBLOCKMN_SWITCH(params.use_kblockm_16, params.use_kblockm_128, params.use_kblockn_16, kBlockM16, kBlockM128, kBlockN16, [&] {
#if USE_AIU
                                if constexpr (PagedKVNonTMA) {
                                    // The AIU bulk load reads one table entry per 16-column group and
                                    // fetches the 16 pool-contiguous tokens from it, which is exact for
                                    // dense per-page tables and for a QSA list the caller certified as
                                    // 16-token contiguous runs (qsa_allow_aiu). Any other QSA list is
                                    // scattered per column and must take the per-column load, which
                                    // honors every entry individually.
                                    PAGEDKVAIU_SWITCH(!params.leftpad_k && (!Is_QSA || params.qsa_allow_aiu) && params.page_size % 16 == 0, params.page_size, PagedKVAiu, kBlockNPagedPerAiuLoad, [&] {
                                        if constexpr (kBlockM16 && (kBlockN16 || kBlockNPagedPerAiuLoad == 16)) {
                                            run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, true /*PagedKVNonTMA*/, Is_QSA && PagedKVAiu, Is_QSA ? kBlockNPagedPerAiuLoad : 1, !Is_QSA && AppendKV && Varlen, HasQv, PackGQA, Split, V_colmajor, false /*kBlockM128*/, true /*kBlockM16*/, kBlockN16, Is_QSA>(params, stream);
                                        } else {
                                            run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, true /*PagedKVNonTMA*/, PagedKVAiu, kBlockNPagedPerAiuLoad, !Is_QSA && AppendKV && Varlen, HasQv, PackGQA, Split, V_colmajor, kBlockM128, kBlockM16, false /*kBlockN16*/, Is_QSA>(params, stream);
                                        }
                                    });
                                } else {
                                    run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, false /*PagedKVNonTMA*/, false /*PagedKVAiu*/,  1 /*kBlockNPagedPerAiuLoad_*/, !Is_QSA && AppendKV && Varlen, HasQv, PackGQA, Split, V_colmajor, kBlockM128, kBlockM16, false /*kBlockN16*/, Is_QSA>(params, stream);
                                }
#else
                                run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, !Is_QSA && AppendKV && Varlen, HasQv, PackGQA, Split, V_colmajor, kBlockM128, kBlockM16, kBlockN16, Is_QSA>(params, stream);
#endif
                            });
#else
                            run_flash_fwd<Arch, kHeadDim, kHeadDimV, ClusterM, T, T_out, Is_causal, Is_local, Has_softcap, Varlen, PagedKVNonTMA, AppendKV && Varlen, HasQv, PackGQA, Split, V_colmajor>(params, stream);
#endif
                        });
                    });
                });
            });
        });
    });
    } // end if constexpr (!Is_QSA)
}

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN)
template <typename Element>
bool launch_d256_training_fwd(Flash_fwd_params& p, hggcStream_t stream) {
    // The API can normalize causal into an unmasked window for one query.
    // With one key, that window is identical to the causal mask.
    bool const singleton = p.seqlen_q == 1 && p.seqlen_k == 1;
    // For one sequence the dense storage has the same rows and LSE layout.
    // Null cumulative lengths use the extent carried in the kernel parameters.
    bool const same_layout = (p.cu_seqlens_q == nullptr) == (p.cu_seqlens_k == nullptr);
    bool const single_sequence = p.b == 1 && same_layout
        && p.seqlen_q == p.total_q && p.seqlen_k == p.total_k && p.total_q == p.total_k;
    bool const packed_sequences = p.b > 1 && p.cu_seqlens_q && p.cu_seqlens_k;
    bool const fixed_batch = p.b > 1 && !p.cu_seqlens_q && !p.cu_seqlens_k;
    // Short cross-attention and large batches of short sequences have enough
    // work for the smaller persistent CTA to hide its setup cost.
    bool const prefer_persistent = packed_sequences && p.seqlen_q <= 1024
        && p.seqlen_k <= 1024 && (p.b >= 32 || p.cu_seqlens_q != p.cu_seqlens_k);
    // Prefer automatic PackGQA when a mostly empty 64-row tile would
    // reload the same K/V for each Q head. Respect explicit unpacked calls.
    if (p.pack_gqa && p.b > 1) {
        // Four packed CTAs fit per SM. Below two full 64-row tiles
        // per KV head, a long scan needs more parallel Q heads.
        int const waves = p.seqlen_q < 16 && p.seqlen_k > 1024 ? 2 : 1;
        if (p.seqlen_q <= 32 && int64_t(p.b) * p.h >= 4 * waves * p.num_sm) {
            return false;
        }
        // With two Q tiles and four heads per CTA, a nearly empty
        // second tile is expensive if at least 1/8 of the grid is idle.
        if (fixed_batch && p.seqlen_q > 64 && p.seqlen_q <= 72) {
            int64_t const blocks = int64_t(p.b) * (p.h / 4) * 2;
            if (p.num_sm > 0 && blocks > 3LL * p.num_sm) {
                int64_t const capacity = (blocks + p.num_sm - 1) / p.num_sm * p.num_sm;
                if (8 * blocks <= 7 * capacity) { return false; }
            }
        }
        if (fixed_batch && p.b >= 8 && p.seqlen_q > p.seqlen_k && p.seqlen_k <= 128) {
            return false;
        }
        // For short THD batches, pack a sparse second or third tile.
        // Small batches still benefit from parallel Q heads.
        if (packed_sequences && p.b >= 8 && p.seqlen_q > 64 && p.seqlen_q <= 2 * 64 + 16
            && (p.seqlen_q - 1) % 64 < (p.b >= 16 ? 32 : 8)) {
            return false;
        }
        // Estimate boundary waste without reading cu_seqlens back from the device.
        constexpr int64_t kShortRows = 256;
        if (packed_sequences && p.seqlen_q > 1024
            && p.total_q - p.seqlen_q <= kShortRows * (p.b - 1)
            && int64_t(p.seqlen_q) * p.seqlen_k <= kShortRows * kShortRows * p.b) {
            // The compact grid maps each first tile directly. In large batches,
            // a mean above half a Q tile can hide many partial second tiles.
            // Require more full 64x48 tiles to cover the additional work.
            int64_t const rows = p.total_q - p.seqlen_q;
            int64_t const count = p.b - 1;
            int64_t const tiles = int64_t(p.seqlen_q / 64) * (p.seqlen_k / 48);
            bool const small_batch = p.b <= 2 * p.num_sm;
            int64_t const min_tiles = small_batch && rows > 48 * count ? 12
                : !small_batch && rows > 32 * count ? 17 : 14;
            bool const keep_teams = p.seqlen_q == p.seqlen_k && p.total_q == p.total_k
                && rows >= 24 * count && rows <= 64 * count && tiles >= min_tiles * p.b;
            if (!keep_teams) { return false; }
        }
    }
    bool const bidirectional = single_sequence && !p.cu_seqlens_q && !p.is_causal
        && p.seqlen_q >= 2048 && p.window_size_right == p.seqlen_q - 1;
    if (!(p.v_dim_stride == 1
            && (p.is_causal || singleton || bidirectional) && !p.is_local
            && (single_sequence || packed_sequences || fixed_batch)
            && !prefer_persistent
            && p.seqlen_q > 0 && p.seqlen_k > 0
            && p.window_size_left == p.seqlen_k - 1 && (p.window_size_right == 0 || bidirectional)
            && p.p_dropout == 1.f && p.softcap == 0.f && p.num_splits == 1
            && !p.page_table && !p.seqused_q && !p.seqused_k && !p.is_qsa
            && !p.leftpad_k && !p.kv_batch_idx && !p.attention_chunk
            && !p.knew_ptr && !p.vnew_ptr && !p.qv_ptr && !p.s_aux_ptr
            && !p.num_splits_dynamic_ptr && !p.rotary_cos_ptr && !p.rotary_sin_ptr)) {
        return false;
    }
    auto const aligned = [](void const* ptr, int64_t row_stride, int64_t head_stride) {
        return reinterpret_cast<uintptr_t>(ptr) % 16 == 0 && row_stride % 8 == 0 && head_stride % 8 == 0;
    };
    if (!aligned(p.q_ptr, p.q_row_stride, p.q_head_stride)
            || !aligned(p.k_ptr, p.k_row_stride, p.k_head_stride)
            || !aligned(p.v_ptr, p.v_row_stride, p.v_head_stride)
            || !aligned(p.o_ptr, p.o_row_stride, p.o_head_stride)) {
        return false;
    }
    if (fixed_batch && (p.q_batch_stride % 8 != 0 || p.k_batch_stride % 8 != 0
            || p.v_batch_stride % 8 != 0 || p.o_batch_stride % 8 != 0)) {
        return false;
    }

    auto launch = [&](auto varlen, auto packed, auto late_qk_release, auto causal, auto head_pairs) {
        return run_flash_fwd<89, 256, 256, 1, Element, Element,
            decltype(causal)::value, false, false, decltype(varlen)::value, false, false, 1, false, false,
            false, false, false, false, false, false, false, flash::QsaConfig, false /*UseDecoupled*/, false /*TeamPingPong*/, false /*PreparedDecode*/,
            false /*WideQ*/, true /*D256Team*/,
            decltype(packed)::value, decltype(late_qk_release)::value, decltype(head_pairs)::value>(p, stream);
    };
    constexpr int kMinSeqLenForLateQkRelease = 8192;
    if (p.h % 4 != 0) {
        if (bidirectional) {
            return launch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{});
        }
        return p.seqlen_k >= kMinSeqLenForLateQkRelease
            ? launch(std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{})
            : launch(std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{}, std::true_type{});
    }
    if (bidirectional) {
        return launch(std::false_type{}, std::false_type{}, std::true_type{}, std::false_type{}, std::false_type{});
    }
    auto launch_layout = [&](auto late_qk_release) {
        if (fixed_batch) { return launch(std::false_type{}, std::false_type{}, late_qk_release, std::true_type{}, std::false_type{}); }
        return packed_sequences ? launch(std::true_type{}, std::true_type{}, late_qk_release, std::true_type{}, std::false_type{})
                                : launch(std::true_type{}, std::false_type{}, late_qk_release, std::true_type{}, std::false_type{});
    };
    return p.seqlen_k >= kMinSeqLenForLateQkRelease ? launch_layout(std::true_type{})
                                                    : launch_layout(std::false_type{});
}
#endif
