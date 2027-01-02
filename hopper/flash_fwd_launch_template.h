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
#include "heuristics.h"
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

#if defined(USE_PPU) && defined(FLASHATTENTION_DISABLE_SM90)
namespace flash {
struct Mtp5SmallConfig : QsaConfig {
    static constexpr bool FixedGroup = true;
    static constexpr int Group = 16;
};
// Use the GQA16 FP32 tile update for long PV reductions. A running
// FP8 MMA accumulator loses small contributions on long partitions.
struct Fp8Mtp5PrefetchConfig : Mtp5SmallConfig {};
struct Mtp5SingleWaveConfig : Mtp5SmallConfig {};
struct Mtp5TinyConfig : Mtp5SingleWaveConfig {};
struct Mtp5TinySingleConfig : Mtp5TinyConfig {};
struct Bf16Mtp5StaticConfig : Mtp5SmallConfig {};
struct Bf16Mtp5PrefetchConfig : Mtp5SmallConfig {};
struct Bf16Mtp5LongConfig : Mtp5SmallConfig {};
struct Bf16Mtp5TailFirstConfig : Bf16Mtp5LongConfig {};
struct Bf16Mtp5DenseConfig : Bf16Mtp5LongConfig {};
struct Bf16Mtp5PageEdgeConfig : Bf16Mtp5DenseConfig {};
struct Bf16Mtp5ReducedPrefetchConfig : Bf16Mtp5DenseConfig {};
struct Bf16Mtp5DenseTailFirstConfig : Bf16Mtp5DenseConfig {};

// The long BF16 dispatch guarantees one M80 tile per KV head and two
// adjacent heads per request. Keep the persistent allocator, but decode
// its ticket once instead of reloading Q lengths and split counts.
struct Bf16Mtp5LongScheduler : DynamicPersistentTileSchedulerSM80<true, true, true, 80> {
    using Base = DynamicPersistentTileSchedulerSM80<true, true, true, 80>;
    using Base::Base;
    struct WorkTileInfo : Base::WorkTileInfo {
        template<bool>
        CUTLASS_DEVICE bool is_valid(Params const& p) {
            int const* counts = p.num_splits_dynamic_ptr;
            int const stride = counts ? __ld_smem(counts + p.num_batch) : p.num_splits;
            int const pair = tile_idx_next >> 1;
            if (pair >= stride * p.num_batch) { return false; }
            bidb = pair / stride;
            bidh = tile_idx_next & 1;
            int const count = counts ? __ld_smem(counts + bidb) : stride;
            int const slot = pair - bidb * stride;
            // Run the tail first without changing the FP32 combine order.
            // A padding ticket skips this iteration but keeps the CTA alive.
            split_idx = slot < count ? ((count << 16) | (count - 1 - slot)) : -1;
            return true;
        }
        template<bool>
        CUTLASS_DEVICE bool is_empty(Params const&) const { return split_idx < 0; }

        CUTLASS_DEVICE cute::tuple<int, int, int, int> get_block_coord(Params const&) const {
            return {0, bidh, bidb, split_idx};
        }
    };

    template<bool Producer = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        return {Base::template get_initial_work<Producer>(p)};
    }
    template<bool Producer = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo const& current) const {
        return {Base::template get_next_work<Producer>(p, current)};
    }
};

template<>
struct is_instantiation_of_DynamicPersistentTileSchedulerSM80<Bf16Mtp5LongScheduler> : std::true_type {};

// Uniform MTP5 has one packed M80 tile and two KV heads per request.
// Reuse the persistent allocator, decoding the regular head-first order
// once per ticket. Keep the tail-first implementation independent.
struct Bf16Mtp5WideScheduler : DynamicPersistentTileSchedulerSM80<true, true, true, 80> {
    using Base = DynamicPersistentTileSchedulerSM80<true, true, true, 80>;
    using Base::Base;
    struct WorkTileInfo : Base::WorkTileInfo {
        template<bool>
        CUTLASS_DEVICE bool is_valid(Params const& p) {
            int const* counts = p.num_splits_dynamic_ptr;
            int const stride = counts ? __ld_smem(counts + p.num_batch) : p.num_splits;
            int const pair = tile_idx_next >> 1;
            if (pair >= stride * p.num_batch) { return false; }
            bidb = pair / stride;
            bidh = tile_idx_next & 1;
            int const count = counts ? __ld_smem(counts + bidb) : stride;
            int const slot = pair - bidb * stride;
            // Use ascending split order without changing the FP32 combine order.
            // A padding ticket skips this iteration but keeps the CTA alive.
            split_idx = slot < count ? ((count << 16) | slot) : -1;
            return true;
        }
        template<bool CheckQ>
        CUTLASS_DEVICE bool is_empty(Params const& p) const {
            if (split_idx < 0) { return true; }
            if constexpr (CheckQ) {
                return p.seqused ? __ld_smem(p.seqused + bidb) == 0 :
                    (p.cu_seqlens ? __ld_smem(p.cu_seqlens + bidb + 1) == __ld_smem(p.cu_seqlens + bidb)
                                  : p.seqlen == 0);
            }
            return false;
        }

        CUTLASS_DEVICE cute::tuple<int, int, int, int> get_block_coord(Params const&) const {
            return {0, bidh, bidb, split_idx};
        }
    };

    template<bool Producer = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        return {Base::template get_initial_work<Producer>(p)};
    }
    template<bool Producer = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo const& current) const {
        return {Base::template get_next_work<Producer>(p, current)};
    }
};

template<>
struct is_instantiation_of_DynamicPersistentTileSchedulerSM80<Bf16Mtp5WideScheduler> : std::true_type {};

struct Bf16Mtp5StaticScheduler : SingleTileScheduler<false, true, true, 80> {
    using SingleTileScheduler::SingleTileScheduler;
    int seqlen_k;
    struct Params : SingleTileScheduler::Params {
        int const* used_k = nullptr;
        int* splits = nullptr;
    };

    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        return {SingleTileScheduler::to_underlying_arguments(args)};
    }

    static dim3 get_grid_shape(Params const& p, int) {
        // Keep the two KV heads of each partition adjacent.
        return {uint32_t(p.num_head * small_mtp5_budget(1)), 1, 1};
    }

    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) {
        constexpr int budget = small_mtp5_budget(1);
        int const head = int(blockIdx.x) % 2;
        int const part = int(blockIdx.x) / 2;
        int const a = __ld_smem(p.used_k);
        if (p.num_batch == 1) {
            seqlen_k = a;
            return {0, head, 0, part | (budget << 16)};
        }
        int const b = __ld_smem(p.used_k + 1);
        bool const three = p.num_batch == 3;
        int const c = three ? __ld_smem(p.used_k + 2) : 0;

        // Weight requests by the number of M80x48 tiles. The direct FP32
        // store needs at least two partitions, including for empty KV.
        // Raising at most two small weights to ceil(sum / 27) bounds the
        // new sum by 29 times that floor. Round both prefix boundaries
        // the same way so every interval receives at least 58/29 slots.
        auto tiles = [](int k) { return (unsigned(k) + 47) / 48; };
        unsigned const na = tiles(a), nb = tiles(b), nc = tiles(c);
        constexpr unsigned divisor = budget / 2 - 2;
        unsigned const floor = max(1u, (na + nb + nc + divisor - 1) / divisor);
        unsigned const wa = max(na, floor), wb = max(nb, floor), wc = three ? max(nc, floor) : 0;
        unsigned const total = wa + wb + wc;
        int const x = (budget * wa + total / 2) / total;
        int const z = (budget * wc + (total - 1) / 2) / total;
        int const y = budget - x - z;
        // No CTA reads another CTA's result. Publish the plan once for
        // the following combine kernel, including its maximum split count.
        if (!blockIdx.x && !threadIdx.x) {
            p.splits[0] = x;
            p.splits[1] = y;
            if (three) { p.splits[2] = z; }
            p.splits[p.num_batch] = max(x, max(y, z));
        }
        int const idx = int(part >= x) + int(part >= x + y);
        seqlen_k = idx == 0 ? a : idx == 1 ? b : c;
        int const count = idx == 0 ? x : idx == 1 ? y : z;
        int const local = part - (idx == 0 ? 0 : idx == 1 ? x : x + y);
        return {0, head, idx, local | (count << 16)};
    }
};

// Each KV head gets one CTA per partition. Map the first grid entries
// to live partitions so that unused capacity cannot delay real work.
struct Mtp5SingleWaveScheduler : SingleTileScheduler<false, true, true, 80> {
    using SingleTileScheduler::SingleTileScheduler;

    static dim3 get_grid_shape(Params const& p, int) {
        return {uint32_t(p.num_head), uint32_t(small_mtp5_budget(1)), 1};
    }

    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        int part = blockIdx.y;
        // Only a single request uses static splits.
        if (!p.num_splits_dynamic_ptr) {
            return {0, int(blockIdx.x), 0, part | (p.num_splits << 16)};
        }
        for (int b = 0; b < p.num_batch; ++b) {
            int const count = __ld_smem(&p.num_splits_dynamic_ptr[b]);
            if (part < count) { return {0, int(blockIdx.x), b, part | (count << 16)}; }
            part -= count;
        }
        return {0, 0, -1, 0};
    }
};

// For two or three requests, computing the same split plan in each CTA
// costs less than launching prepare_small_mtp5 and reading it back.
template<bool SingleRequest>
struct Mtp5TinyScheduler : Mtp5SingleWaveScheduler {
    using Mtp5SingleWaveScheduler::Mtp5SingleWaveScheduler;
    // This single-tile scheduler already needs the lengths to choose a
    // partition. Keep the selected length for the first K tile.
    int seqlen_k;
    struct Params : Mtp5SingleWaveScheduler::Params {
        int const* used_k = nullptr;
        int* splits = nullptr;
    };

    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        return {Mtp5SingleWaveScheduler::to_underlying_arguments(args)};
    }

    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) {
        int const part = blockIdx.y;
        constexpr int budget = small_mtp5_budget(1);
        int const ka = __ld_smem(p.used_k);
        if constexpr (SingleRequest) {
            seqlen_k = ka;
            return {0, int(blockIdx.x), 0, part | (budget << 16)};
        }
        int const kb = __ld_smem(p.used_k + 1);
        int const kc = p.num_batch == 3 ? __ld_smem(p.used_k + 2) : 0;
        int const a = (unsigned(ka) + 127) >> 7;
        int const b = (unsigned(kb) + 127) >> 7;
        int const c = (unsigned(kc) + 127) >> 7;
        // Same minimum feasible span as prepare_small_mtp5. With <= 3072
        // tiles, ceil(total / 56) is at most two above ceil(total / 58).
        // Empty requests still need one CTA to write zero and -inf.
        int span = max(8, (a + b + c + budget - 1) / budget);
        int x, y, z;
        do {
            x = max(1, (a + span - 1) / span);
            y = max(1, (b + span - 1) / span);
            z = p.num_batch == 3 ? max(1, (c + span - 1) / span) : 0;
            ++span;
        } while (x + y + z > budget);

        // Only the subsequent combine kernel reads this array. Each main
        // CTA takes its count from split_idx, with no inter-CTA dependency.
        if (!blockIdx.x && !blockIdx.y && !threadIdx.x) {
            p.splits[0] = x;
            p.splits[1] = y;
            if (p.num_batch == 3) { p.splits[2] = z; }
            p.splits[p.num_batch] = max(x, max(y, z));
        }
        int const idx = int(part >= x) + int(part >= x + y);
        seqlen_k = idx == 0 ? ka : idx == 1 ? kb : kc;
        int const count = idx == 0 ? x : idx == 1 ? y : z;
        int const local = part - (idx == 0 ? 0 : idx == 1 ? x : x + y);
        return {0, int(blockIdx.x), local < count ? idx : -1, local | (count << 16)};
    }
};
}  // namespace flash
#endif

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

#ifdef FLASHATTENTION_D256_FWD_IMPL
#include <stdexcept>

namespace flash {

// A separate scheduler type gives the long R1 grid its own device instance.
// Grid dimensions, storage and launch checks are shared with the regular path.
struct R1Group64Scheduler : SingleTileScheduler<true, false, false, 64> {
    using SingleTileScheduler::SingleTileScheduler;
};

// Use a separate three-wave instance for grids with at least 117 slots.
struct R1Group64Scheduler117 : R1Group64Scheduler {
    using R1Group64Scheduler::R1Group64Scheduler;
};

// In 8:1 GQA each 64-row packed Q tile spans eight tokens. Sequence b
// starts at floor(cu[b] / 8) + b. These starts are strictly increasing
// even with empty sequences. The extra slot covers a partial last tile.
struct D256PackedGQAScheduler : SingleTileScheduler<true, false, true, 64> {
    using SingleTileScheduler::SingleTileScheduler;

    static dim3 get_grid_shape(Params const& p, int) {
        return {uint32_t(p.num_blocks), uint32_t(p.num_head), 1};
    }

    template<bool /*IsProducerWarp*/>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        int const slot = blockIdx.x;
        int const* cu = p.cu_seqlens;
        // Each warp finds the last start at or before its slot.
        int b = 0, end = p.num_batch;
        while (b + 1 < end) {
            int const step = 1 + (end - b - 1) / 32;
            int const mid = b + min(unsigned(end - b), (threadIdx.x % 32 + 1) * step);
            unsigned const mask = __ballot_sync(0xffffffff, mid < end && mid + __ldg(cu + mid) / 8 <= slot);
            b += __popc(mask) * step;
            end = b + min(end - b, step);
        }
        int const start = __ldg(cu + b);
        int const rows = __ldg(cu + b + 1) - start;
        // Run longer causal scans first and skip unused slots.
        int const m = (rows + 7) / 8 - 1 - (slot - b - start / 8);
        return {m, int(blockIdx.y), m < 0 ? -1 : b, 0};
    }
};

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
          , class LaunchConfig = flash::QsaConfig
          , bool UseDecoupled = false
          , bool TeamPingPong = false
          , bool PreparedDecode = false
          , int OverrideM = 0
#ifdef FLASHATTENTION_D256_FWD_IMPL
          , bool D256Training = false
          , bool D256SingleKV = false
          , bool R1Group64 = false
          , bool R1ThreeWaves = false
#endif
          >
#else
          bool PackGQA, bool Split, bool V_colmajor>
#endif
#ifdef FLASHATTENTION_D256_FWD_IMPL
std::conditional_t<D256Training, bool, void>
#else
void
#endif
run_flash_fwd(Flash_fwd_params &params, hggcStream_t stream) {
#ifdef USE_PPU
#ifdef FLASHATTENTION_DISABLE_SM90
    // Reuse the original mainloop and epilogue for both scheduling orders.
    static constexpr bool DenseTail = cute::is_same_v<LaunchConfig, flash::Bf16Mtp5DenseTailFirstConfig>;
    static constexpr bool TailFirst = DenseTail || cute::is_same_v<LaunchConfig, flash::Bf16Mtp5TailFirstConfig>;
    using QsaConfig = std::conditional_t<DenseTail, flash::Bf16Mtp5DenseConfig,
                      std::conditional_t<TailFirst, flash::Bf16Mtp5LongConfig, LaunchConfig>>;
#else
    using QsaConfig = LaunchConfig;
#endif
    // Only the opted-in BF16 hd256 decode call carries a compact worklist.
    // Other phases instantiate their existing scheduler.
    if constexpr (!PreparedDecode && OverrideM != 80 && Arch == 89 && kHeadDim == 256 && kHeadDimV == 256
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
#if USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && defined(FLASHATTENTION_DISABLE_SM90)
    static constexpr bool DenseCausalM64 = !Is_QSA && !UseDecoupled && Arch == 89 && Is_causal && Varlen
        && !PagedKVNonTMA && !PagedKVAiu && !Split && QsaConfig::SingleTile
        && QsaConfig::M == 64 && QsaConfig::N == 32 && QsaConfig::TsmQ && QsaConfig::TsmKV;
    static constexpr bool Fp8UnionM64 = !Is_QSA && !UseDecoupled && Arch == 89 && Varlen
        && (cute::is_same_v<Element, cutlass::float_e4m3_t> || cute::is_same_v<Element, cutlass::float_e5m2_t>)
        && !PagedKVNonTMA && !PagedKVAiu && !Split && QsaConfig::SingleTile
        && QsaConfig::M == 64 && QsaConfig::N == 64 && QsaConfig::Warps == 4 && QsaConfig::Stages == 2;
    static constexpr bool QsaCausalM64 = DenseCausalM64 || (Fp8UnionM64 && Is_causal);
#else
    static constexpr bool DenseCausalM64 = false;
    static constexpr bool Fp8UnionM64 = false;
    static constexpr bool QsaCausalM64 = false;
#endif
    static_assert(!QsaConfig::M || ((Is_QSA || QsaCausalM64 || Fp8UnionM64) && kHeadDim == 256
                  && kHeadDimV * QsaConfig::VParts == 256 && PackGQA),
                  "Explicit tiles require packed hdim256 QSA or contiguous causal/union M64");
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
#ifdef FLASHATTENTION_D256_FWD_IMPL
        if constexpr (D256Training && !PackGQA) {
            static_assert(Arch == 89 && ClusterM == 1
                && ((kHeadDim == 256 && kHeadDimV == 256) || (kHeadDim == 192 && kHeadDimV == 128))
                && (Is_causal || !Varlen)
                && !PackGQA && !PagedKVNonTMA && !Split && !Has_softcap && !AppendKV);
            return std::tuple<int, int, int, int, bool>{64, kHeadDim == 192 ? 112 : 48, 4, 1, true};
        } else
#endif
        if constexpr (OverrideM == 128) {
            return std::tuple<int, int, int, int, bool>{128, 96, 4, 1, false};
        } else if constexpr (OverrideM != 0) {
            static_assert(OverrideM == 80 || (Is_FP8 ? OverrideM == 64 : OverrideM == 96));
            return tile_size_fwd_ppu_mtp(OverrideM, Is_FP8);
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
                Is_QSA, QsaConfig, UseDecoupled, TeamPingPong, PreparedDecode, 128>(params, stream);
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
    // Unsplit BF16 MTP5 has exactly one tile per KV head. Dispatch it directly.
    static constexpr bool DirectMtp5 = OverrideM == 80 && !Is_FP8 && !Split;
    static constexpr bool UsePersistentScheduler = !DirectMtp5 && !TeamPingPong && !QsaConfig::SingleTile
        && (Is_QSA || Varlen || Is_causal);
    using DefaultScheduler = std::conditional_t<Is_QSA && QsaConfig::GroupPrefix,
        flash::QsaPrefixTileScheduler,
        std::conditional_t<Is_QSA && (QsaConfig::SingleTile || Arch == 80),
            flash::QsaSingleTileScheduler<Varlen, Split,
                QsaConfig::QueryFirst, Arch == 80, QsaConfig::VParts>,
            std::conditional_t<(UseDecoupled || QsaCausalM64 || Fp8UnionM64) && QsaConfig::SingleTile && Varlen,
                flash::QsaRunTileScheduler<kBlockM, Is_causal, true>,
                std::conditional_t<UsePersistentScheduler, SchedulerPersistent, SchedulerSingleTile>>>>;
    using DenseScheduler = std::conditional_t<cute::is_same_v<QsaConfig, flash::Bf16Mtp5PageEdgeConfig>,
        flash::Bf16Mtp5WideScheduler, DefaultScheduler>;
    using Scheduler = std::conditional_t<TailFirst,
        flash::Bf16Mtp5LongScheduler,
        std::conditional_t<cute::is_same_v<QsaConfig, flash::Bf16Mtp5StaticConfig>,
        flash::Bf16Mtp5StaticScheduler,
        std::conditional_t<std::is_base_of_v<flash::Mtp5TinyConfig, QsaConfig>,
        flash::Mtp5TinyScheduler<cute::is_same_v<QsaConfig, flash::Mtp5TinySingleConfig>>,
        std::conditional_t<cute::is_same_v<QsaConfig, flash::Mtp5SingleWaveConfig>,
        flash::Mtp5SingleWaveScheduler, DenseScheduler>>>>;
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
#ifdef FLASHATTENTION_D256_FWD_IMPL
    using PackedScheduler = std::conditional_t<Varlen, flash::D256PackedGQAScheduler, SchedulerSingleTile>;
    static_assert(!R1Group64 || (D256Training && !D256SingleKV && !PackGQA && !Split
                  && Varlen && Is_causal && kHeadDim == 192 && kHeadDimV == 128 && kBlockM == 64));
    static_assert(!R1ThreeWaves || R1Group64);
    using GroupScheduler = std::conditional_t<R1ThreeWaves, flash::R1Group64Scheduler117, flash::R1Group64Scheduler>;
    using TeamScheduler = std::conditional_t<R1Group64, GroupScheduler, SchedulerSingleTile>;
    using D256Kernel = std::conditional_t<PackGQA,
        flash::FlashAttnFwdSm80<CollectiveMainloop, CollectiveEpilogue, PackedScheduler>,
        flash::FlashAttnFwdD256Team<CollectiveMainloop, CollectiveEpilogue, TeamScheduler, D256SingleKV>>;
    using AttnKernel = std::conditional_t<D256Training, flash::enable_sm89<D256Kernel>, RegularAttnKernel>;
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
        [&] {
            if constexpr (QsaConfig::CombinePrivate) {
                return flash::QsaCombineParams<true>{params.qsa_combine_priv_ptr, params.qsa_combine_priv_lse_ptr,
                    params.qsa_combine_routes_ptr, params.qsa_any_private_ptr};
            } else { return flash::QsaCombineParams<false>{}; }
        }(),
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
#ifdef FLASHATTENTION_D256_FWD_IMPL
    if constexpr (D256Training && PackGQA && Varlen) {
        static_assert(kBlockM == 64);
        num_blocks_m = cute::ceil_div(params.total_q, 8) + params.b - 1;
    }
#endif
    typename flash::TileSchedulerArguments scheduler_args {
#ifdef USE_PPU
        params.is_varlen_q /* varlen_q */, params.total_q / params.b < 0.5 * params.seqlen_q /* extreme_varlen_q */,
#endif
        num_blocks_m, !PackGQA ? params.h : params.h_k, params.b, params.num_splits,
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

#ifdef USE_PPU
    constexpr bool inline_split_plan = std::is_base_of_v<flash::Mtp5TinyConfig, QsaConfig>
        || cute::is_same_v<QsaConfig, flash::Bf16Mtp5StaticConfig>;
#else
    constexpr bool inline_split_plan = false;
#endif
    if (!inline_split_plan && Varlen && params.num_splits_dynamic_ptr && !params.skip_scheduler_metadata_computation) {
        prepare_varlen_num_blocks(params, stream, PackGQA, kBlockM, kBlockN, Arch >= 90 /*enable_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    }

    int device;
#ifdef FLASHATTENTION_D256_FWD_IMPL
    auto const check_hggc = [](hggcError_t status) {
        if (status != hggcSuccess) { throw std::runtime_error(hggcGetErrorString(status)); }
    };
    check_hggc(hggcGetDevice(&device));
#else
    CHECK_CUDA(hggcGetDevice(&device));
#endif
    typename AttnKernel::Params kernel_params = [&] {
#ifdef USE_PPU
        if constexpr (Arch < 90) {
            return AttnKernel::to_underlying_arguments({
                mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args, params.qsa_any_fallback_ptr
            });
        } else
#endif
        {
            return AttnKernel::to_underlying_arguments({
                mainloop_args, epilogue_args, {device, params.num_sm}, scheduler_args
            });
        }
    }();

#if defined(USE_PPU) && defined(FLASHATTENTION_DISABLE_SM90)
    if constexpr (inline_split_plan) {
        static_assert(kBlockM == 80 && kBlockN == (Is_FP8 ? 128 : 48) && Split && PackGQA);
        kernel_params.scheduler.used_k = params.seqused_k;
        kernel_params.scheduler.splits = params.num_splits_dynamic_ptr;
    }
#endif
    dim3 grid_dims = AttnKernel::get_grid_shape(kernel_params);
#ifdef FLASHATTENTION_D256_FWD_IMPL
    if constexpr (D256Training) {
        // Packed grids can compact to z=1. Larger non-compacted grids need the general scheduler.
        if (grid_dims.y > 65535 || grid_dims.z > 65535
                || int64_t(grid_dims.x) * grid_dims.y > INT_MAX) { return false; }
    }
#endif
    dim3 block_dims = AttnKernel::get_block_shape();
    int smem_size = AttnKernel::SharedStorageSize;
#ifdef FLASHATTENTION_D256_FWD_IMPL
    if constexpr (D256Training) {
        static_assert(Arch == 89 && ClusterM == 1);
        auto kernel = cutlass::device_kernel<AttnKernel>;
        if (smem_size >= 48 * 1024) {
            auto const status = hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size);
            if (status == hggcErrorInvalidValue || status == hggcErrorNotSupported) {
                auto const last = hggcGetLastError();
                if (last == hggcSuccess || last == status) { return false; }
                check_hggc(last);
            }
            check_hggc(status);
        }
        // All D256 grids above are independent of occupancy. Check the native
        // launch result before reporting success, even when the last error is clear.
        void* args[] = {&kernel_params};
        auto const status = hggcLaunchKernel(kernel, grid_dims, block_dims, args, smem_size, stream);
        auto const last = hggcGetLastError();
        check_hggc(status);
        check_hggc(last);
        return true;
    }
#endif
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
            CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        }
#ifdef USE_PPU
        if constexpr (DenseCausalM64 || Fp8UnionM64) {
            // The scheduler applies its own four-CTA cap to the raw SM count.
            static_assert(AttnKernel::MaxThreadsPerBlock == 128 && AttnKernel::SharedStorageSize == 64 * 1024);
            grid_dims = Scheduler::get_grid_shape(kernel_params.scheduler, kernel_params.hw_info.cu_count);
        } else if constexpr (!inline_split_plan) {
            // Tiny MTP5 already has the fixed two-head grid from get_grid_shape.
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
        }

        // hggcFuncAttributes attr;
        // hggcFuncGetAttributes(&attr, kernel);
        // printf("vreg:%d, stack:%d\n", int(attr.numRegs), int(attr.localSizeBytes));
#endif
        // kernel<<<grid_dims, block_dims, smem_size, stream>>>(kernel_params);
        cutlass::kernel_launch<AttnKernel>(grid_dims, block_dims, smem_size, stream, kernel_params,
                                           Arch >= 90 && Varlen && params.num_splits_dynamic_ptr && !params.skip_scheduler_metadata_computation /*launch_with_pdl*/);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA, bool Is_QSA>
void run_mha_fwd_(Flash_fwd_params &params, hggcStream_t stream) {
    static_assert(sizeof(T) == 2 || sizeof(T) == 1, "Only 16bit and 8bit are supported");
#if defined(FLASHATTENTION_PPU_SM89) && defined(FLASHATTENTION_ENABLE_FP8_E5M2) && !defined(FLASHATTENTION_DISABLE_FP8)
    if constexpr (Arch == 89 && cute::is_same_v<T, cutlass::float_e4m3_t> && !Is_QSA) {
        if (params.is_e5m2) {
            return run_mha_fwd_<Arch, cutlass::float_e5m2_t, kHeadDim, kHeadDimV, Split, PagedKVNonTMA, Has_softcap, PackGQA, Is_QSA>(params, stream);
        }
    }
#endif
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
#if !defined(FA3_HLLM_BUILD) && !defined(FLASHATTENTION_DISABLE_PACKGQA) && !defined(FLASHATTENTION_DISABLE_VARLEN)
    if constexpr (Arch == 89 && PagedKVNonTMA && PackGQA && !Has_softcap && !Is_QSA
                  && kHeadDim == kHeadDimV
                  && ((kHeadDim == 256 && cute::is_same_v<T, cutlass::bfloat16_t>)
                      || (kHeadDim == 128 && cute::is_same_v<T, cutlass::float_e4m3_t>))) {
        auto launch_mtp = [&](auto m, auto config) {
            return run_flash_fwd<Arch, kHeadDim, kHeadDimV, 1, T, T_out,
                false /*causal*/, false /*local*/, false, true /*Varlen*/,
                true /*PagedKV*/, true /*PagedKVAiu*/, 16, false, false,
                true /*PackGQA*/, Split, false, false, false, false, false,
                decltype(config), false, false, false, decltype(m)::value>(params, stream);
        };
        if (params.mtp_block_m) {
            if constexpr (Is_FP8) {
                if constexpr (Split) {
                    // Long FP8 scans with many independent requests benefit
                    // from prefetching the next tile's randomly paged KV.
                    if (params.mtp_block_m == 80 && params.num_sm == 39 && params.h_k == 2
                        && params.b >= 256 && params.seqlen_k >= 65536
                        && int64_t(params.b) * params.seqlen_k >= 32 * 1024 * 1024) {
                        return launch_mtp(Int<80>{}, flash::Fp8Mtp5PrefetchConfig{});
                    }
                    if (int const waves = small_mtp5_waves(params)) {
                        if (params.b <= 3 && params.seqlen_k <= 131072 && params.num_splits == small_mtp5_budget(1)
                            && !params.skip_scheduler_metadata_computation
                            && (params.b == 1 || params.num_splits_dynamic_ptr)) {
                            if (params.b == 1) { return launch_mtp(Int<80>{}, flash::Mtp5TinySingleConfig{}); }
                            return launch_mtp(Int<80>{}, flash::Mtp5TinyConfig{});
                        }
                        if (waves == 1) { return launch_mtp(Int<80>{}, flash::Mtp5SingleWaveConfig{}); }
                        return launch_mtp(Int<80>{}, flash::Mtp5SmallConfig{});
                    }
                }
                if (params.mtp_block_m == 80) { return launch_mtp(Int<80>{}, flash::QsaConfig{}); }
                return launch_mtp(Int<64>{}, flash::QsaConfig{});
            } else {
                if constexpr (Split) {
                    if (bf16_mtp5_single_wave(params)) {
                        return launch_mtp(Int<80>{}, flash::Bf16Mtp5StaticConfig{});
                    }
                    if (params.mtp_block_m == 80 && params.b >= 4 && params.b <= 128
                        && params.seqlen_k >= 65536) {
                        // The 39-CU two-wave plan benefits from tail-first dispatch
                        // at 7-10 requests. Preserve the baseline for one-wave plans
                        // and wider batches where skew can delay the last CTA.
                        bool const tail_first = params.b >= 7 && params.b <= 10;
                        // A dense [page, 272, 2, 256] cache admits constant-stride addressing.
                        // Padded, interleaved and mixed-stride caches keep their original path.
                        // At 4-5 requests the last CTA dominates and the benefit
                        // varies with page assignment. Keep those batches unchanged.
                        if (params.num_sm == 39 && params.b >= 6
                            && params.page_size == 272 && params.h_k == 2
                            && params.k_row_stride == 512 && params.v_row_stride == 512
                            && params.k_batch_stride == 272 * 512 && params.v_batch_stride == 272 * 512
                            && params.k_head_stride == 256 && params.v_head_stride == 256) {
                            if (tail_first) { return launch_mtp(Int<80>{}, flash::Bf16Mtp5DenseTailFirstConfig{}); }
                            int64_t const capacity = int64_t(params.b) * params.seqlen_k;
                            if (params.b > params.num_sm && !params.skip_scheduler_metadata_computation &&
                                capacity >= 4 * 1024 * 1024) {
                                // A nearly empty final wave is sensitive to extra work at a
                                // page edge. Estimate it from the planner's uniform M80 case.
                                // The live split counts and their order remain unchanged.
                                int const heads = params.b * params.h_k;
                                int const tiles = cute::ceil_div(params.seqlen_k, 48);
                                int const splits = num_splits_heuristic(heads, params.num_sm, 16, tiles,
                                    1, int(std::min<int64_t>(int64_t(params.seqlen_k) * 1024, INT_MAX)), false, 128);
                                // At 8-12 GiB of K/V, require enough waves to amortize
                                // the extra address calculation on uniform inputs.
                                int const tasks = heads * splits;
                                int const wave = 3 * params.num_sm;
                                int const tail = tasks % wave;
                                if ((capacity >= 6 * 1024 * 1024 || tasks >= 8 * wave) &&
                                    (tail == 0 || tail >= params.num_sm)) {
                                    return launch_mtp(Int<80>{}, flash::Bf16Mtp5PageEdgeConfig{});
                                }
                            }
                            // With roughly one KV head per resident CTA, fewer LLC hints
                            // improve throughput. Keep the page-edge and tail-first paths above.
                            int const heads = params.b * params.h_k;
                            int const wave = 3 * params.num_sm;
                            if (!params.skip_scheduler_metadata_computation && heads > wave - 8 && heads < wave + 8) {
                                return launch_mtp(Int<80>{}, flash::Bf16Mtp5ReducedPrefetchConfig{});
                            }
                            return launch_mtp(Int<80>{}, flash::Bf16Mtp5DenseConfig{});
                        }
                        if (tail_first) {
                            return launch_mtp(Int<80>{}, flash::Bf16Mtp5TailFirstConfig{});
                        }
                        return launch_mtp(Int<80>{}, flash::Bf16Mtp5LongConfig{});
                    }
                }
                if (params.mtp_block_m == 80) {
                    // Small unsplit grids cannot hide the extra page lookup. SplitKV
                    // has more CTAs and benefits at a smaller KV working set.
                    int64_t const tokens = int64_t(params.b) * params.seqlen_k;
                    if (Split ? (params.b > 3 && tokens >= 256 * 1024)
                              : (params.b >= 96 && tokens >= 768 * 1024)) {
                        return launch_mtp(Int<80>{}, flash::Bf16Mtp5PrefetchConfig{});
                    }
                    return launch_mtp(Int<80>{}, flash::Mtp5SmallConfig{});
                }
                return launch_mtp(Int<96>{}, flash::QsaConfig{});
            }
        }
    }
#endif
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
