// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#if defined(FLASHATTENTION_QSA_FP8) && FLASHATTENTION_ENABLE_DECOUPLED
#define FLASHATTENTION_QSA_GROUP4_FAST
#endif
#include "flash_fwd_launch_template.h"

#ifdef FLASHATTENTION_QSA_FP8
#include "qsa/fp8_warp_layout.h"
#include "qsa/fp8_warps.h"
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && !defined(PPU_FP8_CVT_ENABLED)
#error "QSA FP8 requires ACTLIZE hardware FP8 conversion support"
#endif
namespace qsa {
struct Fp8Base : flash::QsaConfig {
    static constexpr bool TsmQ = true, TsmKV = true;
    static constexpr int Group = 1, M = 16, N = 32, Warps = 1, Stages = 1;
    static constexpr int RowBytes = 0, KVStride = 0;
    static constexpr bool QRegs = true, FixedGroup = false, ShareKV = false;
    static constexpr int VParts = 1;
    static constexpr bool DirectIndex = false, DirectGroupIndex = true, SingleTile = false;
    static constexpr bool Fp8DirectSplit = true;
};
// Generalized tuned decode & flat-KV kernels: N=32, Stages=1 (16 KB TSM -> 16 CTAs/CU).
// Unsplit S0 (decode / MTP / Union QueryFirst fallback) caches KV in L1 and schedules query-first;
// split decode S1 streams global. H8 variants trim padded high rows 8..15 for GQA 1..8.
struct Fp8TunedDirectS1 : Fp8Base {
    static constexpr int N = 32, Stages = 1, RowBytes = 128;
    static constexpr bool DirectIndex = false, SingleTile = true;
};
struct Fp8TunedDirect : Fp8TunedDirectS1 {
    static constexpr bool CacheKVInL1 = true, QueryFirst = true;
};
struct Fp8TunedDirectH8S1 : Fp8TunedDirectS1 {
    static constexpr bool TrimHighRows = true;
};
struct Fp8TunedDirectH8 : Fp8TunedDirect {
    static constexpr bool TrimHighRows = true;
};
// Universal fallback for GQA 1..32 non-flat/strided/gapped/varlen/b>65535:
// 2 warps, M=32, N=64, Stages=2, Q in TSM (0 B stack), Fp8PvNsplit on unsplit.
struct Fp8Generic32 : Fp8Base {
    static constexpr int M = 32, N = 64, Warps = 2, Stages = 2;
    static constexpr bool QRegs = false;
};
template <bool Split, class Config = Fp8Generic32>
void launch_fp8(Flash_fwd_params &p, hggcStream_t stream) {
    run_flash_fwd<89, 256, 256 / Config::VParts, 1, cutlass::float_e4m3_t, cutlass::bfloat16_t,
                  true, false, false, true, true, false, 1, false, false, true, Split, false, false,
                  true, false, true, Config>(p, stream);
}

template<int Heads>
static void launch_compact_grid(Flash_fwd_params& p, hggcStream_t stream) {
    using qsa::warp_detail::fp8_qsa_warp_forward;
    dim3 grid(1, p.total_q, p.num_splits);
    if (p.num_splits > 1) {
        if (p.total_q <= p.num_sm)
            fp8_qsa_warp_forward<Heads, true, 8, 128, 3><<<grid, 256, 0, stream>>>(p);
        else
            fp8_qsa_warp_forward<Heads, true, 4, 64, 3><<<grid, 128, 0, stream>>>(p);
    } else if (p.total_q <= 2 * p.num_sm)
        fp8_qsa_warp_forward<Heads, false, 8, 128, 3><<<grid, 256, 0, stream>>>(p);
    else if (p.total_q <= 3 * p.num_sm)
        fp8_qsa_warp_forward<Heads, false, 8, 128, 2><<<grid, 256, 0, stream>>>(p);
    else if (p.total_q > 4 * p.num_sm && p.total_q <= 6 * p.num_sm)
        fp8_qsa_warp_forward<Heads, false, 4, 64, 2><<<grid, 128, 0, stream>>>(p);
    else
        fp8_qsa_warp_forward<Heads, false, 4, 64, 3><<<grid, 128, 0, stream>>>(p);
}

}  // namespace qsa

bool run_qsa_fp8(Flash_fwd_params &p, hggcStream_t stream) {
    using namespace qsa;
    if (!qsa_fp8_config_supported(p) || !p.pack_gqa) {
        return false;
    }
    // With enough H8 rows to hide latency and a K or V pool over
    // 2 GiB, keep the direct gather for the large address range.
    bool const wide_pool = p.h == 8 && p.num_splits == 1 && p.num_pages > (1 << 17) &&
                           p.total_q >= 12 * p.num_sm;
    if (!wide_pool && qsa_fp8_compact_grid(p) && !p.num_splits_dynamic_ptr && !p.tile_count_semaphore) {
        if (p.h == 8) launch_compact_grid<8>(p, stream);
        else launch_compact_grid<12>(p, stream);
        return true;
    }
    if (qsa_fp8_uses_warp_layout(p) && p.num_splits >= 1 && !qsa_fp8_union_shape(p)) {
        // One query per CTA, with FA3's existing split workspace.
        if (p.h == 6) launch_fp8_warps_for<6>(p, stream);
        else launch_fp8_warps_for<24>(p, stream);
        return true;
    }
    if (qsa_fp8_uses_query_first(p)) {
        if (p.h / p.h_k <= 8) { launch_fp8<false, Fp8TunedDirectH8>(p, stream); }
        else { launch_fp8<false, Fp8TunedDirect>(p, stream); }
    } else if (qsa_fp8_uses_tuned_layout(p)) {
        if (p.h / p.h_k <= 8) {
            if (p.num_splits == 1) { launch_fp8<false, Fp8TunedDirectH8>(p, stream); }
            else { launch_fp8<true, Fp8TunedDirectH8S1>(p, stream); }
        } else {
            if (p.num_splits == 1) { launch_fp8<false, Fp8TunedDirect>(p, stream); }
            else { launch_fp8<true, Fp8TunedDirectS1>(p, stream); }
        }
    } else {
        if (p.num_splits == 1) { launch_fp8<false, Fp8Generic32>(p, stream); }
        else { launch_fp8<true, Fp8Generic32>(p, stream); }
    }
    // flash_api.cpp invokes the existing combine dispatch after forward.
    return true;
}

bool run_qsa_fp8_warp_merge(Flash_fwd_params const& p, hggcStream_t stream) {
    if (p.num_splits <= 1 || !p.is_bf16 || !p.pack_gqa ||
        p.num_splits_dynamic_ptr || p.tile_count_semaphore || !p.oaccum_ptr ||
        !p.softmax_lseaccum_ptr || !qsa_fp8_short_selector(p) ||
        (!qsa_fp8_uses_warp_layout(p) && !qsa_fp8_compact_grid(p))) return false;
    return qsa::warp_detail::launch_merge(p, stream);
}

#endif  // FLASHATTENTION_QSA_FP8

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_PACKGQA) && !defined(FA3_HLLM_BUILD)
namespace qsa_pipeline {
struct Group4Prefix : flash::QsaConfig {
    using Element = cutlass::bfloat16_t;
    static constexpr int PageBlock = 16;
    static constexpr int M = 128, N = 32, Warps = 8, Stages = 1, RowBytes = 128, PrefetchB = 2;
    static constexpr bool CacheKVInL1 = true;
    static constexpr bool DirectIndex = true, SingleTile = true, GroupPrefix = true;
    static constexpr bool QRegs = false, TsmQ = true, TsmKV = true;
    static constexpr bool AdaptiveVWait = true, ReuseTokenIndices = true;
};
struct Group4PrefixLong : Group4Prefix {
    static constexpr int M = 64, Warps = 4, RowBytes = 64;
};
struct Group4PrefixGqa12 : Group4PrefixLong {
    static constexpr bool EarlyIndex = false;
    static constexpr bool FixedGroup = true;
    static constexpr int Group = 12;
};

struct Group4PrefixGqa12Short : Group4PrefixGqa12 {
    static constexpr bool EarlyIndex = true;
};

#ifdef FLASHATTENTION_QSA_FP8
struct Fp8Group4PrefixM64 : flash::QsaConfig {
    using Element = cutlass::float_e4m3_t;
    static constexpr int PageBlock = 1;
    static constexpr int M = 64, N = 64, Warps = 4, Stages = 2, RowBytes = 128;
    static constexpr bool CacheKVInL1 = true;
    static constexpr bool DirectIndex = true, SingleTile = true, GroupPrefix = true;
    static constexpr bool QRegs = false, TsmQ = true, TsmKV = true;
    static constexpr bool ReuseTokenIndices = true;
};
#endif

template <typename Config>
void launch_micro_impl(Flash_fwd_params& p, hggcStream_t stream) {
    run_flash_fwd<89, 256, 256, 1, typename Config::Element, cutlass::bfloat16_t,
        false, false, false, true, true, false, Config::PageBlock, false, false,
        true, false, false, false, false, false, true, Config>(p, stream);
}

void launch_micro(Flash_fwd_params& p, hggcStream_t stream) {
#ifdef FLASHATTENTION_QSA_FP8
    if (p.is_e4m3) {
        launch_micro_impl<Fp8Group4PrefixM64>(p, stream);
        return;
    }
#endif
    if (p.h_k > 0 && p.h == 12 * p.h_k) {
        if (int64_t(p.num_pages) * p.page_size <= 8192) {
            launch_micro_impl<Group4PrefixGqa12Short>(p, stream);
        } else {
            launch_micro_impl<Group4PrefixGqa12>(p, stream);
        }
    } else if (p.h_k > 0 && ((p.h == 16 * p.h_k && p.knew_head_stride == 4)
            || p.h <= 8 * p.h_k)) {
        launch_micro_impl<Group4PrefixLong>(p, stream);
    } else {
        launch_micro_impl<Group4Prefix>(p, stream);
    }
}
}
#endif
