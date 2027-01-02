#pragma once

#ifdef USE_PPU
#include "flash.h"

// The two KV heads share one wave across all requests.
inline bool small_bf16_mtp5(Flash_fwd_params const& p) {
    // The combine dispatch also sets is_bf16 for FP8 inputs with BF16 output.
    return p.is_bf16 && !p.is_e4m3 && p.mtp_block_m == 80 && p.dv == 256
        && p.b >= 1 && p.b <= 3 && p.seqlen_k >= 65536;
}

// The FP8 M80 route already guarantees five queries, GQA16, page size 16
// and automatic splits. These wave counts are tuned for two KV heads
// on the 39-CU SM89 device. Larger batches keep the general scheduler.
inline int small_mtp5_waves(Flash_fwd_params const& p) {
    if (!p.is_e4m3 || p.mtp_block_m != 80 || p.arch != 89 || p.num_sm != 39 || p.h_k != 2
        || p.seqlen_k < 65536 || p.b < 1 || p.b > 24) { return 0; }
    return p.b <= 12 ? 1 : 2;
}

constexpr int small_mtp5_budget(int waves) {
    // One partition runs one five-warp CTA per KV head.
    return 3 * 39 * waves / 2;
}

// One planner warp covers up to four requests per lane. Keep the original capacity
// and plan layout, including when the caller supplies its own metadata.
inline int bf16_mtp5_wave_budget(Flash_fwd_params const& p) {
    if (!p.is_bf16 || p.is_e4m3 || p.mtp_block_m != 80 || p.dv != 256
        || p.b < 4 || p.b > 128 || p.seqlen_k < 65536 || p.num_splits <= 1) { return 0; }
    // Leave two partitions of slack on the two-wave schedule. A slow
    // first-wave CTA can otherwise hold up the last pair of KV heads.
    if (p.b <= 6) { return small_mtp5_budget(1); }
    // For larger batches keep several partitions per request to absorb
    // length skew. Reserve a few CTA pairs for uneven wave boundaries.
    if (p.b >= 32) {
        if (p.b <= p.num_sm) { return small_mtp5_budget(4) - 4; }
        if (p.b <= 2 * p.num_sm) { return small_mtp5_budget(5) - 2; }
        return small_mtp5_budget(9) - 6;
    }
    // Below one KV head per CU the split capacity is also bounded by
    // three waves divided by the batch, with no room for uneven tails.
    return p.b * p.h_k < p.num_sm ? small_mtp5_budget(2) - 2 : small_mtp5_budget(3);
}

// Explicit plans at B=2/3 retain their original 29/19 split capacities.
inline bool bf16_mtp5_single_wave(Flash_fwd_params const& p) {
    return small_bf16_mtp5(p) && p.num_splits == small_mtp5_budget(1);
}

// For the SM89 HD64 two-warp tile, doubling the query rows per CTA halves
// the number of K/V scans. Measure the span of the strided rows so that
// compact per-head storage and padded layouts are treated independently.
inline bool should_use_hd64_wide_q(Flash_fwd_params const& p) {
    if (p.arch != 89 || p.d_rounded != 64 || p.dv_rounded != 64 ||
        p.is_fp8() || p.softcap != 0.f || p.num_sm <= 0) {
        return false;
    }
    // Empirical crossover for the combined K/V address span, in bytes.
    constexpr int64_t min_span = 1LL << 30;
    if (int64_t(p.seqlen_k) * (p.k_row_stride + p.v_row_stride) * 2 < min_span) {
        return false;
    }
    // Both tiles sustain 16 resident warps per CU. Keep the smaller tile if
    // rounding up the last query block would add a wave of work.
    auto waves = [&](int rows, int ctas_per_sm) {
        int64_t const blocks = int64_t(p.b) * p.h * ((int64_t(p.seqlen_q) + rows - 1) / rows);
        int64_t const capacity = int64_t(p.num_sm) * ctas_per_sm;
        return (blocks + capacity - 1) / capacity;
    };
    return waves(128, 4) == waves(64, 8);
}

#if USE_AIU && defined(FLASHATTENTION_DISABLE_SM90)
#include <cmath>

inline bool should_use_hd128_team(Flash_fwd_params const& p) {
    if (p.arch != 89 || p.is_fp8() || p.d != 128 || p.dv != 128) { return false; }
    if (p.page_table || p.knew_ptr || p.vnew_ptr || p.softcap != 0.f
        || p.num_splits != 1 || p.is_qsa || p.use_kblockm_16 || p.v_dim_stride != 1) {
        return false;
    }
    bool const varlen = p.cu_seqlens_q || p.cu_seqlens_k || p.seqused_q || p.seqused_k || p.leftpad_k;
#ifdef FLASHATTENTION_ENABLE_HD128_SOFTMAX_SKIP
    // Speculative max-skip lowers the team kernel's break-even sequence length on dense/causal shapes.
    int const min_seqlen_k = p.is_local ? 1024
        : !p.is_causal ? 1536
        : varlen ? 3072
        : (p.seqlen_q <= p.seqlen_k ? 1024 : 3840);
#else
    int const min_seqlen_k = p.is_local ? 1024
        : p.is_causal ? 3840
        : 3072;
#endif
    int64_t const m_blocks = (int64_t(p.seqlen_q) + 127) / 128;
    int64_t const h_groups = p.h % 4 == 0 ? p.h / 4 : (p.h % 2 == 0 ? p.h / 2 : p.h);
    int64_t const m_groups = p.h % 4 == 0 ? m_blocks
        : p.h % 2 == 0 ? (m_blocks + 1) / 2
        : (m_blocks + 3) / 4;
    if (p.h <= 0 || p.num_sm <= 0 || m_groups <= 0 || m_groups > 65535 || p.b > 65535) { return false; }
    if (p.h % 4 != 0 && m_blocks < (p.h % 2 == 0 ? 2 : 4)) { return false; }
    if (p.is_local && (int64_t(p.window_size_left) + p.window_size_right) < 512) { return false; }
    int64_t const ctas = m_groups * h_groups * p.b;
    int64_t const waves = (ctas + p.num_sm - 1) / p.num_sm;
    // Avoid low wave-efficiency tail waste at 1-3 waves (16-warp team runs 1 CTA/SM vs 2 CTAs/SM for 4-warp).
    bool const enough_ctas = (ctas >= 3LL * p.num_sm)
        || (ctas >= p.num_sm && ctas * 100 >= 85LL * waves * p.num_sm)
        || (!p.is_causal && !p.is_local && !varlen && p.seqlen_k >= 8192
            && ctas * 100 >= 80LL * p.num_sm && ctas <= p.num_sm);
    return p.seqlen_k >= min_seqlen_k
        && enough_ctas && p.scale_softmax > 0.f && std::isfinite(p.scale_softmax)
        && !p.kv_batch_idx && !p.s_aux_ptr && !p.qv_ptr && !p.rotary_cos_ptr && !p.rotary_sin_ptr
        && !p.attention_chunk && !p.leftpad_k;
}

inline bool should_use_hd128_paged_team(Flash_fwd_params const& p) {
#if defined(FLASHATTENTION_DISABLE_PAGEDKV) || defined(FLASHATTENTION_DISABLE_VARLEN) \
    || (defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    (void)p;
    return false;
#else
    if (p.arch != 89 || p.is_fp8() || p.d != 128 || p.dv != 128 || p.h <= 0 || p.h % 4 != 0 || p.num_sm <= 0) {
        return false;
    }
    if (!p.page_table || p.page_size <= 0 || p.page_size % 16 != 0) { return false; }
    if (!p.cu_seqlens_q || !p.seqused_k || p.cu_seqlens_k || p.seqused_q) { return false; }
    if (!p.is_causal || p.is_local) { return false; }
    // Restrict paged team (PackGQA=false) to long prefill; short or mixed decode+prefill stays on PackGQA.
#ifdef FLASHATTENTION_ENABLE_HD128_SOFTMAX_SKIP
    int const min_sq = (p.h >= 8 * p.h_k) ? 4096 : 1024;
    if (p.seqlen_q < min_sq || p.seqlen_k < 2048 || p.total_q < 2048) { return false; }
    if (p.b > 1 && p.seqlen_q < 8192 && p.total_q * 4 < 3LL * p.b * p.seqlen_q) { return false; }
#else
    if (p.seqlen_q < 4096 || p.seqlen_k < 8192 || p.total_q < 4096) { return false; }
    if (p.b > 1 && p.seqlen_q < 8192) { return false; }
    if (p.b > 1 && p.seqlen_k > p.seqlen_q && p.h_k < 2) { return false; }
#endif
    if (p.total_q * 2 < int64_t(p.b) * p.seqlen_q) { return false; }
    if (p.b > 1 && int64_t(p.seqlen_k) > 2LL * p.seqlen_q) { return false; }
    int64_t const m_blocks = (int64_t(p.seqlen_q) + 127) / 128;
    if (m_blocks <= 0 || m_blocks > 65535 || p.b > 65535) { return false; }
    int64_t const est_m = (int64_t(p.total_q) + 127LL * p.b) / 128;
    if (est_m * (p.h / 4) < int64_t(p.num_sm)) { return false; }
    return p.scale_softmax > 0.f && std::isfinite(p.scale_softmax)
        && !p.kv_batch_idx && !p.s_aux_ptr && !p.qv_ptr && !p.rotary_cos_ptr && !p.rotary_sin_ptr
        && !p.attention_chunk && !p.leftpad_k && !p.knew_ptr && !p.vnew_ptr && !p.is_qsa && p.num_splits == 1
        && p.softcap == 0.f && !p.use_kblockm_16 && p.v_dim_stride == 1;
#endif
}

#endif
#endif  // USE_PPU
