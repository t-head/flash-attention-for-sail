// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#include "flash_fwd_launch_template.h"

#ifndef FLASHATTENTION_DISABLE_SM8x
#ifndef FLASHATTENTION_DISABLE_HDIM256
template void run_mha_fwd_<80, cutlass::bfloat16_t, 256, 256, false, false, false, false>(Flash_fwd_params &params, hggcStream_t stream);
template void run_mha_fwd_<89, cutlass::bfloat16_t, 256, 256, false, false, false, false>(Flash_fwd_params &params, hggcStream_t stream);
#ifndef FLASHATTENTION_DISABLE_SM86
template void run_mha_fwd_<86, cutlass::bfloat16_t, 256, 256, false, false, false, false>(Flash_fwd_params &params, hggcStream_t stream);
#endif
#endif
#endif

#include "flash_fwd_d256_dispatch.h"

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN)
bool try_d256_training_fwd(Flash_fwd_params& p, hggcStream_t stream) {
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
    if (!(flash::is_d256_training_fwd_shape(p) && p.v_dim_stride == 1
            && (p.is_causal || singleton) && !p.is_local
            && (single_sequence || packed_sequences || fixed_batch)
            && !prefer_persistent
            && p.seqlen_q > 0 && p.seqlen_k > 0
            && p.window_size_left == p.seqlen_k - 1 && p.window_size_right == 0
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

    using Bf16 = cutlass::bfloat16_t;
    auto launch = [&](auto varlen, auto packed, auto late_qk_release) {
        return run_flash_fwd<89, 256, 256, 1, Bf16, Bf16,
            true, false, false, decltype(varlen)::value, false, false, 1, false, false,
            false, false, false, false, false, false, false, flash::QsaConfig, false /*UseDecoupled*/, false /*TeamPingPong*/, true /*D256Team*/,
            decltype(packed)::value, decltype(late_qk_release)::value>(p, stream);
    };
    auto launch_layout = [&](auto late_qk_release) {
        if (fixed_batch) { return launch(std::false_type{}, std::false_type{}, late_qk_release); }
        return packed_sequences ? launch(std::true_type{}, std::true_type{}, late_qk_release)
                                : launch(std::true_type{}, std::false_type{}, late_qk_release);
    };
    constexpr int kMinSeqLenForLateQkRelease = 8192;
    return p.seqlen_k >= kMinSeqLenForLateQkRelease ? launch_layout(std::true_type{})
                                                    : launch_layout(std::false_type{});
}
#endif
