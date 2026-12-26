/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#ifndef FA3_HLLM_BUILD
#include <Python.h>
#endif // FA3_HLLM_BUILD

#include <cmath>
#include <ATen/EmptyTensor.h>

#include <torch/nn/functional/padding.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cmath>
#include <limits>
#include <type_traits>
#include <cutlass/numeric_types.h>
#include "flash.h"
#ifdef USE_PPU
#include "qsa/dispatch.h"
#include "qsa/union_launch.h"
#include "flash_fwd_dispatch.h"
#include "decode_scratch.h"
#endif
#include "static_switch.h"
#include "tile_size.h"
#include "heuristics.h"
#include "cuda_check.h"
#ifdef USE_PPU
#include "fmha_profiling_interface.hpp"
#endif

#ifndef FA3_HLLM_BUILD
extern "C" {
/* Creates a dummy empty _C module that can be imported from Python.
    The import from Python will load the .so consisting of this file
    in this extension, so that the TORCH_LIBRARY static initializers
    below are run. */
PyObject* PyInit__C(void)
{
    static struct PyModuleDef module_def = {
        PyModuleDef_HEAD_INIT,
        "_C",   /* name of module */
        NULL,   /* module documentation, may be NULL */
        -1,     /* size of per-interpreter state of the module,
                    or -1 if the module keeps state in global variables. */
        NULL,   /* methods */
    };
    return PyModule_Create(&module_def);
}
}
#endif // FA3_HLLM_BUILD

#define CHECK_DEVICE(x) TORCH_CHECK(x.is_cuda(), #x " must be on CUDA")
#define CHECK_SHAPE(x, ...) TORCH_CHECK(x.sizes() == torch::IntArrayRef({__VA_ARGS__}), #x " must have shape (" #__VA_ARGS__ ")")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")

#ifdef FA3_HLLM_BUILD
namespace hllm_fa3 {
constexpr size_t DEFAULT_MAX_WORKSPACE_SIZE = 2147483648; // Default workspace is set as 2GB, since Holmes/Holmes-LLM default workspace is 2GB

int adjust_num_splits(int num_splits_in, Flash_fwd_params &params);

inline size_t getMaxWorkspaceSize(void) {
    static bool init = false;
    static size_t max_workspace_size = DEFAULT_MAX_WORKSPACE_SIZE;
    if (!init) {
        init = true;
        const char* max_workspace_size_env = std::getenv("FA_MAX_WORKSPACE_SIZE");
        if (max_workspace_size_env != nullptr) {
            max_workspace_size = std::stoull(max_workspace_size_env);
            printf("Setting FA3's max_workspace_size as %zu\n", max_workspace_size);
        }
    }

    return max_workspace_size;
}

// If num_splits > 0, return really needed size
// If num_splits == 0, return max allowed needed size for compile(will tune) and runtime phase
size_t get_workspace_size(int b, int s_q, int s_k, int h, int h_kv, int d, int d_v, bool is_generation_phase=false, int num_splits=0, bool compile_tune_mode=false) {
    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    const int d_rounded = round_multiple(d, 32);

    size_t fa3_workspace_size = 0;
    // In order to prevent the estimated workspace from being too large, set the maximum allowed workspace size to 2GB(can be overwritten by env var)
    size_t max_allowed_workspace_size = getMaxWorkspaceSize();

    // Get real num_splits
    if (num_splits == 0) {
        // get accurate workspace_size requires many params which are complicated to get in compile phase, use max_allowed_workspace_size now.
        return max_allowed_workspace_size;
    } else {
        size_t softmax_lse_workspace_size = sizeof(float) * b * h * s_q;
        size_t softmax_lse_accum_workspace_size = num_splits <= 1 ? 0 : sizeof(float) * num_splits * b * h * s_q;
        size_t out_accum_workspace_size = num_splits <= 1 ? 0 : sizeof(float) * num_splits * b * h * s_q * d_rounded;
        fa3_workspace_size = softmax_lse_workspace_size + softmax_lse_accum_workspace_size + out_accum_workspace_size;
        return fa3_workspace_size;
    }
}

int getEnvNumSplits() {
    static bool init = false;
    static int num_splits = 0;
    if (!init) {
        init = true;
        const char* num_splits_env = std::getenv("FA_NUM_SPLITS");
        if (num_splits_env) {
            num_splits = std::atoi(num_splits_env);
            if (num_splits <= 0) {
                printf("Invalid value for FA_NUM_SPLITS. Will use calculated values instead!\n");
            }
        }
    }
    return num_splits;
}

int adjust_num_splits(int num_splits_in, Flash_fwd_params const& params) {
    // For debug only
    int num_splits_env = getEnvNumSplits();
    if (num_splits_env > 0) { return num_splits_env; }

    // Check if it will exceed max_workspace_size (only in runtime phase)
    if (params.workspace_ptr
        && get_workspace_size(params.b, params.seqlen_q, params.seqlen_k, params.h, params.h_k, params.d, params.d, params.seqlen_q <= 5/*is_generation_phase*/, num_splits_in)
            > params.max_workspace_size) {
        return 1;
    }

    return num_splits_in;
}

}
#endif // FA3_HLLM_BUILD

#ifdef FA3_HLLM_BUILD
namespace hllm_fa3 {
#endif // FA3_HLLM_BUILD

#ifdef FLASHATTENTION_HAS_D256_FWD
// AIU stores a signed 32-bit row stride and converts it to bytes before widening.
// Both the team and regular kernels use this descriptor. Only copy unsafe views.
static void normalize_d256_input(at::Tensor& t) {
    constexpr int64_t max_stride = std::numeric_limits<int>::max() / sizeof(at::BFloat16);
    if (t.stride(-3) > max_stride || reinterpret_cast<uintptr_t>(t.data_ptr()) % 16
            || t.stride(-3) % 8 || t.stride(-2) % 8 || (t.dim() == 4 && t.stride(0) % 8)) {
        t = t.clone(at::MemoryFormat::Contiguous);
        TORCH_CHECK(t.stride(-3) <= max_stride, "HD256 row stride exceeds the AIU byte stride limit");
    }
}
#endif

void set_params_fprop(Flash_fwd_params &params,
                      // sizes
                      const size_t b,
                      const size_t seqlen_q,
                      const size_t seqlen_k,
                      const size_t seqlen_q_rounded,
                      const size_t seqlen_k_rounded,
                      const size_t h,
                      const size_t h_k,
                      const size_t d,
                      const size_t d_rounded,
                      // device pointers
                      const at::Tensor q,
                      const at::Tensor k,
                      const at::Tensor v,
                      at::Tensor out,
                      void *cu_seqlens_q_d,
                      void *cu_seqlens_k_d,
                      void *seqused_q,
                      void *seqused_k,
                      void *softmax_lse_d,
                      float p_dropout,
                      float softmax_scale,
                      int window_size_left,
                      int window_size_right,
                      int attention_chunk,
                      const float softcap=0.f,
                      const int sm_margin=0) {

    // Reset the parameters
    params = {};

    params.is_bf16 = q.dtype() == torch::kBFloat16;
    params.is_e4m3 = q.dtype() == torch::kFloat8_e4m3fn;

    // Set the pointers and strides.
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    // All stride are in elements, not bytes.
    params.q_row_stride = q.stride(-3);
    params.k_row_stride = k.stride(-3);
    params.v_row_stride = v.stride(-3);
    params.q_head_stride = q.stride(-2);
    params.k_head_stride = k.stride(-2);
    params.v_head_stride = v.stride(-2);
    params.v_dim_stride = v.stride(-1);
    params.o_ptr = out.data_ptr();
    params.o_row_stride = out.stride(-3);
    params.o_head_stride = out.stride(-2);

    if (cu_seqlens_q_d == nullptr) {
        params.q_batch_stride = q.stride(0);
        params.o_batch_stride = out.stride(0);
    }
    if (cu_seqlens_k_d == nullptr) {
        params.k_batch_stride = k.stride(0);
        params.v_batch_stride = v.stride(0);
    }

    params.cu_seqlens_q = static_cast<int *>(cu_seqlens_q_d);
    params.cu_seqlens_k = static_cast<int *>(cu_seqlens_k_d);
    params.seqused_q = static_cast<int *>(seqused_q);
    params.seqused_k = static_cast<int *>(seqused_k);

    // Softmax sum
    params.softmax_lse_ptr = softmax_lse_d;

    // Set the dimensions.
    params.b = b;
    params.h = h;
    params.h_k = h_k;
    params.seqlen_q = seqlen_q;
    params.seqlen_k = seqlen_k;
    params.seqlen_q_rounded = seqlen_q_rounded;
    params.seqlen_k_rounded = seqlen_k_rounded;
    params.d = d;
    params.d_rounded = d_rounded;

    // Set the different scale values.
    params.scale_softmax = softmax_scale;
    params.softcap = softcap;

    // Set this to probability of keeping an element to simplify things.
    params.p_dropout = 1.f - p_dropout;
    // Convert p from float to int so we don't have to convert the random uint to float to compare.
    // [Minor] We want to round down since when we do the comparison we use <= instead of <
    // params.p_dropout_in_uint = uint32_t(std::floor(params.p_dropout * 4294967295.0));
    // params.p_dropout_in_uint16_t = uint16_t(std::floor(params.p_dropout * 65535.0));
    params.p_dropout_in_uint8_t = uint8_t(std::floor(params.p_dropout * 255.0));
    params.rp_dropout = 1.f / params.p_dropout;
    TORCH_CHECK(p_dropout < 1.f);
    #ifdef FLASHATTENTION_DISABLE_DROPOUT
        TORCH_CHECK(p_dropout == 0.0f, "This flash attention build does not support dropout.");
    #endif

    // Causal is the special case where window_size_right == 0 and window_size_left < 0.
    // Local is the more general case where window_size_right >= 0 or window_size_left >= 0.
    params.is_causal = window_size_left < 0 && window_size_right == 0 && attention_chunk == 0;
    params.is_local = (window_size_left >= 0 || window_size_right >= 0 || attention_chunk >= 1) && !params.is_causal;

    // TODO: check this
    if (window_size_left < 0) { window_size_left = seqlen_k - 1; }
    if (window_size_right < 0) { window_size_right = seqlen_q - 1; }
    if (attention_chunk > 0) {
        window_size_left = std::min(window_size_left, attention_chunk - 1);
        window_size_right = std::min(window_size_right, attention_chunk - 1);
    }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.attention_chunk = attention_chunk;

    params.arch = at::cuda::getCurrentDeviceProperties()->major * 10 + at::cuda::getCurrentDeviceProperties()->minor;
#ifdef USE_PPU
    params.num_sm = (std::string(at::cuda::getCurrentDeviceProperties()->name).find("810E") != std::string::npos) ?
        (20 - sm_margin) :
        (at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin);
#else
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin;
#endif

    #ifdef FLASHATTENTION_DISABLE_LOCAL
        TORCH_CHECK(!params.is_local, "This flash attention build does not support local attention.");
    #endif
}

void set_params_dgrad(Flash_bwd_params &params,
                      // sizes
                      const size_t b,
                      const size_t seqlen_q,
                      const size_t seqlen_k,
                      const size_t seqlen_q_rounded,
                      const size_t seqlen_k_rounded,
                      const size_t h,
                      const size_t h_k,
                      const size_t d,
                      const size_t d_rounded,
                      // device pointers
                      const at::Tensor q,
                      const at::Tensor k,
                      const at::Tensor v,
                      const at::Tensor out,
                      const at::Tensor dout,
                      at::Tensor dq,
                      at::Tensor dk,
                      at::Tensor dv,
                      void *cu_seqlens_q_d,
                      void *cu_seqlens_k_d,
                      void *seqused_q,
                      void *seqused_k,
                      void *dq_accum_d,
                      void *dk_accum_d,
                      void *dv_accum_d,
                      void *softmax_lse_d,
                      void *dsoftmax_sum_d,
                      float p_dropout,
                      float softmax_scale,
                      int window_size_left,
                      int window_size_right,
                      int attention_chunk,
                      const float softcap=0.f,
                      bool deterministic=false,
                      int const sm_margin=0) {

    set_params_fprop(params,
                     b, seqlen_q, seqlen_k, seqlen_q_rounded, seqlen_k_rounded, h, h_k, d, d_rounded,
                     q, k, v, out,
                     cu_seqlens_q_d,
                     cu_seqlens_k_d,
                     seqused_q,
                     seqused_k,
                     softmax_lse_d,
                     p_dropout,
                     softmax_scale,
                     window_size_left,
                     window_size_right,
                     attention_chunk,
                     softcap,
                     sm_margin);

    // Set the pointers and strides.
    params.do_ptr = dout.data_ptr();
    params.do_row_stride = dout.stride(-3);
    params.do_head_stride = dout.stride(-2);
    params.dq_ptr = dq.data_ptr();
    params.dk_ptr = dk.data_ptr();
    params.dv_ptr = dv.data_ptr();
    params.dq_row_stride = dq.stride(-3);
    params.dk_row_stride = dk.stride(-3);
    params.dv_row_stride = dv.stride(-3);
    params.dq_head_stride = dq.stride(-2);
    params.dk_head_stride = dk.stride(-2);
    params.dv_head_stride = dv.stride(-2);

    if (cu_seqlens_q_d == nullptr) {
        params.do_batch_stride = dout.stride(0);
        params.dq_batch_stride = dq.stride(0);
    }
    if (cu_seqlens_k_d == nullptr) {
        params.dk_batch_stride = dk.stride(0);
        params.dv_batch_stride = dv.stride(0);
    }

    params.dq_accum_ptr = dq_accum_d;
    params.dk_accum_ptr = dk_accum_d;
    params.dv_accum_ptr = dv_accum_d;

    // Softmax sum
    params.dsoftmax_sum = dsoftmax_sum_d;

    params.deterministic = deterministic;
}

template <int Arch, int Split, bool PagedKVNonTMA, bool PackGQA, bool Has_softcap>
void run_mha_fwd_constexpr(Flash_fwd_params &params, hggcStream_t stream) {
    if (!params.is_e4m3) {
        if (params.is_bf16) {
            #ifndef FLASHATTENTION_DISABLE_HDIM64
            if (params.d <= 64) {
                if (params.dv > 256) {
                    return run_mha_fwd_<Arch, cutlass::bfloat16_t, 64, 512, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                } else if (params.dv > 64) {
                    return run_mha_fwd_<Arch, cutlass::bfloat16_t, 64, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                }
                return run_mha_fwd_<Arch, cutlass::bfloat16_t, 64, 64, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
            }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM96
            if (params.d <= 96) { return run_mha_fwd_<Arch, cutlass::bfloat16_t, 96, 96, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM128
            if (params.d <= 128) { return run_mha_fwd_<Arch, cutlass::bfloat16_t, 128, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM192
            if (params.d <= 192) {
                if (params.dv <= 128) {
                    return run_mha_fwd_<Arch, cutlass::bfloat16_t, 192, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                }
                return run_mha_fwd_<Arch, cutlass::bfloat16_t, 192, 192, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
            }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM256
            if (params.d <= 256) { return run_mha_fwd_<Arch, cutlass::bfloat16_t, 256, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
            #endif
        } else {
            #ifndef FLASHATTENTION_DISABLE_FP16
            #ifndef FLASHATTENTION_DISABLE_HDIM64
            if (params.d <= 64) {
                if (params.dv > 256) {
                    return run_mha_fwd_<Arch, cutlass::half_t, 64, 512, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                } else if (params.dv > 64) {
                    return run_mha_fwd_<Arch, cutlass::half_t, 64, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                }
                return run_mha_fwd_<Arch, cutlass::half_t, 64, 64, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
            }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM96
            if (params.d <= 96) { return run_mha_fwd_<Arch, cutlass::half_t, 96, 96, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM128
            if (params.d <= 128) { return run_mha_fwd_<Arch, cutlass::half_t, 128, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM192
            if (params.d <= 192) {
                if (params.dv <= 128) {
                    return run_mha_fwd_<Arch, cutlass::half_t, 192, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                }
                return run_mha_fwd_<Arch, cutlass::half_t, 192, 192, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
            }
            #endif
            #ifndef FLASHATTENTION_DISABLE_HDIM256
            if (params.d <= 256) { return run_mha_fwd_<Arch, cutlass::half_t, 256, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
            #endif
            #else
            TORCH_CHECK(false, "This flash attention build does not support FP16.");
            #endif
        }
    } else {
        #ifndef FLASHATTENTION_DISABLE_FP8
        #ifndef FLASHATTENTION_DISABLE_HDIM64
        #if USE_PPU
        if (params.d <= 64) { return run_mha_fwd_<89, cutlass::float_e4m3_t, 64, 64, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #else
        if (params.d <= 64) { return run_mha_fwd_<90, cutlass::float_e4m3_t, 64, 64, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #endif
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM96
        #if USE_PPU
        if (params.d <= 96) {
            TORCH_CHECK(false, "Head dim 96 does not support FP8 now.");
            // return run_mha_fwd_<89, cutlass::float_e4m3_t, 96, 96, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
        }
        #else
        if (params.d <= 96) { return run_mha_fwd_<90, cutlass::float_e4m3_t, 96, 96, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #endif
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM128
        #if USE_PPU
        if (params.d <= 128) { return run_mha_fwd_<89, cutlass::float_e4m3_t, 128, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #else
        if (params.d <= 128) { return run_mha_fwd_<90, cutlass::float_e4m3_t, 128, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #endif
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM192
        #if USE_PPU
        if (params.d <= 192) {
            if (params.dv <= 128) {
                return run_mha_fwd_<89, cutlass::float_e4m3_t, 192, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
            }
            return run_mha_fwd_<89, cutlass::float_e4m3_t, 192, 192, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
        }
        #else
        if (params.d <= 192) {
            if constexpr (Arch == 90) {
                if (params.dv <= 128) {
                    return run_mha_fwd_<90, cutlass::float_e4m3_t, 192, 128, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
                }
            }
            return run_mha_fwd_<90, cutlass::float_e4m3_t, 192, 192, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream);
        }
        #endif
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM256
        #if USE_PPU
        if (params.d <= 256) { return run_mha_fwd_<89, cutlass::float_e4m3_t, 256, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #else
        if (params.d <= 256) { return run_mha_fwd_<90, cutlass::float_e4m3_t, 256, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA>(params, stream); }
        #endif
        #endif
        #else
        TORCH_CHECK(false, "This flash attention build does not support FP8.");
        #endif
    }
}

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
// QSA uses the shared native API and dispatch, including the dedicated FP8 TU.
template <int Arch, int Split, bool PagedKVNonTMA, bool PackGQA, bool Has_softcap>
void run_mha_fwd_qsa(Flash_fwd_params &params, hggcStream_t stream) {
#ifndef FLASHATTENTION_DISABLE_HDIM256
    TORCH_CHECK(params.d == 256 && params.dv == 256, "QSA only supports head dim 256");
    TORCH_CHECK(PackGQA || params.seqlen_q <= 1, "Multi-query QSA requires a packed GQA kernel");
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    if constexpr (PagedKVNonTMA && PackGQA && !Has_softcap) {
        if (run_qsa(params, stream)) { return; }
    }
#endif
    TORCH_CHECK(!params.is_e4m3, "Unsupported FP8 QSA configuration");
    if (params.is_bf16) {
        return run_mha_fwd_<Arch, cutlass::bfloat16_t, 256, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA, true>(params, stream);
    } else {
#ifndef FLASHATTENTION_DISABLE_FP16
        return run_mha_fwd_<Arch, cutlass::half_t, 256, 256, Split, PagedKVNonTMA, Has_softcap, PackGQA, true>(params, stream);
#endif
    }
#endif
    TORCH_CHECK(false, "QSA kernel for this dtype / head dim is not compiled in");
}
#endif

void run_mha_fwd(Flash_fwd_params &params, hggcStream_t stream) {
    // HEADDIM_SWITCH(params.d, [&] {
    //     run_mha_fwd_<cutlass::half_t, kHeadSize>(params, stream);
    // });
    TORCH_CHECK(params.num_splits >= 1);
    ARCH_SWITCH(params.arch, Arch, [&] {
        SPLIT_SWITCH(params.num_splits > 1, Split, [&] {
#ifdef USE_PPU
            PAGEDKV_SWITCH(params.page_table, PagedKVNonTMA, [&] {   // PagedKVNonTMA means PagedKV for PPU
#else
            PAGEDKV_SWITCH(params.page_table && !params.pagedkv_tma, PagedKVNonTMA, [&] {
#endif
                PACKGQA_SWITCH(params.pack_gqa, PackGQA_, [&] {
#if defined(USE_PPU) && USE_AIU
                    static constexpr bool PackGQA = PackGQA_ || (Arch >= 90 && PagedKVNonTMA) || Split;
#else
                    // Always enable PackGQA for Sm8x or PagedKVNonTMA or Split to reduce compilation
                    static constexpr bool PackGQA = PackGQA_ || Arch < 90 || PagedKVNonTMA || Split;
#endif
                    SOFTCAP_SWITCH(params.softcap > 0.0, Has_softcap, [&] {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                        if constexpr (PagedKVNonTMA) {
                            if (params.is_qsa) {
                                run_mha_fwd_qsa<Arch, Split, PagedKVNonTMA, PackGQA, Has_softcap>(params, stream);
                                return;
                            }
                        }
#endif
                        run_mha_fwd_constexpr<Arch, Split, PagedKVNonTMA, PackGQA, Has_softcap>(params, stream);
                    });
                });
            });
        });
    });
}

void run_mha_fwd_combine(Flash_fwd_params &params, hggcStream_t stream, bool enable_pdl=false,
                         bool dynamic_decode=false) {
    #ifndef FLASHATTENTION_DISABLE_SPLIT
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    if (params.is_qsa && run_qsa_decode_combine(params, stream)) { return; }
#endif
    // Upstream prepare only splits requests whose Q length is at most 16.
    // Decode prepare can split any request, so its merge must cover the full Q bound.
    int combine_q = params.seqlen_q;
#ifdef USE_PPU
    if (!dynamic_decode && params.num_splits_dynamic_ptr) { combine_q = std::min(combine_q, 16); }
#endif
    // If hdim is 96 or 192, it's faster to round them to 128 or 256 respectively
    // so that kBlockM is smaller and we have more parallelism.
    if (params.is_fp32) {
        if (params.dv <= 64) {
            run_mha_fwd_combine_<float, float, 64>(params, stream, enable_pdl, combine_q);
        } else {
            run_mha_fwd_combine_<float, float, 128>(params, stream, enable_pdl, combine_q);
        }
    } else if (params.is_bf16) {
        if (params.dv <= 64) {
            run_mha_fwd_combine_<cutlass::bfloat16_t, float, 64>(params, stream, enable_pdl, combine_q);
        } else {
            run_mha_fwd_combine_<cutlass::bfloat16_t, float, 128>(params, stream, enable_pdl, combine_q);
        }
    } else {
        if (params.dv <= 64) {
            run_mha_fwd_combine_<cutlass::half_t, float, 64>(params, stream, enable_pdl, combine_q);
        } else {
            run_mha_fwd_combine_<cutlass::half_t, float, 128>(params, stream, enable_pdl, combine_q);
        }
    }
    #else
    TORCH_CHECK(false, "This flash attention build does not support combine kernels.");
    #endif
}

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && defined(FLASHATTENTION_DISABLE_SM90) && !defined(FLASHATTENTION_DISABLE_SPLIT) && !defined(FA3_HLLM_BUILD)
static bool run_qsa_sm80_split_tail(Flash_fwd_params const& p, at::Tensor const& lse, hggcStream_t stream) {
    if (p.num_sm != 20 || p.h != 32 || p.h_k != 2 || p.num_splits != 1
        || !p.seqused_k || p.kv_batch_idx || p.cu_seqlens_k
        || !qsa_config_supported(p) || !qsa_sm80_uses_single_tile(p)) {
        return false;
    }

    // N32 admits eight CTAs per CU. Split a small residual wave to expose
    // more parallel work without allocating partials for the full grid.
    int const rows_per_wave = p.num_sm * 8 / p.h_k;
    int const tail_rows = p.b % rows_per_wave;
    int const head_rows = p.b - tail_rows;
    int64_t const cache_tokens = int64_t(p.num_pages) * p.page_size;
    if (head_rows != 5 * rows_per_wave || tail_rows == 0 || tail_rows > rows_per_wave / 4
        || cache_tokens < int64_t(p.b) * 2 || cache_tokens > int64_t(p.b) * 64) {
        return false;
    }

    Flash_fwd_params head = p;
    head.b = head_rows;
    // For this one-query-per-sequence path, the prefix of cu_seqlens_q
    // already describes the rebased tail. Shift row-indexed inputs instead.
    Flash_fwd_params tail = p;
    tail.total_q = tail.b = tail_rows;
    tail.q_ptr = static_cast<at::BFloat16*>(p.q_ptr) + head_rows * p.q_row_stride;
    tail.o_ptr = static_cast<at::BFloat16*>(p.o_ptr) + head_rows * p.o_row_stride;
    tail.page_table += head_rows * p.page_table_batch_stride;
    tail.seqused_k += head_rows;
    tail.num_splits = 4;

    auto partial_o = at::empty({tail.num_splits, p.h, tail_rows, p.dv}, lse.options());
    auto partial_lse = at::empty({tail.num_splits, p.h, tail_rows}, lse.options());
    auto tail_lse = at::empty({p.h, tail_rows}, lse.options());
    tail.oaccum_ptr = partial_o.data_ptr();
    tail.oaccum_split_stride = partial_o.stride(0);
    tail.oaccum_head_stride = partial_o.stride(1);
    tail.oaccum_row_stride = partial_o.stride(2);
    tail.softmax_lseaccum_ptr = partial_lse.data_ptr();
    tail.lseaccum_split_stride = partial_lse.stride(0);
    tail.lseaccum_head_stride = partial_lse.stride(1);
    tail.softmax_lse_ptr = tail_lse.data_ptr();

    if (!run_qsa_sm80_n32_head(head, stream)) { return false; }
    run_mha_fwd(tail, stream);
    run_mha_fwd_combine(tail, stream);
    lse.narrow(-1, head_rows, tail_rows).copy_(tail_lse);
    return true;
}
#endif

inline bool get_pagedkv_tma(Flash_fwd_params const& params) {
    if (params.arch < 90 || !params.page_table || params.leftpad_k || params.knew_ptr) { return false; }
    // This needs to match the kernel configs
    auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, false /*v_colmajor*/, false /*paged_kv_non_TMA*/, params.softcap > 0.f);
    int const kBlockM = std::get<0>(kBlockMN_kernel_args_sm90);
    int const kBlockN = std::get<1>(kBlockMN_kernel_args_sm90);
    // Heuristic: when seqlen_q <= kBlockM, we're not compute bound, and somehow using TMA is slower,
    // at least for MLA.
    return params.page_size % kBlockN == 0 && params.seqlen_q * (params.h / params.h_k) > kBlockM;
}

inline bool get_pack_gqa(Flash_fwd_params const& params) {
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_DISABLE_SM90)
    if (should_use_hd128_team(params) || should_use_hd128_paged_team(params)) { return false; }
#endif
#if defined(USE_PPU) && USE_AIU
    if ((params.is_local && params.h > params.h_k) || params.num_splits > 1) { return true; }
#else
    // Always enable PackGQA for Sm8x or PagedKVNonTMA or Split to reduce compilation and binary size.
    // Has little effect on speed.
    if (params.arch < 90 || (params.page_table && !params.pagedkv_tma) || params.num_splits > 1) { return true; }
#endif
    #ifdef FLASHATTENTION_DISABLE_PACKGQA
    return false;
    #else
    // params.page_table must already be set
    if (params.h == params.h_k) { return false; }
#ifdef USE_PPU
    bool varlen = params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k || params.leftpad_k;
    auto kBlockMN_kernel_args_sm8x_wo_PackGQA = tile_size_fwd_ppu(params.arch, params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/,
        params.page_table, varlen, false /*split*/, params.softcap > 0.f, params.knew_ptr, false /*pack_gqa*/,
        ((params.is_varlen_q && ((params.d_rounded <= 128 && 1.0 * params.total_q / params.b > 64) || (params.arch == 89 && params.d_rounded == 192 && params.h == params.h_k && params.seqlen_q == params.seqlen_k && params.is_causal && 1.0 * params.total_q / params.b > 704))) ||
         (!params.is_varlen_q && params.b * params.h * ((params.seqlen_q + 127) / 128) / params.num_sm >= 8 && ((params.d_rounded <= 128 && params.seqlen_q > (params.is_causal ? 704 : 64)) || (params.arch == 89 && params.d_rounded == 192 && params.h == params.h_k && params.seqlen_q == params.seqlen_k && params.is_causal && params.seqlen_q > 704)))) /*kBlockM128*/,
        params.use_kblockm_16, params.use_kblockn_16, false /*PagedKVAiu*/, params.is_qsa);
    // Match the unpacked tile selected by the forward launch.
    int const kBlockM_wo_PackGQA =
        std::get<2>(kBlockMN_kernel_args_sm8x_wo_PackGQA) == 2 && should_use_hd64_wide_q(params)
        ? 128 : std::get<0>(kBlockMN_kernel_args_sm8x_wo_PackGQA);
    auto kBlockMN_kernel_args_sm8x_w_PackGQA = tile_size_fwd_ppu(params.arch, params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/,
        params.page_table, varlen, false /*split*/, params.softcap > 0.f, params.knew_ptr, true /*pack_gqa*/,
        ((params.is_varlen_q && ((params.d_rounded <= 128 && 1.0 * params.total_q / params.b > 64) || (params.arch == 89 && params.d_rounded == 192 && params.h == params.h_k && params.seqlen_q == params.seqlen_k && params.is_causal && 1.0 * params.total_q / params.b > 704))) ||
         (!params.is_varlen_q && params.b * params.h_k * ((params.seqlen_q * params.h / params.h_k + 127) / 128) / params.num_sm >= 8 && ((params.d_rounded <= 128 && params.seqlen_q > (params.is_causal ? 704 : 64)) || (params.arch == 89 && params.d_rounded == 192 && params.h == params.h_k && params.seqlen_q == params.seqlen_k && params.is_causal && params.seqlen_q > 704)))) /*kBlockM128*/,
        params.use_kblockm_16, params.use_kblockn_16, false /*PagedKVAiu*/, params.is_qsa);
    int const kBlockM_w_PackGQA = std::get<0>(kBlockMN_kernel_args_sm8x_w_PackGQA);
    return should_pack_gqa((params.cu_seqlens_q || params.seqused_q) && (params.b > 2 || params.total_q / params.b < 0.95 * params.seqlen_q), params.seqlen_q, params.h, params.h_k, kBlockM_wo_PackGQA, kBlockM_w_PackGQA, params.num_sm * 4);   // 4 is the common occupancy in prefill instance
#else
    // This needs to match the kernel configs
    auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, false /*v_colmajor*/, params.page_table && !params.pagedkv_tma, params.softcap > 0.f);
    int const kBlockM = std::get<0>(kBlockMN_kernel_args_sm90);
    return should_pack_gqa(params.cu_seqlens_q || params.seqused_q, params.seqlen_q, params.h / params.h_k, kBlockM);
#endif
    #endif
}

#ifdef USE_PPU
inline int get_qsa_num_splits(Flash_fwd_params const& params, int num_n_blocks, int occ) {
    if (qsa_fp8_uses_tuned_layout(params)) {
        int const blocks = params.total_q * params.h_k * (params.h_k == 2 ? 2 : 1);
        int const tiles = (params.seqlen_k + 31) / 32;
        bool const short_selector = params.seqlen_k >= 2048 && params.seqlen_k <= 2051;
        if (short_selector && params.h_k == 2 && params.total_q == 1) { return 64; }
        if (short_selector && params.h_k == 1) {
            // Small batches benefit from finer KV partitions and fixed-count merges.
            if (params.total_q <= 2) { return 128; }
            if (params.total_q <= 8) { return 64; }
            // The one-warp H6 kernel fits 16 CTAs per CU. Split an underfilled
            // second wave, leaving one CU of slack for irregular query lengths.
            int const wave = 16 * params.num_sm;
            if (params.total_q >= wave + 16 && 2 * params.total_q <= 3 * wave) {
                return 4 * params.total_q <= 5 * wave ? 4 : 2;
            }
        }
        return std::max(1,std::min({32, std::max(1,tiles/2), (13*params.num_sm + blocks/2)/blocks}));
    }
    if (qsa_fp8_config_supported(params)) {
        int64_t const blocks = std::max<int64_t>(1, int64_t(params.total_q) * params.h_k);
        int const tiles = (params.seqlen_k + 31) / 32;
        int const slots = params.num_sm * (params.h / params.h_k <= 16 ? 8 : 4);
        return int(std::max<int64_t>(1, std::min<int64_t>({128, std::max(1, tiles / 2),
                                                        (slots + blocks / 2) / blocks})));
    }
    if (qsa_small_decode_2048(params)) {
        if (params.arch == 80 && params.h_k * params.total_q <= 64
            && (params.h == 3 * params.h_k || params.h == 6 * params.h_k
                || params.h == 12 * params.h_k)
            && (params.k_row_stride == 256 || params.k_row_stride == 512)
            && params.k_row_stride == params.v_row_stride) {
            int const work = params.h_k * params.total_q;
            bool const group12 = params.h == 12 * params.h_k;
            if (work <= 16) {
                if (params.h_k == 1) {
                    if (!group12) {
                        if (params.b == 1) { return 128; }
                        if (params.b <= 3) { return 64; }
                    } else {
                        if (params.b <= 2) { return 64; }
                        if (params.b <= 6) { return 32; }
                    }
                } else if (params.b <= 2) { return params.b == 1 ? 64 : 32; }
            }
            // Match the split budget to the small-query tile; round to whole N tiles.
            int const budget = work <= 16 ? (group12 ? 160 : 240) : 320;
            int const splits = std::max(1, std::min(work <= 16 && !group12 ? 40 : 128, budget / work));
            int const blocks_per_split = (num_n_blocks + splits - 1) / splits;
            return (num_n_blocks + blocks_per_split - 1) / blocks_per_split;
        }
        // Four-warp group12 decode uses a head-parallel split merge.
        if (params.h == 12 * params.h_k
            && ((params.b <= 4 && params.h_k == 1 && params.k_row_stride == 256)
                || (params.b <= 2 && params.h_k == 2 && params.k_row_stride == 512))
            && params.k_row_stride == params.v_row_stride) {
            return params.b * params.h_k == 4 ? 32 : 64;
        }
        // TP8/TP4 Q1 with one KV head have too few one-warp CTAs.
        if (params.b <= (params.h == 3 ? 7 : 5)
            && params.h_k == 1 && (params.h == 3 || params.h == 6)
            && params.k_row_stride == 256 && params.v_row_stride == 256) {
            if (params.h == 3 && params.b >= 4) { return params.b == 7 ? 16 : 32; }
            return params.b == 1 ? 128 : 64;
        }
    }
    int const qsa_mblocks = std::max(1, params.h_k * params.total_q);
    int const slots = std::max(1, params.num_sm * occ);
    // Fill complete waves for long GQA8 gathers.
    bool const long_gqa8 = params.arch == 89 && params.is_bf16
        && params.d == 256 && params.dv == 256 && params.h == 8 * params.h_k
        && params.k_row_stride == 512 && params.v_row_stride == 512
        && (params.seqlen_k >= 8192 || (params.seqlen_q == 1 && params.seqlen_k >= 2048
            && int64_t(params.num_pages) * params.page_size * params.k_row_stride * 2
               >= int64_t(params.b) * 128 * 1024 * 1024));
    int const target_mblocks = long_gqa8 ? slots : (params.h / params.h_k <= 16 ? 64 : 256);
    if (params.seqlen_q <= 16 && qsa_mblocks < target_mblocks) {
        int const splits = long_gqa8 ? std::min(128, target_mblocks / qsa_mblocks)
                                   : (target_mblocks + qsa_mblocks / 2) / qsa_mblocks;
        // A short Q1 gather can use two N tiles per split when that
        // fills more SMs and the merge still fits a single warp per row.
        int const limit = std::max(1, num_n_blocks / 4);
        bool const short_rows = params.arch == 89 && params.is_bf16 && params.seqlen_q == 1
            && params.total_q == params.b && !params.seqused_q && int64_t(params.total_q) * params.h >= params.num_sm
            && limit > 1 && limit * int64_t(qsa_mblocks) < params.num_sm && num_n_blocks / 2 <= 4;
        return std::min(splits, short_rows ? num_n_blocks / 2 : limit);
    }
    if (params.seqlen_q > 16 && slots / qsa_mblocks > 1) { return std::min(128, slots / qsa_mblocks); }
    return 1;
}
#endif

inline int get_num_splits(Flash_fwd_params const& params, bool is_bf16_hd256_dynamic_decode = false) {
    #ifdef FLASHATTENTION_DISABLE_SPLIT
    return 1;
    #else
#ifdef USE_PPU
    if (!params.is_qsa && !params.use_kblockm_16) {
        int const block_m = std::max(params.seqlen_q * params.h / params.h_k, 64) / 64;
        float const waves = 1.0 * params.b * params.h_k * block_m / params.num_sm;
        if (params.seqlen_q > 16 || (waves > 1 && params.seqlen_k < 3660 * waves)) { return 1; }
    }
#endif
    // Always enable PackGQA for Split
    // params.page_table must already be set
    // This needs to match the kernel configs
    bool varlen = params.cu_seqlens_q || params.cu_seqlens_k || params.seqused_q || params.seqused_k || params.leftpad_k;
    auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, false /*v_colmajor*/, params.page_table && !params.pagedkv_tma, params.softcap > 0.f);
    // Strictly speaking we need to pass in (varlen && params.num_splits > 1) but num_splits
    // has not been set here. It's OK though because we might just underestimate kBlockN a bit
#ifdef USE_PPU
    auto kBlockMN_kernel_args_sm8x = tile_size_fwd_ppu(params.arch, params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/,
        params.page_table, varlen, true /*split*/, params.softcap > 0.f, params.knew_ptr, true /*pack_gqa*/, false /*kBlockM128*/, params.use_kblockm_16, params.use_kblockn_16, false /*PagedKVAiu*/, params.is_qsa);
#else
    auto kBlockMN_kernel_args_sm8x = tile_size_fwd_sm8x(params.arch == 86 || params.arch == 89, params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, params.page_table, varlen, params.softcap > 0.f, params.knew_ptr);
#endif
    int const kBlockM = params.arch >= 90 ? std::get<0>(kBlockMN_kernel_args_sm90) : std::get<0>(kBlockMN_kernel_args_sm8x);
    int const kBlockN = params.arch >= 90 ? std::get<1>(kBlockMN_kernel_args_sm90) : std::get<1>(kBlockMN_kernel_args_sm8x);
    // If is_local, we're not going to load all of seqlen_k
    int const seqlen_k_loaded = !params.is_local
        ? params.seqlen_k
        : std::max(0, std::min(params.seqlen_k, params.window_size_right + params.window_size_left + 1 + kBlockM));
    int const num_n_blocks = (seqlen_k_loaded + kBlockN - 1) / kBlockN;
#ifdef USE_PPU
    // We only use Split in kBlockM == 16 scenario, hence we can get exact occ for corresponding tiling.
    int const occ = params.use_kblockn_16 ? (params.d_rounded <= 64 && params.dv_rounded > 256 ? 14 : 16) :
        (params.d_rounded <= 64 ? (params.dv_rounded <= 64 ? 8 : (params.dv_rounded <= 256 ? 6 : 14)) : (params.d_rounded <= 96 ? 10 : (params.d_rounded <= 128 ? 8 : (params.d_rounded <= 192 ? 5 : 16))));
    // QSA schedules one m_block per query token; the dense M-axis heuristic under-counts it.
    if (params.is_qsa) { return get_qsa_num_splits(params, num_n_blocks, occ); }
#endif
    int const seqlen_q_packgqa = params.seqlen_q * (params.h / params.h_k);
    int const num_m_blocks = (seqlen_q_packgqa + kBlockM - 1) / kBlockM;
    int const size_one_kv_head = params.seqlen_k * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2);
#ifdef USE_PPU
    int total_mblocks = params.b * params.h_k * ((params.total_q / params.b * (params.h / params.h_k) + kBlockM - 1) / kBlockM);
    // We do not split for prefill when using dynamic splits, to get rid of too much costs of dynamic split combine kernel.
    // So we use the upperbound 16 for params.seqlen_q.
    int min_mblocks = (params.num_splits_dynamic_ptr ? 1 : params.b) * params.h_k *
        (((params.num_splits_dynamic_ptr ? std::min(params.seqlen_q, 16) : params.seqlen_q) * (params.h / params.h_k) + kBlockM - 1) / kBlockM);
#ifndef FA3_HLLM_BUILD
    if (use_ppu_decode_split_heuristic(
            params.arch, params.seqlen_q, seqlen_k_loaded, total_mblocks,
            params.d_rounded, params.dv_rounded, params.page_table != nullptr, params.page_size,
            params.is_qsa, params.is_local, is_bf16_hd256_dynamic_decode)) {
        int const eff_occ = ppu_effective_decode_occ(occ, params.d_rounded, params.is_e4m3);
        int const decode_splits = num_splits_heuristic_ppu_decode(
            total_mblocks, params.num_sm, eff_occ, num_n_blocks, 128);
        if (!params.num_splits_dynamic_ptr) {
            return decode_splits;
        }
        if (decode_splits <= 1) {
            return 1;
        }
        int const decode_upper = num_splits_heuristic_ppu_decode(
            min_mblocks, params.num_sm, eff_occ, num_n_blocks, 128);
        return flash::bound_decode_scratch_splits(
            std::max(decode_splits, decode_upper), params.total_q, params.h, params.dv);
    }
    int num_splits_average = num_splits_heuristic(total_mblocks, params.num_sm, occ, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
    int num_splits_uppper_bound = num_splits_heuristic(min_mblocks, params.num_sm, occ, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
    return params.num_splits_dynamic_ptr ? (num_splits_average > 1 ? num_splits_uppper_bound : 1) : num_splits_average;
#else
    int cur_num_splits = num_splits_heuristic(total_mblocks, params.num_sm, occ, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
    cur_num_splits = hllm_fa3::adjust_num_splits(cur_num_splits, params);
    return cur_num_splits;
#endif // FA3_HLLM_BUILD
#else
    // Always enable PackGQA for Split
    // If varlen, we use dynamic split, so this heuristic just needs to get an upper bound on num_splits.
    // We assume the case where there's 1 long sequence and the rest are short, i.e. pretending
    // that batch = 1.
    int total_mblocks = (params.num_splits_dynamic_ptr ? 1 : params.b) * params.h_k * num_m_blocks;
    return num_splits_heuristic(total_mblocks, params.num_sm, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
#endif
    #endif
}

inline int get_max_headdim() {
    #ifndef FLASHATTENTION_DISABLE_HDIM256
    return 256;
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM192
    return 192;
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM128
    return 128;
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM96
    return 96;
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM64
    return 64;
    #endif
    return 0;
}

inline int round_up_headdim(int head_size) {
    #ifndef FLASHATTENTION_DISABLE_HDIM64
    if (head_size <= 64) { return 64; }
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM96
    if (head_size <= 96) { return 96; }
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM128
    if (head_size <= 128) { return 128; }
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM192
    if (head_size <= 192) { return 192; }
    #endif
    #ifndef FLASHATTENTION_DISABLE_HDIM256
    if (head_size <= 256) { return 256; }
    #endif
    return 256;
}

inline int round_up_headdimv(int head_size) {
    if (head_size <= 64) { return 64; }
    if (head_size <= 96) { return 96; }
    if (head_size <= 128) { return 128; }
    if (head_size <= 192) { return 192; }
    if (head_size <= 256) { return 256; }
    return 512;
}

// Only applicable to the case where seqused_k (i.e. cache_seqlens) is available
at::Tensor
mha_fwd_get_scheduler_metadata(
        int64_t batch_size,
        int64_t max_seqlen_q,
        int64_t max_seqlen_k,
        int64_t num_heads,
        int64_t num_heads_k,
        int64_t headdim,
        int64_t headdim_v,
        at::ScalarType qkv_dtype,
        at::Tensor seqused_k, // b
        std::optional<at::Tensor> cu_seqlens_q_,  // b+1
        std::optional<at::Tensor> cu_seqlens_k_,  // b+1
        std::optional<at::Tensor> cu_seqlens_k_new_,  // b+1
        std::optional<at::Tensor> seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
        std::optional<at::Tensor> leftpad_k_, // b
        std::optional<int64_t> page_size,
        int64_t max_seqlen_k_new,  // 0 means we're not appending new KV
        bool is_causal,
        int64_t window_size_left,
        int64_t window_size_right,
        int64_t attention_chunk,
        bool has_softcap,
        int64_t num_splits,
        std::optional<bool> pack_gqa_,
        int64_t sm_margin
        ) {

#ifdef USE_PPU
    return {};
#endif
    TORCH_CHECK(qkv_dtype == at::ScalarType::Half || qkv_dtype == at::ScalarType::BFloat16 || qkv_dtype == at::ScalarType::Float8_e4m3fn,
                "FlashAttention only supports fp16, bf16, and fp8_e4m3 data type");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");

    // Reset the parameters
    Flash_fwd_params params{};
    params.is_bf16 = qkv_dtype == at::ScalarType::BFloat16;
    params.is_e4m3 = qkv_dtype == at::ScalarType::Float8_e4m3fn;
    params.b = batch_size;
    params.seqlen_q = max_seqlen_q;
    params.seqlen_k = max_seqlen_k;
    params.h = num_heads;
    params.h_k = num_heads_k;
    params.d = headdim;
    params.dv = headdim_v;
    params.d_rounded = round_up_headdim(headdim);
    params.dv_rounded = headdim_v == headdim ? params.d_rounded : round_up_headdimv(headdim_v);
    params.seqlen_knew = max_seqlen_k_new;

    bool const is_varlen_q = cu_seqlens_q_.has_value();
    params.cu_seqlens_q = is_varlen_q ? cu_seqlens_q_.value().data_ptr<int>() : nullptr;
    bool const is_varlen_k = cu_seqlens_k_.has_value();
    params.cu_seqlens_k = is_varlen_k ? cu_seqlens_k_.value().data_ptr<int>() : nullptr;
    params.cu_seqlens_knew = cu_seqlens_k_new_.has_value() ? cu_seqlens_k_new_.value().data_ptr<int>() : nullptr;
    params.seqused_q = seqused_q_.has_value() ? seqused_q_.value().data_ptr<int>() : nullptr;
    params.seqused_k = seqused_k.data_ptr<int>();
    params.leftpad_k = leftpad_k_.has_value() ? leftpad_k_.value().data_ptr<int>() : nullptr;
    params.knew_ptr = params.seqlen_knew > 0 ? reinterpret_cast<int*>(1) : nullptr;
    if (window_size_left >= max_seqlen_k - 1) { window_size_left = -1; }
    if (window_size_right >= max_seqlen_q - 1) { window_size_right = -1; }
    // causal=true is the same as causal=false in this case
    if (max_seqlen_q == 1 && window_size_left == -1 && window_size_right == -1 && attention_chunk == 0) {
        // Special case of hdim 128 where we want causal to have kBlockN=128, better for pagedKV and TMA
        if ((headdim <= 64 || headdim > 128) || !page_size.has_value()) {
            is_causal = false;
        }
    }
    if (is_causal) { window_size_right = 0; }

    params.is_causal = window_size_left < 0 && window_size_right == 0 && attention_chunk == 0;
    params.is_local = (window_size_left >= 0 || window_size_right >= 0 || attention_chunk >= 1) && !params.is_causal;
    if (window_size_left < 0) { window_size_left = max_seqlen_k - 1; }
    if (window_size_right < 0) { window_size_right = max_seqlen_q - 1; }
    if (attention_chunk > 0) {
        window_size_left = std::min(window_size_left, attention_chunk - 1);
        window_size_right = std::min(window_size_right, attention_chunk - 1);
    }
    params.window_size_left = window_size_left;
    params.window_size_right = window_size_right;
    params.attention_chunk = attention_chunk;
    params.arch = at::cuda::getCurrentDeviceProperties()->major * 10 + at::cuda::getCurrentDeviceProperties()->minor;
    params.num_sm = at::cuda::getCurrentDeviceProperties()->multiProcessorCount - sm_margin;
    params.softcap = has_softcap ? 1.0f : 0.0f;

    params.page_size = page_size.has_value() ? page_size.value() : 1;
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    params.page_table = !page_size.has_value() ? nullptr : reinterpret_cast<int*>(1);
#else
    params.page_table = !page_size.has_value() ? nullptr : reinterpret_cast<int64_t*>(1);
#endif

    bool const use_dynamic_split = params.b <= 992;
    params.num_splits_dynamic_ptr = !use_dynamic_split ? nullptr : reinterpret_cast<int*>(1);

    params.pagedkv_tma = get_pagedkv_tma(params);
    params.num_splits = num_splits <= 0 ? get_num_splits(params) : num_splits;
    // Always enable PackGQA for Split, and get_pack_gqa requires params.num_splits to decide
    params.pack_gqa = pack_gqa_.has_value() ? pack_gqa_.value() : get_pack_gqa(params);

    bool is_varlen = true;

    // Otherwise the kernel will be launched from device 0
    // Cast to char to avoid compiler warning about narrowing
    at::cuda::CUDAGuard device_guard{(char)seqused_k.get_device()};

    auto opts = seqused_k.options();
    // This needs to be set after get_num_splits
    at::Tensor tile_count_semaphore;  // Contains the semaphore and optionally num_splits_dynamic
    bool const scheduler_needs_semaphore = params.arch >= 90 || params.num_splits > 1;
    if (scheduler_needs_semaphore || use_dynamic_split) {
        tile_count_semaphore = torch::empty({int(scheduler_needs_semaphore) + int(use_dynamic_split) * params.b}, opts.dtype(torch::kInt32));
        if (scheduler_needs_semaphore) {
            if (!use_dynamic_split) { tile_count_semaphore.zero_(); }  // If varlen we'll manually do the zero-ing
            params.tile_count_semaphore = tile_count_semaphore.data_ptr<int>();
        } else {
            params.tile_count_semaphore = nullptr;
        }
        params.num_splits_dynamic_ptr = use_dynamic_split ? tile_count_semaphore.data_ptr<int>() + 1 : nullptr;
    }

    if (params.num_splits_dynamic_ptr) {
        auto kBlockMN_kernel_args_sm90 = tile_size_fwd_sm90(params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, false /*v_colmajor*/, params.page_table && !params.pagedkv_tma, params.softcap > 0.f);
        auto kBlockMN_kernel_args_sm8x = tile_size_fwd_sm8x(params.arch == 86 || params.arch == 89, params.d_rounded, params.dv_rounded, params.is_causal, params.is_local, params.is_e4m3 ? 1 : 2 /*element_size*/, params.page_table, is_varlen && params.num_splits > 1, params.softcap > 0.f, params.knew_ptr);
        int const kBlockM = params.arch >= 90 ? std::get<0>(kBlockMN_kernel_args_sm90) : std::get<0>(kBlockMN_kernel_args_sm8x);
        int const kBlockN = params.arch >= 90 ? std::get<1>(kBlockMN_kernel_args_sm90) : std::get<1>(kBlockMN_kernel_args_sm8x);
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        prepare_varlen_num_blocks(params, stream, params.pack_gqa, kBlockM, kBlockN, false /*enable_pdl*/);
        CHECK_CUDA_KERNEL_LAUNCH();
    }
    return tile_count_semaphore;
}

// b: batch_size
// b_k: batch_size_k
// s_q: seqlen_q
// s_k: seqlen_k
// s_k_new: seqlen_k_new
// h: num_heads
// h_k: num_heads_k
// d: head_size
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
mha_fwd(at::Tensor q,   // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
        at::Tensor k,  // (b_k, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k or (num_pages, page_size, h_k, d) if there is page_table.
        at::Tensor v,  // (b_k, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k or (num_pages, page_size, h_k, dv) if there is page_table.
        std::optional<at::Tensor> k_new_,  // (b, s_k_new, h_k, d) or (total_k_new, h_k, d) if there is cu_seqlens_k_new
        std::optional<at::Tensor> v_new_,  // (b, s_k_new, h_k, dv) or (total_k_new, h_k, dv) if there is cu_seqlens_k_new
        std::optional<at::Tensor> q_v_,  // (b, s_q, h, dv) or (total_q_new, h, dv) if there is cu_seqlens_q
        std::optional<at::Tensor> out_,  // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
        std::optional<at::Tensor> cu_seqlens_q_,  // b+1
        std::optional<at::Tensor> cu_seqlens_k_,  // b+1
        std::optional<at::Tensor> cu_seqlens_k_new_,  // b+1
        std::optional<at::Tensor> seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
        std::optional<at::Tensor> seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
        std::optional<int64_t> max_seqlen_q_,
        // TODO: check if we need max_seqlen_k
        std::optional<int64_t> max_seqlen_k_,
        std::optional<at::Tensor> page_table_, // (b_k, max_num_pages_per_seq)
                                               // (batch_size x beam_width) x 2 x max_num_pages_per_seq when defined FA3_HLLM_BUILD
        std::optional<at::Tensor> kv_batch_idx_, // b. indices to index into the KV cache
        std::optional<at::Tensor> leftpad_k_, // b
        std::optional<at::Tensor> rotary_cos_, // seqlen_ro x (rotary_dim / 2)
        std::optional<at::Tensor> rotary_sin_, // seqlen_ro x (rotary_dim / 2)
        std::optional<at::Tensor> seqlens_rotary_, // b
        std::optional<at::Tensor> q_descale_,  // (b, h_k), not (b, h)
        std::optional<at::Tensor> k_descale_,  // (b, h_k)
        std::optional<at::Tensor> v_descale_,  // (b, h_k)
        std::optional<double> softmax_scale_,
        bool is_causal,
        int64_t window_size_left,
        int64_t window_size_right,
        int64_t attention_chunk,
        double softcap,
        bool is_rotary_interleaved,   // if true, rotary combines indices 0 & 1, else indices 0 & rotary_dim / 2
        std::optional<at::Tensor> scheduler_metadata_,  // (b + 1)
        int64_t num_splits,
        std::optional<bool> pack_gqa_,
        int64_t sm_margin
#ifdef FA3_HLLM_BUILD
        // for hllm
        , const std::optional<at::Tensor> mrope_position_deltas_ = std::nullopt,  // (b, )
        void *workspace_ptr = nullptr,
        size_t max_workspace_size = std::numeric_limits<size_t>::max(),
        bool is_generation_phase = false
#endif // FA3_HLLM_BUILD
        , std::optional<at::Tensor> s_aux_ = {} // (h)
        , bool qsa_allow_aiu = false
        , bool deterministic = false
        , bool prepare_only = false
        , std::optional<at::Tensor> scheduler_workspace_ = {}
        , bool decode = false
#ifndef FA3_HLLM_BUILD
        , std::optional<at::Tensor> qsa_query_loc_ = {}
#endif
        ) {
    CHECK_DEVICE(q);
    // Select Q's device before reading its properties and launching the kernel.
    at::cuda::CUDAGuard device_guard{q.device()};
    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm8x = dprops->major >= 8;
    bool is_sm89 = (dprops->major == 8) && (dprops->minor == 9);
    bool is_fp8 = q.scalar_type() == at::ScalarType::Float8_e4m3fn;
    TORCH_CHECK(is_sm8x, "FlashAttention only supports Ampere GPUs or newer.");

    auto q_type = q.scalar_type();
    TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16 || q_type == at::ScalarType::Float8_e4m3fn,
                "FlashAttention only supports fp16, bf16, and fp8_e4m3 data type");

    if ((dprops->major < 9) && (!is_sm89)) {
        TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
                    "FlashAttention on Ampere cards only supports fp16 and bf16 data type");
    }
    TORCH_CHECK(k.scalar_type() == q_type, "query and key must have the same dtype");
    TORCH_CHECK(v.scalar_type() == q_type, "query and value must have the same dtype");

    CHECK_DEVICE(k); CHECK_DEVICE(v);

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    if ((!is_sm89) || (q_type != at::ScalarType::Float8_e4m3fn)) {
        TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    }

    at::Tensor page_table;
    const bool paged_KV = page_table_.has_value();
    // A QSA topk table is (total_q, 1, topk); a normal page table is (batch, pages_per_seq). Their
    // 2-D forms are indistinguishable whenever every sequence holds a single query token, so the
    // rank is the only reliable marker. It is squeezed away right here, leaving the rest of the
    // function to see a 2-D table either way.
#if defined(USE_PPU) && !defined(FA3_HLLM_BUILD)
    bool const qsa_page_table = paged_KV && page_table_.value().dim() == 3;
#else
    bool const qsa_page_table = false;
#endif
    if (paged_KV) {
        page_table = page_table_.value();
        CHECK_DEVICE(page_table);
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
        TORCH_CHECK(page_table.dtype() == torch::kInt32, "page_table must have dtype torch.int32");
#else
        TORCH_CHECK(page_table.dtype() == torch::kInt64, "page_table must have dtype torch.int64");
#endif
        TORCH_CHECK(page_table.stride(-1) == 1, "page_table must have contiguous last dimension");
        if (qsa_page_table) {
            TORCH_CHECK(page_table.size(1) == 1, "QSA page_table must have shape (total_q, 1, topk)");
            page_table = page_table.squeeze(1);
        }
    }
    // qsa_allow_aiu certifies the QSA table as 16-token contiguous runs (the AIU bulk-load
    // contract); it is meaningless for a dense per-page table and must not be passed there.
    TORCH_CHECK(!qsa_allow_aiu || qsa_page_table,
                "qsa_allow_aiu is only meaningful for a QSA page_table (total_q, 1, topk)");
    TORCH_CHECK(!deterministic || qsa_page_table,
                "deterministic KV-cache attention requires a QSA page_table");
    bool const deterministic_qsa = qsa_page_table && (deterministic || at::globalContext().deterministicAlgorithms());
    if (deterministic_qsa && num_splits <= 0) { num_splits = 1; }
#ifndef FA3_HLLM_BUILD
    if (qsa_query_loc_) {
        auto const& loc = *qsa_query_loc_;
        TORCH_CHECK(qsa_page_table, "qsa_query_loc requires a QSA page_table");
        TORCH_CHECK(loc.device() == q.device() && loc.scalar_type() == at::kInt
                    && loc.dim() == 1 && loc.is_contiguous() && loc.numel() >= 2
                    && loc.numel() - 1 <= std::numeric_limits<int>::max(),
                    "qsa_query_loc must be contiguous INT32 [num_requests + 1] on the query device");
    }
    bool const qsa_union_window = is_causal && window_size_left == -1 && window_size_right == -1
        && attention_chunk == 0 && softcap == 0.0;
#endif

    at::Tensor cu_seqlens_q;
    bool const is_varlen_q = cu_seqlens_q_.has_value();
    if (is_varlen_q) {
        cu_seqlens_q = cu_seqlens_q_.value();
        CHECK_DEVICE(cu_seqlens_q); CHECK_CONTIGUOUS(cu_seqlens_q);
        TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype torch.int32");
        TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
    }
    at::Tensor cu_seqlens_k;
    bool const is_varlen_k = cu_seqlens_k_.has_value();
    if (is_varlen_k) {
        cu_seqlens_k = cu_seqlens_k_.value();
        CHECK_DEVICE(cu_seqlens_k); CHECK_CONTIGUOUS(cu_seqlens_k);
        TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype torch.int32");
        TORCH_CHECK(max_seqlen_k_.has_value(), "max_seqlen_k must be provided if cu_seqlens_k is provided");
        TORCH_CHECK(!paged_KV, "If cu_seqlens_k is passed in, then page table is not supported");
        TORCH_CHECK(!kv_batch_idx_.has_value(), "If cu_seqlens_k is passed in, then page table is not supported");
    }

    auto const sizes = q.sizes();
    const int batch_size = !is_varlen_q ? sizes[0] : cu_seqlens_q.size(0) - 1;
    int seqlen_q = !is_varlen_q ? sizes[1] : max_seqlen_q_.value();
    int total_q = !is_varlen_q ? batch_size * sizes[1] : sizes[0];
    int num_heads = q.size(-2);
    int const head_size = q.size(-1);
    int const head_size_v = v.size(-1);
#ifndef FA3_HLLM_BUILD
    int const max_num_pages_per_seq = !paged_KV ? 0 : page_table.size(1);
#else
    int const max_num_pages_per_seq = !paged_KV ? 0 : page_table.size(2);
#endif // FA3_HLLM_BUILD
    int const num_pages = !paged_KV ? 0 : k.size(0);
    int const page_size = !paged_KV ? 1 : k.size(1);
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    bool const is_qsa = qsa_page_table;
    if (is_qsa) {
        TORCH_CHECK(head_size == 256, "QSA only supports head dim 256");
        if (is_fp8) {
            TORCH_CHECK(num_heads > 0 && k.size(-2) > 0, "FP8 QSA requires positive query and KV head counts");
            TORCH_CHECK(batch_size > 0 && page_table.size(1) > 0,
                        "FP8 QSA requires a positive batch and topk width");
#ifndef FLASHATTENTION_QSA_FP8
            TORCH_CHECK(false, "QSA FP8 is not compiled in");
#endif
            TORCH_CHECK(is_sm89 && head_size_v == 256 && page_size > 0 && num_pages > 0,
                        "FP8 QSA requires PPU0015, D256 and a nonempty paged cache");
            TORCH_CHECK(k.device() == q.device() && v.device() == q.device(),
                        "FP8 QSA requires quantized Q/K/V on the same device");
            // The vectorized async copies require 16-byte-aligned rows and heads.
            for (const auto& tensor : {q, k, v}) {
                bool aligned = tensor.stride(-1) == 1
                    && reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
                for (int dim = 0; dim < tensor.dim() - 1; ++dim) {
                    aligned &= tensor.stride(dim) % 16 == 0;
                }
                TORCH_CHECK(aligned, "FP8 QSA requires 16-byte-aligned contiguous head dimensions");
            }
            TORCH_CHECK(is_varlen_q && cu_seqlens_q.device() == q.device() && page_table.device() == q.device()
                        && seqused_k_.has_value() && seqused_k_.value().device() == q.device(),
                        "FP8 QSA requires cu_seqlens_q, page_table and cache_seqlens on q.device");
            TORCH_CHECK(is_causal && seqused_k_.has_value() && !qsa_allow_aiu
                        && window_size_left == -1 && window_size_right == -1 && softcap == 0.0 && attention_chunk == 0
                        && !q_v_.has_value() && !rotary_cos_.has_value() && !rotary_sin_.has_value() && !s_aux_.has_value(),
                        "FP8 QSA requires selected causal slots, cache_seqlens and no local/auxiliary features");
            TORCH_CHECK(!pack_gqa_.has_value() || pack_gqa_.value(), "FP8 QSA requires pack_gqa");
            TORCH_CHECK(num_splits >= 0 && num_splits <= 128, "FP8 QSA num_splits must be in [0,128]");
            TORCH_CHECK(q_descale_.has_value() && k_descale_.has_value() && v_descale_.has_value(),
                        "FP8 QSA requires q_descale, k_descale and v_descale");
            for (const auto& descale : {q_descale_.value(), k_descale_.value(), v_descale_.value()}) {
                TORCH_CHECK(descale.device() == q.device() && descale.scalar_type() == at::kFloat,
                            "FP8 QSA descales must be FP32 on q.device");
            }
        }
        TORCH_CHECK(is_varlen_q, "QSA requires cu_seqlens_q");
        TORCH_CHECK(!kv_batch_idx_.has_value(), "QSA does not support kv_batch_idx");
        TORCH_CHECK(!k_new_.has_value(), "QSA does not support appending new KV");
        // The topk list already holds absolute token indices, so a leftpad shift would double-apply.
        TORCH_CHECK(!leftpad_k_.has_value(), "QSA does not support leftpad_k");
        TORCH_CHECK(page_table.size(0) == total_q,
                    "QSA page_table must have one row per query token, i.e. shape (total_q, 1, topk)");
    }
#else
    bool const is_qsa = false;
    TORCH_CHECK(!qsa_page_table,
                "page_table is 3-D, i.e. a QSA topk table, but QSA is not compiled in; rebuild with "
                "FLASH_ATTENTION_ENABLE_QSA=TRUE");
#endif
    int const seqlen_k = !is_varlen_k ? (!paged_KV ? k.size(1) : (is_qsa ? int(page_table.size(1)) : max_num_pages_per_seq * page_size)) : max_seqlen_k_.value();
    int const total_k = !is_varlen_k ? batch_size * k.size(1) : k.size(0);
    int const num_heads_k = k.size(-2);
    int const batch_size_k = !paged_KV ? (!is_varlen_k ? k.size(0) : cu_seqlens_k.size(0) - 1) : (is_qsa ? batch_size : int(page_table.size(0)));
    // Reserve the second LSE plane for the tuned H24:2 V-partition path.
    // Generic H24:2 requests use only the first plane.
    int const qsa_v_parts = is_qsa && is_fp8 && num_heads == 24 && num_heads_k == 2 ? 2 : 1;
    double softmax_scale = 1.0 / sqrt(double(head_size));
    if (softmax_scale_.has_value()) {
        softmax_scale = softmax_scale_.value();
    }
    if (is_qsa && is_fp8) {
        TORCH_CHECK(std::isfinite(softmax_scale) && softmax_scale > 0.0
                    && softmax_scale <= std::numeric_limits<float>::max() / 1.4426950408889634,
                    "FP8 QSA softmax_scale must be positive and its log2 conversion must fit FP32");
    }
    if (!kv_batch_idx_.has_value()) {
        TORCH_CHECK(batch_size == batch_size_k, "batch_size must be equal to batch_size_k");
    }
    int const max_headdim = get_max_headdim();
    TORCH_CHECK(head_size <= max_headdim, "FlashAttention forward only supports head dimension at most " + std::to_string(max_headdim));
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
    if (is_qsa) {
        // One m_block per query token means all qhead_per_khead rows must fit in kBlockM, whose
        // widest hd256 QSA value is 32; heads past kBlockM would never be scheduled at all.
        TORCH_CHECK(num_heads / num_heads_k <= 32, "QSA supports at most 32 query heads per KV head");
    }
    if (head_size_v != head_size) {
        TORCH_CHECK((head_size > 128 && head_size <= 192 && head_size_v > 96 && head_size_v <= 128) ||
                   (head_size <= 64 && head_size_v <= 512),
                   "If V headdim is different from Q/K dim, we only support Q/K headdim in (128, 192] and V headdim in (96, 128], "
                   "or (Q/K <= 64 and V <= 512).");
        if (head_size_v > 256) {
            TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
                        "HeaddimV > 256 requires fp16 and bf16 data type");
        }
    }

    // This needs to go before kBlockM & kBlockN since we rely on the correct window_size and is_causal to set kBlockM
    // TODO: check this
    if (window_size_left >= seqlen_k - 1) { window_size_left = -1; }
    if (window_size_right >= seqlen_q - 1) { window_size_right = -1; }
    // QSA must retain causal so seqused_k still bounds the topk columns.
    if (!is_qsa && seqlen_q == 1 && window_size_left == -1 && window_size_right == -1 && attention_chunk == 0) {
        // Special case of hdim 128 where we want causal to have kBlockN=128, better for pagedKV and TMA
        if ((head_size <= 64 || head_size > 128) || !paged_KV) {
            is_causal = false;
        }
    }
    if (is_causal) { window_size_right = 0; }

    if (!is_varlen_q) {
        CHECK_SHAPE(q, batch_size, seqlen_q, num_heads, head_size);
    } else {
        CHECK_SHAPE(q, total_q, num_heads, head_size);
        CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
    }
    if (!paged_KV) {
        if (!is_varlen_k) {
            CHECK_SHAPE(k, batch_size_k, seqlen_k, num_heads_k, head_size);
            CHECK_SHAPE(v, batch_size_k, seqlen_k, num_heads_k, head_size_v);
        } else {
            CHECK_SHAPE(k, total_k, num_heads_k, head_size);
            CHECK_SHAPE(v, total_k, num_heads_k, head_size_v);
            CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
        }
    } else {
        CHECK_SHAPE(k, num_pages, page_size, num_heads_k, head_size);
        CHECK_SHAPE(v, num_pages, page_size, num_heads_k, head_size_v);
        if (!is_qsa) {
#ifndef FA3_HLLM_BUILD
            CHECK_SHAPE(page_table, batch_size_k, max_num_pages_per_seq);
#else
            CHECK_SHAPE(page_table, batch_size_k, 2, max_num_pages_per_seq); // 2 stands for k&v
#endif // FA3_HLLM_BUILD
        }
    }

    if (seqused_q_.has_value()){
        auto seqused_q = seqused_q_.value();
        TORCH_CHECK(seqused_q.dtype() == torch::kInt32, "seqused_q must have dtype int32");
        CHECK_DEVICE(seqused_q); CHECK_CONTIGUOUS(seqused_q);
        CHECK_SHAPE(seqused_q, batch_size);
    }
    if (seqused_k_.has_value()) {
        auto seqused_k = seqused_k_.value();
        TORCH_CHECK(seqused_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
        CHECK_DEVICE(seqused_k); CHECK_CONTIGUOUS(seqused_k);
        CHECK_SHAPE(seqused_k, batch_size);
    }

    if (leftpad_k_.has_value()) {
        auto leftpad_k = leftpad_k_.value();
        TORCH_CHECK(leftpad_k.dtype() == torch::kInt32, "leftpad_k must have dtype int32");
        CHECK_DEVICE(leftpad_k); CHECK_CONTIGUOUS(leftpad_k);
        CHECK_SHAPE(leftpad_k, batch_size);
    }

    // This is what we will template on
    bool const is_varlen = is_varlen_q || is_varlen_k || seqused_q_.has_value() || seqused_k_.has_value() || leftpad_k_.has_value();
    #ifdef FLASHATTENTION_DISABLE_VARLEN
        TORCH_CHECK(!is_varlen, "This flash attention build does not support varlen.");
    #endif

    int const alignment = q_type == torch::kFloat8_e4m3fn ? 16 : 8;
    TORCH_CHECK(head_size % alignment == 0, "head_size should be a multiple of " + std::to_string(alignment));
    TORCH_CHECK(head_size_v % alignment == 0, "head_size_v should be a multiple of " + std::to_string(alignment));

    auto opts = q.options();
    auto out_type = q_type == at::ScalarType::Float8_e4m3fn ? at::ScalarType::BFloat16 : q_type;
    bool const hd128_sm89 = is_sm89 && !is_fp8 && head_size == 128 && head_size_v == 128;
    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == out_type, "For FP16/BF16 input, output must have the same dtype as inputs. For FP8 input, output must have dtype BF16");
        CHECK_DEVICE(out);
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        if (!is_varlen_q) {
            CHECK_SHAPE(out, batch_size, seqlen_q, num_heads, head_size_v);
        } else {
            CHECK_SHAPE(out, total_q, num_heads, head_size_v);
        }
        if (hd128_sm89) {
            // Check byte ranges: DLPack views may overlap without sharing an ATen Storage.
            auto byte_range = [](const at::Tensor& tensor) {
                auto begin = reinterpret_cast<std::uintptr_t>(tensor.const_data_ptr());
                auto size = at::detail::computeStorageNbytes(tensor.sizes(), tensor.strides(), tensor.element_size());
                return std::make_pair(begin, begin + size);
            };
            const auto output_range = byte_range(out);
            auto overlaps_output = [&](const at::Tensor& input) {
                auto [begin, end] = byte_range(input);
                return begin < output_range.second && output_range.first < end;
            };
            // Other tiles in the CTA grid may still read overlapping input memory.
            if (overlaps_output(q) || overlaps_output(k) || overlaps_output(v)) {
                out = seqused_q_.has_value() ? out.clone() : at::empty_like(out);
            }
        }
    } else {
        out = !is_varlen_q
            ? torch::empty({batch_size, seqlen_q, num_heads, head_size_v}, opts.dtype(out_type))
            : torch::empty({total_q, num_heads, head_size_v}, opts.dtype(out_type));
    }

    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    int const head_size_rounded = round_up_headdim(head_size);
    int const head_size_v_rounded = head_size_v == head_size ? head_size_rounded : round_up_headdimv(head_size_v);
    int const seqlen_q_rounded = round_multiple(seqlen_q, 128);
    int const seqlen_k_rounded = round_multiple(seqlen_k, 128);

    at::Tensor softmax_lse;
#ifndef FA3_HLLM_BUILD
    if (!is_varlen_q) {
        softmax_lse = torch::empty({batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
    } else {
        softmax_lse = qsa_v_parts == 1
            ? torch::empty({num_heads, total_q}, opts.dtype(at::kFloat))
            : torch::empty({qsa_v_parts*num_heads, total_q}, opts.dtype(at::kFloat)).narrow(0,0,num_heads);
    }
#else
    if (workspace_ptr) {
        if (!is_varlen_q) {
            softmax_lse = at::from_blob(workspace_ptr, {batch_size, num_heads, seqlen_q}, at::dtype(at::kFloat).device(at::kCUDA));
        } else {
            softmax_lse = at::from_blob(workspace_ptr, {num_heads, total_q}, at::dtype(at::kFloat).device(at::kCUDA));
        }
    } else {
        TORCH_CHECK(workspace_ptr != nullptr, "workspace_ptr can't be nullptr in fa3 hllm build");
    }
#endif // FA3_HLLM_BUILD

    if ((deterministic_qsa || hd128_sm89) && seqused_q_.has_value()) {
        // The kernel skips padded query rows. Preserve a caller-provided output;
        // define those rows when we allocated the result ourselves.
        if (!out_.has_value()) { out.zero_(); }
        softmax_lse.fill_(-std::numeric_limits<float>::infinity());
    }

#ifdef FLASHATTENTION_HAS_D256_FWD
    if (head_size == 256 && head_size_v == 256 && q.scalar_type() == at::kBFloat16
            && is_sm89 && !paged_KV && !k_new_ && !v_new_) {
        normalize_d256_input(q);
        normalize_d256_input(k);
        normalize_d256_input(v);
    }
#endif
    Flash_fwd_params params;
    set_params_fprop(params,
                     batch_size,
                     seqlen_q, seqlen_k,
                     seqlen_q_rounded, seqlen_k_rounded,
                     num_heads, num_heads_k,
                     head_size, head_size_rounded,
                     q, k, v, out,
                     !is_varlen_q ? nullptr : cu_seqlens_q.data_ptr(),
                     !is_varlen_k ? nullptr : cu_seqlens_k.data_ptr(),
                     seqused_q_.has_value() ? seqused_q_.value().data_ptr() : nullptr,
                     seqused_k_.has_value() ? seqused_k_.value().data_ptr() : nullptr,
                     softmax_lse.data_ptr(),
                     /*p_dropout=*/0.f,
                     softmax_scale,
                     window_size_left,
                     window_size_right,
                     attention_chunk,
                     softcap,
                     sm_margin);
    params.total_q = total_q;
    params.total_k = total_k;
    params.b_k = batch_size_k;
    params.dv = head_size_v;
    params.dv_rounded = head_size_v_rounded;
#ifdef USE_PPU
    params.is_qsa = is_qsa;
    params.qsa_allow_aiu = is_qsa && qsa_allow_aiu;
    // Causal QSA needs seqused_k for the real KV length. Without it, seqlen_k
    // falls back to the topk width and incorrectly truncates most query rows.
    if (is_qsa && params.is_causal && !seqused_k_.has_value()) {
        params.is_causal = false;
        params.is_local = false;
        params.window_size_left = -1;
        params.window_size_right = -1;
    }
    if (is_qsa && !params.is_causal) {
        params.seqused_k = nullptr;
    }
#endif
    if (leftpad_k_.has_value()) {  // This needs to be set before get_pagedkv_tma
        params.leftpad_k = static_cast<int *>(leftpad_k_.value().data_ptr());
    }
    if (paged_KV) {
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
        params.page_table = page_table.data_ptr<int>();
#else
        params.page_table = page_table.data_ptr<int64_t>();
#endif

#ifndef FA3_HLLM_BUILD
        params.page_table_batch_stride = page_table.stride(0);
#else
        params.page_table_batch_stride = page_table.stride(1);
#endif // FA3_HLLM_BUILD
    }
    params.page_size = page_size;
    params.num_pages = num_pages;
#ifdef FA3_HLLM_BUILD
    // in generation case, seqlen_k from hllm should minus 1 when use in fa3
    params.is_generation_phase = is_generation_phase;
#endif // FA3_HLLM_BUILD

    if (k_new_.has_value()) {  // This needs to be set before get_pagedkv_tma
        at::Tensor k_new, v_new;
        TORCH_CHECK(v_new_.has_value(), "If k_new is supplied, v_new must also be passed in");
        TORCH_CHECK(seqused_k_.has_value(), "If k_new is supplied, seqlens_k must also be passed in");
        TORCH_CHECK(seqlen_q <= seqlen_k, "If k_new is supplied, it must have seqlen <= the seqlen of the KV cache");
        at::Tensor cu_seqlens_k_new;
        bool const is_varlen_k_new = cu_seqlens_k_new_.has_value();
        if (is_varlen_k_new) {
            cu_seqlens_k_new = cu_seqlens_k_new_.value();
            CHECK_DEVICE(cu_seqlens_k_new); CHECK_CONTIGUOUS(cu_seqlens_k_new);
            TORCH_CHECK(cu_seqlens_k_new.dtype() == torch::kInt32, "cu_seqlens_k_new must have dtype torch.int32");
        }
        k_new = k_new_.value();
        v_new = v_new_.value();
        TORCH_CHECK(k_new.dtype() == q_type, "k_new must have the same dtype as query");
        TORCH_CHECK(v_new.dtype() == q_type, "v_new must have the same dtype as query");
        CHECK_DEVICE(k_new); CHECK_DEVICE(v_new);
        TORCH_CHECK(k_new.stride(-1) == 1, "k_new tensor must have contiguous last dimension");
        TORCH_CHECK(v_new.stride(-1) == 1, "v_new tensor must have contiguous last dimension");
        // We don't need max_seqlen_k_new, so seqlen_k_new can be whatever when is_varlen_k_new
        int seqlen_k_new = !is_varlen_k_new ? k_new.size(1) : 0;
        int total_k_new = !is_varlen_k_new ? batch_size * k_new.size(1): k_new.size(0);
        if (!is_varlen_k_new) {
            CHECK_SHAPE(k_new, batch_size, seqlen_k_new, num_heads_k, head_size);
            CHECK_SHAPE(v_new, batch_size, seqlen_k_new, num_heads_k, head_size_v);
        } else {
            CHECK_SHAPE(k_new, total_k_new, num_heads_k, head_size);
            CHECK_SHAPE(v_new, total_k_new, num_heads_k, head_size_v);
            CHECK_SHAPE(cu_seqlens_k_new, batch_size + 1);
        }
        params.seqlen_knew = seqlen_k_new;
        params.total_knew = total_k_new;
        params.knew_ptr = k_new.data_ptr();
        params.vnew_ptr = v_new.data_ptr();
        // All stride are in elements, not bytes.
        params.knew_row_stride = k_new.stride(-3);
        params.vnew_row_stride = v_new.stride(-3);
        params.knew_head_stride = k_new.stride(-2);
        params.vnew_head_stride = v_new.stride(-2);
        if (!is_varlen_k_new) {
            params.knew_batch_stride = k_new.stride(0);
            params.vnew_batch_stride = v_new.stride(0);
        }
        if (is_varlen_k_new) {
            params.cu_seqlens_knew = static_cast<int*>(cu_seqlens_k_new.data_ptr());
        }
    }

#ifdef FA3_HLLM_BUILD
        // Support overwrite max_workspace_size by env var
        if (max_workspace_size == std::numeric_limits<size_t>::max()) {
            max_workspace_size = hllm_fa3::getMaxWorkspaceSize();
        }
        params.workspace_ptr = workspace_ptr;
        params.max_workspace_size = max_workspace_size;
#endif // FA3_HLLM_BUILD

#ifdef USE_PPU
    // Keep QSA's host-selected split count instead of recomputing it with the dense heuristic.
    bool use_dynamic_split = is_varlen && params.b <= 992 && params.b > 1 && num_splits <= 0
        && !params.is_qsa;
    int const ttl_m = params.seqlen_q * params.h / params.h_k;
    int const m64_cnt = std::max(1, ttl_m / 64);
    float waves = std::max(1.0 * params.b * params.h_k * m64_cnt / params.num_sm, 1.0);
    params.is_varlen_q = (params.total_q / params.b != params.seqlen_q);
    params.use_kblockm_16 = (params.is_varlen_q && ((params.seqlen_q < 256 && params.total_q / params.b < 32) || (params.seqlen_q >= 256 && params.total_q / params.b * (params.h / params.h_k) < (params.arch == 80 ? 64 : 16)))) ||
        params.seqlen_q == 1 ||
        (params.seqlen_q <= 16 && (params.b * params.h_k * m64_cnt <= params.num_sm) && (params.seqlen_k < 17408)) ||
        (ttl_m <= 16) ||
        ((ttl_m <= 32) && (params.b * params.h_k <= params.num_sm * 2)) ||
        ((ttl_m < 64) && (params.b * params.h_k <= params.num_sm));
    // One m_block per query token means a tile row past qhead_per_khead is masked off and
    // discarded, so take the narrowest tile that still covers qhead_per_khead.
    if (params.is_qsa) { params.use_kblockm_16 = params.h / params.h_k <= 16; }
    // Match the FP8 M16 tile for paged decode. Keep the original width for
    // the small-page split heuristic and layouts using the per-column loader.
    bool const fp8_paged_decode = is_fp8 && paged_KV && !is_qsa && seqlen_q == 1
        && params.v_dim_stride == 1 && !params.knew_ptr && !params.leftpad_k && page_size % 64 == 0;
    int const kblockn = block_n_m16_ppu(params.d_rounded, params.dv_rounded, fp8_paged_decode);
    params.use_kblockn_16 = params.use_kblockm_16 && paged_KV && params.page_size < 64 && (!max_seqlen_k_.has_value() || (max_seqlen_k_.has_value() && max_seqlen_k_.value() <  kblockn * 128 /*empirical coefficient*/));
#else
    // 992 = 32 * 31 is the max supported batch in prepare_varlen_num_blocks kernel
    bool const use_dynamic_split = is_varlen && params.b <= 992;
#endif
    // Temporarily set num_splits_dynamic_ptr to 1 since get_num_splits checks it
    params.num_splits_dynamic_ptr = !use_dynamic_split ? nullptr : reinterpret_cast<int*>(1);

    params.pagedkv_tma = get_pagedkv_tma(params);
#ifdef USE_PPU
    bool const supports_plan = params.arch == 89 && paged_KV && is_varlen
        && params.is_bf16 && params.d == 256 && params.dv == 256 && !params.is_qsa
        && !params.knew_ptr && !params.is_local && !params.softcap;
    // The caller knows the phase. A short query in a mixed PnD workload is
    // insufficient to opt in. Respect explicit split/packing and used-Q overrides.
    bool const dynamic_decode = supports_plan && decode && num_splits <= 0 && params.h > params.h_k
        && pack_gqa_.value_or(true) && !params.seqused_q && params.b > 0;
    params.num_splits = num_splits <= 0 ? get_num_splits(params, dynamic_decode) : num_splits;
#else
    bool const dynamic_decode = false;
    params.num_splits = num_splits <= 0 ? get_num_splits(params) : num_splits;
#endif

#ifdef USE_PPU
    params.use_kblockn_16 = (params.num_splits > 1 && params.use_kblockn_16) || (kblockn == 16);
#endif
    if (kv_batch_idx_.has_value()) {
        auto kv_batch_idx = kv_batch_idx_.value();
        CHECK_DEVICE(kv_batch_idx); CHECK_CONTIGUOUS(kv_batch_idx);
        TORCH_CHECK(kv_batch_idx.scalar_type() == torch::kInt32, "kv_batch_idx must have dtype int32");
        params.kv_batch_idx = reinterpret_cast<int *>(kv_batch_idx.data_ptr());
    }

    if (s_aux_.has_value()) {
        auto s_aux = s_aux_.value();
        TORCH_CHECK(s_aux.scalar_type() == at::ScalarType::BFloat16,
            "We only support bf16 dtype for S extra.");
        CHECK_DEVICE(s_aux);
        CHECK_SHAPE(s_aux, num_heads);
        CHECK_CONTIGUOUS(s_aux);
        params.s_aux_ptr = s_aux.data_ptr();
    } else {
        params.s_aux_ptr = nullptr;
    }

    // Always enable PackGQA for Split, and get_pack_gqa requires params.num_splits to decide
    params.pack_gqa = pack_gqa_.has_value() ? pack_gqa_.value() : get_pack_gqa(params);
#ifdef USE_PPU
    // QSA assigns one sparse table row to each query tile. The packed layout
    // maps each tile to one query even when the GQA group size is one.
    if (params.is_qsa && (params.is_e4m3 || params.seqlen_q > 1)) { params.pack_gqa = true; }
#endif

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && !defined(FA3_HLLM_BUILD)
    auto union_candidate = params;
    union_candidate.num_splits = 1;
    union_candidate.pack_gqa = true;
    auto const output_begin = reinterpret_cast<uintptr_t>(out.const_data_ptr());
    auto const output_end = output_begin + out.numel() * out.element_size();
    auto overlaps_output = [&](at::Tensor const& tensor) {
        auto const begin = reinterpret_cast<uintptr_t>(tensor.const_data_ptr());
        auto const end = begin + at::detail::computeStorageNbytes(tensor.sizes(), tensor.strides(), tensor.element_size());
        return begin < output_end && output_begin < end;
    };
    bool aligned = true;
    for (auto const& tensor : {q, k, v, out}) {
        aligned &= reinterpret_cast<uintptr_t>(tensor.const_data_ptr()) % 16 == 0;
    }
    bool const can_union = !prepare_only && qsa_union_window
        && (!pack_gqa_.has_value() || pack_gqa_.value())
        && run_qsa_union_supported(union_candidate)
        && q.is_contiguous() && k.stride(-1) == 1 && v.stride(-1) == 1 && out.is_contiguous()
        && k.device() == q.device() && v.device() == q.device() && out.device() == q.device()
        && page_table.device() == q.device() && cu_seqlens_q.device() == q.device()
        && seqused_k_->device() == q.device()
        && int64_t(num_pages) * page_size <= std::numeric_limits<int>::max()
        && aligned && !overlaps_output(q) && !overlaps_output(k) && !overlaps_output(v)
        && !overlaps_output(page_table) && !overlaps_output(cu_seqlens_q)
        && !overlaps_output(*seqused_k_) && (!qsa_query_loc_ || !overlaps_output(*qsa_query_loc_));
#endif

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && defined(FLASHATTENTION_DISABLE_SM90) && !defined(FLASHATTENTION_DISABLE_SPLIT)
    // Packing is resolved only after the initial split heuristic. Refine the
    // automatic count before allocating split buffers, using the same direct
    // path eligibility as launch and scheduler metadata.
#ifndef FA3_HLLM_BUILD
    bool const batched_gather = qsa_batched_gather(params)
        && (!qsa_query_loc_ || qsa_query_loc_->numel() - 1 == params.total_q);
#else
    constexpr bool batched_gather = false;
#endif
    if (num_splits <= 0 && qsa_sm89_small_cache_wave(params)) { params.num_splits = 1; }
    else if (num_splits <= 0
        && qsa_small_decode_2048(params)
        && qsa_config_supported(params)
        && (batched_gather || qsa_sm89_uses_single_tile(params) || qsa_sm80_uses_single_tile(params))
        && !rotary_cos_.has_value() && !rotary_sin_.has_value()
        && !q_v_.has_value() && !s_aux_.has_value()
        // A wide table can still describe short-context prefill. Keep its
        // existing split policy when the physical cache is small per Q.
        && int64_t(params.num_pages) * params.page_size >= int64_t(params.total_q) * 256) {
        int64_t const work = int64_t(params.h_k) * params.total_q;
        // Limit merge work for SM80's two-warp tiles and small SM89 grids.
        int const slots = std::max(1, params.num_sm * (params.arch == 80
            ? (params.h == 8 ? 16 : 24) : (!batched_gather && work <= 16 ? 8 : 16)));
        int const num_n_blocks = (params.seqlen_k + 15) / 16;
        bool const tiny_grid = int64_t(params.total_q) * params.h <= 64;
        int const limit = std::min(tiny_grid && params.arch != 80 ? 64 : 32,
                                   std::max(1, num_n_blocks / (tiny_grid ? 2 : 4)));
        int splits = 1;
        while (splits * 2 <= limit && int64_t(splits * 2) * work <= slots) { splits *= 2; }
        // Larger SM80 grids already have enough unsplit work.
        if (params.arch == 80 && work >= int64_t(params.num_sm) * 8) { splits = 1; }
        if (params.arch == 80 && params.num_sm == 20) {
            int64_t const rows = params.b;
            int64_t const cache_tokens = int64_t(params.num_pages) * params.page_size;
            // Tune split counts for small GQA16 grids over large caches.
            if (params.h == 64 && params.h_k == 4) {
                if (cache_tokens >= 131072 * rows && cache_tokens < 196608 * rows) {
                    if (rows >= 11 && rows <= 14) { splits = 3; }
                    else if (rows == 16) { splits = 2; }
                    else if (rows >= 20 && rows <= 22 && cache_tokens < 163840 * rows) { splits = 8; }
                } else if (rows >= 28 && rows <= 32
                           && cache_tokens >= 65536 * rows && cache_tokens < 81920 * rows) {
                    splits = 6;
                }
            } else if (params.h == 32 && params.h_k == 2) {
                if (splits == 8 && rows >= 23 && rows <= 26
                    && cache_tokens >= 163840 * rows && cache_tokens < 196608 * rows) {
                    splits = 3;
                } else if (splits == 4 && rows >= 44 && rows <= 52
                           && cache_tokens >= 106496 * rows && cache_tokens < 114688 * rows) {
                    splits = 8;
                }
            }
        }
        // Non-power-of-two splits improve the 39-CU TP1 small-query wave.
        // Keep the compact-cache policy, extend S10 to R10, and use S9 for
        // R12 over large caches to limit concurrent sparse KV traffic.
        if (params.num_sm == 39 && params.h == 64 && work >= 32 && work <= 48
            && limit >= 10) {
            int64_t const cache_tokens = int64_t(params.num_pages) * params.page_size;
            if (cache_tokens <= int64_t(params.total_q) * 2048
                || params.total_q == 10 || params.total_q == 12) {
                splits = params.total_q == 12
                    && cache_tokens > int64_t(params.total_q) * 65536 ? 9 : 10;
            }
        }
        // Large-cache GQA16 batches use the existing four-warp pipeline.
        // Four splits improve sparse-load latency hiding without a large merge.
        if (qsa_sm89_large_decode(params)) { splits = std::min(4, limit); }
        // Keep a larger initial partition count for long gathers.
        params.num_splits = batched_gather ? std::max(params.num_splits, splits) : splits;
    }
#endif

#ifdef USE_PPU
    params.use_kblockm_128 =
        (params.is_varlen_q &&
         ((params.d_rounded <= 128 && 1.0 * params.total_q / params.b > 64) ||
          (params.arch == 89 && params.d_rounded == 192 && ((params.h == params.h_k && params.seqlen_q == params.seqlen_k) || is_fp8) && params.is_causal && 1.0 * params.total_q / params.b > 704)
         )
        ) ||
        (!params.is_varlen_q &&
         params.b * (params.pack_gqa ? params.h_k : params.h) * ((params.seqlen_q * (params.pack_gqa ? params.h / params.h_k : 1) + 127) / 128) / params.num_sm >= 8 &&
         ((params.d_rounded <= 128 && params.seqlen_q > (params.is_causal ? 704 : 64)) ||
          (params.arch == 89 && params.d_rounded == 192 && ((params.h == params.h_k && params.seqlen_q == params.seqlen_k) || is_fp8) && params.is_causal && params.seqlen_q > 704)
         )
        );   // 704 is an empirical threshold.
#endif

    // This needs to be set after get_num_splits
    at::Tensor tile_count_semaphore;  // Contains the semaphore and optionally num_splits_dynamic
#ifdef USE_PPU
    // only dynamic persistent scheduler needs tile_count_semaphore
    bool const scheduler_needs_semaphore = is_varlen || (!is_varlen && params.is_causal);
#else
    // We don't use the persistent scheduler if Split and not Varlen
    bool const scheduler_needs_semaphore = params.arch >= 90
        ? (((params.is_causal || params.is_local) && (params.num_splits == 1)) || is_varlen)
        : ((params.is_causal && !is_varlen) || (is_varlen && params.num_splits > 1));
#endif
    bool qsa_without_scheduler_metadata = false;
    bool defer_d256_batch_scheduler_zero = false;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    // These private QSA kernels launch each tile directly. Keep the eligibility guard
    // shared with dispatch; the optional auxiliary pointers are assigned below.
    qsa_without_scheduler_metadata = qsa_uses_single_tile(params)
        && params.total_q == int64_t(params.b) * params.seqlen_q
        && !rotary_cos_.has_value() && !rotary_sin_.has_value()
        && !q_v_.has_value() && !s_aux_.has_value();
#ifndef FA3_HLLM_BUILD
    qsa_without_scheduler_metadata |= can_union && run_qsa_union_supported(params);
#endif
#endif
    // A prepared plan contains immutable per-request splits and their maximum.
    // Keep the persistent scheduler's 32 atomic counters private to each launch.
    bool using_prepared_plan = false;
#ifdef USE_PPU
    TORCH_CHECK(!(prepare_only || scheduler_workspace_.has_value()) || supports_plan,
                "prepared scheduler requires BF16 paged hd256 attention on SM89");
    params.prepared_decode_tiles = dynamic_decode;
    int64_t plan_words = use_dynamic_split ? int64_t(params.b) + 1 : 0;
    // Preserve the upstream preference for prepare, before replacing it with buffer capacity.
    bool const upstream_nosplit = params.num_splits == 1;
    int decode_m = 0;
    if (dynamic_decode) {
        // A uniform query contributes exactly Q*G rows. With ragged Q, long
        // requests may repeat a KV scan even when the ordinary mean fits M.
        // Estimate the request size seen by an output row (sum(R^2)/sum(R)):
        // use the longest request once and distribute the remaining rows evenly.
        // With a tight max_seqlen_q this is a lower bound; a padded bound is a hint.
        int const group = params.h / params.h_k;
        double const mean_rows = double(params.total_q) * group / params.b;
        double const max_rows = double(std::min(params.seqlen_q, params.total_q)) * group;
        double const tail = max_rows - mean_rows;
        double const row_weighted_mean = params.b > 1 && mean_rows > 0
            ? mean_rows + tail * tail / ((params.b - 1) * mean_rows) : mean_rows;
        // M16 -> M64 also widens the KV tile from 16 to 48, so account for
        // long requests that would repeat those narrow scans. M64 and M128
        // share N=48; use the ordinary mean there to avoid padding the MMA rows.
        decode_m = mean_rows > 64 ? 128 : row_weighted_mean > 16 ? 64 : 16;
        // Even without device lengths, max Q bounds how many unsplit M128 tasks
        // can exist. Consider paying for extra M64 KV scans only when even this
        // upper bound cannot fill one wave of resident M128 blocks.
        double const requests = double(params.b) * params.h_k;
        double const max_m128_tasks = requests * std::ceil(max_rows / 128.0);
        if (decode_m == 128 && upstream_nosplit
            && max_m128_tasks < params.num_sm * decode_blocks_per_cu(128)) {
            auto tile_cost = [&](int m) {
                double const scans = std::ceil(mean_rows / m);
                double const tasks = requests * scans;
                double const slots = double(params.num_sm) * decode_blocks_per_cu(m);
                // A partially filled wave still issues a full M tile. Separately
                // charge every repeated N48 KV scan at a common reference rate.
                double const issue = std::ceil(tasks / slots) * (m / 64.0);
                double const reads = tasks / (double(params.num_sm) * decode_blocks_per_cu(128));
                return issue + reads;
            };
            if (tile_cost(64) < tile_cost(128)) { decode_m = 64; }
        }
        params.pack_gqa = true;
        params.use_kblockm_16 = decode_m == 16;
        params.use_kblockm_128 = decode_m == 128;
        params.use_kblockn_16 = decode_m == 16;
#ifndef FLASHATTENTION_DISABLE_SPLIT
        // Reserve the same bounded partial storage for every automatic decode plan.
        // Only prepare sees the active KV lengths and knows which slots it will use.
        int const slots = params.num_sm * decode_blocks_per_cu(decode_m);
        int const block_n = decode_m == 16 ? 16 : 48;
        // Charge for both the KV scan and the serial partial reduction.
        // For S splits, scan time scales as N/S and combine time as S.
        // On 890P one dependent N tile costs about eight partial reads, so
        // their sum is minimized near sqrt(8*N). Retain the hardware limit.
        // Also bound allocation by expected traffic. For ragged Q a packed
        // tile averages at least min(G, ceil(M/2)) rows per nonempty request.
        int64_t const fixed_rows = int64_t(params.seqlen_q) * group;
        int64_t const m_tiles = std::max<int64_t>(1, (fixed_rows + decode_m - 1) / decode_m);
        int const min_rows = params.is_varlen_q ? std::min(group, (decode_m + 1) / 2)
            : std::max(1, int((fixed_rows + m_tiles - 1) / m_tiles));
        int const traffic_limit = int(int64_t(params.seqlen_k) / (4LL * min_rows));
        int const k_tiles = int((int64_t(params.seqlen_k) + block_n - 1) / block_n);
        int const merge_limit = int(std::ceil(std::sqrt(8.0 * k_tiles)));
        params.num_splits = std::max(1, std::min({256, merge_limit, traffic_limit, k_tiles,
            (2 * slots + params.h_k - 1) / params.h_k}));
        // Bound dense FP32 O/LSE scratch before constructing the reusable plan.
        params.num_splits = flash::bound_decode_scratch_splits(
            params.num_splits, params.total_q, params.h, params.dv);
#endif
        use_dynamic_split = true;
        // Each request contributes at most one unfinished partition per M tile.
        // The proportional plan adds at most one resident wave; the alternative
        // uniform plan has its own wave bound shared with the host allocator.
        // This bounds the compact task list without inspecting device lengths.
        int64_t const max_m_tiles = (int64_t(params.total_q) * group
            + int64_t(params.b) * (decode_m - 1)) / decode_m;
        int64_t const max_tasks = max_m_tiles * params.h_k
            + (params.num_splits > 1 ? int64_t(kDecodeSearchWaves) * params.num_sm * decode_blocks_per_cu(decode_m) : 0);
        TORCH_CHECK(max_tasks <= std::numeric_limits<int>::max(), "decode worklist exceeds scheduler index range");
        plan_words = ((int64_t(params.b) + 5) / 4) * 4 + max_tasks * 4;
    }
    if (supports_plan && (prepare_only || (dynamic_decode && !scheduler_metadata_.has_value()))) {
        // Returned plans must not expose unwritten padding or spare task capacity.
        auto plan = prepare_only ? torch::zeros({plan_words}, opts.dtype(torch::kInt32))
                                 : torch::empty({plan_words}, opts.dtype(torch::kInt32));
        if (dynamic_decode) {
            // This also initializes a capacity-one plan. No device-to-host read
            // is required to select the NoSplit kernel or suppress its combine.
            prepare_decode_dynamic_split(params, at::cuda::getCurrentCUDAStream().stream(),
                                         decode_m, upstream_nosplit, plan.data_ptr<int>());
            CHECK_CUDA_KERNEL_LAUNCH();
        } else if (use_dynamic_split && params.total_q == 0) {
            // No Q tiles exist: one split per request and a batch maximum of one.
            // Do not launch the legacy prepare kernel with zero total work.
            plan.fill_(1);
        } else if (use_dynamic_split) {
            // Use the same tile table and split capacity as the forward dispatch.
            // At capacity one every request has one split, including decoupled prefill.
            auto tile = tile_size_fwd_ppu(params.arch, params.d, params.dv,
                params.is_causal, false, 2, true, true, params.num_splits > 1,
                false, false, params.pack_gqa, params.use_kblockm_128, params.use_kblockm_16,
                params.use_kblockn_16 && params.use_kblockm_16,
                params.page_size % 16 == 0 && !params.leftpad_k && !params.use_kblockm_16);
            params.tile_count_semaphore = nullptr;
            params.num_splits_dynamic_ptr = plan.data_ptr<int>();
            prepare_varlen_num_blocks(params, at::cuda::getCurrentCUDAStream().stream(),
                                      params.pack_gqa, std::get<0>(tile), std::get<1>(tile), false);
            CHECK_CUDA_KERNEL_LAUNCH();
        }
        if (prepare_only) { return {plan, {}, {}, {}}; }
        // Normal API calls own the plan for the duration of this invocation.
        scheduler_metadata_ = plan;
    }
    if (supports_plan && scheduler_metadata_.has_value()) {
        auto const &plan = *scheduler_metadata_;
        TORCH_CHECK(plan.device() == q.device() && plan.scalar_type() == torch::kInt32
                    && plan.is_contiguous() && plan.dim() == 1
                    && plan.numel() == plan_words,
                    "invalid prepared scheduler metadata");
        TORCH_CHECK(!dynamic_decode || reinterpret_cast<std::uintptr_t>(plan.data_ptr<int>()) % 16 == 0,
                    "prepared decode metadata must be 16-byte aligned");
        tile_count_semaphore = scheduler_workspace_.has_value()
            ? *scheduler_workspace_ : torch::zeros({32}, opts.dtype(torch::kInt32));
        TORCH_CHECK(tile_count_semaphore.device() == q.device()
                    && tile_count_semaphore.scalar_type() == torch::kInt32
                    && tile_count_semaphore.is_contiguous() && tile_count_semaphore.dim() == 1
                    && tile_count_semaphore.numel() == 32, "expected 32 zeroed scheduler counters");
        params.tile_count_semaphore = tile_count_semaphore.data_ptr<int>();
        params.num_splits_dynamic_ptr = use_dynamic_split ? plan.data_ptr<int>() : nullptr;
        params.skip_scheduler_metadata_computation = true;
        using_prepared_plan = true;
    }
    TORCH_CHECK(!scheduler_workspace_.has_value() || using_prepared_plan,
                "scheduler workspace requires a prepared plan");
#else
    TORCH_CHECK(!prepare_only && !scheduler_workspace_.has_value(), "PPU scheduler options require PPU");
#endif
#ifdef FLASHATTENTION_HAS_D256_FWD
    defer_d256_batch_scheduler_zero = flash::is_d256_training_fwd_shape(params)
        && params.b > 1 && is_varlen_q == is_varlen_k
        && params.is_causal && params.num_splits == 1 && !use_dynamic_split && !params.is_qsa;
#endif
    if ((scheduler_needs_semaphore || use_dynamic_split) && !qsa_without_scheduler_metadata && !using_prepared_plan) {
#ifdef USE_PPU
        int metadata_size = int(scheduler_needs_semaphore) * 32 + int(use_dynamic_split) * (params.b + 1);
        params.skip_scheduler_metadata_computation = false;
        tile_count_semaphore = torch::empty({metadata_size}, opts.dtype(torch::kInt32));
        if (!defer_d256_batch_scheduler_zero) { tile_count_semaphore.zero_(); }
#else
        int metadata_size = int(scheduler_needs_semaphore) + int(use_dynamic_split) * params.b;
        params.skip_scheduler_metadata_computation = scheduler_metadata_.has_value();
        if (scheduler_metadata_.has_value()) {
            at::Tensor scheduler_metadata = scheduler_metadata_.value();
            CHECK_DEVICE(scheduler_metadata);
            CHECK_SHAPE(scheduler_metadata, metadata_size);
            CHECK_CONTIGUOUS(scheduler_metadata);
            TORCH_CHECK(scheduler_metadata.dtype() == torch::kInt32, "scheduler_metadata must have dtype int32");
            tile_count_semaphore = scheduler_metadata;
        } else {
            tile_count_semaphore = torch::empty({metadata_size}, opts.dtype(torch::kInt32));
        }
        if (scheduler_needs_semaphore && !use_dynamic_split) {
            tile_count_semaphore.zero_();  // If varlen we'll manually do the zero-ing
        }
#endif
        params.tile_count_semaphore = scheduler_needs_semaphore ? tile_count_semaphore.data_ptr<int>() : nullptr;
#ifdef USE_PPU
        params.num_splits_dynamic_ptr = use_dynamic_split ? tile_count_semaphore.data_ptr<int>() + 32 : nullptr;
#else
        params.num_splits_dynamic_ptr = use_dynamic_split ? tile_count_semaphore.data_ptr<int>() + 1 : nullptr;
#endif
    }

    if (q_v_.has_value()) {
        TORCH_CHECK(head_size <= 64, "q_v is only supported for head_size <= 64");
        TORCH_CHECK(q_type == at::ScalarType::Half || q_type == at::ScalarType::BFloat16,
                    "q_v is only supported for fp16 and bf16 data type");
        TORCH_CHECK(params.arch == 90, "q_v is only supported for Hopper GPUs");
        at::Tensor q_v = q_v_.value();
        TORCH_CHECK(q_v.dtype() == q_type, "q_v must have the same dtype as query");
        CHECK_DEVICE(q_v);
        TORCH_CHECK(q_v.stride(-1) == 1, "q_v tensor must have contiguous last dimension");
        if (!is_varlen_q) {
            CHECK_SHAPE(q_v, batch_size, seqlen_q, num_heads, head_size_v);
        } else {
            CHECK_SHAPE(q_v, total_q, num_heads, head_size_v);
        }
        params.qv_ptr = q_v.data_ptr();
        // All stride are in elements, not bytes.
        params.qv_row_stride = q_v.stride(-3);
        params.qv_head_stride = q_v.stride(-2);
        if (!is_varlen_q) {
            params.qv_batch_stride = q_v.stride(0);
        }
    }

    if (rotary_cos_.has_value()) {
        TORCH_CHECK(k_new_.has_value(), "If rotary cos/sin are provided, new key / value to be appended to KV cache must also be provided");
        auto rotary_cos = rotary_cos_.value();
        CHECK_DEVICE(rotary_cos); CHECK_CONTIGUOUS(rotary_cos);
        params.rotary_dim = rotary_cos.size(1) * 2;
        TORCH_CHECK(params.rotary_dim <= head_size, "rotary_dim must be <= headdim");
        TORCH_CHECK(params.rotary_dim % 16 == 0, "Only rotary dimensions divisible by 16 are currently supported");
        const int seqlen_ro = rotary_cos.size(0);
        if (paged_KV) {
            TORCH_CHECK(seqlen_ro >= seqlen_k, "cos/sin seqlen must be at least the seqlen of KV cache");
        }
        CHECK_SHAPE(rotary_cos, seqlen_ro, params.rotary_dim / 2);
        TORCH_CHECK(rotary_cos.scalar_type() == q_type, "rotary_cos must have the same dtype as query");

        TORCH_CHECK(rotary_sin_.has_value(), "If rotary cos is provided, rotary sin must also be provided");
        auto rotary_sin = rotary_sin_.value();
        CHECK_DEVICE(rotary_sin); CHECK_CONTIGUOUS(rotary_sin);
        CHECK_SHAPE(rotary_sin, seqlen_ro, params.rotary_dim / 2);
        TORCH_CHECK(rotary_sin.scalar_type() == q_type, "rotary_cos must have the same dtype as query");
        params.rotary_cos_ptr = rotary_cos.data_ptr();
        params.rotary_sin_ptr = rotary_sin.data_ptr();
        params.is_rotary_interleaved = is_rotary_interleaved;
        if (seqlens_rotary_.has_value()) {
            at::Tensor seqlens_rotary = seqlens_rotary_.value();
            CHECK_DEVICE(seqlens_rotary); CHECK_CONTIGUOUS(seqlens_rotary);
            TORCH_CHECK(seqlens_rotary.dtype() == torch::kInt32, "seqlens_rotary must have dtype torch.int32");
            CHECK_SHAPE(seqlens_rotary, batch_size);
            params.seqlens_rotary = seqlens_rotary.data_ptr<int>();
        }
    } else {
        params.rotary_dim = 0;
    }
#if defined(USE_PPU) && USE_AIU
    // Apply rotary to Q conflicts with AIU, resulting in using PackGQA=true routine (using cp.aync), which has impact on tiling (concerning vreg amount).
    params.pack_gqa = params.pack_gqa || (params.rotary_dim > 0);
#endif

#ifdef FA3_HLLM_BUILD
    if (mrope_position_deltas_.has_value()) {
        TORCH_CHECK(!params.is_rotary_interleaved, "If mrope_position_deltas are provided, it should not be rotary interleaved.");
        TORCH_CHECK(k_new_.has_value(), "If mrope_position_deltas are provided, new key / value to be appended to KV cache must also be provided");
        TORCH_CHECK(rotary_cos_.has_value(), "If mrope_position_deltas are provided, rotary cos must also be provided");
        TORCH_CHECK(rotary_sin_.has_value(), "If mrope_position_deltas are provided, rotary sin must also be provided");
        auto mrope_position_deltas = mrope_position_deltas_.value();
        CHECK_DEVICE(mrope_position_deltas);
        CHECK_SHAPE(mrope_position_deltas, batch_size);
        CHECK_CONTIGUOUS(mrope_position_deltas);
        params.mrope_position_deltas_ptr = static_cast<int *>(mrope_position_deltas.data_ptr());
    } else {
        params.mrope_position_deltas_ptr = 0;
    }
#endif // FA3_HLLM_BUILD

    at::Tensor out_accum, softmax_lse_accum;
    auto outaccum_type = at::ScalarType::Float;
    if (params.num_splits > 1) {
        TORCH_CHECK(params.num_splits <= 256, "num_splits > 256 not supported");
#ifndef FA3_HLLM_BUILD
        if (!is_varlen_q) {
            out_accum = torch::empty({params.num_splits, batch_size, num_heads, seqlen_q, head_size_v}, opts.dtype(outaccum_type));
            softmax_lse_accum = torch::empty({params.num_splits, batch_size, num_heads, seqlen_q}, opts.dtype(at::kFloat));
            params.oaccum_batch_stride = out_accum.stride(1);
            params.lseaccum_batch_stride = softmax_lse_accum.stride(1);
        } else {
            out_accum = torch::empty({params.num_splits, num_heads, total_q, head_size_v}, opts.dtype(outaccum_type));
            softmax_lse_accum = qsa_v_parts == 1
                ? torch::empty({params.num_splits, num_heads, total_q}, opts.dtype(at::kFloat))
                : torch::empty({qsa_v_parts*params.num_splits, num_heads, total_q}, opts.dtype(at::kFloat)).narrow(0,0,params.num_splits);
        }
#else
        if (workspace_ptr) {
            if (!is_varlen_q) {
                int offset = 0;
                offset += sizeof(float) * batch_size * num_heads * seqlen_q; // for softmax_lse
                softmax_lse_accum = at::from_blob((char*)workspace_ptr + offset, {params.num_splits, batch_size, num_heads, seqlen_q}, at::dtype(at::kFloat).device(at::kCUDA));
                offset += sizeof(float) * params.num_splits * batch_size * num_heads * seqlen_q;
                out_accum = at::from_blob((char*)workspace_ptr + offset, {params.num_splits, batch_size, num_heads, seqlen_q, head_size_v}, at::dtype(at::kFloat).device(at::kCUDA));

                params.oaccum_batch_stride = out_accum.stride(1);
                params.lseaccum_batch_stride = softmax_lse_accum.stride(1);
            } else {
                int offset = 0;
                offset += sizeof(float) * total_q * num_heads; // for softmax_lse
                softmax_lse_accum = at::from_blob((char*)workspace_ptr + offset, {params.num_splits, num_heads, total_q}, at::dtype(at::kFloat).device(at::kCUDA));
                offset += sizeof(float) * params.num_splits * num_heads * total_q;
                out_accum = at::from_blob((char*)workspace_ptr + offset, {params.num_splits, num_heads, total_q, head_size_v}, at::dtype(at::kFloat).device(at::kCUDA));
            }
        }
#endif // FA3_HLLM_BUILD

        // An empty split writes only its LSE. The partials are exposed to callers,
        // so give every slot a defined value before the split kernels run.
        if (deterministic_qsa) {
            out_accum.zero_();
            softmax_lse_accum.fill_(-std::numeric_limits<float>::infinity());
        }
        params.is_fp32 = false;
        params.oaccum_ptr = out_accum.data_ptr();
        params.softmax_lseaccum_ptr = softmax_lse_accum.data_ptr();
        params.oaccum_split_stride = out_accum.stride(0);
        params.oaccum_row_stride = out_accum.stride(-2);
        params.oaccum_head_stride = out_accum.stride(-3);
        params.lseaccum_split_stride = softmax_lse_accum.stride(0);
        params.lseaccum_head_stride = softmax_lse_accum.stride(-2);
    }

    if (q_type == at::ScalarType::Float8_e4m3fn) {
        if (q_descale_.has_value()) {
            auto q_descale = q_descale_.value();
            CHECK_DEVICE(q_descale);
            CHECK_SHAPE(q_descale, batch_size, num_heads_k);
            params.q_descale_ptr = q_descale.data_ptr<float>();
            params.q_descale_batch_stride = q_descale.stride(0);
            params.q_descale_head_stride = q_descale.stride(1);
        } else {
            params.q_descale_ptr = nullptr;
        }
        if (k_descale_.has_value()) {
            auto k_descale = k_descale_.value();
            CHECK_DEVICE(k_descale);
            CHECK_SHAPE(k_descale, batch_size, num_heads_k);
            params.k_descale_ptr = k_descale.data_ptr<float>();
            params.k_descale_batch_stride = k_descale.stride(0);
            params.k_descale_head_stride = k_descale.stride(1);
        } else {
            params.k_descale_ptr = nullptr;
        }
        if (v_descale_.has_value()) {
            auto v_descale = v_descale_.value();
            CHECK_DEVICE(v_descale);
            CHECK_SHAPE(v_descale, batch_size, num_heads_k);
            params.v_descale_ptr = v_descale.data_ptr<float>();
            params.v_descale_batch_stride = v_descale.stride(0);
            params.v_descale_head_stride = v_descale.stride(1);
        } else {
            params.v_descale_ptr = nullptr;
        }
    }

    #ifdef FLASHATTENTION_DISABLE_LOCAL
    TORCH_CHECK(!params.is_local, "This flash attention build does not support local attention.");
    #endif
    #ifdef FLASHATTENTION_DISABLE_SOFTCAP
    TORCH_CHECK(params.softcap == 0.0, "This flash attention build does not support tanh softcapping.");
    #endif
    #ifdef FLASHATTENTION_DISABLE_SPLIT
    TORCH_CHECK(params.num_splits == 1, "This flash attention build does not support splits.");
    #endif
    #ifdef FLASHATTENTION_DISABLE_PACKGQA
    TORCH_CHECK(!params.pack_gqa || params.arch < 90 || (params.page_table && !params.pagedkv_tma) || params.num_splits > 1, "This flash attention build does not support pack_gqa.");
    #endif
    #ifdef FLASHATTENTION_DISABLE_PAGEDKV
    TORCH_CHECK(!(params.page_table && !params.pagedkv_tma), "This flash attention build does not support paged KV.");
    #endif
    #ifdef FLASHATTENTION_DISABLE_APPENDKV
    TORCH_CHECK(!k_new_.has_value(), "This flash attention build does not support appending KV.");
    #endif

#ifdef USE_PPU
#ifndef FA3_HLLM_BUILD
    // coredump in hllm env, not used currently
    // we can dump UT cases by export PPU_LIB_SHOW_PARAMS=1
    ppu::fmha::FmhaProfParam fmha_prof_params;
    if (ppu::fmha::ProfilingInterface::Instance().get_op_info()){
        bool is_fixed_seqs = (total_q == batch_size * seqlen_q && k.size(0) == batch_size * seqlen_k);
        fmha_prof_params.set_flash_attn_params(
            true/*dir*/, params.is_bf16/*data_type*/,
            params.is_causal/*custom_mask*/, params.b/*batch_size*/,
            num_heads, /* new_heads_q*/
            num_heads_k,
            params.d/*head_dim*/, params.dv/*head_dim_value*/,
            seqlen_q, /* seqlen_q */
            params.seqlen_k/*seqlen_k*/,
            params.p_dropout/*dropout*/, params.scale_softmax/*scale*/,
            params.window_size_left, /*window_size_left*/
            params.window_size_right,/*window_size_right*/
            is_fixed_seqs/*is_fixed_seqs**/,
            false/*alibi*/,
            params.softcap, paged_KV, num_pages, page_size,
            cu_seqlens_q_, cu_seqlens_k_, seqused_k_
        );
    }
    ppu::fmha::ProfilingInterface::Instance().instrument(true, fmha_prof_params);
#endif // FA3_HLLM_BUILD
#endif
    if (total_q > 0 && (total_k + params.total_knew) > 0 && num_heads_k > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        bool launched = false;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && !defined(FA3_HLLM_BUILD)
        if (can_union && run_qsa_union_supported(params)) {
            int const requests = qsa_query_loc_ ? int(qsa_query_loc_->numel() - 1)
                : (params.seqlen_q == 1 ? 1 : params.b);
            int32_t const* loc = qsa_query_loc_ ? qsa_query_loc_->data_ptr<int32_t>()
                : (params.seqlen_q == 1 ? nullptr : params.cu_seqlens_q);
            flash::QsaUnionWorkspaceLayout layout(params, requests);
            auto workspace = at::empty({layout.elements()}, page_table.options().dtype(at::kByte));
            run_qsa_union_pipeline(params, loc, requests, workspace.data_ptr(), layout, stream);
            launched = true;
        }
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && defined(FLASHATTENTION_DISABLE_SM90) && !defined(FLASHATTENTION_DISABLE_SPLIT) && !defined(FA3_HLLM_BUILD)
        launched = launched || (num_splits <= 0 && run_qsa_sm80_split_tail(params, softmax_lse, stream));
#endif
#ifdef FLASHATTENTION_HAS_D256_FWD
        // The four-team single-tile grid cannot honor a reduced CU budget.
        // Its unpacked layout takes precedence over automatic PackGQA selection.
        if (!launched && flash::is_d256_training_fwd_shape(params)
                && sm_margin == 0 && !pack_gqa_.value_or(false)) {
            launched = try_d256_training_fwd(params, stream);
        }
#endif
        if (!launched) {
            if (defer_d256_batch_scheduler_zero) { tile_count_semaphore.zero_(); }
            run_mha_fwd(params, stream);
        }
        if (params.num_splits > 1) {
            if (out_type == at::ScalarType::BFloat16) {
                // Since we want output in BF16. Otherwise fwd_combine will output to FP16
                params.is_bf16 = true;
            }
            // Unless there's seqused_q, for the purpose of attn_combine, we can just treat it as batch=1
            // and seqlen = total_q, and don't need to dispatch to Varlen there.
            // However, with dynamic split, each row needs to know which batch it belongs to
            // to read the number of splits, so we just use the varlen version of combine kernel.
            // if (is_varlen_q && !seqused_q_.has_value()) {
            // if (is_varlen_q) {
            //     params.b = 1;
            //     params.seqlen_q = total_q;
            // }
            // This will zero out the semaphore if needed
            run_mha_fwd_combine(params, stream, true /*enable_pdl*/, dynamic_decode);
        } else if (scheduler_needs_semaphore && params.skip_scheduler_metadata_computation && !using_prepared_plan) {
            // need to zero out the semaphore in this case
            tile_count_semaphore.index({torch::indexing::Slice(0, 1)}).zero_();
        }
    } else if (total_q > 0 && num_heads_k > 0) {
        // If seqlen_k == 0, then we have an empty tensor. We need to set the output to 0.
        out.zero_();
        softmax_lse.fill_(std::numeric_limits<float>::infinity());
    }

#ifdef USE_PPU
#ifndef FA3_HLLM_BUILD
    ppu::fmha::ProfilingInterface::Instance().instrument(false, fmha_prof_params);
#endif // FA3_HLLM_BUILD
#endif
    // return {out, softmax_lse};
    if (out_.has_value() && !out.is_same(*out_)) { out = out_->copy_(out); }
    return {out, softmax_lse, out_accum, softmax_lse_accum};
}

#ifdef FLASHATTENTION_DISABLE_BACKWARD
void run_mha_bwd(Flash_bwd_params &params, hggcStream_t stream) {
    TORCH_CHECK(false, "Flash-Attention was built with backward disabled");
}
#else
template <int Arch, bool Has_softcap>
void run_mha_bwd_constexpr(Flash_bwd_params &params, hggcStream_t stream) {
    if (!params.is_bf16) {
        #ifndef FLASHATTENTION_DISABLE_FP16
        #ifndef FLASHATTENTION_DISABLE_HDIM64
        if (params.d_rounded == 64) { return run_mha_bwd_<Arch, cutlass::half_t, 64, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM96
        if (params.d_rounded == 96) { return run_mha_bwd_<Arch, cutlass::half_t, 96, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM128
        if (params.d_rounded == 128) { return run_mha_bwd_<Arch, cutlass::half_t, 128, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM192
        if (params.d_rounded == 192) { return run_mha_bwd_<Arch, cutlass::half_t, 192, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM256
        if (params.d_rounded == 256) { return run_mha_bwd_<Arch, cutlass::half_t, 256, Has_softcap>(params, stream); }
        #endif
        #else
        TORCH_CHECK(false, "This flash attention build does not support FP16.");
        #endif
    } else {
        #ifndef FLASHATTENTION_DISABLE_HDIM64
        if (params.d_rounded == 64) { return run_mha_bwd_<Arch, cutlass::bfloat16_t, 64, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM96
        if (params.d_rounded == 96) { return run_mha_bwd_<Arch, cutlass::bfloat16_t, 96, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM128
        if (params.d_rounded == 128) { return run_mha_bwd_<Arch, cutlass::bfloat16_t, 128, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM192
        if (params.d_rounded == 192) { return run_mha_bwd_<Arch, cutlass::bfloat16_t, 192, Has_softcap>(params, stream); }
        #endif
        #ifndef FLASHATTENTION_DISABLE_HDIM256
        if (params.d_rounded == 256) { return run_mha_bwd_<Arch, cutlass::bfloat16_t, 256, Has_softcap>(params, stream); }
        #endif
    }
}

void run_mha_bwd(Flash_bwd_params &params, hggcStream_t stream) {
        // FP16_SWITCH(!params.is_bf16, [&] {
        //     HEADDIM_SWITCH(params.d, [&] {
        //         run_mha_bwd_<elem_type, kHeadDim>(params, stream);
        //     });
        // });
    ARCH_SWITCH(params.arch, Arch, [&] {
        SOFTCAP_SWITCH(params.softcap > 0.f, Has_softcap, [&] {
            run_mha_bwd_constexpr<Arch, Has_softcap>(params, stream);
        });
    });
}
#endif


// b: batch_size
// s_q: seqlen_q
// s_k: seqlen_k
// h: num_heads
// h_k: num_heads_k
// d: head_size
using MhaBwdResult = std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor,
                                at::Tensor, at::Tensor, at::Tensor, at::Tensor>;

// Only the public operator can return a gradient allocated by the callee.
template <bool Autograd>
using BwdGrad = std::conditional_t<Autograd, at::Tensor, std::optional<at::Tensor>>;

template <bool Autograd>
std::conditional_t<Autograd, at::Tensor, MhaBwdResult> mha_bwd(
    at::Tensor dout,  // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    at::Tensor q,     // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    at::Tensor k,     // (b, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k
    at::Tensor v,     // (b, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k
    at::Tensor out,   // (b, s_q, h, dv) or (total_q, h, dv) if there is cu_seqlens_q
    at::Tensor softmax_lse,    // (b, h, s_q) or (h, total_q) if there is cu_seqlens_q
    BwdGrad<Autograd> dq_,   // (b, s_q, h, d) or (total_q, h, d) if there is cu_seqlens_q
    BwdGrad<Autograd> dk_,   // (b, s_k, h_k, d) or (total_k, h_k, d) if there is cu_seqlens_k
    BwdGrad<Autograd> dv_,   // (b, s_k, h_k, dv) or (total_k, h_k, dv) if there is cu_seqlens_k
    std::optional<at::Tensor> cu_seqlens_q_,   // b+1
    std::optional<at::Tensor> cu_seqlens_k_,   // b+1
    std::optional<at::Tensor> seqused_q_, // b. If given, only this many elements of each batch element's queries and outputs are used.
    std::optional<at::Tensor> seqused_k_, // b. If given, only this many elements of each batch element's keys are used.
    std::optional<int64_t> max_seqlen_q_,
    std::optional<int64_t> max_seqlen_k_,
    std::optional<double> softmax_scale_,
    bool is_causal,
    int64_t window_size_left,
    int64_t window_size_right,
    double softcap,
    bool deterministic,
    int64_t sm_margin
) {

    #ifdef FLASHATTENTION_DISABLE_BACKWARD
        TORCH_CHECK(false, "This flash attention build does not support backward.");
    #endif

    CHECK_DEVICE(q);
    // Select Q's device before reading its properties and launching the kernel.
    at::cuda::CUDAGuard device_guard{q.device()};
    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm8x = dprops->major >= 8;
    TORCH_CHECK(is_sm8x, "FlashAttention only supports Ampere GPUs or newer.");

    auto q_type = q.dtype();
    TORCH_CHECK(q_type == torch::kFloat16 || q_type == torch::kBFloat16,
                "FlashAttention only support fp16 and bf16 data type");
    TORCH_CHECK(k.dtype() == q_type, "query and key must have the same dtype");
    TORCH_CHECK(v.dtype() == q_type, "query and value must have the same dtype");
    TORCH_CHECK(out.dtype() == q_type, "query and out must have the same dtype");
    TORCH_CHECK(dout.dtype() == q_type, "query and dout must have the same dtype");

    CHECK_DEVICE(k); CHECK_DEVICE(v);
    CHECK_DEVICE(out); CHECK_DEVICE(dout); CHECK_DEVICE(softmax_lse);

    TORCH_CHECK(q.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(k.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(v.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(out.stride(-1) == 1, "out tensor must have contiguous last dimension");
    TORCH_CHECK(dout.stride(-1) == 1, "dout tensor must have contiguous last dimension");

    at::Tensor cu_seqlens_q;
    bool const is_varlen_q = cu_seqlens_q_.has_value();
    if (is_varlen_q) {
        cu_seqlens_q = cu_seqlens_q_.value();
        CHECK_DEVICE(cu_seqlens_q); CHECK_CONTIGUOUS(cu_seqlens_q);
        TORCH_CHECK(cu_seqlens_q.dtype() == torch::kInt32, "cu_seqlens_q must have dtype torch.int32");
        TORCH_CHECK(max_seqlen_q_.has_value(), "max_seqlen_q must be provided if cu_seqlens_q is provided");
    }
    at::Tensor cu_seqlens_k;
    bool const is_varlen_k = cu_seqlens_k_.has_value();
    if (is_varlen_k) {
        cu_seqlens_k = cu_seqlens_k_.value();
        CHECK_DEVICE(cu_seqlens_k); CHECK_CONTIGUOUS(cu_seqlens_k);
        TORCH_CHECK(cu_seqlens_k.dtype() == torch::kInt32, "cu_seqlens_k must have dtype torch.int32");
        TORCH_CHECK(max_seqlen_k_.has_value(), "max_seqlen_k must be provided if cu_seqlens_k is provided");
    }
    // This is what we will template on
    bool const is_varlen = is_varlen_q || is_varlen_k || seqused_q_.has_value() || seqused_k_.has_value();
    #ifdef FLASHATTENTION_DISABLE_VARLEN
        TORCH_CHECK(!is_varlen, "This flash attention build does not support varlen.");
    #endif

    auto const sizes = q.sizes();
    int const batch_size = !is_varlen_q ? sizes[0] : cu_seqlens_q.size(0) - 1;
    int const seqlen_q = !is_varlen_q ? sizes[1] : max_seqlen_q_.value();
    int const total_q = !is_varlen_q ? batch_size * sizes[1] : sizes[0];
    int const num_heads = q.size(-2);
    int const head_size = q.size(-1);
    int const head_size_v = v.size(-1);
    int const seqlen_k = !is_varlen_k ? k.size(1) : max_seqlen_k_.value();
    int const total_k = !is_varlen_k ? batch_size * k.size(1) : k.size(0);
    int const num_heads_k = k.size(-2);
    TORCH_CHECK(head_size % 8 == 0, "head_size should be a multiple of 8");
    TORCH_CHECK(head_size_v % 8 == 0, "head_size_v should be a multiple of 8");
    int const max_headdim = get_max_headdim();
    TORCH_CHECK(std::max(head_size, head_size_v) <= max_headdim, "FlashAttention forward only supports head dimension at most " + std::to_string(max_headdim));
    TORCH_CHECK(num_heads > 0 && num_heads_k > 0, "Backward requires positive query and key/value head counts");
    TORCH_CHECK(num_heads % num_heads_k == 0, "Number of heads in key/value must divide number of heads in query");
    double softmax_scale = 1.0 / sqrt(double(head_size));
    if (softmax_scale_.has_value()) {
        softmax_scale = softmax_scale_.value();
    }

    // This needs to go before kBlockM & kBlockN since we rely on the correct window_size and is_causal to set kBlockM
    if (window_size_left >= seqlen_k - 1) { window_size_left = -1; }
    if (window_size_right >= seqlen_q - 1) { window_size_right = -1; }
    if (is_causal) { window_size_right = 0; }
    // There's a case where is_causal=false, window_size=(-1, 0). Then set_params_bprop will set params.is_causal=true.
    // If we don't have is_causal here matching params.is_causal, we might get the wrong kBlockM (and cause IMA).
    is_causal = window_size_left < 0 && window_size_right == 0;

    int const arch = dprops->major * 10 + dprops->minor;
    int const head_size_rounded = round_up_headdim(std::max(head_size, head_size_v));
    int const head_size_v_rounded = head_size_rounded;
#ifdef USE_PPU
    // Very important that these match the kernel configs.  run_mha_bwd_hdim* in
    // flash_bwd_launch_template.h dispatches exactly one tile per (headdim, Arch) branch,
    // and the rounded seqlens below size dq_accum / dk_accum / dv_accum / softmax_d /
    // softmax_lse_log2.  If a value here is smaller than the tile the kernel actually uses,
    // the kernel writes past the end of one head's slice into the next one: dQ breaks when
    // kBlockM is stale, dK/dV (GQA only, they are the ones going through the accum buffers)
    // break when kBlockN is stale.  Rounding to a *larger* value is not a safe fallback
    // either unless it is a multiple of the real tile, e.g. round_multiple(203, 128) = 256
    // is smaller than round_multiple(203, 96) = 288.  So mirror the kernel exactly:
    //   headdim   Arch == 80 (M,N)   Arch >= 89 (M,N)
    //       64       64, 128            64, 128   (softcap: 128, 64)
    //       96       64, 128            64, 128
    //      128       64, 128            64, 128   (Arch == 80 softcap: 64, 96)
    //      192       64,  64           128, 128
    //      256       64,  64            64, 128
    // The Arch >= 89 hdim128 / hdim256 tiles (kBlockN == 128) turn on the CVT + swizzled smem load
    // path, which always reads kHeadDim (== head_size_rounded) columns per row and is therefore only
    // valid when the real headdim of Q/K and of dO/V both equal head_size_rounded.  When they don't
    // (e.g. head_size 64 with head_size_v 256), run_mha_bwd_hdim128 / run_mha_bwd_hdim256 fall back
    // at runtime to the Arch == 80 tile, so mirror that fallback here too.
    bool const is_arch80 = arch == 80;
    bool const use_cvt_tiles = !is_arch80 && head_size == head_size_rounded && head_size_v == head_size_rounded;
    bool const has_softcap = softcap > 0.0;
    int const kBlockM = head_size_rounded <= 64 ? (has_softcap ? 128 : 64)
        : (head_size_rounded <= 128 ? 64
           : (head_size_rounded <= 192 ? (is_arch80 ? 64 : 128) : 64));
    int const kBlockN = head_size_rounded <= 64 ? (has_softcap ? 64 : 128)
        : (head_size_rounded <= 96 ? 128
           : (head_size_rounded <= 128 ? (((is_arch80 && !has_softcap) || use_cvt_tiles) ? 128 : 96)
              : (head_size_rounded <= 192 ? (is_arch80 ? 64 : 128)
                 : (use_cvt_tiles ? 128 : 64))));
    // One dispatch per (headdim, arch), so the semaphore block counts use the same tiles.
    int const kBlockM_min = kBlockM;
    int const kBlockN_min = kBlockN;
#else
    // Very important that these match the kernel configs
    bool const is_local = (window_size_left >= 0 || window_size_right >= 0) && !is_causal;
    int const kBlockM_sm90 = head_size_rounded <= 64 ? (is_causal && softcap > 0.0 ? 96 : 128)
        : (head_size_rounded <= 96 ? 64
           : (head_size_rounded <= 128 ? (is_causal || is_local || softcap > 0.0 ? 64 : 80)
              : 64));
    int const kBlockM_sm80 = head_size_rounded <= 64 ? 128 : 64;
    int const kBlockM_sm86 = head_size_rounded <= 192 ? 64 : 32;
    int const kBlockM = arch >= 90 ? kBlockM_sm90 : (arch == 86 || arch == 89 ? kBlockM_sm86 : kBlockM_sm80);
    int const kBlockN_sm90 = head_size_rounded <= 128
        ? 128
        : (head_size_rounded <= 192 ? 96 : 80);
    int const kBlockN_sm80 = head_size_rounded <= 128
        ? 128
        : (head_size_rounded <= 192 ? 80 : 64);
    int const kBlockN_sm86 = head_size_rounded <= 64 ? 128
        : (head_size_rounded <= 96 ? 128
           : (head_size_rounded <= 128 ? 96
              : (head_size_rounded <= 192 ? 64 : 64)));
    int const kBlockN = arch >= 90 ? kBlockN_sm90 : (arch == 86 || arch == 89 ? kBlockN_sm86 : kBlockN_sm80);
#endif
    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    int const seqlen_q_rounded = round_multiple(seqlen_q, kBlockM);
    int const seqlen_k_rounded = round_multiple(seqlen_k, kBlockN);
    int const total_q_padded_rounded = round_multiple(total_q + batch_size * kBlockM, kBlockM);
    int const total_k_padded_rounded = round_multiple(total_k + batch_size * kBlockN, kBlockN);

    if (!is_varlen_q) {
        CHECK_SHAPE(q, batch_size, seqlen_q, num_heads, head_size);
        CHECK_SHAPE(out, batch_size, seqlen_q, num_heads, head_size_v);
        CHECK_SHAPE(dout, batch_size, seqlen_q, num_heads, head_size_v);
    } else {
        CHECK_SHAPE(q, total_q, num_heads, head_size);
        CHECK_SHAPE(out, total_q, num_heads, head_size_v);
        CHECK_SHAPE(dout, total_q, num_heads, head_size_v);
        CHECK_SHAPE(cu_seqlens_q, batch_size + 1);
    }
    if (!is_varlen_k) {
        CHECK_SHAPE(k, batch_size, seqlen_k, num_heads_k, head_size);
        CHECK_SHAPE(v, batch_size, seqlen_k, num_heads_k, head_size_v);
    } else {
        CHECK_SHAPE(k, total_k, num_heads_k, head_size);
        CHECK_SHAPE(v, total_k, num_heads_k, head_size_v);
        CHECK_SHAPE(cu_seqlens_k, batch_size + 1);
    }

    if (seqused_q_.has_value()){
        auto seqused_q = seqused_q_.value();
        TORCH_CHECK(seqused_q.dtype() == torch::kInt32, "seqused_q must have dtype int32");
        CHECK_DEVICE(seqused_q); CHECK_CONTIGUOUS(seqused_q);
        CHECK_SHAPE(seqused_q, batch_size);
    }
    if (seqused_k_.has_value()){
        auto seqused_k = seqused_k_.value();
        TORCH_CHECK(seqused_k.dtype() == torch::kInt32, "seqused_k must have dtype int32");
        CHECK_DEVICE(seqused_k); CHECK_CONTIGUOUS(seqused_k);
        CHECK_SHAPE(seqused_k, batch_size);
    }

    auto gradient = [](BwdGrad<Autograd> const& buffer) {
        if constexpr (Autograd) {
            TORCH_CHECK(buffer.defined(), "_bwd_autograd requires dq, dk and dv");
            return buffer;
        } else {
            return buffer.value_or(at::Tensor{});
        }
    };
    at::Tensor dq = gradient(dq_), dk = gradient(dk_), dv = gradient(dv_);
    if (dq.defined()) {
        TORCH_CHECK(dq.dtype() == q_type, "dq must have the same dtype as q");
        CHECK_DEVICE(dq);
        TORCH_CHECK(dq.stride(-1) == 1, "dq must have contiguous last dimension");
        if (!is_varlen_q) {
            CHECK_SHAPE(dq, batch_size, seqlen_q, num_heads, head_size);
        } else {
            CHECK_SHAPE(dq, total_q, num_heads, head_size);
        }
    } else {
        dq = torch::empty_like(q);
    }
    if (dk.defined()) {
        TORCH_CHECK(dk.dtype() == q_type, "dk must have the same dtype as q");
        CHECK_DEVICE(dk);
        TORCH_CHECK(dk.stride(-1) == 1, "dk must have contiguous last dimension");
        if (!is_varlen_k) {
            CHECK_SHAPE(dk, batch_size, seqlen_k, num_heads_k, head_size);
        } else {
            CHECK_SHAPE(dk, total_k, num_heads_k, head_size);
        }
    } else {
        dk = torch::empty_like(k);
    }
    if (dv.defined()) {
        TORCH_CHECK(dv.dtype() == q_type, "dv must have the same dtype as q");
        CHECK_DEVICE(dv);
        TORCH_CHECK(dv.stride(-1) == 1, "dv must have contiguous last dimension");
        if (!is_varlen_k) {
            CHECK_SHAPE(dv, batch_size, seqlen_k, num_heads_k, head_size_v);
        } else {
            CHECK_SHAPE(dv, total_k, num_heads_k, head_size_v);
        }
    } else {
        dv = torch::empty_like(v);
    }

    auto opts = q.options();
    // PPU/AIU: Pad Q, dO, K, V tensors to prevent OOB gmem reads.
    // The CVT_LAYOUT path uses 8*64 tile as an atomic AIU operator(whose boundary desc is not set),
    // When seqlen is not divisible by kBlockM/kBlockN, the last tile reads past
    // the end of the tensor, causing IMA. Padding ensures OOB reads land in
    // valid (allocated) memory.
    // Only enable on sm89 with hdim128/256 and when the CVT tiles are actually used (see
    // use_cvt_tiles above): with a mismatched headdim the kernel falls back to a CVT-off tile,
    // which has a proper boundary desc and needs no padding.

    // A phase covers a divisor of one KV group. This keeps every pass the
    // same size, including the last, without dummy heads or padded gradients.
    int const heads_per_kv = num_heads / num_heads_k;
    int d256_phase_heads = std::min(heads_per_kv, is_causal ? 4 : 2);
    // Compatibility only. The original deterministic multi-plane reduction
    // used a smaller budget. Changing its stripe boundaries changes FP32 sums.
    // Neither the grouped kernel nor the pipelined kernel limits head counts.
    bool const legacy_partition_budget = deterministic && num_heads == 16 && num_heads_k == 2;
    // Express scratch in FP32 rows. A packed pass needs a dQ plane and two
    // KV planes per active head. Unpadded THD saves the BF16 copies of Q,
    // dO, K and V. The regular MHA path has no FP32 KV accumulators.
    int64_t const batched_rows = int64_t(num_heads) * total_q_padded_rounded
        + (num_heads == num_heads_k ? 0 : 2LL * num_heads_k * total_k_padded_rounded);
    int64_t const saved_rows = is_varlen_q
        ? int64_t(num_heads) * total_q + int64_t(num_heads_k) * total_k : 0;
    int64_t const available_rows = batched_rows + saved_rows;
    int64_t const rows_per_head = total_q_padded_rounded + 2LL * total_k_padded_rounded;
    while (d256_phase_heads > 1 && (heads_per_kv % d256_phase_heads != 0
            || d256_phase_heads * rows_per_head > available_rows)) {
        --d256_phase_heads;
    }
    int64_t const min_pack_rows = d256_phase_heads * rows_per_head;
    constexpr int d256_fixed_batched_phased_min_seqlen = 8192;
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    bool const d256_shared_pack = is_varlen_q && is_varlen_k && batch_size > 1 && batch_size <= 8
        && seqlen_q >= d256_fixed_batched_phased_min_seqlen && seqlen_q == seqlen_k
        && cu_seqlens_q.data_ptr() == cu_seqlens_k.data_ptr();
    bool const d256_full_pack = d256_shared_pack && deterministic && min_pack_rows <= available_rows
        && window_size_left < 0 && window_size_right < 0;
    // The ordered dQ reduction uses a shared Q/K timeline. Equal buffer sizes
    // do not imply equal live lengths.
    bool const d256_single_sequence = batch_size == 1 && total_q == total_k
        && total_q == seqlen_q && total_k == seqlen_k
        && (is_varlen_q
            ? is_varlen_k && (!deterministic || cu_seqlens_q.data_ptr() == cu_seqlens_k.data_ptr())
            : sm_margin == 0);
    // A single THD pair with separate offsets used the padded, plain-load
    // mainloop. Pipeline that same reduction without assuming equal lengths.
    bool const d256_ordered_single = deterministic && batch_size == 1 && is_varlen_q && is_varlen_k
        && cu_seqlens_q.data_ptr() != cu_seqlens_k.data_ptr();
    bool const d256_batch = batch_size > 1 && (is_varlen_q || sm_margin == 0)
        && (!deterministic || int64_t(batch_size) * num_heads * (seqlen_k_rounded / kBlockN) <= INT_MAX);
    // Check the two-stage tile budget before choosing its workspace layout.
    bool const d256_training_shape = Autograd && arch == 89 && q_type == torch::kBFloat16
        && std::max(dprops->sharedMemPerBlock, dprops->sharedMemPerBlockOptin) >= 256 * 1024
        && head_size == 256 && head_size_v == 256
        && is_varlen_q == is_varlen_k && !seqused_q_.has_value() && !seqused_k_.has_value()
        && (d256_single_sequence || d256_batch || d256_ordered_single)
        && total_q > 0 && total_k > 0 && (is_causal || d256_full_pack) && softcap == 0.0;
    const auto aligned_contiguous = [](at::Tensor const& tensor) {
        // Contiguous views can have a storage offset that breaks vector-load alignment.
        return tensor.is_contiguous() && reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0;
    };
    bool const d256_aligned_inputs = d256_training_shape && aligned_contiguous(q) && aligned_contiguous(k)
        && aligned_contiguous(v) && aligned_contiguous(dout) && aligned_contiguous(out);
    bool const d256_training = d256_training_shape && ((is_varlen_q && d256_single_sequence) ||
        (d256_aligned_inputs && aligned_contiguous(dq) && aligned_contiguous(dk) && aligned_contiguous(dv)));
    // The ordered single-sequence kernel also bounds each AIU descriptor
    // by its own live Q or KV length. It needs neither a padded tail nor
    // copies of the five input tensors. Keep its independent dQ ordering.
    bool const unpadded_d256 = d256_training && d256_aligned_inputs;
#else
    constexpr bool d256_ordered_single = false;
    constexpr bool d256_training = false;
    constexpr bool d256_shared_pack = false;
    constexpr bool d256_aligned_inputs = false;
    constexpr bool unpadded_d256 = false;
#endif
#if defined(USE_PPU) && USE_AIU
    bool const enable_bwd_seqlen_padding = !unpadded_d256 && arch == 89 && use_cvt_tiles && head_size_rounded == 256;
    if (enable_bwd_seqlen_padding && total_q > 0) {
        if (is_varlen_q) {
            int const total_q_padded = total_q + kBlockM;
            at::Tensor q_padded = torch::zeros({total_q_padded, num_heads, head_size}, opts);
            q_padded.narrow(0, 0, total_q).copy_(q);
            q = q_padded;
            at::Tensor dout_padded = torch::zeros({total_q_padded, num_heads, head_size_v}, opts);
            dout_padded.narrow(0, 0, total_q).copy_(dout);
            dout = dout_padded;
            at::Tensor out_padded = torch::zeros({total_q_padded, num_heads, head_size_v}, opts);
            out_padded.narrow(0, 0, total_q).copy_(out);
            out = out_padded;
        } else if (seqlen_q % kBlockM != 0) {
            int const seqlen_q_padded = seqlen_q + kBlockM;
            at::Tensor q_padded = torch::zeros({batch_size, seqlen_q_padded, num_heads, head_size}, opts);
            q_padded.narrow(1, 0, seqlen_q).copy_(q);
            q = q_padded;
            at::Tensor dout_padded = torch::zeros({batch_size, seqlen_q_padded, num_heads, head_size_v}, opts);
            dout_padded.narrow(1, 0, seqlen_q).copy_(dout);
            dout = dout_padded;
            at::Tensor out_padded = torch::zeros({batch_size, seqlen_q_padded, num_heads, head_size_v}, opts);
            out_padded.narrow(1, 0, seqlen_q).copy_(out);
            out = out_padded;
        } else if (head_size == 256 && q_type == torch::kBFloat16 && deterministic
                   && !is_causal && (window_size_left >= 0 || window_size_right >= 0)
                   && (reinterpret_cast<uintptr_t>(dout.data_ptr()) % 16 != 0
                       || dout.stride(-2) % 8 || dout.stride(-3) % 8 || (batch_size > 1 && dout.stride(0) % 8))) {
            // Full tiles read dO in 16-byte vectors. A contiguous view can
            // still have an unaligned storage offset.
            dout = dout.clone(at::MemoryFormat::Contiguous);
        }
    }
    if (enable_bwd_seqlen_padding && total_k > 0) {
        if (is_varlen_k) {
            int const total_k_padded = total_k + kBlockN;
            at::Tensor k_padded = torch::zeros({total_k_padded, num_heads_k, head_size}, opts);
            k_padded.narrow(0, 0, total_k).copy_(k);
            k = k_padded;
            at::Tensor v_padded = torch::zeros({total_k_padded, num_heads_k, head_size_v}, opts);
            v_padded.narrow(0, 0, total_k).copy_(v);
            v = v_padded;
        } else if (seqlen_k % kBlockN != 0) {
            int const seqlen_k_padded = seqlen_k + kBlockN;
            at::Tensor k_padded = torch::zeros({batch_size, seqlen_k_padded, num_heads_k, head_size}, opts);
            k_padded.narrow(1, 0, seqlen_k).copy_(k);
            k = k_padded;
            at::Tensor v_padded = torch::zeros({batch_size, seqlen_k_padded, num_heads_k, head_size_v}, opts);
            v_padded.narrow(1, 0, seqlen_k).copy_(v);
            v = v_padded;
        }
    }
#endif
    // The kernels only write the used prefixes.
    if (seqused_q_.has_value()) { dq.zero_(); }
    if (seqused_k_.has_value()) {
        dk.zero_();
        dv.zero_();
    }

    // Need softmax_d to have total_q_padded_rounded since we want its address to be aligned by 16/8 bytes for TMA / LDG.64
    at::Tensor softmax_d, softmax_lse_log2;
    if (!is_varlen) {
        // Need softmax_d to have seqlen_q_rounded since we want its address to be aligned by 16/8 bytes for TMA / LDG.64
        softmax_d = torch::empty({batch_size, num_heads, seqlen_q_rounded}, opts.dtype(at::kFloat));
        softmax_lse_log2 = torch::empty({batch_size, num_heads, seqlen_q_rounded}, opts.dtype(at::kFloat));
    } else {
        softmax_d = torch::empty({num_heads, total_q_padded_rounded}, opts.dtype(at::kFloat));
        softmax_lse_log2 = torch::empty({num_heads, total_q_padded_rounded}, opts.dtype(at::kFloat));
    }
    at::Tensor dq_accum, dk_accum, dv_accum;
    // Batched sequences and short dense sequences use one set of FP32
    // accumulators with the pipelined tile's ordered semaphores.
    constexpr int d256_fixed_short_max_seqlen = 4096;
    constexpr int d256_partitions = 9;
    // Size the Q stripes independently of dispatch. A two-sequence pack cannot
    // amortize a full set of ordered planes, but can reuse them across stripes.
    int64_t const packed_phase_rows = int64_t(d256_partitions * d256_phase_heads) * seqlen_q_rounded
        + int64_t(2 * (d256_phase_heads + 1)) * seqlen_k_rounded;
    // Keep the original partition boundaries for existing users. Other
    // packs can spend the padding savings on wider stripes within the peak.
    int64_t const packed_budget = legacy_partition_budget ? batched_rows : available_rows;
    bool const full_packed_phase = !is_causal || packed_phase_rows <= batched_rows;
    bool const phased_packed_d256 = d256_training && deterministic && d256_shared_pack
        && min_pack_rows <= available_rows
        && (full_packed_phase || (total_q >= d256_fixed_batched_phased_min_seqlen
            && dprops->multiProcessorCount - sm_margin >= batch_size * d256_phase_heads));
    // Preserve existing ordered sums. A new small single/dense group uses
    // the pipelined kernel when nine ordered planes would exceed its budget.
    bool const chunked_d256 = !is_varlen_q || !d256_aligned_inputs;
    int const chunk_capacity = round_multiple((seqlen_q + 3) / 4, kBlockN);
    int64_t const ordered_rows = int64_t(d256_partitions * d256_phase_heads)
        * (chunked_d256 ? chunk_capacity : seqlen_q_rounded)
        + 2LL * (d256_phase_heads + 1) * seqlen_k_rounded;
    bool const phased_d256 = phased_packed_d256 || (d256_training && deterministic && !d256_ordered_single
        && (legacy_partition_budget || ordered_rows <= batched_rows + (unpadded_d256 ? saved_rows : 0))
        && (batch_size == 1 ? seqlen_q > d256_fixed_short_max_seqlen
            : (!is_varlen_q && seqlen_q == seqlen_k && seqlen_q >= d256_fixed_batched_phased_min_seqlen)));
    int const m_blocks = (seqlen_q + kBlockM - 1) / kBlockM;
    int const n_blocks = (seqlen_k + kBlockN - 1) / kBlockN;
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    // The fused epilogue retains only intermediate KV sums. Public bwd
    // exposes the completed FP32 accumulators, so it needs the normal epilogue.
    bool const fused_local_kv = Autograd && arch == 89 && q_type == torch::kBFloat16 && !is_varlen
        && deterministic && softcap == 0.0 && batch_size == 1
        && (num_heads == 2 * num_heads_k || num_heads == 4 * num_heads_k)
        && head_size == 256 && head_size_v == 256 && seqlen_q == seqlen_k && seqlen_k > 0
        && !is_causal && (window_size_left >= 0 || window_size_right >= 0);
    bool const short_local_replay = fused_local_kv && Autograd && sm_margin == 0
        && num_heads == 2 && seqlen_k >= 1024 && n_blocks <= 16
        && window_size_left >= 0 && window_size_left <= 1024 && window_size_right == 0
        && n_blocks <= (window_size_left + kBlockM - 1) / kBlockM;
    bool const raw_local_dq = !short_local_replay && Autograd && arch == 89 && q_type == torch::kBFloat16 && !is_varlen
        && deterministic && softcap == 0.0 && sm_margin == 0 && !is_causal
        && batch_size == 1 && num_heads <= 2
        && (num_heads == num_heads_k || (fused_local_kv && seqlen_k <= 2048))
        && kBlockM == 64 && kBlockN == 128 && head_size == 256 && head_size_v == 256
        && seqlen_q == seqlen_k && seqlen_k >= 1024 && seqlen_k <= 8192
        && window_size_left >= 0 && window_size_right >= 0
        && int64_t(window_size_left) + window_size_right <= 512;
#else
    constexpr bool fused_local_kv = false;
    constexpr bool raw_local_dq = false;
    constexpr bool short_local_replay = false;
#endif
    at::Tensor joined_kv_workspace;
    uint8_t* joined_kv = nullptr;
    int64_t const kv_plane_bytes = int64_t(seqlen_k_rounded) * head_size_rounded * num_heads_k * sizeof(float);
    int64_t const kv_flag_bytes = int64_t(n_blocks) * num_heads_k * sizeof(int);
    int raw_dq_slots = 0;
    int const left_tiles = raw_local_dq ? (window_size_left + kBlockM - 1) / kBlockM : 0;
    int const right_tiles = raw_local_dq ? (window_size_right + kBlockM - 1) / kBlockM : 0;
    if (raw_local_dq) {
        raw_dq_slots = D256LocalDqWorkspace::raw_tail_slots_before(n_blocks, m_blocks, left_tiles, right_tiles);
        dq_accum = torch::empty({int64_t(m_blocks + raw_dq_slots) * num_heads * kBlockM * head_size}, opts.dtype(at::kFloat));
    } else if (!phased_d256 && !is_varlen) {
        dq_accum = torch::empty({batch_size, num_heads, seqlen_q_rounded * head_size_rounded}, opts.dtype(at::kFloat));
    } else if (!phased_d256) {
        dq_accum = torch::empty({num_heads, total_q_padded_rounded * head_size_rounded}, opts.dtype(at::kFloat));
    }
    if (fused_local_kv) {
        // A single wave of short two-head groups needs only two FP32 additions
        // per element. Otherwise, the first head initializes both tiles.
        joined_kv_workspace = raw_local_dq
            ? torch::zeros({2 * kv_plane_bytes}, opts.dtype(at::kByte))
            : torch::empty({2 * kv_plane_bytes + kv_flag_bytes}, opts.dtype(at::kByte));
        joined_kv = joined_kv_workspace.data_ptr<uint8_t>();
    } else if (num_heads_k != num_heads && !phased_d256) {  // MQA / GQA
        if (!is_varlen) {
            dk_accum = torch::zeros({batch_size, num_heads_k, seqlen_k_rounded * head_size_rounded}, opts.dtype(at::kFloat));
            dv_accum = torch::zeros({batch_size, num_heads_k, seqlen_k_rounded * head_size_v_rounded}, opts.dtype(at::kFloat));
        } else {
            dk_accum = torch::zeros({num_heads_k, total_k_padded_rounded, head_size_rounded}, opts.dtype(at::kFloat));
            dv_accum = torch::zeros({num_heads_k, total_k_padded_rounded, head_size_v_rounded}, opts.dtype(at::kFloat));
        }
    }

    Flash_bwd_params params;
    set_params_dgrad(params,
                     batch_size,
                     seqlen_q, seqlen_k,
                     seqlen_q_rounded, seqlen_k_rounded,
                     num_heads, num_heads_k,
                     head_size, head_size_rounded,
                     q, k, v, out,
                     dout, dq, dk, dv,
                     !is_varlen_q ? nullptr : cu_seqlens_q.data_ptr(),
                     !is_varlen_k ? nullptr : cu_seqlens_k.data_ptr(),
                     seqused_q_.has_value() ? seqused_q_.value().data_ptr() : nullptr,
                     seqused_k_.has_value() ? seqused_k_.value().data_ptr() : nullptr,
                     dq_accum.defined() ? dq_accum.data_ptr() : nullptr,
                     joined_kv ? joined_kv : (dk_accum.defined() ? dk_accum.data_ptr() : nullptr),
                     joined_kv ? joined_kv + kv_plane_bytes : (dv_accum.defined() ? dv_accum.data_ptr() : nullptr),
                     softmax_lse.data_ptr(),
                     softmax_d.data_ptr(),
                     /*p_dropout=*/0.f,
                     softmax_scale,
                     window_size_left,
                     window_size_right,
                     0,  // attention_chunk
                     softcap,
                     deterministic,
                     sm_margin);
    params.total_q = total_q;
    params.total_k = total_k;
    params.softmax_lse_log2_ptr = softmax_lse_log2.data_ptr();
    params.dv = head_size_v;
    params.dv_rounded = head_size_v_rounded;

    // auto tile_count_semaphore = (params.is_causal || params.is_local) ? torch::zeros({1}, opts.dtype(torch::kInt32)) : torch::empty({1}, opts.dtype(torch::kInt32));
    // params.tile_count_semaphore = tile_count_semaphore.data_ptr<int>();
    // Will be zero'ed out in the backward preprocess kernel
    bool const use_cursor = !d256_training && !is_varlen_q && !is_varlen_k && arch == 89 && params.is_bf16 && params.deterministic
        && !params.is_local && head_size_rounded == 256 && kBlockM == 64 && kBlockN == 128;
    at::Tensor dq_semaphore = use_cursor
        ? torch::zeros({int64_t(std::max(m_blocks, n_blocks)) * batch_size * num_heads}, opts.dtype(torch::kInt32))
        : torch::empty({m_blocks, batch_size, num_heads}, opts.dtype(torch::kInt32));
    params.dq_semaphore = dq_semaphore.data_ptr<int>();
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    at::Tensor local_dq_partials;
    if (raw_local_dq) {
        auto* const tails = dq_accum.data_ptr<float>() + int64_t(m_blocks) * num_heads * kBlockM * head_size;
        params.local_dq = {tails, D256LocalDqWorkspace::RawContributions, right_tiles, left_tiles, raw_dq_slots};
    } else if (Autograd && arch == 89 && q_type == torch::kBFloat16 && head_size == 256 && head_size_v == 256
        && params.is_local && deterministic && softcap == 0.0 && sm_margin == 0
        && !is_varlen && !seqused_q_.has_value() && !seqused_k_.has_value()
        && batch_size == 1 && num_heads <= 8 && seqlen_q == seqlen_k
        && seqlen_k >= 1024
        && window_size_left >= 0 && window_size_left <= 1024
        && window_size_right >= 0 && window_size_right <= 1024) {
        int const before = (window_size_right + kBlockM - 1) / kBlockM;
        int const crossing = before + (window_size_left + kBlockM - 1) / kBlockM;
        // A short two-head group fits on a single wave with one CTA per K tile.
        if (short_local_replay) {
            int const slots = D256LocalDqWorkspace::short_slots_before(n_blocks, m_blocks, crossing);
            local_dq_partials = torch::empty({int64_t(slots) * num_heads * kBlockM * head_size}, opts.dtype(at::kFloat));
            params.local_dq = {local_dq_partials.data_ptr<float>(), 0, before, crossing, slots};
        }
        // Wider overlaps are worth replaying only for smaller head groups.
        else if (seqlen_k >= 2048 && crossing > 0 && crossing <= 16 && n_blocks > crossing
            && (num_heads <= 4 || crossing <= 8)) {
            // For each pair of Q tiles crossing a boundary, the right stripe
            // contributes one more K tile than for the preceding pair.
            int const slots = ((crossing + 1) / 2) * (crossing / 2 + 1);
            constexpr int64_t max_partial_elements = (64 * 1024 * 1024) / sizeof(float);
            for (int shift = 2; shift <= 8; ++shift) {
                int const stripe_tiles = 1 << shift;
                // A Q tile can overlap at most one boundary.
                if (crossing > 2 * stripe_tiles) { continue; }
                int const boundaries = (n_blocks - 1) / stripe_tiles;
                if (boundaries == 0) { break; }
                int64_t const elements = int64_t(boundaries) * slots * num_heads * kBlockM * head_size;
                if (elements > max_partial_elements) { continue; }
                // With long narrow windows, sixteen independent stripes already
                // cover the ordered writes. Favor fewer boundary fragments.
                if (crossing <= 8 && n_blocks >= 128 && shift < 8
                    && int64_t(n_blocks) * num_heads >= 32 * stripe_tiles) { continue; }
                local_dq_partials = torch::empty({elements}, opts.dtype(at::kFloat));
                params.local_dq = {local_dq_partials.data_ptr<float>(), shift, before, crossing, slots};
                break;
            }
        }
    }
#endif
    at::Tensor dk_semaphore, dv_semaphore;
    params.d256_fused_local_kv = fused_local_kv;
    if (joined_kv) {
        if (!raw_local_dq) { params.dk_semaphore = reinterpret_cast<int*>(joined_kv + 2 * kv_plane_bytes); }
    } else if (num_heads_k != num_heads && params.deterministic && !phased_d256) {
        // The GQA epilogue waits for a counter that strictly increases in q-head-in-group order,
        // so these must start at zero. They also have to outlive this block because the kernel is
        // launched further below.
        dk_semaphore = torch::zeros({(seqlen_k + kBlockN - 1) / kBlockN, batch_size, num_heads_k}, opts.dtype(torch::kInt32));
        dv_semaphore = torch::zeros({(seqlen_k + kBlockN - 1) / kBlockN, batch_size, num_heads_k}, opts.dtype(torch::kInt32));
        params.dk_semaphore = dk_semaphore.data_ptr<int>();
        params.dv_semaphore = dv_semaphore.data_ptr<int>();
    }

    #ifdef FLASHATTENTION_DISABLE_LOCAL
    TORCH_CHECK(!params.is_local, "This flash attention build does not support local attention.");
    #endif
    #ifdef FLASHATTENTION_DISABLE_SOFTCAP
    TORCH_CHECK(params.softcap == 0.0, "This flash attention build does not support tanh softcapping.");
    #endif

    if (total_q > 0 && total_k > 0 && num_heads_k > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
        if (d256_training) {
            if (phased_d256) {
                constexpr int partitions = d256_partitions;
                int const pack_ctas = std::clamp(params.num_sm, 1, D256PackedBwdPlan::MaxCtas);
                bool const parallel_pack = phased_packed_d256 && (!is_causal || pack_ctas >= batch_size * d256_phase_heads);
                bool const serial_pack = phased_packed_d256 && !parallel_pack;
                bool const single_thd = is_varlen_q && !phased_packed_d256;
                int const q_rows = is_varlen_q && !serial_pack ? total_q_padded_rounded : seqlen_q_rounded;
                // A single THD sequence starts at row zero. Scratch needs no extra
                // tile for a later sequence, even though the stats retain their stride.
                int const dq_rows = single_thd ? seqlen_q_rounded : q_rows;
                int const k_rows = is_varlen_k && !serial_pack && !single_thd
                    ? total_k_padded_rounded : seqlen_k_rounded;
                int const lse_rows = is_varlen_q ? total_q : seqlen_q;
                // Limit dQ scratch when dense or when padding copies also occupy memory.
                bool const chunked = !phased_packed_d256 && chunked_d256;
                // A graph may declare a much larger maximum than the entire THD
                // buffer. Bound scratch without synchronizing on device offsets.
                int const q_limit = phased_packed_d256 ? std::min(total_q, seqlen_q) : seqlen_q;
                int chunk_rows = chunked ? chunk_capacity : seqlen_q;
                TORCH_INTERNAL_ASSERT(!chunked || chunk_rows >= partitions * kBlockN);
                int64_t const q_elements = int64_t(chunked ? chunk_rows : dq_rows) * head_size_rounded;
                int64_t const k_elements = int64_t(k_rows) * head_size_rounded;
                auto const fp32 = opts.dtype(at::kFloat);
                at::Tensor thd_chunks;
                if (chunked && is_varlen_q) {
                    // max_seqlen can exceed the live THD length, including in graph replay.
                    int const count = (seqlen_q - 1) / chunk_rows + 1;
                    thd_chunks = torch::empty({count, 2, 2}, opts.dtype(torch::kInt32));
                    prepare_d256_thd_chunks(thd_chunks.data_ptr<int>(), params.cu_seqlens_q,
                                            count, chunk_rows, stream);
                }
                // Reuse the same planes across all KV groups on this stream.
                int const query_heads = d256_phase_heads;
                int const key_blocks = (seqlen_k + kBlockN - 1) / kBlockN;
                int workspace_tiles = 0;
                at::Tensor plan_storage;
                D256PackedBwdPlan* pack_plan = nullptr;
                if (parallel_pack) {
                    int64_t workspace_rows = d256_packed_dq_workspace_rows(
                        total_q, q_limit, batch_size, query_heads, pack_ctas, is_causal);
                    // Reserve two allocator blocks for rounding. The planner
                    // always needs one plane per head before any CTA cuts.
                    constexpr int reserve_rows = (4 << 20) / (256 * sizeof(float));
                    int64_t const budget = std::max<int64_t>(int64_t(query_heads) * q_rows,
                        packed_budget - 2LL * query_heads * k_rows - reserve_rows);
                    if (!is_causal && !legacy_partition_budget) {
                        // Full attention cannot use causal stripes. The device planner
                        // skips a split if its additional plane would exceed scratch.
                        workspace_rows = std::min(workspace_rows, budget);
                    } else if (!full_packed_phase || (is_causal && !legacy_partition_budget)) {
                        if (workspace_rows > budget) {
                            // Each CTA boundary can add one more suffix to the first head group.
                            int const jobs = pack_ctas - 1 + query_heads;
                            int const rows_per_job = std::max<int>(kBlockN, budget / jobs / kBlockN * kBlockN);
                            int const chunks = (q_limit - 1) / rows_per_job + 1;
                            chunk_rows = round_multiple((q_limit - 1) / chunks + 1, kBlockN);
                            workspace_rows = std::min(budget, int64_t(pack_ctas - 1) * chunk_rows
                                + int64_t(query_heads) * std::min<int64_t>(q_rows, int64_t(batch_size) * chunk_rows));
                        }
                    }
                    workspace_tiles = workspace_rows / kBlockM;
                    dq_accum = torch::empty({workspace_rows * head_size_rounded}, fp32);
                    plan_storage = torch::empty({int64_t(sizeof(D256PackedBwdPlan))}, opts.dtype(at::kByte));
                    pack_plan = static_cast<D256PackedBwdPlan*>(plan_storage.data_ptr());
                    if (chunk_rows >= q_limit) {
                        prepare_d256_packed_bwd(pack_plan, params.cu_seqlens_k, batch_size, query_heads,
                            pack_ctas, is_causal, 0, m_blocks, workspace_tiles, stream);
                    }
                } else {
                    dq_accum = torch::empty({partitions, query_heads, q_elements}, fp32);
                }
                auto dq_initial = dq_accum;
                if (chunked) {
                    // The ordered workspace is tile-major. After the first
                    // partitions - 1 K tiles, every partition writes each Q
                    // tile before the FP32 reduction reads it.
                    int64_t const prefix_elements = int64_t(partitions - 1) * kBlockN * head_size_rounded;
                    dq_initial = dq_accum.view({-1}).narrow(
                        0, 0, partitions * query_heads * std::min(q_elements, prefix_elements));
                }
                auto dk_parts = torch::empty({query_heads, k_elements}, fp32);
                auto dv_parts = torch::empty_like(dk_parts);
                // Packed phases carry the ordered total in their first head's plane.
                auto dk_total = parallel_pack ? dk_parts[0] : torch::empty({k_elements}, fp32);
                auto dv_total = parallel_pack ? dv_parts[0] : torch::empty_like(dk_total);
                D256OrderedBwdWorkspace workspace{
                    dk_parts.data_ptr<float>(), dv_parts.data_ptr<float>(), std::min(key_blocks, partitions),
                    lse_rows, q_rows
                };
                workspace.pack_plan = pack_plan;
                workspace.pack_ctas = pack_ctas;
                auto offset_bf16 = [](void* address, int64_t elements) {
                    return static_cast<void*>(static_cast<at::BFloat16*>(address) + elements);
                };
                auto offset_float = [](void* address, int64_t elements) {
                    return static_cast<void*>(static_cast<float*>(address) + elements);
                };
                int const passes_per_kv = heads_per_kv / query_heads;
                // Each phase overwrites the same valid dQ tiles through first-writes,
                // and directly publishes its dK/dV tiles. Zero the untouched entries once.
                if (!parallel_pack || chunk_rows >= q_limit) {
                    dk_parts.zero_();
                    dv_parts.zero_();
                }
                int const batch_groups = parallel_pack ? 1 : batch_size;
                for (int batch_head = 0; batch_head < batch_groups * num_heads_k; ++batch_head) {
                    int const batch = batch_head / num_heads_k;
                    int const kv_head = batch_head % num_heads_k;
                    // For a shared packed timeline, each active partition initializes its
                    // dQ plane before adding to it. Postprocess skips the inactive planes.
                    if (!phased_packed_d256 && (kv_head == 0 || chunked)) { dq_initial.zero_(); }
                    if (chunked) {
                        // Prefixes grow in order and may add previously untouched K rows.
                        dk_total.zero_();
                        dv_total.zero_();
                    }
                    auto phase = params;
                    phase.b = phase.b_k = parallel_pack ? batch_size : 1;
                    phase.h = query_heads;
                    phase.h_k = 1;
                    if (is_varlen_q && !chunked) {
                        // The one-sequence fallback still indexes the original THD inputs.
                        if (serial_pack) {
                            phase.cu_seqlens_q += batch;
                            phase.cu_seqlens_k += batch;
                        }
                        phase.seqlen_q_rounded = dq_rows;
                        phase.seqlen_k_rounded = k_rows;
                    }
                    auto kv_offset = [=](int64_t head_stride, int64_t batch_stride) {
                        return batch * batch_stride + kv_head * head_stride;
                    };
                    phase.k_ptr = offset_bf16(params.k_ptr, kv_offset(params.k_head_stride, params.k_batch_stride));
                    phase.v_ptr = offset_bf16(params.v_ptr, kv_offset(params.v_head_stride, params.v_batch_stride));
                    phase.dk_ptr = offset_bf16(params.dk_ptr, kv_offset(params.dk_head_stride, params.dk_batch_stride));
                    phase.dv_ptr = offset_bf16(params.dv_ptr, kv_offset(params.dv_head_stride, params.dv_batch_stride));
                    phase.dq_accum_ptr = dq_accum.data_ptr();
                    phase.dk_accum_ptr = dk_total.data_ptr();
                    phase.dv_accum_ptr = dv_total.data_ptr();
                    phase.dq_semaphore = nullptr;

                    for (int q_start = 0; q_start < q_limit;) {
                        int const q_length = std::min(chunk_rows, q_limit - q_start);
                        int const q_end = q_start + q_length;
                        if (parallel_pack && chunk_rows < q_limit) {
                            // Plane zero carries the prefix sum. Initialize future K tiles once
                            // per KV head. The striped reduction only reads freshly written
                            // tiles from the other planes, including on the final short stripe.
                            if (q_start == 0) {
                                dk_total.zero_();
                                dv_total.zero_();
                            }
                            workspace.first_m = q_start / kBlockM;
                            workspace.end_m = (q_end + kBlockM - 1) / kBlockM;
                            prepare_d256_packed_bwd(pack_plan, params.cu_seqlens_k, batch_size, query_heads,
                                pack_ctas, true, workspace.first_m, workspace.end_m, workspace_tiles, stream);
                        }
                        if (chunked) {
                            // Bottom-right causal alignment pairs [q_start, q_end)
                            // with [0, q_end) at the original absolute positions.
                            phase.seqlen_q = phase.total_q = q_length;
                            phase.seqlen_k = phase.total_k = q_end;
                            phase.seqlen_q_rounded = round_multiple(q_length, kBlockM);
                            phase.seqlen_k_rounded = round_multiple(q_end, kBlockN);
                            if (thd_chunks.defined()) {
                                phase.cu_seqlens_q = thd_chunks.data_ptr<int>() + 4 * (q_start / chunk_rows);
                                phase.cu_seqlens_k = phase.cu_seqlens_q + 2;
                            }
                        }
                        // The packed plan already indexes absolute rows in every sequence.
                        int const q_offset_rows = chunked ? q_start : 0;
                        for (int group = 0; group < passes_per_kv; ++group) {
                            int const q_head = kv_head * heads_per_kv + group * query_heads;
                            auto q_offset = [=](int64_t row_stride, int64_t head_stride, int64_t batch_stride) {
                                return batch * batch_stride + q_offset_rows * row_stride + q_head * head_stride;
                            };
                            workspace.accumulate_kv = chunked || q_start > 0 || group != 0;
                            workspace.final_kv = q_end == q_limit && group + 1 == passes_per_kv;
                            phase.q_ptr = offset_bf16(params.q_ptr, q_offset(params.q_row_stride, params.q_head_stride, params.q_batch_stride));
                            phase.do_ptr = offset_bf16(params.do_ptr, q_offset(params.do_row_stride, params.do_head_stride, params.do_batch_stride));
                            phase.o_ptr = offset_bf16(params.o_ptr, q_offset(params.o_row_stride, params.o_head_stride, params.o_batch_stride));
                            phase.dq_ptr = offset_bf16(params.dq_ptr, q_offset(params.dq_row_stride, params.dq_head_stride, params.dq_batch_stride));
                            int64_t const stats_head = (is_varlen_q ? 0 : int64_t(batch) * num_heads) + q_head;
                            phase.softmax_lse_ptr = offset_float(params.softmax_lse_ptr, q_offset_rows + stats_head * lse_rows);
                            phase.softmax_lse_log2_ptr = offset_float(params.softmax_lse_log2_ptr, q_offset_rows + stats_head * q_rows);
                            phase.dsoftmax_sum = offset_float(params.dsoftmax_sum, q_offset_rows + stats_head * q_rows);
                            run_d256_ordered_bwd(phase, workspace, stream);
                        }
                        q_start = q_end;
                    }
                }
            } else {
                run_d256_pipelined_bwd(params, stream);
            }
        } else
#endif
        {
            run_mha_bwd(params, stream);
        }
    } else if (total_k > 0 && num_heads_k > 0) {
        // If seqlen_q == 0, then we have an empty tensor. We need to set the output to 0.
        dk.zero_();
        dv.zero_();
        softmax_d.zero_();
    } else if (total_q > 0 && num_heads_k > 0) {
        dq.zero_();
        softmax_d.zero_();
    }

    if constexpr (Autograd) {
        return softmax_d;
    } else {
        return { dq, dk, dv, softmax_d, softmax_lse_log2, dq_accum, dk_accum, dv_accum };
    }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
mha_qsa_bwd(at::Tensor dout, at::Tensor q, at::Tensor k, at::Tensor v,
            at::Tensor out, at::Tensor softmax_lse, at::Tensor indices,
            at::Tensor cu_seqlens_q, int64_t max_seqlen_q,
            std::optional<at::Tensor> seqused_k,
            std::optional<double> softmax_scale, bool causal, bool deterministic) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && !defined(FLASHATTENTION_DISABLE_BACKWARD) && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FA3_HLLM_BUILD)
    CHECK_DEVICE(q);
    const at::cuda::CUDAGuard device_guard(q.device());
    auto dprops = at::cuda::getCurrentDeviceProperties();
    const int arch = dprops->major * 10 + dprops->minor;
    TORCH_CHECK(arch == 89, "QSA backward requires PPU 1.5 (SM89), got SM", arch);
    const auto dtype = q.scalar_type();
    TORCH_CHECK(dtype == at::kBFloat16 || dtype == at::kHalf,
                "QSA backward requires BF16 or FP16 inputs");
#ifdef FLASHATTENTION_DISABLE_FP16
    TORCH_CHECK(dtype != at::kHalf, "This flash attention build does not support FP16");
#endif
    for (const auto& tensor : {dout, k, v, out, softmax_lse, indices, cu_seqlens_q}) {
        TORCH_CHECK(tensor.device() == q.device(), "QSA backward tensors must share the same device");
    }
    TORCH_CHECK(q.dim() == 3 && q.size(2) == 256,
                "QSA backward Q must have shape (total_q, heads, 256)");
    TORCH_CHECK(k.dim() == 4 && k.size(3) == 256 && v.sizes() == k.sizes(),
                "QSA backward K/V must have shape (num_pages, page_size, kv_heads, 256)");
    TORCH_CHECK(k.size(0) > 0 && k.size(1) > 0 && k.size(2) > 0 && q.size(1) > 0,
                "QSA backward requires nonempty physical KV pool and heads");
    TORCH_CHECK(q.size(1) % k.size(2) == 0 && q.size(1) / k.size(2) <= 32,
                "QSA backward requires a GQA ratio between 1 and 32");
    for (const auto& tensor : {dout, q, k, v, out}) {
        TORCH_CHECK(tensor.scalar_type() == dtype && tensor.stride(-1) == 1,
                    "QSA backward inputs must have matching dtype and contiguous last dimension");
    }
    TORCH_CHECK(dout.sizes() == q.sizes() && out.sizes() == q.sizes(),
                "QSA backward dout/out must match Q shape");
    TORCH_CHECK(softmax_lse.scalar_type() == at::kFloat && softmax_lse.dim() == 2,
                "QSA backward LSE must be FP32 with shape (heads, total_q)");
    CHECK_SHAPE(softmax_lse, q.size(1), q.size(0));
    TORCH_CHECK(indices.scalar_type() == at::kInt && indices.dim() == 3
                    && indices.size(0) == q.size(0) && indices.size(1) == 1
                    && indices.stride(2) == 1,
                "QSA backward indices must be int32 (total_q, 1, topk) with contiguous last dimension");
    TORCH_CHECK(cu_seqlens_q.scalar_type() == at::kInt && cu_seqlens_q.dim() == 1
                    && cu_seqlens_q.numel() >= 2 && cu_seqlens_q.is_contiguous(),
                "QSA backward requires contiguous int32 cu_seqlens_q");
    const int64_t batch = cu_seqlens_q.numel() - 1;
    for (int64_t size : {q.size(0), q.size(1), k.size(0), k.size(1), k.size(2),
                         indices.size(2), batch, max_seqlen_q}) {
        TORCH_CHECK(size >= 0 && size < std::numeric_limits<int>::max(),
                    "QSA backward dimension is outside the int32 range");
    }
    if (seqused_k.has_value()) {
        const auto& lengths = seqused_k.value();
        TORCH_CHECK(lengths.device() == q.device() && lengths.scalar_type() == at::kInt
                        && lengths.dim() == 1 && lengths.numel() == batch && lengths.is_contiguous(),
                    "QSA backward cache lengths must be contiguous int32 (batch,) on the same device");
    }
    const double scale = softmax_scale.value_or(1.0 / std::sqrt(256.0));
    TORCH_CHECK(std::isfinite(scale) && std::abs(scale) <= std::numeric_limits<float>::max(),
                "QSA backward softmax_scale must be finite and representable in FP32");

    auto dq = at::empty(q.sizes(), q.options());
    auto dk = at::empty(k.sizes(), k.options());
    auto dv = at::empty(v.sizes(), v.options());
    auto dq_accum = at::zeros(q.sizes(), q.options().dtype(at::kFloat));
    auto dk_accum = at::zeros(k.sizes(), k.options().dtype(at::kFloat));
    auto dv_accum = at::zeros(v.sizes(), v.options().dtype(at::kFloat));
    auto lse = softmax_lse.contiguous();
    Flash_bwd_params params{};
    params.q_ptr = q.data_ptr();
    params.k_ptr = k.data_ptr();
    params.v_ptr = v.data_ptr();
    params.o_ptr = out.data_ptr();
    params.do_ptr = dout.data_ptr();
    params.q_row_stride = q.stride(0);
    params.q_head_stride = q.stride(1);
    params.k_batch_stride = k.stride(0);
    params.k_row_stride = k.stride(1);
    params.k_head_stride = k.stride(2);
    params.v_batch_stride = v.stride(0);
    params.v_row_stride = v.stride(1);
    params.v_head_stride = v.stride(2);
    params.v_dim_stride = 1;
    params.o_row_stride = out.stride(0);
    params.o_head_stride = out.stride(1);
    params.do_row_stride = dout.stride(0);
    params.do_head_stride = dout.stride(1);
    params.dq_ptr = dq.data_ptr();
    params.dk_ptr = dk.data_ptr();
    params.dv_ptr = dv.data_ptr();
    params.dq_accum_ptr = dq_accum.data_ptr();
    params.dk_accum_ptr = dk_accum.data_ptr();
    params.dv_accum_ptr = dv_accum.data_ptr();
    params.softmax_lse_ptr = lse.data_ptr();
    params.cu_seqlens_q = cu_seqlens_q.data_ptr<int>();
    params.page_table = indices.data_ptr<int>();
    params.page_table_batch_stride = indices.stride(0);
    params.is_causal = causal && seqused_k.has_value();
    params.seqused_k = params.is_causal ? seqused_k.value().data_ptr<int>() : nullptr;
    params.b = batch;
    params.total_q = q.size(0);
    params.seqlen_q = max_seqlen_q;
    params.seqlen_k = indices.size(2);
    params.page_size = k.size(1);
    params.num_pages = k.size(0);
    params.h = q.size(1);
    params.h_k = k.size(2);
    params.d = params.dv = 256;
    params.scale_softmax = scale;
    params.is_bf16 = dtype == at::kBFloat16;
    params.is_qsa = true;
    params.deterministic = deterministic || at::globalContext().deterministicAlgorithms();
    params.arch = arch;
    params.num_sm = dprops->multiProcessorCount;
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    // The caller supplies valid sparse indices and sequence metadata.
    // Grouped MMA assumes finite operands, and deterministic 10Q requires sorted unique prefixes.
    int const planes = params.deterministic ? qsa_deterministic_kv_planes(params) : 0;
    if (planes > 0) {
        auto dk_planes = at::zeros({planes, k.numel()}, q.options().dtype(at::kFloat));
        auto dv_planes = at::zeros_like(dk_planes);
        run_qsa_bwd_planes(params, planes, dk_planes.data_ptr<float>(), dv_planes.data_ptr<float>(), stream);
    } else if (params.deterministic) {
        // Bound temporary FP32 gradients independently of sequence length and KV pool size.
        constexpr int cols = QsaBackwardTileBatch::kCols;
        constexpr int max_tiles = 512;
        int64_t const tiles_per_row = (indices.size(2) + cols - 1) / cols;
        int64_t const kv_rows = q.size(0) * k.size(2);
        TORCH_CHECK(tiles_per_row == 0 || kv_rows <= INT64_MAX / tiles_per_row,
                    "QSA backward tile count exceeds int64 range");
        int64_t const total_tiles = kv_rows * tiles_per_row;
        int const capacity = std::min<int64_t>(max_tiles, total_tiles);
        if (capacity) {
            int const group = params.h / params.h_k;
            auto q_partials = at::empty({capacity, group, 256}, q.options().dtype(at::kFloat));
            auto k_partials = at::empty({capacity, cols, 256}, q.options().dtype(at::kFloat));
            auto v_partials = at::empty_like(k_partials);
            auto keys = at::empty({capacity * cols}, q.options().dtype(at::kLong));
            for (int64_t first = 0; first < total_tiles; ) {
                int const count = std::min<int64_t>(capacity, total_tiles - first);
                QsaBackwardTileBatch batch{first, count, keys.data_ptr<int64_t>(), q_partials.data_ptr<float>(),
                                           k_partials.data_ptr<float>(), v_partials.data_ptr<float>()};
                compute_qsa_bwd_tiles(params, batch, stream);
                // Equal physical destinations retain their original (query, slot) order,
                // including repeated page-table entries within a single query.
                auto [sorted, order] = at::sort(keys.narrow(0, 0, count * cols), std::optional<bool>(true), 0);
                reduce_qsa_bwd_tiles(params, batch, sorted.data_ptr<int64_t>(), order.data_ptr<int64_t>(), stream);
                first += count;
            }
        }
    } else {
        auto tile_counter = at::zeros({}, q.options().dtype(at::kInt));
        params.tile_count_semaphore = tile_counter.data_ptr<int>();
        run_qsa_bwd(params, stream);
    }
    convert_qsa_bwd(params, stream);
    return {dq, dk, dv};
#else
    TORCH_CHECK(false, "This build does not support PPU QSA backward");
#endif
}

std::tuple<at::Tensor, at::Tensor>
mha_combine(at::Tensor out_partial,         // num_splits x batch_size x seqlen x num_heads x head_size
            at::Tensor lse_partial,         // num_splits x batch_size x seqlen x num_heads
            std::optional<at::Tensor> out_,        // batch_size x seqlen x num_heads x head_size
            std::optional<at::ScalarType> out_dtype_
            ) {

    auto dprops = at::cuda::getCurrentDeviceProperties();
    bool is_sm8x = dprops->major >= 8;
    TORCH_CHECK(is_sm8x, "Attention combine function only supports Ampere GPUs or newer.");

    auto out_partial_type = out_partial.scalar_type();
    TORCH_CHECK(out_partial_type == at::ScalarType::Float, "Attention combine function only support fp32 data type");
    TORCH_CHECK(lse_partial.scalar_type() == at::ScalarType::Float, "Attention combine function only support fp32 data type");

    CHECK_DEVICE(out_partial); CHECK_DEVICE(lse_partial);

    TORCH_CHECK(out_partial.stride(-1) == 1, "Input tensor must have contiguous last dimension");
    TORCH_CHECK(lse_partial.stride(-2) == 1, "LSE tensor must be contiguous in the seqlen dimension");

    const auto sizes = out_partial.sizes();

    const int num_splits = sizes[0];
    const int batch_size = sizes[1];
    const int seqlen = sizes[2];
    const int num_heads = sizes[3];
    const int head_size_og = sizes[4];
    TORCH_CHECK(num_splits <= 256, "FlashAttention combine only supports num_splits at most 256");

    CHECK_SHAPE(out_partial, num_splits, batch_size, seqlen, num_heads, head_size_og);
    CHECK_SHAPE(lse_partial, num_splits, batch_size, seqlen, num_heads);

    int const alignment = 4;
    at::Tensor out_partial_padded;
    auto pad = [](at::Tensor x, int alignment) {
        return x.size(-1) % alignment == 0 ? x : torch::nn::functional::pad(x, torch::nn::functional::PadFuncOptions({0, alignment - x.size(-1) % alignment}));
    };
    out_partial_padded = pad(out_partial, alignment);

    auto round_multiple = [](int x, int m) { return (x + m - 1) / m * m; };
    const int head_size = round_multiple(head_size_og, alignment);

    auto opts = out_partial.options();
    at::ScalarType out_type = out_dtype_.value_or(out_partial.scalar_type());
    TORCH_CHECK(out_type == at::ScalarType::Float || out_type == at::ScalarType::BFloat16 || out_type == at::ScalarType::Half, "Output type must be FP32, FP16 or BF16");
    at::Tensor out;
    if (out_.has_value()) {
        out = out_.value();
        TORCH_CHECK(out.scalar_type() == out_type);
        CHECK_DEVICE(out);
        TORCH_CHECK(out.stride(-1) == 1, "Output tensor must have contiguous last dimension");
        CHECK_SHAPE(out, batch_size, seqlen, num_heads, head_size_og);
        if (head_size_og % alignment != 0) {
            out = torch::empty({batch_size, seqlen, num_heads, head_size}, opts.dtype(out_type));
        }
    } else {
        out = torch::empty({batch_size, seqlen, num_heads, head_size}, opts.dtype(out_type));
    }

    // Otherwise the kernel will be launched from device 0
    // Cast to char to avoid compiler warning about narrowing
    at::cuda::CUDAGuard device_guard{(char)out_partial.get_device()};

    auto softmax_lse = torch::empty({batch_size, num_heads, seqlen}, opts.dtype(at::kFloat)).transpose(1, 2);

    Flash_fwd_params params {};  // Need to reset the params to set everything to zero
    params.is_fp32 = out_type == at::ScalarType::Float;
    params.is_bf16 = out_type == at::ScalarType::BFloat16;
    params.oaccum_ptr = out_partial_padded.data_ptr();
    params.softmax_lseaccum_ptr = lse_partial.data_ptr();
    params.o_ptr = out.data_ptr();
    params.softmax_lse_ptr = softmax_lse.data_ptr();
    params.b = batch_size;
    params.h = num_heads;
    params.seqlen_q = seqlen;
    params.dv = head_size;
    params.num_splits = num_splits;
    params.oaccum_split_stride = out_partial_padded.stride(0);
    params.oaccum_row_stride = out_partial_padded.stride(2);
    params.oaccum_head_stride = out_partial_padded.stride(3);
    params.oaccum_batch_stride = out_partial_padded.stride(1);
    params.lseaccum_split_stride = lse_partial.stride(0);
    params.lseaccum_head_stride = lse_partial.stride(3);
    params.lseaccum_batch_stride = lse_partial.stride(1);
    params.o_row_stride = out.stride(1);
    params.o_head_stride = out.stride(2);
    params.o_batch_stride = out.stride(0);
    params.arch = at::cuda::getCurrentDeviceProperties()->major * 10 + at::cuda::getCurrentDeviceProperties()->minor;

    if (seqlen > 0 && batch_size > 0) {
        auto stream = at::cuda::getCurrentCUDAStream().stream();
        run_mha_fwd_combine(params, stream, false /*enable_pdl*/);
    }

    at::Tensor out_padded = out;
    if (head_size_og % alignment != 0) {
        out = out.index({"...", torch::indexing::Slice(torch::indexing::None, head_size_og)});
        // if (out_.has_value()) { out_.value().copy_(out); }
    }

    return {out, softmax_lse};
}

#ifdef FA3_HLLM_BUILD
}  // namespace hllm_fa3
#endif // FA3_HLLM_BUILD

#ifdef FA3_HOLMES_BUILD
namespace holmes_fa3 {
template <typename T>
void mha_fwd_raw_impl(hggcStream_t cudaStream, T *devPtrQ,
                      const std::vector<int64_t> &q_shape,
                      const std::vector<int64_t> &q_strides, T *devPtrK,
                      const std::vector<int64_t> &k_shape,
                      const std::vector<int64_t> &k_strides, T *devPtrV,
                      const std::vector<int64_t> &v_shape,
                      const std::vector<int64_t> &v_strides, T *devPtrO,
                      const std::vector<int64_t> &out_shape,
                      const std::vector<int64_t> &out_strides, float scale,
                      bool is_causal, void *workspace_ptr,
                      size_t workspace_size) {
  int device_id = -1;
  auto err = hggcGetDevice(&device_id);
  if (err != hggcSuccess) {
    printf("hggcGetDevice failed: %d, %s", (int)err, hggcGetErrorString(err));
    return;
  }

  c10::Device device(c10::DeviceType::CUDA, device_id);
  c10::DeviceIndex device_index = device.index();
  // ensure fa3 run on the stream
  // https://pytorch.org/cppdocs/notes/tensor_cuda_stream.html
  // CUDAStreamGuard switches to the stream's device and makes it the current
  // stream on that device. CUDAStreamGuard will also restore the current device
  // and stream when it's destroyed
  at::cuda::CUDAStreamGuard g(at::cuda::getStreamFromExternal(
      static_cast<hggcStream_t>(cudaStream), device_index));

  auto data_type = at::kHalf;
  if constexpr (std::is_same<T, cutlass::bfloat16_t>::value)
    data_type = at::kBFloat16;
  at::Tensor q, k, v;

  q = at::from_blob(devPtrQ, q_shape, q_strides,
                    at::dtype(data_type).device(at::kCUDA));
  k = at::from_blob(devPtrK, k_shape, k_strides,
                    at::dtype(data_type).device(at::kCUDA));
  v = at::from_blob(devPtrV, v_shape, v_strides,
                    at::dtype(data_type).device(at::kCUDA));
  std::optional<at::Tensor> out_ = at::from_blob(
      devPtrO, out_shape, out_strides, at::dtype(data_type).device(at::kCUDA));

  hllm_fa3::mha_fwd(q, k, v,
                    std::nullopt, // k_new_
                    std::nullopt, // v_new_
                    std::nullopt, // q_v_
                    out_,
                    std::nullopt,  // cu_seqlens_q_
                    std::nullopt,  // cu_seqlens_k_
                    std::nullopt,  // cu_seqlens_k_new_
                    std::nullopt,  // seqused_q_
                    std::nullopt,  // seqused_k_
                    std::nullopt,  // max_seqlen_q_
                    std::nullopt,  // max_seqlen_k_
                    std::nullopt,  // page_table_
                    std::nullopt,  // kv_batch_idx_
                    std::nullopt,  // leftpad_k_
                    std::nullopt,  // rotary_cos
                    std::nullopt,  // rotary_sin_
                    std::nullopt,  // seqlens_rotary_
                    std::nullopt,  // q_descale_
                    std::nullopt,  // k_descale_
                    std::nullopt,  // v_descale_
                    (double)scale, // softmax_scale_
                    is_causal,     // is_causal
                    -1,            // window_size_left
                    -1,            // window_size_right
                    0,             // attention_chunk
                    0.0,           // softcap
                    false,         // is_rotary_interleaved
                    std::nullopt,  // scheduler_metadata_
                    0,             // num_splits
                    std::nullopt,  // pack_gqa_
                    0,             // sm_margin
                    std::nullopt,  // mrope_position_deltas_
                    workspace_ptr, workspace_size,
                    false,       // is_generation_phase
                    std::nullopt // s_aux_
  );
  if (!out_.has_value()) {
    printf("error: flash_attn_3_holmes returned empty results");
  }
  return;
}

template void mha_fwd_raw_impl(
    hggcStream_t cudaStream, cutlass::half_t *devPtrQ,
    const std::vector<int64_t> &q_shape, const std::vector<int64_t> &q_strides,
    cutlass::half_t *devPtrK, const std::vector<int64_t> &k_shape,
    const std::vector<int64_t> &k_strides, cutlass::half_t *devPtrV,
    const std::vector<int64_t> &v_shape, const std::vector<int64_t> &v_strides,
    cutlass::half_t *devPtrO, const std::vector<int64_t> &out_shape,
    const std::vector<int64_t> &out_strides, float scale, bool is_causal,
    void *workspace_ptr, size_t workspace_size);

template void mha_fwd_raw_impl(
    hggcStream_t cudaStream, cutlass::bfloat16_t *devPtrQ,
    const std::vector<int64_t> &q_shape, const std::vector<int64_t> &q_strides,
    cutlass::bfloat16_t *devPtrK, const std::vector<int64_t> &k_shape,
    const std::vector<int64_t> &k_strides, cutlass::bfloat16_t *devPtrV,
    const std::vector<int64_t> &v_shape, const std::vector<int64_t> &v_strides,
    cutlass::bfloat16_t *devPtrO, const std::vector<int64_t> &out_shape,
    const std::vector<int64_t> &out_strides, float scale, bool is_causal,
    void *workspace_ptr, size_t workspace_size);

void mha_fwd_raw(void *stream, void *devPtrQ,
                 const std::vector<int64_t> &q_shape,
                 const std::vector<int64_t> &q_strides, void *devPtrK,
                 const std::vector<int64_t> &k_shape,
                 const std::vector<int64_t> &k_strides, void *devPtrV,
                 const std::vector<int64_t> &v_shape,
                 const std::vector<int64_t> &v_strides, void *devPtrO,
                 const std::vector<int64_t> &out_shape,
                 const std::vector<int64_t> &out_strides, float scale,
                 bool is_causal, void *workspace_ptr, uint64_t workspace_size,
                 int32_t data_type) {
  hggcStream_t cudaStream = reinterpret_cast<hggcStream_t>(stream);
  if (data_type == 0) {
    auto devQ = reinterpret_cast<cutlass::half_t *>(devPtrQ);
    auto devK = reinterpret_cast<cutlass::half_t *>(devPtrK);
    auto devV = reinterpret_cast<cutlass::half_t *>(devPtrV);
    auto devO = reinterpret_cast<cutlass::half_t *>(devPtrO);
    mha_fwd_raw_impl(cudaStream, devQ, q_shape, q_strides, devK, k_shape,
                     k_strides, devV, v_shape, v_strides, devO, out_shape,
                     out_strides, scale, is_causal, workspace_ptr,
                     workspace_size);
  } else if (data_type == 1) {
    auto devQ = reinterpret_cast<cutlass::bfloat16_t *>(devPtrQ);
    auto devK = reinterpret_cast<cutlass::bfloat16_t *>(devPtrK);
    auto devV = reinterpret_cast<cutlass::bfloat16_t *>(devPtrV);
    auto devO = reinterpret_cast<cutlass::bfloat16_t *>(devPtrO);
    mha_fwd_raw_impl(cudaStream, devQ, q_shape, q_strides, devK, k_shape,
                     k_strides, devV, v_shape, v_strides, devO, out_shape,
                     out_strides, scale, is_causal, workspace_ptr,
                     workspace_size);
  } else {
    printf("error: unsupported data type");
  }
  return;
}
} // namespace holmes_fa3
#endif

#ifndef FA3_HLLM_BUILD
// remove python dependency in hllm build
TORCH_LIBRARY(flash_attn_3, m) {
    m.def("fwd("
        "Tensor q,"
        "Tensor k,"
        "Tensor v,"
        "Tensor(k_new!)? k_new = None,"
        "Tensor(v_new!)? v_new = None,"
        "Tensor? q_v = None,"
        "Tensor(out!)? out = None,"
        "Tensor? cu_seqlens_q = None,"
        "Tensor? cu_seqlens_k = None,"
        "Tensor? cu_seqlens_k_new = None,"
        "Tensor? seqused_q = None,"
        "Tensor? seqused_k = None,"
        "int? max_seqlen_q = None,"
        "int? max_seqlen_k = None,"
        "Tensor? page_table = None,"
        "Tensor? kv_batch_idx = None,"
        "Tensor? leftpad_k = None,"
        "Tensor? rotary_cos = None,"
        "Tensor? rotary_sin = None,"
        "Tensor? seqlens_rotary = None,"
        "Tensor? q_descale = None,"
        "Tensor? k_descale = None,"
        "Tensor? v_descale = None,"
        "float? softmax_scale = None,"
        "bool is_causal = False,"
        "int window_size_left = -1,"
        "int window_size_right = -1,"
        "int attention_chunk = 0,"
        "float softcap = 0.0,"
        "bool is_rotary_interleaved = False,"
        "Tensor? scheduler_metadata = None,"
        "int num_splits = 0,"
        "bool? pack_gqa = None,"
        "int sm_margin = 0,"
        "Tensor? s_aux = None,"
        "bool qsa_allow_aiu = False,"
        "bool deterministic = False,"
        "bool prepare_only = False,"
        "Tensor(workspace!)? scheduler_workspace = None,"
        "bool decode = False,"
        "Tensor? qsa_query_loc = None) -> (Tensor(out!), Tensor, Tensor, Tensor)");
    m.def("bwd("
        "Tensor dout,"
        "Tensor q,"
        "Tensor k,"
        "Tensor v,"
        "Tensor out,"
        "Tensor softmax_lse,"
        "Tensor(dq!)? dq = None,"
        "Tensor(dk!)? dk = None,"
        "Tensor(dv!)? dv = None,"
        "Tensor? cu_seqlens_q = None,"
        "Tensor? cu_seqlens_k = None,"
        "Tensor? seqused_q = None,"
        "Tensor? seqused_k = None,"
        "int? max_seqlen_q = None,"
        "int? max_seqlen_k = None,"
        "float? softmax_scale = None,"
        "bool is_causal = False,"
        "int window_size_left = -1,"
        "int window_size_right = -1,"
        "float softcap = 0.0,"
        "bool deterministic = False,"
        "int sm_margin = 0) -> (Tensor(dq!), Tensor(dk!), Tensor(dv!), Tensor, Tensor, Tensor, Tensor, Tensor)");
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    // The autograd wrapper supplies gradient buffers and consumes only softmax_d.
    m.def("_bwd_autograd("
        "Tensor dout, Tensor q, Tensor k, Tensor v, Tensor out, Tensor softmax_lse,"
        "Tensor(dq!) dq, Tensor(dk!) dk, Tensor(dv!) dv,"
        "Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, Tensor? seqused_q, Tensor? seqused_k,"
        "int? max_seqlen_q, int? max_seqlen_k, float? softmax_scale, bool is_causal,"
        "int window_size_left, int window_size_right, float softcap, bool deterministic,"
        "int sm_margin) -> Tensor");
#endif
    m.def("qsa_bwd("
        "Tensor dout, Tensor q, Tensor k, Tensor v, Tensor out, Tensor softmax_lse,"
        "Tensor indices, Tensor cu_seqlens_q, int max_seqlen_q,"
        "Tensor? seqused_k = None, float? softmax_scale = None,"
        "bool causal = False, bool deterministic = False) -> (Tensor, Tensor, Tensor)");
    m.def("fwd_combine("
        "Tensor out_partial,"
        "Tensor lse_partial,"
        "Tensor(out!)? out = None,"
        "ScalarType? out_dtype = None) -> (Tensor(out!), Tensor)");
    m.def("get_scheduler_metadata("
        "int batch_size,"
        "int max_seqlen_q,"
        "int max_seqlen_k,"
        "int num_heads,"
        "int num_heads_k,"
        "int headdim,"
        "int headdim_v,"
        "ScalarType qkv_dtype,"
        "Tensor seqused_k,"
        "Tensor? cu_seqlens_q = None,"
        "Tensor? cu_seqlens_k = None,"
        "Tensor? cu_seqlens_k_new = None,"
        "Tensor? seqused_q = None,"
        "Tensor? leftpad_k = None,"
        "int? page_size = None,"
        "int max_seqlen_k_new = 0,"
        "bool is_causal = False,"
        "int window_size_left = -1,"
        "int window_size_right = -1,"
        "int attention_chunk = 0,"
        "bool has_softcap = False,"
        "int num_splits = 0,"
        "bool? pack_gqa = None,"
        "int sm_margin = 0) -> Tensor");
}

TORCH_LIBRARY_IMPL(flash_attn_3, CUDA, m) {
    m.impl("fwd", &mha_fwd);
    m.impl("bwd", &mha_bwd<false>);
#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
    m.impl("_bwd_autograd", &mha_bwd<true>);
#endif
    m.impl("qsa_bwd", &mha_qsa_bwd);
    m.impl("fwd_combine", &mha_combine);
    m.impl("get_scheduler_metadata", &mha_fwd_get_scheduler_metadata);
}
#endif // FA3_HLLM_BUILD
