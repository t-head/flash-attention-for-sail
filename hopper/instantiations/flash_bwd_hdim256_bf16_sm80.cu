// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#define FLASHATTENTION_BWD_HDIM256
#include "flash_bwd_launch_template.h"

#ifdef FLASHATTENTION_D256_BWD
using flash::d256_bwd::run_mha_bwd_hdim256;
using flash::d256_bwd::run_flash_bwd;
#endif

#ifndef FLASHATTENTION_DISABLE_SM8x
#ifndef FLASHATTENTION_DISABLE_HDIM256
template<>
void run_mha_bwd_<80, cutlass::bfloat16_t, 256, false>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<80, cutlass::bfloat16_t, false>(params, stream);
}
template<>
void run_mha_bwd_<89, cutlass::bfloat16_t, 256, false>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<89, cutlass::bfloat16_t, false>(params, stream);
}
#ifndef FLASHATTENTION_DISABLE_SM86
template<>
void run_mha_bwd_<86, cutlass::bfloat16_t, 256, false>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<86, cutlass::bfloat16_t, false>(params, stream);
}
#endif
#endif
#endif

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
// The FP32 planes are laid out contiguously, and each thread owns one vector.
static __global__ void reduce_d256_ordered_partials(
        float4* destination, float4 const* source, int vectors, int parts, bool accumulate) {
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors) { return; }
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
                                  int elements, int groups, int parts, hggcStream_t stream, bool accumulate) {
    int const vectors = elements / 4;
    constexpr int threads = 256;
    dim3 const grid(cutlass::ceil_div(vectors, threads), groups);
    reduce_d256_ordered_partials<<<grid, threads, 0, stream>>>(
        reinterpret_cast<float4*>(destination), reinterpret_cast<float4 const*>(source), vectors, parts, accumulate);
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_d256_ordered_bwd(Flash_bwd_params& params, D256OrderedBwdWorkspace const& workspace,
                         hggcStream_t stream) {
    run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                  true, false, false, true, true, true,
                  1, 2, false, false, false, 4, 4, 2, 2, false, true>(params, stream, &workspace);
}

void run_d256_pipelined_bwd(Flash_bwd_params& params, hggcStream_t stream) {
    if (params.deterministic && (params.cu_seqlens_q || params.b > 1)) {
        run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, true, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false,
                      false /*OrderedD256*/, true /*D256Batched*/>(params, stream);
    } else if (params.deterministic) {
        run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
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
            run_flash_bwd<89, 256, 64, kBlockN, cutlass::bfloat16_t,
                          true, false, false, true, false, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false,
                          false /*OrderedD256*/, false /*D256Batched*/, true /*CompactPack*/>(params, stream);
        } else {
            run_flash_bwd<89, 256, 64, kBlockN, cutlass::bfloat16_t,
                          true, false, false, true, false, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false>(params, stream);
        }
    }
}
#endif
