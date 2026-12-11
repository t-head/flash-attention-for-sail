// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#define FLASHATTENTION_BWD_HDIM256
#include "flash_bwd_launch_template.h"

#ifdef FLASHATTENTION_D256_BWD
using flash::d256_bwd::run_mha_bwd_hdim256;
#endif

#ifndef FLASHATTENTION_DISABLE_SM8x
#ifndef FLASHATTENTION_DISABLE_HDIM256
template<>
void run_mha_bwd_<80, cutlass::bfloat16_t, 256, true>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<80, cutlass::bfloat16_t, true>(params, stream);
}
template<>
void run_mha_bwd_<89, cutlass::bfloat16_t, 256, true>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<89, cutlass::bfloat16_t, true>(params, stream);
}
#ifndef FLASHATTENTION_DISABLE_SM86
template<>
void run_mha_bwd_<86, cutlass::bfloat16_t, 256, true>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<86, cutlass::bfloat16_t, true>(params, stream);
}
#endif
#endif
#endif
