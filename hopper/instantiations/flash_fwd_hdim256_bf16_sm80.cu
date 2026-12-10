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

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN)
bool try_d256_training_fwd(Flash_fwd_params& params, hggcStream_t stream) {
    return launch_d256_training_fwd<cutlass::bfloat16_t>(params, stream);
}
#endif
