// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#include "flash_bwd_launch_template.h"

#if defined(USE_PPU)
template void run_mha_bwd_hdim128_tuned_sm89<cutlass::bfloat16_t, true, true>(Flash_bwd_params &params, hggcStream_t stream);
#ifndef FLASHATTENTION_DISABLE_FP16
template void run_mha_bwd_hdim128_tuned_sm89<cutlass::half_t, true, true>(Flash_bwd_params &params, hggcStream_t stream);
#endif
#endif
