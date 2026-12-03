// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#include "flash_fwd_launch_template.h"

#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_DISABLE_SM90)
template void run_mha_fwd_hdim128_team_sm89<cutlass::bfloat16_t>(Flash_fwd_params &params, hggcStream_t stream);
#if !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_VARLEN)
template void run_mha_fwd_hdim128_paged_team_sm89<cutlass::bfloat16_t>(Flash_fwd_params &params, hggcStream_t stream);
#endif
#ifndef FLASHATTENTION_DISABLE_FP16
template void run_mha_fwd_hdim128_team_sm89<cutlass::half_t>(Flash_fwd_params &params, hggcStream_t stream);
#if !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_VARLEN)
template void run_mha_fwd_hdim128_paged_team_sm89<cutlass::half_t>(Flash_fwd_params &params, hggcStream_t stream);
#endif
#endif
#endif
