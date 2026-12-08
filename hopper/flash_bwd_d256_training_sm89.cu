// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
#include "flash_bwd_launch_template.h"

#if defined(USE_PPU) && USE_AIU && !defined(FLASHATTENTION_DISABLE_SM8x) \
    && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_VARLEN) \
    && !defined(FLASHATTENTION_DISABLE_BACKWARD)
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
        run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, true, false, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false>(params, stream);
    }
}
#endif
