// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
#include "flash.h"

struct D256OrderedBwdWorkspace {
    float* dk_partials;
    float* dv_partials;
    int partitions;
    int lse_head_stride;
    int stats_head_stride;
    bool accumulate_kv = false;
    bool final_kv = true;
};
void run_d256_ordered_bwd(Flash_bwd_params&, D256OrderedBwdWorkspace const&, hggcStream_t);
void run_d256_pipelined_bwd(Flash_bwd_params&, hggcStream_t);
void launch_d256_ordered_sum(float* destination, float const* source, int elements, int groups,
                             int parts, hggcStream_t stream, bool accumulate);
#endif
