// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_FWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN)
#include "flash.h"

namespace flash {

inline bool is_d256_training_fwd_shape(Flash_fwd_params const& params) {
    return params.arch == 89 && params.is_bf16 && params.d == 256 && params.dv == 256
        && params.h == 16 && params.h_k == 2;
}

} // namespace flash

bool try_d256_training_fwd(Flash_fwd_params& params, hggcStream_t stream);
#endif
