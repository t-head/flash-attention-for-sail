// SPDX-License-Identifier: BSD-3-Clause

#pragma once

// Keep host registration and device compilation under the same build guard.
#if defined(FLASHATTENTION_PPU_SM89) && defined(USE_PPU) && USE_AIU \
    && !defined(FA3_HLLM_BUILD) && !defined(FLASHATTENTION_DISABLE_SM8x) \
    && !defined(FLASHATTENTION_DISABLE_HDIM128)
#define FLASHATTENTION_HAS_BSA

#include <cstdint>
#include <hggc_runtime_api.h>

namespace flash::bsa {

struct Params {
    void const *q, *k, *v;
    void *out;
    float *lse;
    int const *indices, *sizes, *counts;
    int64_t heads, q_blocks, kv_blocks, capacity, count;
    float scale;
};

void launch(Params const &params, int num_rows, hggcStream_t stream);

}  // namespace flash::bsa

#endif  // FLASHATTENTION_HAS_BSA
