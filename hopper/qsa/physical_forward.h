// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once
#include <cstdint>
#include "physical_gqa.h"

namespace at { class Tensor; }

namespace qsa {
constexpr int kMaxPool = 16384;

// Use the host scalars already decoded by mha_fwd. Indexed-only shapes must
// bypass the tensor driver, membership validation and workspace allocation.
inline bool physical_forward_geometry(int rows, int heads, int kv_heads, int pages,
                                      int page_size, int width) {
    if (rows < 2048 || rows > 16384 || kv_heads <= 0 || width != 2051) { return false; }
    // Preserve the existing small-group dispatch for other ratios.
    if (!is_gqa8(heads, kv_heads) &&
        (kv_heads > 2 || heads > kGroup * kv_heads)) { return false; }
    const int64_t pool = int64_t(pages) * page_size;
    if (pool <= 0 || pool > kMaxPool || pool % 16 != 0 || pool > 2 * rows) { return false; }
    // The BF16 TP2 training geometry benefits from banded forward GEMMs.
    if (rows == 8192 && heads == 8 && kv_heads == 1 && pages == 128 && page_size == 64) {
        return true;
    }
    // Large single-request GQA8 scans too many unused keys late in the prefix.
    return !(kv_heads == 1 && heads == 8 && pool >= 3 * width &&
             pool >= rows && pool - rows < page_size);
}

bool try_physical_forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                          const at::Tensor& table, const at::Tensor& lengths, const at::Tensor& cu_q,
                          at::Tensor& out, at::Tensor& lse);
} // namespace qsa
