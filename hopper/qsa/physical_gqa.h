// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once
#include <cstdint>

namespace qsa {
constexpr int kGroup = 8;
constexpr int kSequence = 8192, kWidth = 2051;
// Bound band and stripe workspaces independently of the total head count.
constexpr int kKVHeadsPerBatch = 2;

inline bool is_gqa8(int heads, int kv_heads) {
    return kv_heads > 0 && heads == int64_t(kv_heads) * kGroup;
}

// Match the stripe geometry when opting deterministic forward into band GEMMs.
inline bool training_gqa8(int64_t rows, int64_t pool, int64_t width, int heads, int kv_heads) {
    return rows == kSequence && pool == kSequence && width == kWidth && is_gqa8(heads, kv_heads);
}

// Skip the bitmap and dense products when indexed attention visits very few
// keys. This is a performance hint only; the device still validates every row.
inline bool enough_selected_keys(const int* lengths, int rows, int minimum_per_row) {
    int64_t selected = 0;
    for (int row = 0; row < rows; ++row) { selected += lengths[row]; }
    return selected >= int64_t(rows) * minimum_per_row;
}
} // namespace qsa
