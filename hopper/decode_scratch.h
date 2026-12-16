/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cstdint>

namespace flash {

// A fixed budget keeps prepare and plan reuse independent of free device memory.
constexpr std::uint64_t kMaxDecodeScratchBytes = std::uint64_t{1} << 30;

inline int bound_decode_scratch_splits(int capacity, std::uint64_t total_q,
                                      std::uint64_t heads, std::uint64_t head_dim_v) {
    capacity = std::max(1, capacity);
    if (capacity == 1 || total_q == 0 || heads == 0) { return capacity; }
    // Each FP32 plane contains O and LSE. Divide successively to avoid overflow.
    if (head_dim_v >= kMaxDecodeScratchBytes / sizeof(float)) { return 1; }
    std::uint64_t planes = kMaxDecodeScratchBytes / sizeof(float);
    planes /= head_dim_v + 1;
    planes /= heads;
    planes /= total_q;
    // Capacity one uses the final output directly and allocates no partials.
    return int(std::max<std::uint64_t>(1, std::min<std::uint64_t>(capacity, planes)));
}

} // namespace flash
