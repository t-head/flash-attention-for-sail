// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once
#include <cstdint>
#include <hggc_runtime.h>
#include "physical_gqa.h"

namespace qsa {
constexpr int kDim = 256, kStripe = 1024, kWords = kSequence / 32;

static_assert(kSequence % kStripe == 0 && kStripe % 32 == 0);

void prepare_mask(const int* table, int64_t stride, const int* lengths, const int* cu_q,
                  const float* lse, unsigned* words, int* invalid, int heads, hggcStream_t stream);
void prepare_checked_delta(const void* q, const void* grad, const void* out, const void* k,
                           const void* v, float* delta, int* invalid, int heads, hggcStream_t stream);
void validate_operands(const void* q, const void* grad, const void* out, const void* k,
                       const void* v, int* invalid, int heads, hggcStream_t stream);
void materialize_weights(const void* score, const void* dp, const unsigned* words, const float* lse,
                         const float* delta, const int* lengths, void* prob, void* ds,
                         int first, int rows, float scale, int heads, hggcStream_t stream);
} // namespace qsa
