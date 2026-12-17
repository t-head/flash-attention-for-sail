// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once
#include "physical_forward.h"
#include <hggc_runtime.h>

namespace qsa {
constexpr int kQueryBand = 512;
// Each band's metadata holds (lowest key, highest key, selected pair count).
void prepare_forward_bands(const int* table, int64_t stride, const int* lengths, const int* cu_q,
                           const void* q, const void* k, const void* v, int64_t q_elements, int64_t kv_elements,
                           unsigned* mask, int* bands, int rows, int pool, int width, hggcStream_t stream);
void store_forward_band(const float* partials, void* out, int rows, int heads, int group,
                        int64_t row_stride, hggcStream_t stream);
void band_softmax(const float* scores, const unsigned* mask, void* probability_parts, float* lse,
                  int rows, int group, int heads, int first, int key_base, int keys, int total,
                  int words, hggcStream_t stream);
} // namespace qsa
