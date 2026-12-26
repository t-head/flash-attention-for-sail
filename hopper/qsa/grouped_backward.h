// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once
#include <cstdint>
#include <hggc_runtime.h>
#include "flash.h"

namespace at { class Tensor; }

namespace qsa {
constexpr int kDim = 256;

// A false return leaves the indexed backward's parameters and outputs untouched.
bool try_grouped_backward(const Flash_bwd_params& params, const at::Tensor& q, const at::Tensor& k,
                          const at::Tensor& out, const at::Tensor& dout, at::Tensor& dq, hggcStream_t stream);
} // namespace qsa
