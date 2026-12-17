// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once
#include <ATen/core/Tensor.h>
#include <optional>
#include <tuple>

namespace qsa {
using Gradients = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

// Return nullopt when the request needs the ordinary indexed MMA backward.
// For short prefixes, indexed_width excludes columns ignored by every query.
std::optional<Gradients> try_physical_backward(
    const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& out, const at::Tensor& lse, const at::Tensor& indices,
    const at::Tensor& cu_q, const at::Tensor& lengths, float scale, bool deterministic, int& indexed_width);
}
