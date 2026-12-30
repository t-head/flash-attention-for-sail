// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cmath>
#include <limits>
#include <optional>
#include <tuple>

#include <ATen/ATen.h>
#include <ATen/core/grad_mode.h>
#include <ATen/cuda/CUDAContextLight.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/library.h>

#include "bsa/forward.h"

namespace flash::bsa {

using Tensor = at::Tensor;
using OptionalTensor = std::optional<Tensor>;

inline std::tuple<Tensor, OptionalTensor> forward(
        Tensor const &q, Tensor const &k, Tensor const &v, Tensor const &indices,
        OptionalTensor const &sizes, OptionalTensor const &counts,
        std::optional<int64_t> fixed_count, double scale, bool return_lse) {
    auto check = [&](Tensor const &t, at::ScalarType dtype, char const *name) {
        TORCH_CHECK(t.device() == q.device(), name, " must be on the same device as q");
        TORCH_CHECK(t.scalar_type() == dtype, name, " must have dtype ", dtype);
        TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
    };
    check(q, at::kBFloat16, "q");
    check(k, at::kBFloat16, "k");
    check(v, at::kBFloat16, "v");
    check(indices, at::kInt, "q2k_block_index");
    TORCH_CHECK(!at::GradMode::is_enabled() || !(q.requires_grad() || k.requires_grad() || v.requires_grad()),
                "Block-sparse attention only supports inference");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && k.sizes() == v.sizes(),
                "Expected 4D BSHD tensors with matching k and v shapes");
    auto const batch = q.size(0), sq = q.size(1), heads = q.size(2), sk = k.size(1);
    TORCH_CHECK(batch > 0 && heads > 0 && k.size(0) == batch && k.size(2) == heads &&
                q.size(3) == 128 && k.size(3) == 128, "Expected MHA with head dimension 128");
    TORCH_CHECK(sq > 0 && sk > 0 && sq % 64 == 0 && sk % 64 == 0,
                "Sequence lengths must be positive multiples of 64");
    TORCH_CHECK(indices.dim() == 4 && indices.size(0) == batch && indices.size(1) == heads &&
                indices.size(2) == sq / 64, "Expected q2k_block_index of shape [B, H, Sq/64, W]");
    auto const capacity = indices.size(3);
    TORCH_CHECK(!(counts && fixed_count), "Specify only one of q2k_block_nums and block_sparse_num");
    auto const count = fixed_count.value_or(capacity);
    TORCH_CHECK(count >= 0 && count <= capacity, "block_sparse_num must be in [0, W]");
    if (counts) {
        check(*counts, at::kInt, "q2k_block_nums");
        TORCH_CHECK(counts->sizes() == indices.sizes().slice(0, 3),
                    "Expected q2k_block_nums of shape [B, H, Sq/64]");
    }
    if (sizes) {
        check(*sizes, at::kInt, "block_sizes");
        TORCH_CHECK(sizes->dim() == 1 && sizes->size(0) == sk / 64, "Expected block_sizes of shape [Sk/64]");
    }
    TORCH_CHECK(float(scale) > 0.f && std::isfinite(float(scale) * float(M_LOG2E)),
                "softmax_scale must be positive and finite in FP32");
    int64_t const rows = batch * heads * (sq / 64);
    TORCH_CHECK(rows <= std::numeric_limits<int>::max(), "Too many query blocks");

    auto out = at::empty_like(q);
    OptionalTensor lse;
    if (return_lse) {
        lse = at::empty({batch, heads, sq}, q.options().dtype(at::kFloat));
    }
    if (!q.is_meta()) {
        at::cuda::CUDAGuard guard(q.device());
        auto const *props = at::cuda::getCurrentDeviceProperties();
        TORCH_CHECK(props->major == 8 && props->minor == 9, "Block-sparse attention requires PPU SM89");
        Params params{q.data_ptr(), k.data_ptr(), v.data_ptr(), out.data_ptr(),
                      lse ? lse->data_ptr<float>() : nullptr, indices.data_ptr<int>(),
                      sizes ? sizes->data_ptr<int>() : nullptr, counts ? counts->data_ptr<int>() : nullptr,
                      heads, sq / 64, sk / 64, capacity, count, float(scale)};
        launch(params, int(rows), at::cuda::getCurrentCUDAStream().stream());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {out, lse};
}

}  // namespace flash::bsa
