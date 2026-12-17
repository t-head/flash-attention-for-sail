// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "physical_backward.h"
#include <torch/version.h>

#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 10)
#include <algorithm>
#include <array>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include "physical_backward_kernels.h"

namespace qsa {

static Gradients backward_stripes(
    const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& out, const at::Tensor& lse, const unsigned* words,
    const at::Tensor& lengths, float scale, at::Tensor delta, hggcStream_t stream) {
    const int heads = q.size(1), kv_heads = k.size(2);
    auto grouped_query = [kv_heads](const at::Tensor& x) {
        return x.view({kSequence, kv_heads, kGroup, kDim}).transpose(0, 1).contiguous();
    };
    auto grouped_kv = [kv_heads](const at::Tensor& x) {
        return x.view({kSequence, kv_heads, kDim}).transpose(0, 1).contiguous();
    };
    const auto query = grouped_query(q);
    const auto dout_grouped = grouped_query(dout);
    const auto key = grouped_kv(k);
    const auto value = grouped_kv(v);
    if (!delta.defined()) { delta = (dout.to(at::kFloat) * out.to(at::kFloat)).sum(-1); }
    auto dq = at::zeros(query.sizes(), q.options().dtype(at::kFloat));
    auto dk = at::empty_like(key);
    auto dv = at::empty_like(value);

    // Each physical KV stripe owns dK/dV. Causality lets us skip the query
    // prefix before this stripe. Only dQ accumulates across stripes, in FP32.
    for (int first = 0; first < kSequence; first += kStripe) {
        const int rows = kSequence - first;
        const std::array<int64_t, 3> shape{kv_heads, rows * kGroup, kDim};
        const auto q_rows = query.narrow(1, first, rows).view(shape);
        const auto grad_rows = dout_grouped.narrow(1, first, rows).view(shape);
        const auto k_stripe = key.narrow(1, first, kStripe);
        const auto v_stripe = value.narrow(1, first, kStripe);
        const auto score = at::bmm(q_rows, k_stripe.transpose(1, 2), at::kFloat);
        const auto dp = at::bmm(grad_rows, v_stripe.transpose(1, 2), at::kFloat);
        auto prob = at::empty(score.sizes(), q.options());
        auto ds = at::empty_like(prob);
        materialize_weights(score.data_ptr(), dp.data_ptr(), words, lse.data_ptr<float>(),
                            delta.data_ptr<float>(), lengths.data_ptr<int>(), prob.data_ptr(),
                            ds.data_ptr(), first, rows, scale, heads, stream);
        if (kv_heads == 1) {
            // With one local KV head these slices are contiguous. Apply the
            // scale and FP32 accumulation in the GEMM epilogue.
            auto dq_rows = dq.narrow(1, first, rows).view(shape);
            auto dk_rows = dk.narrow(1, first, kStripe);
            auto dv_rows = dv.narrow(1, first, kStripe);
            at::baddbmm_out(dq_rows, dq_rows, ds, k_stripe, at::kFloat, first ? 1.f : 0.f, scale);
            at::baddbmm_out(dk_rows, dk_rows, ds.transpose(1, 2), q_rows, 0.f, scale);
            at::bmm_out(dv_rows, prob.transpose(1, 2), grad_rows);
        } else {
            dq.narrow(1, first, rows).view(shape).add_(at::bmm(ds, k_stripe, at::kFloat), scale);
            dk.narrow(1, first, kStripe).copy_(at::bmm(ds.transpose(1, 2), q_rows, at::kFloat).mul_(scale));
            dv.narrow(1, first, kStripe).copy_(at::bmm(prob.transpose(1, 2), grad_rows));
        }
    }
    return Gradients{dq.transpose(0, 1).reshape_as(q).to(q.scalar_type()),
                     dk.transpose(0, 1).reshape_as(k), dv.transpose(0, 1).reshape_as(v)};
}

std::optional<Gradients> try_physical_backward(
    const at::Tensor& dout, const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
    const at::Tensor& out, const at::Tensor& lse, const at::Tensor& indices,
    const at::Tensor& cu_q, const at::Tensor& lengths, float scale, bool deterministic, int& indexed_width) {
    const int heads = q.size(1), kv_heads = k.size(2);
    if (!training_gqa8(q.size(0), k.size(0) * k.size(1), indices.size(2), heads, kv_heads) ||
        lengths.numel() != kSequence || scale != 0.0625f || q.scalar_type() != at::kBFloat16 ||
        !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() ||
        !out.is_contiguous() || !dout.is_contiguous() || !lse.is_contiguous() ||
        c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
        return std::nullopt;
    }

    if (kv_heads > kKVHeadsPerBatch) {
        const auto host_lengths = lengths.cpu();
        const int* counts = host_lengths.data_ptr<int>();
        if (!enough_selected_keys(counts, kSequence, kStripe / 8)) {
            // Indexed MMA can skip whole tiles past the longest active prefix.
            if (!deterministic) {
                const int longest = *std::max_element(counts, counts + kSequence);
                indexed_width = std::clamp(longest, 1, kWidth);
            }
            return std::nullopt;
        }
    }

    if (!deterministic) { return std::nullopt; }

    // Membership validation needs a host decision. No synchronization or
    // additional workspace is incurred for other shapes or graph capture.
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    auto mask = at::empty({kSequence, kWords}, indices.options());
    auto invalid = at::zeros({}, indices.options());
    auto words = reinterpret_cast<unsigned*>(mask.data_ptr<int>());
    prepare_mask(indices.data_ptr<int>(), indices.stride(0), lengths.data_ptr<int>(), cu_q.data_ptr<int>(),
                 lse.data_ptr<float>(), words, invalid.data_ptr<int>(), heads, stream);
    at::Tensor delta;
    // Keep the two-head reduction order for the existing paired GEMMs.
    if (kv_heads != 2) {
        delta = at::empty({kSequence, heads}, q.options().dtype(at::kFloat));
        prepare_checked_delta(q.data_ptr(), dout.data_ptr(), out.data_ptr(), k.data_ptr(), v.data_ptr(),
                              delta.data_ptr<float>(), invalid.data_ptr<int>(), heads, stream);
    } else {
        validate_operands(q.data_ptr(), dout.data_ptr(), out.data_ptr(), k.data_ptr(), v.data_ptr(),
                          invalid.data_ptr<int>(), heads, stream);
    }
    if (invalid.item<int>()) {
        return std::nullopt;
    }

    // The saved tensors determine GEMM precision even when called under AMP.
    c10::impl::ExcludeDispatchKeyGuard autocast_guard(c10::DispatchKey::AutocastCUDA);
    if (kv_heads <= kKVHeadsPerBatch) {
        return backward_stripes(dout, q, k, v, out, lse, words, lengths, scale, delta, stream);
    }

    // Each KV head owns exactly eight Q heads. Processing them independently
    // keeps the fused single-head GEMM epilogue and bounds the stripe workspace.
    auto dq = at::empty_like(q);
    auto dk = at::empty_like(k);
    auto dv = at::empty_like(v);
    for (int first = 0; first < kv_heads; ++first) {
        const int head = first * kGroup;
        auto [dq_batch, dk_batch, dv_batch] = backward_stripes(
            dout.narrow(1, head, kGroup), q.narrow(1, head, kGroup),
            k.narrow(2, first, 1), v.narrow(2, first, 1),
            out.narrow(1, head, kGroup), lse.narrow(0, head, kGroup),
            words, lengths, scale, delta.narrow(1, head, kGroup).contiguous(), stream);
        dq.narrow(1, head, kGroup).copy_(dq_batch);
        dk.narrow(2, first, 1).copy_(dk_batch);
        dv.narrow(2, first, 1).copy_(dv_batch);
    }
    return Gradients{dq, dk, dv};
}
} // namespace qsa

#else
namespace qsa {
// FP32-output BF16 bmm is available from Torch 2.10.
std::optional<Gradients> try_physical_backward(
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&,
    const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, const at::Tensor&, float, int&) {
    return std::nullopt;
}
} // namespace qsa
#endif
