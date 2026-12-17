// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "physical_forward.h"
#include <torch/version.h>

#if TORCH_VERSION_MAJOR > 2 || (TORCH_VERSION_MAJOR == 2 && TORCH_VERSION_MINOR >= 10)
#include <algorithm>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/core/impl/LocalDispatchKeySet.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include "physical_forward_kernels.h"

namespace qsa {
static void forward_bands(
    const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const unsigned* bits,
    const int* meta, int bands, int words, const at::Tensor& result, float* lse, hggcStream_t stream) {
    const int64_t total = q.size(0), heads = q.size(1), kv = k.size(2);
    const int64_t pool = k.size(0) * k.size(1), group = heads / kv;
    const auto query = q.view({total, kv, group, 256}).transpose(0, 1).contiguous();
    const auto key = k.view({pool, kv, 256}).transpose(0, 1).contiguous();
    const auto value = v.view({pool, kv, 256}).transpose(0, 1).contiguous();
    for (int i = 0; i < bands; ++i) {
        const int first = i * kQueryBand;
        const int rows = std::min<int64_t>(kQueryBand, total - first);
        const int* band = meta + 1 + 3 * i;
        const int start = pool - band[0], keys = band[1] + 1 - start;
        const auto a = query.narrow(1, first, rows).view({kv, rows * group, 256});
        const auto scores = at::bmm(a, key.narrow(1, start, keys).transpose(1, 2), at::kFloat);
        // Two adjacent probability rows represent p = bf16(p) + bf16(residual).
        // A single FP32-output GEMM applies both to the same V stripe.
        auto p = at::empty({kv, 2 * rows * group, keys}, q.options());
        band_softmax(scores.data_ptr<float>(), bits, p.data_ptr(), lse,
                     rows, group, heads, first, start, keys, total, words, stream);
        const auto partial = at::bmm(p, value.narrow(1, start, keys), at::kFloat);
        store_forward_band(partial.data_ptr<float>(), result.data_ptr<at::BFloat16>() + first * result.stride(0),
                           rows, heads, group, result.stride(0), stream);
    }
}

bool try_physical_forward(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                          const at::Tensor& table, const at::Tensor& lengths, const at::Tensor& cu_q,
                          at::Tensor& out, at::Tensor& lse) {
    const int64_t total = q.size(0), heads = q.size(1), kv = k.size(2);
    const int64_t pool = k.size(0) * k.size(1), width = table.size(-1), group = heads / kv;
    if (q.size(2) != 256 || v.size(3) != 256 ||
        q.scalar_type() != at::kBFloat16 || cu_q.numel() != total + 1 || lengths.numel() != total ||
        !q.is_contiguous() || !k.is_contiguous() || !v.is_contiguous() ||
        !cu_q.is_contiguous() || !lengths.is_contiguous() || table.stride(-1) != 1 ||
        k.device() != q.device() || v.device() != q.device() || table.device() != q.device() ||
        cu_q.device() != q.device() || lengths.device() != q.device() || out.device() != q.device() ||
        !out.is_contiguous() ||
        c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
        return false;
    }
    // For a causal prefix the typical scanned range is half the pool. Avoid
    // constructing masks for sparse inputs well below the 1:3 cutoff below.
    if (kv > kKVHeadsPerBatch &&
        !enough_selected_keys(lengths.cpu().data_ptr<int>(), total, std::min(pool / 6, width * 2 / 3))) {
        return false;
    }
    const int words = (pool + 31) / 32, bands = (total + kQueryBand - 1) / kQueryBand;
    auto mask = at::empty({total, words}, table.options());
    auto info = at::zeros({1 + 3 * bands}, table.options());
    auto bits = reinterpret_cast<unsigned*>(mask.data_ptr<int>());
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    prepare_forward_bands(table.data_ptr<int>(), table.stride(0), lengths.data_ptr<int>(),
                          cu_q.data_ptr<int>(), q.data_ptr(), k.data_ptr(), v.data_ptr(),
                          q.numel(), k.numel(), bits, info.data_ptr<int>(), total, pool, width, stream);
    const auto host_info = info.cpu();
    const int* meta = host_info.data_ptr<int>();
    if (meta[0]) { return false; }
    int64_t visited = 0, selected = 0;
    for (int i = 0; i < bands; ++i) {
        const int* band = meta + 1 + 3 * i;
        const auto rows = std::min<int64_t>(kQueryBand, total - i * kQueryBand);
        visited += (band[1] + 1 - (pool - band[0])) * rows;
        selected += band[2];
    }
    if (visited > 3 * selected) { return false; }

    c10::impl::ExcludeDispatchKeyGuard autocast_guard(c10::DispatchKey::AutocastCUDA);
    const bool aliased = out.is_alias_of(q) || out.is_alias_of(k) || out.is_alias_of(v) ||
                         out.is_alias_of(table) || out.is_alias_of(lengths) || out.is_alias_of(cu_q);
    auto result = aliased ? at::empty_like(out) : out;
    if (kv <= kKVHeadsPerBatch) {
        forward_bands(q, k, v, bits, meta, bands, words, result, lse.data_ptr<float>(), stream);
    } else {
        // A batch writes its own head interval directly into the full output.
        // Delay any aliased output copy until all input heads have been read.
        for (int64_t first = 0; first < kv; first += kKVHeadsPerBatch) {
            const int64_t count = std::min<int64_t>(kKVHeadsPerBatch, kv - first);
            const int64_t head = first * group, size = count * group;
            forward_bands(q.narrow(1, head, size), k.narrow(2, first, count), v.narrow(2, first, count),
                          bits, meta, bands, words, result.narrow(1, head, size),
                          lse.data_ptr<float>() + head * total, stream);
        }
    }
    if (aliased) { out.copy_(result); }
    return true;
}
} // namespace qsa
#else
namespace qsa {
bool try_physical_forward(const at::Tensor&, const at::Tensor&, const at::Tensor&,
                          const at::Tensor&, const at::Tensor&, const at::Tensor&, at::Tensor&, at::Tensor&) {
    return false;
}
} // namespace qsa
#endif
