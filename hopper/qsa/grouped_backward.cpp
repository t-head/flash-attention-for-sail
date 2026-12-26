// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "grouped_backward.h"
#include "dispatch.h"
#include <algorithm>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>

namespace qsa {
#ifndef FLASHATTENTION_DISABLE_BACKWARD
// Only skip whole windows. Preserve the reduction boundaries of every live key.
struct KVRange { int begin, end; };

// Single-window groups own dQ. Multi-window groups accumulate partial dQ in FP32.
static void atomic_backward(Flash_bwd_params& p, const at::Tensor& k, at::Tensor& dq, int pool,
                            KVRange active, const int* bounds, hggcStream_t stream) {
    constexpr int rows = QsaKVWindow::kRows;
    auto dk = at::zeros(k.sizes(), k.options().dtype(at::kFloat));
    auto dv = at::zeros_like(dk);
    p.dk_accum_ptr = dk.data_ptr();
    p.dv_accum_ptr = dv.data_ptr();
    at::Tensor partial_dq;
    if (pool <= rows) {
        dq.zero_();
        p.dq_accum_ptr = nullptr;
        auto counter = at::zeros({}, dq.options().dtype(at::kInt));
        p.tile_count_semaphore = counter.data_ptr<int>();
        run_qsa_atomic_sequence(p, {}, stream);
    } else {
        partial_dq = at::zeros(dq.sizes(), dq.options().dtype(at::kFloat));
        p.dq_accum_ptr = partial_dq.data_ptr();
        p.tile_count_semaphore = nullptr;
        for (int first = active.begin; first < active.end; first += rows) {
            QsaKVWindow window{first, std::min(rows, pool - first), bounds};
            run_qsa_atomic_sequence(p, window, stream);
        }
    }
    convert_qsa_bwd(p, stream);
}

// Reuse bounded private dK/dV planes in stream order. Only dQ spans windows.
static void ordered_backward(Flash_bwd_params& p, at::Tensor& dq, int pool, int rows, int planes,
                             KVRange active, const int* bounds, hggcStream_t stream) {
    const auto fp32 = dq.options().dtype(at::kFloat);
    at::Tensor partial_dq;
    if (pool > rows) {
        partial_dq = at::zeros(dq.sizes(), fp32);
        p.dq_accum_ptr = partial_dq.data_ptr();
    } else {
        dq.zero_();
    }
    if (active.begin > 0 || active.end < pool) {
        // dK/dV are empty on entry. Skipped windows have no contributions.
        const size_t bytes = size_t(pool) * p.h_k * kDim * sizeof(at::BFloat16);
        C10_CUDA_CHECK(hggcMemsetAsync(p.dk_ptr, 0, bytes, stream));
        C10_CUDA_CHECK(hggcMemsetAsync(p.dv_ptr, 0, bytes, stream));
    }
    auto dk = at::empty({planes, rows, p.h_k, kDim}, fp32);
    auto dv = at::empty_like(dk);
    for (int first = active.begin; first < active.end; first += rows) {
        QsaKVWindow window{first, std::min(rows, pool - first), bounds};
        dk.zero_();
        dv.zero_();
        run_qsa_bwd_planes(p, window, planes, dk.data_ptr<float>(), dv.data_ptr<float>(),
                           first + window.rows == active.end, stream);
    }
}

bool try_grouped_backward(const Flash_bwd_params& params, const at::Tensor& q, const at::Tensor& k,
                          const at::Tensor& out, const at::Tensor& dout, at::Tensor& dq, hggcStream_t stream) {
    int rows = QsaKVWindow::kRows;
    int planes = 0;
    if (params.deterministic) {
        planes = qsa_deterministic_kv_planes(params, rows);
        if (!planes) { return false; }
    } else if (!qsa_atomic_sequence_candidate(params)) {
        return false;
    }

    // Keep the normalized lengths and temporary workspace local to this call.
    Flash_bwd_params p = params;
    const int pool = params.num_pages * params.page_size;
    KVRange active{0, pool};
    at::Tensor bounds, prefixes;
    if ((params.deterministic || pool > rows) && QsaKVWindow::supports(params)) {
        // Validate once before touching the output. A host decision cannot be captured.
        if (!q.is_contiguous() || !out.is_contiguous() || !dout.is_contiguous() ||
            c10::cuda::currentStreamCaptureStatusMayInitCtx() != c10::cuda::CaptureStatus::None) {
            return false;
        }
        const auto options = q.options().dtype(at::kInt);
        auto invalid = at::zeros({}, options);
        if (QsaKVWindow::packed(p)) {
            // The bounds reduction also runs when validation rejects a row.
            bounds = at::zeros({p.total_q, 2}, options);
            prefixes = at::empty({2LL * p.total_q + 1}, options);
            expand_causal_prefixes(p, prefixes.data_ptr<int>(), invalid.data_ptr<int>(), stream);
        } else if (pool > rows) {
            bounds = at::empty({p.total_q, 2}, options);
        }
        validate_grouped_sequence(p, invalid.data_ptr<int>(),
                                  bounds.defined() ? bounds.data_ptr<int>() : nullptr, stream);
        if (prefixes.defined()) {
            // Physical IDs may be arbitrary even when the causal prefixes are short.
            const auto [lo, hi] = at::aminmax(bounds);
            auto status = at::stack({invalid, lo, hi}).cpu();
            const int* data = status.data_ptr<int>();
            if (data[0]) { return false; }
            active.begin = data[1] / rows * rows;
            active.end = std::min(pool, (data[2] / rows + 1) * rows);
        } else if (invalid.item<int>()) {
            return false;
        }
    }

    const int* ranges = bounds.defined() ? bounds.data_ptr<int>() : nullptr;
    if (p.deterministic) { ordered_backward(p, dq, pool, rows, planes, active, ranges, stream); }
    else { atomic_backward(p, k, dq, pool, active, ranges, stream); }
    return true;
}
#endif
} // namespace qsa
