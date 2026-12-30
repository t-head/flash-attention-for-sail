// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "bsa/forward.h"
#include "softmax.h"

namespace flash::bsa {

using namespace cute;
using Element = cutlass::bfloat16_t;
constexpr int kTileN = 32;

template <bool Linear, typename Tensor>
__device__ __forceinline__ void update_probabilities(Softmax<2> &softmax, Tensor &scores) {
    auto rc = make_tensor(scores.data(), convert_layout_acc_rowcol(scores.layout()));
    // The online path subtracts first so a large scale cannot overflow
    // the log2 maximum. Only the checked linear path uses a scaled reference.
    #pragma unroll
    for (int m = 0; m < size<0>(rc); ++m) {
        #pragma unroll
        for (int n = 0; n < size<1>(rc); ++n) {
            float const a = rc(m, n);
            float const z = softmax.row_max(m);
            float const r = softmax.softmax_scale_log2;
            rc(m, n) = exp2f(Linear ? a * r - z * r : (a - z) * r);
        }
    }
    flash::reduce_sum<false, /*warp_reduce=*/false>(rc, softmax.row_sum);
}

// AIU moves the two 64-column halves to consecutive swizzled tiles.
// The descriptor zero-fills invalid rows so NaN padding cannot reach PV.
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
template <int N>
__device__ __forceinline__ void load_tile(Element *dst, Element const *src, int rows, int stride) {
    AiuDesc desc;
    desc.init(nullptr, rows, 128, stride);
    using Load = PPU0015_AIU_LOAD<C<N * 64 * 16>, Element, false, N, 64>;
    Load::copy(dst, src, desc, 0, 0);
    Load::copy(dst + N * 64, src, desc, 64, 0);
}
#endif

// One CTA owns an entire Q64 row of the block table. Each warp keeps 16
// queries and their FP32 output accumulators live across the selected blocks.
template <bool Linear>
__device__ __forceinline__ bool run_row(Params p, Element *buf) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    int64_t const row = blockIdx.x;
    int const bh = int(row) / int(p.q_blocks);
    int64_t const batch = bh / int(p.heads);
    int64_t const head = bh % int(p.heads);
    int64_t const q_start = (batch * p.q_blocks + int(row) % int(p.q_blocks)) * 64;
    int64_t const q_offset = (q_start * p.heads + head) * 128;
    auto layout = make_layout(make_shape(_64{}, _128{}), make_stride(p.heads * 128, _1{}));
    auto const *Q = static_cast<Element const *>(p.q) + q_offset;
    auto O = make_tensor(make_gmem_ptr(static_cast<Element *>(p.out) + q_offset), layout);

    auto mma = make_tiled_mma(MMA_Atom<PPU0015_16x16x16_F32BF16BF16F32_TN>{},
                              Layout<Shape<_4, _1, _1>>{});
    auto thr = mma.get_slice(threadIdx.x);
    int const warp = __ppu_read_firstlane(threadIdx.x / 32);
    int const stride = p.heads * 128;
    constexpr int N = kTileN;
    constexpr int tile_size = N * 128;

    // Each KV64 entry spans at most two KV32 tiles. Q starts in the last
    // two buffers, then lives in registers until the row is complete.
    auto smem_k = buf;
    auto smem_q = buf + tile_size;
    auto smem_layout = tile_to_shape(Layout<Shape<_8, _64>, Stride<_64, _1>>{}, Shape<_64, _128>{});
    auto kv_layout = tile_to_shape(Layout<Shape<_8, _64>, Stride<_64, _1>>{}, Shape<Int<N>, _128>{});
    auto sQ = make_tensor(make_smem_ptr(smem_q), smem_layout);
    auto sK = make_tensor(make_smem_ptr(smem_k), kv_layout);
    // Anchor V at its first bank to keep the rotating offset relative.
    auto sVt = make_tensor(make_smem_ptr(smem_q), composition(kv_layout,
        make_ordered_layout(Shape<_128, Int<N>>{}, Step<_2, _1>{})));
    using QLoad = Copy_Atom<PPU0015_TSM_LD_SWZL<Element, 64, 64, false, false, 1>, Element>;
    using KLoad = Copy_Atom<PPU0015_TSM_LD_SWZL<Element, N, 64, true, false, 2>, Element>;
    using VLoad = Copy_Atom<PPU0015_TSM_LD_SWZL<Element, N, 64, true, true, 2>, Element>;
    auto q_copy = make_tiled_copy_A(QLoad{}, mma);
    auto k_copy = make_tiled_copy_B(KLoad{}, mma);
    auto v_copy = make_tiled_copy_B(VLoad{}, mma);
    auto tq = q_copy.get_thread_slice(warp * 32);
    auto tk = k_copy.get_thread_slice(warp * 32);
    auto tv = v_copy.get_thread_slice(warp * 32);
    auto q = thr.partition_fragment_A(sQ);
    auto k = thr.partition_fragment_B(sK);
    auto v = thr.partition_fragment_B(sVt);

    auto out = partition_fragment_C(mma, shape(O));
    clear(out);
    auto tile = make_shape(_64{}, Int<N>{});
    auto coords = thr.partition_C(make_identity_tensor(tile));
    Softmax<2> softmax(p.scale * float(M_LOG2E));
    fill(softmax.row_max, -INFINITY);
    clear(softmax.row_sum);
    int64_t const count = p.counts ? min(p.capacity, int64_t(p.counts[row])) : p.count;
    if constexpr (Linear) {
        // Every warp verifies the same prefix. Width alone cannot tell us
        // whether this row contains gaps, permutations or repeated IDs.
        bool ok = true;
        for (int64_t i = threadIdx.x % 32; i < count; i += 32) {
            ok &= p.indices[row * p.capacity + i] == i;
        }
        if (!__all_sync(0xffffffffu, ok)) { return false; }
    }
    int64_t slot = 0;
    int64_t offset = 0;
    int valid = 0;
    // Skip invalid IDs and empty prefixes, preserving order and multiplicity.
    auto advance = [&] {
        if constexpr (Linear) {
            if (slot >= 2 * count) { return false; }
            offset = ((batch * p.kv_blocks * 64 + (slot++) * N) * p.heads + head) * 128;
            valid = N;
            return true;
        }
        if (valid > N) {
            offset += int64_t(N) * stride;
            valid -= N;
            return true;
        }
        while (slot < count) {
            int const block = p.indices[row * p.capacity + slot++];
            if (block < 0 || block >= p.kv_blocks) { continue; }
            valid = p.sizes ? min(64, p.sizes[block]) : 64;
            if (valid <= 0) { continue; }
            offset = ((batch * p.kv_blocks + block) * 64 * p.heads + head) * 128;
            return true;
        }
        return false;
    };
    bool more = advance();
    auto load_k = [&](int bank) {
        if (warp == 1) { load_tile<N>(buf + bank, static_cast<Element const *>(p.k) + offset, valid, stride); }
    };
    auto load_v = [&](int bank) {
        if (warp == 2) { load_tile<N>(buf + bank, static_cast<Element const *>(p.v) + offset, valid, stride); }
    };
    if (more) {
        if (warp == 0) { load_tile<64>(smem_q, Q, 64, stride); }
        load_k(0);
        cute::cp_async_fence();
        flash::cp_async_wait<0>();
        __syncthreads();
        auto qr = tq.retile_D(q);
        cute::copy(q_copy, tq.partition_S(make_mix_tensor_like(sQ)), qr);
        __syncthreads();
        load_v(tile_size);
        cute::cp_async_fence();
    }

    // Rotate K, V and a spare tile. The first wait retires V while next K
    // is in flight. The second retires next K while next V is in flight.
    // Commit even on the final iteration to keep both wait distances valid.
    bool first = true;
    int kb = 0, vb = tile_size, spare = 2 * tile_size;
    while (more) {
        int const prefix = valid;
        more = advance();
        auto ks = tk.partition_S(make_mix_tensor_like(make_tensor(sK.data() + kb, sK.layout())));
        auto vs = tv.partition_S(make_mix_tensor_like(make_tensor(sVt.data() + (vb - tile_size), sVt.layout())));
        if (more) { load_k(spare); }
        cute::cp_async_fence();
        auto scores = partition_fragment_C(mma, tile);
        clear(scores);
        flash::gemm_rs_sm80(scores, q, k, ks, mma, k_copy, tk);
        flash::cp_async_wait<1>();
        __syncthreads();
        if (more) { load_v(kb); }
        cute::cp_async_fence();
        int const prev_k = kb;
        kb = spare;
        spare = vb;
        vb = prev_k;
        if (!Linear && prefix < N) {
            #pragma unroll
            for (int j = 0; j < size(scores); ++j) {
                if (get<1>(coords(j)) >= prefix) { scores(j) = -INFINITY; }
            }
        }
        if constexpr (Linear) {
            if (first) {
                softmax.max_get_scale<true>(scores);
                first = false;
            }
            update_probabilities<true>(softmax, scores);
        } else {
            auto scale = softmax.max_get_scale<false>(scores);
            update_probabilities<false>(softmax, scores);
            if (__any_sync(0xffffffffu, scale(0) != 1.f || scale(1) != 1.f)) {
                softmax.rescale_o(out, scale);
            }
        }

        auto probs = make_tensor(scores.data(), convert_layout_acc_Aregs<decltype(mma)>(scores.layout()));
        auto a = make_tensor_like<Element>(probs);
        convert_type_out(probs, a);
        flash::gemm_rs_sm80(out, a, v, vs, mma, v_copy, tv);
        flash::cp_async_wait<1>();
        __syncthreads();
    }
    flash::cp_async_wait<0>();
    __syncthreads();
    if constexpr (Linear) {
        // A fixed first-tile maximum saves repeated reductions. Bound the
        // scaled reference and partial sums, and reject overflow in PV.
        // A failed vote replays the whole row before any output is stored.
        bool ok = true;
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            ok &= fabsf(softmax.row_max(m) * softmax.softmax_scale_log2) <= 32.f
                  && softmax.row_sum(m) >= 0.f && softmax.row_sum(m) < 0x1p16f;
        }
        #pragma unroll
        for (int j = 0; j < size(out); ++j) { ok &= isfinite(out(j)); }
        // K has no remaining readers. Its storage is disjoint from sO.
        auto flags = reinterpret_cast<int *>(buf);
        bool const ready = __all_sync(0xffffffffu, ok);
        if (threadIdx.x % 32 == 0) { flags[threadIdx.x / 32] = ready; }
        __syncthreads();
        if (!(flags[0] && flags[1] && flags[2] && flags[3])) { return false; }
    }
    softmax.rescale_o(out, softmax.finalize());
    auto result = make_tensor_like<Element>(out);
    convert_type_out(out, result);
    // Reuse Q storage to coalesce the output into 128-bit stores.
    auto sO = make_tensor(make_smem_ptr(smem_q), composition(Swizzle<3, 3, 3>{}, smem_layout));
    copy(recast<uint32_t>(result), recast<uint32_t>(thr.partition_C(sO)));
    __syncthreads();
    auto store = make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                                 Layout<Shape<_16, _8>, Stride<_8, _1>>{}, Layout<Shape<_1, _8>>{});
    auto lane = store.get_slice(threadIdx.x);
    copy(store, lane.partition_S(sO), lane.partition_D(O));
    // Softmax reduces across each group of four lanes. Store its LSE once.
    if (p.lse && threadIdx.x % 4 == 0) {
        auto rc = make_tensor(coords.data(), convert_layout_acc_rowcol(coords.layout()));
        #pragma unroll
        for (int m = 0; m < size(softmax.row_sum); ++m) {
            p.lse[row * 64 + get<0>(rc(m, 0))] = softmax.row_sum(m);
        }
    }
#endif
    return true;
}

__global__ void __launch_bounds__(128, 5) forward(Params p) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    __shared__ __align__(128) Element buf[3 * kTileN * 128];
    // Only unmasked, fixed-count rows can use the contiguous prefix path.
    if (!p.counts && !p.sizes && p.count > 0 && p.count <= p.kv_blocks && p.scale <= 1.f) {
        if (run_row<true>(p, buf)) { return; }
        __syncthreads();
    }
    run_row<false>(p, buf);
#endif
}

void launch(Params const &params, int num_rows, hggcStream_t stream) {
    forward<<<num_rows, 128, 0, stream>>>(params);
}

}  // namespace flash::bsa
