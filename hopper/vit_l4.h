/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 ******************************************************************************/

/******************************************************************************
 * hd=192 PPU backward (mainloop_bwd_h192.hpp): Q / K / V / dO are stored in smem as AIU pieces
 * so that the four 8x8 matrices of every x4 fragment load fall into different 1 KB tsm groups.
 * This permutes the head dimension in 8-column chunks: the GEMMs see 12 "atoms" of 16 logical
 * columns, atom a = two 8-column gmem chunks
 *   a < 8:  gmem columns 8a..8a+7 (cube 0) and 64+8a..64+8a+7 (cube 1)
 *   a >= 8: gmem columns 128+8(a-8).. (half 2a) and 160+8(a-8).. (half 2b)
 * S / dP sum over the head dim and are unaffected; the dQ / dK / dV columns come out in logical
 * order and are put back in gmem order when they are written (vit_l4_store below).
 ******************************************************************************/
#pragma once

#include "cute/tensor.hpp"

namespace flash {

// gmem column of logical head-dim column L (L % 8 == 0 for a 16-byte chunk: the 8 columns of a
// chunk stay contiguous)
CUTE_HOST_DEVICE constexpr int h192_gcol(int L) {
    return (L >> 4) < 8 ? (((L >> 3) & 1) << 6) + ((L >> 4) << 3) + (L & 7)
                        : 128 + (((L >> 3) & 1) << 5) + (((L >> 4) - 8) << 3) + (L & 7);
}

// Store the per-thread 16-byte chunks r(_, m, k) (logical column order, coordinates c(_0, m, k) =
// (row, column) of the same partition) into the gmem tile g at gmem column h192_gcol(column);
// rows >= max_rows and gmem columns >= d are skipped.
template <int kHD = 192, class TensorR, class TensorG, class TensorC>
CUTLASS_DEVICE void vit_l4_store(TensorR const& r, TensorG& g, TensorC const& c, int const d, int const max_rows) {
    using namespace cute;
    static_assert(kHD == 192, "vit_l4_store: hd=192 column order only");
    static_assert(decltype(size<0>(r))::value * sizeof_bits<typename TensorR::value_type>::value == 128, "16-byte chunks");
    #pragma unroll
    for (int m = 0; m < size<1>(r); ++m) {
        #pragma unroll
        for (int k = 0; k < size<2>(r); ++k) {
            int const row = get<0>(c(_0{}, m, k));
            int const gc = h192_gcol(get<1>(c(_0{}, m, k)));
            if (row < max_rows && gc < d) {
                *reinterpret_cast<cute::uint128_t*>(&g(row, gc)) =
                    *reinterpret_cast<cute::uint128_t const*>(raw_pointer_cast(r(_, m, k).data()));
            }
        }
    }
}

}  // namespace flash