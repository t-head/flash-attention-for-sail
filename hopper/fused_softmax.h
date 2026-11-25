/******************************************************************************
 * Fused softmax for FP8 non-causal dense attention (PPU1.5 / sm_89).
 *
 * Replaces exp2 with a Schraudolph bit-fill on the f32 pattern, whose u32 value
 * is the bit pattern of 2^(x - m + Max_offset) (bias 127, 23-bit fraction):
 *
 *     q = u32_rn(2^23 * ((x - m) * softmax_scale_log2 + 127 - eps + Max_offset))
 *     p = bitcast_f32(q)
 *
 * The row max m is frozen after the first tile. A later tile whose shifted
 * score would overflow the pattern rolls m back by a whole number of octaves
 * (Delta); the O rescale factor 2^-Delta is returned through the existing
 * `scores_scale` channel, so the mainloop's rescale_o applies it. row_max stays
 * in the *raw score* domain, so finalize() (and hence the LSE formula) is
 * identical to flash::Softmax.
 *
 * The row sum l is not reduced on the VALU: an 8-wide ones column in the PV
 * GEMM's B operand makes the MMA produce P.1 (see gemm_sum_accumulate),
 * which is one operand swap in the P packer instead of a per-element add.
 ******************************************************************************/

#pragma once

#include <cmath>

#include <cute/tensor.hpp>

#include <cutlass/numeric_types.h>

#include "utils.h"
#include "softmax.h"

namespace flash {

using namespace cute;

// Max-first ordering of online_softmax: pass 1 reduces the RAW scores (FALU
// only), pass 2 issues FMA(FALU)+cvt(IALU) pairs, rebalancing the two pipes and
// shortening the softmax->MMA critical path (Wan FP8: -2.5%, numerically
// equivalent to the FMA-first split). Set false to restore the FMA-first split.
#ifndef FA_FUSED_MAX_FIRST
#define FA_FUSED_MAX_FIRST true
#endif

template <typename Engine, typename Layout, typename EngineOut>
CUTLASS_DEVICE void convert_type_out_e4m3x2(Tensor<Engine, Layout> const &tensor,
                                            Tensor<EngineOut, Layout> &out) {
    Tensor frag = recast<cutlass::Array<float, 4> const>(tensor);
    Tensor out_frg = recast<cutlass::Array<typename EngineOut::value_type, 4>>(out);
    static_assert(size(frag) == size(out_frg));
    #pragma unroll
    for (int i = 0; i < size(frag); ++i) {
        // Read through the array reference only: taking a pointer into a
        // register-resident fragment forces it into local memory.
        cutlass::Array<float, 4> const &x = frag[i];
        unsigned d;
        asm volatile(
            "{\n\t"
            ".reg .b16 h0, h1;\n\t"
            // e4m3x2 writes its first operand into the HIGH byte, so feed the
            // pair reversed to get element 0 in the low byte of the word.
            "ppu.cvt.rn.satfinite.e4m3x2.f32 h0, %2, %1;\n\t"
            "ppu.cvt.rn.satfinite.e4m3x2.f32 h1, %4, %3;\n\t"
            "ppu.mov.b32 %0, {h0, h1};\n\t"
            "}\n"
            : "=r"(d) : "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]));
        union { cutlass::Array<typename EngineOut::value_type, 4> a; unsigned u; } pack;
        pack.u = d;
        out_frg[i] = pack.a;
    }
}

template <int kNRows, int Max_offset=8>
struct FusedSoftmax {

    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));

    TensorT row_max, row_sum;
    TensorT row_scale;   // 2^-Delta for the current tile; 1 when no rollback
    TensorT beta;        // per-row affine offset, in pattern units
    TensorT delta_q;     // kS * Delta: the rollback shift, in pattern units
    bool need_rescale;
    float const softmax_scale_log2;

    // Pattern stage. The u32 cvt of q is the f32 bit pattern of
    // 2^(x - m + Max_offset): bits 23..30 hold the exponent and 0..22 the linear
    // mantissa, so no shift is needed. This replaces exp2, whose latency and SFU
    // throughput cost more than the cvt (measured on the Wan case: bit-fill
    // 429.9 ms / 73.55 G warp-inst, native exp2 453.5 ms / 66.7 G).
    static constexpr float kS = 8388608.f;   // 2^23
    static constexpr float kEps = 0.05798f;  // Schraudolph, RMS-optimal
    static constexpr float kInvBias = 127.f - kEps;
    // Largest pattern whose value 2^(q/kS - 127) is still <= 2^Max_offset (the
    // e4m3 representable range the PV GEMM expects). Past it, roll m back.
    static constexpr float kPatternMax = kS * (kInvBias + float(Max_offset));
    // The pattern has magnitude ~2^30, i.e. ULP 128. Allow a few ULP before
    // calling a row overflowed: the FMA can round the tile maximum a hair above
    // the gate, and a sub-ULP excess stays e4m3-safe.
    static constexpr float kSlack = 1024.f;
    // l comes from the ones column of the PV GEMM's B operand.
    static constexpr bool kGemmSum = true;
    static constexpr bool kMaxFirst = FA_FUSED_MAX_FIRST;

    CUTLASS_DEVICE FusedSoftmax(float const softmax_scale_log2_)
        : softmax_scale_log2(softmax_scale_log2_) {
        need_rescale = false;
        cute::fill(row_scale, 1.f);
    }

    // First tile: take the row max and freeze it. Later tiles do no max pass
    // at all; the overflow gate runs in online_softmax, which owns row_scale.
    template<bool Is_first, bool Check_inf=false, bool QsaFp8=false, typename Tensor0>
    __forceinline__ __device__ TensorT max_get_scale(Tensor0 &acc_s) {
        TensorT scores_scale;
        cute::fill(scores_scale, 1.f);
        if constexpr (Is_first) {
            Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
            static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
            flash::template reduce_max</*zero_init=*/true>(scores, row_max);
        } else {
            // Lazy freeze: a row whose first (rightmost) tile was fully masked
            // still holds -inf. Keep refreshing it from the tile max until the
            // first finite value appears, then freeze. Masked tiles contribute
            // p=0, so prior O/row_sum are 0 and need no rescale when it freezes.
            // Frozen rows are untouched: the non-causal hot path (all rows finite
            // after tile 1) pays only this cheap -inf check, no extra reduction.
            bool any_unfrozen = false;
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) { any_unfrozen |= (row_max(mi) == -INFINITY); }
            // reduce_max uses full-mask quad shuffles (Allreduce<4>), which require
            // every lane of the warp to converge. A per-thread divergent predicate
            // here crashes on PPU (unspecified launch failure) and poisons the CUDA
            // context for later launches, so vote to make the branch warp-uniform.
            if (__ballot_sync(0xFFFFFFFFu, any_unfrozen) != 0u) {
                Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
                TensorT tile_max;
                flash::template reduce_max</*zero_init=*/true>(scores, tile_max);
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) {
                    if (row_max(mi) == -INFINITY) { row_max(mi) = tile_max(mi); }
                }
            }
        }
        return scores_scale;
    };

    template<bool Is_first, bool Check_inf=false, bool SeparateExp2=false, bool QsaFp8=false, typename Tensor0>
    __forceinline__ __device__ void online_softmax(Tensor0 &acc_s) {
        // (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
        constexpr float off = float(Max_offset);
        const float sa = kS * softmax_scale_log2;
        // beta_i is the affine offset in pattern units:
        //   q/kS = (x - m) + off - eps  ->  beta = kS*(127 - eps + off) - kS*ssl*m
        constexpr float kBase = kS * (kInvBias + off);
        constexpr float kGate = kPatternMax;
        constexpr float kStep = 1.f / kS;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            float const m = (Check_inf && row_max(mi) == -INFINITY) ? 0.f : row_max(mi);
            beta(mi) = kBase - sa * m;
            delta_q(mi) = 0.f;
        }

        if constexpr (kMaxFirst) {
            // Pass 1: reduce the raw scores (FALU only). sa > 0, so the row max
            // commutes with the affine; the gate converts per row, not per element.
            TensorT amax;
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float mx = -INFINITY;
                #pragma unroll
                for (int ni = 0; ni < size<1>(scores); ++ni) {
                    mx = fmaxf(mx, float(scores(mi, ni)));
                }
                amax(mi) = mx;
            }
            MaxOp<float> max_op;
            quad_allreduce_(amax, amax, max_op);
            bool rolled = false;
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float const over = fmaf(amax(mi), sa, beta(mi)) - kGate;
                row_scale(mi) = 1.f;
                if (over > kSlack) {
                    float const delta = ceilf(over * kStep);
                    row_scale(mi) = exp2f(-delta);
                    row_max(mi) += delta / softmax_scale_log2;
                    delta_q(mi) = kS * delta;
                    rolled = true;
                }
            }
            if constexpr (!Is_first) {
                if (rolled) {
                    #pragma unroll
                    for (int mi = 0; mi < kNRows; ++mi) { row_sum(mi) *= row_scale(mi); }
                }
            }
            // Fold the rollback into the per-row affine (exact: kS*Delta is an
            // integer multiple the pattern represents exactly).
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) { beta(mi) -= delta_q(mi); }
            // Pass 2: FMA(FALU) + cvt(IALU) pairs, spreading the two pipes.
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < size<1>(scores); ++ni) {
                    float const a = fmaf(float(scores(mi, ni)), sa, beta(mi));
                    unsigned const q = (unsigned)__float2uint_rn(a);
                    scores(mi, ni) = __uint_as_float(q);
                }
            }
        } else {
        // Pass 1: fold the affine into one FMA per element and track the row max
        // of the exponent argument. Pass 2 (below) converts to probabilities.
        // Fusing the two into one loop was measured 3% slower: it turns
        // fma->cvt into a serial chain competing with the max chain, while the
        // split form lets the conversion issue after the max reduction.
        TensorT amax;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            float mx = -INFINITY;
            #pragma unroll
            for (int ni = 0; ni < size<1>(scores); ++ni) {
                float a = fmaf(float(scores(mi, ni)), sa, beta(mi));
                scores(mi, ni) = a;
                mx = fmaxf(mx, a);
            }
            amax(mi) = mx;
        }
        MaxOp<float> max_op;
        quad_allreduce_(amax, amax, max_op);

        // Rollback gate: raise m by whole octaves if any row would saturate, so
        // that the probability stays inside the 2^off range the PV GEMM expects.
        bool rolled = false;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            float const over = amax(mi) - kGate;
            row_scale(mi) = 1.f;
            if (over > kSlack) {
                float const delta = ceilf(over * kStep);
                row_scale(mi) = exp2f(-delta);
                row_max(mi) += delta / softmax_scale_log2;
                delta_q(mi) = kS * delta;
                rolled = true;
            }
        }
        if constexpr (!Is_first) {
            if (rolled) {
                #pragma unroll
                for (int mi = 0; mi < kNRows; ++mi) { row_sum(mi) *= row_scale(mi); }
            }
        }

        // Pass 2: shift out the rollback octaves (only on rows that actually
        // rolled, so the hot path has no per-element subtract). kS*Delta is an
        // integer multiple the pattern represents exactly.
        if (rolled) {
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                float const dq = delta_q(mi);
                if (dq != 0.f) {
                    #pragma unroll
                    for (int ni = 0; ni < size<1>(scores); ++ni) {
                        scores(mi, ni) -= dq;
                    }
                }
            }
        }
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            #pragma unroll
            for (int ni = 0; ni < size<1>(scores); ++ni) {
                // The cvt result is already the f32 pattern (see kS). The
                // saturating cvt maps negative arguments to 0.0, which replaces
                // the fmax clamp a bf16/e4m3 pattern would need.
                unsigned const q = (unsigned)__float2uint_rn(scores(mi, ni));
                scores(mi, ni) = __uint_as_float(q);
            }
        }
        }
        // l arrives from the PV GEMM's ones column (gemm_sum_accumulate), so
        // the VALU sum disappears; only seed it on the first tile.
        if constexpr (Is_first) {
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) { row_sum(mi) = 0.f; }
        }
    };

    CUTLASS_DEVICE void gemm_sum_accumulate(float const (*lacc)[4]) {
        static_assert(kNRows % 2 == 0, "ones-column drain maps two rows per M-atom");
        #pragma unroll
        for (int m = 0; m < kNRows / 2; ++m) {
            row_sum(2 * m + 0) = fmaf(0.25f, lacc[m][0], row_sum(2 * m + 0));
            row_sum(2 * m + 1) = fmaf(0.25f, lacc[m][2], row_sum(2 * m + 1));
        }
    }

    template<bool Check_inf, typename TensorS>
    __forceinline__ __device__ void online_softmax_nsplit(TensorS &acc_s, float* scale_smem) {
        const int warp_idx = cutlass::canonical_warp_idx_sync();
        online_softmax</*Is_first=*/false, Check_inf, /*SeparateExp2=*/true>(acc_s);
        write_scales_to_smem(scale_smem, warp_idx, row_scale);
        cute::fill(row_scale, 1.f);
    }

    template<bool QsaFp8=false, typename Tensor1>
    __forceinline__ __device__ void rescale_o(Tensor1 &acc_o, TensorT const &scores_scale) {
        bool skip = true;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            skip &= (row_scale(mi) == 1.f) && (scores_scale(mi) == 1.f);
        }
        if (skip) { return; }
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(CUTE_STATIC_V(size<0>(acc_o_rowcol)) == kNRows);
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) {
            float const s = scores_scale(mi) * row_scale(mi);
            row_scale(mi) = 1.f;
            #pragma unroll
            for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                acc_o_rowcol(mi, ni) *= s;
            }
        }
    };

    __forceinline__ __device__ TensorT finalize(float const final_scale=1.f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT scores_scale;
        #pragma unroll
        for (int mi = 0; mi < size(row_sum); ++mi) {
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
            scores_scale(mi) = inv_sum * final_scale;
            if constexpr (Max_offset != 0) {
                static constexpr float sum_scale = 1.f / float(1 << Max_offset);
                sum *= sum_scale;
            }
            row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
        }
        return scores_scale;
    };

    // Add the auxiliary zero-value logit to the output normalization and LSE.
    template<typename TensorAux>
    __forceinline__ __device__ TensorT finalize_aux(TensorAux const& tSrSAux, float const final_scale=1.f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT scores_scale;
        #pragma unroll
        for (int mi = 0; mi < size(row_sum); ++mi) {
            if (row_max(mi) == -INFINITY) { row_max(mi) = 0.f; }
            const float max_scaled = row_max(mi) * softmax_scale_log2 - float(Max_offset);
            float sum = row_sum(mi) + exp2f(float(M_LOG2E) * tSrSAux(mi) - max_scaled);
            float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
            scores_scale(mi) = inv_sum * final_scale;
            if constexpr (Max_offset != 0) {
                static constexpr float sum_scale = 1.f / float(1 << Max_offset);
                sum *= sum_scale;
            }
            row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
        }
        return scores_scale;
    };

    // Broadcast M-split scales for N-split online and final O rescaling.
    template<typename TensorScales>
    __forceinline__ __device__ void write_scales_to_smem(float* scale_ptr, int warp_idx,
                                                         TensorScales const& scores_scale) const {
        static_assert(decltype(size(scores_scale))::value == kNRows);
        const int lane = threadIdx.x % 32;
        const int p = lane / 4;
        const int q = lane % 4;
        if (q == 0) {
            #pragma unroll
            for (int mi = 0; mi < kNRows; ++mi) {
                scale_ptr[warp_idx * kNRows * 8 + mi * 8 + p] = scores_scale(mi);
            }
        }
    };
};

template <typename T> struct is_fused_softmax : std::false_type {};
template <int NR, int MO> struct is_fused_softmax<FusedSoftmax<NR, MO>> : std::true_type {};

// Does l come from the PV GEMM's ones column? False for flash::Softmax.
template <typename T> struct uses_gemm_row_sum : std::false_type {};
template <int NR, int MO> struct uses_gemm_row_sum<FusedSoftmax<NR, MO>>
    : std::bool_constant<FusedSoftmax<NR, MO>::kGemmSum> {};

}  // namespace flash
