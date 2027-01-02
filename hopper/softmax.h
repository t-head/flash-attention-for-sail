/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cmath>

#include <cute/tensor.hpp>

#include <cutlass/numeric_types.h>

#include "utils.h"

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void thread_reduce_(Tensor<Engine0, Layout0> const &tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    CUTE_STATIC_ASSERT_V(size<0>(summary) == size<0>(tensor));
    #pragma unroll
    for (int ni = 0; ni < size<1>(tensor); ni++) {
        #pragma unroll
        for (int mi = 0; mi < size<0>(tensor); mi++) {
            summary(mi) = zero_init && ni == 0 ? tensor(mi, ni) : op(summary(mi), tensor(mi, ni));
        }
    }
}

template<typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void quad_allreduce_(Tensor<Engine0, Layout0> &dst, Tensor<Engine1, Layout1> &src, Operator &op) {
    CUTE_STATIC_ASSERT_V(size(dst) == size(src));
    #pragma unroll
    for (int i = 0; i < size(dst); i++) {
        dst(i) = Allreduce<4>::run(src(i), op);
    }
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1, typename Operator>
__device__ __forceinline__ void reduce_(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &summary, Operator &op) {
    thread_reduce_<zero_init>(tensor, summary, op);
    quad_allreduce_(summary, summary, op);
}

template<bool zero_init=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_max(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &max){
    MaxOp<float> max_op;
    reduce_<zero_init>(tensor, max, max_op);
}

template<bool zero_init=true, bool warp_reduce=true, typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__device__ __forceinline__ void reduce_sum(Tensor<Engine0, Layout0> const& tensor, Tensor<Engine1, Layout1> &sum){
    SumOp<float> sum_op;
    thread_reduce_<zero_init>(tensor, sum, sum_op);
    if constexpr (warp_reduce) { quad_allreduce_(sum, sum, sum_op); }
}

// Apply the exp to all the elements.
template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0, bool SeparateExp2=false,
        typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_exp2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {
    // For FP8, we can subtract max by 8.0 so that the value after exp2 is in the range of [0, 256].
    // This lets us use more of the FP8 range (instead of just [0, 1]) to reduce underflow.
    static constexpr float max_offset = float(Max_offset);  // We can only template on int, not float
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));
    // Instead of computing exp(x - max), we compute exp2(x * log_2(e) -
    // max * log_2(e)). This allows the compiler to use the ffma
    // instruction instead of fadd and fmul separately.
    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        // If max is -inf, then all elements must have been -inf (possibly due to masking).
        // We don't want (-inf - (-inf)) since that would give NaN.
        const float max_scaled = Check_inf
            ? (max(mi) == -INFINITY ? 0.f : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset)
            : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset;
        if constexpr (SeparateExp2) {
            // PPU ASM analysis shows that separate FMA/exp2 loops allow better
            // instruction scheduling in the FP8 PV N-split path, with measured
            // gains for noncausal kernels. Keep this opt-in for N-split: the
            // common softmax also serves BF16/FP16 and other FP8 paths, where
            // the scheduling change can regress performance.
            #pragma unroll
            for (int ni = 0; ni < size<1>(tensor); ++ni) {
                tensor(mi, ni) = tensor(mi, ni) * scale - max_scaled;
            }
            #pragma unroll
            for (int ni = 0; ni < size<1>(tensor); ++ni) {
                tensor(mi, ni) = exp2f(tensor(mi, ni));
            }
        } else {
            #pragma unroll
            for (int ni = 0; ni < size<1>(tensor); ++ni) {
                tensor(mi, ni) = exp2f(tensor(mi, ni) * scale - max_scaled);
            }
        }
    }
}

__device__ __forceinline__
__forceinline__ __device__ void exp2_approx_f32x2_ptx(float x, float y, float &out_x, float &out_y) {
    asm volatile(
        "{\n\t"
        ".reg .f32 f1, f2, f3, f4, f5, f6, f7;\n\t"
        ".reg .b64 l1, l2, l3, l4, l5, l6, l7, l8, l9, l10;\n\t"
        ".reg .s32 r1, r2, r3, r4, r5, r6, r7, r8;\n\t"

        // 1) clamp: f1=max(x,-127), f2=max(y,-127)
        "ppu.max.ftz.f32 f1, %2, 0fC2FE0000;\n\t"
        "ppu.max.ftz.f32 f2, %3, 0fC2FE0000;\n\t"

        // 2) pack (x,y) into l1
        "ppu.mov.b64 l1, {f1, f2};\n\t"

        // 3) magic = 2^23 + 2^22, pack into l2
        "ppu.mov.f32 f3, 0f4B400000;\n\t"
        "ppu.mov.b64 l2, {f3, f3};\n\t"

        // 4) floor trick with RM, then recover frac with RN
        "ppu.add.rtn.ftz.f32x2 l7, l1, l2;\n\t"
        "ppu.sub.rtte.ftz.f32x2 l8, l7, l2;\n\t"
        "ppu.sub.rtte.ftz.f32x2 l9, l1, l8;\n\t"   // l9 = frac(x), frac(y)

        // 5) polynomial coeffs: c3,c2,c1,c0
        "ppu.mov.f32 f7, 0f3D9DF09D;\n\t"        // c3
        "ppu.mov.b64 l6, {f7, f7};\n\t"
        "ppu.mov.f32 f6, 0f3E6906A4;\n\t"        // c2
        "ppu.mov.b64 l5, {f6, f6};\n\t"
        "ppu.mov.f32 f5, 0f3F31F519;\n\t"        // c1
        "ppu.mov.b64 l4, {f5, f5};\n\t"
        "ppu.mov.f32 f4, 0f3F800000;\n\t"        // c0
        "ppu.mov.b64 l3, {f4, f4};\n\t"

        // 6) Horner (packed)
        "ppu.fma.rtte.ftz.f32x2 l10, l9,  l6, l5;\n\t"
        "ppu.fma.rtte.ftz.f32x2 l10, l10, l9, l4;\n\t"
        "ppu.fma.rtte.ftz.f32x2 l10, l10, l9, l3;\n\t"

        // 7) bit-combine: (int_part<<23) + poly_bits
        "ppu.mov.b64 {r1, r2}, l7;\n\t"          // r1 bits for lane0, r2 for lane1
        "ppu.mov.b64 {r3, r4}, l10;\n\t"         // poly bits

        "ppu.shl.b32 r5, r1, 23;\n\t"
        "ppu.add.s32 r7, r5, r3;\n\t"            // out_x bits

        "ppu.shl.b32 r6, r2, 23;\n\t"
        "ppu.add.s32 r8, r6, r4;\n\t"            // out_y bits

        // 8) write outputs as float (bitcast through "=f" outputs)
        "ppu.mov.b32 %0, r7;\n\t"
        "ppu.mov.b32 %1, r8;\n\t"

        "}\n\t"
        : "=f"(out_x), "=f"(out_y)
        : "f"(x), "f"(y)
    );
}

// Apply the ex2_emulation_2 to all the elements.
template <bool Scale_max=true, bool Check_inf=true, int Max_offset=0,
        typename Engine0, typename Layout0, typename Engine1, typename Layout1>
__forceinline__ __device__ void scale_apply_ex2_emulation_2(Tensor<Engine0, Layout0> &tensor, Tensor<Engine1, Layout1> const &max, const float scale) {
    // For FP8, we can subtract max by 8.0 so that the value after exp2 is in the range of [0, 256].
    // This lets us use more of the FP8 range (instead of just [0, 1]) to reduce underflow.
    static constexpr float max_offset = float(Max_offset);  // We can only template on int, not float
    static_assert(Layout0::rank == 2, "Only support 2D Tensor");
    static_assert(Layout1::rank == 1, "Only support 1D Tensor");
    CUTE_STATIC_ASSERT_V(size<0>(max) == size<0>(tensor));

    #pragma unroll
    for (int mi = 0; mi < size<0>(tensor); ++mi) {
        // If max is -inf, then all elements must have been -inf (possibly due to masking).
        // We don't want (-inf - (-inf)) since that would give NaN.
        const float max_scaled = Check_inf
            ? (max(mi) == -INFINITY ? 0.f : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset)
            : (!Scale_max ? max(mi) : max(mi) * scale) - max_offset;
        #pragma unroll
        for (int ni = 0; ni < size<1>(tensor); ni += 2) {
            float x0 = tensor(mi, ni + 0) * scale - max_scaled;
            float x1 = tensor(mi, ni + 1) * scale - max_scaled;

            float y0, y1;
            flash::exp2_approx_f32x2_ptx(x0, x1, y0, y1);

            tensor(mi, ni) = y0;
            tensor(mi, ni + 1) = y1;
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int kNRows, int Max_offset=0>
struct Softmax {

    using TensorT = decltype(make_tensor<float>(Shape<Int<kNRows>>{}));
    TensorT row_max, row_sum;
    bool need_rescale;
    float const softmax_scale_log2;

    CUTLASS_DEVICE Softmax(float const softmax_scale_log2_) : softmax_scale_log2(softmax_scale_log2_) {};

    template<bool Is_first, bool Check_inf=false, typename Tensor0>
    __forceinline__ __device__ TensorT max_get_scale_skip(Tensor0 &acc_s) {
        // Reshape acc_s from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
        TensorT scores_scale;
        if constexpr (Is_first) {
            need_rescale = false;
            flash::template reduce_max</*zero_init=*/true>(scores, row_max);
            cute::fill(scores_scale, 1.f);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            flash::template reduce_max</*zero_init=*/false>(scores, row_max);
            need_rescale = false;
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                float scores_max_cur = !Check_inf
                    ? row_max(mi)
                    : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
                scores_scale(mi) = (scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2;
                need_rescale |= (scores_scale(mi) < -8.0);
            }
            if (need_rescale) {
               #pragma unroll
                for (int mi = 0; mi < size(row_max); ++mi) {
                    scores_scale(mi) = exp2f(scores_scale(mi));
                    row_sum(mi) *= scores_scale(mi);
                }
            } else {
                #pragma unroll
                for (int mi = 0; mi < size(row_max); ++mi) {
                    row_max(mi) = scores_max_prev(mi);
                    scores_scale(mi) = 1.0f;
                }
            }
        }
        return scores_scale;
    };

    template<bool Is_first, bool Check_inf=false, bool QsaFp8=false, bool HalfM=false, typename Tensor0>
    __forceinline__ __device__ TensorT max_get_scale(Tensor0 &acc_s) {
        // Reshape acc_s from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
        TensorT scores_scale;
        if constexpr (HalfM) {
            MaxOp<float> max_op;
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                if (mi & 1) {
                    if constexpr (Is_first) { row_max(mi) = -INFINITY; }
                    scores_scale(mi) = 1.f;
                    continue;
                }
                float const prev = row_max(mi);
                float cur = Is_first ? scores(mi, 0) : max_op(prev, scores(mi, 0));
                #pragma unroll
                for (int ni = 1; ni < size<1>(scores); ++ni) {
                    cur = max_op(cur, scores(mi, ni));
                }
                cur = max_op(cur, __shfl_xor_sync(0xffffffffu, cur, 2));
                cur = max_op(cur, __shfl_xor_sync(0xffffffffu, cur, 1));
                row_max(mi) = cur;
                if constexpr (Is_first) {
                    scores_scale(mi) = 1.f;
                } else {
                    float const max_cur = (!Check_inf || cur != -INFINITY) ? cur : 0.f;
                    scores_scale(mi) = prev == max_cur ? 1.f : exp2f((prev - max_cur) * softmax_scale_log2);
                    row_sum(mi) *= scores_scale(mi);
                }
            }
            return scores_scale;
        }
        if constexpr (Is_first) {
            flash::template reduce_max</*zero_init=*/true>(scores, row_max);
            cute::fill(scores_scale, 1.f);
        } else {
            Tensor scores_max_prev = make_fragment_like(row_max);
            cute::copy(row_max, scores_max_prev);
            flash::template reduce_max</*zero_init=*/false>(scores, row_max);
            #pragma unroll
            for (int mi = 0; mi < size(row_max); ++mi) {
                float scores_max_cur = !Check_inf
                    ? row_max(mi)
                    : (row_max(mi) == -INFINITY ? 0.0f : row_max(mi));
#ifdef FLASHATTENTION_QSA_FP8
                if constexpr (QsaFp8) {
                    scores_scale(mi) = scores_max_prev(mi) == scores_max_cur ? 1.f : exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                } else
#endif
                {
                    scores_scale(mi) = exp2f((scores_max_prev(mi) - scores_max_cur) * softmax_scale_log2);
                }
                row_sum(mi) *= scores_scale(mi);
            }
        }
        return scores_scale;
    };

    template<bool Is_first, bool Check_inf=false, bool SeparateExp2=false, bool QsaFp8=false, bool ComputeSum=true, bool PairRows=false, typename Tensor0>
    __forceinline__ __device__ void online_softmax(Tensor0 &acc_s) {
        // Reshape acc_s from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(USE_PPU)
        if constexpr (PairRows) {
            // Two FP32 rows share the scale. Pair the fused multiply-adds,
            // then evaluate exp2 in the same precision and original layout.
            static_assert(kNRows == 2 && !ComputeSum && !QsaFp8);
            float const off0 = Check_inf && row_max(0) == -INFINITY ? 0.f : Max_offset - row_max(0) * softmax_scale_log2;
            float const off1 = Check_inf && row_max(1) == -INFINITY ? 0.f : Max_offset - row_max(1) * softmax_scale_log2;
            #pragma unroll
            for (int col = 0; col < size<1>(scores); ++col) {
                float x = scores(0, col), y = scores(1, col);
                asm(
                    "{\n\t"
                    ".reg .b64 val, mul, add;\n\t"
                    "ppu.mov.b64 val, {%0, %1};\n\t"
                    "ppu.mov.b64 mul, {%2, %3};\n\t"
                    "ppu.mov.b64 add, {%4, %5};\n\t"
                    "ppu.fma.rtte.f32x2 val, val, mul, add;\n\t"
                    "ppu.mov.b64 {%0, %1}, val;\n\t"
                    "}"
                    : "+f"(x), "+f"(y)
                    : "f"(softmax_scale_log2), "f"(softmax_scale_log2), "f"(off0), "f"(off1));
                scores(0, col) = x;
                scores(1, col) = y;
            }
            #pragma unroll
            for (int i = 0; i < size(scores); ++i) { scores(i) = exp2f(scores(i)); }
        } else
#endif
        {
            flash::template scale_apply_exp2</*Scale_max=*/true, Check_inf, Max_offset, SeparateExp2>(scores, row_max, softmax_scale_log2);
        }
        // We don't do the reduce across threads here since we don't need to use the row_sum.
        // We do that reduce at the end when we need to normalize the softmax.
        if constexpr (!ComputeSum) { return; }
#ifdef FLASHATTENTION_QSA_FP8
        if constexpr (QsaFp8 && Max_offset == 8) {
            // The numerator multiplies E4M3-rounded probabilities. Normalize
            // the same values, preserving unit mass (and constant V).
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(PPU_FP8_CVT_ENABLED)
            static_assert(CUTE_STATIC_V(size<1>(scores)) % 2 == 0);
            #pragma unroll
            for (int mi = 0; mi < size<0>(scores); ++mi) {
                float sum0 = 0.f, sum1 = 0.f;
                #pragma unroll
                for (int ni = 0; ni < size<1>(scores); ni += 2) {
                    uint16_t e4m3_pair;
                    uint32_t f16_pair;
                    asm volatile("ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %1, %2;"
                                 : "=h"(e4m3_pair) : "f"(scores(mi, ni + 1)), "f"(scores(mi, ni)));
                    asm volatile("ppu.cvt.rtte.f16x2.e4m3x2 %0, %1;"
                                 : "=r"(f16_pair) : "h"(e4m3_pair));
                    float2 const f2 = __half22float2(*reinterpret_cast<__half2 const*>(&f16_pair));
                    sum0 += f2.x;
                    sum1 += f2.y;
                }
                if constexpr (Is_first) { row_sum(mi) = sum0 + sum1; }
                else { row_sum(mi) += sum0 + sum1; }
            }
#else
            auto rounded = make_fragment_like(scores);
            #pragma unroll
            for (int i = 0; i < size(scores); ++i) {
                rounded(i) = float(cutlass::float_e4m3_t(scores(i)));
            }
            flash::reduce_sum</*zero_init=*/Is_first, /*warp_reduce=*/false>(rounded, row_sum);
#endif
        } else
#endif
        {
            flash::reduce_sum</*zero_init=*/Is_first, /*warp_reduce=*/false>(scores, row_sum);
        }
    };

#ifdef FLASHATTENTION_QSA_FP8
    template<bool Is_first, bool Check_inf=false, bool SeparateExp2=true, bool HalfM=false, typename TensorS, typename TensorP>
    __forceinline__ __device__ void online_softmax_qsa_fp8(TensorS &acc_s, TensorP &tOrP) {
        // Reshape acc_s from ((2, 2, 2), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, 2, MMA_N))
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        static_assert(CUTE_STATIC_V(size<0>(scores)) == kNRows);
        static_assert(Max_offset == 8);
        // Single-pass fused exp2 + P quant (E4M3x2 directly into permute_Cregs_fp8-mapped tOrP)
        // + exact E4M3->FP16->FP32 dequant for row_sum (preserves unit mass & constant V).
        Tensor p_u32 = cute::recast<uint32_t>(tOrP);
        constexpr int MMA_M = decltype(size<1>(p_u32))::value;
        constexpr int MMA_K = decltype(size<2>(p_u32))::value;
        static_assert(CUTE_STATIC_V(size<0>(p_u32)) == 4);
        static_assert(2 * MMA_M == kNRows);
        static_assert(CUTE_STATIC_V(size<1>(scores)) == 8 * MMA_K);
        constexpr float max_offset = float(Max_offset);
        float const scale = softmax_scale_log2;
        #pragma unroll
        for (int m = 0; m < MMA_M; ++m) {
            #pragma unroll
            for (int v1 = 0; v1 < 2; ++v1) {
                int const mi = 2 * m + v1;
                if constexpr (HalfM) {
                    if (v1 == 1) {
                        #pragma unroll
                        for (int mk = 0; mk < MMA_K; ++mk) {
                            p_u32(1, m, mk) = 0u;
                            p_u32(3, m, mk) = 0u;
                        }
                        if constexpr (Is_first) { row_sum(mi) = 0.f; }
                        continue;
                    }
                }
                float const max_scaled = Check_inf
                    ? (row_max(mi) == -INFINITY ? 0.f : row_max(mi) * scale - max_offset)
                    : (row_max(mi) * scale - max_offset);
                float sum = 0.f;
                #pragma unroll
                for (int mk = 0; mk < MMA_K; ++mk) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        int const c0 = 8 * mk + 4 * h;
                        float const p0 = exp2f(scores(mi, c0 + 0) * scale - max_scaled);
                        float const p1 = exp2f(scores(mi, c0 + 1) * scale - max_scaled);
                        float const p2 = exp2f(scores(mi, c0 + 2) * scale - max_scaled);
                        float const p3 = exp2f(scores(mi, c0 + 3) * scale - max_scaled);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(PPU_FP8_CVT_ENABLED)
                        uint16_t lo16, hi16;
                        uint32_t fp16_lo, fp16_hi;
                        asm volatile(
                            "ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %2, %1;\n"
                            : "=h"(lo16) : "f"(p0), "f"(p1));
                        asm volatile(
                            "ppu.cvt.rtte.satfinite.e4m3x2.f32 %0, %2, %1;\n"
                            : "=h"(hi16) : "f"(p2), "f"(p3));
                        p_u32(2 * h + v1, m, mk) = __byte_perm(uint32_t(lo16), uint32_t(hi16), 0x5410u);
                        asm volatile(
                            "ppu.cvt.rtte.f16x2.e4m3x2 %0, %1;\n"
                            : "=r"(fp16_lo) : "h"(lo16));
                        asm volatile(
                            "ppu.cvt.rtte.f16x2.e4m3x2 %0, %1;\n"
                            : "=r"(fp16_hi) : "h"(hi16));
                        float2 const r0 = __half22float2(reinterpret_cast<__half2 const&>(fp16_lo));
                        float2 const r1 = __half22float2(reinterpret_cast<__half2 const&>(fp16_hi));
                        sum += (r0.x + r0.y) + (r1.x + r1.y);
#else
                        cutlass::float_e4m3_t const e0(p0);
                        cutlass::float_e4m3_t const e1(p1);
                        cutlass::float_e4m3_t const e2(p2);
                        cutlass::float_e4m3_t const e3(p3);
                        uint32_t const packed = uint32_t(e0.storage) | (uint32_t(e1.storage) << 8)
                            | (uint32_t(e2.storage) << 16) | (uint32_t(e3.storage) << 24);
                        p_u32(2 * h + v1, m, mk) = packed;
                        sum += (float(e0) + float(e1)) + (float(e2) + float(e3));
#endif
                    }
                }
                if constexpr (Is_first) {
                    row_sum(mi) = sum;
                } else {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(PPU_FP8_CVT_ENABLED)
                    // Plain ppu.add.f32 (NO .ftz) prevents FMA contraction with row_sum *= scale.
                    asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(row_sum(mi)) : "f"(sum));
#else
                    row_sum(mi) += sum;
#endif
                }
            }
        }
    };

    // Clean E4M3-rounded row_sum from already-packed tOrP (computed by CUTLASS
    // convert_type_out). Even u32 slots {0,2,4,6} are row 0 and odd slots {1,3,5,7} are row 1.
    template<bool Is_first, typename TensorP>
    __forceinline__ __device__ void add_row_sum_from_tOrP(TensorP const &tOrP) {
        Tensor p_u32 = recast<uint32_t const>(tOrP);
        static_assert(kNRows == 2 && decltype(size(p_u32))::value == 8,
                      "add_row_sum_from_tOrP expects kNRows == 2, kBlockN == 64");
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(PPU_FP8_CVT_ENABLED)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            uint32_t const w0 = p_u32(mi + 0);
            uint32_t const w1 = p_u32(mi + 2);
            uint32_t const w2 = p_u32(mi + 4);
            uint32_t const w3 = p_u32(mi + 6);
            uint32_t s_f16x2;
            asm volatile(
                "{\n"
                ".reg .b16 lo, hi;\n"
                ".reg .b32 a, b, c, d;\n"
                "ppu.mov.b32 {lo, hi}, %1;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 a, lo;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 b, hi;\n"
                "ppu.add.rtte.f16x2 a, a, b;\n"
                "ppu.mov.b32 {lo, hi}, %2;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 c, lo;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 d, hi;\n"
                "ppu.add.rtte.f16x2 c, c, d;\n"
                "ppu.add.rtte.f16x2 a, a, c;\n"
                "ppu.mov.b32 {lo, hi}, %3;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 b, lo;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 c, hi;\n"
                "ppu.add.rtte.f16x2 b, b, c;\n"
                "ppu.mov.b32 {lo, hi}, %4;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 c, lo;\n"
                "ppu.cvt.rtte.f16x2.e4m3x2 d, hi;\n"
                "ppu.add.rtte.f16x2 c, c, d;\n"
                "ppu.add.rtte.f16x2 b, b, c;\n"
                "ppu.add.rtte.f16x2 %0, a, b;\n"
                "}\n"
                : "=r"(s_f16x2)
                : "r"(w0), "r"(w1), "r"(w2), "r"(w3));
            float2 const fl = __half22float2(*reinterpret_cast<__half2 const*>(&s_f16x2));
            float const tile_sum = fl.x + fl.y;
            if constexpr (Is_first) { row_sum(mi) = tile_sum; }
            else { row_sum(mi) += tile_sum; }
        }
#else
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            float tile_sum = 0.f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint32_t const w = p_u32(mi + 2 * k);
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    cutlass::float_e4m3_t e;
                    e.storage = uint8_t((w >> (8 * b)) & 0xffu);
                    tile_sum += float(e);
                }
            }
            if constexpr (Is_first) { row_sum(mi) = tile_sum; }
            else { row_sum(mi) += tile_sum; }
        }
#endif
    }
#endif


#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_QSA_FP8)
    template<bool Check_inf, typename TensorS>
    __forceinline__ __device__ void prepare_masked_fp8_logits(TensorS &acc_s) {
        static_assert(Max_offset == 8);
        Tensor scores = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
        #pragma unroll
        for (int row = 0; row < kNRows; ++row) {
            float const max_scaled = Check_inf && row_max(row) == -INFINITY
                ? 0.f : row_max(row) * softmax_scale_log2 - float(Max_offset);
            #pragma unroll
            for (int n = 0; n < size<1>(scores); ++n) {
                scores(row, n) = scores(row, n) * softmax_scale_log2 - max_scaled;
            }
        }
    }

    template<typename TensorO, typename PackP>
    __forceinline__ __device__ void masked_fp8_pack_rescale_o_nsplit(
            TensorO &acc_o, const float* scale_smem, PackP const& pack_p) {
        Tensor output = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        constexpr int OutputRows = decltype(size<0>(output))::value;
        int const p = (threadIdx.x % 32) / 4;
        float scales[OutputRows];
        #pragma unroll
        for (int row = 0; row < OutputRows; ++row) {
            scales[row] = scale_smem[16 * (row / 2) + p + 8 * (row % 2)];
        }
        __ppu_sched_bound();
        pack_p();
        #pragma unroll
        for (int row = 0; row < OutputRows; ++row) {
            #pragma unroll
            for (int n = 0; n < size<1>(output); ++n) { output(row, n) *= scales[row]; }
        }
    }
#endif

#ifdef USE_PPU
    // N-split O warps own column slabs, so their row scales come from
    // the QK warps through shared memory. The caller publishes these scales
    // with a CTA barrier. Issue all scale loads before the SFU work to avoid
    // reusing live exp2 input registers for their destinations (SFU WAR).
    // This boundary constrains compiler scheduling; it is not a CTA barrier.
    template<bool Check_inf, bool QsaFp8=false, bool ComputeSum=true, typename TensorS, typename TensorO>
    __forceinline__ __device__ void online_softmax_rescale_o_nsplit(
            TensorS &acc_s, TensorO &acc_o, const float* scale_smem) {
        Tensor output = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        constexpr int OutputRows = decltype(size<0>(output))::value;
        const int p = (threadIdx.x % 32) / 4;
        float scales[OutputRows];
        #pragma unroll
        for (int row = 0; row < OutputRows; ++row) {
            scales[row] = scale_smem[16 * (row / 2) + p + 8 * (row % 2)];
        }
        __ppu_sched_bound();
        online_softmax</*Is_first=*/false, Check_inf, /*SeparateExp2=*/true, QsaFp8, ComputeSum>(acc_s);
        #pragma unroll
        for (int row = 0; row < OutputRows; ++row) {
            #pragma unroll
            for (int ni = 0; ni < size<1>(output); ++ni) {
                output(row, ni) *= scales[row];
            }
        }
    }
#endif

    __forceinline__ __device__ TensorT finalize(float const final_scale=1.f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT scores_scale;
        #pragma unroll
        for (int mi = 0; mi < size(row_sum); ++mi) {
            float sum = row_sum(mi);
            float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
            scores_scale(mi) = inv_sum * final_scale;
            // For FP8, we might have scaled the output of exp by 2**8 so we need to divide sum by that amount.
            if constexpr (Max_offset != 0) {
                static constexpr float sum_scale = 1.f / float(1 << Max_offset);
                sum *= sum_scale;
            }
            row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
        }
        return scores_scale;
    };

    __forceinline__ __device__ TensorT finalize_aux(TensorT const& tSrSAux, float const final_scale=1.f) {
        SumOp<float> sum_op;
        quad_allreduce_(row_sum, row_sum, sum_op);
        TensorT scores_scale;
        #pragma unroll
        for (int mi = 0; mi < size(row_sum); ++mi) {
            if (row_max(mi) == -INFINITY) { row_max(mi) = 0.f; }
            const float max_scaled = row_max(mi) * softmax_scale_log2 - Max_offset;
            float sum = row_sum(mi) + exp2f(float(M_LOG2E) * tSrSAux(mi) - max_scaled);
            float inv_sum = (sum == 0.f || sum != sum) ? 0.f : 1.f / sum;
            scores_scale(mi) = inv_sum * final_scale;
            // For FP8, we might have scaled the output of exp by 2**8 so we need to divide sum by that amount.
            if constexpr (Max_offset != 0) {
                static constexpr float sum_scale = 1.f / float(1 << Max_offset);
                sum *= sum_scale;
            }
            row_sum(mi) = (sum == 0.f || sum != sum) ? -INFINITY : row_max(mi) * (softmax_scale_log2 * float(M_LN2)) + __logf(sum);
        }
        return scores_scale;
    };

#ifdef USE_PPU
    // N-split scale broadcast: write this warp's per-row scales into the
    // smem broadcast area so every warp can rescale its N-split slice of O
    // against all kBlockM rows (flash::rescale_o_nsplit in utils.h). Each
    // lane holds the scales of rows p and p+8 within its warp's 16 M-split
    // rows (nrow mode (v1, MMA_M=1): row = warp_idx*16 + p + 8*mi); only
    // q==0 lanes store (redundant stores of the same value are harmless).
    // Pass the scores_scale returned by finalize() / the running rescale
    // factors — NOT row_sum, which finalize() turns into LSE.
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
    }
#endif

    template<bool QsaFp8=false, bool HalfM=false, typename Tensor1>
    __forceinline__ __device__ void rescale_o(Tensor1 &acc_o, TensorT const &scores_scale) {
        // Reshape acc_o from (MMA=4, MMA_M, MMA_K) to (nrow=(2, MMA_M), ncol=(2, MMA_K))
        Tensor acc_o_rowcol = make_tensor(acc_o.data(), flash::convert_layout_acc_rowcol(acc_o.layout()));
        static_assert(CUTE_STATIC_V(size<0>(acc_o_rowcol)) == kNRows);
        #pragma unroll
        for (int mi = 0; mi < size<0>(acc_o_rowcol); ++mi) {
            if constexpr (HalfM) {
                if (mi & 1) { continue; }
            }
#ifdef FLASHATTENTION_QSA_FP8
            if constexpr (QsaFp8) {
                // Warp-uniform skip: ~90% of KV tiles have scores_scale == 1.0 across all lanes.
                if (__any_sync(0xffffffffu, scores_scale(mi) != 1.f)) {
                    #pragma unroll
                    for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                        acc_o_rowcol(mi, ni) *= scores_scale(mi);
                    }
                }
            } else
#endif
            {
                #pragma unroll
                for (int ni = 0; ni < size<1>(acc_o_rowcol); ++ni) {
                    acc_o_rowcol(mi, ni) *= scores_scale(mi);
                }
            }
        }
    };

};

}  // namespace flash
