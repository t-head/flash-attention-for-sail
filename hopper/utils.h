/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

#include <hggc_fp16.h>

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 100
#include <hggc_bf16.h>
#endif

#include <cute/tensor.hpp>

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

#include "cuda_check.h"

#ifdef USE_PPU
#include "ppu_include.hpp"
#include <cute/arch/copy_ppu.hpp>
#endif
#ifdef FLASHATTENTION_QSA_FP8
#include "qsa/fp8_mma.h"
#endif
#if !USE_AIU
#define make_mix_tensor make_tensor
#define make_mix_tensor_like(x)  x
#endif
#ifdef USE_PPU
#include "acc_vreg_fraga.h"
#endif

#ifdef USE_PPU
// Epilogue-only twin of the PPU1.5 FP8 MMA atom with a permuted CLayout that
// matches the pi_n column order produced by the zero-shfl V-direct PV path
// (after flash::permute_output_fp8): lane (q=lane%4, p=lane/4) register slot
// d[v0+2*v1+4*v2] holds (m = p+8*v1, n = 4*q + v0 + 2*v2) instead of the
// standard (m = p+8*v1, n = 2*q + v0 + 8*v2). Never execute MMA through this
// atom; it only re-interprets accumulator coordinates for the epilogue.
namespace cute {
struct PPU0015_16x16x32_F32E4M3E4M3F32_TN_EpiPerm : PPU0015_16x16x32_F32E4M3E4M3F32_TN {};
template <>
struct MMA_Traits<PPU0015_16x16x32_F32E4M3E4M3F32_TN_EpiPerm>
    : MMA_Traits<PPU0015_16x16x32_F32E4M3E4M3F32_TN> {
  using CLayout = Layout<Shape <Shape < _4,_8>,Shape < _2,_2,_2>>,
                         Stride<Stride<_64,_1>,Stride<_16,_8,_32>>>;
};
} // namespace cute
#endif

namespace flash {

using namespace cute;

////////////////////////////////////////////////////////////////////////////////////////////////////

// A wrapper for the kernel that is used to guard against compilation on
// architectures that will never use the kernel. The purpose of this is to
// reduce the size of the compiled binary.
// Adapted from https://github.com/vllm-project/vllm/blob/4d29e91be84d27ca313d657eee92c067439a4c23/csrc/quantization/cutlass_w8a8/scaled_mm_c2x.cuh#L55
template <typename Kernel>
struct enable_sm90_or_later : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ > 150)
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};

template <typename Kernel>
struct enable_sm80_to_sm89 : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ >= 100) && (__HGGC_ARCH__ <= 150)
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};

#ifdef USE_PPU
template <typename Kernel>
struct enable_sm80 : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 100)
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};

template <typename Kernel>
struct enable_sm89 : Kernel {
    template <typename... Args>
    CUTLASS_DEVICE void operator()(Args&&... args) {
#if defined(__HGGC_ARCH__) && (__HGGC_ARCH__ == 150)
        Kernel::operator()(std::forward<Args>(args)...);
#endif
    }
};
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct MaxOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x > y ? x : y; }
};

template <>
struct MaxOp<float> {
// This is slightly faster
__device__ __forceinline__ float operator()(float const &x, float const &y) { return max(x, y); }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<typename T>
struct SumOp {
__device__ __forceinline__ T operator()(T const & x, T const & y) { return x + y; }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<int THREADS>
struct Allreduce {
    static_assert(THREADS == 32 || THREADS == 16 || THREADS == 8 || THREADS == 4);
    template<typename T, typename Operator>
    static __device__ __forceinline__ T run(T x, Operator &op) {
        constexpr int OFFSET = THREADS / 2;
        x = op(x, __shfl_xor_sync(uint32_t(-1), x, OFFSET));
        return Allreduce<OFFSET>::run(x, op);
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

template<>
struct Allreduce<2> {
template<typename T, typename Operator>
static __device__ __forceinline__ T run(T x, Operator &op) {
    x = op(x, __shfl_xor_sync(uint32_t(-1), x, 1));
    return x;
}
};

////////////////////////////////////////////////////////////////////////////////////////////////////

CUTLASS_HOST_DEVICE
int div_floor(cutlass::FastDivmod const& divmod, int dividend) {
    // Take care of the negative case: https://stackoverflow.com/questions/39304681/division-with-negative-dividend-but-rounded-towards-negative-infinity
    // Maybe the compiler will turn the -1 - * into bit negation operation, I haven't checked.
    return dividend >= 0 ? divmod.divide(dividend) : -1 - divmod.divide(-1 - dividend);
}

CUTLASS_HOST_DEVICE
int round_down(cutlass::FastDivmod const& divmod, int dividend) {
    return div_floor(divmod, dividend) * divmod.divisor;
}

CUTLASS_HOST_DEVICE
int round_up(cutlass::FastDivmod const& divmod, int dividend) {
    return div_floor(divmod, dividend - 1) * divmod.divisor + divmod.divisor;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// For SM80, convert acc_layout from (MMA=4, MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, MMA_N))
// For SM90, convert acc_layout from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
template<bool Transposed=false, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_rowcol(Layout0 acc_layout) {
    if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // SM90, also applies to ppu1.5
        static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
        static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = acc_layout;
        if constexpr (!Transposed) {
            return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)));
        } else {
             return make_layout(make_layout(get<0, 0>(l), get<0, 2>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
        }

    } else {  // SM80
#ifdef USE_PPU   // applies to ppu1.0
        // PPU C layout has eight values for M16 and four for M8.
        static_assert(decltype(size<0>(acc_layout))::value == 8 || decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = logical_divide(acc_layout, Shape<_4>{}); //((2, 4), MMA_M, MMA_N)
#else
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = logical_divide(acc_layout, Shape<_2>{});  // ((2, 2), MMA_M, MMA_N)
#endif
        if constexpr (!Transposed) {
            return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
        } else {
            return make_layout(make_layout(get<0, 0>(l), get<2>(l)), make_layout(get<0, 1>(l), get<1>(l)));
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

// For SM80, convert acc_layout from (MMA=4, MMA_M, MMA_N) to ((4, 2), MMA_M, MMA_N / 2)
// if using m16n8k16, or to (4, MMA_M, MMA_N) if using m16n8k8.
// For SM90, FP16/BF16, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((2, 2, 2), MMA_M, (N / 16, MMA_N))
// For SM90, FP8, convert acc_layout from ((2, 2, N / 8), MMA_M, MMA_N) to ((4, 2, 2), MMA_M, (N / 32, MMA_N))
template<typename MMA_Traits, typename Layout0>
CUTLASS_DEVICE auto convert_layout_acc_Aregs(Layout0 acc_layout) {
    using X = Underscore;
    if constexpr (decltype(rank<0>(acc_layout))::value == 3) {  // SM90, also applies to ppu1.5
        static_assert(decltype(size<0, 0>(acc_layout))::value == 2);
        static_assert(decltype(size<0, 1>(acc_layout))::value == 2);
        static_assert(decltype(rank(acc_layout))::value == 3);
        static_assert(decltype(rank(get<0>(acc_layout)))::value == 3);
        if constexpr (sizeof(typename MMA_Traits::ValTypeA) == 2) {
            auto l = logical_divide(get<0, 2>(acc_layout), Tile<_2>{});  // ((2, N / 16))
            return make_layout(make_layout(get<0, 0>(acc_layout), get<0, 1>(acc_layout), get<0, 0>(l)), get<1>(acc_layout), coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
        } else {
#if !defined(USE_PPU)
            static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
            static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
            static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
            auto l = logical_divide(get<0, 2>(acc_layout), Tile<Layout<Shape<_2, _2>>>{});  // (((2, 2), N / 32))
            // This combines the first two modes (<0, 0> and <0, 1>) into one mode.
            // Will require register shuffling later to be correct.
            return make_layout(make_layout(Layout<_4>{}, get<0, 0, 0>(l), get<0, 0, 1>(l)),
                               get<1>(acc_layout),
                               coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));  // ((4, 2, 2), MMA_M, N / 32 * MMA_N)
            // This combination is right but doesn't work with register shuffling.
            // return make_layout(make_layout(coalesce(make_layout(get<0, 0>(acc_layout), get<0, 0, 0>(l))), get<0, 1>(acc_layout), get<0, 0, 1>(l)),
            //                    get<1>(acc_layout),
            //                    coalesce(make_layout(get<0, 1>(l), get<2>(acc_layout))));
#else
            static_assert(sizeof(typename MMA_Traits::ValTypeA) == 1);
            static_assert(decltype(stride<0, 0>(acc_layout))::value == 1);
            static_assert(decltype(stride<0, 1>(acc_layout))::value == 2);
            auto l = logical_divide(select<0, 2>(acc_layout), Layout<Shape<_4, _2, _2>>{});
            auto res = make_layout(get<0>(l), get<1>(acc_layout), get<1>(l));
            return res;
#endif
        }
    } else {  // SM80
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        constexpr int mma_shape_K = get<2>(typename MMA_Traits::Shape_MNK{});
        static_assert(mma_shape_K == 8 || mma_shape_K == 16);
        if constexpr (mma_shape_K == 8) {
            return acc_layout;
        } else {
            auto l = logical_divide(acc_layout, Shape<X, X, _2>{});  // (4, MMA_M, (2, MMA_N / 2)))
            return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
        }
    }
};

////////////////////////////////////////////////////////////////////////////////////////////////////

#ifdef USE_PPU
template <typename To_type,
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
          bool Packed = false,
#endif
          typename Engine, typename Layout>
inline __device__ auto convert_acc(Tensor<Engine, Layout> const &tensor,
                                   uint32_t lane = get_lane_id()) {
    using From_type = typename Engine::value_type;
    constexpr int numel = decltype(size(tensor))::value;
    NumericArrayConverterPPU<To_type, From_type, numel> convert_op;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    if constexpr (Packed) {
        static_assert(numel == 8 || numel == 16);
        if constexpr (numel == 8) {
            auto frag = convert_op.template convert<true>(
                *reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()), lane);
            return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
        } else {
            cutlass::Array<To_type, numel> frag;
            #pragma unroll
            for (int i = 0; i < numel / 8; ++i) {
                reinterpret_cast<cutlass::Array<To_type, 8> *>(&frag)[i] =
                    NumericArrayConverterPPU<To_type, From_type, 8>{}.template convert<true>(
                        reinterpret_cast<const cutlass::Array<From_type, 8> *>(tensor.data())[i], lane);
            }
            return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
        }
    } else
#endif
    {
        auto frag = convert_op.convert(
            *reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()), lane);
        return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
    }
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename To_type, typename Engine, typename Layout>
CUTLASS_DEVICE auto convert_type_unsafe(Tensor<Engine, Layout> const &tensor) {
    using From_type = typename Engine::value_type;
    static constexpr int numel = decltype(size(tensor))::value;
    cutlass::NumericArrayConverter<To_type, From_type, numel> convert_op;
    // HACK: this requires tensor to be "contiguous"
    auto frag = convert_op(*reinterpret_cast<const cutlass::Array<From_type, numel> *>(tensor.data()));
    return make_tensor(make_rmem_ptr<To_type>(&frag), tensor.layout());
    // Unsafe because we're returning a tensor with memory allocated on the stack. If the compiler does not
    // inline this function, then the memory might not be valid.
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout, typename EngineOut>
CUTLASS_DEVICE void convert_type_out(Tensor<Engine, Layout> const &tensor, Tensor<EngineOut, Layout> &out) {
    // Somehow if we allocate out inside this function and return it, e2e is slower and the output can be wrong.
    using From_type = typename Engine::value_type;
    using To_type = typename EngineOut::value_type;
    static constexpr int FragmentSize = std::max(sizeof(From_type) / sizeof(To_type), sizeof(To_type) / sizeof(From_type));
    static_assert(CUTE_STATIC_V(size(tensor)) % FragmentSize == 0, "Fragment size does not vectorize properly");
    Tensor frag = recast<cutlass::Array<From_type, FragmentSize> const>(tensor);
    Tensor out_frg = recast<cutlass::Array<To_type, FragmentSize>>(out);
    static_assert(size(frag) == size(out_frg));
    cutlass::NumericArrayConverter<To_type, From_type, FragmentSize> convert_op;
    #pragma unroll
    for (int i = 0; i < size(frag); ++i) { out_frg[i] = convert_op(frag[i]); }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Blocks until all but N previous cp.async.commit_group operations have committed.
// This differs from cute::cp_async_wait in that when N = 0 we don't call cp.async.wait_all
// (which is equivalent to commit_group then wait_group 0).
// Instead we just call cp.async.wait_group 0, which is slightly faster.
// https://github.com/NVIDIA/cutlass/blob/master/include/cute/arch/copy_sm80.hpp#L113
template <int N>
CUTE_HOST_DEVICE
void cp_async_wait() {
#if defined(CUTE_ARCH_CP_ASYNC_PPU_ENABLED)
    asm volatile("ppu.cp.async.wait_group %0;\n" :: "n"(N));
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool A, class Mma, class Tensor0>
CUTLASS_DEVICE
auto mma_partition_fragment_AB(Mma const& mma, Tensor0 const& tensor0) {
    if constexpr (A) {
        return mma.partition_fragment_A(tensor0);
    } else {
        return mma.partition_fragment_B(tensor0);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool zero_init=false, int wg_wait=0, bool SwapAB=false, int M_slice=-1,
        typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
CUTLASS_DEVICE void gemm(TiledMma& tiled_mma, Tensor0 const& tCrA, Tensor1 const& tCrB, Tensor2& tCrC) {
#ifndef USE_PPU
    if constexpr (M_slice >= 0) {
        static constexpr int MMA_M = decltype(size<1>(tCrC))::value;
        static_assert(M_slice < MMA_M);
        // After logical_divide, C has shape ((2,2,V), (MMA_M, 1), MMA_N)
        Tensor tCrC_slice = cute::logical_divide(tCrC, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
        if constexpr (!SwapAB) {
            Tensor tCrA_slice = cute::logical_divide(tCrA, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
            gemm<zero_init, wg_wait, SwapAB, /*M_slice=*/-1>(tiled_mma, tCrA_slice, tCrB, tCrC_slice);
        } else {
            Tensor tCrB_slice = cute::logical_divide(tCrB, Shape<cute::Underscore, Int<MMA_M>>{})(_, make_coord(Int<M_slice>{}, _), _);
            gemm<zero_init, wg_wait, SwapAB, /*M_slice=*/-1>(tiled_mma, tCrA, tCrB_slice, tCrC_slice);
        }
    } else {
        constexpr bool Is_RS = !cute::is_base_of<cute::GMMA::DescriptorIterator, typename TiledMma::FrgTypeA>::value;
        // Need to cast away const on tCrA since warpgroup_fence_operand doesn't take const
        if constexpr (Is_RS) {
            if constexpr (!SwapAB) {
                warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
            } else {
                warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
            }
        }
        warpgroup_fence_operand(tCrC);
        warpgroup_arrive();
        if constexpr (zero_init) {
            tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
        }
        static constexpr int kNumKIters = CUTE_STATIC_V(size<2>(tCrA));
        static constexpr int kMaxKIters = 16;
        // Unroll the K mode manually to set scale D to 1
        CUTLASS_PRAGMA_UNROLL
        for (int k_block = 0; k_block < std::min(kNumKIters, kMaxKIters); ++k_block) {
            if constexpr (!SwapAB) {
                cute::gemm(tiled_mma, tCrA(_,_,k_block), tCrB(_,_,k_block), tCrC);
            } else {
                cute::gemm(tiled_mma, tCrB(_,_,k_block), tCrA(_,_,k_block), tCrC);
            }
            tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        }
        // In the case of large kNumKIters, the compiler chooses to store the smem addresses
        // in registers, causing spills. This loop forces the compiler to recompute the addresses.
        if constexpr (kNumKIters > kMaxKIters) {
            // This will always be zero, just a way to force the compiler to recompute the smem
            // addresses. This results in USEL instructions. There's probably a better way to do this.
            int const k_offset = cutlass::canonical_warp_group_idx() < 128 ? 0 : 1;
            CUTLASS_PRAGMA_UNROLL
            for (int k_block = kMaxKIters; k_block < kNumKIters; ++k_block) {
                if constexpr (!SwapAB) {
                    cute::gemm(tiled_mma, tCrA(_,_,k_block + k_offset), tCrB(_,_,k_block + k_offset), tCrC);
                } else {
                    cute::gemm(tiled_mma, tCrB(_,_,k_block + k_offset), tCrA(_,_,k_block + k_offset), tCrC);
                }
                tiled_mma.accumulate_ = GMMA::ScaleOut::One;
            }
        }
        warpgroup_commit_batch();
        if constexpr (wg_wait >= 0) { warpgroup_wait<wg_wait>(); }
        warpgroup_fence_operand(tCrC);
        if constexpr (Is_RS) {
            if constexpr (!SwapAB) {
                warpgroup_fence_operand(const_cast<Tensor0 &>(tCrA));
            } else {
                warpgroup_fence_operand(const_cast<Tensor1 &>(tCrB));
            }
        }
    }
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<bool A_in_regs=false, bool B_in_regs=false, bool SwapAB=false,
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
         int PrefetchB=1,
#endif
#ifdef USE_PPU
         bool PrefetchAB=false, bool Serpentine=PrefetchAB,
#endif
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
         bool HookBeforePrefetchB=false,
#endif
#endif
         typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                              Tensor4 const& tCsB, TiledMma tiled_mma,
                              TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                              ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    static_assert(PrefetchB == 1 || PrefetchB == 2);
    static_assert(PrefetchB == 1 || (!B_in_regs && !SwapAB));
#endif
    if constexpr (SwapAB) {
        gemm_sm80<B_in_regs, A_in_regs>(acc, tCrB, tCrA, tCsB, tCsA, tiled_mma, smem_tiled_copy_B, smem_tiled_copy_A, smem_thr_copy_B, smem_thr_copy_A, fn);
    } else {
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
#ifdef USE_PPU
        #pragma hggc mmatiestrictly
        {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        if constexpr (PrefetchB == 2) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
#ifdef FLASHATTENTION_QSA_FAST_TU
            if constexpr (HookBeforePrefetchB && !std::is_same_v<Hook, std::nullptr_t>) {
                if constexpr (!std::is_invocable_v<Hook, int, int>) {
                    fn();
                    __ppu_sched_bound();
                }
            }
#endif
        }
#endif
        if constexpr (PrefetchAB) {
            static_assert(!A_in_regs && !B_in_regs && !SwapAB);
            cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
            cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
        }
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if constexpr (PrefetchAB) {
                if (i + 1 < size<2>(tCrA)) {
                    cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
                    cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
                }
            } else {
                if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i), tCrA_copy_view(_, _, i)); }
                if (!B_in_regs) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (PrefetchB == 2) {
                        if (i + 1 < size<2>(tCrA)) {
                            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
                        }
                    } else
#endif
                    {
                        cute::copy(smem_tiled_copy_B, tCsB(_, _, i), tCrB_copy_view(_, _, i));
                    }
                }
            }
            if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
                if constexpr (std::is_invocable_v<Hook, int, int>) { fn(i, int(size<2>(tCrA))); }
#ifdef FLASHATTENTION_QSA_FAST_TU
                else if (i == 0) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (!(PrefetchB == 2 && HookBeforePrefetchB)) { fn(); }
#else
                    fn();
#endif
                }
#else
                else if (i == 0) { fn(); }
#endif
            }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (PrefetchB == 2) { __ppu_sched_bound(); }
#endif
            if constexpr (PrefetchAB) {
                __ppu_sched_bound();
                for_each(make_int_sequence<decltype(size<1>(acc))::value>{}, [&](auto m) {
                    for_each(make_int_sequence<decltype(size<2>(acc))::value>{}, [&](auto n) {
                        // Alternate direction across rows to reuse the last B fragment.
                        constexpr int col = Serpentine && (decltype(m)::value % 2)
                            ? decltype(size<2>(acc))::value - 1 - decltype(n)::value : decltype(n)::value;
                        cute::gemm(tiled_mma, tCrA(_, m, i), tCrB(_, Int<col>{}, i), acc(_, m, Int<col>{}));
                    });
                });
            } else {
                cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
            }
        }
        }
#else
        if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{})); }
        if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{})); }
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i < size<2>(tCrA) - 1) {
                if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1)); }
                if (!B_in_regs) { cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1)); }
            }
            if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
                if constexpr (std::is_invocable_v<Hook, int, int>) { fn(i, int(size<2>(tCrA))); }
                else if (i == 0) { fn(); }
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
#endif
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

#ifdef USE_PPU
template<int kBlockN, int kBlockNPagedPerAiuLoad, int kHeadDim, int kBlockKSmem,
         bool A_in_regs=false, bool B_in_regs=false, bool SwapAB=false,
         typename Tensor0, typename Tensor1,
         typename Tensor2, typename Tensor3, typename Tensor4,
         typename TiledMma, typename TiledCopyA, typename TiledCopyB,
         typename ThrCopyA, typename ThrCopyB, typename Hook>
CUTLASS_DEVICE void gemm_sm80_kv_paged_aiu(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsA,
                                           Tensor4 const& tCsB, TiledMma tiled_mma,
                                           TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B,
                                           ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B, Hook fn) {
    if constexpr (SwapAB) {
        gemm_sm80_kv_paged_aiu<kBlockN, kBlockNPagedPerAiuLoad, kHeadDim, kBlockKSmem, B_in_regs, A_in_regs>(acc, tCrB, tCrA, tCsB, tCsA, tiled_mma, smem_tiled_copy_B, smem_tiled_copy_A, smem_thr_copy_B, smem_thr_copy_A, fn);
    } else {
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));            // M
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
        constexpr int OFFSET_MMA_N = kBlockNPagedPerAiuLoad * kBlockKSmem;
        constexpr int OFFSET_TILE = kBlockN * kBlockKSmem;
        int MMA_K_PER_TILE = size<2>(tCrB) / (kHeadDim / kBlockKSmem);
        Tensor tCsB_rTile = make_tensor(tCsB.data(), tCsB.layout());
        Tensor tCsB_sTile = make_tensor(tCsB.data(), tCsB.layout());
        #pragma hggc mmatiestrictly
        {
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (!A_in_regs) { cute::copy(smem_tiled_copy_A, tCsA(_, _, i), tCrA_copy_view(_, _, i)); }
            if (!B_in_regs) {
                tCsB_rTile.data() = tCsB_sTile.data();
                for (int n = 0; n < size<1>(tCrB) / (kBlockNPagedPerAiuLoad / 16); n++) {
                    #pragma unroll
                    for (int j = 0; j < kBlockNPagedPerAiuLoad / 16; j++) {
                        cute::copy(smem_tiled_copy_B, tCsB_rTile(_, j, i % MMA_K_PER_TILE), tCrB_copy_view(_, n * (kBlockNPagedPerAiuLoad / 16) + j, i));
                    }
                    tCsB_rTile.data() = tCsB_rTile.data() + OFFSET_MMA_N;
                }
                if ((i + 1) % MMA_K_PER_TILE == 0) {
                    tCsB_sTile.data() = tCsB_sTile.data() + OFFSET_TILE;
                }
            }
            if constexpr (!std::is_same_v<Hook, std::nullptr_t>) {
                if (i == 0) { fn(); }
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
        }
    }
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(USE_PPU) && defined(FLASHATTENTION_QSA_FAST_TU)
// Batched chunk PV for SM80 GroupPrefix: issues Chunk back-to-back TSM loads
// then Chunk back-to-back MMAs, avoiding 1-for-1 tsm.ld<->v.mma contention and WAR stalls.
template<int Chunk, bool BoundAfterMma = false, typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80_chunk(Tensor0 &acc, Tensor1 &tCrA, Tensor2 const& tCrB_proto, Tensor3 const& tCsB,
                                       TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                                       ThrCopy smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB_proto) == size<2>(acc));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB_proto));
    constexpr int kMmaM = decltype(size<1>(acc))::value;
    constexpr int kMmaN = decltype(size<2>(acc))::value;
    constexpr int kMmaK = decltype(size<2>(tCrA))::value;
    static_assert(kMmaM == 1 && (kMmaN % Chunk == 0));
    constexpr int kChunksPerK = kMmaN / Chunk;
    using Element = typename Tensor2::value_type;
    Tensor buf = make_tensor<Element>(make_shape(shape<0>(tCrB_proto), Int<Chunk>{}, _1{}));
    Tensor buf_copy = smem_thr_copy_B.retile_D(buf);
    #pragma hggc mmatiestrictly
    {
    cute::for_each(cute::make_int_sequence<kMmaK>{}, [&](auto kc) {
        constexpr int k = decltype(kc)::value;
        cute::for_each(cute::make_int_sequence<kChunksPerK>{}, [&](auto cc) {
            constexpr int n0 = decltype(cc)::value * Chunk;
            cute::for_each(cute::make_int_sequence<Chunk>{}, [&](auto ic) {
                constexpr int i = decltype(ic)::value;
                cute::copy(smem_tiled_copy_B, tCsB(_, Int<n0 + i>{}, Int<k>{}), buf_copy(_, Int<i>{}, _0{}));
            });
            __ppu_sched_bound();
            cute::for_each(cute::make_int_sequence<Chunk>{}, [&](auto ic) {
                constexpr int i = decltype(ic)::value;
                cute::gemm(tiled_mma, tCrA(_, _0{}, Int<k>{}), buf(_, Int<i>{}, _0{}), acc(_, _0{}, Int<n0 + i>{}));
            });
            if constexpr (BoundAfterMma) { __ppu_sched_bound(); }
        });
    });
    }
}

#endif
template<
#ifdef USE_PPU
         bool ColumnStripe=false, bool PrefetchB=false,
#endif
         typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
                                 TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                                 ThrCopy smem_thr_copy_B) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));                     // MMA_N
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));                     // MMA_K
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));            // N
#ifdef USE_PPU
    if constexpr (PrefetchB) {
        static_assert(!ColumnStripe);
        cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
        #pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i + 1 < size<2>(tCrA)) {
                cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
    } else {
    #pragma hggc mmatiestrictly
    {
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if constexpr (ColumnStripe) {
            // Consume the V columns covered by each shared-memory copy together.
            constexpr int copies = decltype(size<1>(tCrB_copy_view))::value;
            constexpr int columns = decltype(size<2>(acc))::value;
            static_assert(columns % copies == 0);
            for_each(make_int_sequence<copies>{}, [&](auto group) {
                cute::copy(smem_tiled_copy_B, tCsB(_, group, i), tCrB_copy_view(_, group, i));
                for_each(make_int_sequence<columns / copies>{}, [&](auto part) {
                    constexpr int col = decltype(group)::value * (columns / copies) + decltype(part)::value;
                    for_each(make_int_sequence<decltype(size<1>(acc))::value>{}, [&](auto m) {
                        cute::gemm(tiled_mma, tCrA(_, m, i), tCrB(_, Int<col>{}, i), acc(_, m, Int<col>{}));
                    });
                });
            });
        } else {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i), tCrB_copy_view(_, _, i));
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
    }
    }
    }
#else
    cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA); ++i) {
        if (i < size<2>(tCrA) - 1) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
        }
        cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
    }
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////////////////////////

#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
// Overlap K loads with D256 QK MMAs using a four-fragment window.
// Preloading Q0 avoids keeping that Q fragment live across PV.
template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
          typename TiledMma, typename TiledCopyB, typename ThrCopyB, typename TensorQ0>
CUTLASS_DEVICE void gemm_sm80_d256_qk_prefetch4(
        Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const &tCsB,
        TiledMma tiled_mma, TiledCopyB smem_tiled_copy_B, ThrCopyB smem_thr_copy_B,
        TensorQ0 const& q0_prefetched) {
    CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
    CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
    CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
    Tensor b_copy = smem_thr_copy_B.retile_D(tCrB);
    CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(b_copy));
    CUTE_STATIC_ASSERT_V(size<2>(tCsB) == size<2>(b_copy));
    constexpr int NM = decltype(size<1>(tCrA))::value;
    constexpr int NN = decltype(size<1>(tCrB))::value;
    constexpr int NK = decltype(size<2>(tCrA))::value;
    constexpr int Window = 4;
    constexpr int Total = NN * NK;
    static_assert(NM == 1 && NN == 4 && NK == 16);
    auto load = [&](auto ij) {
        constexpr int j = decltype(ij)::value;
        constexpr int ik = j / NN;
        constexpr int in = j % NN;
        cute::copy(smem_tiled_copy_B, tCsB(_, Int<in>{}, Int<ik>{}),
                   b_copy(_, Int<in>{}, Int<ik>{}));
    };
    Tensor q0 = make_tensor_like(tCrA(_, _0{}, _0{}));
    cute::copy(q0_prefetched, q0);
    #pragma hggc mmatiestrictly
    {
        for_each(make_int_sequence<Window>{}, [&](auto ij) { load(ij); });
        __ppu_sched_bound();
        for_each(make_int_sequence<Total>{}, [&](auto ij) {
            constexpr int j = decltype(ij)::value;
            constexpr int ik = j / NN;
            constexpr int in = j % NN;
            for_each(make_int_sequence<NM>{}, [&](auto im) {
                if constexpr (ik == 0) {
                    cute::gemm(tiled_mma, q0, tCrB(_, Int<in>{}, Int<ik>{}), acc(_, im, Int<in>{}));
                } else {
                    cute::gemm(tiled_mma, tCrA(_, im, Int<ik>{}),
                               tCrB(_, Int<in>{}, Int<ik>{}), acc(_, im, Int<in>{}));
                }
            });
            constexpr int next = j + Window;
            if constexpr (next < Total) {
                load(Int<next>{});
                __ppu_sched_bound();
            }
        });
    }
}

// Stream the first 128 Q columns through two alternating fragments. Cache the rest.
static constexpr int MaskedD256StreamedQ = 8;

template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
          typename TiledMma, typename TiledCopyB, typename ThrCopyB, typename TensorQ0,
          typename LoadQ>
CUTLASS_DEVICE void gemm_sm80_d256_qk_masked(
        Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const &tCsB,
        TiledMma tiled_mma, TiledCopyB smem_tiled_copy_B, ThrCopyB smem_thr_copy_B,
        TensorQ0 const& q0_prefetched, LoadQ load_q) {
    Tensor b_copy = smem_thr_copy_B.retile_D(tCrB);
    static_assert(decltype(size<1>(tCrA))::value == 1);
    static_assert(decltype(size<1>(tCrB))::value == 4);
    static_assert(decltype(size<2>(tCrA))::value == 16);
    auto load = [&](auto ij) {
        constexpr int j = decltype(ij)::value;
        cute::copy(smem_tiled_copy_B, tCsB(_, Int<j % 4>{}, Int<j / 4>{}),
                   b_copy(_, Int<j % 4>{}, Int<j / 4>{}));
    };
    Tensor q_buf0 = make_tensor_like(tCrA(_, _0{}, _0{}));
    Tensor q_buf1 = make_tensor_like(tCrA(_, _0{}, _0{}));
    cute::copy(q0_prefetched, q_buf0);
    #pragma hggc mmatiestrictly
    {
        for_each(make_int_sequence<4>{}, [&](auto ij) { load(ij); });
        load_q(Int<1>{}, q_buf1);
        __ppu_sched_bound();
        for_each(make_int_sequence<16>{}, [&](auto k) {
            constexpr int ik = decltype(k)::value;
            if constexpr (ik > 0 && ik + 1 < MaskedD256StreamedQ) {
                if constexpr (ik % 2 == 1) { load_q(Int<ik + 1>{}, q_buf0); }
                else { load_q(Int<ik + 1>{}, q_buf1); }
            }
            for_each(make_int_sequence<4>{}, [&](auto n) {
                constexpr int in = decltype(n)::value;
                if constexpr (ik < MaskedD256StreamedQ && ik % 2 == 0) {
                    cute::gemm(tiled_mma, q_buf0, tCrB(_, n, k), acc(_, _0{}, n));
                } else if constexpr (ik < MaskedD256StreamedQ && ik % 2 == 1) {
                    cute::gemm(tiled_mma, q_buf1, tCrB(_, n, k), acc(_, _0{}, n));
                } else {
                    cute::gemm(tiled_mma, tCrA(_, _0{}, k), tCrB(_, n, k), acc(_, _0{}, n));
                }
                constexpr int next = ik * 4 + in + 4;
                if constexpr (next < 64) { load(Int<next>{}); __ppu_sched_bound(); }
            });
        });
    }
}

namespace decoupled_d256_detail {

enum class PvOp { Scale, Exp, Sum, Pack, Load, Mma };
struct PvEvent { PvOp op; int a, b, c; };

// Preserve the existing D256/V256 steady-step softmax/PV order. Indices are
// compile-time constants: Scale/Exp/Sum use (row, column, reversed_add),
// Pack uses (packed_word, row, column), and Load/Mma use (N, K, unused).
template <bool CheckInf> struct PvSchedule;

template <> struct PvSchedule<true> {
    static constexpr PvEvent events[] = {
        {PvOp::Scale, 0, 13, 0}, {PvOp::Scale, 0, 14, 0}, {PvOp::Scale, 0, 12, 0},
        {PvOp::Scale, 1, 0, 0}, {PvOp::Scale, 1, 1, 0}, {PvOp::Scale, 0, 0, 0},
        {PvOp::Scale, 0, 1, 0}, {PvOp::Scale, 0, 2, 0}, {PvOp::Exp, 1, 0, 0},
        {PvOp::Scale, 0, 3, 0}, {PvOp::Scale, 1, 13, 0}, {PvOp::Scale, 1, 2, 0},
        {PvOp::Exp, 1, 1, 0}, {PvOp::Scale, 1, 3, 0}, {PvOp::Scale, 0, 4, 0},
        {PvOp::Scale, 0, 5, 0}, {PvOp::Scale, 0, 6, 0}, {PvOp::Sum, 1, 0, 0},
        {PvOp::Scale, 0, 7, 0}, {PvOp::Scale, 1, 6, 0}, {PvOp::Scale, 1, 7, 0},
        {PvOp::Scale, 0, 8, 0}, {PvOp::Scale, 0, 9, 0}, {PvOp::Scale, 1, 8, 0},
        {PvOp::Scale, 1, 9, 0}, {PvOp::Scale, 1, 12, 0}, {PvOp::Scale, 1, 4, 0},
        {PvOp::Scale, 0, 10, 0}, {PvOp::Scale, 0, 11, 0}, {PvOp::Scale, 0, 15, 0},
        {PvOp::Scale, 1, 5, 0}, {PvOp::Scale, 1, 10, 0}, {PvOp::Scale, 1, 11, 0},
        {PvOp::Scale, 1, 14, 0}, {PvOp::Scale, 1, 15, 0}, {PvOp::Sum, 1, 1, 1},
        {PvOp::Pack, 1, 1, 0}, {PvOp::Load, 0, 0, 0}, {PvOp::Exp, 0, 0, 0},
        {PvOp::Exp, 0, 1, 0}, {PvOp::Exp, 1, 2, 0}, {PvOp::Sum, 0, 0, 0},
        {PvOp::Exp, 0, 2, 0}, {PvOp::Sum, 0, 1, 1}, {PvOp::Pack, 0, 0, 0},
        {PvOp::Exp, 0, 3, 0}, {PvOp::Sum, 1, 2, 1}, {PvOp::Exp, 1, 3, 0},
        {PvOp::Sum, 0, 2, 1}, {PvOp::Exp, 1, 4, 0}, {PvOp::Sum, 0, 3, 1},
        {PvOp::Pack, 2, 0, 2}, {PvOp::Exp, 0, 4, 0}, {PvOp::Sum, 1, 3, 1},
        {PvOp::Pack, 3, 1, 2}, {PvOp::Exp, 0, 5, 0}, {PvOp::Sum, 1, 4, 1},
        {PvOp::Mma, 0, 0, 0}, {PvOp::Exp, 1, 5, 0}, {PvOp::Sum, 0, 4, 1},
        {PvOp::Exp, 1, 6, 0}, {PvOp::Sum, 0, 5, 1}, {PvOp::Pack, 4, 0, 4},
        {PvOp::Exp, 0, 7, 0}, {PvOp::Sum, 1, 5, 1}, {PvOp::Pack, 5, 1, 4},
        {PvOp::Load, 1, 0, 0}, {PvOp::Exp, 0, 6, 0}, {PvOp::Load, 2, 0, 0},
        {PvOp::Sum, 1, 6, 1}, {PvOp::Exp, 1, 7, 0}, {PvOp::Exp, 0, 10, 0},
        {PvOp::Sum, 0, 6, 1}, {PvOp::Sum, 0, 7, 1}, {PvOp::Exp, 0, 11, 0},
        {PvOp::Sum, 1, 7, 1}, {PvOp::Exp, 1, 8, 0}, {PvOp::Mma, 1, 0, 0},
        {PvOp::Exp, 1, 9, 0}, {PvOp::Mma, 2, 0, 0}, {PvOp::Exp, 1, 10, 0},
        {PvOp::Sum, 1, 8, 1}, {PvOp::Load, 3, 0, 0}, {PvOp::Exp, 1, 11, 0},
        {PvOp::Sum, 1, 9, 1}, {PvOp::Load, 4, 0, 0}, {PvOp::Exp, 0, 12, 0},
        {PvOp::Sum, 1, 10, 1}, {PvOp::Exp, 0, 13, 0}, {PvOp::Sum, 1, 11, 1},
        {PvOp::Exp, 0, 14, 0}, {PvOp::Exp, 0, 15, 0}, {PvOp::Mma, 3, 0, 0},
        {PvOp::Exp, 1, 13, 0}, {PvOp::Mma, 4, 0, 0}, {PvOp::Exp, 1, 15, 0},
        {PvOp::Load, 5, 0, 0}, {PvOp::Load, 6, 0, 0}, {PvOp::Mma, 5, 0, 0},
        {PvOp::Mma, 6, 0, 0}, {PvOp::Load, 7, 0, 0}, {PvOp::Load, 8, 0, 0},
        {PvOp::Mma, 7, 0, 0}, {PvOp::Mma, 8, 0, 0}, {PvOp::Load, 9, 0, 0},
        {PvOp::Load, 10, 0, 0}, {PvOp::Mma, 9, 0, 0}, {PvOp::Mma, 10, 0, 0},
        {PvOp::Load, 11, 0, 0}, {PvOp::Load, 12, 0, 0}, {PvOp::Mma, 11, 0, 0},
        {PvOp::Mma, 12, 0, 0}, {PvOp::Load, 13, 0, 0}, {PvOp::Load, 14, 0, 0},
        {PvOp::Mma, 13, 0, 0}, {PvOp::Mma, 14, 0, 0}, {PvOp::Load, 15, 0, 0},
        {PvOp::Load, 0, 1, 0}, {PvOp::Mma, 15, 0, 0}, {PvOp::Load, 1, 1, 0},
        {PvOp::Pack, 6, 0, 6}, {PvOp::Load, 2, 1, 0}, {PvOp::Pack, 7, 1, 6},
        {PvOp::Load, 3, 1, 0}, {PvOp::Exp, 0, 8, 0}, {PvOp::Mma, 0, 1, 0},
        {PvOp::Exp, 0, 9, 0}, {PvOp::Exp, 1, 12, 0}, {PvOp::Sum, 0, 8, 1},
        {PvOp::Load, 4, 1, 0}, {PvOp::Exp, 1, 14, 0}, {PvOp::Sum, 0, 9, 1},
        {PvOp::Mma, 1, 1, 0}, {PvOp::Sum, 0, 10, 1}, {PvOp::Sum, 1, 12, 1},
        {PvOp::Mma, 2, 1, 0}, {PvOp::Sum, 0, 11, 1}, {PvOp::Sum, 1, 13, 1},
        {PvOp::Mma, 3, 1, 0}, {PvOp::Sum, 0, 12, 1}, {PvOp::Load, 5, 1, 0},
        {PvOp::Sum, 0, 13, 1}, {PvOp::Sum, 1, 14, 1}, {PvOp::Load, 6, 1, 0},
        {PvOp::Sum, 0, 14, 1}, {PvOp::Load, 7, 1, 0}, {PvOp::Sum, 0, 15, 1},
        {PvOp::Mma, 4, 1, 0}, {PvOp::Load, 8, 1, 0}, {PvOp::Mma, 5, 1, 0},
        {PvOp::Mma, 6, 1, 0}, {PvOp::Mma, 7, 1, 0}, {PvOp::Load, 9, 1, 0},
        {PvOp::Load, 10, 1, 0}, {PvOp::Load, 11, 1, 0}, {PvOp::Mma, 8, 1, 0},
        {PvOp::Load, 12, 1, 0}, {PvOp::Mma, 9, 1, 0}, {PvOp::Mma, 10, 1, 0},
        {PvOp::Mma, 11, 1, 0}, {PvOp::Load, 13, 1, 0}, {PvOp::Load, 14, 1, 0},
        {PvOp::Load, 15, 1, 0}, {PvOp::Mma, 12, 1, 0}, {PvOp::Load, 0, 2, 0},
        {PvOp::Mma, 13, 1, 0}, {PvOp::Mma, 14, 1, 0}, {PvOp::Mma, 15, 1, 0},
        {PvOp::Load, 1, 2, 0}, {PvOp::Pack, 8, 0, 8}, {PvOp::Pack, 9, 1, 8},
        {PvOp::Pack, 10, 0, 10}, {PvOp::Load, 2, 2, 0}, {PvOp::Pack, 11, 1, 10},
        {PvOp::Load, 3, 2, 0}, {PvOp::Sum, 1, 15, 1}, {PvOp::Mma, 0, 2, 0},
        {PvOp::Mma, 1, 2, 0}, {PvOp::Load, 4, 2, 0}, {PvOp::Mma, 2, 2, 0},
        {PvOp::Load, 5, 2, 0}, {PvOp::Mma, 3, 2, 0}, {PvOp::Load, 6, 2, 0},
        {PvOp::Load, 7, 2, 0}, {PvOp::Mma, 4, 2, 0}, {PvOp::Mma, 5, 2, 0},
        {PvOp::Load, 8, 2, 0}, {PvOp::Mma, 6, 2, 0}, {PvOp::Load, 9, 2, 0},
        {PvOp::Mma, 7, 2, 0}, {PvOp::Load, 10, 2, 0}, {PvOp::Load, 11, 2, 0},
        {PvOp::Mma, 8, 2, 0}, {PvOp::Mma, 9, 2, 0}, {PvOp::Load, 12, 2, 0},
        {PvOp::Mma, 10, 2, 0}, {PvOp::Load, 13, 2, 0}, {PvOp::Mma, 11, 2, 0},
        {PvOp::Load, 14, 2, 0}, {PvOp::Load, 15, 2, 0}, {PvOp::Mma, 12, 2, 0},
        {PvOp::Mma, 13, 2, 0}, {PvOp::Load, 0, 3, 0}, {PvOp::Mma, 14, 2, 0},
        {PvOp::Load, 1, 3, 0}, {PvOp::Mma, 15, 2, 0}, {PvOp::Pack, 12, 0, 12},
        {PvOp::Pack, 13, 1, 12}, {PvOp::Pack, 14, 0, 14}, {PvOp::Load, 2, 3, 0},
        {PvOp::Pack, 15, 1, 14}, {PvOp::Load, 3, 3, 0}, {PvOp::Load, 4, 3, 0},
        {PvOp::Mma, 0, 3, 0}, {PvOp::Mma, 1, 3, 0}, {PvOp::Load, 5, 3, 0},
        {PvOp::Load, 6, 3, 0}, {PvOp::Mma, 2, 3, 0}, {PvOp::Mma, 3, 3, 0},
        {PvOp::Mma, 4, 3, 0}, {PvOp::Load, 7, 3, 0}, {PvOp::Load, 8, 3, 0},
        {PvOp::Load, 9, 3, 0}, {PvOp::Mma, 5, 3, 0}, {PvOp::Mma, 6, 3, 0},
        {PvOp::Load, 10, 3, 0}, {PvOp::Load, 11, 3, 0}, {PvOp::Mma, 7, 3, 0},
        {PvOp::Mma, 8, 3, 0}, {PvOp::Mma, 9, 3, 0}, {PvOp::Load, 12, 3, 0},
        {PvOp::Load, 13, 3, 0}, {PvOp::Load, 14, 3, 0}, {PvOp::Mma, 10, 3, 0},
        {PvOp::Mma, 11, 3, 0}, {PvOp::Load, 15, 3, 0}, {PvOp::Mma, 12, 3, 0},
        {PvOp::Mma, 13, 3, 0}, {PvOp::Mma, 14, 3, 0}, {PvOp::Mma, 15, 3, 0},
    };
};

template <> struct PvSchedule<false> {
    static constexpr PvEvent events[] = {
        {PvOp::Scale, 0, 0, 0}, {PvOp::Scale, 0, 2, 0}, {PvOp::Scale, 0, 1, 0},
        {PvOp::Scale, 0, 3, 0}, {PvOp::Scale, 1, 2, 0}, {PvOp::Scale, 1, 3, 0},
        {PvOp::Scale, 0, 4, 0}, {PvOp::Scale, 0, 5, 0}, {PvOp::Scale, 0, 6, 0},
        {PvOp::Scale, 0, 7, 0}, {PvOp::Scale, 1, 6, 0}, {PvOp::Scale, 1, 7, 0},
        {PvOp::Scale, 0, 8, 0}, {PvOp::Scale, 0, 12, 0}, {PvOp::Scale, 0, 13, 0},
        {PvOp::Scale, 0, 9, 0}, {PvOp::Scale, 0, 10, 0}, {PvOp::Scale, 0, 11, 0},
        {PvOp::Scale, 0, 14, 0}, {PvOp::Scale, 0, 15, 0}, {PvOp::Scale, 1, 12, 0},
        {PvOp::Scale, 1, 13, 0}, {PvOp::Load, 0, 0, 0}, {PvOp::Exp, 0, 0, 0},
        {PvOp::Scale, 1, 0, 0}, {PvOp::Exp, 0, 1, 0}, {PvOp::Scale, 1, 1, 0},
        {PvOp::Exp, 1, 0, 0}, {PvOp::Sum, 0, 0, 0}, {PvOp::Scale, 1, 4, 0},
        {PvOp::Scale, 1, 5, 0}, {PvOp::Scale, 1, 8, 0}, {PvOp::Scale, 1, 14, 0},
        {PvOp::Exp, 1, 1, 0}, {PvOp::Scale, 1, 9, 0}, {PvOp::Scale, 1, 10, 0},
        {PvOp::Scale, 1, 11, 0}, {PvOp::Scale, 1, 15, 0}, {PvOp::Sum, 0, 1, 1},
        {PvOp::Pack, 0, 0, 0}, {PvOp::Exp, 1, 2, 0}, {PvOp::Sum, 1, 0, 0},
        {PvOp::Pack, 1, 1, 0}, {PvOp::Sum, 1, 1, 1}, {PvOp::Exp, 0, 2, 0},
        {PvOp::Exp, 0, 3, 0}, {PvOp::Sum, 1, 2, 1}, {PvOp::Exp, 1, 3, 0},
        {PvOp::Sum, 0, 2, 1}, {PvOp::Exp, 0, 6, 0}, {PvOp::Sum, 0, 3, 1},
        {PvOp::Pack, 2, 0, 2}, {PvOp::Exp, 0, 7, 0}, {PvOp::Pack, 3, 1, 2},
        {PvOp::Load, 1, 0, 0}, {PvOp::Sum, 1, 3, 1}, {PvOp::Exp, 1, 4, 0},
        {PvOp::Mma, 0, 0, 0}, {PvOp::Exp, 0, 4, 0}, {PvOp::Exp, 0, 5, 0},
        {PvOp::Sum, 1, 4, 1}, {PvOp::Load, 2, 0, 0}, {PvOp::Exp, 1, 5, 0},
        {PvOp::Exp, 1, 6, 0}, {PvOp::Mma, 1, 0, 0}, {PvOp::Exp, 1, 7, 0},
        {PvOp::Exp, 0, 9, 0}, {PvOp::Load, 3, 0, 0}, {PvOp::Exp, 0, 10, 0},
        {PvOp::Mma, 2, 0, 0}, {PvOp::Exp, 0, 11, 0}, {PvOp::Exp, 1, 10, 0},
        {PvOp::Load, 4, 0, 0}, {PvOp::Exp, 1, 8, 0}, {PvOp::Sum, 1, 5, 1},
        {PvOp::Exp, 1, 9, 0}, {PvOp::Mma, 3, 0, 0}, {PvOp::Exp, 1, 11, 0},
        {PvOp::Exp, 0, 12, 0}, {PvOp::Load, 5, 0, 0}, {PvOp::Exp, 0, 14, 0},
        {PvOp::Mma, 4, 0, 0}, {PvOp::Exp, 0, 15, 0}, {PvOp::Exp, 1, 12, 0},
        {PvOp::Load, 6, 0, 0}, {PvOp::Exp, 1, 13, 0}, {PvOp::Exp, 1, 14, 0},
        {PvOp::Mma, 5, 0, 0}, {PvOp::Exp, 1, 15, 0}, {PvOp::Load, 7, 0, 0},
        {PvOp::Mma, 6, 0, 0}, {PvOp::Load, 8, 0, 0}, {PvOp::Mma, 7, 0, 0},
        {PvOp::Load, 9, 0, 0}, {PvOp::Mma, 8, 0, 0}, {PvOp::Load, 10, 0, 0},
        {PvOp::Mma, 9, 0, 0}, {PvOp::Load, 11, 0, 0}, {PvOp::Mma, 10, 0, 0},
        {PvOp::Load, 12, 0, 0}, {PvOp::Mma, 11, 0, 0}, {PvOp::Load, 13, 0, 0},
        {PvOp::Mma, 12, 0, 0}, {PvOp::Load, 14, 0, 0}, {PvOp::Mma, 13, 0, 0},
        {PvOp::Load, 15, 0, 0}, {PvOp::Mma, 14, 0, 0}, {PvOp::Load, 0, 1, 0},
        {PvOp::Mma, 15, 0, 0}, {PvOp::Load, 1, 1, 0}, {PvOp::Pack, 4, 0, 4},
        {PvOp::Pack, 5, 1, 4}, {PvOp::Pack, 6, 0, 6}, {PvOp::Pack, 7, 1, 6},
        {PvOp::Sum, 0, 4, 1}, {PvOp::Load, 2, 1, 0}, {PvOp::Sum, 0, 5, 1},
        {PvOp::Sum, 1, 6, 1}, {PvOp::Mma, 0, 1, 0}, {PvOp::Exp, 0, 8, 0},
        {PvOp::Sum, 0, 6, 1}, {PvOp::Sum, 1, 7, 1}, {PvOp::Sum, 0, 7, 1},
        {PvOp::Exp, 0, 13, 0}, {PvOp::Load, 3, 1, 0}, {PvOp::Sum, 0, 8, 1},
        {PvOp::Mma, 1, 1, 0}, {PvOp::Sum, 0, 9, 1}, {PvOp::Sum, 0, 10, 1},
        {PvOp::Sum, 0, 11, 1}, {PvOp::Mma, 2, 1, 0}, {PvOp::Sum, 0, 12, 1},
        {PvOp::Load, 4, 1, 0}, {PvOp::Sum, 0, 13, 1}, {PvOp::Sum, 0, 14, 1},
        {PvOp::Load, 5, 1, 0}, {PvOp::Mma, 3, 1, 0}, {PvOp::Load, 6, 1, 0},
        {PvOp::Mma, 4, 1, 0}, {PvOp::Mma, 5, 1, 0}, {PvOp::Load, 7, 1, 0},
        {PvOp::Load, 8, 1, 0}, {PvOp::Mma, 6, 1, 0}, {PvOp::Load, 9, 1, 0},
        {PvOp::Mma, 7, 1, 0}, {PvOp::Mma, 8, 1, 0}, {PvOp::Load, 10, 1, 0},
        {PvOp::Load, 11, 1, 0}, {PvOp::Mma, 9, 1, 0}, {PvOp::Load, 12, 1, 0},
        {PvOp::Mma, 10, 1, 0}, {PvOp::Mma, 11, 1, 0}, {PvOp::Load, 13, 1, 0},
        {PvOp::Load, 14, 1, 0}, {PvOp::Mma, 12, 1, 0}, {PvOp::Load, 15, 1, 0},
        {PvOp::Mma, 13, 1, 0}, {PvOp::Mma, 14, 1, 0}, {PvOp::Load, 0, 2, 0},
        {PvOp::Mma, 15, 1, 0}, {PvOp::Load, 1, 2, 0}, {PvOp::Pack, 8, 0, 8},
        {PvOp::Load, 2, 2, 0}, {PvOp::Pack, 9, 1, 8}, {PvOp::Pack, 10, 0, 10},
        {PvOp::Pack, 11, 1, 10}, {PvOp::Sum, 1, 8, 1}, {PvOp::Sum, 1, 9, 1},
        {PvOp::Mma, 0, 2, 0}, {PvOp::Sum, 1, 10, 1}, {PvOp::Sum, 1, 11, 1},
        {PvOp::Sum, 1, 12, 1}, {PvOp::Sum, 1, 13, 1}, {PvOp::Load, 3, 2, 0},
        {PvOp::Sum, 1, 14, 1}, {PvOp::Mma, 1, 2, 0}, {PvOp::Mma, 2, 2, 0},
        {PvOp::Load, 4, 2, 0}, {PvOp::Load, 5, 2, 0}, {PvOp::Mma, 3, 2, 0},
        {PvOp::Load, 6, 2, 0}, {PvOp::Mma, 4, 2, 0}, {PvOp::Mma, 5, 2, 0},
        {PvOp::Load, 7, 2, 0}, {PvOp::Load, 8, 2, 0}, {PvOp::Mma, 6, 2, 0},
        {PvOp::Load, 9, 2, 0}, {PvOp::Mma, 7, 2, 0}, {PvOp::Mma, 8, 2, 0},
        {PvOp::Load, 10, 2, 0}, {PvOp::Load, 11, 2, 0}, {PvOp::Mma, 9, 2, 0},
        {PvOp::Load, 12, 2, 0}, {PvOp::Mma, 10, 2, 0}, {PvOp::Mma, 11, 2, 0},
        {PvOp::Load, 13, 2, 0}, {PvOp::Load, 14, 2, 0}, {PvOp::Mma, 12, 2, 0},
        {PvOp::Load, 15, 2, 0}, {PvOp::Mma, 13, 2, 0}, {PvOp::Mma, 14, 2, 0},
        {PvOp::Load, 0, 3, 0}, {PvOp::Load, 1, 3, 0}, {PvOp::Mma, 15, 2, 0},
        {PvOp::Load, 2, 3, 0}, {PvOp::Pack, 12, 0, 12}, {PvOp::Load, 3, 3, 0},
        {PvOp::Pack, 13, 1, 12}, {PvOp::Pack, 14, 0, 14}, {PvOp::Pack, 15, 1, 14},
        {PvOp::Mma, 0, 3, 0}, {PvOp::Mma, 1, 3, 0}, {PvOp::Mma, 2, 3, 0},
        {PvOp::Load, 4, 3, 0}, {PvOp::Mma, 3, 3, 0}, {PvOp::Load, 5, 3, 0},
        {PvOp::Load, 6, 3, 0}, {PvOp::Load, 7, 3, 0}, {PvOp::Mma, 4, 3, 0},
        {PvOp::Mma, 5, 3, 0}, {PvOp::Mma, 6, 3, 0}, {PvOp::Load, 8, 3, 0},
        {PvOp::Mma, 7, 3, 0}, {PvOp::Load, 9, 3, 0}, {PvOp::Load, 10, 3, 0},
        {PvOp::Load, 11, 3, 0}, {PvOp::Load, 12, 3, 0}, {PvOp::Mma, 8, 3, 0},
        {PvOp::Mma, 9, 3, 0}, {PvOp::Mma, 10, 3, 0}, {PvOp::Load, 13, 3, 0},
        {PvOp::Mma, 11, 3, 0}, {PvOp::Load, 14, 3, 0}, {PvOp::Mma, 12, 3, 0},
        {PvOp::Load, 15, 3, 0}, {PvOp::Sum, 0, 15, 1}, {PvOp::Sum, 1, 15, 1},
        {PvOp::Mma, 13, 3, 0}, {PvOp::Mma, 14, 3, 0}, {PvOp::Mma, 15, 3, 0},
    };
};

// Verify the PV MMA order required to safely reuse slots in the V register window.
template <bool Check_inf>
constexpr bool pv_mmas_are_linear() {
    int ordinal = 0;
    for (auto const& event : PvSchedule<Check_inf>::events) {
        if (event.op == PvOp::Mma && event.b * 16 + event.a != ordinal++) {
            return false;
        }
    }
    return ordinal == 64;
}
static_assert(pv_mmas_are_linear<true>() && pv_mmas_are_linear<false>(),
              "D256 V ring requires PV MMA ordinals 0..63 in order");

// Preserve the tuned D256/V256 steady-state softmax and PV order with the shared V prefetch loop.
template <bool Check_inf, bool DenseSchedule, typename TensorS, typename SoftmaxT, typename TensorP,
          typename PrefillV, typename MmaStep>
CUTLASS_DEVICE void run_pv_schedule(
        TensorS &acc_s, SoftmaxT &softmax, TensorP &P,
        PrefillV const& prefill_v, MmaStep const& mma_step) {
    auto rc = make_tensor(acc_s.data(), flash::convert_layout_acc_rowcol(acc_s.layout()));
    static_assert(decltype(size(acc_s))::value == 32);
    static_assert(decltype(size<0>(rc))::value == 2 && decltype(size<1>(rc))::value == 16);
    static_assert(decltype(size<1>(P))::value == 1 && decltype(size<2>(P))::value == 4);
    auto packed_p = recast<cutlass::Array<cutlass::bfloat16_t, 2>>(P);
    static_assert(decltype(size(packed_p))::value == 16);
    cutlass::NumericArrayConverter<cutlass::bfloat16_t, float, 2> convert_pair;
    float const max_scaled[2] = {
        Check_inf && softmax.row_max(0) == -INFINITY ? 0.f : softmax.row_max(0) * softmax.softmax_scale_log2,
        Check_inf && softmax.row_max(1) == -INFINITY ? 0.f : softmax.row_max(1) * softmax.softmax_scale_log2};
    float sum0 = softmax.row_sum(0), sum1 = softmax.row_sum(1);
    constexpr int Count = sizeof(PvSchedule<Check_inf && !DenseSchedule>::events) / sizeof(PvEvent);
    static_assert(Count == 240, "D256/V256 PV schedule must be complete");
    #pragma hggc mmatiestrictly
    {
        for_each(make_int_sequence<Count>{}, [&](auto index) {
            constexpr PvEvent e = PvSchedule<Check_inf && !DenseSchedule>::events[decltype(index)::value];
            if constexpr (e.op == PvOp::Scale) {
                rc(Int<e.a>{}, Int<e.b>{}) = fmaf(rc(Int<e.a>{}, Int<e.b>{}),
                    softmax.softmax_scale_log2, -max_scaled[e.a]);
            } else if constexpr (e.op == PvOp::Exp) {
                rc(Int<e.a>{}, Int<e.b>{}) = exp2f(rc(Int<e.a>{}, Int<e.b>{}));
            } else if constexpr (e.op == PvOp::Sum) {
                float &sum = e.a == 0 ? sum0 : sum1;
                if constexpr (e.c == 0) {
                    asm volatile("ppu.add.f32 %0, %1, %2;\n" : "=f"(sum)
                        : "f"(sum), "f"(rc(Int<e.a>{}, Int<e.b>{})));
                } else {
                    asm volatile("ppu.add.f32 %0, %1, %2;\n" : "=f"(sum)
                        : "f"(rc(Int<e.a>{}, Int<e.b>{})), "f"(sum));
                }
            } else if constexpr (e.op == PvOp::Pack) {
                cutlass::Array<float, 2> pair;
                pair[0] = rc(Int<e.b>{}, Int<e.c>{});
                pair[1] = rc(Int<e.b>{}, Int<e.c + 1>{});
                packed_p.data()[e.a] = convert_pair(pair);
            } else if constexpr (e.op == PvOp::Load) {
                // The first original load marks V-read readiness. Preload the
                // window there; later refills follow each MMA.
                if constexpr (e.a == 0 && e.b == 0) { prefill_v(); }
            } else if constexpr (e.op == PvOp::Mma) {
                if constexpr (e.a == 0 && (e.b == 0 || e.b == 2)) {
                    // Keep both running sums as explicit machine inputs
                    // before this PV slice, preserving their reduction order.
                    auto p_bits = cute::recast<uint32_t>(P);
                    static_assert(decltype(size<0>(p_bits))::value == 4);
                    // PPU LUT 0xf0 selects P bit for bit; both sum inputs
                    // retain the dependency without changing P.
                    asm volatile("ppu.lop3.b32 %0, %1, %2, %3, %4;\n"
                        : "=r"(p_bits(_0{}, _0{}, Int<e.b>{}))
                        : "r"(p_bits(_0{}, _0{}, Int<e.b>{})),
                          "r"(__float_as_uint(sum0)), "r"(__float_as_uint(sum1)), "n"(0xf0));
                }
                mma_step(Int<e.b * 16 + e.a>{});
            }
            __ppu_sched_bound();
        });
    }
    softmax.row_sum(0) = sum0;
    softmax.row_sum(1) = sum1;
}

} // namespace decoupled_d256_detail

// Stream V fragments as PV consumes them to limit register pressure.
// VSourceN is the AIU page height for paged V and the tile height otherwise.
// A zero window uses one K16 slice at a time. A positive window reuses V atoms.
template <int BlockN, int VSourceN, int BlockKSmem, int HeadDimV, int VWindow,
          bool Scheduled, bool Check_inf, bool TrimVTail = false, bool DenseSchedule = false, typename TensorS, typename SoftmaxT,
          typename TensorP, typename TensorV, typename TensorCsV, typename TensorO,
          typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80_decoupled(
        TensorS &acc_s, SoftmaxT &softmax, TensorP &P, TensorV &V,
        TensorCsV const &CsV, TensorO &acc, TiledMma tiled_mma,
        TiledCopy smem_tiled_copy, ThrCopy smem_thr_copy, int valid_k = BlockN) {
    constexpr int NN = decltype(size<1>(V))::value;
    constexpr int NK = decltype(size<2>(P))::value;
    constexpr bool CrossPage = VSourceN != BlockN;
    constexpr int KAtomsPerPage = VSourceN / 16;
    constexpr int NAtomsPerCube = BlockKSmem / 16;
    static_assert(BlockN % VSourceN == 0 && VSourceN % 16 == 0 && NK == BlockN / 16);
    static_assert(BlockKSmem % 16 == 0 && HeadDimV % BlockKSmem == 0 && NN == HeadDimV / 16);
    static_assert(!Scheduled || ((!CrossPage || VSourceN == 16) && NN == 16 && NK == 4));
    static_assert(!TrimVTail || !Scheduled);
    CUTE_STATIC_ASSERT_V(size<1>(P) == size<1>(acc));
    CUTE_STATIC_ASSERT_V(size<1>(V) == size<2>(acc));
    CUTE_STATIC_ASSERT_V(size<2>(P) == size<2>(V));

    auto v_source = [&](auto nn, auto kk, auto page, auto cube) {
        if constexpr (CrossPage) {
            constexpr int PageStride = VSourceN * BlockKSmem;
            constexpr int CubeStride = BlockN * BlockKSmem;
            auto view = make_tensor(CsV.data() + page * PageStride + cube * CubeStride, CsV.layout());
            return view(_, nn, kk);
        } else {
            return CsV(_, nn, kk);
        }
    };

    if constexpr (VWindow == 0) {
        auto v_copy = smem_thr_copy.retile_D(V);
        #pragma hggc mmatiestrictly
        {
            #pragma unroll
            for (int page = 0; page < BlockN / VSourceN; ++page) {
                #pragma unroll
                for (int k = 0; k < KAtomsPerPage; ++k) {
                    int const kk = page * KAtomsPerPage + k;
                    if constexpr (TrimVTail) {
                        if (kk * 16 >= valid_k) { break; }
                    }
                    if constexpr (CrossPage) {
                        #pragma unroll
                        for (int nn = 0; nn < NN; ++nn) {
                            cute::copy(smem_tiled_copy,
                                v_source(nn % NAtomsPerCube, k, page, nn / NAtomsPerCube),
                                v_copy(_, nn, kk));
                        }
                    } else {
                        CUTE_STATIC_ASSERT_V(size<1>(CsV) == size<1>(v_copy));
                        cute::copy(smem_tiled_copy, v_source(_, k, page, 0), v_copy(_, _, kk));
                    }
                    cute::gemm(tiled_mma, P(_, _, kk), V(_, _, kk), acc);
                }
            }
        }
    } else {
        static_assert(VWindow > 0 && VWindow <= NN * NK);
        // A nonempty first tile always provides the first K16 slice.
        static_assert(!TrimVTail || VWindow <= NN);
        CUTE_STATIC_ASSERT_V(size<1>(P) == _1{});
        using ElementV = typename TensorV::value_type;
        Tensor v_storage = make_tensor<ElementV>(make_shape(shape<0>(V), Int<VWindow>{}, _1{}));
        auto v_copy = smem_thr_copy.retile_D(v_storage);
        auto v_copy_reference = smem_thr_copy.retile_D(V);
        CUTE_STATIC_ASSERT_V(size(v_storage) == Int<8 * VWindow>{});
        CUTE_STATIC_ASSERT_V(size<1>(v_copy) == Int<VWindow>{});
        CUTE_STATIC_ASSERT_V(size<2>(v_copy) == _1{});
        CUTE_STATIC_ASSERT_V(v_copy(_, _0{}, _0{}).layout() == v_copy_reference(_, _0{}, _0{}).layout());
        auto load_v = [&](auto ordinal) {
            constexpr int ord = decltype(ordinal)::value;
            constexpr int kk = ord / NN;
            constexpr int nn = ord % NN;
            auto src = [&] {
                if constexpr (CrossPage) {
                    return v_source(Int<nn % NAtomsPerCube>{}, Int<kk % KAtomsPerPage>{},
                                    Int<kk / KAtomsPerPage>{}, Int<nn / NAtomsPerCube>{});
                } else {
                    return v_source(Int<nn>{}, Int<kk>{}, _0{}, _0{});
                }
            }();
            cute::copy(smem_tiled_copy, src, v_copy(_, Int<ord % VWindow>{}, _0{}));
        };
        auto prefill_v = [&] { for_each(make_int_sequence<VWindow>{}, load_v); };
        #pragma hggc mmatiestrictly
        {
            auto mma_step = [&](auto ordinal) {
                constexpr int ord = decltype(ordinal)::value;
                cute::gemm(tiled_mma, P(_, _0{}, Int<ord / NN>{}),
                    v_storage(_, Int<ord % VWindow>{}, _0{}), acc(_, _0{}, Int<ord % NN>{}));
                constexpr int next = ord + VWindow;
                if constexpr (next < NN * NK) {
                    if constexpr (TrimVTail && next / NN != ord / NN) {
                        if (next / NN * 16 < valid_k) { load_v(Int<next>{}); }
                    } else {
                        load_v(Int<next>{});
                    }
                }
            };
            if constexpr (Scheduled) {
                decoupled_d256_detail::run_pv_schedule<Check_inf, DenseSchedule>(acc_s, softmax, P, prefill_v, mma_step);
            } else {
                prefill_v();
                if constexpr (TrimVTail) {
                    for_each(make_int_sequence<NK>{}, [&](auto k) {
                        constexpr int kk = decltype(k)::value;
                        if (kk * 16 < valid_k) {
                            for_each(make_int_sequence<NN>{}, [&](auto n) {
                                mma_step(Int<kk * NN + decltype(n)::value>{});
                            });
                        }
                    });
                } else {
                    for_each(make_int_sequence<NN * NK>{}, mma_step);
                }
            }
        }
    }
}

#endif

#ifdef USE_PPU
template<int kBlockN, int kBlockNPagedPerAiuLoad, int kHeadDim, int kBlockKSmem,
         typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3,
         typename TiledMma, typename TiledCopy, typename ThrCopy>
CUTLASS_DEVICE void gemm_rs_sm80_kv_paged_aiu(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB, Tensor3 const& tCsB,
                                       TiledMma tiled_mma, TiledCopy smem_tiled_copy_B,
                                       ThrCopy smem_thr_copy_B) {
    Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
    constexpr int OFFSET_MMA_N = kBlockNPagedPerAiuLoad * kBlockKSmem;
    constexpr int OFFSET_TILE = kBlockN * kBlockKSmem;
    int MMA_K_PER_TILE = size<1>(tCrB) / (kHeadDim / kBlockKSmem);
    Tensor tCsB_rTile = make_tensor(tCsB.data(), tCsB.layout());
    Tensor tCsB_sTile = make_tensor(tCsB.data(), tCsB.layout());
    #pragma hggc mmatiestrictly
    {
    #pragma unroll
    for (int i = 0; i < size<2>(tCrA) / (kBlockNPagedPerAiuLoad / 16); ++i) {
        tCsB_rTile.data() = tCsB_sTile.data();
        for (int k = 0; k < size<1>(tCrB); k++) {
            #pragma unroll
            for (int j = 0; j < kBlockNPagedPerAiuLoad / 16; ++j) {
                cute::copy(smem_tiled_copy_B, tCsB_rTile(_, k % MMA_K_PER_TILE, j), tCrB_copy_view(_, k, i * (kBlockNPagedPerAiuLoad / 16) + j));
            }
            if ((k + 1) % MMA_K_PER_TILE == 0) {
                tCsB_rTile.data() = tCsB_rTile.data() + OFFSET_TILE;
            }
        }
        tCsB_sTile.data() = tCsB_sTile.data() + OFFSET_MMA_N;
        #pragma unroll
        for (int j = 0; j < kBlockNPagedPerAiuLoad / 16; ++j) {
            cute::gemm(tiled_mma, tCrA(_, _, i * (kBlockNPagedPerAiuLoad / 16) + j), tCrB(_, _, i * (kBlockNPagedPerAiuLoad / 16) + j), acc);
        }
    }
    }
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////
// FP8 PV: register-direct V load, zero-shfl pi_k/pi_n permutation scheme.
//
// Device-measured hardware truths (PPU1.5, hopper/test_tsm_trans_semantics.cu):
//   * TSM `ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16.trans` request
//     (coord_h=kv0, coord_w=w0 in b16 units, cube ic) on the cube-blocked raw
//     sV tile ([NCUBE][kBlockN][kBlockKGmem] e4m3, as written by the AIU g2s
//     load) delivers to lane (q=lane%4, p=lane/4):
//       r0 = {V[kv0+2q][2t], V[kv0+2q][2t+1], V[kv0+2q+1][2t], V[kv0+2q+1][2t+1]}
//       with t = ic*(CUBE_W) + w0 + p; r1: kv+8; r2: t+8; r3: kv+8 and t+8.
//   * One x4 request covers a 16-row x 16-b16-col (32B) window that must lie
//     fully inside its cube (coord_h+16<=CUBE_H, coord_w+16<=CUBE_W), so
//     requests are issued per n-tile PAIR (j0=32*np): r0/r1 serve the even
//     n-tile, r2/r3 the odd one. The TSM bulk address must be warp-uniform.
//   * MMA m16n16k32 e4m3 fragment layouts (measured):
//       A(lane u32 j, byte kq) = (m=p+8*(j&1), k=4q+kq+16*(j>>1))
//       B(lane u32 w, byte kq) = (k=4q+kq+16*(w&1), n=p+8*(w>>1))
//       C(lane d[v0+2v1+4v2])  = (m=p+8*v1, n=2q+v0+8*v2)
//
// pi_k/pi_n framework: the reduction axis (k) may be permuted freely as long
// as A and B carry the same real k at every (lane,reg,byte) slot; the n axis
// may be permuted if the accumulator is un-permuted once at the end.
//   pi_k: slot k=4q+kq (+16 for j>>1 / w&1) carries real k = 2q+(kq&1)+8*(kq>>1)
//         (+16 for the high half). A (permute_Cregs_fp8 + the plain
//         convert_layout_acc_Aregs view, see mainloop_fwd_sm80.hpp) and B
//         (below) agree on this slot-for-slot, so the MMA sum is exact.
//   pi_n: slot n=p carries real n=2*(t0+p), slot n=p+8 carries real
//         n=2*(t0+p)+1 (t0 = n16-tile base in b16 units). The accumulator then
//         holds columns {4q,4q+2,4q+1,4q+3} at d{d0,d1,d4,d5};
//         permute_output_fp8 (d1<->d4, d3<->d6) sorts them into
//         n = 4q+v0+2*v2, which the epilogue consumes through the permuted
//         CLayout atom PPU0015_16x16x32_F32E4M3E4M3F32_TN_EpiPerm.
//
// Assembly (per n-tile pair, kv0=32*mk, j0=32*np), lane (q,p), h in {0,1}
// selecting n-tile mn=2*np+h, requests A(kv0)/B(kv0+16):
//   w0 = byte_perm(rA[2h], rA[2h+1], 0x6420)  // real k {2q,2q+1,2q+8,2q+9}, real n=2t
//   w1 = byte_perm(rB[2h], rB[2h+1], 0x6420)  // same, k+16
//   w2 = byte_perm(rA[2h], rA[2h+1], 0x7531)  // real n=2t+1
//   w3 = byte_perm(rB[2h], rB[2h+1], 0x7531)  // same, k+16
// Cost per n-tile: 1 TSM_LD_SWZL + 4 byte_perm, zero shfl/sel
// (per n-tile pair: 2 TSM_LD_SWZL + 8 byte_perm).
//
// Issue granularity: the MMAs are emitted PER N-TILE (atom-granular) right
// after that tile's B fragment is assembled, not in one batch over the full
// N width. Live B registers drop from MMA_N*4 u32 (64 for hdim256) to ~8 u32
// (one TSM pair rA/rB + one assembled fragment), and the compiler is free to
// software-pipeline the next pair's TSM loads against the in-flight MMAs.
// The mk loop stays outermost so every (m,n) accumulator sees ascending k.
//
// UseTsmLd selects the smem read instruction:
//   true  (non-paged / paged-AIU): TSM ldmatrix.swzl b16.trans on the
//          cube-blocked raw tile written by the AIU g2s load.
//   false (paged non-AIU): plain ldmatrix.x4.trans (PPU_U16x8_LDSM_T) with
//          per-lane row addresses evaluated through SmemLayoutVRaw (the raw
//          XOR-swizzle row layout; its swizzle permutes whole 16B chunks
//          only, so j0 %% 16 == 0 addresses are 16B-aligned chunk starts).
//          Per (mk, np), lane l issues two x4 loads at &sV(32mk+l, j0) and
//          &sV(32mk+l, j0+16) and remaps the halves to the TSM pair:
//            rA = {ldA0, ldA1, ldB0, ldB1}, rB = {ldA2, ldA3, ldB2, ldB3}.
//          Device-verified byte-for-byte identical to the TSM pair
//          (hopper/test_tsm_trans_semantics.cu phase 5, all four tiles).
//          The byte_perm assembly + per-atom MMA emission below is shared.
template<bool ZeroC, class A>
CUTLASS_DEVICE void pv_rowsum_mma(A const &a, float (&c)[4], uint32_t one8, float zero) {
    auto aa = cute::recast<uint32_t>(a);
    static_assert(decltype(cute::size(aa))::value == 4);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    if constexpr (ZeroC) {
        asm volatile(
            "ppu.tc02.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%8}, {%9,%9,%9,%9};\n"
            : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
            : "r"(aa(0)), "r"(aa(1)), "r"(aa(2)), "r"(aa(3)), "r"(one8), "f"(zero));
    } else {
        asm volatile(
            "ppu.tc02.mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%8}, {%0,%1,%2,%3};\n"
            : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
            : "r"(aa(0)), "r"(aa(1)), "r"(aa(2)), "r"(aa(3)), "r"(one8));
    }
#else
    assert(false && "PV row-sum column requires PPU0015");
#endif
}

#ifdef USE_PPU
template<int kBlockN, int kHeadDimV, int kBlockKGmem,
         bool UseTsmLd, bool WithRowSum, typename SmemLayoutVRaw,
         bool QsaFp32Promo = false, bool SixHead = false, bool IsFirst = false,
         typename Tensor0, typename Tensor1, typename Tensor2, typename TiledMma>
CUTLASS_DEVICE void gemm_rs_sm80_pv_fp8_vdirect(Tensor0 &acc, Tensor1 &tCrA, Tensor2 &tCrB,
                                                void *smem_v, int stage, TiledMma tiled_mma,
                                                float (*lacc)[4]) {
    static_assert(kBlockN % 32 == 0 && kHeadDimV % 32 == 0 && kHeadDimV % kBlockKGmem == 0);
    static_assert(decltype(size<2>(tCrA))::value == kBlockN / 32, "tCrA MMA_K mismatch");
    constexpr int MMA_K = kBlockN / 32;
    constexpr int MMA_N = kHeadDimV / 16;
    constexpr int MMA_NP = kHeadDimV / 32;  // n-tiles processed in pairs
    // Raw b8 view of sV for the LDSM_T path (type-identical to SmemLayoutV in
    // the paged non-AIU FP8 instantiation this path is compiled for).
    Tensor sVraw = make_tensor(make_smem_ptr(reinterpret_cast<uint8_t const*>(smem_v)), SmemLayoutVRaw{});
    const int lane = threadIdx.x % 32;
    if constexpr (QsaFp32Promo) {
#ifdef FLASHATTENTION_QSA_FP8
        static_assert(!UseTsmLd, "QSA FP8 uses LDSM_T on swizzled raw sV");
        Tensor tCrA32 = cute::recast<uint32_t>(tCrA);
        if constexpr (MMA_K == 2) {
            #pragma unroll
            for (int mn = 0; mn < MMA_N; ++mn) {
                const int j = 16 * mn;
                #pragma unroll
                for (int m = 0; m < size<1>(acc); ++m) {
                    auto cp = acc(_, m, mn);
                    uint32_t ld[4];
                    cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(lane, j, stage)),
                                                 ld[0], ld[1], ld[2], ld[3]);
                    if constexpr (IsFirst) {
                        qsa_fp8_mma_zero_c_u32(tCrA32(0, m, 0), tCrA32(1, m, 0), tCrA32(2, m, 0), tCrA32(3, m, 0),
                            __byte_perm(ld[0], ld[1], 0x6420u), __byte_perm(ld[2], ld[3], 0x6420u),
                            __byte_perm(ld[0], ld[1], 0x7531u), __byte_perm(ld[2], ld[3], 0x7531u),
                            cp);
                        cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(32 + lane, j, stage)),
                                                     ld[0], ld[1], ld[2], ld[3]);
                        qsa_fp8_mma_accum_c_u32(tCrA32(0, m, 1), tCrA32(1, m, 1), tCrA32(2, m, 1), tCrA32(3, m, 1),
                            __byte_perm(ld[0], ld[1], 0x6420u), __byte_perm(ld[2], ld[3], 0x6420u),
                            __byte_perm(ld[0], ld[1], 0x7531u), __byte_perm(ld[2], ld[3], 0x7531u),
                            cp);
                        if constexpr (SixHead) {
                            cp(2) = 0.f; cp(3) = 0.f; cp(6) = 0.f; cp(7) = 0.f;
                        }
                    } else {
                        float tile_acc[8];
                        qsa_fp8_mma_zero_u32(tCrA32(0, m, 0), tCrA32(1, m, 0), tCrA32(2, m, 0), tCrA32(3, m, 0),
                            __byte_perm(ld[0], ld[1], 0x6420u), __byte_perm(ld[2], ld[3], 0x6420u),
                            __byte_perm(ld[0], ld[1], 0x7531u), __byte_perm(ld[2], ld[3], 0x7531u),
                            tile_acc);
                        cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(32 + lane, j, stage)),
                                                     ld[0], ld[1], ld[2], ld[3]);
                        if constexpr (SixHead) {
                            qsa_fp8_mma_accum_fp32_add_sixhead_u32(
                                tCrA32(0, m, 1), tCrA32(1, m, 1), tCrA32(2, m, 1), tCrA32(3, m, 1),
                                __byte_perm(ld[0], ld[1], 0x6420u), __byte_perm(ld[2], ld[3], 0x6420u),
                                __byte_perm(ld[0], ld[1], 0x7531u), __byte_perm(ld[2], ld[3], 0x7531u),
                                tile_acc, cp);
                        } else {
                            qsa_fp8_mma_accum_fp32_add_u32(
                                tCrA32(0, m, 1), tCrA32(1, m, 1), tCrA32(2, m, 1), tCrA32(3, m, 1),
                                __byte_perm(ld[0], ld[1], 0x6420u), __byte_perm(ld[2], ld[3], 0x6420u),
                                __byte_perm(ld[0], ld[1], 0x7531u), __byte_perm(ld[2], ld[3], 0x7531u),
                                tile_acc, cp);
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int mk = 0; mk < MMA_K; ++mk) {
                #pragma unroll
                for (int mn = 0; mn < MMA_N; ++mn) {
                    const int j = 16 * mn;
                    const int kv0 = 32 * mk;
                    uint32_t ld[4];
                    cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(kv0 + lane, j, stage)),
                                                 ld[0], ld[1], ld[2], ld[3]);
                    uint32_t const b0 = __byte_perm(ld[0], ld[1], 0x6420u);
                    uint32_t const b1 = __byte_perm(ld[2], ld[3], 0x6420u);
                    uint32_t const b2 = __byte_perm(ld[0], ld[1], 0x7531u);
                    uint32_t const b3 = __byte_perm(ld[2], ld[3], 0x7531u);
                    #pragma unroll
                    for (int m = 0; m < size<1>(acc); ++m) {
                        auto cp = acc(_, m, mn);
                        if constexpr (IsFirst && MMA_K == 1) {
                            qsa_fp8_mma_zero_c_u32(tCrA32(0, m, mk), tCrA32(1, m, mk), tCrA32(2, m, mk), tCrA32(3, m, mk),
                                                   b0, b1, b2, b3, cp);
                            if constexpr (SixHead) {
                                cp(2) = 0.f; cp(3) = 0.f; cp(6) = 0.f; cp(7) = 0.f;
                            }
                        } else {
                            float tile_acc[8];
                            qsa_fp8_mma_zero_u32(tCrA32(0, m, mk), tCrA32(1, m, mk), tCrA32(2, m, mk), tCrA32(3, m, mk),
                                                 b0, b1, b2, b3, tile_acc);
                            if constexpr (SixHead) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
                                asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(cp(0)) : "f"(tile_acc[0]));
                                asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(cp(1)) : "f"(tile_acc[1]));
                                asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(cp(4)) : "f"(tile_acc[4]));
                                asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(cp(5)) : "f"(tile_acc[5]));
#else
                                cp(0) += tile_acc[0]; cp(1) += tile_acc[1];
                                cp(4) += tile_acc[4]; cp(5) += tile_acc[5];
#endif
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
                                    asm volatile("ppu.add.f32 %0, %0, %1;\n" : "+f"(cp(i)) : "f"(tile_acc[i]));
#else
                                    cp(i) += tile_acc[i];
#endif
                                }
                            }
                        }
                    }
                    if ((mn & 3) == 3) { __ppu_sched_bound(); }
                }
            }
        }
#endif
    } else {
    static_assert(decltype(size<1>(tCrB))::value == kHeadDimV / 16, "tCrB MMA_N mismatch");
    static_assert(decltype(size<2>(tCrB))::value == kBlockN / 32, "tCrB MMA_K mismatch");
    // b16 element view of the raw sV cube: CUBE_W in b16 units = kBlockKGmem/2.
    using TsmOp = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, kBlockN, kBlockKGmem / 2,
                                            true /*Swap*/, true /*Trans*/, kHeadDimV / kBlockKGmem>;
    Tensor tCrB32 = cute::recast<uint32_t>(tCrB);
    CUTE_STATIC_ASSERT_V(size<0>(tCrB32) == Int<4>{});
    if constexpr (WithRowSum) {
        constexpr int MMA_M = decltype(size<1>(acc))::value;
        const uint32_t one8 = 0x38383838u;  // e4m3 1.0 in all four bytes
        const float zero = 0.f;
        #pragma unroll
        for (int m = 0; m < MMA_M; ++m) {
            flash::pv_rowsum_mma</*ZeroC=*/true>(tCrA(_, m, _0{}), lacc[m], one8, zero);
        }
        #pragma unroll
        for (int mk = 1; mk < MMA_K; ++mk) {
            #pragma unroll
            for (int m = 0; m < MMA_M; ++m) {
                flash::pv_rowsum_mma</*ZeroC=*/false>(tCrA(_, m, mk), lacc[m], one8, zero);
            }
        }
    }
    #pragma hggc mmatiestrictly
    {
    #pragma unroll
    for (int mk = 0; mk < MMA_K; ++mk) {
        #pragma unroll
        for (int np = 0; np < MMA_NP; ++np) {
            const int j0 = 32 * np;
            uint32_t rA[4], rB[4];
            if constexpr (UseTsmLd) {
                const int cube = j0 / kBlockKGmem;
                const int wcoord = (j0 % kBlockKGmem) / 2;  // b16 units
                TsmOp::copy(rA, smem_v, /*coord_h=*/32 * mk,      /*coord_w=*/wcoord, cube, stage);
                TsmOp::copy(rB, smem_v, /*coord_h=*/32 * mk + 16, /*coord_w=*/wcoord, cube, stage);
            } else {
                const int kv0 = 32 * mk;
                uint32_t ldA[4], ldB[4];
                const uint8_t* addrA = &sVraw(kv0 + lane, j0,      stage);
                const uint8_t* addrB = &sVraw(kv0 + lane, j0 + 16, stage);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(addrA),
                                             ldA[0], ldA[1], ldA[2], ldA[3]);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(addrB),
                                             ldB[0], ldB[1], ldB[2], ldB[3]);
                // Remap the two 32-row x 16B LDSM results to the TSM pair:
                // rA serves rows kv0..kv0+15, rB rows kv0+16..kv0+31, both
                // covering byte cols j0..j0+31 (r2/r3 = the j0+16 halves).
                rA[0] = ldA[0]; rA[1] = ldA[1]; rA[2] = ldB[0]; rA[3] = ldB[1];
                rB[0] = ldA[2]; rB[1] = ldA[3]; rB[2] = ldB[2]; rB[3] = ldB[3];
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int mn = 2 * np + h;
                // Zero-shfl pi_k/pi_n B-fragment assembly (see header comment).
                tCrB32(0, mn, mk) = __byte_perm(rA[2 * h + 0], rA[2 * h + 1], 0x6420u);
                tCrB32(1, mn, mk) = __byte_perm(rB[2 * h + 0], rB[2 * h + 1], 0x6420u);
                tCrB32(2, mn, mk) = __byte_perm(rA[2 * h + 0], rA[2 * h + 1], 0x7531u);
                tCrB32(3, mn, mk) = __byte_perm(rB[2 * h + 0], rB[2 * h + 1], 0x7531u);
                // Emit the 16x16x32 atom MMA(s) for this n-tile immediately:
                // rank-1 fragment slices hit cute::gemm dispatch [1] (V)x(V)->(V)
                // which forwards straight to MMA_Atom::call. The (mn, mk) B slot
                // is dead right after the call, so the compiler can recycle its
                // registers instead of keeping the whole N width live.
                #pragma unroll
                for (int m = 0; m < size<1>(acc); ++m) {
                    cute::gemm(tiled_mma, tCrA(_, m, mk), tCrB(_, mn, mk), acc(_, m, mn));
                }
            }
        }
    }
    }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////
//
// FA3 FP8 PV N-split helpers: warp-split the PV GEMM along the N
// (kHeadDimV) axis instead of the M axis. Each warp owns
// COLS_PER_WARP = kHeadDimV / kNWarps output columns, so it only transposes
// its own V slice (no kNWarps-fold redundant TSM/byte_perm work). The cost is
// that the A operand (P, all kBlockM rows) must be all-gathered: QK/softmax
// stay M-split, so every warp first scatters its own 16 rows of P (fp8, after
// permute_Cregs_fp8 + convert_type_out) plus its 16 per-row softmax scales
// into a staging buffer carved out of the just-consumed K smem stage (the
// stage is dead between the QK read and the load_K_next refill).
//
// P smem layout (scheme B: per-thread per-mma-atom linear storage), 4096 B
// total (= kBlockM*kBlockN fp8). The staged bytes are the same pi_k
// pre-arranged A-fragments as the old row-major scheme: permute_Cregs_fp8
// already mapped slot k = 4q+kq (+16 for the high half) to real
// k = 2q+(kq&1)+8*(kq>>1) (+16) — the same pi_k the V-direct B assembly
// (byte_perm selectors 0x6420/0x7531) produces — so A read back from this
// buffer and B assembled from V agree slot-for-slot and the MMA reduction is
// exact. The key observation is that with the QK M-split, writer warp w owns
// exactly the rows of M-tile m=w, and its lane l's A-fragment u32s are
// exactly what ANY reader warp's lane l needs for atom m=w. The buffer is
// therefore organized as MMA_M*MMA_K atom blocks of 32 lanes x 16 B, and
// both sides move one 16 B vector per (mk) / (m, mk):
//   P_smem[(m*MMA_K + mk)*512 + lane*16 + j*4] = A-fragment u32 j (j=0..3)
//   write: st.shared.v4 at (warp_idx*MMA_K + mk)*512 + lane*16
//   read:  ld.shared.v4 at (m*MMA_K + mk)*512 + lane*16
// Every access is naturally 16 B aligned (512 B per atom block, 16 B per
// lane), replacing the old scheme's 4 scalar ld.shared.b32 per (m, mk).
//
// Scale broadcast: scale[row] (kBlockM floats, placed right after P in the
// staging buffer) is written by the M-split owner warp of each row and read
// back by every warp for the N-split rescale (rescale_o_nsplit).

// Scatter this warp's own 16 rows of P into the per-thread per-atom linear
// staging buffer (see the header comment). tOrP is the fp8 A-fragment view
// (((4,2,2), MMA_M=1, MMA_K), compact) produced by permute_Cregs_fp8 +
// convert_layout_acc_Aregs + convert_type_out; its u32 register j + 4*mk is
// exactly the hardware A-fragment u32 j of k-tile mk (bytes kq=0..3). This
// warp's rows are exactly M-tile m=warp_idx, so the 4 u32 of each k-tile are
// stored as one 16 B vector at (warp_idx*MMA_K + mk)*512 + lane*16.
template<int kBlockM, int kBlockN, typename TensorP>
CUTLASS_DEVICE void write_P_to_smem(char* bcast_base, TensorP const& tOrP, int warp_idx) {
    static_assert(kBlockM % 16 == 0 && kBlockN % 32 == 0);
    constexpr int MMA_K = kBlockN / 32;
    Tensor tOrP_u32 = recast<uint32_t>(tOrP);
    // 16 rows x kBlockN cols per warp / 32 lanes = kBlockN/8 u32 per lane.
    static_assert(decltype(size(tOrP_u32))::value == kBlockN / 8, "tOrP per-lane u32 count mismatch");
    static_assert(decltype(size<1>(tOrP_u32))::value == 1, "write_P_to_smem expects M-split QK (16 rows/warp)");
    const int lane = threadIdx.x % 32;
    #pragma unroll
    for (int mk = 0; mk < MMA_K; ++mk) {
        const uint4 val = {tOrP_u32(0 + 4 * mk), tOrP_u32(1 + 4 * mk),
                           tOrP_u32(2 + 4 * mk), tOrP_u32(3 + 4 * mk)};
        *reinterpret_cast<uint4*>(bcast_base + (warp_idx * MMA_K + mk) * 512 + lane * 16) = val;
    }
}

// Write this warp's 16 per-row softmax scales into the broadcast area (see
// header). Each lane holds the scales of rows p and p+8 within its warp's 16
// M-split rows; only q==0 lanes store (redundant stores of the same value
// would be harmless but wasteful). Reader: rescale_o_nsplit.
template<int kBlockM>
CUTLASS_DEVICE void write_scale_to_smem(char* scale_base, float scale0, float scale1,
                                        int warp_idx, int lane) {
    static_assert(kBlockM % 16 == 0);
    const int p = lane / 4;
    const int q = lane % 4;
    if (q == 0) {
        float* ptr = reinterpret_cast<float*>(scale_base);
        ptr[warp_idx * 16 + p]     = scale0;
        ptr[warp_idx * 16 + p + 8] = scale1;
    }
}

// N-split rescale: with the PV GEMM split along N, every warp holds ALL
// kBlockM rows of O (its own COLS_PER_WARP columns), but the per-row softmax
// scales were produced M-split, so they are read back from the smem broadcast
// area (write_scale_to_smem / Softmax::write_scales_to_smem). acc_o is
// ((2,2,2), MMA_M, MMA_N) fp32 with C(lane d[v0+2*v1+4*v2]) =
// (m = p + 8*v1, n = 2q + v0 + 8*v2); after convert_layout_acc_rowcol the row
// mode is (v1, MMA_M), so flat row index mi = v1 + 2*m_atom covers
// row = 16*m_atom + p + 8*v1.
template<bool SkipUnity=false, typename Tensor0>
CUTLASS_DEVICE void rescale_o_nsplit(Tensor0 &acc_o, const float* scale_smem) {
    const int lane = threadIdx.x % 32;
    const int p = lane / 4;
    Tensor acc_rowcol = make_tensor(acc_o.data(), convert_layout_acc_rowcol(acc_o.layout()));
    static_assert(decltype(size<0, 0>(acc_rowcol))::value == 2, "nrow mode must be (v1, MMA_M)");
    constexpr int kNRows = decltype(size<0>(acc_rowcol))::value;
    // Step 1: batch-issue all scale smem reads into registers (independent
    // loads, single TSM wait) instead of load-then-multiply per row, which
    // serialized on s.wait tsmcnt(0) every iteration.
    float scales[kNRows];
    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        const int m_atom = mi / 2;
        const int v1 = mi % 2;
        scales[mi] = scale_smem[16 * m_atom + p + 8 * v1];
    }
    // Step 2: pure register multiplies, no TSM dependency.
    if constexpr (SkipUnity) {
        bool skip = true;
        #pragma unroll
        for (int mi = 0; mi < kNRows; ++mi) { skip &= (scales[mi] == 1.f); }
        if (skip) { return; }
    }
    #pragma unroll
    for (int mi = 0; mi < kNRows; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < size<1>(acc_rowcol); ++ni) {
            acc_rowcol(mi, ni) *= scales[mi];
        }
    }
}

// PV GEMM for the FP8 N-split path: identical V-transpose / byte_perm
// assembly to gemm_rs_sm80_pv_fp8_vdirect (see its header comment for the
// pi_k/pi_n framework and the TSM/LDSM_T details), but
//   * A (P) is gathered from the per-thread per-atom linear smem staging
//     buffer (write_P_to_smem) instead of registers — one ld.shared.v4
//     (16 B) per (m, mk), covering all kBlockM rows, and
//   * B (V) covers only this warp's own COLS_PER_WARP = kHeadDimV/kNWarps
//     columns (j0 = warp_idx*COLS_PER_WARP + 32*np), eliminating the
//     kNWarps-fold redundant V transpose of the M-split path.
// acc is ((2,2,2), MMA_M=kBlockM/16, MMA_N=COLS_PER_WARP/16) fp32. The mk
// loop stays outermost so every (m, n) accumulator sees ascending k, and the
// A loads are batched per mk (MMA_M*4 u32 live) instead of whole-tile to cap
// register pressure (fp8_pv_nsplit_design.md §6).
// Ping-pong double-buffered per-N64 FP32 promotion for Fp8MaskedCausalM64 (0 B stack, 0 v.lop3).
template<int kBlockM, int kBlockN, int kHeadDimV, int kBlockKGmem, int kNWarps,
         bool UseTsmLd, typename SmemLayoutVRaw,
         typename Tensor0, typename TiledMma, typename RefillV = cute::tuple<>>
CUTLASS_DEVICE void gemm_rs_sm80_pv_fp8_nsplit_fp32(Tensor0 &acc, const void *smem_p, void *smem_v,
                                                    int stage, int warp_idx, TiledMma tiled_mma,
                                                    RefillV const& refill_v = {}) {
    static_assert(kBlockM % 16 == 0 && kBlockN % 32 == 0 && kHeadDimV % 32 == 0 && kHeadDimV % kBlockKGmem == 0);
    static_assert(kHeadDimV % kNWarps == 0);
    constexpr int COLS_PER_WARP = kHeadDimV / kNWarps;
    static_assert(COLS_PER_WARP % 32 == 0, "B is processed in n-tile pairs");
    constexpr int MMA_M = kBlockM / 16;
    constexpr int MMA_N = COLS_PER_WARP / 16;
    constexpr int MMA_K = kBlockN / 32;
    constexpr int MMA_NP = COLS_PER_WARP / 32;
    static_assert(MMA_K == 2, "Per-N64 FP32 promotion requires kBlockN == 64");
    static_assert(decltype(size<0>(acc))::value == 8, "acc atom C fragment size mismatch");
    static_assert(decltype(size<1>(acc))::value == MMA_M, "acc MMA_M mismatch");
    static_assert(decltype(size<2>(acc))::value == MMA_N, "acc MMA_N mismatch");
    using TsmOp = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, kBlockN, kBlockKGmem / 2,
                                            true /*Swap*/, true /*Trans*/, kHeadDimV / kBlockKGmem>;
    const int lane = threadIdx.x % 32;
    const uint8_t* p_base = reinterpret_cast<const uint8_t*>(smem_p);
    auto load_v_np = [&](int np, void* v_ptr, uint32_t rA[MMA_K][4], uint32_t rB[MMA_K][4]) {
        const int j0 = warp_idx * COLS_PER_WARP + 32 * np;
        #pragma unroll
        for (int mk = 0; mk < MMA_K; ++mk) {
            if constexpr (UseTsmLd) {
                const int cube = j0 / kBlockKGmem;
                const int wcoord = (j0 % kBlockKGmem) / 2;
                TsmOp::copy(rA[mk], v_ptr, /*coord_h=*/32 * mk,      /*coord_w=*/wcoord, cube, stage);
                TsmOp::copy(rB[mk], v_ptr, /*coord_h=*/32 * mk + 16, /*coord_w=*/wcoord, cube, stage);
            } else {
                Tensor sVraw = make_tensor(make_smem_ptr(reinterpret_cast<uint8_t const*>(v_ptr)), SmemLayoutVRaw{});
                const int kv0 = 32 * mk;
                uint32_t ldA[4], ldB[4];
                const uint8_t* addrA = &sVraw(kv0 + lane, j0,      stage);
                const uint8_t* addrB = &sVraw(kv0 + lane, j0 + 16, stage);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(addrA),
                                             ldA[0], ldA[1], ldA[2], ldA[3]);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(addrB),
                                             ldB[0], ldB[1], ldB[2], ldB[3]);
                rA[mk][0] = ldA[0]; rA[mk][1] = ldA[1];
                rA[mk][2] = ldB[0]; rA[mk][3] = ldB[1];
                rB[mk][0] = ldA[2]; rB[mk][1] = ldA[3];
                rB[mk][2] = ldB[2]; rB[mk][3] = ldB[3];
            }
        }
    };
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    float buf[2][8];
    auto issue_k0 = [&](int bi, uint4 const& a0, uint32_t const (&b)[4]) {
        asm volatile(
            "{\n.reg .f32 z;\nppu.mov.f32 z, 0f00000000;\n"
            "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, "
            "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {z,z,z,z,z,z,z,z};\n}\n"
            : "=f"(buf[bi][0]),"=f"(buf[bi][1]),"=f"(buf[bi][2]),"=f"(buf[bi][3]),
              "=f"(buf[bi][4]),"=f"(buf[bi][5]),"=f"(buf[bi][6]),"=f"(buf[bi][7])
            : "r"(a0.x),"r"(a0.y),"r"(a0.z),"r"(a0.w),
              "r"(b[0]),"r"(b[1]),"r"(b[2]),"r"(b[3]));
    };
    auto issue_k1 = [&](int bi, uint4 const& a1, uint32_t const (&b)[4]) {
        asm volatile(
            "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, "
            "{%8,%9,%10,%11}, {%12,%13,%14,%15}, {%0,%1,%2,%3,%4,%5,%6,%7};\n"
            : "+f"(buf[bi][0]),"+f"(buf[bi][1]),"+f"(buf[bi][2]),"+f"(buf[bi][3]),
              "+f"(buf[bi][4]),"+f"(buf[bi][5]),"+f"(buf[bi][6]),"+f"(buf[bi][7])
            : "r"(a1.x),"r"(a1.y),"r"(a1.z),"r"(a1.w),
              "r"(b[0]),"r"(b[1]),"r"(b[2]),"r"(b[3]));
    };
    auto add_buf = [&](int bi, int m, int n, int i) {
        asm volatile(
            "ppu.add.rtte.f32 %0,%0,%4; ppu.add.rtte.f32 %1,%1,%5;\n"
            "ppu.add.rtte.f32 %2,%2,%6; ppu.add.rtte.f32 %3,%3,%7;\n"
            : "+f"(acc(i,m,n)), "+f"(acc(i+1,m,n)), "+f"(acc(i+2,m,n)), "+f"(acc(i+3,m,n))
            : "f"(buf[bi][i]), "f"(buf[bi][i+1]), "f"(buf[bi][i+2]), "f"(buf[bi][i+3]));
    };
    #pragma hggc mmatiestrictly
    {
    uint32_t b32[MMA_N][MMA_K][4];
    auto load_v_pair = [&](int np) {
        uint32_t rA[MMA_K][4], rB[MMA_K][4];
        load_v_np(np, smem_v, rA, rB);
        #pragma unroll
        for (int mk = 0; mk < MMA_K; ++mk) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int const n = 2 * np + h;
                b32[n][mk][0] = __byte_perm(rA[mk][2 * h + 0], rA[mk][2 * h + 1], 0x6420u);
                b32[n][mk][1] = __byte_perm(rB[mk][2 * h + 0], rB[mk][2 * h + 1], 0x6420u);
                b32[n][mk][2] = __byte_perm(rA[mk][2 * h + 0], rA[mk][2 * h + 1], 0x7531u);
                b32[n][mk][3] = __byte_perm(rB[mk][2 * h + 0], rB[mk][2 * h + 1], 0x7531u);
            }
        }
    };
    static_assert(MMA_NP == 2);
    load_v_pair(0);
    int prev_m = -1, prev_mn = -1;
    int step = 0;
    #pragma unroll
    for (int m = 0; m < MMA_M; ++m) {
        const uint4 a0 = *reinterpret_cast<const uint4*>(p_base + (m * MMA_K + 0) * 512 + lane * 16);
        const uint4 a1 = *reinterpret_cast<const uint4*>(p_base + (m * MMA_K + 1) * 512 + lane * 16);
        #pragma unroll
        for (int n = 0; n < MMA_N; ++n) {
            const int cur = step & 1;
            issue_k0(cur, a0, b32[n][0]);
            if (step > 0) { add_buf(cur ^ 1, prev_m, prev_mn, 0); }
            issue_k1(cur, a1, b32[n][1]);
            if (step == 0) {
                load_v_pair(1);
                if constexpr (!std::is_same_v<RefillV, cute::tuple<>>) { refill_v(); }
            } else { add_buf(cur ^ 1, prev_m, prev_mn, 4); }
            prev_m = m; prev_mn = n;
            ++step;
        }
    }
    add_buf((step - 1) & 1, prev_m, prev_mn, 0);
    add_buf((step - 1) & 1, prev_m, prev_mn, 4);
    }
#else
    (void)acc; (void)smem_p; (void)smem_v; (void)stage; (void)warp_idx; (void)tiled_mma; (void)load_v_np; (void)p_base;
#endif
}

template<int kBlockM, int kBlockN, int kHeadDimV, int kBlockKGmem, int kNWarps,
         bool UseTsmLd, typename SmemLayoutVRaw, bool QsaFp32Promo = false, bool IsFirst = false,
         typename Tensor0, typename TiledMma>
CUTLASS_DEVICE void gemm_rs_sm80_pv_fp8_nsplit(Tensor0 &acc, const void *smem_p, void *smem_v,
                                               int stage, int warp_idx, TiledMma tiled_mma) {
    static_assert(kBlockM % 16 == 0 && kBlockN % 32 == 0 && kHeadDimV % 32 == 0 && kHeadDimV % kBlockKGmem == 0);
    static_assert(kHeadDimV % kNWarps == 0);
    constexpr int COLS_PER_WARP = kHeadDimV / kNWarps;
    static_assert(COLS_PER_WARP % 32 == 0, "B is processed in n-tile pairs");
    constexpr int MMA_M = kBlockM / 16;
    constexpr int MMA_N = COLS_PER_WARP / 16;
    constexpr int MMA_K = kBlockN / 32;
    constexpr int MMA_NP = COLS_PER_WARP / 32;
    static_assert(decltype(size<0>(acc))::value == 8, "acc atom C fragment size mismatch");
    static_assert(decltype(size<1>(acc))::value == MMA_M, "acc MMA_M mismatch");
    static_assert(decltype(size<2>(acc))::value == MMA_N, "acc MMA_N mismatch");
    using ElementA = typename TiledMma::ValTypeA;
    using ElementB = typename TiledMma::ValTypeB;
    const int lane = threadIdx.x % 32;
    const uint8_t* p_base = reinterpret_cast<const uint8_t*>(smem_p);
    Tensor sVraw = make_tensor(make_smem_ptr(reinterpret_cast<uint8_t const*>(smem_v)), SmemLayoutVRaw{});
    if constexpr (QsaFp32Promo) {
#ifdef FLASHATTENTION_QSA_FP8
        static_assert(!UseTsmLd, "QSA FP8 N-split uses LDSM_T on swizzled raw sV");
        uint4 p_reg[MMA_M][MMA_K];
        #pragma unroll
        for (int mk = 0; mk < MMA_K; ++mk) {
            #pragma unroll
            for (int m = 0; m < MMA_M; ++m) {
                p_reg[m][mk] = *reinterpret_cast<const uint4*>(p_base + (m * MMA_K + mk) * 512 + lane * 16);
            }
        }
        if constexpr (MMA_K == 2) {
            #pragma unroll
            for (int mn = 0; mn < MMA_N; ++mn) {
                const int j = warp_idx * COLS_PER_WARP + 16 * mn;
                uint32_t ld[4];
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(lane, j, stage)),
                                             ld[0], ld[1], ld[2], ld[3]);
                uint32_t const b0_0 = __byte_perm(ld[0], ld[1], 0x6420u);
                uint32_t const b0_1 = __byte_perm(ld[2], ld[3], 0x6420u);
                uint32_t const b0_2 = __byte_perm(ld[0], ld[1], 0x7531u);
                uint32_t const b0_3 = __byte_perm(ld[2], ld[3], 0x7531u);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(32 + lane, j, stage)),
                                             ld[0], ld[1], ld[2], ld[3]);
                uint32_t const b1_0 = __byte_perm(ld[0], ld[1], 0x6420u);
                uint32_t const b1_1 = __byte_perm(ld[2], ld[3], 0x6420u);
                uint32_t const b1_2 = __byte_perm(ld[0], ld[1], 0x7531u);
                uint32_t const b1_3 = __byte_perm(ld[2], ld[3], 0x7531u);
                #pragma unroll
                for (int m = 0; m < MMA_M; ++m) {
                    auto cp = acc(_, m, mn);
                    if constexpr (IsFirst) {
                        qsa_fp8_mma_zero_c_u32(p_reg[m][0].x, p_reg[m][0].y, p_reg[m][0].z, p_reg[m][0].w,
                                               b0_0, b0_1, b0_2, b0_3, cp);
                        qsa_fp8_mma_accum_c_u32(p_reg[m][1].x, p_reg[m][1].y, p_reg[m][1].z, p_reg[m][1].w,
                                                b1_0, b1_1, b1_2, b1_3, cp);
                    } else {
                        float tile_acc[8];
                        qsa_fp8_mma_zero_u32(p_reg[m][0].x, p_reg[m][0].y, p_reg[m][0].z, p_reg[m][0].w,
                                             b0_0, b0_1, b0_2, b0_3, tile_acc);
                        qsa_fp8_mma_accum_fp32_add_u32(p_reg[m][1].x, p_reg[m][1].y, p_reg[m][1].z, p_reg[m][1].w,
                                                       b1_0, b1_1, b1_2, b1_3, tile_acc, cp);
                    }
                }
                __ppu_sched_bound();
            }
        } else {
            #pragma unroll
            for (int mk = 0; mk < MMA_K; ++mk) {
                #pragma unroll
                for (int mn = 0; mn < MMA_N; ++mn) {
                    const int j = warp_idx * COLS_PER_WARP + 16 * mn;
                    const int kv0 = 32 * mk;
                    uint32_t ld[4];
                    cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(&sVraw(kv0 + lane, j, stage)),
                                                 ld[0], ld[1], ld[2], ld[3]);
                    uint32_t const b0 = __byte_perm(ld[0], ld[1], 0x6420u);
                    uint32_t const b1 = __byte_perm(ld[2], ld[3], 0x6420u);
                    uint32_t const b2 = __byte_perm(ld[0], ld[1], 0x7531u);
                    uint32_t const b3 = __byte_perm(ld[2], ld[3], 0x7531u);
                    #pragma unroll
                    for (int m = 0; m < MMA_M; ++m) {
                        auto cp = acc(_, m, mn);
                        if constexpr (IsFirst && MMA_K == 1) {
                            qsa_fp8_mma_zero_c_u32(p_reg[m][mk].x, p_reg[m][mk].y, p_reg[m][mk].z, p_reg[m][mk].w,
                                                   b0, b1, b2, b3, cp);
                        } else {
                            float tile_acc[8];
                            qsa_fp8_mma_zero_u32(p_reg[m][mk].x, p_reg[m][mk].y, p_reg[m][mk].z, p_reg[m][mk].w,
                                                 b0, b1, b2, b3, tile_acc);
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) { cp(i) += tile_acc[i]; }
                        }
                    }
                    __ppu_sched_bound();
                }
            }
        }
#endif
    } else {
    Tensor tCrA = make_tensor<ElementA>(Shape<Shape<_4, _2, _2>, Int<MMA_M>, Int<MMA_K>>{});
    Tensor tCrA32 = recast<uint32_t>(tCrA);
    // b16 element view of the raw sV cube: CUBE_W in b16 units = kBlockKGmem/2.
    using TsmOp = cute::PPU0015_TSM_LD_SWZL<cute::bfloat16_t, kBlockN, kBlockKGmem / 2,
                                            true /*Swap*/, true /*Trans*/, kHeadDimV / kBlockKGmem>;
    Tensor tCrB = make_tensor<ElementB>(Shape<Shape<_4, _2, _2>, Int<MMA_N>, Int<MMA_K>>{});
    Tensor tCrB32 = recast<uint32_t>(tCrB);
    #pragma hggc mmatiestrictly
    {
    #pragma unroll
    for (int mk = 0; mk < MMA_K; ++mk) {
        // Issue-order reorder: (1) fire ALL V loads first (high-latency TSM
        // copy), (2) fire the P loads while V is in flight (P smem reads
        // cover the V latency), (3) consume V with byte_perm + MMA, so the
        // s.wait tsmcnt before byte_perm sees V already (mostly) arrived.
        uint32_t rA_all[MMA_NP][4], rB_all[MMA_NP][4];
        #pragma unroll
        for (int np = 0; np < MMA_NP; ++np) {
            const int j0 = warp_idx * COLS_PER_WARP + 32 * np;
            if constexpr (UseTsmLd) {
                const int cube = j0 / kBlockKGmem;
                const int wcoord = (j0 % kBlockKGmem) / 2;  // b16 units
                TsmOp::copy(rA_all[np], smem_v, /*coord_h=*/32 * mk,      /*coord_w=*/wcoord, cube, stage);
                TsmOp::copy(rB_all[np], smem_v, /*coord_h=*/32 * mk + 16, /*coord_w=*/wcoord, cube, stage);
            } else {
                const int kv0 = 32 * mk;
                uint32_t ldA[4], ldB[4];
                const uint8_t* addrA = &sVraw(kv0 + lane, j0,      stage);
                const uint8_t* addrB = &sVraw(kv0 + lane, j0 + 16, stage);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(addrA),
                                             ldA[0], ldA[1], ldA[2], ldA[3]);
                cute::PPU_U16x8_LDSM_T::copy(*reinterpret_cast<cute::uint128_t const*>(addrB),
                                             ldB[0], ldB[1], ldB[2], ldB[3]);
                // Same half-remap to the TSM pair as the vdirect path.
                rA_all[np][0] = ldA[0]; rA_all[np][1] = ldA[1];
                rA_all[np][2] = ldB[0]; rA_all[np][3] = ldB[1];
                rB_all[np][0] = ldA[2]; rB_all[np][1] = ldA[3];
                rB_all[np][2] = ldB[2]; rB_all[np][3] = ldB[3];
            }
        }
        // Gather this k-tile's A fragments from the staged P while the V
        // loads above are in flight: lane l reads the 16 B atom block of
        // M-tile m / k-tile mk at (m*MMA_K + mk)*512 + lane*16 (naturally
        // 16 B aligned -> one ld.shared.v4 per (m, mk) instead of 4 scalar
        // ld.shared.b32).
        #pragma unroll
        for (int m = 0; m < MMA_M; ++m) {
            const uint4 val = *reinterpret_cast<const uint4*>(p_base + (m * MMA_K + mk) * 512 + lane * 16);
            tCrA32(0, m, mk) = val.x;
            tCrA32(1, m, mk) = val.y;
            tCrA32(2, m, mk) = val.z;
            tCrA32(3, m, mk) = val.w;
        }
        // permute the staged pair and emit the MMAs.
        #pragma unroll
        for (int np = 0; np < MMA_NP; ++np) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int mn = 2 * np + h;
                tCrB32(0, mn, mk) = __byte_perm(rA_all[np][2 * h + 0], rA_all[np][2 * h + 1], 0x6420u);
                tCrB32(1, mn, mk) = __byte_perm(rB_all[np][2 * h + 0], rB_all[np][2 * h + 1], 0x6420u);
                tCrB32(2, mn, mk) = __byte_perm(rA_all[np][2 * h + 0], rA_all[np][2 * h + 1], 0x7531u);
                tCrB32(3, mn, mk) = __byte_perm(rB_all[np][2 * h + 0], rB_all[np][2 * h + 1], 0x7531u);
                // Emit the 16x16x32 atom MMA(s) for this n-tile immediately,
                #pragma unroll
                for (int m = 0; m < MMA_M; ++m) {
                    cute::gemm(tiled_mma, tCrA(_, m, mk), tCrB(_, mn, mk), acc(_, m, mn));
                }
            }
        }
    }
    }
    }
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

template <bool zero_init=false, typename Atom, typename TA, typename TB, typename TC>
CUTLASS_DEVICE void gemm_sm100(Atom& atom, TA const& tA, TB const& tB, TC&& tC) {
    static constexpr int rA = decltype(rank(tA))::value;
    static constexpr int rB = decltype(rank(tB))::value;
    static constexpr int rC = decltype(rank(tC))::value;
    static_assert(rA == 3 && rB == 3 && rC == 3);

    if constexpr (zero_init) { atom.accumulate_ = decltype(atom.accumulate_)::Zero; }
    CUTLASS_PRAGMA_UNROLL
    for (int k_block = 0; k_block < size<2>(tA); k_block++) {
        cute::gemm(atom, tA(_,_,k_block), tB(_,_,k_block), tC);
        atom.accumulate_ = decltype(atom.accumulate_)::One;
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

#ifndef FLASHATTENTION_DISABLE_SM90
template <class a_type, class b_type, class c_type,
          int M, int N, UMMA::Major a_major, UMMA::Major b_major,
          UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg, class... TAs, class... TMs>
CUTE_HOST_DEVICE constexpr
auto
to_tiled_mma_sm100_ts(
    TiledMMA<MMA_Atom<
      MMA_Traits<SM100_MMA_F8F6F4_SS, a_type, b_type, c_type,
                    cute::C<M>, cute::C<N>,
                    cute::integral_constant<UMMA::Major, a_major>,
                    cute::integral_constant<UMMA::Major, b_major>,
                    cute::integral_constant<UMMA::ScaleIn, a_neg>,
                    cute::integral_constant<UMMA::ScaleIn, b_neg>>,
      TAs...>, TMs...>) {

  return TiledMMA<MMA_Atom<
    MMA_Traits<SM100_MMA_F8F6F4_TS<a_type, b_type, c_type,
                                M, N,
                                a_major, b_major,
                                a_neg, b_neg, UMMA::Saturate::False>>,
    TAs...>, TMs...>{};
}

template <class a_type, class b_type, class c_type,
          int M, int N, UMMA::Major a_major, UMMA::Major b_major,
          UMMA::ScaleIn a_neg, UMMA::ScaleIn b_neg, class... TAs, class... TMs>
CUTE_HOST_DEVICE constexpr
auto
to_tiled_mma_sm100_ts(
    TiledMMA<MMA_Atom<
      SM100_MMA_F16BF16_SS<a_type, b_type, c_type,
                    M, N,
                    a_major,
                    b_major,
                    a_neg,
                    b_neg>,
      TAs...>, TMs...>) {
  return TiledMMA<MMA_Atom<
    SM100_MMA_F16BF16_TS<a_type, b_type, c_type,
                                M, N,
                                a_major, b_major,
                                a_neg, b_neg, UMMA::Saturate::False>,
    TAs...>, TMs...>{};
}
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

//PPU: shared memory not support init by zero, need clear if not align.
#ifdef USE_PPU
template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=true, bool Clear_OOB_K=true,
#else
template <bool Is_even_MN=true, bool Is_even_K=true, bool Clear_OOB_MN=false, bool Clear_OOB_K=true,
#endif
          class CopyAtom, class TV, class Tiler, typename Engine0, typename Layout0, typename Engine1, typename Layout1,
          typename Engine2, typename Layout2, typename Engine3, typename Layout3>
CUTLASS_DEVICE void copy(TiledCopy<CopyAtom, TV, Tiler> &tiled_copy, Tensor<Engine0, Layout0> const &S,
                         Tensor<Engine1, Layout1> &D, Tensor<Engine2, Layout2> const &identity_MN,
                         Tensor<Engine3, Layout3> const &predicate_K, const int max_MN=0) {
// support AIU on PPU
#if defined(USE_PPU) && USE_AIU
    if constexpr (is_mix_iterator<typename Engine0::iterator>::value) {
        const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
        if (warp_idx == 0) {
            if constexpr (!Is_even_MN) {
                tiled_copy.desc_.dim_h = max_MN;
            }
            cute::copy(tiled_copy, S, D);
        }
        return;
    }
#endif
    // Decay TiledCopy to CopyAtom
    auto copy_atom = static_cast<CopyAtom const&>(tiled_copy);
    CUTE_STATIC_ASSERT_V(rank(S) == Int<3>{});
    CUTE_STATIC_ASSERT_V(rank(D) == Int<3>{});
    CUTE_STATIC_ASSERT_V(size<0>(S) == size<0>(D));                     // MMA
    CUTE_STATIC_ASSERT_V(size<1>(S) == size<1>(D));                     // MMA_M
    CUTE_STATIC_ASSERT_V(size<2>(S) == size<2>(D));                     // MMA_K
    // There's no case where !Clear_OOB_K && Clear_OOB_MN
    static_assert(!(Clear_OOB_MN && !Clear_OOB_K));
    auto has_with_bool = cute::is_valid([](auto t)->void_t<decltype(declval<typename decltype(t)::Traits>().with(true))>{}, copy_atom);
    #pragma unroll
    for (int m = 0; m < size<1>(S); ++m) {
        bool predicate_mn = Is_even_MN || get<0>(identity_MN(_0{}, m, _0{})) < max_MN;
        if constexpr (Is_even_MN || !Clear_OOB_MN) {
            if (Is_even_MN || predicate_mn) {
                #pragma unroll
                for (int k = 0; k < size<2>(S); ++k) {
                    if constexpr (Is_even_K || !Clear_OOB_K) {
                        if (Is_even_K || predicate_K(k)) { cute::copy(copy_atom, S(_, m, k), D(_, m, k)); }
                    } else {  // Clear_OOB_K == true && Is_even_K == false
                        // If copy traits can be transformed with a predicate value, do it, otherwise branch here
                        if constexpr (has_with_bool) {
                            cute::copy(copy_atom.with(predicate_K(k)), S(_, m, k), D(_, m, k));
                        } else {
                            if (predicate_K(k)) {
                                cute::copy(copy_atom, S(_, m, k), D(_, m, k));
                            } else {
                                cute::clear(D(_, m, k));
                            }
                        }
                    }
                }
            }
        } else {  // Clear_OOB_MN == true && Is_even_MN == false, also implies Clear_OOB_K == true
            if constexpr (!has_with_bool) {
                if (predicate_mn) {
                    #pragma unroll
                    for (int k = 0; k < size<2>(S); ++k) {
                        if (Is_even_K || predicate_K(k)) {
                            cute::copy(copy_atom, S(_, m, k), D(_, m, k));
                        } else if (Clear_OOB_K) {
                            cute::clear(D(_, m, k));
                        }
                    }
                } else {
                    cute::clear(D(_, m, _));
                }
            } else {  // combine the mn predicate with the k predicate
                #pragma unroll
                for (int k = 0; k < size<2>(S); ++k) {
                    cute::copy(copy_atom.with(predicate_mn && (Is_even_K || predicate_K(k))), S(_, m, k), D(_, m, k));
                }
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

// Byte permute and shuffle to match register layout of
// (FP8 downcasted) accumulator of GEMM-I to FP8 operand A of GEMM-II.
template <typename Fragment>
CUTLASS_DEVICE void permute_Aregs_fp8(Fragment &frag) {
    // frag has shape ((4, 2, 2), MMA_M, MMA_N), each element is 8 bits
    static_assert(decltype(size<0, 0>(frag))::value == 4);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(decltype(stride<0, 1>(frag))::value == 4);
    static_assert(sizeof(typename Fragment::value_type) == 1);

    int quad_idx = threadIdx.x % 4;
    bool lane_03 = quad_idx == 0 || quad_idx == 3;
    int selector_upper = lane_03 ? 0x5410 : 0x1054;
    int selector_lower = lane_03 ? 0x7632 : 0x3276;

    static constexpr int upper_map[4] = {0, 3, 1, 2};
    // static constexpr int lower_map[4] = {1, 2, 0, 3};

    Tensor frag_64b = recast<uint2>(frag);  // ((1, 1, 2), MMA_M, MMA_N)
    #pragma unroll
    for (int i = 0; i < size(frag_64b); ++i) {
        uint32_t upper = frag_64b[i].x;
        uint32_t lower = frag_64b[i].y;
        uint32_t upper0 = lane_03 ? upper : lower;
        uint32_t lower0 = lane_03 ? lower : upper;
        upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);
        // lower0 = __shfl_sync(uint32_t(-1), lower0, lower_map[quad_idx], 4);
        lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 1, 4);
        frag_64b[i].x = __byte_perm(upper0, lower0, selector_upper);
        frag_64b[i].y = __byte_perm(upper0, lower0, selector_lower);
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Fragment>
CUTLASS_DEVICE void permute_Cregs_fp8(Fragment &frag) {
    // frag has shape ((2, 2, N / 8), MMA_M, MMA_N), each element is 32 bits
    static_assert(decltype(size<0, 0>(frag))::value == 2);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(size<0, 2>(frag))::value % 2 == 0);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 4);
    Tensor frag_64b = group_modes<1, 3>(recast<uint2>(frag));  // ((1, 2, N / 8), (MMA_M, MMA_N))
    #pragma unroll
    for (int mi = 0; mi < size<1>(frag_64b); ++mi) {
        #pragma unroll
        for (int i = 0; i < size<0, 2>(frag_64b) / 2; ++i) {
            cutlass::swap(frag_64b(make_coord(_0{}, _1{}, 2 * i), mi), frag_64b(make_coord(_0{}, _0{}, 2 * i + 1), mi));
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8(Fragment &out) {
    // out has shape ((2, 2, N / 8), MMA_M, MMA_N), each element is 32 bits
    static_assert(decltype(size<0, 0>(out))::value == 2);
    static_assert(decltype(size<0, 1>(out))::value == 2);
    static_assert(decltype(size<0, 2>(out))::value % 2 == 0);
    static_assert(decltype(stride<0, 0>(out))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 4);
    Tensor frag = group_modes<1, 3>(out);  // ((2, 2, N / 8), (MMA_M, MMA_N))
    #pragma unroll
    for (int mi = 0; mi < size<1>(frag); ++mi) {
        #pragma unroll
        for (int j = 0; j < size<0, 1>(frag); ++j) {
            #pragma unroll
            for (int i = 0; i < size<0, 2>(frag) / 2; ++i) {
                cutlass::swap(frag(make_coord(_1{}, j, 2 * i), mi), frag(make_coord(_0{}, j, 2 * i + 1), mi));
            }
        }
    }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Fragment>
CUTLASS_DEVICE void permute_output_fp8_Vcolmajor(Fragment &frag) {
    // frag has shape ((2, 2, N / 8), MMA_M, MMA_N), each element is 16 bits
    static_assert(decltype(size<0, 0>(frag))::value == 2);
    static_assert(decltype(size<0, 1>(frag))::value == 2);
    static_assert(decltype(stride<0, 0>(frag))::value == 1);
    static_assert(sizeof(typename Fragment::value_type) == 2 || sizeof(typename Fragment::value_type) == 4);

    int quad_idx = threadIdx.x % 4;
    bool lane_03 = quad_idx == 0 || quad_idx == 3;

    static constexpr int upper_map[4] = {0, 2, 3, 1};
    // static constexpr int lower_map[4] = {2, 0, 1, 3};

    // if (blockIdx.x == 0 && threadIdx.x == 128) { print_tensor(frag); }
    using type2 = std::conditional_t<sizeof(typename Fragment::value_type) == 2, uint32_t, uint64_t>;
    Tensor frag_2 = group_modes<1, 3>(recast<type2>(frag));  // ((1, 2, N / 8), (MMA_M, MMA_N))
    // if (blockIdx.x == 0 && threadIdx.x == 128) { print(frag); printf("\n"); print(frag_2); }
    #pragma unroll
    for (int mi = 0; mi < size<1>(frag_2); ++mi) {
        #pragma unroll
        for (int j = 0; j < size<0, 1>(frag_2); ++j) {
            #pragma unroll
            for (int i = 0; i < size<0, 2>(frag_2) / 2; ++i) {
                type2 upper = frag_2(make_coord(_0{}, j, 2 * i), mi);
                type2 lower = frag_2(make_coord(_0{}, j, 2 * i + 1), mi);
                type2 upper0 = lane_03 ? upper : lower;
                type2 lower0 = lane_03 ? lower : upper;
                upper0 = __shfl_sync(uint32_t(-1), upper0, upper_map[quad_idx], 4);
                // lower0 = __shfl_sync(uint32_t(-1), lower0, lower_map[quad_idx], 4);
                lower0 = __shfl_sync(uint32_t(-1), lower0, upper_map[quad_idx] ^ 2, 4);
                frag_2(make_coord(_0{}, j, 2 * i), mi) = lane_03 ? upper0 : lower0;
                frag_2(make_coord(_0{}, j, 2 * i + 1), mi) = lane_03 ? lower0 : upper0;
            }
        }
    }
    // if (blockIdx.x == 0 && threadIdx.x == 128) { print_tensor(frag); }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename Engine, typename Layout>
CUTLASS_DEVICE void apply_softcap(Tensor<Engine, Layout> &tensor, float const softcap){
    #pragma unroll
    for (int i = 0; i < size(tensor); ++i) {
        tensor(i) = cutlass::fast_tanh(tensor(i) * softcap);
    }
}

template <typename Engine, typename Layout>
CUTLASS_DEVICE auto calculate_dtanh(Tensor<Engine, Layout> &tensor){
    Tensor out = make_fragment_like<float>(tensor);
    #pragma unroll
    for (int i = 0; i < size(tensor); ++i) {
        out(i) = 1.f - (tensor(i) * tensor(i));
    }
    return out;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<class T>
CUTE_DEVICE T warp_prefix_sum(T val) {
    int lane = threadIdx.x % cutlass::NumThreadsPerWarp;
    CUTLASS_PRAGMA_UNROLL
    for (int i = 1; i < cutlass::NumThreadsPerWarp; i <<= 1) {
        T partial_sum = __shfl_up_sync(0xffffffff, val, i);
        if (lane >= i) { val += partial_sum; }
    }
    return val;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template<class T>
CUTE_DEVICE T warp_uniform(T a) {
    return __shfl_sync(0xffffffff, a, 0);
}

////////////////////////////////////////////////////////////////////////////////////////////////////

CUTLASS_DEVICE
int canonical_warp_group_idx_nosync() {
    return threadIdx.x / cutlass::NumThreadsPerWarpGroup;
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace flash
