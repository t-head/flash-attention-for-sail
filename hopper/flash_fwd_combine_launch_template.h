/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cute/tensor.hpp"

#include "cutlass/cutlass.h"
#include "cutlass/arch/arch.h"  // For cutlass::arch::PPU0010
#include "cutlass/device_kernel.h"  // For device_kernel
#include "cutlass/kernel_launch.h"  // For kernel_launch

#include "static_switch.h"
#include "flash.h"
#include "flash_fwd_combine_kernel.h"

using namespace cute;

#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_DISABLE_SM90)
#include "flash_fwd_dispatch.h"

namespace flash {
__device__ __forceinline__ unsigned mtp5_pack_bf16(float x, float y) {
    auto pair = __floats2bfloat162_rn(x, y);
    unsigned bits;
    static_assert(sizeof(pair) == sizeof(bits));
    __builtin_memcpy(&bits, &pair, sizeof(bits));
    return bits;
}

// The grid reserves five slots per request, but the Q buffer may include
// trailing padding. Map live slots to the same packed rows as the main kernel.
__device__ __forceinline__ int mtp5_combine_row(int const* cu_q, int batch, int token) {
    int const begin = __ldg(cu_q + batch);
    int const end = __ldg(cu_q + batch + 1);
    return token < end - begin ? begin + token : -1;
}

// The large FP8 M80 path uses at most four partitions. One warp
// combines one contiguous row directly from the FP32 partials.
template<int Warps>
__global__ void combine_large_fp8_mtp5(float4 const* partial, float const* lse, uint2* output,
                                       float* final_lse, int rows, int splits,
                                       int const* counts, int* semaphore, int const* cu_q) {
    if (semaphore && !blockIdx.x && !threadIdx.x) { *semaphore = 0; }
    int const lane = threadIdx.x % 32;
    int const ticket = blockIdx.x * Warps + threadIdx.x / 32;
    int const batch = ticket / 160;
    int const row = mtp5_combine_row(cu_q, batch, ticket % 5);
    int const count = counts ? __ld_smem(counts + batch) : splits;
    if (row < 0 || count <= 1) { return; }
    int const head = (ticket % 160) / 5;
    int const idx = head * rows + row;
    int const stride = rows * 32;
    float weights[4];
    float4 values[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        weights[s] = s < count ? __ldg(lse + idx + s * stride) : -INFINITY;
    }
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        // Empty partitions publish only LSE, leaving O undefined.
        if (weights[s] != -INFINITY) { values[s] = __ldg(partial + 32 * (idx + s * stride) + lane); }
    }
    // Match the generic combine's XOR-shuffle reduction order.
    float const peak = fmaxf(fmaxf(weights[0], weights[2]), fmaxf(weights[1], weights[3]));
    float const offset = peak == -INFINITY ? 0.f : peak;
    #pragma unroll
    for (int s = 0; s < 4; ++s) { weights[s] = expf(weights[s] - offset); }
    float const sum = (weights[0] + weights[2]) + (weights[1] + weights[3]);
    if (!lane) { final_lse[idx] = logf(sum) + peak; }
    float const inv = sum > 0.f ? 1.f / sum : 0.f;
    float4 acc{};
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        float const weight = weights[s] * inv;
        if (weight > 0.f) {
            acc.x += weight * values[s].x;
            acc.y += weight * values[s].y;
            acc.z += weight * values[s].z;
            acc.w += weight * values[s].w;
        }
    }
    output[(row * 32 + head) * 32 + lane] =
        make_uint2(mtp5_pack_bf16(acc.x, acc.y), mtp5_pack_bf16(acc.z, acc.w));
}

// A warp reads both halves of D256 with one LSE reduction. Empty partitions
// leave O uninitialized, so never load them, even in the prefetched group.
static __global__ void combine_bf16_mtp5_fullrow(
        float4 const* partial, float const* lse, uint2* output, float* final_lse,
        int rows, int const* counts, int* semaphore, int const* cu_q) {
    // Two adjacent heads share a CTA. Both warps belong to one request.
    // Match the six-way padding in combine_small_mtp5 for at most 64
    // splits. The final zero-weight FMAs also preserve signed zero.
    constexpr int Depth = 6;
    int const lane = threadIdx.x & 31;
    int const task = blockIdx.x * 2 + threadIdx.x / 32;
    if (semaphore && !task && !lane) { *semaphore = 0; }
    int const batch = task / 160, head = task % 32;
    int const row = mtp5_combine_row(cu_q, batch, (task / 32) % 5);
    int const count = __ld_smem(counts + batch);
    if (row < 0 || count <= 1) { return; }
    int const idx = head * rows + row, stride = 32 * rows;
    float const x = lane < count ? __ldg(lse + idx + lane * stride) : -INFINITY;
    unsigned const live = __ballot_sync(0xffffffffu, x != -INFINITY);
    float4 lo[Depth], hi[Depth];
    #pragma unroll
    for (int j = 0; j < Depth; ++j) {
        lo[j] = hi[j] = float4{};
        if (live & (1u << j)) {
            int const pos = (idx + j * stride) * 64 + lane;
            lo[j] = __ldg(partial + pos);
            hi[j] = __ldg(partial + pos + 32);
        }
    }
    float a, b = 0.f, peak, sum;
    if (count <= 8) {
        // Only lanes 0..7 contribute weights. The omitted partners hold
        // -infinity for max and zero for sum. Keep the remaining XOR order.
        peak = x;
        #pragma unroll
        for (int k = 4; k; k >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, k)); }
        a = expf(x - (peak == -INFINITY ? 0.f : peak));
        sum = a;
        #pragma unroll
        for (int k = 4; k; k >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, k); }
    } else {
        float const y = lane + 32 < count ? __ldg(lse + idx + (lane + 32) * stride) : -INFINITY;
        peak = fmaxf(x, y);
        #pragma unroll
        for (int k = 16; k; k >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, k)); }
        float const offset = peak == -INFINITY ? 0.f : peak;
        a = expf(x - offset);
        b = expf(y - offset);
        sum = a + b;
        #pragma unroll
        for (int k = 16; k; k >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, k); }
    }
    if (!lane) { final_lse[idx] = peak + logf(sum); }
    float const inv = sum > 0.f ? 1.f / sum : 0.f;
    a *= inv;
    b *= inv;
    float4 low{}, high{};
    auto add = [&](float weight, float4 left, float4 right) {
        low.x += weight * left.x;
        low.y += weight * left.y;
        low.z += weight * left.z;
        low.w += weight * left.w;
        high.x += weight * right.x;
        high.y += weight * right.y;
        high.z += weight * right.z;
        high.w += weight * right.w;
    };
    #pragma unroll
    for (int j = 0; j < Depth; ++j) {
        float const weight = __shfl_sync(0xffffffffu, a, j);
        add(weight, weight > 0.f ? lo[j] : float4{}, weight > 0.f ? hi[j] : float4{});
    }
    // Large counts occur with long, skewed requests. Issue one group of
    // independent reads before folding it in the original split order.
    constexpr int Group = Depth;
    for (int start = Depth; start < count; start += Group) {
        float weights[Group];
        float4 left[Group], right[Group];
        #pragma unroll
        for (int j = 0; j < Group; ++j) {
            int const s = start + j;
            float const q = s < 32 ? a : b;
            float const weight = __shfl_sync(0xffffffffu, q, s & 31);
            weights[j] = s < count ? weight : 0.f;
            left[j] = right[j] = float4{};
            if (weights[j] > 0.f) {
                int const pos = (idx + s * stride) * 64 + lane;
                left[j] = __ldg(partial + pos);
                right[j] = __ldg(partial + pos + 32);
            }
        }
        #pragma unroll
        for (int j = 0; j < Group; ++j) {
            add(weights[j], left[j], right[j]);
        }
    }
    int const dest = (row * 32 + head) * 64 + lane;
    output[dest] = make_uint2(mtp5_pack_bf16(low.x, low.y), mtp5_pack_bf16(low.z, low.w));
    output[dest + 32] = make_uint2(mtp5_pack_bf16(high.x, high.y), mtp5_pack_bf16(high.z, high.w));
}

// One warp per (token, head), or a whole CTA for the many splits at B=1.
// Partial O and LSE have layout [split, head, total_q, ...].
template<int WarpsPerRow, int Prefetch, int HeadDim = 128, int MaxSplits = 64>
__global__ void combine_small_mtp5(float4 const* partial, float const* lse, uint2* output,
                                   float* final_lse, int rows, int heads, int splits,
                                   int const* counts, int* semaphore, int const* cu_q) {
    // The four-warp path is reserved for a single five-token request.
    // Its static partition count lets the compiler unroll the loads.
    if constexpr (WarpsPerRow == 4) {
        rows = 5;
        heads = 32;
        splits = small_mtp5_budget(1);
        counts = nullptr;
    }
    // BF16 D256 uses two independent 128-column groups. Only the first
    // group publishes LSE and resets the scheduler.
    static_assert(HeadDim == 128 || HeadDim == 256);
    int const chunk = HeadDim == 128 ? 0 : int(blockIdx.y);
    if (semaphore && !chunk && !blockIdx.x && !threadIdx.x) { *semaphore = 0; }
    int const lane = threadIdx.x % 32;
    int const col = chunk * 32 + lane;
    int const warp = threadIdx.x / 32;
    int const group = warp % WarpsPerRow;
    constexpr int BlockWarps = HeadDim == 256 ? WarpsPerRow : 4;
    int const task = (blockIdx.x * BlockWarps + warp) / WarpsPerRow;
    int token, head, batch;
    if constexpr (HeadDim == 256) {
        // One CTA per (request, head, token, 128 columns). Reuse its
        // request and head for the split count and final output address.
        heads = 32;
        batch = task / (5 * 32);
        int const local = task % (5 * 32);
        head = local / 5;
        token = local % 5;
    } else {
        int const slot = task % rows;
        head = task / rows;
        batch = slot / 5;
        token = slot % 5;
    }
    int const row = mtp5_combine_row(cu_q, batch, token);
    int const count = HeadDim == 256 && WarpsPerRow == 1 ? __ld_smem(counts + batch)
                                                        : (counts ? counts[batch] : splits);
    // Single-partition requests already wrote their final O and LSE.
    // With four warps per row this branch is uniform across the whole CTA.
    if (row < 0 || count <= 1) { return; }
    int const idx = head * rows + row;
    int const stride = rows * heads;
    float const l0 = lane < count ? __ldg(lse + idx + lane * stride) : -INFINITY;
    float const l1 = lane + 32 < count ? __ldg(lse + idx + (lane + 32) * stride) : -INFINITY;
    static_assert(MaxSplits == 64 || (MaxSplits == 128 && HeadDim == 256 && WarpsPerRow == 1));
    float l2 = -INFINITY, l3 = -INFINITY;
    if constexpr (MaxSplits == 128) {
        l2 = lane + 64 < count ? __ldg(lse + idx + (lane + 64) * stride) : -INFINITY;
        l3 = lane + 96 < count ? __ldg(lse + idx + (lane + 96) * stride) : -INFINITY;
    }
    // Start the first partial reads before the LSE reductions. Inactive
    // slots and empty partitions have no initialized O to read.
    float4 first[Prefetch];
    if constexpr (HeadDim == 256) {
        static_assert(Prefetch * WarpsPerRow <= 32);
        unsigned const live = __ballot_sync(0xffffffffu, l0 != -INFINITY);
        #pragma unroll
        for (int j = 0; j < Prefetch; ++j) {
            int const s = j * WarpsPerRow + group;
            first[j] = (live & (1u << s)) ? __ldg(partial + (idx + stride * s) * 64 + col) : float4{};
        }
    }
    float peak = fmaxf(l0, l1);
    if constexpr (MaxSplits == 128) { peak = fmaxf(peak, fmaxf(l2, l3)); }
    #pragma unroll
    for (int d = 16; d; d >>= 1) { peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d)); }
    float const offset = peak == -INFINITY ? 0.f : peak;
    float a = expf(l0 - offset), b = expf(l1 - offset);
    float sum = a + b;
    float c = 0.f, d = 0.f;
    if constexpr (MaxSplits == 128) {
        c = expf(l2 - offset);
        d = expf(l3 - offset);
        sum += c + d;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) { sum += __shfl_xor_sync(0xffffffffu, sum, d); }
    if (!chunk && !lane && !group) { final_lse[idx] = peak + logf(sum); }
    float const inv = sum > 0.f ? 1.f / sum : 0.f;
    a *= inv;
    b *= inv;
    if constexpr (MaxSplits == 128) {
        c *= inv;
        d *= inv;
    }

    float4 acc{};
    if constexpr (HeadDim == 256) {
        #pragma unroll
        for (int j = 0; j < Prefetch; ++j) {
            float const weight = __shfl_sync(0xffffffffu, a, j * WarpsPerRow + group);
            auto v = weight > 0.f ? first[j] : float4{};
            acc.x += weight * v.x;
            acc.y += weight * v.y;
            acc.z += weight * v.z;
            acc.w += weight * v.w;
        }
    }
    constexpr int step = Prefetch * WarpsPerRow;
    for (int i = HeadDim == 256 ? step : 0; i < count; i += step) {
        float4 values[Prefetch];
        float weights[Prefetch];
        #pragma unroll
        for (int j = 0; j < Prefetch; ++j) {
            int const s = i + j * WarpsPerRow + group;
            float local = s < 32 ? a : b;
            if constexpr (MaxSplits == 128) {
                if (s >= 64) { local = s < 96 ? c : d; }
            }
            float const weight = __shfl_sync(0xffffffffu, local, s & 31);
            weights[j] = s < count ? weight : 0.f;
            // An empty partition writes -inf to LSE but leaves O uninitialized.
            if (weights[j] > 0.f) { values[j] = __ldg(partial + (idx + stride * s) * (HeadDim / 4) + col); }
            else if constexpr (HeadDim == 256) { values[j] = {}; }
        }
        #pragma unroll
        for (int j = 0; j < Prefetch; ++j) {
            float const weight = weights[j];
            if (HeadDim == 256 || weight > 0.f) {
                auto v = values[j];
                acc.x += weight * v.x;
                acc.y += weight * v.y;
                acc.z += weight * v.z;
                acc.w += weight * v.w;
            }
        }
    }
    if constexpr (WarpsPerRow == 4) {
        __shared__ float4 temp[4][32];
        temp[group][lane] = acc;
        __syncthreads();
        if (group) { return; }
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            auto v = temp[i][lane];
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
    }
    output[(row * heads + head) * (HeadDim / 4) + col] =
        make_uint2(mtp5_pack_bf16(acc.x, acc.y), mtp5_pack_bf16(acc.z, acc.w));
}
} // namespace flash
#endif

template <int Arch, int kBlockM, int kBlockK, int kLogMaxSplits, bool IsEvenK, bool Varlen, typename Element, typename ElementPartial>
void run_flash_fwd_combine(Flash_fwd_params &params, hggcStream_t stream, bool enable_pdl, int combine_q) {
    using ArchTag = std::conditional_t<Arch >= 90, cutlass::arch::PPU0015, cutlass::arch::PPU0010>;
    using TileShape_MK = cute::Shape<Int<kBlockM>, Int<kBlockK>>;
    using CombineKernel = flash::FlashAttnFwdCombine<TileShape_MK, kLogMaxSplits, 256 /*kNThreads*/, 1 /*AlignmentLSE*/,
                                                     IsEvenK, Varlen, Element, ElementPartial, ArchTag>;

    typename CombineKernel::Arguments args {
        static_cast<ElementPartial const*>(params.oaccum_ptr),
        {!Varlen ? params.seqlen_q : params.total_q, params.dv, params.num_splits, params.h, !Varlen ? params.b : 1},  // shape_O_partial
        {params.oaccum_row_stride, _1{}, params.oaccum_split_stride, params.oaccum_head_stride, !Varlen ? params.oaccum_batch_stride : 0},  // stride_O_partial
        static_cast<float*>(params.softmax_lseaccum_ptr),
        {!Varlen ? params.seqlen_q : params.total_q, params.num_splits, params.h, !Varlen ? params.b : 1},  // shape_LSE_partial
        {_1{}, params.lseaccum_split_stride, params.lseaccum_head_stride, !Varlen ? params.lseaccum_batch_stride : 0},  // stride_LSE_partial
        static_cast<Element*>(params.o_ptr),
        {params.o_row_stride, _1{}, params.o_head_stride, !Varlen ? params.o_batch_stride : 0},  // stride_O
        static_cast<float*>(params.softmax_lse_ptr),
        {_1{}, !Varlen ? params.seqlen_q : params.total_q, !Varlen ? params.h * params.seqlen_q : 0},  // stride_LSE
        params.cu_seqlens_q, params.seqused_q, params.num_splits_dynamic_ptr, params.tile_count_semaphore
    };

    typename CombineKernel::Params kernel_params = CombineKernel::to_underlying_arguments(args);
    int num_blocks_k = cute::ceil_div(params.dv, kBlockK);
    // The caller supplies the range covered by the split plan.
    int num_blocks_m = cute::ceil_div(combine_q * params.h, kBlockM);
    dim3 grid_m(num_blocks_m, num_blocks_k, params.b);
    auto kernel = cutlass::device_kernel<CombineKernel>;
    int smem_size = CombineKernel::SharedStorageSize;
    if (smem_size >= 48 * 1024) {
        CHECK_CUDA(hggcFuncSetAttribute(kernel, hggcFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    }
    // kernel<<<grid_m, CombineKernel::MaxThreadsPerBlock, smem_size, stream>>>(kernel_params);
    cutlass::kernel_launch<CombineKernel>(grid_m, CombineKernel::MaxThreadsPerBlock, smem_size, stream, kernel_params, Arch >= 90 && enable_pdl /*launch_with_pdl*/);
    CHECK_CUDA_KERNEL_LAUNCH();
}

template<typename T, typename Tpartial, int kBlockK>
void run_mha_fwd_combine_(Flash_fwd_params &params, hggcStream_t stream, bool enable_pdl, int combine_q) {
#if defined(USE_PPU) && USE_AIU && defined(FLASHATTENTION_DISABLE_SM90)
    if constexpr (kBlockK == 128 && cute::is_same_v<T, cutlass::bfloat16_t> && cute::is_same_v<Tpartial, float>) {
        if ((bf16_mtp5_single_wave(params) || (bf16_mtp5_wave_budget(params)
             && params.num_splits <= 128 && params.num_splits_dynamic_ptr)) && params.o_head_stride == 256
            && params.o_row_stride == params.h * 256 && reinterpret_cast<uintptr_t>(params.o_ptr) % alignof(uint2) == 0) {
            // Use full rows on the nine-wave plan only when the budget
            // allows five splits per request. Below that, equal lengths
            // benefit from the extra parallelism of two half rows.
            if (params.arch == 89 && params.num_sm == 39 && params.h == 32 && params.h_k == 2
                && params.page_size == 272 && params.total_q == 5 * params.b && params.num_splits <= 64
                && params.b > 2 * params.num_sm && bf16_mtp5_wave_budget(params) >= 5 * params.b) {
                flash::combine_bf16_mtp5_fullrow<<<params.total_q * 16, 64, 0, stream>>>(
                    static_cast<float4 const*>(params.oaccum_ptr), static_cast<float const*>(params.softmax_lseaccum_ptr),
                    static_cast<uint2*>(params.o_ptr), static_cast<float*>(params.softmax_lse_ptr),
                    params.total_q, params.num_splits_dynamic_ptr, params.tile_count_semaphore, params.cu_seqlens_q);
                CHECK_CUDA_KERNEL_LAUNCH();
                return;
            }
            // A long request in a ragged batch can own more than 64
            // partitions. Cover the full capacity without extra scratch.
            auto launch = [&](auto warps, auto limit) {
                constexpr int W = decltype(warps)::value;
                constexpr int N = decltype(limit)::value;
                flash::combine_small_mtp5<W, W == 4 ? 3 : (N == 128 ? 9 : 6), 256, N>
                    <<<dim3(params.total_q * params.h, 2), W * 32, 0, stream>>>(
                        static_cast<float4 const*>(params.oaccum_ptr), static_cast<float const*>(params.softmax_lseaccum_ptr),
                        static_cast<uint2*>(params.o_ptr), static_cast<float*>(params.softmax_lse_ptr),
                        params.total_q, params.h, params.num_splits, params.num_splits_dynamic_ptr,
                        params.tile_count_semaphore, params.cu_seqlens_q);
            };
            if (params.b == 1) { launch(Int<4>{}, Int<64>{}); }
            else if (params.num_splits <= 64) { launch(Int<1>{}, Int<64>{}); }
            else { launch(Int<1>{}, Int<128>{}); }
            CHECK_CUDA_KERNEL_LAUNCH();
            return;
        }
        if (params.is_e4m3 && params.mtp_block_m == 80 && params.num_sm == 39 && params.h_k == 2
            && params.b >= 256 && params.seqlen_k >= 65536
            && int64_t(params.b) * params.seqlen_k >= 32 * 1024 * 1024
            && params.num_splits <= 4 && params.o_head_stride == 128 && params.o_row_stride == 32 * 128
            && reinterpret_cast<uintptr_t>(params.o_ptr) % alignof(uint2) == 0) {
            constexpr int warps = 8;
            flash::combine_large_fp8_mtp5<warps><<<params.total_q * 32 / warps, warps * 32, 0, stream>>>(
                static_cast<float4 const*>(params.oaccum_ptr), static_cast<float const*>(params.softmax_lseaccum_ptr),
                static_cast<uint2*>(params.o_ptr), static_cast<float*>(params.softmax_lse_ptr),
                params.total_q, params.num_splits, params.num_splits_dynamic_ptr,
                params.tile_count_semaphore, params.cu_seqlens_q);
            CHECK_CUDA_KERNEL_LAUNCH();
            return;
        }
        if (small_mtp5_waves(params) && params.num_splits <= 64 && params.o_head_stride == 128
            && (params.b != 1 || (params.total_q == 5 && params.h == 32
                && params.num_splits == small_mtp5_budget(1) && !params.num_splits_dynamic_ptr))
            && params.o_row_stride == params.h * 128 && reinterpret_cast<uintptr_t>(params.o_ptr) % alignof(uint2) == 0) {
            auto launch = [&](auto warps) {
                constexpr int W = decltype(warps)::value;
                flash::combine_small_mtp5<W, W == 4 ? 16 : 8><<<params.total_q * params.h * W / 4, 128, 0, stream>>>(
                    static_cast<float4 const*>(params.oaccum_ptr), static_cast<float const*>(params.softmax_lseaccum_ptr),
                    static_cast<uint2*>(params.o_ptr), static_cast<float*>(params.softmax_lse_ptr),
                    params.total_q, params.h, params.num_splits, params.num_splits_dynamic_ptr,
                    params.tile_count_semaphore, params.cu_seqlens_q);
                CHECK_CUDA_KERNEL_LAUNCH();
            };
            if (params.b == 1) { launch(Int<4>{}); } else { launch(Int<1>{}); }
            return;
        }
    }
#endif
    // We want kBlockM to be as small as possible to maximize parallelism.
    // E.g., if hdim is 64, we want kBlockM to be 16 so that we can use 256 threads, each reading 4 elements (floats).
    static_assert(kBlockK % 32 == 0, "kBlockK must be a multiple of 32");
    static constexpr int kBlockM = kBlockK % 128 == 0 ? 8 : (kBlockK % 64 == 0 ? 16 : 32);
    ARCH_SWITCH(params.arch, Arch, [&] {
        BOOL_SWITCH(params.cu_seqlens_q || params.seqused_q, Varlen, [&] {
            if constexpr (kBlockM >= 16) {  // If kBlockM == 8 then the minimum number of splits is 32.
                if (params.num_splits <= 16) {
                    run_flash_fwd_combine<Arch, kBlockM, kBlockK, 4, false /*IsEvenK*/, Varlen, T, Tpartial>(params, stream, enable_pdl, combine_q);
                    return;
                }
            }
            if (params.num_splits <= 32) {
                run_flash_fwd_combine<Arch, kBlockM, kBlockK, 5, false /*IsEvenK*/, Varlen, T, Tpartial>(params, stream, enable_pdl, combine_q);
            } else if (params.num_splits <= 64) {
                run_flash_fwd_combine<Arch, kBlockM, kBlockK, 6, false /*IsEvenK*/, Varlen, T, Tpartial>(params, stream, enable_pdl, combine_q);
            } else if (params.num_splits <= 128) {
                run_flash_fwd_combine<Arch, kBlockM, kBlockK, 7, false /*IsEvenK*/, Varlen, T, Tpartial>(params, stream, enable_pdl, combine_q);
            } else {
                run_flash_fwd_combine<Arch, kBlockM, kBlockK, 8, false /*IsEvenK*/, Varlen, T, Tpartial>(params, stream, enable_pdl, combine_q);
            }
        });
    });
}
