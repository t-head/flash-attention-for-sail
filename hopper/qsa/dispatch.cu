// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#include "qsa/dispatch.h"
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
#define FLASHATTENTION_QSA_FAST_TU
#endif
// Without a separate FP8 translation unit this file instantiates Group4Prefix below.
#if !defined(FLASHATTENTION_QSA_FP8) && FLASHATTENTION_ENABLE_DECOUPLED
#define FLASHATTENTION_QSA_GROUP4_FAST
#endif
#include "flash_fwd_launch_template.h"
#include "qsa/union_fwd_sm89.cuh"

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && USE_AIU && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) && !defined(FLASHATTENTION_DISABLE_PAGEDKV) && !defined(FLASHATTENTION_DISABLE_PACKGQA) && !defined(FA3_HLLM_BUILD)


namespace qsa {
// The defaults describe GQA8. Each named configuration changes only its tuning
// choices; eligibility and automatic SplitKV selection remain in dispatch.h/API.
struct Gqa8 : flash::QsaConfig {
    static constexpr int Group = 8, M = 16, N = 16, Warps = 1, Stages = 1;
    static constexpr int RowBytes = 128, KVStride = 512;
    static constexpr bool QRegs = true, TsmQ = true, TsmKV = false, FixedGroup = true;
    static constexpr bool DirectIndex = false, SingleTile = false;
};
struct Gqa8Direct : Gqa8 {
    static constexpr bool DirectIndex = true, SingleTile = true;
};
struct Gqa8Varlen : Gqa8Direct { static constexpr bool SingleTile = false; };
// Runtime stride lets GQA8/12/16 share the existing stride-512 instances.
struct GqaSharedDirect : Gqa8Direct {
    static constexpr int KVStride = 0;
    static constexpr bool FixedGroup = false, DirectGroupIndex = true;
};
// Group adjacent queries by KV head.
struct GqaSharedQueryFirst : GqaSharedDirect { static constexpr bool QueryFirst = true; };
// Share query-first instances across stride-256 and runtime-stride requests.
using GqaSharedDirect256 = GqaSharedQueryFirst;
struct GqaSharedVarlen512 : GqaSharedDirect { static constexpr bool SingleTile = false; };
struct GqaSharedWarpN : GqaSharedDirect {
    static constexpr int Warps = 4, Stages = 2;
    static constexpr bool QRegs = false;
};
// Single-query decode can share a noncausal instance across groups 3, 6, and 12.
struct GqaSharedWarpNShort : GqaSharedWarpN { static constexpr int Stages = 1, KVStride = 256; };
struct Sm80WarpN : GqaSharedWarpNShort {
    static constexpr int KVStride = 0;
    static constexpr bool QRegs = true, TsmQ = false;
};
struct Sm80WarpN2 : Sm80WarpN { static constexpr int Warps = 2; };
struct Sm80WarpN1 : Sm80WarpN2 {
    static constexpr int Warps = 1, PrefetchB = 2;
    static constexpr bool NativeK = true, ReuseTokenIndices = true;
};
struct Sm80WideN32 : Sm80WarpN1 {
    static constexpr int Warps = 2, N = 32, PrefetchB = 1;
    static constexpr bool TsmKV = true, CacheKVInL1 = true;
};
struct Sm80WideN32Late : Sm80WideN32 {
    static constexpr bool CacheKVInL1 = false;
    static constexpr bool AdaptiveVWait = true;
};
struct Sm80WarpN1M8 : Sm80WarpN1 {
    static constexpr int M = 8, PrefetchB = 1;
    static constexpr bool NativeK = false, ReuseTokenIndices = false;
};
struct Sm80WarpNM8 : Sm80WarpN2 {
    static constexpr int M = 8;
    static constexpr bool NativeK = true, ReuseTokenIndices = true;
};
struct Gqa3Direct : Gqa8Direct { static constexpr int Group = 3, KVStride = 256; };
struct Gqa3WarpN : Gqa3Direct {
    static constexpr int Warps = 4;
    static constexpr int Stages = 2;
    static constexpr bool QRegs = false;
};
struct Gqa3WarpNShort : Gqa3WarpN { static constexpr int Stages = 1; };
struct Gqa3WarpNQueryFirst : Gqa3WarpNShort { static constexpr bool QueryFirst = true; };
struct Gqa12WarpN512 : Gqa8Direct {
    static constexpr int Group = 12, Warps = 4, Stages = 1, KVStride = 512;
    static constexpr bool QRegs = false;
};
struct Gqa8Wide : Gqa8Varlen { static constexpr int RowBytes = 512; };
struct Gqa32N16 : Gqa8 {
    static constexpr int Group = 32, M = 32, Warps = 2, RowBytes = 256;
    static constexpr bool TsmKV = true;
};
struct Gqa32N32 : Gqa32N16 { static constexpr int N = 32; };
struct Gqa32Single : Gqa32N16 { static constexpr bool SingleTile = true; };
struct Gqa32Batched : Gqa32N32 {
    static constexpr int RowBytes = 128;
    static constexpr bool FixedGroup = false, QRegs = false;
};
struct Partial : Gqa32N16 {
    static constexpr int RowBytes = 128;
    static constexpr bool FixedGroup = false;
};
struct PartialSingle : Partial { static constexpr bool SingleTile = true; };

// Cache occupancy for direct QSA loads. The device is refreshed
// on every launch; this cache never interposes the runtime used by other kernels.
struct OccupancyEntry {
    int device = -1;
    const void* function = nullptr;
    int block = 0;
    size_t smem = 0;
    unsigned flags = 0;
    int blocks = 0;
};
hggcError_t cached_occupancy(int device, int* result, const void* function, int block,
                           size_t smem, unsigned flags) {
    static thread_local OccupancyEntry entries[8];
    static thread_local unsigned replacement = 0;
    for (const auto& e : entries) {
        if (e.device == device && e.function == function && e.block == block
            && e.smem == smem && e.flags == flags && e.blocks > 0) {
            *result = e.blocks;
            return hggcSuccess;
        }
    }
    const auto status = hggcOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
        result, function, block, smem, flags);
    if (status == hggcSuccess && *result > 0) {
        entries[replacement++ % 8] = {device, function, block, smem, flags, *result};
    }
    return status;
}

template<class Config, bool Split, bool Causal=true, int Arch=89>
void launch(Flash_fwd_params& p, hggcStream_t stream) {
    run_flash_fwd<Arch, 256, 256, 1, cutlass::bfloat16_t, cutlass::bfloat16_t,
        Causal, false, false, true, true, false, 16, false, false,
        true, Split, false, false, false, false, true, Config>(p, stream);
}
template<class Config>
void launch(Flash_fwd_params& p, hggcStream_t stream) {
    if (p.num_splits > 1) { launch<Config, true>(p, stream); }
    else { launch<Config, false>(p, stream); }
}

// Each CTA merges a 64-element output slice of one query head. Its warps
// read different SplitKV partitions, exposing parallelism in short decode.
template<int FixedSplits, int Warps, bool PrefetchOutput=false>
__global__ void decode_combine_kernel(Flash_fwd_params p) {
    constexpr int DimTile = 64;
    constexpr int ValuesPerLane = DimTile / 32;
    static_assert(!PrefetchOutput || (FixedSplits == 128 && Warps == 16)
                  || (FixedSplits == 64 && Warps == 8));
    constexpr int PrefetchIters = PrefetchOutput ? (FixedSplits - 1) / (Warps - 1) : 8;
    __shared__ float weights[128];
    __shared__ float partial[Warps][DimTile];

    int const lane = threadIdx.x & 31;
    int const warp = threadIdx.x >> 5;
    int const row = blockIdx.x;
    int const head = blockIdx.y;
    int const num_splits = FixedSplits > 0 ? FixedSplits :
        (p.num_splits_dynamic_ptr ? p.num_splits_dynamic_ptr[row] : p.num_splits);
    auto const* lse = static_cast<float const*>(p.softmax_lseaccum_ptr);
    auto const* oaccum = static_cast<float const*>(p.oaccum_ptr);

    // Warp 0 normalizes the split weights while the other warps fetch their
    // full rounds of O partials. Remaining splits are read after the CTA barrier.
    float prefetched[PrefetchIters][ValuesPerLane];
    if constexpr (PrefetchOutput) {
        if (warp != 0) {
            #pragma unroll
            for (int j = 0; j < PrefetchIters; ++j) {
                int const split = warp - 1 + j * (Warps - 1);
                auto const* src = oaccum + int64_t(split) * p.oaccum_split_stride
                    + int64_t(head) * p.oaccum_head_stride + int64_t(row) * p.oaccum_row_stride
                    + int64_t(blockIdx.z) * DimTile;
                #pragma unroll
                for (int i = 0; i < ValuesPerLane; ++i) {
                    prefetched[j][i] = src[lane * ValuesPerLane + i];
                }
            }
        }
    }

    // The first warp computes the normalized split weights once per head.
    if (warp == 0) {
        float lse_values[4];
        float lse_max = -INFINITY;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int const split = lane + i * 32;
            lse_values[i] = split < num_splits
                ? lse[int64_t(split) * p.lseaccum_split_stride + int64_t(head) * p.lseaccum_head_stride + row]
                : -INFINITY;
            lse_max = fmaxf(lse_max, lse_values[i]);
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            lse_max = fmaxf(lse_max, __shfl_down_sync(0xffffffff, lse_max, offset));
        }
        lse_max = __shfl_sync(0xffffffff, lse_max, 0);
        float weight_values[4];
        float weight_sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            weight_values[i] = lse_values[i] == -INFINITY ? 0.f : expf(lse_values[i] - lse_max);
            weight_sum += weight_values[i];
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            weight_sum += __shfl_down_sync(0xffffffff, weight_sum, offset);
        }
        weight_sum = __shfl_sync(0xffffffff, weight_sum, 0);
        float const inv_sum = weight_sum > 0.f ? 1.f / weight_sum : 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int const split = lane + i * 32;
            if (split < num_splits) { weights[split] = weight_values[i] * inv_sum; }
        }
        if (lane == 0 && blockIdx.z == 0) {
            static_cast<float*>(p.softmax_lse_ptr)[int64_t(head) * p.total_q + row] =
                weight_sum > 0.f ? lse_max + logf(weight_sum) : -INFINITY;
        }
    }
    __syncthreads();

    float accum[ValuesPerLane] = {};
    if constexpr (PrefetchOutput) {
        if (warp != 0) {
            #pragma unroll
            for (int j = 0; j < PrefetchIters; ++j) {
                int const split = warp - 1 + j * (Warps - 1);
                float const weight = weights[split];
                if (weight > 0.f) {
                    #pragma unroll
                    for (int i = 0; i < ValuesPerLane; ++i) {
                        accum[i] = fmaf(weight, prefetched[j][i], accum[i]);
                    }
                }
            }
            #pragma unroll 2
            for (int j = PrefetchIters; j < PrefetchIters + 1; ++j) {
                int const split = warp - 1 + j * (Warps - 1);
                if (split < num_splits) {
                    float const weight = weights[split];
                    if (weight > 0.f) {
                        auto const* src = oaccum + int64_t(split) * p.oaccum_split_stride
                            + int64_t(head) * p.oaccum_head_stride + int64_t(row) * p.oaccum_row_stride
                            + int64_t(blockIdx.z) * DimTile;
                        #pragma unroll
                        for (int i = 0; i < ValuesPerLane; ++i) {
                            accum[i] = fmaf(weight, src[lane * ValuesPerLane + i], accum[i]);
                        }
                    }
                }
            }
        }
    } else {
        #pragma unroll 4
        for (int split = warp; split < num_splits; split += Warps) {
            float const weight = weights[split];
            if (weight > 0.f) {
                auto const* src = oaccum + int64_t(split) * p.oaccum_split_stride
                    + int64_t(head) * p.oaccum_head_stride + int64_t(row) * p.oaccum_row_stride
                    + int64_t(blockIdx.z) * DimTile;
                #pragma unroll
                for (int i = 0; i < ValuesPerLane; ++i) {
                    accum[i] = fmaf(weight, src[lane * ValuesPerLane + i], accum[i]);
                }
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < ValuesPerLane; ++i) { partial[warp][lane * ValuesPerLane + i] = accum[i]; }
    __syncthreads();
    if (warp == 0) {
        auto* output = static_cast<cutlass::bfloat16_t*>(p.o_ptr)
            + int64_t(row) * p.o_row_stride + int64_t(head) * p.o_head_stride
            + int64_t(blockIdx.z) * DimTile;
        #pragma unroll
        for (int i = 0; i < ValuesPerLane; ++i) {
            int const d = lane * ValuesPerLane + i;
            float value = 0.f;
            #pragma unroll
            for (int w = 0; w < Warps; ++w) { value += partial[w][d]; }
            output[d] = cutlass::bfloat16_t(value);
        }
    }
}

__device__ __forceinline__ unsigned pack16(float x, float y) {
    auto p = __floats2bfloat162_rn(x, y);
    static_assert(sizeof(p) == sizeof(unsigned));
    unsigned bits;
    __builtin_memcpy(&bits, &p, sizeof(bits));
    return bits;
}

// One warp per output row. Empty splits have no initialized partial output.
__global__ void combine_rows(float const* partial, float const* lse, uint2* output,
                             float* final_lse, int rows, int heads, int splits, int* semaphore) {
    if (semaphore && !blockIdx.x && !threadIdx.x) *semaphore = 0;
    int const idx = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int const lane = threadIdx.x % 32;
    int const stride = rows * heads;
    if (idx >= stride) return;
    float4 acc[2]{};
    constexpr int Splits = 8;
    float4 values[Splits][2];
    float weights[Splits];
    float peak = -INFINITY;
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        if (s >= splits) { weights[s] = -INFINITY; continue; }
        int const i = idx + s * stride;
        weights[s] = __ldg(lse + i);
        peak = fmaxf(peak, weights[s]);
        if (weights[s] == -INFINITY) continue;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            values[s][j] = __ldg(reinterpret_cast<float4 const*>(partial) + i * 64 + lane + j * 32);
    }
    float sum = 0.f;
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        weights[s] = weights[s] == -INFINITY ? 0.f : expf(weights[s] - peak);
        sum += weights[s];
    }
    // Normalize first so that finite partials cannot overflow an unscaled sum.
    float const inv = sum > 0.f ? 1.f / sum : 0.f;
    #pragma unroll
    for (int s = 0; s < Splits; ++s) {
        float const w = weights[s] * inv;
        if (w > 0.f) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                auto v = values[s][j];
                acc[j].x += w * v.x; acc[j].y += w * v.y;
                acc[j].z += w * v.z; acc[j].w += w * v.w;
            }
        }
    }
    if (!lane) final_lse[idx] = sum > 0.f ? peak + logf(sum) : -INFINITY;
    int const dst = (idx % rows) * heads + idx / rows;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        auto v = acc[j];
        output[dst * 64 + lane + j * 32] = make_uint2(pack16(v.x, v.y), pack16(v.z, v.w));
    }
}
}  // namespace qsa

bool run_qsa_decode_combine(Flash_fwd_params const& p, hggcStream_t stream) {
    if (p.d != 256 || p.dv != 256 || p.num_splits <= 1 || p.num_splits > 128
        || p.o_head_stride != 256 || p.oaccum_row_stride != 256) { return false; }

    int64_t const work = int64_t(p.total_q) * p.h;
    bool const fp8_decode = p.is_e4m3 && p.is_bf16 && p.arch == 89 && qsa_fp8_config_supported(p)
        && p.seqlen_q == 1 && p.total_q == p.b && p.b > 0 && p.b <= 65535 && p.h <= 65535
        && !p.seqused_q && (work <= 256 || p.num_splits >= 16);
    // Merge independent query/head rows only when they fill the device.
    bool const row_parallel = p.arch == 89 && p.seqlen_q == 1 && p.total_q == p.b
        && p.is_bf16 && !p.is_fp32
        && p.cu_seqlens_q && !p.seqused_q && !p.num_splits_dynamic_ptr
        && p.num_splits >= 2 && work >= p.num_sm
        && (p.is_e4m3
            ? (!fp8_decode && qsa_fp8_config_supported(p) && p.num_splits <= 8)
            : (p.num_splits <= 4 || (qsa_batched_gather(p) && p.num_splits == 8)))
        && work <= INT32_MAX / (64 * p.num_splits) && !(uintptr_t(p.o_ptr) & 7)
        && p.o_row_stride == p.h * 256
        && p.lseaccum_head_stride == p.total_q && p.lseaccum_split_stride == work
        && p.oaccum_head_stride == p.total_q * 256LL
        && p.oaccum_split_stride == work * 256;
    bool const small_decode_2048 = qsa_small_decode_2048(p);
    bool const tiny_grid = small_decode_2048 && qsa_sm89_uses_single_tile(p)
        && work <= 64 && p.num_splits <= 64
        && !p.seqused_q && !p.num_splits_dynamic_ptr && !p.tile_count_semaphore;
    bool const group12_small = p.h == 12 * p.h_k
        && ((p.b <= 6 && p.h_k == 1 && p.k_row_stride == 256)
            || (p.b <= 2 && p.h_k == 2 && p.k_row_stride == 512))
        && p.k_row_stride == p.v_row_stride
        && small_decode_2048
        && (p.num_splits == 32 || p.num_splits == 64);
    bool const head_parallel = qsa_config_supported(p) && p.seqlen_q == 1 && p.total_q == p.b && p.b <= 16
        && (tiny_grid || group12_small || (p.h_k == 1 && (p.h == 3 || p.h == 6)));
    if (!fp8_decode && !row_parallel && !head_parallel) { return false; }

    dim3 grid(p.total_q, p.h, 256 / 64);
    if (row_parallel) {
        constexpr int rows = 4;
        qsa::combine_rows<<<(work + rows - 1) / rows, rows * 32, 0, stream>>>(
            static_cast<float const*>(p.oaccum_ptr), static_cast<float const*>(p.softmax_lseaccum_ptr),
            static_cast<uint2*>(p.o_ptr), static_cast<float*>(p.softmax_lse_ptr),
            p.total_q, p.h, p.num_splits, p.tile_count_semaphore);
    } else if (p.num_splits_dynamic_ptr == nullptr && p.num_splits == 128) {
        qsa::decode_combine_kernel<128, 16, true><<<grid, 512, 0, stream>>>(p);
    } else if (p.num_splits_dynamic_ptr == nullptr && p.num_splits == 64) {
        qsa::decode_combine_kernel<64, 8, true><<<grid, 256, 0, stream>>>(p);
    } else if (!p.is_e4m3 && !p.num_splits_dynamic_ptr && p.num_splits == 32) {
        qsa::decode_combine_kernel<32, 4><<<grid, 128, 0, stream>>>(p);
    } else if (p.num_splits >= 64) {
        qsa::decode_combine_kernel<0, 8><<<grid, 256, 0, stream>>>(p);
    } else {
        qsa::decode_combine_kernel<0, 4><<<grid, 128, 0, stream>>>(p);
    }
    CHECK_CUDA_KERNEL_LAUNCH();
    return true;
}

bool run_qsa_sm80_n32_head(Flash_fwd_params& p, hggcStream_t stream) {
    qsa::launch<qsa::Sm80WideN32, false, false, 80>(p, stream);
    return true;
}

bool run_qsa(Flash_fwd_params &p, hggcStream_t stream) {
    using namespace qsa;
#ifdef FLASHATTENTION_QSA_FP8
    if (qsa_fp8_config_supported(p) && p.pack_gqa) {
        return run_qsa_fp8(p, stream);
    }
#endif
    if (!qsa_config_supported(p)) { return false; }
    if (p.arch == 80) {
        if (p.num_splits <= 1 && qsa_small_decode_2048(p) && p.h <= 16 * p.h_k) {
            int64_t const work = int64_t(p.b) * p.h_k;
            int64_t const cache_tokens = int64_t(p.num_pages) * p.page_size;
            int64_t const rows = p.b;
            // Keep N16 in the density band where short-context prefill favors it.
            bool const dense_wide = work >= 2048 && cache_tokens >= rows
                && (4 * cache_tokens <= 5 * rows || 16 * cache_tokens >= 23 * rows);
            int const max_cache_per_row = p.h_k <= 2 && rows >= 512 && rows <= 1024 ? 8192 : 2048;
            bool const regular_wide = (dense_wide || (work >= 512 && cache_tokens >= 2 * rows))
                && cache_tokens < max_cache_per_row * rows;
            bool const medium_decode_wide = p.h == 64 && p.h_k == 4 && p.b >= 80 && p.b <= 96
                && cache_tokens >= 16384 * rows && cache_tokens < 32768 * rows;
            if (p.h >= 16 && qsa_sm80_uses_single_tile(p)
                && (regular_wide || medium_decode_wide || (p.qsa_any_fallback_ptr && work >= 512))) {
                // Small four-KV-head grids benefit from overlapping V latency
                // in this cache-density range.
                if (p.h_k == 4 && work <= 1024
                    && cache_tokens >= int64_t(p.b) * 1536
                    && cache_tokens < int64_t(p.b) * 1792) {
                    launch<Sm80WideN32Late, false, false, 80>(p, stream);
                } else {
                    launch<Sm80WideN32, false, false, 80>(p, stream);
                }
                return true;
            }
            // The existing split kernel stores final O/LSE directly at S=1.
            if (p.h == 8 && qsa_sm80_uses_single_tile(p)
                && !(p.total_q >= 8192 && int64_t(p.num_pages) * p.page_size <= 65536)) {
                launch<Sm80WarpNM8, true, true, 80>(p, stream);
            } else if (p.h <= 8 * p.h_k) { launch<Sm80WarpN1M8, false, false, 80>(p, stream); }
            else { launch<Sm80WarpN1, false, false, 80>(p, stream); }
            return true;
        }
        // Reuse the existing two-warp split kernels for GQA8/16.
        if (p.num_splits > 1 && qsa_sm80_uses_single_tile(p)) {
            if (p.h == 8) { launch<Sm80WarpNM8, true, true, 80>(p, stream); }
            else { launch<Sm80WarpN2, true, true, 80>(p, stream); }
            return true;
        }
        if (p.num_splits <= 1 || int64_t(p.b) * p.h_k > 16 || !qsa_small_decode_2048(p)
            || (p.h != 3 * p.h_k && p.h != 6 * p.h_k && p.h != 12 * p.h_k)
            || (p.k_row_stride != 256 && p.k_row_stride != 512)
            || p.k_row_stride != p.v_row_stride) { return false; }
        if (p.h != 12 * p.h_k) {
            launch<Sm80WarpNM8, true, true, 80>(p, stream);
        } else if (p.b == 1 && p.h_k == 1) {
            launch<Sm80WarpN, true, true, 80>(p, stream);
        } else {
            launch<Sm80WarpN2, true, true, 80>(p, stream);
        }
        return true;
    }
    if (p.num_splits > 1 && !p.qsa_any_fallback_ptr && qsa_batched_gather(p)) {
        launch<GqaSharedDirect, true>(p, stream);
        return true;
    }
    if (p.num_splits == 1 && qsa_sm89_small_cache_wave(p)) {
        if (p.h_k == 1) { launch<GqaSharedWarpNShort, true, false>(p, stream); }
        else { launch<GqaSharedWarpN, true>(p, stream); }
        return true;
    }
    // Reuse the single-tile query-first kernel for uniform union fallback rows.
    if (p.qsa_any_fallback_ptr && p.seqused_q && p.num_splits == 1 && p.h <= 16 * p.h_k
            && p.k_row_stride == p.v_row_stride && p.total_q == int64_t(p.b) * p.seqlen_q
            && p.b <= 65535 && p.h_k <= 65535) {
        launch<GqaSharedQueryFirst, false>(p, stream);
        return true;
    }
    if (!p.qsa_any_fallback_ptr && qsa_sm89_uses_single_tile(p)) {
        if (p.num_splits > 1 && qsa_sm89_large_decode(p)) {
            launch<GqaSharedWarpN, true>(p, stream);
            return true;
        }
        // Q1's selected list is already causal. Reuse the existing four-warp
        // instance while its CTAs fit in one wave (six resident CTAs per CU).
        if (p.h_k == 1 && p.k_row_stride == 256 && p.num_splits > 1
            && int64_t(p.total_q) * p.h <= 64
            && int64_t(p.total_q) * p.num_splits <= int64_t(p.num_sm) * 6
            && qsa_small_decode_2048(p) && !p.seqused_q
            && !p.num_splits_dynamic_ptr && !p.tile_count_semaphore) {
            launch<GqaSharedWarpNShort, true, false>(p, stream);
            return true;
        }
        bool const query_first = p.num_splits <= 1
            && (p.total_q >= 512 || (int64_t(p.total_q) * p.h_k >= 512
                && int64_t(p.num_pages) * p.page_size >= 512));
        if (query_first) { launch<GqaSharedQueryFirst, false>(p, stream); }
        else if (p.k_row_stride == 256 || (p.h == 32 && p.h_k == 2 && p.num_splits > 1)) {
            launch<GqaSharedQueryFirst>(p, stream);
        }
        else { launch<GqaSharedDirect>(p, stream); }
        return true;
    }
    const bool split = p.num_splits > 1;
    const bool uniform_q = p.total_q == int64_t(p.b) * p.seqlen_q;
    const bool direct_grid = uniform_q && !p.qsa_any_fallback_ptr && p.b <= 65535
        && int64_t(p.h_k) * p.num_splits <= 65535;
    const bool small_decode_2048 = qsa_small_decode_2048(p);
    if (p.h == 3 * p.h_k && p.k_row_stride == 256 && p.v_row_stride == 256) {
        if (direct_grid && split && p.b <= 7 && small_decode_2048) {
            // Nearby query CTAs improve shared-KV reuse in short MTP groups.
            if (p.b >= 3 && p.b <= 6) { launch<Gqa3WarpNQueryFirst, true>(p, stream); }
            else if (p.b == 2) { launch<GqaSharedWarpNShort, true, false>(p, stream); }
            else { launch<GqaSharedWarpN, true>(p, stream); }
        } else if (direct_grid) { launch<GqaSharedDirect256>(p, stream); }
        else { launch<GqaSharedVarlen512>(p, stream); }
        return true;
    }
    if (p.h == 6 * p.h_k && p.k_row_stride == 256 && p.v_row_stride == 256) {
        // A single right-aligned query sees every selected KV position; the
        // length and topk-width masks still handle the tail.
        if (direct_grid && split && p.b <= 2 && small_decode_2048) {
            launch<GqaSharedWarpNShort, true, false>(p, stream);
        } else if (direct_grid) { launch<GqaSharedDirect256>(p, stream); }
        else { launch<GqaSharedVarlen512>(p, stream); }
        return true;
    }
    if (p.h == 12 * p.h_k && p.k_row_stride == p.v_row_stride) {
        if (p.k_row_stride == 256) {
            if (direct_grid && split && p.b <= 4 && small_decode_2048) {
                if (p.b >= 2 && p.b <= 3) { launch<GqaSharedWarpNShort, true, false>(p, stream); }
                else { launch<GqaSharedWarpN, true>(p, stream); }
            } else if (direct_grid) { launch<GqaSharedDirect256>(p, stream); }
            else { launch<GqaSharedVarlen512>(p, stream); }
            return true;
        }
        if (p.k_row_stride == 512) {
            if (direct_grid && split && p.b <= 2 && p.h_k == 2
                && small_decode_2048) {
                launch<Gqa12WarpN512, true>(p, stream);
            } else if (direct_grid && !split && p.total_q >= 512 && p.h_k == 2
                       && small_decode_2048
                       // Interleave heads for small batches over large caches.
                       && (p.total_q >= 4096 || int64_t(p.num_pages) * p.page_size < 16384)) {
                launch<GqaSharedQueryFirst, false>(p, stream);
            } else if (direct_grid) { launch<GqaSharedDirect>(p, stream); }
            else { launch<GqaSharedVarlen512>(p, stream); }
            return true;
        }
    }
    if (p.h == 8 * p.h_k) {
        if (p.k_row_stride != 512 || p.v_row_stride != 512) {
            launch<GqaSharedVarlen512>(p, stream);
        } else if (qsa_uses_long_pipeline(p)) {
            launch<GqaSharedDirect, true>(p, stream);
        } else if (qsa_uses_small_wide_tile(p)) {
            launch<GqaSharedDirect>(p, stream);
        } else if (uniform_q && p.seqlen_k >= 2048) {
            launch<Gqa8Wide>(p, stream);
        } else if (p.seqlen_k >= 2048) {
            launch<GqaSharedVarlen512>(p, stream);
        } else {
            launch<GqaSharedDirect>(p, stream);
        }
        return true;
    }
    if (p.h == 16 * p.h_k && p.k_row_stride == p.v_row_stride) {
        launch<GqaSharedVarlen512>(p, stream);
        return true;
    }
    if (p.h > 16 * p.h_k && p.h < 32 * p.h_k) {
        if (qsa_uses_single_tile(p)) { launch<PartialSingle>(p, stream); }
        else { launch<Partial>(p, stream); }
        return true;
    }
    if (p.h != 32 * p.h_k) { return false; }
    if (qsa_gqa32_uses_single_tile(p)) {
        launch<Gqa32Single>(p, stream);
    } else if (p.seqlen_q <= 128 && int64_t(p.b) * p.seqlen_q >= 256 && p.seqlen_k > 128) {
        if (split || p.use_kblockm_16 || p.use_kblockm_128) { return false; }
        launch<Gqa32Batched, false>(p, stream);
    } else {
        launch<Gqa32N32>(p, stream);
    }
    return true;
}

bool run_qsa_union_supported(Flash_fwd_params const& p) {
#if FLASHATTENTION_ENABLE_DECOUPLED
    bool const is_fp8 = p.is_e4m3;
    bool const dtype_ok = p.is_bf16
#ifdef FLASHATTENTION_QSA_FP8
        || is_fp8
#endif
        ;
    int const elem_bytes = is_fp8 ? 1 : 2;
    int const align_elems = is_fp8 ? 16 : 8;
    return (p.arch == 89 || (p.arch == 80 && !is_fp8)) && p.is_qsa && dtype_ok
        && p.d == 256 && p.dv == 256 && p.h_k > 0 && p.h > 0
        && p.h % p.h_k == 0 && p.h / p.h_k <= 32 && p.h_k <= 65535 && p.pack_gqa
        && ((p.seqlen_q == 1 && p.b == p.total_q) || (p.seqlen_q > 1 && p.b < p.total_q))
        && p.total_q >= 64 && int64_t(p.total_q) * (p.h / p.h_k) >= (is_fp8 ? 192 : 768)
        && (p.arch != 80 || p.seqlen_q > 1 || (p.total_q >= 256 && int64_t(p.total_q) * (p.h / p.h_k) >= 4096))
        && p.seqlen_k >= 64 && p.seqlen_k <= 8192 && p.num_splits == 1
        && !(p.seqlen_k <= 512 && p.h == 16 * p.h_k && !qsa_pipeline::short_dense_work(p.total_q, p.h, p.h_k))
        && p.is_causal && !p.is_local && !p.attention_chunk && p.softcap == 0.f && p.scale_softmax > 0.f
        && !p.qsa_allow_aiu && p.cu_seqlens_q && p.seqused_k && p.page_table
        && !p.seqused_q && !p.cu_seqlens_k && !p.knew_ptr && !p.vnew_ptr && !p.seqlens_rotary
        && !p.qv_ptr && !p.rotary_cos_ptr && !p.rotary_sin_ptr && !p.s_aux_ptr
        && !p.leftpad_k && !p.kv_batch_idx
        && p.page_size > 0 && p.num_pages > 0 && p.v_dim_stride == 1
        && 2LL * ((p.seqlen_k + 63) / 64 * 64) * p.h_k * 256LL * elem_bytes <= (256LL << 20)
        && p.k_batch_stride % align_elems == 0 && p.k_row_stride % align_elems == 0 && p.k_head_stride % align_elems == 0
        && p.v_batch_stride % align_elems == 0 && p.v_row_stride % align_elems == 0 && p.v_head_stride % align_elems == 0;
#else
    return false;
#endif
}


#else
bool run_qsa_union_supported(Flash_fwd_params const&) { return false; }
bool run_qsa(Flash_fwd_params&, hggcStream_t) { return false; }
bool run_qsa_sm80_n32_head(Flash_fwd_params&, hggcStream_t) { return false; }
bool run_qsa_decode_combine(Flash_fwd_params const&, hggcStream_t) { return false; }
#endif

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA) && !defined(FLASHATTENTION_QSA_FP8)
#include "fp8.cu"
#endif
