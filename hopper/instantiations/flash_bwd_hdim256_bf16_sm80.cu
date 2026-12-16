// Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
// Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
// Splitting the different template instantiations to different files to speed up compilation.
// This file is auto-generated. See "generate_kernels.py"

#define FLASHATTENTION_BWD_HDIM256
#include "flash_bwd_launch_template.h"

#ifdef FLASHATTENTION_D256_BWD
using flash::d256_bwd::run_mha_bwd_hdim256;
using flash::d256_bwd::run_flash_bwd;
#endif

#ifndef FLASHATTENTION_DISABLE_SM8x
#ifndef FLASHATTENTION_DISABLE_HDIM256
template<>
void run_mha_bwd_<80, cutlass::bfloat16_t, 256, false>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<80, cutlass::bfloat16_t, false>(params, stream);
}
template<>
void run_mha_bwd_<89, cutlass::bfloat16_t, 256, false>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<89, cutlass::bfloat16_t, false>(params, stream);
}
#ifndef FLASHATTENTION_DISABLE_SM86
template<>
void run_mha_bwd_<86, cutlass::bfloat16_t, 256, false>(Flash_bwd_params &params, hggcStream_t stream) {
    run_mha_bwd_hdim256<86, cutlass::bfloat16_t, false>(params, stream);
}
#endif
#endif
#endif

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
// The FP32 planes are laid out contiguously, and each thread owns one vector.
static __global__ void reduce_d256_ordered_partials(
        float4* destination, float4 const* source, int vectors, int parts, bool accumulate,
        int const* cu_seqlens_q) {
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= vectors || (cu_seqlens_q && __ld_smem(cu_seqlens_q + 1) == __ld_smem(cu_seqlens_q))) { return; }
    int const group = blockIdx.y;
    float4 const* input = source + int64_t(group) * vectors * parts;
    float4 sum = accumulate ? destination[int64_t(group) * vectors + i] : input[i];
    for (int part = accumulate ? 0 : 1; part < parts; ++part) {
        float4 const value = input[int64_t(part) * vectors + i];
        sum.x += value.x;
        sum.y += value.y;
        sum.z += value.z;
        sum.w += value.w;
    }
    destination[int64_t(group) * vectors + i] = sum;
}


void launch_d256_ordered_sum(float* destination, float const* source,
                             int elements, int groups, int parts, hggcStream_t stream, bool accumulate,
                             int const* cu_seqlens_q) {
    int const vectors = elements / 4;
    constexpr int threads = 256;
    dim3 const grid(cutlass::ceil_div(vectors, threads), groups);
    reduce_d256_ordered_partials<<<grid, threads, 0, stream>>>(
        reinterpret_cast<float4*>(destination), reinterpret_cast<float4 const*>(source),
        vectors, parts, accumulate, cu_seqlens_q);
    CHECK_CUDA_KERNEL_LAUNCH();
}

// A full-window K tile visits every Q tile. A causal tile n only visits
// m_tiles - 2 * n Q tiles. Both costs include the dK/dV epilogue.
static __host__ __device__ int64_t d256_packed_tile_work(int m_tiles, int n_tiles, bool causal, int first_m = 0) {
    int64_t const work = int64_t(n_tiles) * (int64_t(m_tiles) + (causal ? 5 - n_tiles : 4));
    // Account for Q tiles before this stripe that causal masking would otherwise visit.
    int const prefix = std::min(n_tiles, first_m / 2);
    return work - int64_t(prefix) * (first_m - prefix + 1);
}

static __host__ __device__ int d256_packed_cut(int m_tiles, int lo, int hi, int64_t work, bool causal, int first_m = 0) {
    if (!causal) {
        int const n = (work + m_tiles + 3) / (m_tiles + 4);
        return n < lo ? lo : (n > hi ? hi : n);
    }
    while (lo < hi) {
        int const mid = lo + (hi - lo) / 2;
        if (d256_packed_tile_work(m_tiles, mid, true, first_m) < work) { lo = mid + 1; }
        else { hi = mid; }
    }
    return lo;
}

int64_t d256_packed_dq_workspace_rows(int total_q, int max_q, int batches, int heads, int ctas, bool causal) {
    constexpr int block_m = 64, block_n = 128;
    int const max_m = cute::ceil_div(max_q, block_m);
    int const max_n = cute::ceil_div(max_q, block_n);
    int const groups = batches * heads;
    if (total_q == int64_t(batches) * max_q) {
        // All lengths are known. Count the active Q rows at the same cuts as the device plan.
        int64_t const group_work = d256_packed_tile_work(max_m, max_n, causal);
        int64_t tiles = int64_t(groups) * max_m;
        for (int cta = 1; cta < ctas; ++cta) {
            int64_t const work = (group_work * groups * cta / ctas) % group_work;
            if (work == 0) { continue; }
            int const n = d256_packed_cut(max_m, 1, max_n, work, causal);
            if (n < max_n) { tiles += causal ? max_m - 2 * n : max_m; }
        }
        return tiles * block_m;
    }

    int64_t const min_m_sum = cute::ceil_div(total_q, block_m);
    int64_t const max_m_sum = std::min(min_m_sum + batches - 1, int64_t(batches) * max_m);
    if (!causal) {
        // Each interior CTA boundary adds at most one full-height Q plane.
        return (max_m_sum * heads + int64_t(ctas - 1) * max_m) * block_m;
    }
    // A causal group of height m costs at least m * (m + 10) / 4. Convexity bounds
    // the total work and therefore the spacing of successive cuts.
    int64_t const min_spacing = heads * min_m_sum * (min_m_sum + 10 * batches) / (4 * batches) / ctas;
    int skipped_rows[D256PackedBwdPlan::MaxCtas - 1];
    for (int cut = 0; cut < ctas - 1; ++cut) {
        // Using the largest height bounds how early the cut can be in any group.
        skipped_rows[cut] = 2 * d256_packed_cut(max_m, 1, max_n, cut * min_spacing, true);
    }

    // Select the largest possible suffixes subject to the total length bound.
    // Their sum is convex in the heights, so its maximum fills the longest
    // groups first, with at most one shorter sequence.
    int const full_groups = int(max_m_sum / max_m) * heads;
    int const tail_m = int(max_m_sum % max_m);
    int64_t tiles = max_m_sum * heads;
    int full = 0, tail = 0;
    for (int cut = 0; cut < ctas - 1; ++cut) {
        int const full_suffix = full_groups ? max_m - skipped_rows[full / full_groups] : 0;
        int const tail_suffix = tail_m - skipped_rows[tail / heads];
        if (full_suffix <= 0 && tail_suffix <= 0) { break; }
        if (full_suffix >= tail_suffix) {
            tiles += full_suffix;
            ++full;
        } else {
            tiles += tail_suffix;
            ++tail;
        }
    }
    return tiles * block_m;
}

static __global__ void prepare_d256_packed_bwd_plan(
        D256PackedBwdPlan* plan, int const* cu_seqlens, int batches, int heads, int ctas, bool causal,
        int first_m, int end_m, int spare_tiles) {
    int m_tiles[8], n_tiles[8];
    int64_t total = 0;
    int begin = __ld_smem(cu_seqlens);
    for (int b = 0; b < batches; ++b) {
        int const end = __ld_smem(cu_seqlens + b + 1);
        m_tiles[b] = std::min(cute::ceil_div(end - begin, 64), end_m);
        n_tiles[b] = m_tiles[b] > first_m ? cute::ceil_div(m_tiles[b], 2) : 0;
        // Keep one dQ plane for each nonempty group before splitting any K range.
        spare_tiles -= heads * std::max(0, m_tiles[b] - first_m);
        total += heads * d256_packed_tile_work(m_tiles[b], n_tiles[b], causal, first_m);
        begin = end;
    }

    int const groups = batches * heads;
    int group = 0, n = 0, parts = 0, first_job = 0, jobs = 0, dq_tiles = 0;
    int64_t prefix = 0;
    for (int cta = 0; cta < ctas; ++cta) {
        plan->cta_jobs[cta] = jobs;
        int64_t const target = (total / ctas) * (cta + 1) + (total % ctas) * (cta + 1) / ctas;
        while (group < groups) {
            int const batch = group / heads;
            int const m = m_tiles[batch], end = n_tiles[batch];
            if (end == 0) {
                plan->groups[group++] = {jobs, 0};
                continue;
            }
            if (prefix + d256_packed_tile_work(m, n, causal, first_m) >= target) { break; }
            int next = end;
            int64_t const group_work = d256_packed_tile_work(m, end, causal, first_m);
            if (prefix + group_work > target) {
                // Round to the next whole K tile, preserving a disjoint range for each CTA.
                next = d256_packed_cut(m, n + 1, end, target - prefix, causal, first_m);
            }
            if (next < end) {
                // A padded or replayed input can have fewer live rows than its
                // capacity. Only split when the new suffix fits in scratch.
                int const suffix = m - (causal ? std::max(first_m, 2 * next) : 0);
                if (suffix <= spare_tiles) { spare_tiles -= suffix; }
                else { next = end; }
            }
            if (parts == 0) { first_job = jobs; }
            // The kernel addresses each plane relative to the causal diagonal.
            int const diagonal = causal ? 2 * n : 0;
            int const first = std::max(first_m, diagonal);
            plan->jobs[jobs++] = {batch, group % heads, n, next, parts++, dq_tiles + diagonal - first};
            dq_tiles += m - first;
            n = next;
            if (n == end) {
                plan->groups[group++] = {first_job, parts};
                prefix += group_work;
                n = parts = 0;
            }
        }
    }
    plan->cta_jobs[ctas] = jobs;
}

void prepare_d256_packed_bwd(D256PackedBwdPlan* plan, int const* cu_seqlens,
                           int batches, int heads, int ctas, bool causal, int first_m, int end_m,
                           int workspace_tiles, hggcStream_t stream) {
    prepare_d256_packed_bwd_plan<<<1, 1, 0, stream>>>(plan, cu_seqlens, batches, heads, ctas, causal, first_m, end_m, workspace_tiles);
    CHECK_CUDA_KERNEL_LAUNCH();
}

static __global__ void prepare_d256_thd_chunks_kernel(int* chunks, int const* cu_seqlens,
                                                          int count, int chunk_rows) {
    int const chunk = threadIdx.x;
    if (chunk >= count) { return; }
    int const live_rows = __ld_smem(cu_seqlens + 1);
    int const start = chunk * chunk_rows;
    int const end = int(std::min<int64_t>(live_rows, int64_t(start) + chunk_rows));
    int* seq = chunks + 4 * chunk;
    seq[0] = seq[2] = 0;
    seq[1] = std::max(0, end - start);
    seq[3] = end;
}

void prepare_d256_thd_chunks(int* chunks, int const* cu_seqlens, int count, int chunk_rows,
                            hggcStream_t stream) {
    prepare_d256_thd_chunks_kernel<<<1, 32, 0, stream>>>(chunks, cu_seqlens, count, chunk_rows);
    CHECK_CUDA_KERNEL_LAUNCH();
}

void run_d256_ordered_bwd(Flash_bwd_params& params, D256OrderedBwdWorkspace const& workspace,
                         hggcStream_t stream) {
    if (workspace.pack_plan) {
        auto launch_packed = [&](auto causal, auto striped) {
            run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                          decltype(causal)::value, false, false, true, true, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false, true,
                          false /*D256Batched*/, false /*CompactPack*/, false /*PackedD256*/,
                          true /*ParallelD256*/, 0, false, decltype(striped)::value>(params, stream, &workspace);
        };
        // Keep stripe bounds out of the full-range K tile loop.
        if (workspace.end_m > 0) { launch_packed(std::true_type{}, std::true_type{}); }
        else if (params.is_causal) { launch_packed(std::true_type{}, std::false_type{}); }
        else { launch_packed(std::false_type{}, std::false_type{}); }
        return;
    }
    run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                  true, false, false, true, true, true,
                  1, 2, false, false, false, 4, 4, 2, 2, false, true>(params, stream, &workspace);
}

void run_d256_pipelined_bwd(Flash_bwd_params& params, hggcStream_t stream) {
    bool const packed = params.cu_seqlens_q && params.cu_seqlens_k;
    // Interleave independent batch/head groups for short fixed-length batches as well.
    bool const short_batch = !params.cu_seqlens_q && !params.cu_seqlens_k
        && params.b > 1 && params.seqlen_q == params.seqlen_k && params.seqlen_q <= 4096;
    if (params.deterministic && (packed || short_batch)) {
        run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, true, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false,
                      false /*OrderedD256*/, true /*D256Batched*/, false /*CompactPack*/, true /*PackedD256*/>(params, stream);
    } else if (params.deterministic && (params.cu_seqlens_q || params.b > 1)) {
        run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, true, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false,
                      false /*OrderedD256*/, true /*D256Batched*/>(params, stream);
    } else if (params.deterministic) {
        run_flash_bwd<89, 256, 64, 128, cutlass::bfloat16_t,
                      true, false, false, false, true, true,
                      1, 2, false, false, false, 4, 4, 2, 2, false>(params, stream);
    } else {
        constexpr int kBlockN = 128;
        // Keep the per-CTA sequence scan short and compact only sparse grids.
        bool const compact_pack = params.cu_seqlens_k && params.b > 1 && params.b <= 8
            && params.seqlen_q <= 4096 && params.seqlen_k <= 4096
            && 2 * (cutlass::ceil_div(params.total_k, kBlockN) + params.b - 1)
                <= params.b * cutlass::ceil_div(params.seqlen_k, kBlockN);
        if (compact_pack) {
            run_flash_bwd<89, 256, 64, kBlockN, cutlass::bfloat16_t,
                          true, false, false, true, false, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false,
                          false /*OrderedD256*/, false /*D256Batched*/, true /*CompactPack*/>(params, stream);
        } else {
            run_flash_bwd<89, 256, 64, kBlockN, cutlass::bfloat16_t,
                          true, false, false, true, false, true,
                          1, 2, false, false, false, 4, 4, 2, 2, false>(params, stream);
        }
    }
}
#endif
