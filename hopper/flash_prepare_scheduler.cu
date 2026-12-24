/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#include "cutlass/fast_math.h"
#include "cutlass/barrier.h"
#include "cutlass/arch/barrier.h"

#ifndef FLASHATTENTION_DISABLE_SM90
#include "cutlass/arch/grid_dependency_control.h"
#endif

#include "flash.h"
#ifdef USE_PPU
#include "heuristics.h"
#include <limits>
#endif

namespace flash {

__global__ void prepare_varlen_num_blocks_kernel(
        int seqlen_q_static, int seqlen_k_static, int seqlen_k_new_static,
        int const* const cu_seqlens_q, int const* const cu_seqlens_k, int const* const cu_seqlens_k_new,
        int const* const seqused_q, int const* const seqused_k, int const* const leftpad_k_ptr,
#ifdef USE_PPU
        int num_batch, int num_head, int qhead_per_khead, int num_sm, int num_splits_static, int num_splits_average,
#else
        int num_batch, int num_head, int qhead_per_khead, int num_sm, int num_splits_static,
#endif
        cutlass::FastDivmod blockm_divmod, cutlass::FastDivmod blockn_divmod,
        int* const tile_count_semaphore,
        // int* const num_m_blocks_ptr,
        int* const num_splits_dynamic_ptr,
        bool enable_pdl) {

    static constexpr int kNumBatchPerWarp = cutlass::NumThreadsPerWarp - 1;
    static constexpr int kSmemSize = 1;
    // Assume that there's only one block in the grid
    __shared__ int total_blocks_smem[kSmemSize];
#ifdef USE_PPU
    __shared__ int max_num_splits_dynamic_smem;
    __shared__ int total_blocks_dynamic_smem;
    __shared__ int total_blocks_average_smem;
#endif

#ifndef FLASHATTENTION_DISABLE_SM90
    // There's only 1 block in the grid, so might as well start launching the main attn kernel
    if (enable_pdl) { cutlass::arch::launch_dependent_grids(); }
#endif

    if (threadIdx.x < kSmemSize) { total_blocks_smem[threadIdx.x] = 0; }
#ifdef USE_PPU
    if (threadIdx.x == 0) {
        max_num_splits_dynamic_smem = 0;
        total_blocks_dynamic_smem = 0;
        total_blocks_average_smem = 0;
    }
#endif
    __syncthreads();

    if (threadIdx.x == 0 && tile_count_semaphore) { *tile_count_semaphore = 0; }

    int lane = threadIdx.x % cutlass::NumThreadsPerWarp;

#ifdef USE_PPU
    auto get_num_m_blocks = [&](int bidb_start, int& seqlen_q_dynamic) {
#else
    auto get_num_m_blocks = [&](int bidb_start) {
#endif
        int batch_idx = lane + bidb_start;
        int seqlen;
        if (seqused_q) {
#ifdef USE_PPU
            seqlen = batch_idx < num_batch ? __ldg(&seqused_q[batch_idx]) : 0;
#else
            seqlen = batch_idx < num_batch ? seqused_q[batch_idx] : 0;
#endif
        } else if (cu_seqlens_q) {
#ifdef USE_PPU
            int cur_cu_seqlen = batch_idx <= num_batch ? __ldg(&cu_seqlens_q[batch_idx]) : 0;
#else
            int cur_cu_seqlen = batch_idx <= num_batch ? cu_seqlens_q[batch_idx] : 0;
#endif
            int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
            seqlen = next_cu_seqlen - cur_cu_seqlen;
        } else {
            seqlen = seqlen_q_static;
        }
#ifdef USE_PPU
        seqlen_q_dynamic = seqlen;
#endif
        seqlen *= qhead_per_khead;
        return batch_idx < num_batch && lane < kNumBatchPerWarp
            ? blockm_divmod.div(seqlen + blockm_divmod.divisor - 1) : 0;
    };

    auto get_num_n_blocks = [&](int bidb_start) {
        int batch_idx = lane + bidb_start;
#ifdef USE_PPU
        int leftpad_k = batch_idx < num_batch && leftpad_k_ptr != nullptr ? __ldg(&leftpad_k_ptr[batch_idx]) : 0;
#else
        int leftpad_k = batch_idx < num_batch && leftpad_k_ptr != nullptr ? leftpad_k_ptr[batch_idx] : 0;
#endif
        int seqlen;
        if (seqused_k) {
#ifdef USE_PPU
            seqlen = batch_idx < num_batch ? __ldg(&seqused_k[batch_idx]) : 0;
#else
            seqlen = batch_idx < num_batch ? seqused_k[batch_idx] : 0;
#endif
        } else if (cu_seqlens_k) {
#ifdef USE_PPU
            int cur_cu_seqlen = batch_idx <= num_batch ? __ldg(&cu_seqlens_k[batch_idx]) : 0;
#else
            int cur_cu_seqlen = batch_idx <= num_batch ? cu_seqlens_k[batch_idx] : 0;
#endif
            int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
            seqlen = next_cu_seqlen - cur_cu_seqlen;
        } else {
            seqlen = seqlen_k_static;
        }
        int seqlen_new;
        if (cu_seqlens_k_new) {
#ifdef USE_PPU
            int cur_cu_seqlen_new = batch_idx <= num_batch ? __ldg(&cu_seqlens_k_new[batch_idx]) : 0;
#else
            int cur_cu_seqlen_new = batch_idx <= num_batch ? cu_seqlens_k_new[batch_idx] : 0;
#endif
            int next_cu_seqlen_new = __shfl_down_sync(0xffffffff, cur_cu_seqlen_new, 1);
            seqlen_new = next_cu_seqlen_new - cur_cu_seqlen_new;
        } else {
            seqlen_new = seqlen_k_new_static;
        }
        // if (threadIdx.x == 0) { printf("seqlen = %d, seqlen_new = %d, leftpad_k = %d\n", seqlen, seqlen_new, leftpad_k); }
        seqlen = seqlen - leftpad_k + seqlen_new;
        return batch_idx < num_batch && lane < kNumBatchPerWarp
            ? blockn_divmod.div(seqlen + blockn_divmod.divisor - 1) : 0;
    };

    int warp_idx = threadIdx.x / cutlass::NumThreadsPerWarp;
    int bidb_start = kNumBatchPerWarp * warp_idx;
#ifdef USE_PPU
    int seqlen_q_dynamic;
    int num_m_blocks = get_num_m_blocks(bidb_start, seqlen_q_dynamic);
    // We do not split for prefill, to get rid of too much costs of dynamic split combine kernel.
    int num_n_blocks = get_num_n_blocks(bidb_start);
    num_n_blocks = num_n_blocks < 1 ? 0 : (seqlen_q_dynamic <= 16 ? num_n_blocks : 1);
#else
    int num_m_blocks = get_num_m_blocks(bidb_start);
    int num_n_blocks = get_num_n_blocks(bidb_start);
#endif

    int total_blocks = num_m_blocks * num_n_blocks;
    // Warp sum
    #pragma unroll
    for (int i = cutlass::NumThreadsPerWarp / 2; i >= 1; i /= 2) {
        total_blocks += __shfl_down_sync(0xffffffff, total_blocks, i);
    }
    if (lane == 0) { atomicAdd(total_blocks_smem, total_blocks); }
    __syncthreads();
    total_blocks = total_blocks_smem[0];
#ifdef USE_PPU
    // All used-Q lengths can be zero even when the allocated Q tensor is nonempty.
    int blocks_per_sm = std::max(1, static_cast<int>(ceilf(float(total_blocks) * 1.2f * float(num_head) / float(num_sm))));
#else
    // 10% margin
    int blocks_per_sm = static_cast<int>(ceilf(float(total_blocks) * 1.1f * float(num_head) / float(num_sm)));
#endif
    // blocks_per_sm = std::max(1, blocks_per_sm);  // 1 is the minimum number of blocks per SM
    int num_splits_dynamic = std::max(std::min((num_n_blocks + blocks_per_sm - 1) / blocks_per_sm, num_splits_static), 1);
    if (bidb_start + lane < num_batch && lane < kNumBatchPerWarp) {
        num_splits_dynamic_ptr[bidb_start + lane] = num_splits_dynamic;
        // printf("idx = %d, num_m_blocks = %d, num_n_blocks = %d, num_split_static = %d, num_splits_dynamic = %d\n", bidb_start + lane, num_m_blocks_ptr[bidb_start + lane], num_n_blocks, num_splits_static, num_splits_dynamic);
    }
#ifdef USE_PPU
    int max_num_splits_dynamic = num_splits_dynamic;
    int total_blocks_dynamic = num_m_blocks * num_splits_dynamic;
    int total_blocks_average = num_m_blocks * num_splits_average;
    if (bidb_start < num_batch) {
        #pragma unroll
        for (int i = cutlass::NumThreadsPerWarp / 2; i >= 1; i /= 2) {
            int tmp_num_splits_dynamic = __shfl_down_sync(0xffffffff, max_num_splits_dynamic, i);
            max_num_splits_dynamic = max_num_splits_dynamic < tmp_num_splits_dynamic ? tmp_num_splits_dynamic : max_num_splits_dynamic;
            total_blocks_dynamic += __shfl_down_sync(0xffffffff, total_blocks_dynamic, i);
            total_blocks_average += __shfl_down_sync(0xffffffff, total_blocks_average, i);
        }
        if (lane == 0) {
            atomicMax(&max_num_splits_dynamic_smem, max_num_splits_dynamic);
            atomicAdd(&total_blocks_dynamic_smem, total_blocks_dynamic);
            atomicAdd(&total_blocks_average_smem, total_blocks_average);
        }
    }
    __syncthreads();
    max_num_splits_dynamic = max_num_splits_dynamic_smem;
    total_blocks_dynamic = total_blocks_dynamic_smem;
    total_blocks_average = total_blocks_average_smem;
    if ((max_num_splits_dynamic < num_splits_average ||
        // "+ 3" is empirical that when max_num_splits_dynamic >= num_splits_average + 3, there's no need to check the following condition
        (max_num_splits_dynamic < num_splits_average + 3 && total_blocks_dynamic * num_head > num_sm && total_blocks_average < total_blocks_dynamic)) &&
        num_splits_average <= num_splits_static) {
        if (bidb_start + lane < num_batch && lane < kNumBatchPerWarp) {
            num_splits_dynamic_ptr[bidb_start + lane] = seqlen_q_dynamic <= 16 ? num_splits_average : 1;
        }
        max_num_splits_dynamic = num_splits_average;
    }
    if (threadIdx.x == 0) {
        num_splits_dynamic_ptr[num_batch] = max_num_splits_dynamic;
    }
#endif
}

#ifdef USE_PPU
// Plan per-request KV partitions using the actual lengths, including ragged Q.
// A single block visits the whole batch in strides, so no batch cutoff is needed.
__global__ void prepare_decode_dynamic_split_kernel(
        int batch, int heads_kv, int group, int block_m, int block_n, int slots, int capacity,
        int fixed_q, int fixed_k, int64_t packed_rows, int const* cu_q, int const* cu_k, int const* used_k,
        int const* leftpad, bool upstream_nosplit, int* splits) {
    constexpr int threads = 256;
    __shared__ int64_t reduction[threads];
    __shared__ int64_t partition, total_work;
    __shared__ int64_t query_tiles[threads];
    __shared__ int64_t longest_n[threads];
    __shared__ int uniform_count, selected;
    int const t = threadIdx.x;
    auto q_rows = [&](int i) -> int64_t {
        return int64_t(cu_q ? cu_q[i + 1] - cu_q[i] : fixed_q) * group;
    };
    auto k_tokens = [&](int i) {
        int k = used_k ? used_k[i] : (cu_k ? cu_k[i + 1] - cu_k[i] : fixed_k);
        return std::max(0, k - (leftpad ? leftpad[i] : 0));
    };
    // Every Q tile traverses its request's K tiles. This sum weights long
    // requests by actual work rather than by the padded page-table capacity.
    int64_t work = 0, m_tiles = 0, max_n = 0;
    for (int i = t; i < batch; i += threads) {
        int64_t m = (q_rows(i) + block_m - 1) / block_m;
        m_tiles += m;
        int64_t const n = (int64_t(k_tokens(i)) + block_n - 1) / block_n;
        work += m * n;
        if (m) { max_n = std::max(max_n, n); }
    }
    reduction[t] = work;
    query_tiles[t] = m_tiles;
    longest_n[t] = max_n;
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (t < stride) {
            reduction[t] += reduction[t + stride];
            query_tiles[t] += query_tiles[t + stride];
            longest_n[t] = std::max(longest_n[t], longest_n[t + stride]);
        }
        __syncthreads();
    }
    // Keep a single partition when the longest active KV scan is within twice
    // the M-tile-weighted mean and the unsplit tasks fill at least a third of
    // the resident slots. All threads read the same completed reduction.
    if (upstream_nosplit && longest_n[0] * query_tiles[0] <= 2 * reduction[0]
        && 3 * query_tiles[0] * heads_kv >= slots) {
        capacity = 1;
    }
    // Both guards already determine the plan before any uniform split is scored.
    int64_t const base_tasks = query_tiles[0] * heads_kv;
    bool const occupied_skew = base_tasks >= slots && longest_n[0] * query_tiles[0] > 2 * reduction[0];
    bool const search = capacity > 1 && !occupied_skew;
    if (t == 0) {
        // Per-request rounding leaves the last partition of each request short.
        // Reserve the same 20% scheduling margin as the upstream PPU prepare,
        // so these remainders can join the resident wave before it drains.
        int64_t const work_units = reduction[0] * heads_kv;
        int64_t const wave = int64_t(5) * slots;
        total_work = work_units;
        partition = std::max(int64_t(1), (6 * work_units + wave - 1) / wave);
        // A nearly full last wave can finish before a nominally smaller split
        // count that starts a mostly empty extra wave. Check each attainable
        // wave with the actual number of query tiles, independent of batch size.
        int64_t const base = std::max<int64_t>(1, query_tiles[0] * heads_kv);
        uniform_count = 1;
        // Two wave counts can issue at the same nominal rate. More splits can
        // shorten a long request, but every partial trades that time for traffic.
        // Score both terms before the exact per-request budget calculation below.
        double lowest = std::numeric_limits<double>::max();
        for (int waves = 1; search && waves <= kDecodeSearchWaves; ++waves) {
            int const count = int(std::max<int64_t>(1, std::min<int64_t>(capacity, waves * int64_t(slots) / base)));
            int64_t const tail = (longest_n[0] + count - 1) / count;
            int64_t const actual_waves = (base * count + slots - 1) / slots;
            int64_t const main = std::min(actual_waves * tail, (work_units + slots - 1) / slots + tail);
            double const partial = count > 1 ? double(packed_rows) * heads_kv * count : 0.0;
            double const cost = main + 2.0 * partial / (double(slots) * block_n);
            if (cost < lowest) { lowest = cost; uniform_count = count; }
        }
    }
    __syncthreads();
    auto bounded_count = [&](int64_t rows, int k, int64_t n, int m, int requested) {
        if (!rows) { return 1; }
        int const avg_rows = int((rows + m - 1) / m);
        // FP32 partial O is written and read. Limit it to half the BF16 KV traffic.
        int const budget = std::max(1, k / (4 * avg_rows));
        int count = std::max(1, std::min(capacity, std::min(budget, requested)));
        if (count > 1) {
            int64_t const chunk = (n + count - 1) / count;
            count = int((n + chunk - 1) / chunk);
        }
        return count;
    };
    // Candidate 0 is the original length-proportional plan. Shorten its target
    // KV chunk by powers of two to explore intermediate split counts. The
    // largest multiplier is within the host's kDecodeSearchWaves worklist bound.
    constexpr int uniform = 4, unsplit = 5;
    static_assert((1 << (uniform - 1)) <= kDecodeSearchWaves);
    auto requested_count = [&](int choice, int64_t n) {
        if (choice == uniform) { return uniform_count; }
        if (choice == unsplit) { return 1; }
        int64_t const chunk = (partition + (1 << choice) - 1) >> choice;
        return int((n + chunk - 1) / chunk);
    };
    // With a full device and a skewed KV distribution, keep the validated
    // proportional plan: extra splits on short requests only add partials.
    if (!t) { selected = 0; }
    if (search) {
        struct Estimate {
            int64_t tasks, partial_rows, merged_rows, longest, depth;
            double squared_lengths;
        };
        __shared__ Estimate scratch[threads];
        __shared__ Estimate estimates[unsplit + 1];
        // Reuse the same shared buffer for every candidate to keep the block's
        // shared-memory footprint independent of the number of candidates.
        auto evaluate = [&](int c) {
            Estimate x = {};
            for (int i = t; i < batch; i += threads) {
                int64_t const rows = q_rows(i);
                if (!rows) { continue; }
                int const k = k_tokens(i), m = int((rows + block_m - 1) / block_m);
                int64_t const n = (int64_t(k) + block_n - 1) / block_n;
                int const count = bounded_count(rows, k, n, m, requested_count(c, n));
                x.tasks += int64_t(m) * heads_kv * count;
                int64_t const chunk = (n + count - 1) / count;
                int64_t const last = n - (count - 1) * chunk;
                x.longest = std::max(x.longest, chunk);
                // Each KV head and M tile issues count-1 full chunks and the
                // actual remainder. A long chunk is more likely to occupy a slot
                // when the queue drains, in proportion to its running time.
                x.squared_lengths += double(m) * heads_kv
                    * ((count - 1) * double(chunk) * chunk + double(last) * last);
                if (count > 1) {
                    x.merged_rows += rows * heads_kv;
                    x.partial_rows += rows * heads_kv * count;
                    x.depth = std::max(x.depth, int64_t(count));
                }
            }
            scratch[t] = x;
            __syncthreads();
            for (int stride = threads / 2; stride; stride /= 2) {
                if (t < stride) {
                    auto &a = scratch[t];
                    auto const &b = scratch[t + stride];
                    a.tasks += b.tasks;
                    a.squared_lengths += b.squared_lengths;
                    a.partial_rows += b.partial_rows;
                    a.merged_rows += b.merged_rows;
                    a.longest = std::max(a.longest, b.longest);
                    a.depth = std::max(a.depth, b.depth);
                }
                __syncthreads();
            }
            if (!t) { estimates[c] = scratch[0]; }
            __syncthreads();
        };
        // Evaluate both R15 endpoints before testing eligibility for finer splits.
        evaluate(0);
        evaluate(uniform);
        auto main_ticks = [&](Estimate const &e) {
            int64_t waves = (e.tasks + slots - 1) / slots;
            return std::min(waves * e.longest, (total_work + slots - 1) / slots + e.longest);
        };
        // Reconstruct R13's two-endpoint decision before admitting alternatives.
        auto previous_score = [&](Estimate const &e) {
            return main_ticks(e) + 2.0 * e.partial_rows / (double(slots) * block_n);
        };
        auto traffic = [](Estimate const &e) { return 2 * e.partial_rows + e.merged_rows; };
        int const previous = previous_score(estimates[uniform]) < previous_score(estimates[0]) ? uniform : 0;
        auto const &current = estimates[previous];
        bool const eligible = current.tasks >= slots && traffic(current) > 0;
        // Finer proportional chunks can only increase per-request split counts
        // and partial traffic, even after budget clamping and removing empty splits.
        int last_proportional = 0;
        while (eligible && last_proportional + 1 < uniform
               && traffic(estimates[last_proportional]) < traffic(current)) {
            evaluate(++last_proportional);
        }
        // An unsplit plan has exactly one task per (Q tile, KV head).
        bool const check_unsplit = eligible && base_tasks >= slots;
        if (check_unsplit) { evaluate(unsplit); }
        if (!t) {
            auto score = [&](Estimate const &e) {
                // Rank plans by the cost of leaving resident slots idle at the end.
                // sum(length^2)/sum(length) is the length seen by a busy slot.
                // Subtract the mean work a nominal last wave can overlap: for
                // equal lengths and a full wave the extra penalty is exactly zero.
                int64_t const waves = (e.tasks + slots - 1) / slots;
                int64_t const last_tasks = e.tasks - (waves - 1) * slots;
                double drain = 0.0;
                if (e.tasks && total_work) {
                    double const busy_length = e.squared_lengths / total_work;
                    double const mean_length = double(total_work) / e.tasks;
                    drain = std::max(0.0, busy_length - mean_length * last_tasks / slots);
                }
                return main_ticks(e) + drain + waves
                    + double(traffic(e)) / (double(slots) * block_n) + double(e.depth) / 8;
            };
            selected = previous;
            double lowest = score(current);
            // Once R13 fills a wave, remove redundant partitions only if a full
            // wave remains available and fewer partial rows have to travel through memory.
            // For an underfilled original plan retain its existing parallelism.
            if (current.tasks >= slots) {
                for (int c = 0; c <= unsplit; ++c) {
                    // Keep R15's original tie order among surviving candidates.
                    if ((c > last_proportional && c < uniform) || (c == unsplit && !check_unsplit)) { continue; }
                    auto const &e = estimates[c];
                    if (e.tasks >= slots && traffic(e) < traffic(current) && score(e) < lowest) {
                        lowest = score(e);
                        selected = c;
                    }
                }
            }
        }
    }
    __syncthreads();
    // Serve the longest KV chunks first. A request has at most two lengths:
    // its full splits and the shorter final split. Logarithmic bins keep
    // ordering linear in batch size and preserve KV locality within a request.
    struct Group { int bucket, first_split, parts; };
    auto by_request = [&](int64_t n, int m, int count, auto visit) {
        if (!m) { return; }
        int const chunk = int((n + count - 1) / count);
        int const tail = int(n - int64_t(count - 1) * chunk);
        auto bin = [](int length) { return length ? 32 - __clz(unsigned(length)) : 0; };
        int const full_bin = bin(chunk), tail_bin = bin(tail);
        if (full_bin == tail_bin) {
            visit(Group{full_bin, 0, count});
        } else {
            visit(Group{full_bin, 0, count - 1});
            visit(Group{tail_bin, count - 1, 1});
        }
    };
    __shared__ int bucket_write[32];
    if (t < 32) { bucket_write[t] = 0; }
    __syncthreads();
    int local_max = 1;
    for (int i = t; i < batch; i += threads) {
        int64_t const rows = q_rows(i);
        int const k = k_tokens(i), m = int((rows + block_m - 1) / block_m);
        int64_t const n = (int64_t(k) + block_n - 1) / block_n;
        int const requested = requested_count(selected, n);
        int const count = bounded_count(rows, k, n, m, requested);
        splits[i] = count;
        // Count task groups while this request's length and split count are live.
        by_request(n, m, count, [&](Group g) { atomicAdd(&bucket_write[g.bucket], heads_kv * m * g.parts); });
        local_max = std::max(local_max, count);
    }
    // The persistent scheduler reads the batch maximum from the final plan entry.
    reduction[t] = local_max;
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (t < stride) { reduction[t] = std::max(reduction[t], reduction[t + stride]); }
        __syncthreads();
    }
    if (t == 0) { splits[batch] = int(reduction[0]); }

    if (!t) {
        int end = 0;
        for (int b = 31; b >= 0; --b) {
            int const size = bucket_write[b];
            bucket_write[b] = end;
            end += size;
        }
        splits[batch + 1] = end;
    }
    __syncthreads();

    // Each warp reserves one contiguous interval per group. Every descriptor
    // includes its final output coordinates, so equal-cost groups may issue in any order.
    int4* tasks = reinterpret_cast<int4*>(splits + ((batch + 5) / 4) * 4);
    int const lane = t % 32;
    for (int i = t / 32; i < batch; i += threads / 32) {
        int const m = int((q_rows(i) + block_m - 1) / block_m);
        int const count = splits[i];
        int64_t const n = (int64_t(k_tokens(i)) + block_n - 1) / block_n;
        by_request(n, m, count, [&](Group g) {
            int const size = heads_kv * m * g.parts;
            int begin = lane == 0 ? atomicAdd(&bucket_write[g.bucket], size) : 0;
            begin = __shfl_sync(0xffffffffu, begin, 0);
            for (int j = lane; j < size; j += 32) {
                int const hs = j / m, part = g.first_split + hs % g.parts;
                tasks[begin + j] = make_int4(m - 1 - j % m, hs / g.parts, i, part | (count << 16));
            }
        });
    }
}
#endif

} // flash

void prepare_varlen_num_blocks(Flash_fwd_params &params, hggcStream_t stream, bool packgqa,
                               int blockM, int blockN, bool enable_pdl) {
    // Only support batch <= 992 (32 warps, each with 31 batches)
    int qhead_per_khead = !packgqa ? 1 : cutlass::ceil_div(params.h, params.h_k);
#ifdef USE_PPU
    int const occ = (blockN == 16) ? (params.d_rounded <= 64 && params.dv_rounded > 256 ? 14 : 16) :
        (params.d_rounded <= 64 ? (params.dv_rounded <= 64 ? 8 : (params.dv_rounded <= 256 ? 6 : 14)) :
        (params.d_rounded <= 96 ? 10 : (params.d_rounded <= 128 ? 8 : (params.d_rounded <= 192 ? 5 : 16))));
    int seqlen_q_packgqa = params.seqlen_q * (params.h / params.h_k);
    int const seqlen_k_loaded = !params.is_local
        ? params.seqlen_k
        : std::max(0, std::min(params.seqlen_k, params.window_size_right + params.window_size_left + 1 + blockM));
    int const num_n_blocks = (seqlen_k_loaded + blockN - 1) / blockN;
    int const num_m_blocks = (seqlen_q_packgqa + blockM - 1) / blockM;
    int total_mblocks = params.b * params.h_k * ((params.total_q / params.b * (params.h / params.h_k) + blockM - 1) / blockM);
    int const size_one_kv_head = params.seqlen_k * (params.d + params.dv) * (params.is_e4m3 ? 1 : 2);
#ifndef FA3_HLLM_BUILD
    bool const use_ppu_decode = use_ppu_decode_split_heuristic(
        params.arch, params.seqlen_q, seqlen_k_loaded, total_mblocks,
        params.d_rounded, params.dv_rounded, params.page_table != nullptr, params.page_size,
        params.is_qsa, params.is_local);
    int const eff_occ = ppu_effective_decode_occ(occ, params.d_rounded, params.is_e4m3);
    int num_splits_average = use_ppu_decode
        ? num_splits_heuristic_ppu_decode(
              total_mblocks, params.num_sm, eff_occ, num_n_blocks, 128)
        : num_splits_heuristic(total_mblocks, params.num_sm, occ, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
    int const sm_slots = use_ppu_decode
        ? ppu_decode_target_ctas(params.num_sm, eff_occ)
        : (params.num_sm * occ);
#else
    int num_splits_average = num_splits_heuristic(total_mblocks, params.num_sm, occ, num_n_blocks, num_m_blocks, size_one_kv_head, params.is_causal || params.is_local, 128);
    int const sm_slots = params.num_sm * occ;
#endif
#endif
    flash::prepare_varlen_num_blocks_kernel<<<1 /*grid*/, 1024 /*block*/, 0, stream>>>(
        params.seqlen_q, params.seqlen_k, params.seqlen_knew,
        params.cu_seqlens_q, params.cu_seqlens_k, params.cu_seqlens_knew,
        params.seqused_q, params.seqused_k, params.leftpad_k,
#ifdef USE_PPU
        params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, sm_slots, params.num_splits, num_splits_average,
#else
        params.b, !packgqa ? params.h : params.h_k, qhead_per_khead, params.num_sm, params.num_splits,
#endif
        cutlass::FastDivmod(blockM), cutlass::FastDivmod(blockN),
        params.tile_count_semaphore,
        // params.num_m_blocks_ptr,
        params.num_splits_dynamic_ptr, enable_pdl);
}

#ifdef USE_PPU
void prepare_decode_dynamic_split(Flash_fwd_params const& p, hggcStream_t stream,
                                  int block_m, bool upstream_nosplit, int* splits) {
    // The hd256 M16 kernel consumes 16 KV tokens per tile; both wider tiles consume 48.
    int const block_n = block_m == 16 ? 16 : 48;
    flash::prepare_decode_dynamic_split_kernel<<<1, 256, 0, stream>>>(
        p.b, p.h_k, p.h / p.h_k, block_m, block_n, p.num_sm * decode_blocks_per_cu(block_m),
        p.num_splits, p.seqlen_q, p.seqlen_k, int64_t(p.total_q) * (p.h / p.h_k),
        p.cu_seqlens_q, p.cu_seqlens_k, p.seqused_k,
        p.leftpad_k, upstream_nosplit, splits);
}
#endif
