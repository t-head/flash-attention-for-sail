/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef USE_PPU
inline bool should_pack_gqa(bool varlen_q, int seqlen_q, int num_qhead, int num_khead, int blockM_nopack, int blockM_pack, int num_SMs) {
    // If varlen, we don't actually know seqlen_q but only max_seqlen_q.
    if (varlen_q) return true;
    if (num_qhead <= num_khead) return false;
    // Heuristic: PackGQA is a bit slower but can help if seqlen_q is small or not near a multiple of kBlockM
    auto round_up = [](int a, int b) { return (a + b - 1) / b * b; };
    auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
    int qhead_per_khead = num_qhead / num_khead;
    float nopack_gqa_efficiency = float(seqlen_q) / float(round_up(seqlen_q, blockM_nopack));
    float pack_gqa_efficiency = float(seqlen_q * qhead_per_khead) / float(round_up(seqlen_q * qhead_per_khead, blockM_pack));
    float nopack_gqa_n_waves = float(ceil_div(seqlen_q, blockM_nopack) * num_qhead) / num_SMs;
    float nopack_gqa_wave_eff = nopack_gqa_n_waves / ceil(nopack_gqa_n_waves);
    float pack_gqa_n_waves = float(ceil_div(seqlen_q * qhead_per_khead, blockM_pack) * num_khead) / num_SMs;
    float pack_gqa_wave_eff = pack_gqa_n_waves / ceil(pack_gqa_n_waves);
    // when qhead_per_khead < 4 (common occupancy in prefill instance), packgqa=false will break the load balance and L2 cache locality.
    return nopack_gqa_efficiency < 0.9 * pack_gqa_efficiency || nopack_gqa_wave_eff < 0.95 * pack_gqa_wave_eff || qhead_per_khead < 4;
};
#else
inline bool should_pack_gqa(bool varlen_q, int seqlen_q, int qhead_per_khead, int blockM) {
    // If varlen, we don't actually know seqlen_q but only max_seqlen_q.
    if (varlen_q) return true;
    // Heuristic: PackGQA is a bit slower but can help if seqlen_q is small or not near a multiple of kBlockM
    auto round_up = [](int a, int b) { return (a + b - 1) / b * b; };
    float nopack_gqa_efficiency = float(seqlen_q) / float(round_up(seqlen_q, blockM));
    float pack_gqa_efficiency = float(seqlen_q * qhead_per_khead) / float(round_up(seqlen_q * qhead_per_khead, blockM));
    return nopack_gqa_efficiency < 0.9 * pack_gqa_efficiency;
};
#endif

// Find the number of splits that maximizes the occupancy. For example, if we have
// batch * n_heads = 48 and we have 108 SMs, having 2 splits (efficiency = 0.89) is
// better than having 3 splits (efficiency = 0.67). However, we also don't want too many
// splits as that would incur more HBM reads/writes.
// So we find the best efficiency, then find the smallest number of splits that gets 85%
// of the best efficiency.
#ifdef USE_PPU
inline int num_splits_heuristic(int total_mblocks, int num_CUs, int occ, int num_n_blocks, int num_m_blocks, int size_one_kv_head, bool is_causal_or_local, int max_splits) {
    // printf("total_mblocks = %d, num_n_blocks = %d\n", total_mblocks, num_n_blocks);
    int num_SMs = num_CUs * occ;
    bool has_enough_mblocks = false;
    if (occ > 8) {
        has_enough_mblocks = (total_mblocks >= 0.8f * num_SMs);
    } else {
        float n_waves = float(total_mblocks) / num_SMs;
        float eff = n_waves / ceil(n_waves);
        has_enough_mblocks = (eff > 0.9f);
    }
    if (has_enough_mblocks) {
#else
inline int num_splits_heuristic(int total_mblocks, int num_SMs, int num_n_blocks, int num_m_blocks, int size_one_kv_head, bool is_causal_or_local, int max_splits) {
    // If we have enough to almost fill the SMs, then just use 1 split
    // However, in the case of super long seqlen where each head of KV doesn't even fit into
    // L2 (we assume that L2 size is 50MB), we want to split.
    if (total_mblocks >= 0.8f * num_SMs) {
#endif
        int const size_l2 = 50 * 1024 * 1024;
        // Only split if there are enough queries to go over the KV at least twice
        // Don't split if causal
        if (size_one_kv_head > size_l2 && num_m_blocks >= num_SMs * 2 && !is_causal_or_local) {
            return std::min((size_one_kv_head + size_l2 - 1) / size_l2, max_splits);
        } else {
            return 1;
        }
    }
    // If num_n_blocks is too small, use 1 split. For example, we never split for hdim = 128 and seqlen_k = 512.
    if (num_n_blocks <= 4) { return 1; }
    max_splits = std::min({max_splits, num_SMs, num_n_blocks});
    float max_efficiency = 0.f;
    std::vector<float> efficiency;
    efficiency.reserve(max_splits);
    for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
        float n_waves = float(total_mblocks * num_splits) / num_SMs;
        float eff = n_waves / ceil(n_waves);
        // printf("num_splits = %d, eff = %f\n", num_splits, eff);
        if (eff > max_efficiency) { max_efficiency = eff; }
        efficiency.push_back(eff);
    }
    for (int num_splits = 1; num_splits <= max_splits; num_splits++) {
#ifdef USE_PPU
        if (efficiency[num_splits - 1] >= 0.90 * max_efficiency) {
            // minimize num_splits to reduce the overhead of combine kernel
            int num_n_blocks_per_split = (num_n_blocks + num_splits - 1) / num_splits;
            int num_splits_worktile_balanced = (num_n_blocks + num_n_blocks_per_split - 1) / num_n_blocks_per_split;
            if (num_splits_worktile_balanced > 1) {
                unsigned long long next_power = 1ULL << (64 - __builtin_clzll(static_cast<unsigned long long>(num_splits_worktile_balanced - 1)));
                if (next_power <= 128 && next_power < static_cast<unsigned long long>(num_splits) &&
                    efficiency[num_splits_worktile_balanced - 1] / efficiency[num_splits - 1] >= 0.8f) {
                    num_splits = num_splits_worktile_balanced;
                }
            }
#else
        if (efficiency[num_splits - 1] >= 0.85 * max_efficiency) {
#endif
            // printf("num_splits chosen = %d\n", num_splits);
            return num_splits;
        }
    }
    return 1;
}

#ifdef USE_PPU
// Eligibility guard for the combine-aware PPU single-token decode SplitKV heuristic.
// Currently calibrated for SM89 (arch == 89) on short/moderate KV lengths
// (seqlen_k_loaded <= 2048) with non-tiny batched work (total_mblocks >= 4)
// and standard page sizes (!is_paged_kv || page_size >= 64), where split-combine
// overhead is a large fraction of total attention latency. Tiny-batch (B=1)
// single-request decode, small-page paged KV (page_size < 64, which uses the
// tuned kBlockN=16 path), and longer KV workloads (> 2048) start with the
// legacy heuristic. Paged FP8 decode can further limit its split count.
inline bool use_ppu_decode_split_heuristic(
    int arch,
    int seqlen_q,
    int seqlen_k_loaded,
    int total_mblocks,
    int d_rounded,
    int dv_rounded,
    bool is_paged_kv,
    int page_size,
    bool is_qsa,
    bool is_local,
    bool is_bf16_hd256_dynamic_decode = false
) {
    constexpr int kMaxSeqlenKForCombineAwareSplit = 2048;
    constexpr int kMinMBlocksForCombineAwareSplit = 4;
    constexpr int kMinPageSizeForCombineAwareSplit = 64;
    return arch == 89 && seqlen_q == 1 && seqlen_k_loaded <= kMaxSeqlenKForCombineAwareSplit
        && total_mblocks >= kMinMBlocksForCombineAwareSplit
        && (!is_paged_kv || page_size >= kMinPageSizeForCombineAwareSplit)
        && d_rounded == dv_rounded && !is_qsa && !is_local && !is_bf16_hd256_dynamic_decode;
}

// FP8 HD256 uses N32 instead of BF16's N16 and fits half as many blocks per CU.
inline int ppu_effective_decode_occ(int raw_occ, int d_rounded, bool is_e4m3) {
    if (is_e4m3 && d_rounded >= 256) {
        return std::max(1, raw_occ / 2);
    }
    return std::max(1, raw_occ);
}

inline int limit_ppu_fp8_decode_splits(int splits, int num_n_blocks, int splits_per_wave, int dv) {
    // Only nonempty partitions count towards a wave. Keep the original parallelism
    // when each partition already scans more tiles than the wave would merge.
    int const blocks_per_split = (num_n_blocks - 1) / splits + 1;
    if (blocks_per_split <= splits_per_wave && int64_t(blocks_per_split) * splits_per_wave < num_n_blocks) {
        splits = splits_per_wave;
    }

    // Reuse the decode planner's estimate for scanning N/S tiles and merging S partials.
    // Above 64 splits the combine kernel already uses its largest automatic bucket.
    int const merge_limit = int(std::ceil(std::sqrt(8.0 * num_n_blocks)));
    int const min_combine_splits = dv <= 64 ? 16 : 32;
    return merge_limit <= 64 ? std::min(splits, std::max(min_combine_splits, merge_limit)) : splits;
}

inline int ppu_decode_target_ctas(int num_CUs, int occ) {
    // Target ~13/16 (~0.81) of one resident occupancy wave across all CUs.
    return std::max(1, static_cast<int>((13LL * std::max(1, occ) * num_CUs) / 16));
}

// Power-of-two SM-aware SplitKV heuristic for PPU single-token decode.
// Bounded by min(max_splits, num_n_blocks) and rebalanced to the exact number
// of nonempty partitions under hopper/block.h's ceiling-based split ranges so
// short KV caches are never over-split and no empty splits are launched.
inline int num_splits_heuristic_ppu_decode(
    int total_mblocks,
    int num_CUs,
    int occ,
    int num_n_blocks,
    int max_splits
) {
    constexpr int kMinNBlocksForSplit = 4;
    if (total_mblocks <= 0 || num_CUs <= 0 || occ <= 0 || num_n_blocks <= kMinNBlocksForSplit) {
        return 1;
    }
    int const target_ctas = ppu_decode_target_ctas(num_CUs, occ);
    int const cap = std::min(max_splits, num_n_blocks);
    if (cap <= 1 || total_mblocks >= target_ctas) {
        return 1;
    }
    float const ratio = static_cast<float>(target_ctas) / static_cast<float>(total_mblocks);
    int const exp = static_cast<int>(std::floor(std::log2(ratio) + 0.5f));
    int const splits = (exp <= 0) ? 1 : (exp >= 16 ? cap : (1 << exp));
    int64_t const clamped = std::max(1, std::min(cap, splits));
    // Rebalance to nonempty partitions matching ceil_div(num_n_blocks, splits) in hopper/block.h.
    int64_t const n = num_n_blocks;
    int64_t const blocks_per_split = (n + clamped - 1) / clamped;
    return static_cast<int>((n + blocks_per_split - 1) / blocks_per_split);
}
#endif
