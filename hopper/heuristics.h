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
// Empirical SM89 crossovers for packing a full GQA16 group into one M tile.
// kv_heads counts batch * KV heads. seqlen_k is the paged capacity, so
// short scans with few heads keep M16 for the extra parallelism.
inline bool use_ppu_mtp_wide_q(int rows, int64_t kv_heads, int seqlen_k, int num_sm, bool fp8) {
    if (rows < 48 || rows > 80 || seqlen_k < 2000 || num_sm <= 0) { return false; }
    if (fp8) {
        if (rows <= 64) { return kv_heads >= 32 || (kv_heads >= 8 && seqlen_k >= 8192); }
        return (kv_heads >= 32 && seqlen_k >= 4096)
            || (kv_heads >= 16 && seqlen_k >= 8192);
    }
    return kv_heads >= 4LL * num_sm
        || (kv_heads >= 16 && seqlen_k >= 8192)
        || (kv_heads >= 8 && seqlen_k >= 17408);
}

// The BF16 M80x48 tile fits three CTAs per SM. For a few requests a
// single wave fills the device while keeping the FP32 combine small.
// More independent long scans can amortize a second or third wave.
inline int ppu_bf16_mtp5_split_capacity(int batch, int seqlen_k, int num_sm) {
    int const heads = 2 * batch;
    int const waves = batch <= 3 || seqlen_k <= 8192 ? 1 : (batch < 8 ? 2 : 3);
    // A lone short sequence is sensitive to combine cost. Half a wave
    // is sufficient there and avoids splitting each page too finely.
    int const by_wave = 3 * num_sm * waves / (batch == 1 && seqlen_k <= 8192 ? 4 : heads);
    int const blocks = 1 + (seqlen_k - 1) / 48;
    return std::max(1, std::min(by_wave, blocks));
}

// BF16 M80 has two KV heads and three resident CTAs per CU. Keep room
// for at least three partitions even when equal lengths fill the grid:
// a few long requests can dominate a ragged batch. Minimize idle slots
// per partition with a two-slot penalty per additional FP32 partial.
inline int ppu_bf16_mtp5_long_splits(int batch, int seqlen_k, int num_sm) {
    if (batch < 256 || batch > 992 || seqlen_k < 65536 || num_sm != 39) { return 0; }
    int const heads = 2 * batch, slots = 3 * num_sm;
    auto cost = [=](int splits) {
        int const waves = (heads * splits + slots - 1) / slots;
        return float(waves * slots) / splits + 2 * splits;
    };
    int best = 3;
    for (int s = 4; s <= 5; ++s) {
        if (cost(s) < cost(best)) { best = s; }
    }
    return best;
}

constexpr int kMtp5KvPerSplit = 4096;

// M80 can fill the device with one tile per KV head or by partitioning
// long scans. Keep smaller workloads on the existing M16/M128 paths.
inline bool use_ppu_fp8_mtp5_tile(int64_t kv_heads, int seqlen_k, int num_sm) {
    if (kv_heads <= 0 || num_sm <= 0 || seqlen_k < 2000) { return false; }
    return kv_heads >= num_sm || seqlen_k >= 65536
        || (seqlen_k >= 16384 && kv_heads * seqlen_k >= 64 * kMtp5KvPerSplit);
}

// Limit the combine traffic once heads alone fill the device. For fewer
// heads allow more partitions to expose enough parallelism on long scans.
inline int ppu_mtp5_split_capacity(int64_t kv_heads, int seqlen_k, int num_sm) {
    if (kv_heads <= 0 || num_sm <= 0) { return 1; }
    bool const long_kv = seqlen_k >= 65536;
    if (seqlen_k <= (long_kv ? 32 : 64) * kv_heads) { return 1; }
    int const by_length = 1 + (seqlen_k - 1) / kMtp5KvPerSplit;
    if (kv_heads < num_sm) {
        // One long sequence with one or two KV heads needs more than
        // 32 partitions to fill the three resident CTAs per SM.
        if (long_kv && kv_heads <= 2) { return int(std::min<int64_t>(64, 3LL * num_sm / kv_heads)); }
        int const parts = std::min(32, by_length);
        // On SM89 the five-warp tile runs best near three CTAs per SM.
        // Avoid a short second wave until there is enough work to fill it.
        return kv_heads * parts <= 5LL * num_sm
            ? std::min(parts, int(3LL * num_sm / kv_heads)) : parts;
    }
    int const target = int((32LL * num_sm + kv_heads - 1) / kv_heads);
    // With adjacent KV heads scheduled together, a long final partition
    // can leave many SMs idle. Aim for up to four 32K partitions even
    // when there are already plenty of independent heads.
    int const floor = long_kv ? std::min(4, 1 + (seqlen_k - 1) / 32768) : 1;
    return std::min({8, std::max(floor, target), by_length});
}

// Eligibility guard for the combine-aware PPU single-token decode SplitKV heuristic.
// Currently calibrated for SM89 (arch == 89) on short/moderate KV lengths
// (seqlen_k_loaded <= 2048) with non-tiny batched work (total_mblocks >= 4)
// and standard page sizes (!is_paged_kv || page_size >= 64), where split-combine
// overhead is a large fraction of total attention latency. Tiny-batch (B=1)
// single-request decode, small-page paged KV (page_size < 64, which uses the
// tuned kBlockN=16 path), and longer KV workloads (> 2048) stay on the legacy
// heuristic.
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

// Adjust the static occupancy table for SM89 FP8 hd>=256 (kBlockN=32 vs BF16 kBlockN=16)
// inside the combine-aware short/moderate-KV decode path.
inline int ppu_effective_decode_occ(int raw_occ, int d_rounded, bool is_e4m3) {
    if (is_e4m3 && d_rounded >= 256) {
        return std::max(1, raw_occ / 2);
    }
    return std::max(1, raw_occ);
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
