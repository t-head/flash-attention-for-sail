// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#include <algorithm>
#include <cstdint>
#include "flash.h"

namespace flash {

struct QsaUnionWorkspaceLayout {
    static constexpr int max_mask_rows = 8192;
    static constexpr int csa_prefix = 2048;
    __host__ __device__ static constexpr int default_mask_rows(int group) {
        return group == 16 ? 3584 : group == 12 ? 5120 : group == 8 ? 7168 : max_mask_rows;
    }
    static bool can_extend_blocks(Flash_fwd_params const& p) {
        // Only consider ratios whose default mask or split policy limits
        // coverage. Sample after the dense prefix in the second half of Q.
        int const group = p.h / p.h_k;
        return default_mask_rows(group) < max_mask_rows && p.seqlen_q == 1 &&
               p.total_q >= 2 * csa_prefix && p.total_q <= max_mask_rows &&
               int64_t(p.num_pages) * p.page_size == p.total_q &&
               (group != 8 || p.total_q > 5120);
    }
    static int mask_words(Flash_fwd_params const& p) {
        // Keep room for the default route on graph replays. Two adjacent
        // 16-bit mask words are written together, so align every row.
        int const base = default_mask_rows(p.h / p.h_k) / 64;
        return can_extend_blocks(p) ? std::max(base, ((p.total_q + 127) / 128) * 2) : base;
    }
    static int64_t mask_storage_end(Flash_fwd_params const& p, int requests, int64_t keys_offset) {
        // Offsets are in int32s. Keep the original reservation unless aligning
        // the bitmap's absolute address to 8 bytes needs an extra int32.
        int const segments = std::max(requests, std::min(p.total_q, 256));
        int64_t const metadata = int64_t(p.total_q) + 5LL * segments + 3;
        int64_t const reserved = keys_offset + (metadata + 1) / 2 * 2;
        int64_t const aligned = (keys_offset + metadata + 1) / 2 * 2;
        return std::max(reserved, aligned) + (int64_t(p.total_q) * mask_words(p) + 1) / 2;
    }
    static constexpr int chunk_queries = 256;
    static constexpr int set_splits = 4;
    int kv_width, hash_size, num_chunks, max_set_chunks, max_kv_slots, max_priv_rows, private_width;
    int64_t valid_offset, fallback_offset, routes_offset, token_offsets_offset, chunks_offset;
    int64_t cu_q_offset, cu_k_offset, used_q_offset, used_k_offset, sources_offset, tiles_offset;
    int64_t micro_start_offset, micro_len_offset, micro_lead_offset, micro_max_offset;
    int64_t cand_start_offset, cand_len_offset;
    int64_t row_cu_offset, fallback_q_offset, selected_offset, shared_offset, set_bits_offset, chunk_keys_offset, chunk_indices_offset, private_table_offset;
    int64_t kv_offset, kv_bytes, private_offset, private_bytes, private_lse_offset, bytes;

    QsaUnionWorkspaceLayout(Flash_fwd_params const& p, int requests)
        : kv_width((p.seqlen_k + 63) / 64 * 64)
        , hash_size(p.seqlen_k <= 2051 ? 4096 : 16384)
        , num_chunks((p.total_q + chunk_queries - 1) / chunk_queries + (requests == 1 ? 0 : requests))
        , max_set_chunks(std::min(num_chunks, int((32LL << 20) / ((kv_width + set_splits * (kv_width / 32 + 2) + 2 * hash_size) * 4LL))))
        , max_kv_slots(std::max(1, std::min({num_chunks, 256,
              int((256LL << 20) / (2LL * kv_width * p.h_k * 512))})))
        , max_priv_rows(p.total_q <= (128LL << 20) / (p.h * 516LL)
              && int64_t(p.total_q) * (((p.seqlen_k * 3 + 9) / 10 + 63) / 64 * 64) * 4 <= (64LL << 20) ? p.total_q : 0)
        , private_width(max_priv_rows > 0 ? (((p.seqlen_k * 3 + 9) / 10 + 63) / 64 * 64) : 0)
        , valid_offset(0)
        , fallback_offset(80)
        , routes_offset(fallback_offset + p.total_q)
        , token_offsets_offset(routes_offset + p.total_q)
        , chunks_offset(token_offsets_offset + p.total_q)
        , cu_q_offset(chunks_offset + int64_t(num_chunks) * 7)
        , cu_k_offset(cu_q_offset + max_kv_slots + 1)
        , used_q_offset(cu_k_offset + max_kv_slots + 1)
        , used_k_offset(used_q_offset + max_kv_slots)
        , sources_offset(used_k_offset + max_kv_slots)
        , tiles_offset(sources_offset + max_kv_slots)
        , micro_start_offset(tiles_offset + max_kv_slots + 1)
        , micro_len_offset(micro_start_offset + p.total_q / 2 + 1)
        , micro_lead_offset(micro_len_offset + p.total_q / 2)
        , micro_max_offset(micro_lead_offset + p.total_q / 2)
        , cand_start_offset(micro_max_offset + p.total_q / 2)
        , cand_len_offset(cand_start_offset + p.total_q / 2)
        , row_cu_offset(cand_len_offset + p.total_q / 2)
        , fallback_q_offset(row_cu_offset + p.total_q + 1)
        , selected_offset(fallback_q_offset + p.total_q)
        , shared_offset(selected_offset + p.total_q)
        , set_bits_offset(shared_offset + int64_t(max_set_chunks) * kv_width)
        , chunk_keys_offset(set_bits_offset + int64_t(max_set_chunks) * set_splits * (kv_width / 32 + 2))
        , chunk_indices_offset(chunk_keys_offset + int64_t(max_set_chunks) * hash_size)
        , private_table_offset(std::max<int64_t>(chunk_indices_offset + int64_t(max_set_chunks) * hash_size,
              mask_storage_end(p, requests, chunk_keys_offset)))
        , kv_offset(((private_table_offset + int64_t(max_priv_rows) * private_width) * 4 + 15) / 16 * 16)
        , kv_bytes(int64_t(max_kv_slots) * kv_width * p.h_k * 256 * 2)
        , private_offset(kv_offset + 2 * kv_bytes)
        , private_bytes(int64_t(max_priv_rows) * p.h * 256 * 2)
        , private_lse_offset(private_offset + private_bytes)
        , bytes(private_lse_offset + int64_t(max_priv_rows) * p.h * 4) {}

    int64_t elements() const { return bytes; }
};

}

#if defined(USE_PPU) && !defined(FA3_HLLM_BUILD)
void run_mha_fwd(Flash_fwd_params&, hggcStream_t);
#endif

bool run_qsa_union_supported(Flash_fwd_params const&);
void run_qsa_union_pipeline(Flash_fwd_params const&, int32_t const*, int,
                            void*, flash::QsaUnionWorkspaceLayout const&, hggcStream_t);
