// Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
#pragma once

#include <algorithm>
#include <cstdint>
#include "flash.h"

namespace flash {

struct QsaUnionWorkspaceLayout {
    static constexpr int chunk_queries = 256;
    static constexpr int set_splits = 4;
    // The host allocation and device workspace must use the same N64 mask stride.
    static constexpr int mask_stride(int gqa) {
        return (gqa >= 12 ? 6400 : gqa == 8 ? 7168 : 8192) / 64;
    }
    // Reserve the extra flag only for Compact. Leave the native small
    // hash kernel and its workspace offsets independent of Compact.
    static constexpr int native_flags = 80, flag_words = native_flags + 4;
    static constexpr int compact_hash = 16384, compact_alignment = 64;
    static int compact_pitch(int rows, int width) {
        // Four header words and one padded N32 tile, even without any overlap.
        return ((rows * width + compact_alignment - 1) / compact_alignment + 1) * compact_alignment;
    }
    int compact_rows = 0;
    int kv_width, hash_size, num_chunks, max_set_chunks, max_kv_slots, max_priv_rows, private_width;
    int64_t valid_offset, fallback_offset, routes_offset, token_offsets_offset, chunks_offset;
    int64_t cu_q_offset, cu_k_offset, used_q_offset, used_k_offset, sources_offset, tiles_offset;
    int64_t micro_start_offset, micro_len_offset, micro_lead_offset, micro_max_offset;
    int64_t cand_start_offset, cand_len_offset;
    int64_t row_cu_offset, fallback_q_offset, selected_offset, shared_offset, set_bits_offset, chunk_keys_offset, chunk_indices_offset, private_table_offset;
    int64_t kv_offset, kv_bytes, private_offset, private_bytes, private_lse_offset, bytes;

    QsaUnionWorkspaceLayout(Flash_fwd_params const& p, int requests, int rows = 0)
        : compact_rows(rows)
        , kv_width((p.seqlen_k + 63) / 64 * 64)
        , hash_size(!rows && p.seqlen_k <= 2051 ? 4096 : compact_hash)
        , num_chunks((p.total_q + chunk_queries - 1) / chunk_queries + (requests == 1 ? 0 : requests))
        , max_set_chunks(std::min(num_chunks, int((32LL << 20) / ((kv_width + set_splits * (kv_width / 32 + 2) + 2 * hash_size) * 4LL))))
        , max_kv_slots(std::max(1, std::min({num_chunks, 256,
              int((256LL << 20) / (2LL * kv_width * p.h_k * 512))})))
        , max_priv_rows(p.total_q <= (128LL << 20) / (p.h * 516LL)
              && int64_t(p.total_q) * (((p.seqlen_k * 3 + 9) / 10 + 63) / 64 * 64) * 4 <= (64LL << 20) ? p.total_q : 0)
        , private_width(max_priv_rows > 0 ? (((p.seqlen_k * 3 + 9) / 10 + 63) / 64 * 64) : 0)
        , valid_offset(0)
        , fallback_offset(compact_rows ? flag_words : native_flags)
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
              chunk_keys_offset + ((int64_t(p.total_q) + 5LL * std::max(requests, std::min(p.total_q, 256)) + 4) / 2 * 2)
              + (int64_t(p.total_q) * mask_stride(p.h / p.h_k) + 1) / 2))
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
