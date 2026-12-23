/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2023, Tri Dao.
 ******************************************************************************/

#pragma once

#include <hggc.h>
#include <vector>
#include <cutlass/cutlass.h>

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Qkv_params {
    using index_t = int64_t;
    // The QKV matrices.
    void *__restrict__ q_ptr;
    void *__restrict__ k_ptr;
    void *__restrict__ v_ptr;

    // The stride between rows of the Q, K and V matrices.
    index_t q_batch_stride;
    index_t k_batch_stride;
    index_t v_batch_stride;
    index_t q_row_stride;
    index_t k_row_stride;
    index_t v_row_stride;
    index_t q_head_stride;
    index_t k_head_stride;
    index_t v_head_stride;
    index_t v_dim_stride;

    // The number of heads.
    int h, h_k;
};

////////////////////////////////////////////////////////////////////////////////////////////////////

struct Flash_fwd_params : public Qkv_params {
    using index_t = int64_t;

    // The O matrix (output).
    void * __restrict__ o_ptr;
    void * __restrict__ oaccum_ptr;

    // The stride between rows of O.
    index_t o_batch_stride;
    index_t o_row_stride;
    index_t o_head_stride;

    // The pointer to the softmax sum.
    void * __restrict__ softmax_lse_ptr;
    void * __restrict__ softmax_lseaccum_ptr;

    // For FP8 scaling
    float * __restrict__ q_descale_ptr;
    float * __restrict__ k_descale_ptr;
    float * __restrict__ v_descale_ptr;
    index_t q_descale_batch_stride;
    index_t q_descale_head_stride;
    index_t k_descale_batch_stride;
    index_t k_descale_head_stride;
    index_t v_descale_batch_stride;
    index_t v_descale_head_stride;

    // The dimensions.
    int b, seqlen_q, seqlen_k, seqlen_knew, d, seqlen_q_rounded, seqlen_k_rounded, d_rounded, rotary_dim;
    int total_q, total_k, total_knew;
    int b_k;  // When having KV cache and with cache_batch_idx, K & V might have larger batch size than Q
    int dv, dv_rounded;  // For the case where V headdim is different from Q/K headdim

    // The scaling factors for the kernel.
    float scale_softmax;
    float softcap;

    // array of length b+1 holding starting offset of each sequence.
    int * __restrict__ cu_seqlens_q;
    int * __restrict__ cu_seqlens_k;
    int * __restrict__ cu_seqlens_knew;
    int * __restrict__ leftpad_k;

    // If provided, the actual length of each q/k sequence.
    int *__restrict__ seqused_q;
    int *__restrict__ seqused_k;

    // The stride between rows of Oaccum.
    index_t oaccum_split_stride;
    index_t oaccum_batch_stride;
    index_t oaccum_row_stride;
    index_t oaccum_head_stride;

    // The stride between rows of LSEaccum.
    index_t lseaccum_split_stride;
    index_t lseaccum_batch_stride;
    index_t lseaccum_head_stride;

    // The K_new and V_new matrices.
    void * __restrict__ knew_ptr;
    void * __restrict__ vnew_ptr;

    // The stride between rows of the Q, K and V matrices.
    index_t knew_batch_stride;
    index_t vnew_batch_stride;
    index_t knew_row_stride;
    index_t vnew_row_stride;
    index_t knew_head_stride;
    index_t vnew_head_stride;

    void *__restrict__ qv_ptr;
    index_t qv_batch_stride;
    index_t qv_row_stride;
    index_t qv_head_stride;

    // The cos and sin matrices for rotary embedding.
    void * __restrict__ rotary_cos_ptr;
    void * __restrict__ rotary_sin_ptr;
    int *__restrict__ seqlens_rotary;

    // The indices to index into the KV cache.
    int * __restrict__ kv_batch_idx;

    // Paged KV cache
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    int * __restrict__ page_table;
#else
    int64_t *__restrict__ page_table;
#endif
    index_t page_table_batch_stride;
    int page_size;
    int num_pages;
    bool pagedkv_tma;

    // The dropout probability (probability of keeping an activation).
    float p_dropout;
    // uint32_t p_dropout_in_uint;
    // uint16_t p_dropout_in_uint16_t;
    uint8_t p_dropout_in_uint8_t;

    // Scale factor of 1 / (1 - p_dropout).
    float rp_dropout;

    // Local window size
    int window_size_left, window_size_right;
    int attention_chunk;

    // Pointer to the RNG seed (idx 0) and offset (idx 1).
    uint64_t * rng_state;

    bool is_bf16;
    bool is_fp32;
    bool is_e4m3;
    bool is_causal;
    bool is_local;

    bool is_rotary_interleaved;

    int num_splits;  // For split-KV version
    bool pack_gqa;

    int * __restrict__ tile_count_semaphore;
    // int * __restrict__ num_m_blocks_ptr;
    // int * __restrict__ num_n_blocks_ptr;
    int * __restrict__ num_splits_dynamic_ptr;
    bool skip_scheduler_metadata_computation;

    int arch;
    int num_sm;

#ifdef USE_PPU
    bool is_varlen_q;
    bool use_kblockm_16;
    bool use_kblockm_128;
    bool use_kblockn_16;
    bool is_qsa;
    // QSA only: the caller certifies that every 16-column-aligned group of the (total_q, topk)
    // table consists of 16 pool-contiguous tokens, the layout the AIU paged-KV bulk load
    // assumes. False (the default) routes QSA onto the per-column load, which honors each
    // table entry individually. Dense attention never reads this: a dense page table is
    // per-page by construction, so the AIU bulk load is exact for it.
    bool qsa_allow_aiu;
    // Decode prepare publishes explicit (M tile, KV head, request, split) tasks.
    bool prepared_decode_tiles;
    int32_t const* qsa_any_fallback_ptr = nullptr;
    void const* qsa_combine_priv_ptr = nullptr;
    float const* qsa_combine_priv_lse_ptr = nullptr;
    int32_t const* qsa_combine_routes_ptr = nullptr;
    int32_t const* qsa_any_private_ptr = nullptr;
    // The S extra matrix, (num_heads)
    void *__restrict__ s_aux_ptr;

#ifdef FA3_HLLM_BUILD
    // For Holmes-LLM
    void * workspace_ptr;
    size_t max_workspace_size;
    bool is_generation_phase;
    // The deltas for mrope
    int * __restrict__ mrope_position_deltas_ptr;
#endif // FA3_HLLM_BUILD

#endif
};

#if defined(FLASHATTENTION_PPU_SM89) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN)
#define FLASHATTENTION_HAS_D256_FWD
namespace flash {

inline bool is_d256_training_fwd_shape(Flash_fwd_params const& params) {
    if (params.arch != 89 || !params.is_bf16 || params.d != 256 || params.dv != 256) {
        return false;
    }
    if (params.h == 16 && params.h_k == 2) { return true; }
    // Limit the additional head counts to dense self-attention with enough Q tiles.
    return params.b == 1 && !params.cu_seqlens_q && !params.cu_seqlens_k && !params.is_local
        && params.seqlen_q == params.seqlen_k && params.seqlen_q >= 2048
        && params.h % 2 == 0 && params.h > params.h_k
        && (params.h > 2 || !params.is_causal || params.seqlen_q >= 4096);
}

} // namespace flash

bool try_d256_training_fwd(Flash_fwd_params& params, hggcStream_t stream);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

struct D256LocalDqWorkspace {
    float* partials = nullptr;
    int stripe_shift = 0;
    int tiles_before_boundary = 0;
    int crossing_tiles = 0;
    // Single-K-tile stripes pack a head's boundary fragments into one group.
    int slots_per_boundary = 0;

    static constexpr int RawContributions = -1;

    // Number of live (K tile, Q tile) pairs before K tile n. The full
    // K tile covers two Q tiles before extending the band on either side.
    CUTLASS_HOST_DEVICE static constexpr int raw_slots_before(int n, int q, int left, int right) {
        int const end_full = q >= left + 2 ? (q - left) / 2 : 0;
        int const full = n < end_full ? n : end_full;
        int const start_clipped = right / 2 + 1;
        int const clipped = n < start_clipped ? n : start_clipped;
        return full * (full + left + 1) + (n - full) * q
            - (n - clipped) * (n + clipped - right - 1);
    }

    // The first two K contributions may share the zeroed accumulator.
    static constexpr int RawPrefixTiles = 2;
    CUTLASS_HOST_DEVICE static constexpr int raw_tail_slots_before(int n, int q, int left, int right) {
        // A window spanning at most two Q tiles has no third K contribution.
        if (left + right <= 2) { return 0; }
        int const start = n > RawPrefixTiles ? n : RawPrefixTiles;
        return raw_slots_before(start, q, left - 2 * RawPrefixTiles, right)
             - raw_slots_before(RawPrefixTiles, q, left - 2 * RawPrefixTiles, right);
    }

    // Single-K-tile stripes store only live Q tiles at the end of the sequence.
    CUTLASS_HOST_DEVICE static constexpr int short_slots_before(int n, int q_tiles, int crossing) {
        int const previous = n > 0 ? n - 1 : 0;
        int const full_boundaries = (q_tiles - crossing) / 2;
        int const full = previous < full_boundaries ? previous : full_boundaries;
        return full * crossing + (previous - full) * (q_tiles - full - previous - 1);
    }
};

struct Flash_bwd_params : public Flash_fwd_params {
    using index_t = int64_t;

    // The dO and dQKV matrices.
    void *__restrict__ do_ptr;
    void *__restrict__ dq_ptr;
    void *__restrict__ dk_ptr;
    void *__restrict__ dv_ptr;

    // To accumulate dQ
    void *__restrict__ dq_accum_ptr;
    void *__restrict__ dk_accum_ptr;
    void *__restrict__ dv_accum_ptr;

    // // To accumulate dK and dV in case we're splitting the bwd along seqlen_q
    // dimension void *__restrict__ dk_accum_ptr; void *__restrict__
    // dv_accum_ptr;

    // The stride between rows of the dO, dQ, dK and dV matrices.
    index_t do_batch_stride;
    index_t do_row_stride;
    index_t do_head_stride;
    index_t dq_batch_stride;
    index_t dk_batch_stride;
    index_t dv_batch_stride;
    index_t dq_row_stride;
    index_t dk_row_stride;
    index_t dv_row_stride;
    index_t dq_head_stride;
    index_t dk_head_stride;
    index_t dv_head_stride;

    // The pointer to the softmax d sum.
    void *__restrict__ dsoftmax_sum;
    void *__restrict__ softmax_lse_log2_ptr;

    int *__restrict__ dq_semaphore;
    int *__restrict__ dk_semaphore;
    int *__restrict__ dv_semaphore;

    bool deterministic;
    bool d256_fused_local_kv;
    index_t dq_accum_split_stride;
    D256LocalDqWorkspace local_dq;
};

#if defined(FLASHATTENTION_ENABLE_D256_TRAINING_BWD) && defined(USE_PPU) && USE_AIU \
    && !defined(FLASHATTENTION_DISABLE_SM8x) && !defined(FLASHATTENTION_DISABLE_HDIM256) \
    && !defined(FLASHATTENTION_DISABLE_VARLEN) && !defined(FLASHATTENTION_DISABLE_BACKWARD)
// A CTA owns a contiguous range of K tiles in one or more packed heads.
struct D256PackedBwdPlan {
    static constexpr int MaxCtas = 64;
    static constexpr int MaxGroups = 8 * 4;

    struct Group {
        int first_job, parts;
    };
    struct Job {
        int batch, head, begin_n, end_n, part, dq_tile_offset;
    };

    int cta_jobs[MaxCtas + 1];
    Group groups[MaxGroups];
    Job jobs[MaxCtas + MaxGroups];
};

struct D256OrderedBwdWorkspace {
    float* dk_partials;
    float* dv_partials;
    int partitions;
    int lse_head_stride;
    int stats_head_stride;
    bool accumulate_kv = false;
    bool final_kv = true;
    D256PackedBwdPlan const* pack_plan = nullptr;
    int pack_ctas = 0;
    int first_m = 0, end_m = 0;  // Zero end_m selects the unstriped kernel.
};
int64_t d256_packed_dq_workspace_rows(int total_q, int max_q, int batches, int heads, int ctas, bool causal);
void prepare_d256_packed_bwd(D256PackedBwdPlan*, int const*, int, int, int, bool, int, int, int, hggcStream_t);
void prepare_d256_thd_chunks(int* chunks, int const* cu_seqlens, int count, int chunk_rows,
                            hggcStream_t stream);
void run_d256_ordered_bwd(Flash_bwd_params&, D256OrderedBwdWorkspace const&, hggcStream_t);
void run_d256_pipelined_bwd(Flash_bwd_params&, hggcStream_t);
void launch_d256_ordered_sum(float* destination, float const* source, int elements, int groups,
                             int parts, hggcStream_t stream, bool accumulate, int const* cu_seqlens_q);
#endif

////////////////////////////////////////////////////////////////////////////////////////////////////

template <int Arch, typename T, int kHeadDim, int kHeadDimV, bool Split, bool PagedKVNonTMA, bool Has_softcap, bool PackGQA, bool Is_QSA=false>
void run_mha_fwd_(Flash_fwd_params &params, hggcStream_t stream);
#ifdef USE_PPU
// Resident blocks per CU for the hd256 decode instances (1, 4 and 8 warps).
// For base <= slots, reserving eleven waves lets integer rounding lose
// less than one tenth of the available positions at the end of the search.
constexpr int kDecodeSearchWaves = 11;
inline int decode_blocks_per_cu(int block_m) { return block_m == 16 ? 16 : block_m == 64 ? 4 : 2; }
void prepare_decode_dynamic_split(Flash_fwd_params const& params, hggcStream_t stream,
                                  int block_m, bool upstream_nosplit, int* splits);
#endif
void prepare_varlen_num_blocks(Flash_fwd_params &params, hggcStream_t stream, bool packgqa, int blockM, int blockN, bool enable_pdl);
template <int Arch, typename T, int kHeadDim, bool Has_softcap>
void run_mha_bwd_(Flash_bwd_params &params, hggcStream_t stream);
template <typename T, typename Tpartial, int kBlockK>
void run_mha_fwd_combine_(Flash_fwd_params &params, hggcStream_t stream, bool enable_pdl, int combine_q);
