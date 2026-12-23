/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cutlass/fast_math.h"
#include "cutlass/arch/barrier.h"

#include "named_barrier.hpp"
#include "utils.h"

namespace flash {

///////////////////////////////////////////////////////////////////////////////

// Host side kernel arguments
struct TileSchedulerArguments {
#ifdef USE_PPU
    bool const varlen_q, extreme_varlen_q;
#endif
    // num_head is num_head_q if not PackGQA, else num_head_k
    int const num_blocks, num_head, num_batch, num_splits;
    int const qhead_per_khead;
    int const seqlen;  // Only used if Varlen and cu_seqlens == nullptr and seqused == nullptr
    int const seqlen_k, headdim, headdim_v, element_size;  // Used to calculate L2 swizzling
    int* const tile_count_semaphore = nullptr;
    int const* const cu_seqlens = nullptr;
    int const* const seqused = nullptr;
    // int const* const num_m_blocks_ptr = nullptr;
    int const* const num_splits_dynamic_ptr = nullptr;
};

///////////////////////////////////////////////////////////////////////////////

template<bool Varlen=false, bool Split=false, bool PackGQA=false, int kBlock=128, bool HeadInner=false>
class SingleTileScheduler {

public:

    using SharedStorage = int;

    // Device side kernel params
    struct Params {
        int const num_blocks, num_head, num_batch, num_splits;
        int const qhead_per_khead;
        int const seqlen;
        cutlass::FastDivmod nsplits_divmod;
        int const* const cu_seqlens;
        int const* const seqused;
        int const* const num_splits_dynamic_ptr = nullptr;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(!Split || !Varlen || args.num_splits_dynamic_ptr != nullptr);
        assert(!Split || !Varlen || args.num_splits < (1 << 16)); // We use the top 16 bits to store num_splits
        return {args.num_blocks, args.num_head, args.num_batch, !Split ? 1 : args.num_splits,
                args.qhead_per_khead, args.seqlen,
                cutlass::FastDivmod(!Split ? 1 : args.num_splits),
                !Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused,
                args.num_splits_dynamic_ptr};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        if constexpr (HeadInner) {
            static_assert(!Split);
            if (params.num_blocks <= 65535) {
                return {uint32_t(params.num_head), uint32_t(params.num_batch), uint32_t(params.num_blocks)};
            }
        }
        return {uint32_t(params.num_blocks), uint32_t((!Split ? 1 : params.num_splits) * params.num_head), uint32_t(params.num_batch)};
    }

    struct WorkTileInfo {
        int block_idx = 0;
        int bidh = 0;
        int bidb = 0;
        int split_idx = 0;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return bidb >= 0;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            return {block_idx, bidh, bidb, !Split ? 0 : split_idx};
        }

    };

    CUTLASS_DEVICE
    SingleTileScheduler(SharedStorage* const smem_scheduler) { }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        WorkTileInfo work_info {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z), 0};
        if constexpr (HeadInner) {
            if (params.num_blocks <= 65535) { work_info = {int(blockIdx.z), int(blockIdx.x), int(blockIdx.y), 0}; }
        }
        if constexpr (Split) {
            int split_idx;
            work_info.bidh = params.nsplits_divmod.divmod(split_idx, work_info.bidh);
            work_info.split_idx = split_idx;
        }
        bool is_valid_tile = true;
        if constexpr (Varlen) {
            int seqlen = params.seqused
#ifdef USE_PPU
                ? __ld_smem(&params.seqused[work_info.bidb])
                : (params.cu_seqlens ? __ld_smem(&params.cu_seqlens[work_info.bidb + 1]) - __ld_smem(&params.cu_seqlens[work_info.bidb]) : params.seqlen);
#else
                ? params.seqused[work_info.bidb]
                : (params.cu_seqlens ? params.cu_seqlens[work_info.bidb + 1] - params.cu_seqlens[work_info.bidb] : params.seqlen);
#endif
            if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
            is_valid_tile = work_info.block_idx * kBlock < seqlen;
        }
        if constexpr (Varlen && Split) {
#ifdef USE_PPU
            int num_splits_dynamic = params.num_splits_dynamic_ptr ? __ld_smem(&params.num_splits_dynamic_ptr[work_info.bidb]) : params.num_splits;
#else
            int num_splits_dynamic = params.num_splits_dynamic_ptr ? params.num_splits_dynamic_ptr[work_info.bidb] : params.num_splits;
#endif
            is_valid_tile &= work_info.split_idx < num_splits_dynamic;
            // Use the top 16 bits to store num_splits
            work_info.split_idx |= (num_splits_dynamic << 16);
        }
        work_info.bidb = is_valid_tile ? work_info.bidb : -1;
        return work_info;
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return {0, 0, -1, 0};
    }

};

///////////////////////////////////////////////////////////////////////////////

#ifdef USE_PPU
template<bool Varlen=false, bool Split=false, bool PackGQA=false, int kBlock=128, bool Is_QSA=false>
class DynamicPersistentTileSchedulerSM80 {

public:

    struct SharedStorage {
        int tile_count[2];
    };

protected:
    SharedStorage* const tile_count_smem;
    mutable unsigned int next_slot = 0;

public:
    // Device side kernel params
    struct Params {
        bool const varlen_q, extreme_varlen_q;
        int const num_head, num_batch, num_splits;
        int const qhead_per_khead;
        int const seqlen;
        cutlass::FastDivmod m_block_divmod, head_divmod;
        int const* const cu_seqlens;
        int const* const seqused;
        int const* const num_splits_dynamic_ptr;
        int* const tile_count_semaphore;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(args.num_splits < (1 << 16)); // We use the top 16 bits to store num_splits
        assert(args.tile_count_semaphore != nullptr);
        return {args.varlen_q, args.extreme_varlen_q,
                args.num_head, args.num_batch, !Split ? 1 : args.num_splits,
                args.qhead_per_khead, args.seqlen,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                !Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused,
                !Varlen ? nullptr : args.num_splits_dynamic_ptr,
                args.tile_count_semaphore};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx_next;
        int tile_idx, block_idx, split_idx, bidh, bidb;

        template<bool IsExVarlenQ=false>
        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) {
            int max_num_splits_dynamic = Split ? (params.num_splits_dynamic_ptr ? __ld_smem(&params.num_splits_dynamic_ptr[params.num_batch]) : params.num_splits) : 1;
            auto divmod_fn = [] (int &remainder, const int divisor, const int dividend) -> int {
                remainder = dividend % divisor;
                return dividend / divisor;
            };
            if constexpr (IsExVarlenQ) {
                if (bidb >= params.num_batch) return false;
                int seqlen = params.seqused ? __ld_smem(&params.seqused[bidb]) : (params.cu_seqlens ? __ld_smem(&params.cu_seqlens[bidb + 1]) - __ld_smem(&params.cu_seqlens[bidb]): params.seqlen);
                int num_blocks = Is_QSA ? seqlen : cute::ceil_div((PackGQA ? params.qhead_per_khead : 1) * seqlen, kBlock);
                // Keep walking while the current batch is zero-length (num_blocks == 0, i.e. two
                // equal values in cu_seqlens_q). Such a batch owns no dense tiles; without this the
                // walk can stop on it the instant tile_idx reaches tile_idx_next and drop the next
                // real batch's first tile. At an empty batch block_idx is 0, so the remaining-tile
                // count is 0 and the skip branch below (distance >= 0) just advances bidb.
                #pragma clang loop licm(disable)
                while (tile_idx < tile_idx_next || num_blocks == 0) {
                    int tile_idx_distance = tile_idx_next - tile_idx;
                    if (tile_idx_distance >= (params.num_head - bidh - 1) * max_num_splits_dynamic * num_blocks + (max_num_splits_dynamic - split_idx - 1) * num_blocks + num_blocks - block_idx) {
                        tile_idx += ((params.num_head - bidh - 1) * max_num_splits_dynamic * num_blocks + (max_num_splits_dynamic - split_idx - 1) * num_blocks + num_blocks - block_idx);
                        bidb++;
                        if (bidb >= params.num_batch) break;
                        bidh = 0;
                        split_idx = 0;
                        block_idx = 0;
                        seqlen = params.seqused ? __ld_smem(&params.seqused[bidb]) : (params.cu_seqlens ? __ld_smem(&params.cu_seqlens[bidb + 1]) - __ld_smem(&params.cu_seqlens[bidb]): params.seqlen);
                        num_blocks = Is_QSA ? seqlen : cute::ceil_div((PackGQA ? params.qhead_per_khead : 1) * seqlen, kBlock);
                    } else {
                        tile_idx += tile_idx_distance;
                        int bidh_append, block_idx_append, split_idx_append;
                        params.head_divmod.divmod(bidh_append, divmod_fn(split_idx_append, max_num_splits_dynamic, divmod_fn(block_idx_append, num_blocks, tile_idx_distance)));
                        int split_idx_carry = divmod_fn(block_idx, num_blocks, block_idx + block_idx_append);
                        int bidh_carry = divmod_fn(split_idx, max_num_splits_dynamic, split_idx + split_idx_append + split_idx_carry);
                        bidh += bidh_append + bidh_carry;
                    }
                }
            } else {
                if constexpr (PackGQA) {
                    bidb = params.head_divmod.divmod(bidh, divmod_fn(split_idx, max_num_splits_dynamic, params.m_block_divmod.divmod(block_idx, tile_idx_next)));
                } else {
                    if (params.qhead_per_khead >= 4 || params.num_head == params.qhead_per_khead) {
                        // traverse head first to get better load balance, but may incur cache miss penalty.
                        // so it needs params.qhead_per_khead >= 4, 4 is the common occupancy in prefill instance,
                        // or num_heads_k == 1
                        bidb = params.m_block_divmod.divmod(block_idx, params.head_divmod.divmod(bidh, tile_idx_next));
                    } else {
                        bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(block_idx, tile_idx_next));
                    }
                    split_idx = 0;   // PackGQA=false does not support Split
                }
            }
            return bidb < params.num_batch;
        }

        template<bool IsNotExVarlenQ=false>
        CUTLASS_DEVICE
        bool
        is_empty(Params const& params) {
            bool is_empty_tile = false;
            if constexpr (Split) {
                int num_splits_dynamic = params.num_splits_dynamic_ptr ? __ld_smem(&params.num_splits_dynamic_ptr[bidb]) : params.num_splits;
                is_empty_tile |= (split_idx >= num_splits_dynamic);
            }
            if constexpr (IsNotExVarlenQ) {
                int seqlen = params.seqused ? __ld_smem(&params.seqused[bidb]) : (params.cu_seqlens ? __ld_smem(&params.cu_seqlens[bidb + 1]) - __ld_smem(&params.cu_seqlens[bidb]): params.seqlen);
                return is_empty_tile || (Is_QSA ? (block_idx >= seqlen) : (block_idx * kBlock >= (PackGQA ? params.qhead_per_khead : 1) * seqlen));
            } else {
                return is_empty_tile;
            }
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int seqlen = params.seqused ? __ld_smem(&params.seqused[bidb]) : (params.cu_seqlens ? __ld_smem(&params.cu_seqlens[bidb + 1]) - __ld_smem(&params.cu_seqlens[bidb]): params.seqlen);
            int num_blocks = Is_QSA ? seqlen : cute::ceil_div((PackGQA ? params.qhead_per_khead : 1) * seqlen, kBlock);
            int block_idx_reversed = block_idx < num_blocks ? num_blocks - 1 - block_idx : block_idx;   // take the longest worktile (bigger block_idx when causal=true) for the free worker.
            if constexpr (!Split) {
                return {block_idx_reversed, bidh, bidb, 0 /*split_idx*/};
            } else {
                int num_splits_dynamic = params.num_splits_dynamic_ptr ? __ld_smem(&params.num_splits_dynamic_ptr[bidb]) : params.num_splits;
                return {block_idx_reversed, bidh, bidb, split_idx | (num_splits_dynamic << 16)};
            }
        }
    };

    CUTLASS_DEVICE
    DynamicPersistentTileSchedulerSM80(SharedStorage* const smem_scheduler) : tile_count_smem(smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x), 0, 0, 0, 0, 0};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        int const warp_idx = cutlass::canonical_warp_idx_sync();
        unsigned int const slot = next_slot;
        if (warp_idx == 0) {
            int lane_id = __ppu_read_laneid();
            int tile_idx = atomicAdd(&params.tile_count_semaphore[lane_id], 1);
            if (lane_id == 0) {
                tile_count_smem->tile_count[slot] = tile_idx;
            }
        }
        __syncthreads();
        int tile_idx = __ppu_read_firstlane(tile_count_smem->tile_count[slot]) + int(gridDim.x);
        next_slot ^= 1;
        return {tile_idx, current_work.tile_idx, current_work.block_idx, current_work.split_idx, current_work.bidh, current_work.bidb};
    }

};
// Keep the persistent CTA ticket allocator. Prepare resolves each ticket directly
// to a valid block, so short requests never consume tickets for padding splits.
template<bool Split, int BlockM>
class PreparedDecodeScheduler : public DynamicPersistentTileSchedulerSM80<true, Split, true, BlockM> {
    using Base = DynamicPersistentTileSchedulerSM80<true, Split, true, BlockM>;
public:
    using Base::Base;
    using Params = typename Base::Params;
    struct WorkTileInfo : Base::WorkTileInfo {
        CUTLASS_DEVICE bool is_valid(Params const& p) const {
            return this->tile_idx_next < __ld_smem(&p.num_splits_dynamic_ptr[p.num_batch + 1]);
        }
        CUTLASS_DEVICE cute::tuple<int32_t, int32_t, int32_t, int32_t> get_block_coord(Params const& p) const {
            int const offset = ((p.num_batch + 5) / 4) * 4;
            auto tasks = reinterpret_cast<int4 const*>(p.num_splits_dynamic_ptr + offset);
            int4 const task = tasks[this->tile_idx_next];
            return {task.x, task.y, task.z, Split ? task.w : 0};
        }
    };
    template<bool Producer = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        return {Base::template get_initial_work<Producer>(p)};
    }
    template<bool Producer = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo const& current) const {
        return {Base::template get_next_work<Producer>(p, current)};
    }
};

template<typename T>
struct is_instantiation_of_DynamicPersistentTileSchedulerSM80 : std::false_type {};
template<bool Varlen, bool Split, bool PackGQA, int kBlock, bool Is_QSA>
struct is_instantiation_of_DynamicPersistentTileSchedulerSM80<DynamicPersistentTileSchedulerSM80<Varlen, Split, PackGQA, kBlock, Is_QSA>> : std::true_type {};
#endif

///////////////////////////////////////////////////////////////////////////////

template<bool Split=false>
class StaticPersistentTileScheduler {

public:

    using SharedStorage = int;

    // Device side kernel params
    struct Params {
        int total_blocks;
        cutlass::FastDivmod m_block_divmod, head_divmod;
        cutlass::FastDivmod nsplits_divmod;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        return {args.num_blocks * args.num_head * args.num_batch * (!Split ? 1 : args.num_splits),
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head * (!Split ? 1 : args.num_splits)),
                cutlass::FastDivmod(!Split ? 1 : args.num_splits)};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            bidb = params.head_divmod.divmod(bidh, params.m_block_divmod.divmod(block, tile_idx));
            int split_idx = 0;
            if constexpr (Split) {
                bidh = params.nsplits_divmod.divmod(split_idx, bidh);
            }
            return {block, bidh, bidb, split_idx};
        }

    };

    CUTLASS_DEVICE
    StaticPersistentTileScheduler(SharedStorage* const smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return {current_work.tile_idx + int(gridDim.x)};
    }

};

///////////////////////////////////////////////////////////////////////////////

template<int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp,
        bool Split=false, bool PackGQA=false, bool WarpSpecialized=true>
class DynamicPersistentTileScheduler {

    // This scheduler targets the causal (or local) case where each tile takes different
    // amount of time. We use longest-processing-time-first scheduling:
    // the longest remaining tile is assigned to the first SM that's free.
    // SM indicates they are free by incrementing a semaphore.
    // However, we have to make sure K & V still fit into L2 cache, so we perform scheduling
    // on "sections" of the head & batch dimension, each section consisting of e.g. 8 heads.
    // This is the L2 swizzling part. The size of each section is precomputed based on the
    // size of K & V and the L2 cache size.

    static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
    static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
    using SharedStorage = int;

protected:
    SharedStorage* const tile_count_smem;

public:

    // Device side kernel params
    struct Params {
        int const total_blocks;
        cutlass::FastDivmod const m_block_divmod, head_divmod;
        cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
        cutlass::FastDivmod const l2_minor_residual_divmod;
        int const num_hb_quotient;
        int* const tile_count_semaphore;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        int const size_one_kv_head = args.seqlen_k * (args.headdim + args.headdim_v) * args.element_size;
        int const size_l2 = 32 * 1024 * 1024;  // 32 MB for K & V
        // Swizzle is the size of each "section". Round swizzle to a power of 2
        // If not PackGQA already, the size of each section can increase by qhead_per_khead
        // Need to be careful about the case where only one head will fit
        auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };
        // Seems faster if swizzle if a power of 2
        int const swizzle = (size_l2 < size_one_kv_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_kv_head))) * (PackGQA ? 1 : args.qhead_per_khead);
        // If we're in the last section (called residual), we don't want to divide by
        // swizzle. Instead we want to divide by the remainder.
        int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;
        int const num_split_blocks = args.num_blocks * (!Split ? 1 : args.num_splits);
        // printf("num_split_blocks = %d, num_head = %d, num_batch = %d, swizzle = %d, PackGQA = %d, qhead_per_khead = %d, num_hb_remainder = %d\n", num_split_blocks, args.num_head, args.num_batch, swizzle, int(PackGQA), args.qhead_per_khead, num_hb_remainder);
        assert(args.tile_count_semaphore != nullptr);
        return {num_split_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * num_split_blocks),
                // don't divide by 0
                cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
                (args.num_head * args.num_batch) / swizzle,
                args.tile_count_semaphore};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            int l2_mod, bidhb, bidhb_residual;
            bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);
            // If we're in the last section (called residual), we don't want to divide by
            // swizzle. Instead we want to divide by the remainder.
            if (bidhb < params.num_hb_quotient) {
                block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
            } else {
                block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
            }
            bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
            int split_idx = 0;
            if constexpr (Split) {
                split_idx = params.m_block_divmod.divmod(block, block);
            }
            // Longest-processing-time-first
            block = params.m_block_divmod.divisor - 1 - block;
            return {block, bidh, bidb, split_idx};
        }

    };

    CUTLASS_DEVICE
    DynamicPersistentTileScheduler(SharedStorage* const smem_scheduler) : tile_count_smem(smem_scheduler) {};

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {
        if (WarpSpecialized || cutlass::canonical_warp_idx_sync() > 0) {
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
        }
    }

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
        if (threadIdx.x % NumProducerThreads == 0) {
            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
        }
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        if constexpr (IsProducerWarp) {
            // thread 0 already has the right tile_idx, just need to broadcast to the rest of warp 0
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0 /*lane*/);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            if (threadIdx.x % NumProducerThreads == 0) {
                *tile_count_smem = current_work.tile_idx;
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return {new_tile_idx};
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            int tile_idx = *tile_count_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            return {tile_idx};
        }
    }

};

///////////////////////////////////////////////////////////////////////////////

class SingleTileBwdLPTScheduler {

public:

    using SharedStorage = int;

    // Device side kernel params
    struct Params {
        int const total_blocks;
        cutlass::FastDivmod const m_block_divmod, head_divmod;
        cutlass::FastDivmod const l2_minor_divmod, l2_major_divmod;
        cutlass::FastDivmod const l2_minor_residual_divmod;
        int const num_hb_quotient;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        // Since it's the bwd pass, seqlen_k get passed to args.seqlen and seqlen_q is passed to args.seqlen_k
        // At HD256 a single Q head reaches 2 GiB of traffic at 2^20 rows.
        int64_t const size_one_qdo_head = int64_t(args.seqlen_k) * (args.headdim + args.headdim_v) * args.element_size;
        int64_t const size_one_dqaccum_head = int64_t(args.seqlen_k) * args.headdim * sizeof(float);
        int64_t const size_one_head = size_one_qdo_head + size_one_dqaccum_head;
        int const size_l2 = 40 * 1024 * 1024;  // 40 MB for Q, dO, and dQaccum
        // Swizzle is the size of each "section". Round swizzle to a power of 2
        // Need to be careful about the case where only one head will fit
        auto find_log2_floor = [&](int n) { return 31 - cutlass::clz(n); };
        // Seems faster if swizzle if a power of 2
        int const swizzle = size_l2 < size_one_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_head));
        // If we're in the last section (called residual), we don't want to divide by
        // swizzle. Instead we want to divide by the remainder.
        int const num_hb_remainder = (args.num_head * args.num_batch) % swizzle;
        // printf("num_blocks = %d, num_head = %d, num_batch = %d, size_one_head = %d, ratio = %d, swizzle = %d, num_hb_remainder = %d\n", args.num_blocks, args.num_head, args.num_batch, size_one_head, size_l2 / size_one_head, swizzle, num_hb_remainder);
        assert(args.tile_count_semaphore != nullptr);
        return {args.num_blocks * args.num_head * args.num_batch,
                cutlass::FastDivmod(args.num_blocks), cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(swizzle), cutlass::FastDivmod(swizzle * args.num_blocks),
                // don't divide by 0
                cutlass::FastDivmod(num_hb_remainder > 0 ? num_hb_remainder : 1),
                (args.num_head * args.num_batch) / swizzle};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(params.total_blocks)};
    }

    struct WorkTileInfo {
        int tile_idx;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            return tile_idx < params.total_blocks;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            int block, bidh, bidb;
            int l2_mod, bidhb, bidhb_residual;
            bidhb = params.l2_major_divmod.divmod(l2_mod, tile_idx);
            // If we're in the last section (called residual), we don't want to divide by
            // swizzle. Instead we want to divide by the remainder.
            if (bidhb < params.num_hb_quotient) {
                block = params.l2_minor_divmod.divmod(bidhb_residual, l2_mod);
            } else {
                block = params.l2_minor_residual_divmod.divmod(bidhb_residual, l2_mod);
            }
            bidb = params.head_divmod.divmod(bidh, bidhb * params.l2_minor_divmod.divisor + bidhb_residual);
            return {block, bidh, bidb, 0 /*split_idx*/};
        }

    };

    CUTLASS_DEVICE
    SingleTileBwdLPTScheduler(SharedStorage* const smem_scheduler) { }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        return {int(blockIdx.x)};
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {}

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {}

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        return {params.total_blocks};
    }

};

///////////////////////////////////////////////////////////////////////////////

template<int kBlock, int NumMmaThreads=2 * cutlass::NumThreadsPerWarpGroup, int NumProducerThreads=cutlass::NumThreadsPerWarp, bool Split=false, bool PackGQA=false, bool WarpSpecialized=true>
class VarlenDynamicPersistentTileScheduler {

    static_assert(WarpSpecialized || NumProducerThreads == NumMmaThreads);
    static constexpr int NumThreads = WarpSpecialized ? NumMmaThreads + NumProducerThreads : NumMmaThreads;

public:
    using SharedStorage = int4;

protected:
    SharedStorage* const work_info_smem;

public:

    // Device side kernel params
    struct Params {
        int num_head, num_batch;
        int const qhead_per_khead;
        int const seqlen;
        cutlass::FastDivmod head_divmod;
        cutlass::FastDivmod nsplits_divmod;
        int* const tile_count_semaphore;
        int const* const cu_seqlens;
        int const* const seqused;
        // int* const num_m_blocks_ptr;
        int const* const num_splits_dynamic_ptr;
    };

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        // If Split, for the purpose of scheduling, we pretend that instead there are
        // (args.num_splits * args.num_head) number of heads.
        assert(args.tile_count_semaphore != nullptr);
        assert(args.num_head < (1 << 16));  // We use the top 16 bits to store num_splits & split_idx
        assert(!Split || args.num_splits < (1 << 8)); // We use the top 8 bits to store num_splits
        return {args.num_head, args.num_batch,
                args.qhead_per_khead, args.seqlen,
                cutlass::FastDivmod(args.num_head),
                cutlass::FastDivmod(!Split ? 1 : args.num_splits),
                args.tile_count_semaphore, args.cu_seqlens, args.seqused,
                // args.num_m_blocks_ptr,
                args.num_splits_dynamic_ptr};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        return {uint32_t(num_sm)};
    }

    struct WorkTileInfo {
        int tile_idx, block, bidh, bidb;

        CUTLASS_DEVICE
        bool
        is_valid(Params const& params) const {
            // if (blockIdx.x >= 0 && (threadIdx.x == 128 || threadIdx.x == 0)) { printf("blockIdx.x = %d, threadIdx.x = %d, checking valid, bidb = %d, params.num_batch = %d\n", blockIdx.x, threadIdx.x, bidb, params.num_batch); }
            return bidb < params.num_batch;
        }

        CUTLASS_DEVICE
        cute::tuple<int32_t, int32_t, int32_t, int32_t>
        get_block_coord(Params const& params) const {
            if constexpr (!Split) {
                return {block, bidh, bidb, 0 /*split_idx*/};
            } else {
                // the top 8 bits of bidh store num_splits and the next 8 bits store split_idx
                // reinterpret_cast to uint32_t to make sure we're not doing sign extension when we shift
                uint32_t bidh_packed = reinterpret_cast<uint32_t const&>(bidh);
                uint32_t bidh_actual_u = bidh_packed & 0x0000FFFF;
                int bidh_actual = reinterpret_cast<int&>(bidh_actual_u);
                // Use the top 16 bits of split_idx to store num_splits and the next 16 bits to store split_idx
                uint32_t split_idx_u = ((bidh_packed & 0x00FF0000) >> 16) + ((bidh_packed & 0xFF000000) >> 8);
                int split_idx = reinterpret_cast<int&>(split_idx_u);
                // int bidh_actual = params.nsplits_divmod.divmod(split_idx, bidh);
                // if (threadIdx.x == 128) {
                //     printf("blockIdx.x = %d, bidb = %d, bidh = %d, bidh_actual = %d, split_idx = %d\n", blockIdx.x, bidb, bidh, bidh_actual, split_idx);
                // }
                return {block, bidh_actual, bidb, split_idx};
            }
        }
    };

    CUTLASS_DEVICE
    VarlenDynamicPersistentTileScheduler(SharedStorage* const smem_scheduler) : work_info_smem(smem_scheduler) {};

    CUTLASS_DEVICE
    WorkTileInfo
    tile_idx_to_work_tile(Params const& params, int next_tile_idx, WorkTileInfo const& current_work) const {
        int lane = threadIdx.x % cutlass::NumThreadsPerWarp;
        auto get_num_m_blocks = [&] (int bidb_start) {
            int batch_idx = lane + bidb_start;
            int seqlen = params.seqlen * (!PackGQA ? 1 : params.qhead_per_khead);
            if (seqlen > kBlock) {
                if (params.seqused) {
                    seqlen = batch_idx < params.num_batch ? params.seqused[batch_idx] : 0;
                } else if (params.cu_seqlens) {
                    int cur_cu_seqlen = batch_idx <= params.num_batch ? params.cu_seqlens[batch_idx] : 0;
                    int next_cu_seqlen = __shfl_down_sync(0xffffffff, cur_cu_seqlen, 1);
                    seqlen = next_cu_seqlen - cur_cu_seqlen;
                } else {
                    seqlen = params.seqlen;
                }
                if constexpr (PackGQA) { seqlen *= params.qhead_per_khead; }
            }
            return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
                ? cute::ceil_div(seqlen, kBlock) : 0;
                // ? params.num_m_blocks_ptr[batch_idx] : 0;
        };

        auto get_num_splits = [&] (int bidb_start) {
            int batch_idx = lane + bidb_start;
            return batch_idx < params.num_batch && lane < cutlass::NumThreadsPerWarp - 1
                ? (!Split ? 1 : (params.num_splits_dynamic_ptr
                                ? params.num_splits_dynamic_ptr[batch_idx]
                                : params.nsplits_divmod.divisor))
                : 0;
        };

        int num_m_blocks = get_num_m_blocks(current_work.bidb);  // Different for each lane
        int num_splits = get_num_splits(current_work.bidb);
        int num_split_m_blocks = !Split ? num_m_blocks : num_m_blocks * num_splits;
        // Cumulative number of blocks for the next 31 batches
        int num_m_blocks_cumulative = warp_prefix_sum(num_split_m_blocks);
        // Total number of blocks for the next 31 batches
        int m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
        // Only the lower 16 bits are the actual bidh
        int current_bidh = !Split ? current_work.bidh : (current_work.bidh & 0x0000FFFF);
        int group_end_tile = current_work.tile_idx - current_work.block - current_bidh * __shfl_sync(0xffffffff, num_split_m_blocks, 0 /*lane*/) + m_blocks_in_group * params.num_head;  // Same for all lanes
        if constexpr (Split) {
            int current_split_idx = (current_work.bidh & 0x00FF0000) >> 16;
            group_end_tile -= current_split_idx * __shfl_sync(0xffffffff, num_m_blocks, 0 /*lane*/);
        }
        int bidb = current_work.bidb;
        // if (blockIdx.x <= 9 && threadIdx.x == 0) {
        //     printf("Before while, blockIdx.x = %d, threadIdx.x = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, cur tile_idx = %d, cur block = %d, cur bidh = %d, num_split_m_blocks = %d, group_end_tile = %d, m_blocks_in_group = %d\n", blockIdx.x, threadIdx.x, current_work.bidb, num_m_blocks, next_tile_idx, current_work.tile_idx, current_work.block, current_bidh, num_split_m_blocks, group_end_tile, m_blocks_in_group);
        // }
        // if (threadIdx.x == 0 && blockIdx.x == 0) { printf("tile_idx = %d, group_end_tile = %d, num_m_blocks_cumulative = %d, m_blocks_in_group = %d\n", current_work.tile_idx, group_end_tile, num_m_blocks_cumulative, m_blocks_in_group); }
        while (group_end_tile <= next_tile_idx) {
            bidb += cutlass::NumThreadsPerWarp - 1;
            if (bidb >= params.num_batch) {
                // if (blockIdx.x <= 9 && threadIdx.x == 0) {
                //     printf("Returning early, blockIdx.x = %d, threadIdx.x = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, group_end_tile = %d, m_blocks_in_group = %d\n", blockIdx.x, threadIdx.x, bidb, num_m_blocks, next_tile_idx, group_end_tile, m_blocks_in_group);
                // }
                return {next_tile_idx, 0, 0, params.num_batch};
            }
            num_m_blocks = get_num_m_blocks(bidb);
            num_splits = get_num_splits(bidb);
            num_split_m_blocks = !Split ? num_m_blocks : num_m_blocks * num_splits;
            num_m_blocks_cumulative = warp_prefix_sum(num_split_m_blocks);
            m_blocks_in_group = __shfl_sync(0xffffffff, num_m_blocks_cumulative, cutlass::NumThreadsPerWarp - 1);
            group_end_tile += m_blocks_in_group * params.num_head;
            // if (blockIdx.x <= 9 && threadIdx.x == 0) {
            //     printf("Bottom of while, blockIdx.x = %d, threadIdx.x = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, group_end_tile = %d, m_blocks_in_group = %d\n", blockIdx.x, threadIdx.x, bidb, num_m_blocks, next_tile_idx, group_end_tile, m_blocks_in_group);
            // }
        }
        int group_start_tile = group_end_tile - m_blocks_in_group * params.num_head;
        // The next problem to process is the first one that does not have ending tile position
        // that is greater than or equal to tile index.
        int batch_idx_in_group = __popc(__ballot_sync(0xffffffff, group_start_tile + num_m_blocks_cumulative * params.num_head <= next_tile_idx));
        // if (threadIdx.x == 31 || threadIdx.x == 0) { printf("blockIdx.x = %d, tidx %d, group_start_tile = %d, num_m_blocks_cumulative = %d, num_head = %d, next_tile_idx = %d, ballot = %x, batch_idx_in_group = %d\n", blockIdx.x, threadIdx.x, group_start_tile, num_m_blocks_cumulative, params.num_head, next_tile_idx, tmp, batch_idx_in_group); }
        bidb += batch_idx_in_group;
        num_m_blocks = __shfl_sync(0xffffffff, num_m_blocks, batch_idx_in_group);
        if constexpr (Split) { num_splits = __shfl_sync(0xffffffff, num_splits, batch_idx_in_group); }
        int mh_block = next_tile_idx - group_start_tile - (batch_idx_in_group == 0 ? 0 : __shfl_sync(0xffffffff, num_m_blocks_cumulative, batch_idx_in_group - 1)) * params.num_head;
        int bidh = mh_block / num_m_blocks;
        int block = mh_block - bidh * num_m_blocks;
        if constexpr (Split) {
            int bidh_actual = bidh / num_splits;
            int split_idx = bidh - bidh_actual * num_splits;
            // TODO: idk why this gives wrong answer nondeterministically
            // int bidh_actual, split_idx;
            // split_idx = params.head_divmod.divmod(bidh_actual, bidh);
            // Use the top 8 bits to store num_splits and the next 8 bits to store split_idx
            // reinterpret_cast to uint32_t to make sure we're not doing sign extension when we shift
            uint32_t bidh_packed = reinterpret_cast<uint32_t&>(bidh_actual) + (reinterpret_cast<uint32_t&>(split_idx) << 16) + (reinterpret_cast<uint32_t&>(num_splits) << 24);
            // if (threadIdx.x == 0) {
            //     printf("blockIdx.x = %d, group_start_tiled = %d, bidb = %d, batch_idx_in_group = %d, mh_block = %d, num_m_blocks = %d, bidh = %d, bidh_actual = %d, split_idx = %d, num_splits = %d, bidh_packed = %d\n", blockIdx.x, group_start_tile, bidb, batch_idx_in_group, mh_block, num_m_blocks, bidh, bidh_actual, split_idx, num_splits, bidh_packed);
            // }
            bidh = reinterpret_cast<int&>(bidh_packed);
        }
        // if (blockIdx.x <= 9 && threadIdx.x == 0) {
        //     printf("Before returning, blockIdx.x = %d, threadIdx.x = %d, group_start_tile = %d, batch_idx_in_group = %d, bidb = %d, num_m_blocks = %d, next_tile_idx = %d, group_end_tile = %d, m_blocks_in_group = %d, mh_block = %d, bidh = %d, block = %d\n", blockIdx.x, threadIdx.x, group_start_tile, batch_idx_in_group, bidb, num_m_blocks, next_tile_idx, group_end_tile, m_blocks_in_group, mh_block, bidh, block);
        // }
        return {next_tile_idx, block, bidh, bidb};
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
        if constexpr (IsProducerWarp) {
            WorkTileInfo work_info = tile_idx_to_work_tile(params, int(blockIdx.x), {0, 0, 0, 0});
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return work_info;
        } else {
            return get_next_work<false>(params, {0, 0, 0, 0});
        }
    }

    CUTLASS_DEVICE
    void
    init_consumer() const {
        // Don't arrive at the TileCountSmemEmpty barrier here, because get_initial_work will do that
    }

    CUTLASS_DEVICE
    void
    prefetch_next_work(Params const& params, WorkTileInfo& current_work) const {
        if (threadIdx.x % NumProducerThreads == 0) {
            current_work.tile_idx = atomicAdd(params.tile_count_semaphore, 1) + int(gridDim.x);
        }
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& current_work) const {
        if constexpr (IsProducerWarp) {
            // thread 0 has the next tile_idx, just need to broadcast to the rest of warp 0
            int new_tile_idx = __shfl_sync(0xffffffff, current_work.tile_idx, 0 /*lane*/);
            WorkTileInfo work_info = {__shfl_sync(0xffffffff, current_work.tile_idx, 1 /*lane*/), current_work.block, current_work.bidh, current_work.bidb};
            work_info = tile_idx_to_work_tile(params, new_tile_idx, work_info);
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            if (threadIdx.x % cutlass::NumThreadsPerWarp == 0) {
                *work_info_smem = make_int4(work_info.tile_idx, work_info.block, work_info.bidh, work_info.bidb);
            }
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            return work_info;
        } else {
            flash::named_barrier_sync(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier1 /*id*/);  // TileCountSmemFull
            int4 work_info = *work_info_smem;
            flash::named_barrier_arrive(NumThreads, cutlass::arch::ReservedNamedBarriers::StreamkBarrier0 /*id*/);  // TileCountSmemEmpty
            return WorkTileInfo{work_info.x, work_info.y, work_info.z, work_info.w};
        }
    }

};

///////////////////////////////////////////////////////////////////////////////

#ifdef FLASHATTENTION_D256_BWD
namespace d256_bwd {

// Arrange independent query heads before K tiles to spread ordered dQ work.
template<bool Varlen, int kBlock>
class HeadFirstBwdTileScheduler : public SingleTileScheduler<Varlen, false, false, kBlock> {
    using Base = SingleTileScheduler<Varlen, false, false, kBlock>;
    static constexpr int MaxGridY = 65535;
    static constexpr int HeadsPerGroup = 8;
    static constexpr int KeysPerGroup = 4;
    static constexpr int HeadGroups = 4;

public:
    static constexpr int GroupedHeadCount = HeadsPerGroup * HeadGroups;
    static constexpr int MaxGroupedKeyTiles = (MaxGridY / HeadGroups) * KeysPerGroup;

    struct Params : Base::Params {
        int stripe_tiles = 0;
        bool group_k_tiles = false;
    };
    using WorkTileInfo = typename Base::WorkTileInfo;
    using Base::Base;

    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        return {Base::to_underlying_arguments(args)};
    }

    static dim3 get_grid_shape(Params const& params, int num_sm) {
        if constexpr (!Varlen) {
            if (params.stripe_tiles > 1) {
                int const stripes = cute::ceil_div(params.num_blocks, params.stripe_tiles);
                return {uint32_t(params.num_head * stripes), uint32_t(params.stripe_tiles), uint32_t(params.num_batch)};
            }
            if (params.group_k_tiles) {
                int const key_groups = cute::ceil_div(params.num_blocks, KeysPerGroup);
                return {HeadsPerGroup * KeysPerGroup,
                        uint32_t(key_groups * HeadGroups), uint32_t(params.num_batch)};
            }
        }
        if (params.num_blocks > MaxGridY) { return Base::get_grid_shape(params, num_sm); }
        return {uint32_t(params.num_head), uint32_t(params.num_blocks), uint32_t(params.num_batch)};
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& params) const {
        if constexpr (!Varlen) {
            if (params.stripe_tiles > 1) {
                // Visit independent stripes of one head before moving to the
                // next head in the KV group. Keep K order within each stripe.
                int const linear = int(blockIdx.x);
                int const stripes = gridDim.x / params.num_head;
                int const tile = linear % stripes * params.stripe_tiles + int(blockIdx.y);
                int const batch = tile < params.num_blocks ? int(blockIdx.z) : -1;
                return {tile, linear / stripes, batch, 0};
            }
            if (params.group_k_tiles) {
                // Reuse Q and dO in adjacent K tiles. For a given head, each
                // earlier K tile still precedes its successors in the grid.
                int const tile = (int(blockIdx.y) / HeadGroups) * KeysPerGroup + int(blockIdx.x) / HeadsPerGroup;
                int const head = (int(blockIdx.y) % HeadGroups) * HeadsPerGroup + int(blockIdx.x) % HeadsPerGroup;
                return {tile, head, tile < params.num_blocks ? int(blockIdx.z) : -1, 0};
            }
        }
        if (params.num_blocks > MaxGridY) { return Base::template get_initial_work<IsProducerWarp>(params); }
        WorkTileInfo work{int(blockIdx.y), int(blockIdx.x), int(blockIdx.z), 0};
        if constexpr (Varlen) {
            int const seq = work.bidb;
            int const seqlen = params.seqused ? __ld_smem(params.seqused + seq)
                : (params.cu_seqlens ? __ld_smem(params.cu_seqlens + seq + 1)
                                     - __ld_smem(params.cu_seqlens + seq) : params.seqlen);
            if (work.block_idx * kBlock >= seqlen) { work.bidb = -1; }
        }
        return work;
    }
};

// Map a contiguous K tile grid to the live sequences of a short packed batch.
template<int kBlock>
class PackedBwdTileScheduler : public SingleTileScheduler<true, false, false, kBlock> {
    using Base = SingleTileScheduler<true, false, false, kBlock>;

public:
    using Params = typename Base::Params;
    using WorkTileInfo = typename Base::WorkTileInfo;
    using Base::Base;

    static dim3 get_grid_shape(Params const& params, int) {
        return {uint32_t(params.num_head), uint32_t(params.num_blocks), 1};
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& params) const {
        int tile = int(blockIdx.y);
        int start = __ld_smem(params.cu_seqlens);
        for (int seq = 0; seq < params.num_batch; ++seq) {
            int const end = __ld_smem(params.cu_seqlens + seq + 1);
            int const count = cute::ceil_div(end - start, kBlock);
            if (tile < count) { return {tile, int(blockIdx.x), seq, 0}; }
            tile -= count;
            start = end;
        }
        return {0, 0, -1, 0};
    }
};

// The device plan assigns each CTA a disjoint range of the packed K tiles.
// Adjacent jobs can belong to different sequences or Q heads.
class D256PackedPartitionScheduler {
public:
    using SharedStorage = int;
    struct Params {
        D256PackedBwdPlan const* plan = nullptr;
        int ctas = 0;
    };
    CUTLASS_DEVICE explicit D256PackedPartitionScheduler(SharedStorage*) {}
    static Params to_underlying_arguments(TileSchedulerArguments const&) { return {}; }
    static dim3 get_grid_shape(Params const& p, int) { return {uint32_t(p.ctas)}; }

    struct WorkTileInfo {
        int job, last_job, block, end, head, batch, part;
        CUTLASS_DEVICE bool is_valid(Params const&) const { return job < last_job; }
        CUTLASS_DEVICE auto get_block_coord(Params const&) const {
            return cute::make_tuple(block, head, batch, part);
        }
    };

    CUTLASS_DEVICE static WorkTileInfo get_job(Params const& p, int job, int end) {
        if (job >= end) { return {job, end, 0, 0, 0, 0, 0}; }
        auto const* item = &p.plan->jobs[job];
        return {job, end, __ld_smem(&item->begin_n), __ld_smem(&item->end_n),
                __ld_smem(&item->head), __ld_smem(&item->batch), __ld_smem(&item->part)};
    }
    CUTLASS_DEVICE void init_consumer() const {}
    CUTLASS_DEVICE void prefetch_next_work(Params const&, WorkTileInfo&) const {}
    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        return get_job(p, __ld_smem(p.plan->cta_jobs + blockIdx.x),
                       __ld_smem(p.plan->cta_jobs + blockIdx.x + 1));
    }
    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo tile) const {
        if (++tile.block < tile.end) { return tile; }
        return get_job(p, tile.job + 1, tile.last_job);
    }
};

// One CTA owns each (Q head, K partition) for all tiles in that partition.
template<int kBlockN>
class BwdKeyPartitionScheduler {
public:
    using SharedStorage = int;
    struct Params {
        int blocks, heads, batches, partitions;
        int const* cu_seqlens;
    };
    CUTLASS_DEVICE explicit BwdKeyPartitionScheduler(SharedStorage*) {}
    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        Params p{args.num_blocks, args.num_head, args.num_batch, args.num_splits, args.cu_seqlens};
        return p;
    }
    static dim3 get_grid_shape(Params const& p, int) {
        return {uint32_t(p.partitions), uint32_t(p.heads), uint32_t(p.batches)};
    }
    CUTLASS_DEVICE static int partition_index() {
        return blockIdx.x;
    }
    CUTLASS_DEVICE static int head_index() {
        return blockIdx.y;
    }
    struct WorkTileInfo {
        int block, end;
        CUTLASS_DEVICE bool is_valid(Params const&) const { return block < end; }
        CUTLASS_DEVICE auto get_block_coord(Params const&) const {
            return cute::make_tuple(block, head_index(), int(blockIdx.z), partition_index());
        }
    };
    CUTLASS_DEVICE void init_consumer() const {}
    CUTLASS_DEVICE void prefetch_next_work(Params const&, WorkTileInfo&) const {}
    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        int end = p.blocks;
        if (p.cu_seqlens) {
            int const batch = int(blockIdx.z);
            int const length = __ld_smem(p.cu_seqlens + batch + 1) - __ld_smem(p.cu_seqlens + batch);
            end = cute::min(end, cute::ceil_div(length, kBlockN));
        }
        return {partition_index(), end};
    }
    template<bool IsProducerWarp = false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo const& tile) const {
        return {tile.block + p.partitions, tile.end};
    }
};

} // namespace d256_bwd
#endif

} // flash
