// QSA maps one query token per block and packs heads before SplitKV.
#pragma once
#include "../tile_scheduler.hpp"

namespace flash {
#ifdef FLASHATTENTION_QSA_FAST_TU
template<bool Varlen, bool Split, bool QueryFirst=false, bool FlattenBatch=false, int VParts=1, bool CapFallback=false>
#else
template<bool Varlen, bool Split, bool QueryFirst=false, bool FlattenBatch=false, int VParts=1>
#endif
class QsaSingleTileScheduler : public SingleTileScheduler<Varlen, Split> {
    using Base = SingleTileScheduler<Varlen, Split>;

public:
    using Base::Base;
    using typename Base::Params;
    using typename Base::WorkTileInfo;

    static Params
    to_underlying_arguments(TileSchedulerArguments const& args) {
        assert(!Split || !Varlen || args.num_splits < (1 << 16)); // We use the top 16 bits to store num_splits
        return {args.num_blocks, args.num_head, args.num_batch, !Split ? 1 : args.num_splits,
                args.qhead_per_khead, args.seqlen,
                cutlass::FastDivmod(args.num_head),
                !Varlen ? nullptr : args.cu_seqlens, !Varlen ? nullptr : args.seqused,
                args.num_splits_dynamic_ptr};
    }

    static dim3
    get_grid_shape(Params const& params, int num_sm) {
        if constexpr (FlattenBatch) {
#ifdef FLASHATTENTION_QSA_FAST_TU
            if constexpr (Varlen && !Split && CapFallback) {
                if (params.seqused) {
                    int const per_head = std::max(1, num_sm / std::max(1, params.num_head));
                    int const batches = std::min(params.num_batch, per_head * 4);
                    return {uint32_t(params.num_blocks * VParts) * uint32_t(batches),
                            uint32_t(params.num_head), 1u};
                }
            }
#endif
            // SM80 uses this scheduler for all QSA, including more than 65535
            // single-query batches. Keep batch out of the limited y/z axes.
            return {uint32_t(params.num_blocks * VParts) * uint32_t(params.num_batch),
                    uint32_t(params.num_head), uint32_t(!Split ? 1 : params.num_splits)};
        } else if constexpr (QueryFirst) {
            int batches = params.num_batch;
            if constexpr (Varlen && !Split) {
                if (params.seqused) { batches = std::min(batches, num_sm * 2); }
            }
            // Keep the packed (split, KV head) coordinate intact, while
            // neighboring CTAs advance through queries first.
            return {uint32_t(params.num_blocks * VParts), uint32_t(batches),
                    uint32_t((!Split ? 1 : params.num_splits) * params.num_head)};
        } else {
            auto grid = Base::get_grid_shape(params, num_sm);
            grid.x *= VParts;
            return grid;
        }
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_initial_work(Params const& params) const {
#ifdef FLASHATTENTION_QSA_FAST_TU
        if constexpr (Varlen && !Split && FlattenBatch && CapFallback) {
            if (params.seqused) {
                int const blk = int(blockIdx.x / VParts) % params.num_blocks;
                int batch = int(blockIdx.x / VParts) / params.num_blocks;
                int const stride = int(gridDim.x) / (params.num_blocks * VParts);
                while (batch < params.num_batch && blk >= __ldg(params.seqused + batch)) {
                    batch += stride;
                }
                return {blk, int(blockIdx.y), batch < params.num_batch ? batch : -1, 0};
            }
        }
#endif
        if constexpr (Varlen && !Split && QueryFirst && !FlattenBatch) {
            if (params.seqused) {
                int batch = int(blockIdx.y);
                while (batch < params.num_batch && int(blockIdx.x / VParts) >= __ldg(params.seqused + batch)) {
                    batch += int(gridDim.y);
                }
                return {int(blockIdx.x / VParts), int(blockIdx.z), batch < params.num_batch ? batch : -1, 0};
            }
        }
        WorkTileInfo work_info {int(blockIdx.x / VParts),
            int(QueryFirst ? blockIdx.z : blockIdx.y),
            int(QueryFirst ? blockIdx.y : blockIdx.z), 0};
        if constexpr (QueryFirst && !Split) {
            // Interleave heads for short selected lengths.
            int const* selected = params.num_splits_dynamic_ptr;
            if (!selected || (selected[params.num_batch - 1] < 512 && selected[params.num_batch / 2] < 512)) {
                int const linear = int(blockIdx.y) + int(blockIdx.z) * params.num_batch;
                work_info.bidb = params.nsplits_divmod.divmod(work_info.bidh, linear);
            }
        }
        if constexpr (FlattenBatch) {
            work_info.block_idx = int(blockIdx.x / VParts) % params.num_blocks;
            work_info.bidb = int(blockIdx.x / VParts) / params.num_blocks;
            work_info.split_idx = !Split ? 0 : int(blockIdx.z);
        } else if constexpr (Split) {
            int const packed = work_info.bidh;
            work_info.split_idx = params.nsplits_divmod.divmod(work_info.bidh, packed);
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
            // QSA schedules one query token per block; tile rows are GQA heads.
            is_valid_tile = work_info.block_idx < seqlen;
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

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE
    WorkTileInfo
    get_next_work(Params const& params, WorkTileInfo const& previous) const {
#ifdef FLASHATTENTION_QSA_FAST_TU
        if constexpr (Varlen && !Split && FlattenBatch && CapFallback) {
            if (params.seqused) {
                int const stride = int(gridDim.x) / (params.num_blocks * VParts);
                int batch = previous.bidb + stride;
                while (batch < params.num_batch && previous.block_idx >= __ldg(params.seqused + batch)) {
                    batch += stride;
                }
                return {previous.block_idx, previous.bidh, batch < params.num_batch ? batch : -1, 0};
            }
        }
#endif
        if constexpr (Varlen && !Split && QueryFirst && !FlattenBatch) {
            if (params.seqused) {
                int batch = previous.bidb + int(gridDim.y);
                while (batch < params.num_batch && previous.block_idx >= __ldg(params.seqused + batch)) {
                    batch += int(gridDim.y);
                }
                return {previous.block_idx, previous.bidh, batch < params.num_batch ? batch : -1, 0};
            }
        }
        return {0, 0, -1, 0};
    }

};
class QsaPrefixTileScheduler : public QsaSingleTileScheduler<true, false, false, true> {
    using Base = QsaSingleTileScheduler<true, false, false, true>;
public:
    using Base::Base;
    using typename Base::Params;
    using typename Base::WorkTileInfo;
    static dim3 get_grid_shape(Params const& p, int num_sm) {
        int64_t const total = int64_t(p.num_batch) * p.num_head;
        return {uint32_t(total < num_sm ? total : num_sm), 1, 1};
    }

    // Stripe complete waves across four slots per CU. Keep the last partial wave contiguous.
    CUTLASS_DEVICE WorkTileInfo tile_at(Params const& p, int count, int wave) const {
        int const total = count * p.num_head;
        int const width = int(gridDim.x);
        int const wave_start = wave * width;
        int slot = int(blockIdx.x);
        if (width % 4 == 0 && total - wave_start >= width) {
            int const units = width / 4;
            slot = (slot % units) * 4 + slot / units;
        } else if (width % 2 == 0 && total - wave_start >= width) {
            int const units = width / 2;
            slot = (slot % units) * 2 + slot / units;
        }
        int const linear = wave_start + slot;
        if (count <= 0 || linear >= total) { return {0, p.num_head, -1, 0}; }
        int const mapped = p.qhead_per_khead >= 12 && (wave & 1)
            ? wave_start + min(width, total - wave_start) - 1 - slot : linear;
        return {0, mapped / count, count - 1 - mapped % count, 0};
    }

    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        return tile_at(p, __ldg(p.num_splits_dynamic_ptr), 0);
    }
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo const& previous) const {
        __syncthreads();
        int const count = __ldg(p.num_splits_dynamic_ptr);
        int const linear = previous.bidh * count + count - 1 - previous.bidb;
        return tile_at(p, count, linear / int(gridDim.x) + 1);
    }
};
template<int BlockM, bool Reverse=false, bool NextTileSyncs=false>
class QsaRunTileScheduler : public SingleTileScheduler<true, false, true, BlockM> {
    using Base = SingleTileScheduler<true, false, true, BlockM>;
    int* smem_sched;
public:
    using SharedStorage = int;
    struct Params : Base::Params {
        int* const tile_count_semaphore;
    };
    using typename Base::WorkTileInfo;
    CUTLASS_DEVICE QsaRunTileScheduler(SharedStorage* const s) : Base(s), smem_sched(s) {}
    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        return {Base::to_underlying_arguments(args), args.tile_count_semaphore};
    }
    static dim3 get_grid_shape(Params const& p, int num_sm) {
        if (p.tile_count_semaphore) {
            int64_t const total = int64_t(p.num_blocks + p.num_batch) * p.num_head;
            int64_t const cap = int64_t(num_sm) * (BlockM == 64 ? 4 : 1);
            return {uint32_t(total < cap ? total : cap), 1, 1};
        }
        return {uint32_t(p.num_blocks + p.num_batch), uint32_t(p.num_head), 1};
    }
    CUTLASS_DEVICE WorkTileInfo decode_linear(Params const& p, int linear) const {
        int const* prefix = p.num_splits_dynamic_ptr;
        if (!prefix) { return {0, 0, -1, 0}; }
        int const total_tiles = __ldg(prefix + p.num_batch);
        if (total_tiles <= 0 || linear >= total_tiles * p.num_head) { return {0, 0, -1, 0}; }
        int const head = linear / total_tiles;
        int const tile = linear - head * total_tiles;
        int first = 0, last = p.num_batch;
        while (last - first > 1) {
            int const middle = (first + last) / 2;
            if (__ldg(prefix + middle) <= tile) { first = middle; }
            else { last = middle; }
        }
        int const base = __ldg(prefix + first);
        int const local = tile - base;
        int const block = Reverse ? __ldg(prefix + first + 1) - base - 1 - local : local;
        return {block, head, first, 0};
    }
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        if (p.tile_count_semaphore) {
            return decode_linear(p, int(blockIdx.x));
        }
        int const tile = int(blockIdx.x);
        int const* prefix = p.num_splits_dynamic_ptr;
        if (!prefix || tile >= __ldg(prefix + p.num_batch)) { return {0, 0, -1, 0}; }
        int first = 0, last = p.num_batch;
        while (last - first > 1) {
            int const middle = (first + last) / 2;
            if (__ldg(prefix + middle) <= tile) { first = middle; }
            else { last = middle; }
        }
        int const local = tile - __ldg(prefix + first);
        int const block = Reverse ? __ldg(prefix + first + 1) - __ldg(prefix + first) - 1 - local : local;
        return {block, int(blockIdx.y), first, 0};
    }
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const& p, WorkTileInfo const&) const {
        if (!p.tile_count_semaphore) { return {0, 0, -1, 0}; }
        __syncthreads();
        if (threadIdx.x == 0) {
            *smem_sched = atomicAdd(p.tile_count_semaphore, 1) + int(gridDim.x);
        }
        __syncthreads();
        int const linear = *smem_sched;
        // Opted-in mainloops synchronize before reusing the overlapping storage.
        if constexpr (!NextTileSyncs) { __syncthreads(); }
        return decode_linear(p, linear);
    }
};
#ifdef FLASHATTENTION_QSA_FAST_TU
template<int BlockM, bool Reverse=false, bool NextTileSyncs=false>
class Sm80RunTileScheduler : public QsaRunTileScheduler<BlockM, Reverse, NextTileSyncs> {
    using Base = QsaRunTileScheduler<BlockM, Reverse, NextTileSyncs>;
public:
    using Base::Base;
    using typename Base::Params;
    using typename Base::WorkTileInfo;
    using typename Base::SharedStorage;
    static dim3 get_grid_shape(Params const& p, int num_sm) {
        if (p.tile_count_semaphore) {
            int64_t const total = int64_t(p.num_blocks + p.num_batch) * p.num_head;
            int64_t const cap = int64_t(num_sm);
            return {uint32_t(total < cap ? total : cap), 1, 1};
        }
        return {uint32_t(p.num_blocks + p.num_batch), uint32_t(p.num_head), 1};
    }
};
#endif
}  // namespace flash
