// QSA maps one query token per block and packs heads before SplitKV.
#pragma once
#include "../tile_scheduler.hpp"

namespace flash {
template<bool Varlen, bool Split, bool QueryFirst=false, bool FlattenBatch=false, int VParts=1>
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
            // SM80 uses this scheduler for all QSA, including more than 65535
            // single-query batches. Keep batch out of the limited y/z axes.
            return {uint32_t(params.num_blocks * VParts) * uint32_t(params.num_batch),
                    uint32_t(params.num_head), uint32_t(!Split ? 1 : params.num_splits)};
        } else if constexpr (QueryFirst) {
            // Keep the packed (split, KV head) coordinate intact, while
            // neighboring CTAs advance through queries first.
            return {uint32_t(params.num_blocks * VParts), uint32_t(params.num_batch),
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

};
template<int BlockM>
class QsaRunTileScheduler : public SingleTileScheduler<true, false, true, BlockM> {
    using Base = SingleTileScheduler<true, false, true, BlockM>;
public:
    using typename Base::Params;
    using typename Base::WorkTileInfo;
    using Base::Base;
    static dim3 get_grid_shape(Params const& p, int) {
        return {uint32_t(p.num_blocks + p.num_batch), uint32_t(p.num_head), 1};
    }
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        int const tile = int(blockIdx.x);
        int const* prefix = p.num_splits_dynamic_ptr;
        if (!prefix || tile >= __ldg(prefix + p.num_batch)) { return {0, 0, -1, 0}; }
        int first = 0, last = p.num_batch;
        while (last - first > 1) {
            int const middle = (first + last) / 2;
            if (__ldg(prefix + middle) <= tile) { first = middle; }
            else { last = middle; }
        }
        return {tile - __ldg(prefix + first), int(blockIdx.y), first, 0};
    }
};
}  // namespace flash
