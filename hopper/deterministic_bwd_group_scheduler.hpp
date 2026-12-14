#pragma once
#include "tile_scheduler.hpp"

namespace flash {
// Interleave independent (batch, KV-head) groups. Both ordered dependencies
// retain predecessor-before-successor tile indices: n-1 and Q-head-in-group-1.
template<bool Varlen, int kBlock>
class SingleTileBwdGroupScheduler {
public:
    using SharedStorage = int;
    struct Params {
        int num_blocks, num_head, num_batch, ratio, seqlen;
        cutlass::FastDivmod groups_divmod, blocks_divmod, kvheads_divmod;
        int const* cu_seqlens;
        int const* seqused;
    };
    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        int kvheads = args.num_head / args.qhead_per_khead;
        return {args.num_blocks, args.num_head, args.num_batch, args.qhead_per_khead, args.seqlen,
                cutlass::FastDivmod(args.num_batch * kvheads), cutlass::FastDivmod(args.num_blocks),
                cutlass::FastDivmod(kvheads), args.cu_seqlens, args.seqused};
    }
    static dim3 get_grid_shape(Params const& p, int) {
        if constexpr (Varlen) return dim3(p.num_blocks, p.num_head, p.num_batch);
        else return dim3(p.num_blocks * p.num_head * p.num_batch);
    }
    struct WorkTileInfo {
        int block_idx, bidh, bidb;
        CUTLASS_DEVICE bool is_valid(Params const&) const { return bidb >= 0; }
        CUTLASS_DEVICE cute::tuple<int32_t,int32_t,int32_t,int32_t> get_block_coord(Params const&) const {
            return {block_idx,bidh,bidb,0};
        }
    };
    CUTLASS_DEVICE SingleTileBwdGroupScheduler(SharedStorage*) {}
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        int tile = int(blockIdx.x) + int(gridDim.x) * (int(blockIdx.y) + int(gridDim.y) * int(blockIdx.z));
        int group, n_block, kvhead;
        int n_and_head = p.groups_divmod.divmod(group, tile);
        int head_in_group = p.blocks_divmod.divmod(n_block, n_and_head);
        int batch = p.kvheads_divmod.divmod(kvhead, group);
        WorkTileInfo w{n_block,kvhead * p.ratio + head_in_group,batch};
        if constexpr (Varlen) {
            int const length = p.seqused
#ifdef USE_PPU
                ? __ld_smem(&p.seqused[batch])
                : (p.cu_seqlens ? __ld_smem(&p.cu_seqlens[batch + 1]) - __ld_smem(&p.cu_seqlens[batch]) : p.seqlen);
#else
                ? p.seqused[batch]
                : (p.cu_seqlens ? p.cu_seqlens[batch + 1] - p.cu_seqlens[batch] : p.seqlen);
#endif
            if (n_block * kBlock >= length) w.bidb = -1;
        }
        return w;
    }
    CUTLASS_DEVICE void init_consumer() const {}
    CUTLASS_DEVICE void prefetch_next_work(Params const&, WorkTileInfo&) const {}
    template<bool IsProducerWarp=false>
    CUTLASS_DEVICE WorkTileInfo get_next_work(Params const&, WorkTileInfo const&) const { return {0,0,-1}; }
};
}
