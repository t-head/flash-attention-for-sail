#pragma once
#include "tile_scheduler.hpp"
#include "flash.h"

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

// The dense causal split has two independent dQ chains. Interleave their
// starts within each (batch, KV head) wave, keeping n ordered in each chain.
template<int kBlock>
struct CausalSplitScheduler : SingleTileBwdGroupScheduler<false, kBlock> {
    using Base = SingleTileBwdGroupScheduler<false, kBlock>;
    using Base::Base;
    using Params = typename Base::Params;
    using WorkTileInfo = typename Base::WorkTileInfo;
    template<bool Producer>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        auto work = Base::template get_initial_work<Producer>(p);
        int const cut = d256_causal_cut(p.num_blocks);
        int& n = work.block_idx;
        if (n < 2 * cut) { n = n / 2 + (n % 2) * cut; }
        return work;
    }
};

// Each sequence owns [floor(prefix / kBlock) + batch, next_start).
// This covers ceil(length / kBlock) even when both ends are unaligned.
// At most one guard tile per boundary, no host scan or scheduling buffer.
template<int kBlock, bool Interleave>
struct PackedBwdScheduler : SingleTileBwdGroupScheduler<true, kBlock> {
    using Base = SingleTileBwdGroupScheduler<true, kBlock>;
    using Base::Base;
    using WorkTileInfo = typename Base::WorkTileInfo;
    struct Params : Base::Params {
        int compact_blocks = 0;
    };
    static Params to_underlying_arguments(TileSchedulerArguments const& args) {
        return {Base::to_underlying_arguments(args)};
    }
    static dim3 get_grid_shape(Params const& p, int num_sm) {
        if (!p.compact_blocks) { return Base::get_grid_shape(p, num_sm); }
        return {unsigned(p.compact_blocks * (p.num_head / p.ratio)), unsigned(p.ratio), 1};
    }
    template<bool Producer>
    CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const& p) const {
        if (!p.compact_blocks) {
            int batch, n, head;
            if constexpr (Interleave) {
                // A wave advances one K tile across batches and independent KV heads.
                int const tile = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
                int group, kv;
                int const nh = p.groups_divmod.divmod(group, tile);
                batch = p.kvheads_divmod.divmod(kv, group);
                head = kv * p.ratio + p.blocks_divmod.divmod(n, nh);
            } else {
                batch = blockIdx.z;
                head = blockIdx.y;
                n = blockIdx.x;
            }
            int const length = p.seqused ? p.seqused[batch] : p.cu_seqlens
                ? p.cu_seqlens[batch + 1] - p.cu_seqlens[batch] : p.seqlen;
            return {n, head, n < cute::ceil_div(length, kBlock) ? batch : -1};
        }
        int kv;
        int const slot = p.kvheads_divmod.divmod(kv, int(blockIdx.x));
        int lo = 0, hi = p.num_batch;
        while (lo + 1 < hi) {
            int const mid = lo + (hi - lo) / 2;
            if (p.cu_seqlens[mid] / kBlock + mid <= slot) { lo = mid; }
            else { hi = mid; }
        }
        int const start = p.cu_seqlens[lo];
        int const length = p.cu_seqlens[lo + 1] - start;
        int const n = slot - start / kBlock - lo;
        return {n, kv * p.ratio + int(blockIdx.y), n < cute::ceil_div(length, kBlock) ? lo : -1};
    }
};
}
