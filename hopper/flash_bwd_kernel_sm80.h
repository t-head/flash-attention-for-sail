/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cute/tensor.hpp"

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/kernel_hardware_info.h>

#include "utils.h"
#if defined(USE_PPU)
#include "flash_bwd_dispatch.h"
#endif

namespace flash {

using namespace cute;

// Per-arch shared-memory budget for the SM80-family backward kernel.
//
// Padding the per-block dynamic shared-memory request up to a fixed budget caps how many
// blocks stay resident per SM. On PPU1v5 that reduced occupancy removes the inter-block
// resource contention (group conflict) observed on hdim 128/256, so it pads up to 128KB.
// PPU1v0 has not been characterized for this effect, so it requests only what
// SharedStorage actually occupies.
//
// Specialized on ArchTag::kMinComputeCapability; the primary template is left undefined so
// that an uncharacterized arch fails to compile instead of silently picking a budget.
template <int MinComputeCapability>
struct BwdSmemBudget;

// cutlass::arch::PPU0010 (PPU1v0)
template <>
struct BwdSmemBudget<80> {
    static constexpr bool kPadToBudget = false;
    static constexpr int kBudgetBytes = 0;
};

// cutlass::arch::PPU0015 (PPU1v5)
template <>
struct BwdSmemBudget<89> {
    static constexpr bool kPadToBudget = true;
    static constexpr int kBudgetBytes = 128 * 1024;
};

template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_>
class FlashAttnBwdSm80 {

public:

    // Type Aliases
    static constexpr bool Is_causal = CollectiveMainloop_::Is_causal;
    static constexpr bool Is_local = CollectiveMainloop_::Is_local;
    static_assert(CollectiveMainloop_::Varlen == CollectiveEpilogue_::Varlen);
    static constexpr bool Varlen = CollectiveMainloop_::Varlen;

    // Mainloop derived types
    using CollectiveMainloop = CollectiveMainloop_;
    using TileShape_MNK = typename CollectiveMainloop::TileShape_MNK;
    using TiledMmaSdP = typename CollectiveMainloop::TiledMmaSdP;
    using TiledMmadKV = typename CollectiveMainloop::TiledMmadKV;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;
    static constexpr bool dKV_swapAB = CollectiveMainloop::dKV_swapAB;

    // Epilogue derived types
    using CollectiveEpilogue = CollectiveEpilogue_;
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    static_assert(ArchTag::kMinComputeCapability >= 80);

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename flash::TileSchedulerArguments;
    using TileSchedulerParams = typename TileScheduler::Params;

    static constexpr uint32_t NumThreads = CUTE_STATIC_V(size(TiledMmaSdP{}));
    static constexpr uint32_t MaxThreadsPerBlock = CUTE_STATIC_V(size(TiledMmaSdP{}));
    static constexpr uint32_t MinBlocksPerMultiprocessor = 1;

    // Kernel level shared memory storage
    struct SharedStorageNoScheduler {
#if defined(USE_PPU) && USE_AIU
        // Only GQA uses the FP32 accumulation epilogue.
        static constexpr bool GQA = std::is_same_v<typename CollectiveEpilogue::Element, float>;
#endif
        struct CUTE_ALIGNAS(128) TensorStorage {
            union {
                typename CollectiveMainloop::TensorStorage mainloop;
                typename CollectiveEpilogue::TensorStorage epilogue;
            };
        } tensors;
    };
    struct SharedStorageWithScheduler : SharedStorageNoScheduler {
        alignas(16) typename TileScheduler::SharedStorage smem_scheduler;
    };
    // The single-tile schedulers do not use the smem slot. The 64x128 HD128
    // tile drops it to keep the complete allocation at 128 KB.
    using SharedStorage = std::conditional_t<CollectiveMainloop::AliasPdS,
        SharedStorageNoScheduler, SharedStorageWithScheduler>;
    static_assert(!CollectiveMainloop::AliasPdS || sizeof(SharedStorage) == 128 * 1024);

    // Pad the per-block dynamic smem request up to the arch's budget; never shrink below
    // what SharedStorage actually occupies.
    static_assert(ArchTag::kMinComputeCapability == 80 || ArchTag::kMinComputeCapability == 89,
                  "No BwdSmemBudget defined for this ArchTag; expected PPU0010 (cc 80) or PPU0015 (cc 89)");
    using SmemBudget = BwdSmemBudget<ArchTag::kMinComputeCapability>;
    static constexpr int SharedStorageSize =
        SmemBudget::kPadToBudget && int(sizeof(SharedStorage)) < SmemBudget::kBudgetBytes
            ? SmemBudget::kBudgetBytes
            : int(sizeof(SharedStorage));

    // Device side arguments
    struct Arguments {
        MainloopArguments mainloop{};
        EpilogueArguments epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerArguments scheduler{};
    };

    // Kernel entry point API
    struct Params {
        MainloopParams mainloop{};
        EpilogueParams epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerParams scheduler{};
    };

    //
    // Methods
    //

    // Convert to underlying arguments. In this case, a simple copy for the aliased type.
    static
    Params
    to_underlying_arguments(Arguments const& args) {
        CUTLASS_TRACE_HOST("to_underlying_arguments():");

        // Get CU count if needed, otherwise use user supplied CU count
        int cu_count = args.hw_info.cu_count;
        if (cu_count <= 0) {
            CUTLASS_TRACE_HOST("  WARNING: Arguments do not include a valid CU count.\n"
                "  For optimal performance, populate the arguments KernelHardwareInfo struct with the CU count.");
            cu_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(args.hw_info.device_id);
        }

        CUTLASS_TRACE_HOST("to_underlying_arguments(): Setting persistent grid CU count to " << cu_count);

        cutlass::KernelHardwareInfo hw_info{args.hw_info.device_id, cu_count};
        return {
            CollectiveMainloop::to_underlying_arguments(args.mainloop),
            CollectiveEpilogue::to_underlying_arguments(args.epilogue),
            hw_info,
            TileScheduler::to_underlying_arguments(args.scheduler)
        };
    }

    // Computes the kernel launch grid shape based on runtime parameters
    static dim3
    get_grid_shape(Params const& params) {
        if constexpr (CollectiveMainloop::TightDetLock && !Is_causal) {
            // Spread long ordered loops over fewer heads at once for Q/dO
            // reuse. Each head still visits K tiles in increasing order.
            int64_t const batches = params.mainloop.cu_seqlens_q ? params.scheduler.num_batch : 1;
            int64_t const rows = get<0>(params.mainloop.shape_Q);
            if (!params.mainloop.seqused_q && rows >= batches * 2048) {
                // Long dense grids can reuse Q and dO across more K tiles.
                // Leave short KV and low head-count grids wide to avoid stalls.
                bool const long_dense = !Varlen && params.scheduler.num_head >= 16
                    && rows >= 28672 && params.scheduler.num_blocks >= 224;
                // In long packed MHA, keep adjacent K tiles on the same
                // two heads. Preserve the wider layout for short segments
                // and the original batch dimension and per-head lock order.
                bool const long_packed = Varlen && batches > 1
                    && !std::is_same_v<typename CollectiveEpilogue::Element, float>
                    && params.mainloop.cu_seqlens_k && !params.mainloop.seqused_k
                    && params.scheduler.num_head >= 16 && rows >= batches * 16384
                    && params.scheduler.num_blocks >= 192;
                bool const narrow = long_dense || long_packed || rows >= batches * 49152;
                int const group = narrow || (params.scheduler.num_head % 4 != 0 && rows >= batches * 16384) ? 2 : 4;
                return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.cu_count, group);
            }
        }
        return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.cu_count);
    }

    static dim3
    get_block_shape() {
        return dim3(MaxThreadsPerBlock, 1, 1);
    }

    CUTLASS_DEVICE
    void
    operator()(Params const& params, char* smem_buf) {

        static constexpr int kBlockM = get<0>(TileShape_MNK{});
        static constexpr int kBlockN = get<1>(TileShape_MNK{});

        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        CollectiveMainloop mainloop;
        CollectiveEpilogue epilogue;

        TileScheduler scheduler([&] {
            if constexpr (CollectiveMainloop::AliasPdS) {
                return static_cast<typename TileScheduler::SharedStorage*>(nullptr);
            } else {
                return &shared_storage.smem_scheduler;
            }
        }());
        // Initialize matmul objects.
        TiledMmadKV tiled_mma_dKV;

        scheduler.init_consumer();

        int warp_idx = cutlass::canonical_warp_idx_sync();
        CUTLASS_PRAGMA_NO_UNROLL
        #pragma clang loop licm(disable)
        for (auto work_tile_info = warp_idx == 0 ? scheduler.template get_initial_work</*IsProducerWarp=*/true>(params.scheduler) : scheduler.template get_initial_work</*IsProducerWarp=*/false>(params.scheduler);
             work_tile_info.is_valid(params.scheduler);
             work_tile_info = warp_idx == 0 ? scheduler.template get_next_work</*IsProducerWarp=*/true>(params.scheduler, work_tile_info) : scheduler.template get_next_work</*IsProducerWarp=*/false>(params.scheduler, work_tile_info)) {

            auto block_coord_ = work_tile_info.get_block_coord(params.scheduler);
            auto [n_block, bidh, bidb, _ /*split_idx*/] = block_coord_;
            cute::tuple<int32_t, int32_t, int32_t> block_coord = {n_block, bidh, bidb};

            // dK and dV output accumulator.
            Tensor tdKrdK = partition_fragment_C(tiled_mma_dKV, select<!dKV_swapAB ? 1 : 2, !dKV_swapAB? 2 : 1>(TileShape_MNK{}));
            Tensor tdVrdV = partition_fragment_C(tiled_mma_dKV, select<!dKV_swapAB ? 1 : 2, !dKV_swapAB? 2 : 1>(TileShape_MNK{}));
            bool tile_valid = mainloop.mma(params.mainloop, tdKrdK, tdVrdV, threadIdx.x,
                                           block_coord, shared_storage);
            scheduler.prefetch_next_work(params.scheduler, work_tile_info);
            if (tile_valid) {
                epilogue.store(params.epilogue, tdKrdK, tdVrdV, shared_storage, tiled_mma_dKV,
                               threadIdx.x, block_coord);
            } else {
                epilogue.store_zero(params.epilogue, threadIdx.x, block_coord);
            }
        }

    }

};

#if defined(USE_PPU)
// A column tile belongs to one CTA or two consecutive ranges of Q rows.
// The suffix continues with unscaled FP32 dK/dV so its MMA sequence is
// identical to the unsplit column tile. Every dQ contribution remains
// independent. The two CTAs exchange a flag once each. The second
// arrival owns the remaining rows and is the only writer of dK and dV.
template <class Kernel>
struct FlashAttnBwdQSegments : Kernel {
    CUTLASS_DEVICE void operator()(typename Kernel::Params const& params, char* smem_buf) {
        using Layout = Hd128BwdWorkspace;
        using Tile = typename Kernel::TileShape_MNK;
        static_assert(get<0>(Tile{}) == 64 && get<1>(Tile{}) == 128 && get<2>(Tile{}) == 128);
        static_assert(!Kernel::dKV_swapAB && Kernel::MaxThreadsPerBlock == 256);
        int const cols = params.scheduler.num_blocks;
        int const tasks = params.scheduler.num_head * cols;
        bool const suffix = int(blockIdx.x) >= tasks;
        int const pos = suffix ? int(blockIdx.x) - tasks : int(blockIdx.x);
        bool const part = pos < Layout::kPieces;
        int const rows = 1 + (get<0>(params.mainloop.shape_Q) - 1) / 64;
        // A CU admits two CTAs. On longer grids, let both slots
        // release their prefixes together before the partial wave.
        static_assert(Layout::kPieces % 2 == 0);
        int const shift = tasks > 2 * Layout::kWidth && rows >= 768 ? 1 : 0;
        int const prefix = part ? max(1, int(int64_t(rows) * ((pos >> shift) + 1)
                                      / ((Layout::kPieces >> shift) + 1))) : 0;
        int* flag = params.mainloop.dq_semaphore + (part ? pos : 0);
        if (suffix) {
            // Seeing a one acquires all FP32 stores from the prefix. A zero
            // delegates the suffix to the still-running prefix instead.
            int* ready = reinterpret_cast<int*>(smem_buf);
            if (threadIdx.x == 0) {
                int const old = atomicExch(flag, 1);
                __threadfence();
                *ready = old == 1;
            }
            __syncthreads();
            bool const claimed = *ready;
            __syncthreads();
            if (!claimed) { return; }
        }
        float* carry = part ? reinterpret_cast<float*>(params.mainloop.dq_semaphore
            + Layout::kHeader + pos * Layout::kWords) : nullptr;
        auto& shared = *reinterpret_cast<typename Kernel::SharedStorage*>(smem_buf);
        typename Kernel::CollectiveMainloop mainloop;
        typename Kernel::TiledMmadKV mma;
        Tensor dk = partition_fragment_C(mma, select<1, 2>(Tile{}));
        Tensor dv = partition_fragment_C(mma, select<1, 2>(Tile{}));
        cute::tuple<int32_t, int32_t, int32_t> coord = {pos % cols, pos / cols, 0};
        int const cut = suffix ? -prefix : prefix;
        bool complete = mainloop.template mma<true>(params.mainloop, dk, dv, threadIdx.x,
                                    coord, shared, cut, carry, flag);
        if (complete) {
            typename Kernel::CollectiveEpilogue epilogue;
            epilogue.store(params.epilogue, dk, dv, shared, mma, threadIdx.x, coord);
        }
    }
};
#endif


#ifdef USE_PPU
// One CTA per K tile and batch/head. A private dQ plane removes the
// cross-CTA dependency. dK and dV still follow the original Q loop.
template <class Kernel>
struct FlashAttnBwdPrivateDQ : Kernel {
    CUTLASS_DEVICE void operator()(typename Kernel::Params const& params, char* smem_buf) {
        using Tile = typename Kernel::TileShape_MNK;
        static_assert(!Kernel::dKV_swapAB);
        auto& shared = *reinterpret_cast<typename Kernel::SharedStorage*>(smem_buf);
        typename Kernel::CollectiveMainloop mainloop;
        typename Kernel::TiledMmadKV mma;
        Tensor dk = partition_fragment_C(mma, select<1, 2>(Tile{}));
        Tensor dv = partition_fragment_C(mma, select<1, 2>(Tile{}));
        cute::tuple<int32_t, int32_t, int32_t> coord = {int(blockIdx.x), int(blockIdx.y), int(blockIdx.z)};
        if (mainloop.template mma<false, true>(params.mainloop, dk, dv, threadIdx.x, coord, shared)) {
            typename Kernel::CollectiveEpilogue epilogue;
            epilogue.store(params.epilogue, dk, dv, shared, mma, threadIdx.x, coord);
        }
    }
};

// Preserve the public, unscaled accumulator as well as the usual conversion.
template <class Arch>
struct ReducePrivateDQ {
    using ArchTag = Arch;
    static constexpr int MaxThreadsPerBlock = 128;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    struct Params {
        float const* planes;
        float* out;
        int words, count;
    };
    CUTLASS_DEVICE void operator()(Params const& p, char*) {
        int const i = blockIdx.x * MaxThreadsPerBlock + threadIdx.x;
        float value = 0.f;
        #pragma unroll 16
        for (int n = 0; n < p.count; ++n) {
            value = __fadd_rn(value, p.planes[n * p.words + i]);
        }
        p.out[i] = value;
    }
};
#endif

} // namespace flash
