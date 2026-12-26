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

#ifdef FLASHATTENTION_D256_BWD
namespace d256_bwd {

#endif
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
#ifdef FLASHATTENTION_D256_BWD
    struct CUTE_ALIGNAS(128) TensorStorage {
        union {
            typename CollectiveMainloop::TensorStorage mainloop;
            typename CollectiveEpilogue::TensorStorage epilogue;
        };
    };
    struct SharedStorageWithScheduler {
        static constexpr bool AccumulateKv = false;
        TensorStorage tensors;
        alignas(16) typename TileScheduler::SharedStorage smem_scheduler;

    };
    struct SharedStorageWithoutScheduler {
        // The grouped path accumulates dK/dV in FP32. Direct BF16 stores keep
        // the default warp order so neither epilogue needs additional registers.
        static constexpr bool AccumulateKv = [] {
            if constexpr (CollectiveMainloop::PackedD256) {
                return std::is_same_v<typename CollectiveEpilogue::Element, float>;
            } else { return false; }
        }();
        TensorStorage tensors;
    };
    using SharedStorage = std::conditional_t<CollectiveMainloop::DirectRowStats,
        SharedStorageWithoutScheduler, SharedStorageWithScheduler>;
#else
    struct SharedStorageNoScheduler {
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
#endif

    // Pad the per-block dynamic smem request up to the arch's budget; never shrink below
    // what SharedStorage actually occupies.
    static_assert(ArchTag::kMinComputeCapability == 80 || ArchTag::kMinComputeCapability == 89,
                  "No BwdSmemBudget defined for this ArchTag; expected PPU0010 (cc 80) or PPU0015 (cc 89)");
    using SmemBudget = BwdSmemBudget<ArchTag::kMinComputeCapability>;
    static constexpr int SharedStorageSize =
        SmemBudget::kPadToBudget && int(sizeof(SharedStorage)) < SmemBudget::kBudgetBytes
            ? SmemBudget::kBudgetBytes
            : int(sizeof(SharedStorage));
#ifdef FLASHATTENTION_D256_BWD

    static_assert(!CollectiveMainloop::DirectRowStats || SharedStorageSize <= 256 * 1024,
                  "D256 two-stage backward must fit in one PPU shared-memory allocation");
#endif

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

#ifdef FLASHATTENTION_D256_BWD
        auto* scheduler_storage = [&] {
            if constexpr (CollectiveMainloop::DirectRowStats) {
                return static_cast<typename TileScheduler::SharedStorage*>(nullptr);
            } else {
                return &shared_storage.smem_scheduler;
            }
        }();
        TileScheduler scheduler(scheduler_storage);
#else
        TileScheduler scheduler([&] {
            if constexpr (CollectiveMainloop::AliasPdS) {
                return static_cast<typename TileScheduler::SharedStorage*>(nullptr);
            } else {
                return &shared_storage.smem_scheduler;
            }
        }());
#endif
        // Initialize matmul objects.
        TiledMmadKV tiled_mma_dKV;

        scheduler.init_consumer();

        int warp_idx = cutlass::canonical_warp_idx_sync();
#ifdef FLASHATTENTION_D256_BWD
        auto first_tile = [&]() {
            if constexpr (CollectiveMainloop::PlainOrdered && CollectiveMainloop::GroupDq) {
                return scheduler.get_unshifted_work(params.scheduler);
            } else {
                return warp_idx == 0 ? scheduler.template get_initial_work</*IsProducerWarp=*/true>(params.scheduler) : scheduler.template get_initial_work</*IsProducerWarp=*/false>(params.scheduler);
            }
        };
        CUTLASS_PRAGMA_NO_UNROLL
        #pragma clang loop licm(disable)
        for (auto work_tile_info = first_tile();
#else
        CUTLASS_PRAGMA_NO_UNROLL
        #pragma clang loop licm(disable)
        for (auto work_tile_info = warp_idx == 0 ? scheduler.template get_initial_work</*IsProducerWarp=*/true>(params.scheduler) : scheduler.template get_initial_work</*IsProducerWarp=*/false>(params.scheduler);
#endif
             work_tile_info.is_valid(params.scheduler);
             work_tile_info = warp_idx == 0 ? scheduler.template get_next_work</*IsProducerWarp=*/true>(params.scheduler, work_tile_info) : scheduler.template get_next_work</*IsProducerWarp=*/false>(params.scheduler, work_tile_info)) {

            auto block_coord_ = work_tile_info.get_block_coord(params.scheduler);
            auto [n_block, bidh, bidb, _ /*split_idx*/] = block_coord_;
            cute::tuple<int32_t, int32_t, int32_t> block_coord = {n_block, bidh, bidb};

            // dK and dV output accumulator.
            Tensor tdKrdK = partition_fragment_C(tiled_mma_dKV, select<!dKV_swapAB ? 1 : 2, !dKV_swapAB? 2 : 1>(TileShape_MNK{}));
            Tensor tdVrdV = partition_fragment_C(tiled_mma_dKV, select<!dKV_swapAB ? 1 : 2, !dKV_swapAB? 2 : 1>(TileShape_MNK{}));
#ifdef FLASHATTENTION_D256_BWD
            bool const tile_valid = [&] {
                if constexpr (CollectiveMainloop::OwnsDqPartition) {
                    return mainloop.mma(params.mainloop, tdKrdK, tdVrdV, threadIdx.x,
                                        block_coord_, shared_storage);
                } else {
                    return mainloop.mma(params.mainloop, tdKrdK, tdVrdV, threadIdx.x,
                                        block_coord, shared_storage);
                }
            }();
#else
            bool tile_valid = mainloop.mma(params.mainloop, tdKrdK, tdVrdV, threadIdx.x,
                                           block_coord, shared_storage);
#endif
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

#ifdef FLASHATTENTION_D256_BWD
} // namespace d256_bwd

#endif
} // namespace flash
