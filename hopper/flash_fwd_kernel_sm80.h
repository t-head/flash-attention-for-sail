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

#include "seqlen.h"
#include "utils.h"
#include "softmax.h"

namespace flash {

using namespace cute;

template <class CollectiveMainloop_, class CollectiveEpilogue_, class TileScheduler_, bool TeamPingPong = false>
class FlashAttnFwdSm80 {

public:

    // Type Aliases
    using CollectiveMainloop = CollectiveMainloop_;
    using CollectiveEpilogue = CollectiveEpilogue_;
    static constexpr bool Is_causal = CollectiveMainloop::Is_causal;
    static constexpr bool Is_local = CollectiveMainloop::Is_local;
    static_assert(CollectiveMainloop::Varlen == CollectiveEpilogue::Varlen);
    static constexpr bool Has_softcap = CollectiveMainloop::Has_softcap;
    static constexpr bool Varlen = CollectiveMainloop::Varlen;
    static constexpr bool PagedKV = CollectiveMainloop::PagedKV;
    static constexpr bool Split = CollectiveMainloop::Split;
    static constexpr bool Is_FP8 = CollectiveMainloop::Is_FP8;
    static constexpr bool Transpose_V = CollectiveMainloop::Transpose_V;
    static constexpr bool AppendKV = CollectiveMainloop::AppendKV;
    static constexpr bool PackGQA = CollectiveMainloop::PackGQA;
    static constexpr bool Is_QSA = CollectiveMainloop::Is_QSA;
    static constexpr int NumProducerThreads = CollectiveMainloop::NumProducerThreads;
    using SeqlenInfo_t = typename CollectiveMainloop::SeqlenInfo_t;

    // Mainloop derived types
    using TileShape_MNK = typename CollectiveMainloop::TileShape_MNK;
    using TileShape_MNK_PV = typename CollectiveMainloop::TileShape_MNK_PV;
    using TiledMma = typename CollectiveMainloop::TiledMma;
    // Epilogue MMA view: same as TiledMma except on the zero-shfl FP8
    // V-direct path, where it carries the pi_n-permuted CLayout so O columns
    // land correctly (see CollectiveMainloop::TiledMmaOPerm). On the P3 FP8
    // N-split path it additionally lays the warps out along N (see
    // CollectiveMainloop::TiledMmaOPerm_Nsplit); otherwise identical.
    using TiledMmaEpilogue = typename CollectiveMainloop::TiledMmaOPerm_Nsplit;
    using ArchTag = typename CollectiveMainloop::ArchTag;
    using MainloopArguments = typename CollectiveMainloop::Arguments;
    using MainloopParams = typename CollectiveMainloop::Params;

    // Epilogue derived types
    using EpilogueArguments = typename CollectiveEpilogue::Arguments;
    using EpilogueParams = typename CollectiveEpilogue::Params;

    static_assert(ArchTag::kMinComputeCapability >= 80);

    using TileScheduler = TileScheduler_;
    using TileSchedulerArguments = typename flash::TileSchedulerArguments;
    using TileSchedulerParams = typename TileScheduler::Params;

    static constexpr uint32_t NumThreads = CUTE_STATIC_V(size(TiledMma{}));
    static constexpr uint32_t MaxThreadsPerBlock = TeamPingPong ? 4 * NumThreads : NumThreads;
    static constexpr uint32_t MinBlocksPerMultiprocessor = TeamPingPong ? 1 : (Is_QSA && NumThreads <= 64) ? (256 / NumThreads) : (NumThreads == 128 ? 2 : 1);

    // Kernel level shared memory storage
    // We overlap the shared memory for the mainloop and epilogue. However, we only want smem_o to overlap with smem_v + smem_k and not smem_q
    // and nothing else, so we'll pad in case sizeof(smem_o) > sizeof(smem_v) + sizeof(smem_k).
    static constexpr int mainloop_smem_padding_ = int(sizeof(typename CollectiveEpilogue::TensorStorage))
        - int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_v)))
        - int(sizeof(decltype((typename CollectiveMainloop::TensorStorage{}).smem_k)));
    static constexpr int mainloop_smem_padding = mainloop_smem_padding_ < 0 ? 0 : mainloop_smem_padding_;

    struct CUTE_ALIGNAS(128) TensorStorageWoPadding {
        union {
            typename CollectiveMainloop::TensorStorage mainloop;
            // We want smem_o to line up with the start of smem_v
            typename CollectiveEpilogue::TensorStorage epilogue;
        };
    };
    struct CUTE_ALIGNAS(128) TensorStorageWPadding {
        union {
            struct {
                cute::array<uint32_t, mainloop_smem_padding / sizeof(uint32_t)> padding_;
                typename CollectiveMainloop::TensorStorage mainloop;
            };
            // We want smem_o to line up with the start of smem_v
            typename CollectiveEpilogue::TensorStorage epilogue;
        };
    };
    using TensorStorage = std::conditional_t<(mainloop_smem_padding > 0), TensorStorageWPadding, TensorStorageWoPadding>;

    struct SharedStorage {    // smem_scheduler can be overlap with tensors
        union {
            TensorStorage tensors;
            alignas(16) typename TileScheduler::SharedStorage smem_scheduler;
        };
    };

    static constexpr int SharedStorageSize = (TeamPingPong ? 4 : 1) * sizeof(SharedStorage);

    // Device side arguments
    struct Arguments {
        MainloopArguments mainloop{};
        EpilogueArguments epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerArguments scheduler{};
        int32_t const* qsa_any_fallback_ptr = nullptr;
    };

    // Kernel entry point API
    struct Params {
        MainloopParams mainloop{};
        EpilogueParams epilogue{};
        cutlass::KernelHardwareInfo hw_info{};
        TileSchedulerParams scheduler{};
        int32_t const* qsa_any_fallback_ptr = nullptr;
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
            TileScheduler::to_underlying_arguments(args.scheduler),
            args.qsa_any_fallback_ptr
        };
    }

    // Computes the kernel launch grid shape based on runtime parameters
    static dim3
    get_grid_shape(Params const& params) {
        if constexpr (TeamPingPong) {
            int const h = params.scheduler.num_head;
            int const m_blocks = params.scheduler.num_blocks;
            int const b = params.scheduler.num_batch;
            int const hg = h % 4 == 0 ? h / 4 : (h % 2 == 0 ? h / 2 : h);
            int const mg = h % 4 == 0 ? m_blocks : (h % 2 == 0 ? (m_blocks + 1) / 2 : (m_blocks + 3) / 4);
            if constexpr (Is_causal) {
                return dim3(uint32_t(hg), uint32_t(b), uint32_t(mg));
            } else {
                return dim3(uint32_t(mg), uint32_t(hg), uint32_t(b));
            }
        }
        return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.cu_count * MinBlocksPerMultiprocessor);
    }

#ifdef USE_PPU
    static dim3
    get_grid_shape(Params const& params, int blocks_per_sm) {
        if constexpr (TeamPingPong) { return get_grid_shape(params); }
        return TileScheduler::get_grid_shape(params.scheduler, params.hw_info.cu_count * (blocks_per_sm <= 1 ? MinBlocksPerMultiprocessor : blocks_per_sm));
    }
#endif

    static dim3
    get_block_shape() {
        return dim3(MaxThreadsPerBlock, 1, 1);
    }

    CUTLASS_DEVICE
    void
    operator()(Params const& params, char* smem_buf) {
        if (params.qsa_any_fallback_ptr && __ldg(params.qsa_any_fallback_ptr) == 0) { return; }

        static constexpr int kBlockM = get<0>(TileShape_MNK{});

        CollectiveMainloop mainloop;
        CollectiveEpilogue epilogue;
#if defined(USE_PPU) && USE_AIU
        if constexpr (TeamPingPong) {
            static_assert((!PagedKV || (CollectiveMainloop::PagedKVAiu && CollectiveMainloop::kBlockNPagedPerAiuLoad == 16))
                          && !Split && !PackGQA);
            int const team = __ppu_read_firstlane(threadIdx.x / NumThreads);
            int const tid = threadIdx.x % NumThreads;
            int const h = params.scheduler.num_head;
            constexpr bool LptGrid = Is_causal;
            int const mg_idx = LptGrid ? int(gridDim.z) - 1 - int(blockIdx.z) : int(blockIdx.x);
            int const hg_idx = LptGrid ? int(blockIdx.x) : int(blockIdx.y);
            int const bidb = LptGrid ? int(blockIdx.y) : int(blockIdx.z);
            int head, m, partner_m;
            bool const odd_head = (h & 1) != 0;
            bool share_tiles = CollectiveMainloop::ShareTeamKV;
            if constexpr (CollectiveMainloop::ShareTeamKV && !Is_causal && !Is_local) {
                // Keep the original grid. Partners t and t^2 may share K/V if
                // they address the same KV head or two rows of the same head.
                if ((h & 3) == 0) {
                    int const ratio = params.mainloop.qhead_per_khead_divmod.divisor;
                    if ((ratio & 1) == 0) {
                        head = 4 * hg_idx + (team & 1) * 2 + (team >> 1);
                        m = partner_m = mg_idx;
                    } else if ((params.scheduler.num_blocks & 1) && mg_idx + 1 == params.scheduler.num_blocks) {
                        share_tiles = false;
                        head = 4 * hg_idx + team;
                        m = partner_m = mg_idx;
                    } else {
                        head = 4 * hg_idx + 2 * (mg_idx & 1) + (team & 1);
                        partner_m = mg_idx & ~1;
                        m = partner_m + (team >> 1);
                    }
                } else {
                    head = odd_head ? hg_idx : 2 * hg_idx + (team & 1);
                    partner_m = odd_head ? 4 * mg_idx + 2 * (team & 1) : 2 * mg_idx;
                    m = partner_m + (team >> 1);
                }
            } else if (!odd_head) {
                if constexpr (CollectiveMainloop::ShareTeamKV) {
                    // Causal and local partners need identical Q rows so that
                    // their K tile ranges and barrier counts match. Adjacent
                    // heads share a KV head exactly when the ratio is even.
                    share_tiles = (params.mainloop.qhead_per_khead_divmod.divisor & 1) == 0
                        && params.scheduler.num_blocks >= 16;
                }
                if ((h & 3) == 0) {
                    int group = hg_idx;
                    if constexpr (Is_local && CollectiveMainloop::ShareTeamKV) {
                        // On wide KV rows consecutive Q blocks otherwise hit
                        // the same KV head at a stride of 4 KiB or more.
                        if (share_tiles && get<2>(params.mainloop.shape_K) >= 16) {
                            // Rotate every four Q tiles. XOR only within the
                            // largest power-of-two divisor of the group count
                            // so each row still visits every head exactly once.
                            int const groups = h / 4;
                            int const mask = (groups & -groups) - 1;
                            group ^= (mg_idx >> 2) & mask;
                        }
                    }
                    head = 4 * group + (share_tiles ? (team & 1) * 2 + (team >> 1) : team);
                    m = mg_idx;
                } else {
                    head = 2 * hg_idx + (team >> 1);
                    m = 2 * mg_idx + (team & 1);
                }
                partner_m = m;
            } else {
                share_tiles = false;
                head = hg_idx;
                int const m_off = ((team & 1) << 1) | (team >> 1);
                m = 4 * mg_idx + m_off;
                partner_m = m ^ 1;
            }
            auto& storage = reinterpret_cast<SharedStorage*>(smem_buf)[team];
            Tensor output = partition_fragment_C(TiledMma{}, select<0, 1>(TileShape_MNK_PV{}));
            flash::Softmax<4, 0> softmax(params.mainloop.softmax_scale_log2);
            auto const& p = params.mainloop;
            SeqlenInfo_t lengths{bidb, get<0>(p.shape_Q),
                           !PagedKV ? int(get<0>(p.shape_K)) : int(size<0>(p.shape_K) * size<1>(p.shape_pagetable)), 0,
                           p.cu_seqlens_q, p.cu_seqlens_k, nullptr, p.seqused_q, p.seqused_k, nullptr, nullptr};
            bool const inactive = m * kBlockM >= lengths.seqlen_q;
            if (inactive) {
                if (!share_tiles || partner_m * kBlockM >= lengths.seqlen_q) { return; }
                // An unpaired last tile still needs both teams at the barriers.
                // Reuse its valid Q rows and suppress the duplicate store.
                m = partner_m;
            }
            cute::tuple<int32_t, int32_t, int32_t, int32_t> const coord{m, head, bidb, 0};
            bool valid;
            if constexpr (CollectiveMainloop::ShareTeamKV) {
                valid = share_tiles
                    ? mainloop.template mma_hd128_team<true>(
                        p, output, softmax, tid, lengths, coord, storage, team, partner_m, odd_head)
                    : mainloop.template mma_hd128_team<false>(
                        p, output, softmax, tid, lengths, coord, storage, team, partner_m, odd_head);
            } else {
                valid = mainloop.template mma_hd128_team<false>(
                    p, output, softmax, tid, lengths, coord, storage, team, partner_m, odd_head);
            }
            if (inactive) { return; }
            if (valid) {
                epilogue.template store<false, true>(params.epilogue, output, softmax.row_sum, storage,
                                                      TiledMma{}, tid, coord, TiledMma{}, 4 + team);
            } else {
                epilogue.store_zero(params.epilogue, tid, coord);
            }
            return;
        } else
#endif
        {
        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        TileScheduler scheduler(reinterpret_cast<typename TileScheduler::SharedStorage*>(&shared_storage.smem_scheduler));
        // Initialize matmul objects.
        TiledMma tiled_mma;

        scheduler.init_consumer();

        int warp_idx = cutlass::canonical_warp_idx_sync();
#ifdef USE_PPU
        bool const IsExVarlenQ = [&]() -> bool {
            if constexpr (is_instantiation_of_DynamicPersistentTileSchedulerSM80<TileScheduler>::value) {
                return params.scheduler.varlen_q && params.scheduler.extreme_varlen_q;
            } else {
                return false;
            }
        }();
        bool const IsNotExVarlenQ = [&]() -> bool {
            if constexpr (is_instantiation_of_DynamicPersistentTileSchedulerSM80<TileScheduler>::value) {
                return params.scheduler.varlen_q && !params.scheduler.extreme_varlen_q;
            } else {
                return false;
            }
        }();
        auto is_valid = [&] (TileScheduler::WorkTileInfo& work_tile_info, TileSchedulerParams const& ps) {
            if constexpr (is_instantiation_of_DynamicPersistentTileSchedulerSM80<TileScheduler>::value) {
                return IsExVarlenQ ? work_tile_info.template is_valid</*IsExVarlenQ=*/true>(ps) : work_tile_info.template is_valid</*IsExVarlenQ=*/false>(ps);
            } else {
                return work_tile_info.is_valid(ps);
            }
        };
#endif
        CUTLASS_PRAGMA_NO_UNROLL
        #pragma clang loop licm(disable)
        for (auto work_tile_info = warp_idx == 0 ? scheduler.template get_initial_work</*IsProducerWarp=*/true>(params.scheduler) : scheduler.template get_initial_work</*IsProducerWarp=*/false>(params.scheduler);
#ifdef USE_PPU
             is_valid(work_tile_info, params.scheduler);
#else
             work_tile_info.is_valid(params.scheduler);
#endif
             work_tile_info = warp_idx == 0 ? scheduler.template get_next_work</*IsProducerWarp=*/true>(params.scheduler, work_tile_info) : scheduler.template get_next_work</*IsProducerWarp=*/false>(params.scheduler, work_tile_info)) {
#ifdef USE_PPU
            if constexpr (is_instantiation_of_DynamicPersistentTileSchedulerSM80<TileScheduler>::value) {
                if (IsNotExVarlenQ ? work_tile_info.template is_empty</*IsNotExVarlenQ=*/true>(params.scheduler) : work_tile_info.template is_empty</*IsNotExVarlenQ=*/false>(params.scheduler)) {
                    continue;
                }
            }
#endif
            // Attention output (GEMM-II) accumulator.
            Tensor tOrO = [&]() {
                if constexpr (CollectiveMainloop::Fp8PvNsplit) {
                    // N-split: each warp accumulates all kBlockM rows x
                    // its own contiguous kHeadDimV/kNWarps-column slab
                    // (gemm_rs_sm80_pv_fp8_nsplit). Keep the standard
                    // ((2,2,2), MMA_M, MMA_N) compact atom layout so that
                    // rescale_o_nsplit, permute_output_fp8 and the epilogue
                    // output layout all use the same register convention.
                    static constexpr int kHeadDimV_ = CUTE_STATIC_V(get<1>(TileShape_MNK_PV{}));
                    static constexpr int kNWarps_ = CUTE_STATIC_V(size(TiledMma{})) / 32;
                    return make_tensor<float>(Shape<Shape<_2, _2, _2>, Int<kBlockM / 16>, Int<kHeadDimV_ / kNWarps_ / 16>>{});
                } else {
                    return partition_fragment_C(tiled_mma, select<0, 1>(TileShape_MNK_PV{}));
                }
            }();
            float softmax_scale_log2 = params.mainloop.softmax_scale_log2;
            // If there's tanh softcap, the scaling will be done before tanh.
            auto block_coord = work_tile_info.get_block_coord(params.scheduler);
            int const bidb = get<2>(block_coord);
            if constexpr (Is_FP8 && !Has_softcap) {
                int const bidh = get<1>(block_coord);
                int const bidh_kv = !PackGQA ? params.mainloop.qhead_per_khead_divmod.divide(bidh) : bidh;
                float const q_descale = params.mainloop.ptr_q_descale == nullptr ? 1.0f : params.mainloop.ptr_q_descale[bidb * get<0>(params.mainloop.stride_q_descale) + bidh_kv * get<1>(params.mainloop.stride_q_descale)];
                float const k_descale = params.mainloop.ptr_k_descale == nullptr ? 1.0f : params.mainloop.ptr_k_descale[bidb * get<0>(params.mainloop.stride_k_descale) + bidh_kv * get<1>(params.mainloop.stride_k_descale)];
                softmax_scale_log2 *= q_descale * k_descale;
            }
            flash::Softmax<CollectiveMainloop::QsaReplicateQK
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                               ? kBlockM / 8 : (Is_QSA ? (CollectiveMainloop::GroupPrefix && NumThreads == 256 ? 8 : 4) * kBlockM / NumThreads
                                                      : 2 * (2 * kBlockM / NumThreads)),
#else
                               ? kBlockM / 8 : 2 * (2 * kBlockM / NumThreads),
#endif
                           /*Max_offset=*/!Is_FP8 ? 0 : 8> softmax(softmax_scale_log2);

            SeqlenInfo_t seqlen_info{
                bidb,
                get<0>(params.mainloop.shape_Q),
                !PagedKV ? size<0>(params.mainloop.shape_K)
                         : (Is_QSA ? size<1>(params.mainloop.shape_pagetable)
                                   : size<0>(params.mainloop.shape_K) * size<1>(params.mainloop.shape_pagetable)),
                get<0>(params.mainloop.shape_K_new),
                params.mainloop.cu_seqlens_q, params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new,
                params.mainloop.seqused_q, params.mainloop.seqused_k, params.mainloop.leftpad_k,
                params.mainloop.seqlens_rotary
#ifdef FA3_HLLM_BUILD
                , params.mainloop.is_generation_phase
                , params.mainloop.mrope_position_deltas_ptr
#endif // FA3_HLLM_BUILD
            };
            if constexpr (AppendKV) {
                bool tile_new_valid = mainloop.store_kv_new(
                    params.mainloop, threadIdx.x, shared_storage, seqlen_info, block_coord);
                if (tile_new_valid) { __syncthreads(); }
            }
            bool tile_valid = mainloop.mma(
                params.mainloop, tOrO, softmax, threadIdx.x, seqlen_info, block_coord,
                shared_storage);
            scheduler.prefetch_next_work(params.scheduler, work_tile_info);
            if (tile_valid) {
                // if (threadIdx.x == 128) { printf("Before epilogue, bid.x = %d, bid.y = %d, bid.z = %d, m_block = %d, bidb = %d, split_idx = %d\n", blockIdx.x, blockIdx.y, blockIdx.z, m_block, bidb, split_idx); }
                // LSE coordinates always use the M-split mainloop TiledMma:
                // softmax.row_sum is produced on the QK M-split layout even
                // when TiledMmaEpilogue is N-split.
                epilogue.template store<CollectiveMainloop::UseInterleavedKVLayout || CollectiveMainloop::Group4PairedV>(
                    params.epilogue, tOrO, softmax.row_sum, shared_storage, TiledMmaEpilogue{},
                    threadIdx.x, block_coord, TiledMma{});
            } else {
                // Write 0 to gO and -inf to gLSE.
                epilogue.store_zero(params.epilogue, threadIdx.x, block_coord);
            }
        }
        }

    }

};

} // namespace flash
