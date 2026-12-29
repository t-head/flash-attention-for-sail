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
#include "fused_softmax.h"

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
    static constexpr bool Is_fused_softmax = CollectiveMainloop::Is_fused_softmax;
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
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (CollectiveMainloop::GroupPrefix && NumThreads == 256 && CUTE_STATIC_V(get<0>(TileShape_MNK{})) == 128) {
                // Reverse the middle span in each cycle of three spans to reuse KV across heads.
                int const groups = __ldg(params.scheduler.num_splits_dynamic_ptr);
                int const linear = get<1>(block_coord) * groups + groups - 1 - get<2>(block_coord);
                int const span = int(gridDim.x) * 3;
                int const period = linear / span;
                if (period % 3 == 1) {
                    int const start = period * span;
                    int const end = min(start + span, groups * params.scheduler.num_head);
                    int const reversed = end - 1 - (linear - start);
                    get<1>(block_coord) = reversed / groups;
                    get<2>(block_coord) = groups - 1 - reversed % groups;
                }
            }
#endif
            int const bidb = get<2>(block_coord);
            if constexpr (Is_FP8 && !Has_softcap) {
                int const bidh = get<1>(block_coord);
                int const bidh_kv = !PackGQA ? params.mainloop.qhead_per_khead_divmod.divide(bidh) : bidh;
                int descale_bidb = bidb;
                if constexpr (!AppendKV && (Is_QSA || CollectiveMainloop::QsaSingleTile)) {
                    if (params.mainloop.seqlens_rotary != nullptr) {
                        int const row0 = params.mainloop.cu_seqlens_q ? __ldg(params.mainloop.cu_seqlens_q + bidb) : bidb;
                        descale_bidb = __ldg(params.mainloop.seqlens_rotary + row0);
                    }
                }
                float const q_descale = params.mainloop.ptr_q_descale == nullptr ? 1.0f : params.mainloop.ptr_q_descale[descale_bidb * get<0>(params.mainloop.stride_q_descale) + bidh_kv * get<1>(params.mainloop.stride_q_descale)];
                float const k_descale = params.mainloop.ptr_k_descale == nullptr ? 1.0f : params.mainloop.ptr_k_descale[descale_bidb * get<0>(params.mainloop.stride_k_descale) + bidh_kv * get<1>(params.mainloop.stride_k_descale)];
                softmax_scale_log2 *= q_descale * k_descale;
            }
            static constexpr int kNRows_softmax = CollectiveMainloop::QsaReplicateQK
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                               ? kBlockM / 8 : (Is_QSA ? (CollectiveMainloop::GroupPrefix && NumThreads == 256 && kBlockM == 64 ? 8 : 4) * kBlockM / NumThreads
                                                      : 2 * (2 * kBlockM / NumThreads));
#else
                               ? kBlockM / 8 : 2 * (2 * kBlockM / NumThreads);
#endif
            // EXPERIMENT: envelope static_asserts relaxed to probe runtime behavior
            // of the fused leaf on causal/local/softcap/appendkv/QSA/other tiles.
            // static_assert(!Is_fused_softmax || (Is_FP8 && !Is_causal && !Is_local && !Has_softcap
            //               && !AppendKV && !Is_QSA),
            //               "fused softmax: FP8 non-causal, no softcap/appendkv/QSA");
            // static_assert(!Is_fused_softmax || (CUTE_STATIC_V(get<1>(TileShape_MNK{})) % 32 == 0),
            //               "fused ones-column requires the V-direct 32-column atom");
            using SoftmaxT_ = std::conditional_t<Is_fused_softmax,
                               flash::FusedSoftmax<kNRows_softmax>,
                               flash::Softmax<kNRows_softmax, /*Max_offset=*/!Is_FP8 ? 0 : 8>>;
            SoftmaxT_ softmax(softmax_scale_log2);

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

#ifdef FLASHATTENTION_D256_FWD_IMPL
#include "mainloop_fwd_sm80.hpp"

namespace flash {

template <class Fragment>
CUTLASS_DEVICE void d256_team_wait_fragment(Fragment&& fragment) {
    auto words = cute::recast<uint32_t>(fragment);
    #pragma unroll
    for (int i = 0; i < cute::size(words); ++i) {
        asm volatile("" : "+r"(words(i)));
    }
}

// Prefetch the next group of B fragments while the current group issues its MMAs.
template <int Group, bool Bound, int ReleaseGroup = -1, bool HookBeforeLastMma = false, int EarlyLoads = 0,
          class Acc, class A, class B, class Mma, class Load, class Hook>
CUTLASS_DEVICE void d256_team_gemm(Acc& acc, A& a, B& b, Mma mma, Load load, Hook hook) {
    using namespace cute;
    constexpr int n_tiles = decltype(size<1>(b))::value;
    constexpr int total = n_tiles * decltype(size<2>(a))::value;
    static_assert(total % Group == 0);
    static_assert(EarlyLoads <= Group);
    auto load_group = [&](auto group, auto begin, auto count) {
        constexpr int g = decltype(group)::value;
        if constexpr (g * Group < total) {
            for_each(make_int_sequence<decltype(count)::value>{}, [&](auto offset) {
                constexpr int i = g * Group + decltype(begin)::value + decltype(offset)::value;
                load(Int<i % n_tiles>{}, Int<i / n_tiles>{});
            });
        }
    };
    #pragma hggc mmatiestrictly
    {
        load_group(_0{}, _0{}, Int<Group>{});
        for_each(make_int_sequence<total / Group>{}, [&](auto group) {
            constexpr int g = decltype(group)::value;
            if constexpr (EarlyLoads > 0) {
                // Queue a few future B reads before consuming any of this group's registers.
                load_group(Int<g + 1>{}, _0{}, Int<EarlyLoads>{});
            }
            for_each(make_int_sequence<Group>{}, [&](auto offset) {
                constexpr int i = g * Group + decltype(offset)::value;
                d256_team_wait_fragment(b(_, i % n_tiles, i / n_tiles));
            });
            load_group(Int<g + 1>{}, Int<EarlyLoads>{}, Int<Group - EarlyLoads>{});
            // Issue the last V reads before the penultimate MMA group. Its
            // independent work hides the drain before the tile is reused.
            if constexpr (HookBeforeLastMma && g + 2 == total / Group) { __ppu_sched_bound(); }
            for_each(make_int_sequence<Group>{}, [&](auto offset) {
                constexpr int i = g * Group + decltype(offset)::value;
                if constexpr (HookBeforeLastMma && i + Group == total) { hook(); }
                #pragma unroll
                for (int m = 0; m < size<1>(a); ++m) {
                    cute::gemm(mma, a(_, m, i / n_tiles), b(_, i % n_tiles, i / n_tiles),
                               acc(_, m, i % n_tiles));
                }
            });
            if constexpr (Bound) { __ppu_sched_bound(); }
            if constexpr (g == ReleaseGroup) { hook(); }
        });
    }
}

// Four 128-thread teams handle one Q head per team. Teams 0/2
// and 1/3 share tensor units, alternating GEMMs while their partner runs softmax.
template <class Mainloop, class Epilogue, class Scheduler, bool SingleKV>
struct FlashAttnFwdD256Team : FlashAttnFwdSm80<Mainloop, Epilogue, Scheduler> {
    using Base = FlashAttnFwdSm80<Mainloop, Epilogue, Scheduler>;
    using Params = typename Base::Params;
    using SharedStorage = typename Base::SharedStorage;
    using TileShape = typename Mainloop::TileShape_MNK;
    using TileShapePV = typename Mainloop::TileShape_MNK_PV;
    using Element = typename Mainloop::Element;
    using TiledMma = typename Mainloop::TiledMma;
    using SeqlenInfo = typename Mainloop::SeqlenInfo_t;

    static constexpr int kQueryRows = 64;
    static constexpr int kKeyRows = 48;
    static constexpr int kHeadDim = 256;
    static constexpr int kTeams = 4;
    static constexpr int kTeamThreads = 128;
    // A 128-column half of V occupies 12 KiB. On long causal tiles,
    // alternate just the second half, keeping a single copy of K and the
    // first half. Q and the epilogue use the same region outside the loop.
    static constexpr bool LateQkRelease = Mainloop::Varlen || !Mainloop::Is_causal;
    static constexpr bool SplitV = LateQkRelease && Mainloop::Is_causal;
    static constexpr int kHalfV = kKeyRows * kHeadDim / 2;
    struct KVStorage {
        Element v[SplitV ? 3 * kHalfV : kQueryRows * kHeadDim];
        Element k[kKeyRows * kHeadDim];
    };
    union TeamStorage {
        SharedStorage io;
        KVStorage kv;
    };
    static constexpr int kTeamBytes = (sizeof(TeamStorage) + 1023) / 1024 * 1024;
    static_assert(sizeof(Element) == 2 && kHeadDim == 4 * Mainloop::kBlockKGmem);
    static constexpr int NumThreads = kTeamThreads * kTeams;
    static constexpr int MaxThreadsPerBlock = NumThreads;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int SharedStorageSize = kTeamBytes * kTeams;

    static_assert(cute::size<0>(TileShape{}) == kQueryRows && cute::size<1>(TileShape{}) == kKeyRows);
    static_assert(cute::size<2>(TileShape{}) == kHeadDim && SharedStorageSize <= 256 * 1024);
    static_assert(Mainloop::NumMmaThreads == kTeamThreads && Mainloop::Share_QV_Smem);
    static_assert(!Mainloop::Is_local && (Mainloop::Is_causal || !Mainloop::Varlen));
    static_assert(!SingleKV || !LateQkRelease);
    static_assert(!Mainloop::PackGQA && !Mainloop::PagedKV);

    static dim3 get_block_shape() { return dim3(NumThreads, 1, 1); }

    static dim3 get_grid_shape(Params const& params, int /*blocks_per_sm*/ = 1) {
        dim3 grid = Base::get_grid_shape(params);
        bool const pairs = grid.y % kTeams != 0;
        grid.y /= pairs ? 2 : kTeams;
        if (pairs) { grid.x = cute::ceil_div(grid.x, 2u); }
        if (Mainloop::Varlen && params.scheduler.cu_seqlens && grid.z > 1) {
            int const total_rows = cute::get<0>(params.mainloop.shape_Q);
            // One direct slot per sequence plus one slot per interior 64-row
            // boundary in the concatenated tensor. No prefix-sum workspace.
            int const tiles = cute::ceil_div(total_rows, kQueryRows) + params.scheduler.num_batch - 1;
            if (3 * int64_t(tiles) < 2 * int64_t(grid.x) * grid.z) {
                grid.x = tiles;
                grid.z = 1;
            }
        }
        return grid;
    }

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        using namespace cute;
        int const team = __ppu_read_firstlane(threadIdx.x / kTeamThreads);
        int const tid = threadIdx.x % kTeamThreads;
        bool const pairs = LateQkRelease && params.scheduler.num_head % kTeams != 0;
        int const flat_tile = int(blockIdx.x) + int(gridDim.x) * int(blockIdx.y);
        int const slot = flat_tile / int(gridDim.y);
        int const group = SingleKV ? int(blockIdx.y) : flat_tile % int(gridDim.y);
        // For two heads per tile, teams 0/2 and 1/3 own adjacent Q tiles.
        // Both partners in a barrier pair retire together on an odd tail.
        int m_block = SingleKV ? 0 : params.scheduler.num_blocks - 1 - (pairs ? 2 * slot + (team & 1) : slot);
        if (pairs && m_block < 0) { return; }
        int const bidh = pairs ? 2 * group + team / 2 : kTeams * group + team;
        int bidb = blockIdx.z;
        if constexpr (Mainloop::Varlen) {
            if (gridDim.z == 1 && params.scheduler.num_batch > 1) {
                int const* cu = params.scheduler.cu_seqlens;
                int const batches = params.scheduler.num_batch;
                int const extra = int(gridDim.x) - batches;
                // Queue longer causal scans before the cheap first tile of each sequence.
                if (slot >= extra) {
                    bidb = slot - extra;
                    m_block = 0;
                } else {
                    // Search floor(cu / 64) cooperatively. Equal offsets, including
                    // empty sequences, belong to the last matching start.
                    int end = batches;
                    while (bidb + 1 < end) {
                        int const stride = 1 + (end - bidb - 1) / 32;
                        int const mid = bidb + min(unsigned(end - bidb), (threadIdx.x % 32 + 1) * stride);
                        unsigned const mask = __ballot_sync(0xffffffff,
                            mid < end && __ldg(cu + mid) / kQueryRows <= slot);
                        bidb += __popc(mask) * stride;
                        end = bidb + min(end - bidb, stride);
                    }
                    int const start = __ldg(cu + bidb);
                    int const rows = __ldg(cu + bidb + 1) - start;
                    // The interval covers at least ceil(rows / 64) - 1 additional
                    // tiles. Discard any surplus slot instead of repeating tile zero.
                    m_block = cute::ceil_div(rows, kQueryRows) - 1 - (slot - start / kQueryRows);
                    if (m_block <= 0) { return; }
                }
            }
        }
        SeqlenInfo seqlen_info{
            bidb, get<0>(params.mainloop.shape_Q), size<0>(params.mainloop.shape_K),
            get<0>(params.mainloop.shape_K_new), params.mainloop.cu_seqlens_q,
            params.mainloop.cu_seqlens_k, params.mainloop.cu_seqlens_k_new, params.mainloop.seqused_q,
            params.mainloop.seqused_k, params.mainloop.leftpad_k, params.mainloop.seqlens_rotary
#ifdef FA3_HLLM_BUILD
            , params.mainloop.is_generation_phase, params.mainloop.mrope_position_deltas_ptr
#endif
        };
        if (!SingleKV && m_block * kQueryRows >= seqlen_info.seqlen_q) { return; }

        auto& storage = *reinterpret_cast<TeamStorage*>(smem_buf + team * kTeamBytes);
        TiledMma mma;
        auto output = partition_fragment_C(mma, select<0, 1>(TileShapePV{}));
        Softmax<2> softmax(params.mainloop.softmax_scale_log2);
        cute::tuple<int32_t, int32_t, int32_t, int32_t> const coord{m_block, bidh, bidb, 0};
        Epilogue epilogue;
        if (compute(params.mainloop, output, softmax, tid, seqlen_info, coord, storage, team)) {
            epilogue.template store<false, true>(params.epilogue, output, softmax.row_sum, storage.io,
                                                  mma, tid, coord, mma, 4 + team);
        } else {
            epilogue.store_zero(params.epilogue, tid, coord);
        }
    }

private:
    template <class Output>
    CUTLASS_DEVICE static bool compute(
            typename Mainloop::Params const& params, Output& output, Softmax<2>& softmax,
            int thread_idx, SeqlenInfo const& seqlen,
            cute::tuple<int32_t, int32_t, int32_t, int32_t> const& coord,
            TeamStorage& storage, int team) {
        using namespace cute;
        using Blocks = typename Mainloop::BlockMN_t;
        int const m_block = get<0>(coord);
        int const bidh = get<1>(coord);
        int const bidb = get<2>(coord);
        int const bidh_kv = params.qhead_per_khead_divmod.divide(bidh);
        auto [n_min, n_max] = SingleKV ? cute::make_tuple(0, 1) : Blocks::get_n_block_min_max(
            seqlen, m_block, bidb, 0, 1, params.window_size_left, params.window_size_right,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        if (n_min >= n_max) { return false; }

        auto* shared_q = storage.io.tensors.mainloop.smem_q.data();
        auto* shared_k = storage.kv.k;
        auto* shared_v = storage.kv.v;
        auto sQ = make_tensor(make_smem_ptr(shared_q), typename Mainloop::SmemLayoutQ{});
        auto sK = make_tensor(make_smem_ptr(shared_k), typename Mainloop::SmemLayoutK{});
        auto sVt = make_tensor(make_smem_ptr(shared_v), typename Mainloop::SmemLayoutVt{});

        int const batch = Mainloop::Varlen && params.cu_seqlens_q ? 0 : bidb;
        auto mQ = make_tensor(make_gmem_ptr(params.ptr_Q + seqlen.offset_q * get<0>(params.stride_Q)),
                              params.shape_Q_packed, params.stride_Q_packed)(_, _, bidh, batch);
        auto mK = make_tensor(make_gmem_ptr(params.ptr_K + seqlen.offset_k * get<0>(params.stride_K)),
                              params.shape_K, params.stride_K)(_, _, bidh_kv, batch);
        auto shape_v = make_shape(get<0>(params.shape_K), params.headdim_v,
                                  get<2>(params.shape_K), get<3>(params.shape_K));
        auto mV = make_tensor(make_gmem_ptr(params.ptr_V + seqlen.offset_k * get<0>(params.stride_V)),
                              shape_v, params.stride_V)(_, _, bidh_kv, batch);
        auto gQ = local_tile(make_mix_tensor_like(mQ), select<0, 2>(TileShape{}), make_coord(m_block, _0{}));
        auto gK = local_tile(make_mix_tensor_like(mK), select<1, 2>(TileShape{}), make_coord(_, _0{}));
        auto gV = local_tile(make_mix_tensor_like(mV), select<2, 1>(TileShapePV{}), make_coord(_, _0{}));

        typename Mainloop::GmemTiledCopyQ copy_q;
        typename Mainloop::GmemTiledCopyKV copy_k, copy_v;
        copy_q.desc_.init(nullptr, seqlen.seqlen_q, kHeadDim, get<0>(params.stride_Q));
        copy_k.desc_.init(nullptr, seqlen.seqlen_k, kHeadDim, get<0>(params.stride_K));
        copy_v.desc_.init(nullptr, seqlen.seqlen_k, kHeadDim, get<0>(params.stride_V));
        auto q_thread = copy_q.get_thread_slice(thread_idx);
        auto k_thread = copy_k.get_thread_slice(thread_idx);
        auto v_thread = copy_v.get_thread_slice(thread_idx);
        auto src_k = k_thread.partition_S(gK);
        auto dst_k = k_thread.partition_D(sK)(_, _, _, _0{});
        auto src_v = v_thread.partition_S(gV);
        int const warp = __ppu_read_firstlane((threadIdx.x / 32) & 3);

        auto load_k = [&](int block) CUTLASS_LAMBDA_FUNC_INLINE {
            cute::copy(copy_k, src_k(_, _, warp, block), dst_k(_, _, warp));
        };
        auto load_v = [&](int block) CUTLASS_LAMBDA_FUNC_INLINE {
            // Warps 0/1 fill the common half, warps 2/3 select the tail by tile parity.
            int const shift = SplitV ? (warp >> 1) * (block & 1) * kHalfV : 0;
            auto sV = make_tensor(make_smem_ptr(shared_v + shift), typename Mainloop::SmemLayoutV{});
            auto dst_v = v_thread.partition_D(sV)(_, _, _, _0{});
            cute::copy(copy_v, src_v(_, _, warp, block), dst_v(_, _, warp));
        };

        int const team_barrier = 4 + team;
        int const first_barrier = 8 + 2 * (team & 1);
        int const second_barrier = first_barrier + 1;
        bool const first_team = team < 2;
        auto team_sync = [&](auto fence) CUTLASS_LAMBDA_FUNC_INLINE {
            __ppu_sched_bound();
            __ppu_barrier_sync(team_barrier, kTeamThreads, decltype(fence)::value);
            __ppu_sched_bound();
        };
        auto begin_gemm = [&](auto first) CUTLASS_LAMBDA_FUNC_INLINE {
            __ppu_sched_bound();
            if (first_team) {
                if (!decltype(first)::value) {
                    __ppu_barrier_sync(first_barrier, 2 * kTeamThreads, 0);
                }
            } else {
                __ppu_barrier_sync(second_barrier, 2 * kTeamThreads, 0);
            }
            __ppu_sched_bound();
        };
        auto end_gemm = [&](auto last) CUTLASS_LAMBDA_FUNC_INLINE {
            __ppu_sched_bound();
            if (first_team) {
                __ppu_barrier_arrive(second_barrier, 2 * kTeamThreads, 0);
            } else if (!decltype(last)::value) {
                __ppu_barrier_arrive(first_barrier, 2 * kTeamThreads, 0);
            }
        };

        TiledMma mma;
        auto thr_mma = mma.get_slice(thread_idx);
        auto rQ = thr_mma.partition_fragment_A(sQ);
        auto rS = partition_fragment_C(mma, select<0, 1>(TileShape{}));
        auto rK = thr_mma.partition_fragment_B(sK(_, _, _0{}));
        auto rV = thr_mma.partition_fragment_B(sVt(_, _, _0{}));
        auto p_acc = make_tensor(rS.data(), flash::convert_layout_acc_Aregs<TiledMma>(rS.layout()));
        auto rP = make_tensor_like<Element>(p_acc);

        auto tsm_address = [](void const* ptr) CUTLASS_LAMBDA_FUNC_INLINE {
            int base = int(reinterpret_cast<uintptr_t>(ptr) >> 4);
            asm volatile("" : "+r"(base));
            return base;
        };
        int const k16 = tsm_address(shared_k);
        int const v16 = tsm_address(shared_v);
        int block = n_max - 1;

        if (warp == 0) {
            auto src = q_thread.partition_S(gQ);
            auto dst = q_thread.partition_D(sQ);
            cute::copy(copy_q, src, dst);
        }
        cute::cp_async_fence();
        load_k(block);
        cute::cp_async_fence();
        flash::cp_async_wait<1>();
        team_sync(_1{});

        // Q uses the same interleaved 64-column cubes as the K fragments.
        int const q16 = tsm_address(shared_q) + 128 * warp;
        #pragma unroll
        for (int a = 0; a < kHeadDim / 16; ++a) {
            auto r = recast<uint32_t>(rQ(_, 0, a));
            PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(
                reinterpret_cast<int*>(raw_pointer_cast(r.data())),
                q16 + (a / 8) * 2 * (kQueryRows * 8) + a % 8, kQueryRows * 8, 64, 0);
        }
        #pragma unroll
        for (int a = 0; a < kHeadDim / 16; ++a) { d256_team_wait_fragment(rQ(_, 0, a)); }
        team_sync(_1{});
        load_v(block);
        cute::cp_async_fence();

        Mask<kQueryRows, kKeyRows, false, TiledMma> mask(
            thread_idx, seqlen.seqlen_q, seqlen.seqlen_k, params.window_size_left,
            params.window_size_right, 0, params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        int const n_mask = Mainloop::Is_causal ? Blocks::get_n_block_min_causal_local_mask(
            seqlen, m_block, n_min, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod) : n_max;

        auto load_k_fragment = [&](auto n, auto a) CUTLASS_LAMBDA_FUNC_INLINE {
            constexpr int col = decltype(n)::value, k = decltype(a)::value;
            auto r = recast<uint32_t>(rK(_, n, a));
            PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(
                reinterpret_cast<int*>(raw_pointer_cast(r.data())),
                k16 + (k / 8) * 2 * (kKeyRows * 8) + col * 128 + k % 8, 64, kKeyRows * 8, 0);
        };
        auto qk = [&](auto release) CUTLASS_LAMBDA_FUNC_INLINE {
            clear(rS);
            // On long sequences, hand off the tensor unit one fragment group later
            // to reduce contention from the two teams' overlapped QK work.
            d256_team_gemm<6, true, LateQkRelease ? 5 : 4>(rS, rQ, rK, mma, load_k_fragment, release);
        };
        auto pv = [&](int block_v, auto before_last_mma) CUTLASS_LAMBDA_FUNC_INLINE {
            int const tail = SplitV ? (block_v & 1) * (kHalfV * sizeof(Element) / 16) : 0;
            auto load_v_fragment = [&](auto t, auto i) CUTLASS_LAMBDA_FUNC_INLINE {
                constexpr int col = decltype(t)::value, k = decltype(i)::value;
                auto r = recast<uint32_t>(rV(_, t, i));
                PPU0015_TSM_LD_SWZL_IMPL<Element, true, false>()(
                    reinterpret_cast<int*>(raw_pointer_cast(r.data())),
                    v16 + (col / 8) * (2 * kKeyRows * 8 + tail) + k * 128 + col % 8, kKeyRows * 8, 64, 0);
            };
            d256_team_gemm<6, false, -1, true, LateQkRelease ? 2 : 0>(output, rP, rV, mma, load_v_fragment, before_last_mma);
        };

        auto softmax_step = [&](auto first, auto mask_mode, auto check_inf, int key_block) CUTLASS_LAMBDA_FUNC_INLINE {
            constexpr bool First = decltype(first)::value;
            constexpr int Mode = decltype(mask_mode)::value;
            constexpr bool CheckInf = decltype(check_inf)::value;
            if constexpr (Mode == 1) { mask.template apply<true, Mainloop::Is_causal>(rS, m_block, key_block); }
            if constexpr (Mode == 2) { mask.template apply<false, true>(rS, m_block, key_block); }
            auto scale = softmax.template max_get_scale_skip<First, CheckInf>(rS);
            if constexpr (!First) { if (softmax.need_rescale) { softmax.rescale_o(output, scale); } }
            auto scores = make_tensor(rS.data(), flash::convert_layout_acc_rowcol(rS.layout()));
            constexpr int rows = decltype(size<0>(scores))::value;
            constexpr int cols = decltype(size<1>(scores))::value;
            constexpr int slices = decltype(size<2>(p_acc))::value;
            constexpr int cols_per_slice = cols / slices;
            static_assert(cols % slices == 0);
            if constexpr (LateQkRelease) {
                // Both rows use the same scale. Preserve the scalar fused multiply-add
                // and round each result independently before the original exp2.
                static_assert(rows == 2);
                float const maximum0 = softmax.row_max(0), maximum1 = softmax.row_max(1);
                float const offset0 = CheckInf && maximum0 == -INFINITY ? 0.f : maximum0 * softmax.softmax_scale_log2;
                float const offset1 = CheckInf && maximum1 == -INFINITY ? 0.f : maximum1 * softmax.softmax_scale_log2;
                #pragma unroll
                for (int col = 0; col < cols; ++col) {
                    float score0 = scores(0, col), score1 = scores(1, col);
                    asm(
                        "{\n\t"
                        ".reg .b64 score, factor, offset;\n\t"
                        "ppu.mov.b64 score, {%0, %1};\n\t"
                        "ppu.mov.b64 factor, {%2, %2};\n\t"
                        "ppu.mov.b64 offset, {%3, %4};\n\t"
                        "ppu.fma.rtte.f32x2 score, score, factor, offset;\n\t"
                        "ppu.mov.b64 {%0, %1}, score;\n\t"
                        "}"
                        : "+f"(score0), "+f"(score1)
                        : "f"(softmax.softmax_scale_log2), "f"(-offset0), "f"(-offset1));
                    scores(0, col) = score0;
                    scores(1, col) = score1;
                }
            } else {
                #pragma unroll
                for (int row = 0; row < rows; ++row) {
                    float const maximum = softmax.row_max(row);
                    float const offset = CheckInf && maximum == -INFINITY ? 0.f : maximum * softmax.softmax_scale_log2;
                    #pragma unroll
                    for (int col = 0; col < cols; ++col) {
                        scores(row, col) = scores(row, col) * softmax.softmax_scale_log2 - offset;
                    }
                }
            }
            for_each(make_int_sequence<slices>{}, [&](auto slice) {
                constexpr int j = decltype(slice)::value;
                for_each(make_int_sequence<rows * cols_per_slice>{}, [&](auto index) {
                    constexpr int i = decltype(index)::value;
                    constexpr int row = i % rows, col = j * cols_per_slice + i / rows;
                    float const p = exp2f(scores(row, col));
                    scores(row, col) = p;
                    if constexpr (First && col == 0) { softmax.row_sum(row) = p; }
                    else { softmax.row_sum(row) += p; }
                });
                auto src = p_acc(_, _, slice);
                auto dst = rP(_, _, slice);
                flash::convert_type_out(src, dst);
            });
        };

        // A single tile never overwrites K or V. Keep the team-local load
        // waits, but don't serialize independent heads at the GEMM handoffs.
        if constexpr (!SingleKV) { begin_gemm(cute::true_type{}); }
        flash::cp_async_wait<1>();
        team_sync(_0{});
        qk([] {});
        if constexpr (!SingleKV) {
            team_sync(_0{});
            if (block - 1 >= n_min) { load_k(block - 1); }
            cute::cp_async_fence();
            end_gemm(cute::false_type{});
        }
        softmax_step(cute::true_type{}, _1{}, cute::true_type{}, block);
        clear(output);

        auto step = [&](int key_block) CUTLASS_LAMBDA_FUNC_INLINE {
            flash::cp_async_wait<1>();
            begin_gemm(cute::false_type{});
            pv(key_block + 1, [&] {
                // At most seven fragments of the previous tile's tail are
                // still live. The common half was consumed before this
                // barrier. A single V buffer needs a full drain.
                flash::cp_async_wait<0>();
                team_sync(Int<SplitV ? 0 : 1>{});
                load_v(key_block);
                cute::cp_async_fence();
            });
            qk([&] { end_gemm(cute::false_type{}); });
            team_sync(_0{});
            if (key_block - 1 >= n_min) { load_k(key_block - 1); }
            cute::cp_async_fence();
        };

        --block;
        CUTLASS_PRAGMA_NO_UNROLL
        for (; block >= n_mask && block >= n_min; --block) {
            step(block);
            softmax_step(cute::false_type{}, _2{}, cute::true_type{}, block);
        }
        CUTLASS_PRAGMA_NO_UNROLL
        for (; block >= n_min; --block) {
            step(block);
            softmax_step(cute::false_type{}, _0{}, cute::false_type{}, block);
        }

        if constexpr (!SingleKV) { begin_gemm(cute::false_type{}); }
        // Without a next-K group, V is the most recent committed load.
        flash::cp_async_wait<SingleKV ? 0 : 1>();
        team_sync(_0{});
        pv(n_min, [] {});
        if constexpr (!SingleKV) { end_gemm(cute::true_type{}); }
        auto scale = softmax.finalize(1.f);
        softmax.rescale_o(output, scale);

        // Restore the natural output-column order after loading V in swizzled pairs.
        auto permuted = make_fragment_like(output);
        cute::copy(output, permuted);
        #pragma unroll
        for (int chunk = 0; chunk < kHeadDim / 128; ++chunk) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                #pragma unroll
                for (int tile = 0; tile < 4; ++tile) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        int const dst = 8 * chunk + 4 * half + tile;
                        int const src = 8 * chunk + 2 * tile;
                        output(i, 0, dst) = permuted(4 * half + i, 0, src);
                        output(4 + i, 0, dst) = permuted(4 * half + i, 0, src + 1);
                    }
                }
            }
        }
        return true;
    }
};

}  // namespace flash
#endif
