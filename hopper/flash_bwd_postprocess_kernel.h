/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include "cute/tensor.hpp"

#include <cutlass/cutlass.h>
#include <cutlass/array.h>
#include <cutlass/numeric_types.h>
#include <cutlass/numeric_conversion.h>
#include "cutlass/arch/barrier.h"

#include "seqlen.h"
#include "utils.h"

namespace flash {

using namespace cute;

// Defer_CVT_HeaddimSwap: the mainloop CVT + swizzled smem load path leaves the dK/dV accumulators
// with their headdim columns permuted by bit3<->bit6.  The GQA epilogue writes them to
// dKaccum/dVaccum in that permuted state (it has no smem to stage through, and remapping the
// atomicAdd destination across threads is not reliable on PPU), so the un-permutation happens here,
// on the read side, exactly like CollectiveEpilogueBwd does for the non-GQA path.  Only ever set for
// the dK/dV instantiation; dQaccum is already fully compensated inside the mainloop.
#ifdef FLASHATTENTION_D256_BWD
namespace d256_bwd {
#endif

template <class TileShape_MK_, class Element, class ElementAccum, class ArchTag_, int kNThreads, class TiledMma, bool dQ_swapAB,
#ifdef FLASHATTENTION_D256_BWD
          bool Defer_CVT_HeaddimSwap = false, bool OrderedDq = false, bool LocalAccum = false, bool ParallelDq = false, bool CausalDq = true,
          bool FoldLocalDq = false, bool RawLocalDq = false, bool FoldStripedKV = false>
#else
          bool Defer_CVT_HeaddimSwap = false>
#endif
class FlashAttnBwdPostprocessConvertdQ {

public:

    // Type Aliases
    using TileShape_MK = TileShape_MK_;
    using ArchTag = ArchTag_;

    static_assert(ArchTag::kMinComputeCapability >= 75);
    static constexpr bool IsSm90 = ArchTag::kMinComputeCapability >= 90;

#ifdef FLASHATTENTION_D256_BWD
    static constexpr bool DirectPackedDq = OrderedDq && ParallelDq && CausalDq;
#else
    static constexpr bool DirectPackedDq = false;
#endif
    // Split the columns of one packed tile across disjoint CTAs. Each
    // output still has a single owner that visits every plane in K order.
    static constexpr int LaneGroups = DirectPackedDq ? 2 : 1;
    static constexpr int FragmentGroups = DirectPackedDq ? 2 : 1;
    static constexpr int BlocksPerTile = LaneGroups * FragmentGroups;
    static constexpr uint32_t MaxThreadsPerBlock = kNThreads / LaneGroups;
    static constexpr uint32_t MinBlocksPerMultiprocessor = 2;

    static constexpr int kBlockM = get<0>(TileShape_MK{});
    static constexpr int kHeadDim = get<1>(TileShape_MK{});
#ifdef FLASHATTENTION_D256_BWD
    static constexpr bool PlainTile = !IsSm90 && kNThreads == 512 && kHeadDim == 256 &&
        !OrderedDq && !FoldLocalDq && !FoldStripedKV && !LocalAccum && !ParallelDq && !dQ_swapAB;
    static constexpr bool DirectRead = PlainTile && (kBlockM == 64 || kBlockM == 128);
#endif
    static_assert(!IsSm90 || kNThreads % cutlass::NumThreadsPerWarpGroup == 0, "kNThreads must be a multiple of NumThreadsPerWarpGroup");
    static constexpr int NumdQWarpGgroups = kNThreads / cutlass::NumThreadsPerWarpGroup;
    using R2SLayoutAtomdQaccum = std::conditional_t<
        IsSm90,
        Layout<Shape<Int<cutlass::NumThreadsPerWarpGroup>, Int<NumdQWarpGgroups>>>,
        Layout<Shape<Int<kNThreads>>>
    >;
    using R2STiledCopydQaccum = decltype(make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, ElementAccum>{}, R2SLayoutAtomdQaccum{},
                                                         Layout<Shape<Int<IsSm90 ? 4 : 1>>>{}));  // Val layout, 1 or 4 vals per read
    using G2SLayoutAtomdQaccum = Layout<Shape<Int<kNThreads>>>;
    // UniversalCopy instead of AutoVectorizingCopyWithAssumedAlignment as the latter generates cp.async instructions
    using G2STiledCopydQaccum = decltype(make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, ElementAccum>{}, G2SLayoutAtomdQaccum{},
                                                         Layout<Shape<_4>>{}));  // Val layout, 4 vals per read
    // We don't do bound checking for the gmem -> smem load so we just assert here.
    static_assert(IsSm90 || (kBlockM * kHeadDim) % (kNThreads * 4) == 0);
    static constexpr int SmemdQaccumSize = size(TileShape_MK{});
    using SmemLayoutdQaccumFlat = Layout<Shape<Int<SmemdQaccumSize>>>;
    using SmemLayoutdQaccum = std::conditional_t<
        IsSm90,
        Layout<Shape<Int<kBlockM * kHeadDim / NumdQWarpGgroups>, Int<NumdQWarpGgroups>>>,
        Layout<Shape<Int<kBlockM * kHeadDim>>>
    >;

    // We can't just use kHeadDim here. E.g. if MMA shape is 64 x 96 but split across 2 WGs,
    // then setting kBlockKSmem to 32 will cause "Static shape_div failure".
    // We want to treat it as 64 x 48, so kBlockKSmem should be 16.
    static constexpr int MmaShapeN = get<1>(typename TiledMma::AtomShape_MNK{});
    static constexpr int kBlockKSmem = MmaShapeN % 64 == 0 ? 64 : (MmaShapeN % 32 == 0 ? 32 : 16);
    static constexpr int kSwizzle = kBlockKSmem == 64 ? 3 : (kBlockKSmem == 32 ? 2 : 1);
    using SmemLayoutAtomdQ =
        decltype(composition(Swizzle<kSwizzle, 3, 3>{},
                 Layout<Shape<Int<8>, Int<kBlockKSmem>>,
                 Stride<Int<kBlockKSmem>, _1>>{}));
    using SmemLayoutdQ = decltype(tile_to_shape(SmemLayoutAtomdQ{}, TileShape_MK{}));
    using SmemLayoutdQt =
        decltype(cute::composition(SmemLayoutdQ{},
                                   make_layout(make_shape(get<1>(TileShape_MK{}), get<0>(TileShape_MK{})),
                                               make_stride(Int<get<0>(TileShape_MK{})>{}, _1{}))));

    using SmemCopyAtomdQ = Copy_Atom<
#ifndef FLASHATTENTION_DISABLE_SM90
        std::conditional_t<
            IsSm90,
            std::conditional_t<!dQ_swapAB, cute::SM90_U32x4_STSM_N, cute::SM90_U16x8_STSM_T>,
            AutoVectorizingCopyWithAssumedAlignment<128>
        >,
#else
        AutoVectorizingCopyWithAssumedAlignment<128>,
#endif
        Element>;

    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    static constexpr int kGmemThreadsPerRow = cutlass::gcd(kHeadDim / kGmemElemsPerLoad, int(MaxThreadsPerBlock));
    static_assert(MaxThreadsPerBlock % kGmemThreadsPerRow == 0, "MaxThreadsPerBlock must be a multiple of kGmemThreadsPerRow");
    using GmemLayoutAtom = Layout<Shape <Int<MaxThreadsPerBlock / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopy = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    // The bit3<->bit6 headdim swap maps onto thread_idx bit0<->bit3 only for this exact thread
    // layout: each thread covers kGmemElemsPerLoad=8 contiguous headdim elements (so headdim bit3 is
    // the low bit of the column-thread index) and there are 32 column-threads per row (so headdim
    // bit6 is bit3 of the column-thread index).
    static_assert(!Defer_CVT_HeaddimSwap || (kGmemElemsPerLoad == 8 && kGmemThreadsPerRow == 32),
                  "Defer_CVT_HeaddimSwap assumes 8 elements per thread and 32 threads per row");

    struct CUTE_ALIGNAS(128) SharedStorage {
#ifdef FLASHATTENTION_D256_BWD
        cute::array_aligned<ElementAccum, (FoldLocalDq || DirectPackedDq || DirectRead) ? 0 : cute::cosize_v<SmemLayoutdQaccum>> smem_dqacc;
#else
        cute::array_aligned<ElementAccum, cute::cosize_v<SmemLayoutdQaccum>> smem_dqacc;
#endif
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdQ> / BlocksPerTile> smem_dq;
#ifndef FLASHATTENTION_DISABLE_SM90
        alignas(16) cutlass::arch::ClusterTransactionBarrier barrier_dQaccum;
#endif
    };

    static constexpr int SharedStorageSize = sizeof(SharedStorage);

    using ShapedQ = cute::Shape<int32_t, int32_t, int32_t, int32_t>;   // (seqlen_q, d, head, batch)
    using StridedQ = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapedQaccum = cute::Shape<int32_t, int32_t, int32_t>;  // (seqlen_q * d, head, batch)
    using StridedQaccum = cute::Stride<_1, int64_t, int64_t>;

    // Device side arguments
    struct Arguments {
        ElementAccum const* ptr_dQaccum;
        ShapedQaccum const shape_dQaccum;
        StridedQaccum const stride_dQaccum;
        Element* ptr_dQ;
        ShapedQ const shape_dQ;
        StridedQ const stride_dQ;
        float const softmax_scale;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
    };

    // Kernel entry point API
    struct Params {
        ElementAccum const* ptr_dQaccum;
        ShapedQaccum const shape_dQaccum;
        StridedQaccum const stride_dQaccum;
        Element* ptr_dQ;
        ShapedQ const shape_dQ;
        StridedQ const stride_dQ;
        float const softmax_scale;
        int const* cu_seqlens = nullptr;
        int const* seqused = nullptr;
#ifdef FLASHATTENTION_D256_BWD
        D256PackedBwdPlan const* pack_plan = nullptr;
        int causal_offset = 0;
        int first_m = 0;
        struct NoLocalDq {};
        [[no_unique_address]] std::conditional_t<FoldLocalDq, D256LocalDqWorkspace, NoLocalDq> local_dq{};
#endif
    };

    // Convert to underlying arguments. In this case, a simple copy for the aliased type.
    static
    Params
    to_underlying_arguments(Arguments const& args) {
        return {
            args.ptr_dQaccum,
            args.shape_dQaccum,
            args.stride_dQaccum,
            args.ptr_dQ,
            args.shape_dQ,
            args.stride_dQ,
            args.softmax_scale,
            args.cu_seqlens,
            args.seqused
        };
    }

    CUTLASS_DEVICE
    void
    operator()(Params const& params, char* smem_buf) {
        convert(params, smem_buf, blockIdx.z);
    }

    CUTLASS_DEVICE
    void
    convert(Params const& params, char* smem_buf, int bidb) {
        static constexpr int kBlockM = get<0>(TileShape_MK{});
        SharedStorage& shared_storage = *reinterpret_cast<SharedStorage*>(smem_buf);

        Tensor sdQaccum = make_tensor(make_smem_ptr(shared_storage.smem_dqacc.data()), SmemLayoutdQaccum{});
        Tensor sdQaccum_flat = make_tensor(make_smem_ptr(shared_storage.smem_dqacc.data()), SmemLayoutdQaccumFlat{});
        Tensor sdQ = make_tensor(make_smem_ptr(shared_storage.smem_dq.data()), SmemLayoutdQ{});
        Tensor sdQt = make_tensor(make_smem_ptr(shared_storage.smem_dq.data()), SmemLayoutdQt{});

        int const thread_idx = threadIdx.x;
        int m_block = blockIdx.x / BlocksPerTile;
#ifdef FLASHATTENTION_D256_BWD
        if constexpr (ParallelDq) { m_block += params.first_m; }
#endif
        int const bidh = blockIdx.y;

        flash::SeqlenInfo<true /*Varlen*/, kBlockM> seqlen_info(bidb, size<0>(params.shape_dQ), params.cu_seqlens, params.seqused);
        bool const is_varlen = params.cu_seqlens;
        if (is_varlen && m_block * kBlockM >= seqlen_info.seqlen) { return; }

        R2STiledCopydQaccum s2r_tiled_copy_dQaccum;
        auto s2r_thr_copy_dQaccum = s2r_tiled_copy_dQaccum.get_thread_slice(thread_idx);
        TiledMma tiled_mma_dQ;
        Tensor taccdQrdQaccum = partition_fragment_C(tiled_mma_dQ, select<!dQ_swapAB ? 0 : 1, !dQ_swapAB ? 1 : 0>(TileShape_MK{}));
        Tensor tdQrdQaccum = s2r_thr_copy_dQaccum.retile_D(taccdQrdQaccum);

        // Step 1: load dQaccum, folding local contributions directly in registers.
#ifdef FLASHATTENTION_D256_BWD
        auto load_local_dq = [&] {
            if constexpr (FoldLocalDq) {
                // The SM80 accumulator layout has one FP32 element per
                // thread per round. Keep the original K order for each lane.
                constexpr int elements = kBlockM * kHeadDim;
                static_assert(!IsSm90 && kBlockM == 64 && kHeadDim == 256);
                static_assert(elements == kNThreads * CUTE_STATIC_V(size(tdQrdQaccum)));
                auto const* initial = params.ptr_dQaccum + bidb * get<2>(params.stride_dQaccum)
                    + int64_t(bidh) * get<1>(params.stride_dQaccum) + int64_t(m_block) * elements;
                #pragma unroll
                for (int i = 0; i < size(tdQrdQaccum); ++i) {
                    tdQrdQaccum(i) = initial[thread_idx + i * kNThreads];
                }
                auto const& workspace = params.local_dq;
                if (workspace.partials) {
                    int const q_tiles = get<0>(params.shape_dQaccum) / (kBlockM * kHeadDim);
                    auto const* partials = workspace.partials;
                    int first_n, end_n, slot;
                    if constexpr (RawLocalDq) {
                        int const k_tiles = cute::ceil_div(get<0>(params.shape_dQ), 128);
                        int const right = workspace.tiles_before_boundary;
                        int const left = workspace.crossing_tiles;
                        first_n = max(0, (m_block - left) / 2) + D256LocalDqWorkspace::RawPrefixTiles;
                        end_n = min(k_tiles, (m_block + right) / 2 + 1);
                        partials += int64_t(bidh) * workspace.slots_per_boundary * elements;
                        slot = D256LocalDqWorkspace::raw_tail_slots_before(first_n, q_tiles, left, right)
                            + m_block - max(0, 2 * first_n - right);
                    } else if (workspace.stripe_shift > 0) {
                        constexpr int kBlockN = 128;
                        int const k_tiles = cute::ceil_div(get<0>(params.shape_dQ), kBlockN);
                        int const boundary_m = m_block + workspace.tiles_before_boundary;
                        int const stripe = boundary_m >> (workspace.stripe_shift + 1);
                        first_n = stripe << workspace.stripe_shift;
                        int const row = boundary_m - first_n * (kBlockN / kBlockM);
                        // Each Q tile overlaps at most one stripe boundary.
                        if (stripe == 0 || first_n >= k_tiles || row >= workspace.crossing_tiles) {
                            return;
                        }
                        end_n = min(k_tiles, first_n + row / 2 + 1);
                        int const boundaries = (k_tiles - 1) >> workspace.stripe_shift;
                        partials += (int64_t(bidh) * boundaries + stripe - 1) * workspace.slots_per_boundary * elements;
                        slot = ((row + 1) / 2) * (row / 2 + 1);
                    } else {
                        first_n = max(0, (m_block - workspace.crossing_tiles) / 2) + 1;
                        end_n = m_block / 2 + 1;
                        partials += int64_t(bidh) * workspace.slots_per_boundary * elements;
                        slot = D256LocalDqWorkspace::short_slots_before(
                            first_n, q_tiles, workspace.crossing_tiles) + m_block - 2 * first_n;
                    }
                    for (int n = first_n; n < end_n; ++n) {
                        auto const* plane = partials + int64_t(slot) * elements;
                        #pragma unroll
                        for (int i = 0; i < size(tdQrdQaccum); ++i) {
                            tdQrdQaccum(i) = __fadd_rn(tdQrdQaccum(i), plane[thread_idx + i * kNThreads]);
                        }
                        if constexpr (RawLocalDq) {
                            slot += min(q_tiles, 2 * (n + 1 - D256LocalDqWorkspace::RawPrefixTiles) + workspace.crossing_tiles)
                                - max(0, 2 * (n + 1) - workspace.tiles_before_boundary);
                        } else if (workspace.stripe_shift > 0) {
                            ++slot;
                        } else {
                            slot += min(workspace.crossing_tiles, q_tiles - 2 * n) - 2;
                        }
                    }
                }
            }
        };
        if constexpr (FoldStripedKV) {
            // Fold only the live Q-head planes for this KV head.
            static_assert(kBlockM == 128 && kHeadDim == 256 && !IsSm90);
            constexpr int vectors = kBlockM * kHeadDim / 4;
            int64_t const stride = get<0>(params.shape_dQaccum) / 4;
            auto const* base = reinterpret_cast<const float4*>(params.ptr_dQaccum)
                + int64_t(seqlen_info.offset_padded + m_block * kBlockM) * (kHeadDim / 4);
            auto* out = reinterpret_cast<float4*>(shared_storage.smem_dqacc.data());
            // Inactive sequences have already been reduced into plane zero.
            bool const live = seqlen_info.seqlen > params.first_m * (kBlockM / 2);
            #pragma unroll 4
            for (int i = thread_idx; i < vectors; i += kNThreads) {
                float4 x = base[i];
                if (live) {
                    #pragma unroll 3
                    for (int j = 1; j < get<1>(params.shape_dQaccum); ++j) {
                        float4 const y = base[i + j * stride];
                        x.x += y.x;
                        x.y += y.y;
                        x.z += y.z;
                        x.w += y.w;
                    }
                }
                out[i] = x;
            }
            __syncthreads();
        } else if constexpr (OrderedDq) {
            constexpr int parts = 9;
            constexpr int key_tile = 128;
            constexpr int tile_vectors = kBlockM * kHeadDim / 4;
            static_assert(!IsSm90 && kBlockM == 64 && kHeadDim == 256);
            const auto* source = reinterpret_cast<const float4*>(params.ptr_dQaccum);
            auto* destination = reinterpret_cast<float4*>(shared_storage.smem_dqacc.data());
            const int heads = get<1>(params.shape_dQaccum);
            if constexpr (ParallelDq) {
                constexpr int vectors_per_thread = tile_vectors / kNThreads;
                static_assert(tile_vectors % kNThreads == 0);
                auto const* group = &params.pack_plan->groups[bidb * heads + bidh];
                int const planes = __ld_smem(&group->parts);
                if constexpr (DirectPackedDq) {
                    // dQ's FP32 layout has a scalar for each lane at each
                    // fragment index. Fold planes in order into that register
                    // and avoid the FP32 store/barrier/reload through TSM.
                    constexpr int elements = kBlockM * kHeadDim;
                    constexpr int count = CUTE_STATIC_V(size(tdQrdQaccum)) / FragmentGroups;
                    static_assert(elements == kNThreads * count * FragmentGroups);
                    // The producer stores [fragment index][512 lanes]. In
                    // D256GradLayout the high fragment bit selects 128
                    // columns and each lane group covers 64 of those.
                    static_assert(!dQ_swapAB && !Defer_CVT_HeaddimSwap && kNThreads == 512);
                    constexpr int Width = kHeadDim / BlocksPerTile;
                    constexpr int Vec = 16 / sizeof(Element);
                    static_assert(Width * kBlockM == MaxThreadsPerBlock * count && Vec == 8);
                    int const group_id = blockIdx.x % BlocksPerTile;
                    int const lane = thread_idx + (group_id % LaneGroups) * MaxThreadsPerBlock
                        + (group_id / LaneGroups) * count * kNThreads;
                    auto partial = make_tensor<float>(Int<count>{});
                    int const first_id = __ld_smem(&group->first_job);
                    // The planner preserves logical K order. A link contains
                    // the physical parent in its low byte and an optional
                    // one-based tail index in its upper byte.
                    auto resolve = [&](int part) {
                        int const j = first_id + part;
                        if (planes >= 0) { return j; }
                        auto const* link = &params.pack_plan->groups[D256PackedBwdPlan::MaxGroups - 1 - j / 2];
                        return (j & 1) ? __ld_smem(&link->parts) : __ld_smem(&link->first_job);
                    };
                    auto load_plane = [&](int code, int begin_m, auto initial) {
                        auto const* job = &params.pack_plan->jobs[code & 255];
                        auto const* plane = params.ptr_dQaccum
                            + (int64_t(__ld_smem(&job->dq_tile_offset)) + m_block - begin_m) * elements;
                        float values[count];
                        #pragma unroll
                        for (int i = 0; i < count; ++i) { values[i] = plane[lane + i * kNThreads]; }
                        // Finish the old partition before adding it to dQ.
                        // Reversing these two additions changes rounding.
                        int const slot = code >> 8;
                        if (slot && m_block >= 2 * __ld_smem(&job->end_n)) {
                            auto const* extra = &params.pack_plan->jobs[slot - 1];
                            int const start = 2 * __ld_smem(&job->end_n);
                            auto const* tail = params.ptr_dQaccum
                                + (int64_t(__ld_smem(&extra->dq_tile_offset)) + m_block - start) * elements;
                            #pragma unroll
                            for (int i = 0; i < count; ++i) {
                                values[i] = __fadd_rn(values[i], tail[lane + i * kNThreads]);
                            }
                        }
                        #pragma unroll
                        for (int i = 0; i < count; ++i) {
                            if constexpr (decltype(initial)::value) { partial(i) = values[i]; }
                            else { partial(i) = __fadd_rn(partial(i), values[i]); }
                        }
                    };
                    load_plane(resolve(0), 0, cute::true_type{});
                    int const active = planes < 0 ? -planes : planes;
                    #pragma unroll 1
                    for (int part = 1; part < active; ++part) {
                        int const code = resolve(part);
                        int const begin_m = __ld_smem(&params.pack_plan->jobs[code & 255].begin_n) * (key_tile / kBlockM);
                        if (m_block < begin_m) { break; }
                        load_plane(code, begin_m, cute::false_type{});
                    }
                    // Use the first lane group's MMA coordinates within
                    // this subtile. Swizzle entire 16-byte vectors so the
                    // final store remains contiguous and naturally aligned.
                    int const n0 = group_id * Width;
                    int const m0 = m_block * kBlockM;
                    auto coord = tiled_mma_dQ.get_thread_slice(thread_idx).partition_C(cute::make_identity_tensor(TileShape_MK{}));
                    auto out = make_tensor(make_gmem_ptr(params.ptr_dQ), params.shape_dQ, params.stride_dQ)(_, _, bidh, !is_varlen ? bidb : 0);
                    auto scratch_idx = [&](int row, int col) {
                        return row * Width + (col ^ ((row % (Width / Vec)) * Vec));
                    };
                    auto* scratch = shared_storage.smem_dq.data();
                    #pragma unroll
                    for (int i = 0; i < count; ++i) { partial(i) *= params.softmax_scale; }
                    auto packed = make_tensor_like<Element>(partial);
                    flash::convert_type_out(partial, packed);
                    #pragma unroll
                    for (int i = 0; i < count; i += 2) {
                        int const row = get<0>(coord(i));
                        int const col = get<1>(coord(i));
                        *reinterpret_cast<uint32_t*>(scratch + scratch_idx(row, col)) = recast<uint32_t>(packed)(i / 2);
                    }
                    __syncthreads();
                    #pragma unroll
                    for (int i = 0; i < count / Vec; ++i) {
                        int const x = thread_idx * Vec + i * MaxThreadsPerBlock * Vec;
                        int const row = x / Width;
                        int const col = x % Width;
                        if (m0 + row < seqlen_info.seqlen) {
                            using Store = cute::uint128_t;
                            auto* ptr = reinterpret_cast<Store*>(&out(seqlen_info.offset + m0 + row, n0 + col));
                            *ptr = *reinterpret_cast<Store const*>(scratch + scratch_idx(row, col));
                        }
                    }
                    return;
                } else {
                    auto const* jobs = params.pack_plan->jobs + __ld_smem(&group->first_job);
                    auto const* first = source + (int64_t(__ld_smem(&jobs[0].dq_tile_offset)) + m_block) * tile_vectors;
                    float4 sum[vectors_per_thread];
                    #pragma unroll
                    for (int i = 0; i < vectors_per_thread; ++i) {
                        sum[i] = first[thread_idx + i * kNThreads];
                    }
                    for (int part = 1; part < planes; ++part) {
                        int const begin_m = CausalDq ? __ld_smem(&jobs[part].begin_n) * (key_tile / kBlockM) : 0;
                        if constexpr (CausalDq) {
                            if (m_block < begin_m) { break; }
                        }
                        auto const* plane = source
                            + (int64_t(__ld_smem(&jobs[part].dq_tile_offset)) + m_block - begin_m) * tile_vectors;
                        #pragma unroll
                        for (int i = 0; i < vectors_per_thread; ++i) {
                            float4 const x = plane[thread_idx + i * kNThreads];
                            sum[i].x += x.x;
                            sum[i].y += x.y;
                            sum[i].z += x.z;
                            sum[i].w += x.w;
                        }
                    }
                    #pragma unroll
                    for (int i = 0; i < vectors_per_thread; ++i) {
                        destination[thread_idx + i * kNThreads] = sum[i];
                    }
                }
            } else {
                int64_t const first = (int64_t(m_block) * heads + bidh) * tile_vectors * parts;
                // A THD chunk can start after the beginning of the K prefix.
                int const last_valid_part = is_varlen
                    ? (m_block * kBlockM + params.causal_offset) / key_tile : parts - 1;
                #pragma unroll
                for (int i = thread_idx; i < tile_vectors; i += kNThreads) {
                    const float4* first_part = source + first + i;
                    float4 sum = first_part[0];
                    #pragma unroll
                    for (int part = 1; part < parts; ++part) {
                        float4 const x = part <= last_valid_part
                            ? first_part[part * tile_vectors] : make_float4(0.f, 0.f, 0.f, 0.f);
                        sum.x += x.x;
                        sum.y += x.y;
                        sum.z += x.z;
                        sum.w += x.w;
                    }
                    destination[i] = sum;
                }
            }
            if constexpr (!DirectPackedDq) { __syncthreads(); }
        } else if constexpr (FoldLocalDq) {
            load_local_dq();
        } else if constexpr (DirectRead) {
            // The producer uses one scalar per lane for each fragment index.
            // Read that layout directly. Neighboring lanes read adjacent words.
            constexpr int elems = kBlockM * kHeadDim;
            static_assert(elems == kNThreads * decltype(size(tdQrdQaccum))::value);
            auto const* tile = params.ptr_dQaccum + (!is_varlen ? bidb : 0) * get<2>(params.stride_dQaccum)
                + int64_t(bidh) * get<1>(params.stride_dQaccum)
                + int64_t(seqlen_info.offset_padded + m_block * kBlockM) * kHeadDim;
            #pragma unroll
            for (int i = 0; i < size(tdQrdQaccum); ++i) {
                tdQrdQaccum(i) = tile[thread_idx + i * kNThreads];
            }
        } else {
            Tensor mdQaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum const*>(params.ptr_dQaccum)),
                                          params.shape_dQaccum, params.stride_dQaccum)(_, bidh, !is_varlen ? bidb : 0);
            int const accum_offset = LocalAccum ? 0 : seqlen_info.offset_padded;
            Tensor gdQaccum = local_tile(domain_offset(make_coord(accum_offset * kHeadDim), mdQaccum), Shape<Int<kBlockM * kHeadDim>>{}, make_coord(m_block));  // (M * K)
#ifndef FLASHATTENTION_DISABLE_SM90
            if constexpr (IsSm90) {  // Use BulkCopy
                static constexpr uint32_t TmaTransactionBytesdQaccum = static_cast<uint32_t>(size(SmemLayoutdQaccumFlat{}) * cute::sizeof_bits_v<ElementAccum> / 8);
                auto bulk_copy = Copy_Traits<SM90_BULK_COPY_AUTO>{};
                // if (thread0()) { print(gdQaccum); printf("\n"); print(sdQaccum_flat); printf("\n"); }
                if (thread_idx == 0) {
                    shared_storage.barrier_dQaccum.init(1 /*numThreads*/);
                    shared_storage.barrier_dQaccum.arrive_and_expect_tx(TmaTransactionBytesdQaccum);
                    copy(bulk_copy.with(*reinterpret_cast<uint64_t*>(&shared_storage.barrier_dQaccum)), gdQaccum, sdQaccum_flat);
                }
                __syncthreads();
                shared_storage.barrier_dQaccum.wait(0);
            } else {
                G2STiledCopydQaccum g2s_tiled_copy_dQaccum;
                auto g2s_thr_copy_dQaccum = g2s_tiled_copy_dQaccum.get_thread_slice(thread_idx);
                Tensor tdQgdQaccumg2s = g2s_thr_copy_dQaccum.partition_S(gdQaccum);
                Tensor tdQsdQaccumg2s = g2s_thr_copy_dQaccum.partition_D(sdQaccum);
                cute::copy(g2s_tiled_copy_dQaccum, tdQgdQaccumg2s, tdQsdQaccumg2s);
                __syncthreads();
            }
#else
            G2STiledCopydQaccum g2s_tiled_copy_dQaccum;
                auto g2s_thr_copy_dQaccum = g2s_tiled_copy_dQaccum.get_thread_slice(thread_idx);
                Tensor tdQgdQaccumg2s = g2s_thr_copy_dQaccum.partition_S(gdQaccum);
                Tensor tdQsdQaccumg2s = g2s_thr_copy_dQaccum.partition_D(sdQaccum);
                cute::copy(g2s_tiled_copy_dQaccum, tdQgdQaccumg2s, tdQsdQaccumg2s);
                __syncthreads();
#endif
        }
#else
        Tensor mdQaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum const*>(params.ptr_dQaccum)),
                                      params.shape_dQaccum, params.stride_dQaccum)(_, bidh, !is_varlen ? bidb : 0);
        Tensor gdQaccum = local_tile(domain_offset(make_coord(seqlen_info.offset_padded * kHeadDim), mdQaccum), Shape<Int<kBlockM * kHeadDim>>{}, make_coord(m_block));  // (M * K)
#ifndef FLASHATTENTION_DISABLE_SM90
        if constexpr (IsSm90) {  // Use BulkCopy
            static constexpr uint32_t TmaTransactionBytesdQaccum = static_cast<uint32_t>(size(SmemLayoutdQaccumFlat{}) * cute::sizeof_bits_v<ElementAccum> / 8);
            auto bulk_copy = Copy_Traits<SM90_BULK_COPY_AUTO>{};
            // if (thread0()) { print(gdQaccum); printf("\n"); print(sdQaccum_flat); printf("\n"); }
            if (thread_idx == 0) {
                shared_storage.barrier_dQaccum.init(1 /*numThreads*/);
                shared_storage.barrier_dQaccum.arrive_and_expect_tx(TmaTransactionBytesdQaccum);
                copy(bulk_copy.with(*reinterpret_cast<uint64_t*>(&shared_storage.barrier_dQaccum)), gdQaccum, sdQaccum_flat);
            }
            __syncthreads();
            shared_storage.barrier_dQaccum.wait(0);
        } else {
            G2STiledCopydQaccum g2s_tiled_copy_dQaccum;
            auto g2s_thr_copy_dQaccum = g2s_tiled_copy_dQaccum.get_thread_slice(thread_idx);
            Tensor tdQgdQaccumg2s = g2s_thr_copy_dQaccum.partition_S(gdQaccum);
            Tensor tdQsdQaccumg2s = g2s_thr_copy_dQaccum.partition_D(sdQaccum);
            cute::copy(g2s_tiled_copy_dQaccum, tdQgdQaccumg2s, tdQsdQaccumg2s);
            __syncthreads();
        }
#else
        G2STiledCopydQaccum g2s_tiled_copy_dQaccum;
            auto g2s_thr_copy_dQaccum = g2s_tiled_copy_dQaccum.get_thread_slice(thread_idx);
            Tensor tdQgdQaccumg2s = g2s_thr_copy_dQaccum.partition_S(gdQaccum);
            Tensor tdQsdQaccumg2s = g2s_thr_copy_dQaccum.partition_D(sdQaccum);
            cute::copy(g2s_tiled_copy_dQaccum, tdQgdQaccumg2s, tdQsdQaccumg2s);
            __syncthreads();
#endif
#endif

        // __syncthreads(); if (cute::thread0()) { print_tensor(sdQaccum); }

        // Step 2: convert the FP32 fragment to fp16/bf16.
#ifdef FLASHATTENTION_D256_BWD
        if constexpr (!FoldLocalDq && !DirectPackedDq && !DirectRead)
#endif
        {
            Tensor tdQsdQaccum = s2r_thr_copy_dQaccum.partition_S(sdQaccum);
            CUTE_STATIC_ASSERT_V(size(taccdQrdQaccum) == size(tdQsdQaccum));
            cute::copy(s2r_tiled_copy_dQaccum, tdQsdQaccum, tdQrdQaccum);
        }
        #pragma unroll
        for (int i = 0; i < size(taccdQrdQaccum); ++i) { taccdQrdQaccum(i) *= params.softmax_scale; }
        // Convert tdQrdQ from fp32 to fp16
        Tensor rdQ = make_tensor_like<Element>(taccdQrdQaccum);
        flash::convert_type_out(taccdQrdQaccum, rdQ);

        // Step 3: Copy dQ from register to smem
        auto smem_tiled_copy_dQ = make_tiled_copy_C(SmemCopyAtomdQ{}, tiled_mma_dQ);
        auto smem_thr_copy_dQ = smem_tiled_copy_dQ.get_thread_slice(thread_idx);
        Tensor taccdQrdQ = smem_thr_copy_dQ.retile_S(rdQ);  // ((Atom,AtomNum), MMA_N, MMA_N)
        // if (cute::thread0()) { print(smem_tiled_copy_dQ); }
        // if (cute::thread0()) { print(smem_thr_copy_dQ); }
        // if (cute::thread0()) { print(sdQ); }
        Tensor taccdQsdQ = smem_thr_copy_dQ.partition_D(cute::conditional_return<!dQ_swapAB>(sdQ, sdQt));  // ((Atom,AtomNum),PIPE_M,PIPE_N)
        cute::copy(smem_tiled_copy_dQ, taccdQrdQ, taccdQsdQ);
        __syncthreads();

        // Step 4: Copy dQ from smem to register to prepare for coalesced write to gmem
        Tensor mdQ = make_tensor(make_gmem_ptr(params.ptr_dQ), params.shape_dQ, params.stride_dQ)(_, _, bidh, !is_varlen ? bidb : 0);
        Tensor gdQ = local_tile(domain_offset(make_coord(seqlen_info.offset, _0{}), mdQ), TileShape_MK{}, make_coord(m_block, _0{}));  // (M, K)
        GmemTiledCopy gmem_tiled_copy_dQ;
        auto gmem_thr_copy_dQ = gmem_tiled_copy_dQ.get_thread_slice(thread_idx);
        // Read from the bit3<->bit6 permuted smem column so that each thread ends up holding the data
        // its own (unpermuted) gmem destination expects.  Only the source slice is redirected; the
        // destination and the predicate coordinates stay on this thread's own slice.
        auto gmem_thr_copy_dQ_src = [&] {
            if constexpr (Defer_CVT_HeaddimSwap) {
                int partner_tid = (thread_idx & ~0x09) | ((thread_idx & 0x01) << 3) | ((thread_idx & 0x08) >> 3);
                return gmem_tiled_copy_dQ.get_thread_slice(partner_tid);
            } else {
                return gmem_tiled_copy_dQ.get_thread_slice(thread_idx);
            }
        }();
        Tensor tdQsdQ = gmem_thr_copy_dQ_src.partition_S(sdQ);    // ((Atom,AtomNum),ATOM_M,ATOM_N)
        Tensor tdQgdQ = gmem_thr_copy_dQ.partition_D(gdQ);

        Tensor tdQrdQ = make_fragment_like(tdQsdQ);
        Tensor tdQcdQ = gmem_thr_copy_dQ.partition_D(cute::make_identity_tensor(TileShape_MK{}));
        Tensor tdQpdQ = make_tensor<bool>(make_shape(size<2>(tdQgdQ)));
        #pragma unroll
        for (int k = 0; k < size(tdQpdQ); ++k) { tdQpdQ(k) = get<1>(tdQcdQ(_0{}, _0{}, k)) < get<1>(params.shape_dQ); }
        // Need to check OOB when reading from smem if kBlockM isn't evenly tiled
        static constexpr bool EvenM = kBlockM % CUTE_STATIC_V(size<0>(GmemLayoutAtom{})) == 0;
        flash::copy</*Is_even_MN=*/EvenM, /*Is_even_K=*/true, /*Clear_OOB_MN=*/false>(
            gmem_tiled_copy_dQ, tdQsdQ, tdQrdQ, tdQcdQ, tdQpdQ, kBlockM);

        // Step 5: Copy dQ from register to gmem
        // Clear_OOB_K must be false since we don't want to write zeros to gmem
        flash::copy</*Is_even_MN=*/false, /*Is_even_K=*/false, /*Clear_OOB_MN=*/false, /*Clear_OOB_K=*/false>(
            gmem_tiled_copy_dQ, tdQrdQ, tdQgdQ, tdQcdQ, tdQpdQ, std::min(seqlen_info.seqlen - m_block * kBlockM, kBlockM)
        );
    }

};

#ifdef FLASHATTENTION_D256_BWD
template <class Convert>
struct FlashAttnBwdPostprocessKvPair {
    using ArchTag = typename Convert::ArchTag;
    static constexpr int MaxThreadsPerBlock = Convert::MaxThreadsPerBlock;
    static constexpr int MinBlocksPerMultiprocessor = Convert::MinBlocksPerMultiprocessor;
    static constexpr int SharedStorageSize = Convert::SharedStorageSize;

    struct Params {
        typename Convert::Params dk;
        typename Convert::Params dv;
    };

    CUTLASS_DEVICE void operator()(Params const& params, char* smem_buf) {
        Convert{}.convert((blockIdx.z & 1) ? params.dv : params.dk, smem_buf, blockIdx.z >> 1);
    }
};

} // namespace d256_bwd
#endif

} // namespace flash
