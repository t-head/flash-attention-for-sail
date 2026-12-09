/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Tri Dao.
 ******************************************************************************/

#pragma once

#include "flash_fwd_kernel_sm80.h"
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
            if constexpr (HookBeforeLastMma && g + 1 == total / Group) { hook(); }
            for_each(make_int_sequence<Group>{}, [&](auto offset) {
                constexpr int i = g * Group + decltype(offset)::value;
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

// Four 128-thread teams handle four Q heads of the same query tile. Teams 0/2
// and 1/3 share tensor units, alternating GEMMs while their partner runs softmax.
template <class Mainloop, class Epilogue, class Scheduler, bool Packed = false, bool LateQkRelease = false>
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
    static constexpr int kTeamBytes = (sizeof(SharedStorage) + 1023) / 1024 * 1024;
    static constexpr int NumThreads = kTeamThreads * kTeams;
    static constexpr int MaxThreadsPerBlock = NumThreads;
    static constexpr int MinBlocksPerMultiprocessor = 1;
    static constexpr int SharedStorageSize = kTeamBytes * kTeams;

    static_assert(cute::size<0>(TileShape{}) == kQueryRows && cute::size<1>(TileShape{}) == kKeyRows);
    static_assert(cute::size<2>(TileShape{}) == kHeadDim && SharedStorageSize <= 256 * 1024);
    static_assert(Mainloop::NumMmaThreads == kTeamThreads && Mainloop::Share_QV_Smem);
    static_assert(Mainloop::Is_causal && (!Packed || Mainloop::Varlen) && !Mainloop::PackGQA && !Mainloop::PagedKV);

    static dim3 get_block_shape() { return dim3(NumThreads, 1, 1); }

    static dim3 get_grid_shape(Params const& params, int /*blocks_per_sm*/ = 1) {
        dim3 grid = Base::get_grid_shape(params);
        if constexpr (Packed) {
            int const total_rows = cute::get<0>(params.mainloop.shape_Q);
            // Each sequence starts at floor(offset / kQueryRows) + sequence.
            // The extra slot keeps successive tails disjoint without a scan.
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
        int const flat_tile = int(blockIdx.x) + int(gridDim.x) * int(blockIdx.y);
        int m_block = params.scheduler.num_blocks - 1 - flat_tile / int(gridDim.y);
        int const bidh = flat_tile % int(gridDim.y) * kTeams + team;
        int bidb = blockIdx.z;
        if constexpr (Packed) {
            if (gridDim.z == 1) {
                int const slot = flat_tile / int(gridDim.y);
                int const* cu = params.scheduler.cu_seqlens;
                auto tile_start = [&](int sequence) {
                    return __ldg(cu + sequence) / kQueryRows + sequence;
                };
                int end = params.scheduler.num_batch;
                while (bidb + 1 < end) {
                    int const mid = bidb + (end - bidb) / 2;
                    if (tile_start(mid) <= slot) { bidb = mid; }
                    else { end = mid; }
                }
                int const rows = __ldg(cu + bidb + 1) - __ldg(cu + bidb);
                m_block = cute::ceil_div(rows, kQueryRows) - 1 - (slot - tile_start(bidb));
                if (m_block < 0) { return; }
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
        if (m_block * kQueryRows >= seqlen_info.seqlen_q) { return; }

        auto& storage = *reinterpret_cast<SharedStorage*>(smem_buf + team * kTeamBytes);
        TiledMma mma;
        auto output = partition_fragment_C(mma, select<0, 1>(TileShapePV{}));
        Softmax<2> softmax(params.mainloop.softmax_scale_log2);
        cute::tuple<int32_t, int32_t, int32_t, int32_t> const coord{m_block, bidh, bidb, 0};
        Epilogue epilogue;
        if (compute(params.mainloop, output, softmax, tid, seqlen_info, coord, storage, team)) {
            auto const barrier = static_cast<cutlass::arch::ReservedNamedBarriers>(4 + team);
            epilogue.store(params.epilogue, output, softmax.row_sum, storage, mma, tid, coord, mma,
                           0 /*team_barrier*/, barrier);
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
            SharedStorage& storage, int team) {
        using namespace cute;
        using Blocks = typename Mainloop::BlockMN_t;
        int const m_block = get<0>(coord);
        int const bidh = get<1>(coord);
        int const bidb = get<2>(coord);
        int const bidh_kv = params.qhead_per_khead_divmod.divide(bidh);
        auto [n_min, n_max] = Blocks::get_n_block_min_max(
            seqlen, m_block, bidb, 0, 1, params.window_size_left, params.window_size_right,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);
        if (n_min >= n_max) { return false; }

        auto* shared_q = storage.tensors.mainloop.smem_q.data();
        auto* shared_k = storage.tensors.mainloop.smem_k.data();
        auto* shared_v = storage.tensors.mainloop.smem_v.data();
        auto sQ = make_tensor(make_smem_ptr(shared_q), typename Mainloop::SmemLayoutQ{});
        auto sK = make_tensor(make_smem_ptr(shared_k), typename Mainloop::SmemLayoutK{});
        auto sV = make_tensor(make_smem_ptr(shared_v), typename Mainloop::SmemLayoutV{});
        auto sVt = make_tensor(make_smem_ptr(shared_v), typename Mainloop::SmemLayoutVt{});

        int const batch = Mainloop::Varlen ? 0 : bidb;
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
        auto dst_v = v_thread.partition_D(sV)(_, _, _, _0{});
        int const warp = __ppu_read_firstlane((threadIdx.x / 32) & 3);

        auto load_k = [&](int block) CUTLASS_LAMBDA_FUNC_INLINE {
            cute::copy(copy_k, src_k(_, _, warp, block), dst_k(_, _, warp));
        };
        auto load_v = [&](int block) CUTLASS_LAMBDA_FUNC_INLINE {
            cute::copy(copy_v, src_v(_, _, warp, block), dst_v(_, _, warp));
        };

        int const team_barrier = 4 + team;
        int const first_barrier = 8 + 2 * (team & 1);
        int const second_barrier = first_barrier + 1;
        // The packed loop knows its first and final handoff at each call site.
        constexpr bool StaticTeamPhases = Packed;
        int const phases = n_max - n_min + 1;
        bool const first_team = team < 2;
        auto team_sync = [&](auto fence) CUTLASS_LAMBDA_FUNC_INLINE {
            __ppu_sched_bound();
            __ppu_barrier_sync(team_barrier, kTeamThreads, decltype(fence)::value);
            __ppu_sched_bound();
        };
        auto begin_gemm = [&](int phase, auto first) CUTLASS_LAMBDA_FUNC_INLINE {
            __ppu_sched_bound();
            if (first_team) {
                if (StaticTeamPhases ? !decltype(first)::value : phase > 0) {
                    __ppu_barrier_sync(first_barrier, 2 * kTeamThreads, 0);
                }
            } else {
                __ppu_barrier_sync(second_barrier, 2 * kTeamThreads, 0);
            }
            __ppu_sched_bound();
        };
        auto end_gemm = [&](int phase, auto last) CUTLASS_LAMBDA_FUNC_INLINE {
            __ppu_sched_bound();
            if (first_team) {
                __ppu_barrier_arrive(second_barrier, 2 * kTeamThreads, 0);
            } else if (StaticTeamPhases ? !decltype(last)::value : phase + 1 < phases) {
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
        int const n_mask = Blocks::get_n_block_min_causal_local_mask(
            seqlen, m_block, n_min, params.window_size_right, params.attention_chunk_divmod,
            params.qhead_per_khead_divmod);

        auto load_k_fragment = [&](auto n, auto a) CUTLASS_LAMBDA_FUNC_INLINE {
            constexpr int col = decltype(n)::value, k = decltype(a)::value;
            auto r = recast<uint32_t>(rK(_, n, a));
            PPU0015_TSM_LD_SWZL_IMPL<Element, false, false>()(
                reinterpret_cast<int*>(raw_pointer_cast(r.data())),
                k16 + (k / 8) * 2 * (kKeyRows * 8) + col * 128 + k % 8, 64, kKeyRows * 8, 0);
        };
        auto load_v_fragment = [&](auto t, auto i) CUTLASS_LAMBDA_FUNC_INLINE {
            constexpr int col = decltype(t)::value, k = decltype(i)::value;
            auto r = recast<uint32_t>(rV(_, t, i));
            PPU0015_TSM_LD_SWZL_IMPL<Element, true, false>()(
                reinterpret_cast<int*>(raw_pointer_cast(r.data())),
                v16 + (col / 8) * 2 * (kKeyRows * 8) + k * 128 + col % 8, kKeyRows * 8, 64, 0);
        };
        auto qk = [&](auto release) CUTLASS_LAMBDA_FUNC_INLINE {
            clear(rS);
            // On long sequences, hand off the tensor unit one fragment group later
            // to reduce contention from the two teams' overlapped QK work.
            d256_team_gemm<6, true, LateQkRelease ? 5 : 4>(rS, rQ, rK, mma, load_k_fragment, release);
        };
        auto pv = [&](auto before_last_mma) CUTLASS_LAMBDA_FUNC_INLINE {
            d256_team_gemm<8, false, -1, true, LateQkRelease ? 2 : 0>(output, rP, rV, mma, load_v_fragment, before_last_mma);
        };

        auto softmax_step = [&](auto first, auto mask_mode, auto check_inf, int key_block) CUTLASS_LAMBDA_FUNC_INLINE {
            constexpr bool First = decltype(first)::value;
            constexpr int Mode = decltype(mask_mode)::value;
            constexpr bool CheckInf = decltype(check_inf)::value;
            if constexpr (Mode == 1) { mask.template apply<true, true>(rS, m_block, key_block); }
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

        begin_gemm(0, cute::true_type{});
        flash::cp_async_wait<1>();
        team_sync(_0{});
        qk([] {});
        team_sync(_0{});
        if (block - 1 >= n_min) { load_k(block - 1); }
        cute::cp_async_fence();
        end_gemm(0, cute::false_type{});
        softmax_step(cute::true_type{}, _1{}, cute::true_type{}, block);
        clear(output);

        auto step = [&](int key_block, int phase) CUTLASS_LAMBDA_FUNC_INLINE {
            flash::cp_async_wait<1>();
            begin_gemm(phase, cute::false_type{});
            pv([&] {
                // The final PV group has its V fragments in registers. Wait
                // for the other warps before reusing the shared-memory tile.
                flash::cp_async_wait<0>();
                team_sync(_0{});
                load_v(key_block);
                cute::cp_async_fence();
            });
            qk([&] { end_gemm(phase, cute::false_type{}); });
            team_sync(_0{});
            if (key_block - 1 >= n_min) { load_k(key_block - 1); }
            cute::cp_async_fence();
        };

        int phase = 1;
        --block;
        CUTLASS_PRAGMA_NO_UNROLL
        for (; block >= n_mask && block >= n_min; --block, ++phase) {
            step(block, phase);
            softmax_step(cute::false_type{}, _2{}, cute::true_type{}, block);
        }
        CUTLASS_PRAGMA_NO_UNROLL
        for (; block >= n_min; --block, ++phase) {
            step(block, phase);
            softmax_step(cute::false_type{}, _0{}, cute::false_type{}, block);
        }

        begin_gemm(phase, cute::false_type{});
        flash::cp_async_wait<1>();
        team_sync(_0{});
        pv([] {});
        end_gemm(phase, cute::true_type{});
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
