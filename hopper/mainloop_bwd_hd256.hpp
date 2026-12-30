/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Tri Dao.
 ******************************************************************************/

#pragma once
#include "mainloop_bwd_sm80.hpp"
#include "tile_scheduler.hpp"

namespace flash {
namespace hd256 {
using namespace cute;
template <class CopyStruct, int RowsPerPiece = 8, class Element, class Desc>
CUTLASS_DEVICE void cvt_aiu_piece_copy(Element *smem, Element const *gmem, Desc desc, int rows, int piece_elems) {
    if (rows > 0) {
        desc.dim_h = min(rows, RowsPerPiece);
        CopyStruct::copy(smem, gmem, desc, 0, 0);
    } else {
        auto *p = reinterpret_cast<cute::uint128_t *>(smem);
        int const n16 = piece_elems * int(sizeof(Element)) / 16;
        for (int i = threadIdx.x % 32; i < n16; i += 32) {
            p[i] = cute::uint128_t{};
        }
    }
}

struct WarpBase {
    int units;
    CUTE_HOST_DEVICE WarpBase get() const { return *this; }
};

// Fold the warp's two dynamic coordinates into the shared-memory base.
// The remaining per-fragment offsets can use immediate addressing. Keep
// the K transpose row intact because its high bit also selects the gait.
template<bool Transpose, bool KeepRow = false, class T>
CUTLASS_DEVICE auto warp_base(T t) {
    auto it = t.data();
    auto take = [](auto &value) {
        if constexpr (is_static<std::decay_t<decltype(value)>>::value) return 0;
        else {
            int n = value;
            value = 0;
            return n;
        }
    };
    int row = KeepRow ? 0 : take(get<Transpose ? 0 : 1>(it.coord_));
    int col = take(get<Transpose ? 1 : 0>(it.coord_));
    WarpBase base{int(reinterpret_cast<uintptr_t>(it.ptr_.get()) >> 4) + ((row * 128 + col) >> 3)};
    using Iter = PtrArithmeticTupleMixIterator<decltype(it.coord_), WarpBase>;
    return make_tensor(Iter(it.coord_, base), t.layout());
}

// Schedule each product with the lookahead that fits its live fragments.
enum class Product { QK, DP, DV, DQ, DK };

template <Product Op, class Acc, class A, class B, class SA, class SB, class MMA, class CopyA, class CopyB, class ThrA,
          class ThrB, class Hook>
CUTLASS_DEVICE void product(Acc &acc, A &a, B &b, SA const &sa, SB const &sb, MMA mma, CopyA ca, CopyB cb, ThrA ta,
                            ThrB tb, Hook hook) {
    constexpr int steps = decltype(size<2>(a))::value;
    constexpr int depthA = Op == Product::DP ? 3 : Op == Product::DQ ? 2 : 1;
    constexpr int depthB = Op == Product::DP ? 2 : depthA;
    auto ra = ta.retile_D(a);
    auto rb = tb.retile_D(b);
    auto loadA = [&](int j) {
        if (j < steps)
            cute::copy(ca, sa(_, _, j), ra(_, _, j));
    };
    auto loadB = [&](int j) {
        if constexpr (Op == Product::QK) {
            if (j == 2 || j == 5 || j == 11 || j == 15) {
                cute::copy(cb, sb(_, 0, j), rb(_, 0, j));
                __ppu_sched_bound();
                cute::copy(cb, sb(_, 1, j), rb(_, 1, j));
                return;
            }
        }
        if (j < steps)
            cute::copy(cb, sb(_, _, j), rb(_, _, j));
    };
    // QK and dQ have B[0] ready. QK also primes both V reads for dP.
    // dV retains dO in registers and primes both dK operands.
#pragma unroll
    for (int j = 0; j < depthA; ++j) {
        if constexpr (Op != Product::DK) loadA(j);
        if constexpr (Op == Product::DQ) {
            if (j > 0) loadB(j);
        }
    }
    auto step = [&](int i) {
        if constexpr (Op == Product::QK) {
            static_assert(steps == 16);
            // Increase lookahead as the previous tile's dQ registers retire.
            if (i <= 4)
                loadA(i + 1);
            if (i == 2)
                __ppu_sched_bound();
            if (i <= 3)
                loadB(i + 1);
            if (i >= 4)
                loadA(i + 2);
            if (i == 11)
                __ppu_sched_bound();
            if (i >= 3)
                loadB(i + 2);
            if (i == 6)
                __ppu_sched_bound();
        } else {
            loadA(i + depthA);
            if constexpr (Op != Product::DV)
                loadB(i + depthB);
        }
        if constexpr (std::is_invocable_v<Hook, int>)
            hook(i);
        if constexpr (Op == Product::QK) {
            if (i == 10)
                __ppu_sched_bound();
            cute::gemm(mma, a(_, 0, i), b(_, 0, i), acc(_, 0, 0));
            if (i == 4 || i == 7)
                __ppu_sched_bound();
            cute::gemm(mma, a(_, 0, i), b(_, 1, i), acc(_, 0, 1));
        } else if constexpr (Op == Product::DV) {
            constexpr int M = decltype(size<1>(acc))::value, N = decltype(size<2>(acc))::value;
            static_assert(M * N == 8 && steps == 4);
            // Retain CuTe's serpentine order and split the final eight instructions.
#pragma unroll
            for (int n = 0; n < N; ++n) {
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    if (i == 3 && n * M + m == 4)
                        __ppu_sched_bound();
                    int row = (n & 1) ? M - 1 - m : m;
                    cute::gemm(mma, a(_, row, i), b(_, n, i), acc(_, row, n));
                }
            }
        } else {
            cute::gemm(mma, a(_, _, i), b(_, _, i), acc);
        }
    };
    if constexpr (Op == Product::DK) {
#pragma hggc mmatiestrictly
        {
#pragma unroll
            for (int i = 0; i < steps; ++i)
                step(i);
        }
    } else {
#pragma unroll
        for (int i = 0; i < steps; ++i)
            step(i);
    }
}

struct Scheduler : SingleTileScheduler<true, false, false, 128> {
    using SingleTileScheduler::SingleTileScheduler;
    // Spread long causal sweeps across four independent query heads.
    static dim3 get_grid_shape(Params const &p, int) { return {unsigned(p.num_blocks * 4), 2, unsigned(p.num_batch)}; }
    template <bool IsProducerWarp = false> CUTLASS_DEVICE WorkTileInfo get_initial_work(Params const &p) const {
        int n = blockIdx.x / 4, b = blockIdx.z;
        int h = 2 * (blockIdx.x % 4) + blockIdx.y;
        int len = __ld_smem(p.cu_seqlens + b + 1) - __ld_smem(p.cu_seqlens + b);
        return {n, h, n * 128 < len ? b : -1, 0};
    }
};

// The two Q stages occupy the space normally reserved for row statistics.
// Keep LSE and dot(O,dO) in registers and prefetch them during dK.
struct Mainloop
    : CollectiveMainloopBwdSm80<2, 1, Shape<_64, _128, _256>, cutlass::bfloat16_t, float, cutlass::arch::PPU0015, true,
                                false, false, true, false, false, false, false, 4, 4, 2, 2, false, true> {
    struct CUTE_ALIGNAS(128) TensorStorage {
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutK>> smem_k;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutV>> smem_v;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutQ>> smem_q;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutdO>> smem_do;
        cute::array_aligned<Element, cute::cosize_v<SmemLayoutPdS>> smem_ds;
        SmemP_t smem_p;
    };

    static_assert(sizeof(TensorStorage) == 256 * 1024);
    template <class SharedStorage, class FrgTensordKV>
    CUTLASS_DEVICE bool mma(Params const &params, FrgTensordKV &tdKrdK, FrgTensordKV &tdVrdV, int thread_idx,
                            cute::tuple<int32_t, int32_t, int32_t> block_coord, SharedStorage &shared_storage) {
        int n_block = get<0>(block_coord);
        int bidh = get<1>(block_coord);
        int bidb = get<2>(block_coord);
        SeqlenInfo_t seqlen_info{bidb,
                                 get<0>(params.shape_Q),
                                 size<0>(params.shape_K),
                                 params.cu_seqlens_q,
                                 params.cu_seqlens_k,
                                 params.seqused_q,
                                 params.seqused_k};
        auto m_block_min_max = BlockMN_t::get_m_block_min_max(seqlen_info, n_block, bidb, params.window_size_left,
                                                              params.window_size_right, 0);
        int const m_block_min = get<0>(m_block_min_max);
        int const m_block_max = get<1>(m_block_min_max);
        if (m_block_max <= m_block_min) {
            return false;
        }
        auto &storage = shared_storage.tensors.mainloop;
        Tensor sQ = make_tensor(make_smem_ptr(storage.smem_q.data()), SmemLayoutQ{});
        Tensor sdO = make_tensor(make_smem_ptr(storage.smem_do.data()), SmemLayoutdO{});
        Tensor sK = make_tensor(make_smem_ptr(storage.smem_k.data()), SmemLayoutK{});
        Tensor sV = make_tensor(make_smem_ptr(storage.smem_v.data()), SmemLayoutV{});
        Tensor sQt = make_tensor(make_smem_ptr(storage.smem_q.data()), SmemLayoutQt{});
        Tensor sdOt = make_tensor(make_smem_ptr(storage.smem_do.data()), SmemLayoutdOt{});
        Tensor sKt = make_tensor(make_smem_ptr(storage.smem_k.data()), SmemLayoutKt{});
        Tensor sPt = make_tensor(make_smem_ptr(storage.smem_p.data()), SmemLayoutPdSt{});
        Tensor sdS = make_tensor(make_smem_ptr(storage.smem_ds.data()), SmemLayoutPdS{});
        Tensor sdS_slice =
            make_tensor(make_smem_ptr(storage.smem_ds.data()), SmemLayoutPdS_R2Slice{});
        Tensor sP_slice =
            make_tensor(make_smem_ptr(storage.smem_p.data()), SmemLayoutPdS_R2Slice{});
        Tensor sdSt = make_tensor(make_smem_ptr(storage.smem_ds.data()), SmemLayoutPdSt{});
        Tensor mQ = make_tensor(make_gmem_ptr(params.ptr_Q), params.shape_Q, params.stride_Q)(_, _, bidh, 0);
        Tensor mdO = make_tensor(make_gmem_ptr(params.ptr_dO), params.shape_dO, params.stride_dO)(_, _, bidh, 0);
        Tensor mLSE =
            make_tensor(make_gmem_ptr(params.ptr_LSE_log2), params.shape_LSE, params.stride_LSE_log2)(_, bidh, 0);
        Tensor mdPsum = make_tensor(make_gmem_ptr(params.ptr_dPsum), params.shape_LSE, params.stride_dPsum)(_, bidh, 0);
        Tensor mdQaccum = make_tensor(make_gmem_ptr(reinterpret_cast<ElementAccum *>(params.ptr_dQaccum)),
                                      params.shape_dQaccum, params.stride_dQaccum)(_, bidh, 0);
        Tensor gLSE = local_tile(domain_offset(make_coord(seqlen_info.offset_q_padded), mLSE),
                                 select<0>(TileShape_MNK{}), make_coord(_));
        Tensor gdPsum = local_tile(domain_offset(make_coord(seqlen_info.offset_q_padded), mdPsum),
                                   select<0>(TileShape_MNK{}), make_coord(_));
        Tensor gdQaccum = local_tile(domain_offset(make_coord(seqlen_info.offset_q_padded * kHeadDim), mdQaccum),
                                     Shape<Int<(kBlockM * kHeadDim)>>{}, make_coord(_));
        auto make_gmem_stats_mma = [&](auto const &g) {
            return make_tensor(g.data(), make_layout(make_shape(Int<kBlockM>{}, Int<kBlockN>{}, size<1>(g)),
                                                     make_stride(_1{}, _0{}, stride<1>(g))));
        };
        Tensor gLSEMma = make_gmem_stats_mma(gLSE);
        Tensor gdPsumMma = make_gmem_stats_mma(gdPsum);
        GmemTiledCopyQ gmem_tiled_copy_Q;
        GmemTiledCopyKV gmem_tiled_copy_K;
        GmemTiledCopyKV gmem_tiled_copy_V;
        GmemTiledCopyQ gmem_tiled_copy_dO;
        R2STiledCopydQaccum r2s_tiled_copy_dQaccum;
        int const dq_tid = thread_idx;
        auto r2s_thr_copy_dQaccum = r2s_tiled_copy_dQaccum.get_thread_slice(dq_tid);
        Tensor tdQgdQaccum = r2s_thr_copy_dQaccum.partition_D(gdQaccum);
        TiledMmaSdP tiled_mma_SdP;
        TiledMmadKV tiled_mma_dKV;
        TiledMmadQ tiled_mma_dQ;
        auto thr_mma_SdP = tiled_mma_SdP.get_thread_slice(thread_idx);
        auto thr_mma_dKV = tiled_mma_dKV.get_thread_slice(thread_idx);
        auto thr_mma_dQ = tiled_mma_dQ.get_thread_slice(dq_tid);
        Tensor tdPrV = mma_partition_fragment_AB<SdP_swapAB>(thr_mma_SdP, sV);
        static constexpr int kBlockNPerAiuLoad = 8;
        gmem_tiled_copy_Q.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockKGmem, 2048);
        gmem_tiled_copy_K.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockNGmem, kHeadDim);
        gmem_tiled_copy_V.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockNGmem, kHeadDim);
        gmem_tiled_copy_dO.desc_.init(nullptr, kBlockNPerAiuLoad, kBlockKGmem, 2048);
        const int warp_idx = __ppu_read_firstlane(threadIdx.x / 32);
        const int tid_thread_slice = warp_idx * 32;

        auto smem_tiled_copy_QdO = make_tiled_copy_A(SmemCopyAtomQ{}, tiled_mma_SdP);
        auto smem_thr_copy_QdO = smem_tiled_copy_QdO.get_thread_slice(tid_thread_slice);
        Tensor tSsQ = warp_base<false>(smem_thr_copy_QdO.partition_S(make_mix_tensor_like(sQ)));
        Tensor tdPsdO = warp_base<false>(smem_thr_copy_QdO.partition_S(make_mix_tensor_like(sdO)));

        auto smem_tiled_copy_KV = make_tiled_copy_B(SmemCopyAtomK{}, tiled_mma_SdP);
        auto smem_thr_copy_KV = smem_tiled_copy_KV.get_thread_slice(tid_thread_slice);
        Tensor tSsK = warp_base<false>(smem_thr_copy_KV.partition_S(make_mix_tensor_like(sK)));
        Tensor tdPsV = warp_base<false>(smem_thr_copy_KV.partition_S(make_mix_tensor_like(sV)));
        auto r2s_tiled_copy_PdS = make_tiled_copy_C(R2SCopyAtomPdS{}, tiled_mma_SdP);

        auto r2s_thr_copy_PdS = r2s_tiled_copy_PdS.get_thread_slice(thread_idx);
        Tensor tdSsdS = r2s_thr_copy_PdS.partition_D(sdS_slice);
        Tensor tPsP = r2s_thr_copy_PdS.partition_D(sP_slice);
        auto smem_tiled_copy_PdSt = make_tiled_copy_A(SmemCopyAtomPdSt_AIU{}, tiled_mma_dKV);
        auto smem_thr_copy_PdSt = smem_tiled_copy_PdSt.get_thread_slice(tid_thread_slice);
        Tensor tdVsPt = warp_base<true>(smem_thr_copy_PdSt.partition_S(make_mix_tensor_like(sPt)));
        Tensor tdKsdSt = warp_base<true>(smem_thr_copy_PdSt.partition_S(make_mix_tensor_like(sdSt)));

        auto smem_tiled_copy_QdOt = make_tiled_copy_B(SmemCopyAtomQt{}, tiled_mma_dKV);
        auto smem_thr_copy_QdOt = smem_tiled_copy_QdOt.get_thread_slice(tid_thread_slice);
        Tensor tdVsdOt = warp_base<true>(smem_thr_copy_QdOt.partition_S(make_mix_tensor_like(sdOt)));
        Tensor tdKsQt = warp_base<true>(smem_thr_copy_QdOt.partition_S(make_mix_tensor_like(sQt)));

        auto smem_tiled_copy_dS = make_tiled_copy_A(SmemCopyAtomdS_AIU{}, tiled_mma_dQ);
        auto smem_thr_copy_dS = smem_tiled_copy_dS.get_thread_slice(tid_thread_slice);
        Tensor tdQsdS = warp_base<false>(smem_thr_copy_dS.partition_S(make_mix_tensor_like(sdS)));

        auto smem_tiled_copy_Kt = make_tiled_copy_B(SmemCopyAtomKVt{}, tiled_mma_dQ);
        auto smem_thr_copy_Kt = smem_tiled_copy_Kt.get_thread_slice(tid_thread_slice);
        Tensor tdQsKt = warp_base<true, true>(smem_thr_copy_Kt.partition_S(make_mix_tensor_like(sKt)));

        auto row_stats = [&](auto g) {
            auto x = group_modes<0, 2>(
                logical_divide(thr_mma_SdP.partition_C(g), Shape<_2>{})(make_coord(_, make_coord(_, _0{})), _, _, _));
            return group_modes<0, 2>(x(make_coord(_0{}, _), _, _0{}, _));
        };
        Tensor tSgLSE = row_stats(gLSEMma);
        Tensor tSgdPsum = row_stats(gdPsumMma);
        int const seqlen_q = seqlen_info.seqlen_q;
        int const seqlen_k = seqlen_info.seqlen_k;
        flash::Mask<kBlockM, kBlockN, false, TiledMmaSdP, SdP_swapAB> mask(
            thread_idx, seqlen_q, seqlen_k, params.window_size_left, params.window_size_right, 0,
            params.attention_chunk_divmod, params.qhead_per_khead_divmod);

        // Each warp copies one 64-column stripe. K/V place adjacent stripes
        // together, while Q/dO interleave pairs of 8-row chunks for transpose loads.
        auto load_kv = [&](auto src, auto dst, auto desc) {
            int const first = seqlen_info.offset_k + n_block * kBlockN;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int n = warp_idx / 4 + i * 4, col = warp_idx % 4;
                int offset = (col / 2) * kBlockN * 128 + n * 1024 + (col % 2) * 512;
                cvt_aiu_piece_copy<Gmem_copy_struct_KV>(dst + offset,
                                                        src + int64_t(first + n * 8) * kHeadDim + col * 64, desc,
                                                        seqlen_k - n_block * kBlockN - n * 8, 512);
            }
        };
        load_kv(params.ptr_V, storage.smem_v.data(), gmem_tiled_copy_V.desc_);
        load_kv(params.ptr_K, storage.smem_k.data(), gmem_tiled_copy_K.desc_);
        flash::cp_async_fence();

        // All 16 warps prime the first tile. Eight warps issue the larger
        // 16-row requests for each subsequent Q and dO tile.
        auto load_rows = [&](auto rows, auto src, Element *dst, auto desc, int block) {
            constexpr int R = decltype(rows)::value, pitch = 8 * kHeadDim;
            using Copy = PPU0015_AIU_LOAD<cute::C<R * 64 * sizeof(Element) * 8>, Element, false, R, 64>;
            desc.dim_h = R;
            int col = warp_idx % 4;
            int first = seqlen_info.offset_q + block * kBlockM;
            auto base = src + first * pitch + col * 64;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                int row = R == 8 ? (warp_idx / 4 + 4 * i) * 8 : (warp_idx / 4 * 2 + i) * 16;
                int offset = (col / 2) * kBlockM * 128 + (col % 2) * 1024 + (row / 16) * 2048 + (row % 16) * 64;
                cvt_aiu_piece_copy<Copy, R>(dst + offset, base + int64_t(row) * pitch, desc,
                                            seqlen_q - block * kBlockM - row, R * 64);
            }
        };
        int m_block = m_block_min;
        load_rows(_8{}, mQ.data().get(), storage.smem_q.data(), gmem_tiled_copy_Q.desc_,
                  m_block);
        cute::cp_async_fence();
        load_rows(_8{}, mdO.data().get(), storage.smem_do.data(), gmem_tiled_copy_dO.desc_,
                  m_block);
        cute::cp_async_fence();
        // The first K fragment is read before the loop barrier. Wait for all loader warps.
        flash::cp_async_wait<0>();
        __ppu_barrier_sync(0, NumMmaThreads, 1);
        int smem_pipe_read = 0;
        clear(tdKrdK);
        clear(tdVrdV);
        Tensor tdQrdQ = partition_fragment_C(tiled_mma_dQ, select<0, 2>(TileShape_MNK{}));
        static constexpr int kDQAtomicsTotal = CUTE_STATIC_V(size(tdQrdQ));

        // Undo the CVT permutation by pairing warps eight positions apart.
        auto dq_atomic_bases = [&](int m_blk) {
            Tensor own = tdQgdQaccum(_, _, m_blk);
            constexpr int partner_warp_mask = 256;
            bool const low = (thread_idx & partner_warp_mask) == 0;
            auto r2s_thr_copy_partner = r2s_tiled_copy_dQaccum.get_thread_slice(thread_idx ^ partner_warp_mask);
            Tensor tdQgdQaccum_partner = r2s_thr_copy_partner.partition_D(gdQaccum);
            Tensor par = tdQgdQaccum_partner(_, _, m_blk);
            ElementAccum *p1 = low ? &own(0) : &par(4);
            ElementAccum *p2 = low ? &par(0) : &own(4);
            return cute::make_tuple(p1, p2);
        };
        auto dq_atomics_range = [&](auto const &bases, int i0, int i1) {
            Tensor tdQrdQ_atomic = r2s_thr_copy_dQaccum.retile_S(tdQrdQ);
            Tensor own0 = tdQgdQaccum(_, _, 0);
#pragma unroll
            for (int i = i0; i < i1; ++i) {
                if ((i % 8) < 4) {
                    atomicAdd(cute::get<0>(bases) + (&own0(i) - &own0(0)), tdQrdQ_atomic(i));
                } else {
                    atomicAdd(cute::get<1>(bases) + (&own0(i) - &own0(4)), tdQrdQ_atomic(i));
                }
            }
        };
        Tensor tSrS_x = partition_fragment_C(tiled_mma_SdP, select<0, 1>(TileShape_MNK{}));
        Tensor tSrQ_x = mma_partition_fragment_AB<!SdP_swapAB>(thr_mma_SdP, sQ(_, _, _0{}));
        Tensor tSrK_x = mma_partition_fragment_AB<SdP_swapAB>(thr_mma_SdP, sK);
        Tensor next_lse = make_fragment_like(tSgLSE(_, _0{}));
        Tensor next_dpsum = make_fragment_like(tSgdPsum(_, _0{}));
        auto load_row_stats = [&](int tile, auto &lse, auto &dpsum) {
            cute::copy(tSgLSE(_, tile), lse);
            cute::copy(tSgdPsum(_, tile), dpsum);
        };
        load_row_stats(m_block_min, next_lse, next_dpsum);
        auto bwd_step = [&](int m_block, auto mask_fn) {
            auto &tSrS = tSrS_x;
            clear(tSrS);
            auto &tLSErLSE = (next_lse);
            auto &tLSErdPsum = (next_dpsum);
            flash::cp_async_wait<0>();
            cute::copy(smem_tiled_copy_KV, tSsK(_, _, 0), smem_thr_copy_KV.retile_D(tSrK_x)(_, _, 0));
            __ppu_barrier_sync(0, NumMmaThreads, 0);

            if (warp_idx < 8 && m_block + 1 < m_block_max)
                load_rows(_16{}, mQ.data().get(),
                          storage.smem_q.data() + (1 - smem_pipe_read) * kBlockM * kHeadDim, gmem_tiled_copy_Q.desc_,
                          m_block + 1);
            auto &tSrQ = tSrQ_x;
            auto &tSrK = tSrK_x;
            Tensor tdPrdP = partition_fragment_C(tiled_mma_SdP, select<0, 1>(TileShape_MNK{}));
            clear(tdPrdP);
            Tensor tdPrdO = mma_partition_fragment_AB<!SdP_swapAB>(thr_mma_SdP, sdO(_, _, _0{}));
            auto dq_bases_prev = dq_atomic_bases(m_block > m_block_min ? m_block - 1 : m_block);
            auto prefetch_v = [&](int k) {
                if (k == 14) cute::copy(smem_tiled_copy_KV, tdPsV(_, _, 0), smem_thr_copy_KV.retile_D(tdPrV)(_, _, 0));
                if (k == 15) cute::copy(smem_tiled_copy_KV, tdPsV(_, _, 1), smem_thr_copy_KV.retile_D(tdPrV)(_, _, 1));
            };
            auto S_hook_atm = [&](int k) {
                prefetch_v(k);
                // Distribute all 32 previous-tile dQ atomics over the first 15 QK steps.
                static_assert(kDQAtomicsTotal == 32);
                if (k < 15)
                    dq_atomics_range(dq_bases_prev, 2 * k + (k > 4), 2 * (k + 1) + (k >= 4) + (k >= 14));
            };
            auto S_gemm = [&](auto hook) {
                product<Product::QK>(tSrS, tSrQ, tSrK, tSsQ(_, _, _, (smem_pipe_read)), tSsK, tiled_mma_SdP,
                                     smem_tiled_copy_QdO, smem_tiled_copy_KV, smem_thr_copy_QdO, smem_thr_copy_KV,
                                     hook);
            };
            if (m_block > m_block_min) {
                S_gemm(S_hook_atm);
            } else {
                S_gemm(prefetch_v);
            }
            Tensor scores = make_tensor(tSrS.data(), flash::convert_layout_acc_rowcol<SdP_swapAB>(tSrS.layout()));
            mask_fn(tSrS, m_block);
            Tensor rP = make_tensor_like<Element>(tSrS);
            Tensor tdVrdO = mma_partition_fragment_AB<dKV_swapAB>(thr_mma_dKV, sdOt(_, _, _0{}));
            Tensor tdVsdO_cur = tdVsdOt(_, _, _, 0);

            // Overlap softmax and the dP row correction with the dO x V product.
            constexpr int dotMask = 9, kDotInDP = 2, centerStep = 10, centerMask = 3;
            auto dP_hook_exp = [&](int k) {
                constexpr int kVals = decltype(size(scores))::value;
                constexpr int kSteps = decltype(size<2>(tdPrdO))::value;
                int idx = 0;
#pragma unroll
                for (int mi = 0; mi < size<0>(scores); ++mi) {
#pragma unroll
                    for (int ni = 0; ni < size<1>(scores); ++ni, ++idx) {
                        if (idx * kSteps / kVals == k) {
                            float const x = (scores(mi, ni) * params.softmax_scale_log2 - tLSErLSE(mi));
                            scores(mi, ni) = exp2f(x);
                        }
                    }
                }
                {
                    if (k == centerStep) {
                        Tensor partial = make_tensor(tdPrdP.data(), scores.layout());
#pragma unroll
                        for (int mi = 0; mi < size<0>(partial); ++mi) {
#pragma unroll
                            for (int ni = 0; ni < size<1>(partial); ++ni) {
                                if (centerMask & (1 << (ni / 4)))
                                    partial(mi, ni) -= tLSErdPsum(mi);
                            }
                        }
                    }
                }
                {
                    constexpr int kNd = decltype(size<2>(tdVrdO))::value;
                    int const j = k - (kSteps - kDotInDP);
                    if (j >= 0) {
                        Tensor tdVrdO_cv = smem_thr_copy_QdOt.retile_D(tdVrdO);
#pragma unroll
                        for (int kk = 0; kk < kNd; ++kk) {
                            if (1 - ((dotMask >> kk) & 1) == j) {
                                cute::copy(smem_tiled_copy_QdOt, tdVsdO_cur(_, _, kk), tdVrdO_cv(_, _, kk));
                            }
                        }
                    }
                }
            };
            Tensor tdVrP = mma_partition_fragment_AB<!dKV_swapAB>(thr_mma_dKV, sPt);
            product<Product::DP>(tdPrdP, tdPrdO, tdPrV, tdPsdO(_, _, _, 0), tdPsV, tiled_mma_SdP, smem_tiled_copy_QdO,
                                 smem_tiled_copy_KV, smem_thr_copy_QdO, smem_thr_copy_KV, dP_hook_exp);
            Tensor dS = make_tensor(tdPrdP.data(), scores.layout());
#pragma unroll
            for (int mi = 0; mi < size<0>(dS); ++mi) {
                float const dP_sum_cur = tLSErdPsum(mi);
#pragma unroll
                for (int ni = 0; ni < size<1>(dS); ++ni) {
                    if (!(centerMask & (1 << (ni / 4))))
                        dS(mi, ni) -= dP_sum_cur;
                }
            }
            flash::convert_type_out(tSrS, rP);
            Tensor tPaP = r2s_thr_copy_PdS.retile_S(rP);
            cute::copy(r2s_tiled_copy_PdS, tPaP, tPsP);
            Tensor rdS = make_tensor_like<Element>(tdPrdP);
            flash::convert_type_out(tdPrdP, rdS);
            {
                auto *delta = reinterpret_cast<__ppu_bfloat162 *>(raw_pointer_cast(rdS.data()));
                auto const *probs = reinterpret_cast<__ppu_bfloat162 const *>(raw_pointer_cast(rP.data()));
                CUTLASS_PRAGMA_UNROLL
                for (int j = 0; j < decltype(size(rdS))::value / 2; ++j) {
                    delta[j] = __hmul2(delta[j], probs[j]);
                }
            }
            Tensor tdSadS = r2s_thr_copy_PdS.retile_S(rdS);
            cute::copy(r2s_tiled_copy_PdS, tdSadS, tdSsdS);
            __ppu_barrier_sync(0, NumMmaThreads, 1);
            Tensor tdKrQ = mma_partition_fragment_AB<dKV_swapAB>(thr_mma_dKV, sQt(_, _, _0{}));
            Tensor tdKsQ_cur = tdKsQt(_, _, _, (smem_pipe_read));
            Tensor tdKrdS = mma_partition_fragment_AB<!dKV_swapAB>(thr_mma_dKV, sdSt);
            Tensor tdQrdS = mma_partition_fragment_AB<!dQ_swapAB>(thr_mma_dQ, sdS);
            Tensor tdQrK = mma_partition_fragment_AB<dQ_swapAB>(thr_mma_dQ, sKt);

            // The dP loop has copied all of dO to registers for dV.
            if (warp_idx < 8 && m_block + 1 < m_block_max)
                load_rows(_16{}, mdO.data().get(), storage.smem_do.data(),
                          gmem_tiled_copy_dO.desc_, m_block + 1);
            auto dV_hook = [&](int k) {
                if (k == 1) {
                    cute::cp_async_fence();
                }
                if (k == decltype(size<2>(tdVrP))::value - 1) {
                    cute::copy(smem_tiled_copy_PdSt, tdKsdSt(_, _, 0), smem_thr_copy_PdSt.retile_D(tdKrdS)(_, _, 0));
                    cute::copy(smem_tiled_copy_QdOt, tdKsQ_cur(_, _, 0), smem_thr_copy_QdOt.retile_D(tdKrQ)(_, _, 0));
                }
            };
            product<Product::DV>(tdVrdV, tdVrP, tdVrdO, tdVsPt, tdVsdO_cur, tiled_mma_dKV, smem_tiled_copy_PdSt,
                                 smem_tiled_copy_QdOt, smem_thr_copy_PdSt, smem_thr_copy_QdOt, dV_hook);
            auto dK_hook = [&](int k) {
                if (k == 3) cute::copy(smem_tiled_copy_Kt, tdQsKt(_, _, 0), smem_thr_copy_Kt.retile_D(tdQrK)(_, _, 0));
                if (k == 0 && m_block + 1 < m_block_max) {
                    load_row_stats(m_block + 1, next_lse, next_dpsum);
                }
            };
            product<Product::DK>(tdKrdK, tdKrdS, tdKrQ, tdKsdSt, tdKsQ_cur, tiled_mma_dKV, smem_tiled_copy_PdSt,
                                 smem_tiled_copy_QdOt, smem_thr_copy_PdSt, smem_thr_copy_QdOt, dK_hook);
            clear(tdQrdQ);
            product<Product::DQ>(tdQrdQ, tdQrdS, tdQrK, tdQsdS, tdQsKt, tiled_mma_dQ, smem_tiled_copy_dS,
                                 smem_tiled_copy_Kt, smem_thr_copy_dS, smem_thr_copy_Kt, nullptr);

            smem_pipe_read ^= 1;
        };
        bool const seqlenk_partial = seqlen_k - n_block * kBlockN < kBlockN;
        int const m_block_diag_max =
            ((n_block + 1) * kBlockN - 1 + seqlen_q - seqlen_k - params.window_size_right) / kBlockM + 1;
        auto mask_fn = [&](auto &tSrS, int m_block) {
            if (seqlenk_partial || m_block < m_block_diag_max) {
                mask.template apply<true, Is_causal, false>(tSrS, m_block, n_block);
            }
        };
        CUTLASS_PRAGMA_NO_UNROLL
        for (; m_block < m_block_max; ++m_block) {
            bwd_step(m_block, mask_fn);
        }
        if (m_block > m_block_min) {
            dq_atomics_range(dq_atomic_bases(m_block - 1), 0, kDQAtomicsTotal);
        }
#pragma unroll
        for (int i = 0; i < size(tdKrdK); ++i) {
            tdKrdK(i) *= params.softmax_scale;
        }
        return true;
    }
};
} // namespace hd256
} // namespace flash
