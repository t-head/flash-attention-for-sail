/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"  // For cutlass::FastDivmod

#include "utils.h"
#include "qsa/dispatch.h"

namespace flash {

using namespace cute;

template <int kBlockM, int kHeadDim, int NumThreads, typename Element, bool Is_QSA=false
          , class QsaConfig = flash::QsaConfig
          >
struct PackGQAManager {
    // We use CpAsync for Q, since TMA doesn't work there
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static constexpr int kGmemElemsPerStore = kGmemElemsPerLoad;
    static_assert(kHeadDim % kGmemElemsPerLoad == 0, "Headdim must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // In the case of PackGQA, this reduces the number of times we need to call divmod.
    static constexpr int kBytePerRow = kHeadDim * sizeof(Element);
    static constexpr int kBlockKGmem = (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32)) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
    static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKV where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
    using GmemCopyAtomCpAsync = cute::Copy_Atom<PPU_CP_ASYNC_CACHEREADONLY_ZFILL<uint128_t>, Element>;
    using GmemLayoutAtom = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                  Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyQCpAsync = decltype(
        make_tiled_copy(GmemCopyAtomCpAsync{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    // Was trying to have each WG loading Q to the rows in sQ that only that WG needs so that we only need
    // to sync within each WG, but didn't seem to be any faster.
    // using GmemLayoutAtomWG = Layout<Shape <Int<128 / kGmemThreadsPerRow>, Int<NumThreads / 128>, Int<kGmemThreadsPerRow> >,
    //     Stride<Int<kGmemThreadsPerRow>, _128, _1>>;
    // using GmemTiledCopyQCpAsyncWG = decltype(
    //     make_tiled_copy(GmemCopyAtomCpAsync{},
    //                     GmemLayoutAtomNew{},
    //                     Layout<Shape<_1, _1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    using GmemTiledCopyO = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtom{},
                        Layout<Shape<_1, Int<kGmemElemsPerStore>>>{}));  // Val layout, 8 or 16 vals per store

#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100 && defined(USE_PPU)
    static constexpr bool kUseComputeOffset = QsaConfig::Bitmask || QsaConfig::GroupPrefix;

    template <int NumThreadsPerRow=kGmemThreadsPerRow, typename Engine, typename Layout, typename TensorC>
    CUTLASS_DEVICE
    static auto
    compute_offset(Tensor<Engine, Layout> const &tensor, TensorC const &tRows,
                   cutlass::FastDivmod const &qhead_per_khead_divmod, int const thread_idx, int const m_block) {
        // tensor of shape ((qhead_per_khead, seqlen_q))
        // Shuffle element offsets rather than raw pointers so the compiler preserves
        // global address-space provenance and emits vectorized vmem.st.b32x4 / vmem.ld.
        static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size(tRows)), NumThreadsPerRow);
        Tensor tPrOff = make_tensor<int64_t>(Shape<Int<NumPtrPerThread>>{});
        #pragma unroll
        for (int i = 0; i < NumPtrPerThread; ++i) {
            int const row = i * NumThreads + get<0>(tRows(thread_idx % NumThreadsPerRow));
            int m_idx, h_idx;
            if constexpr (Is_QSA && QsaConfig::DirectGroupIndex) {
                // One QSA CTA handles one query; only rows below group are valid.
                m_idx = m_block;
                h_idx = row < qhead_per_khead_divmod.divisor ? row : 0;
            } else {
                int const idx = m_block * (Is_QSA ? (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor) : kBlockM) + row;
                if constexpr (QsaConfig::FixedGroup) { m_idx = idx / QsaConfig::Group; h_idx = idx % QsaConfig::Group; }
                else { m_idx = qhead_per_khead_divmod.divmod(h_idx, idx); }
            }
            tPrOff[i] = static_cast<int64_t>(tensor.layout()(make_coord(make_coord(h_idx, m_idx))));
        }
        return tPrOff;
    }
#endif
#endif
    template <int NumThreadsPerRow=kGmemThreadsPerRow, typename Engine, typename Layout, typename TensorC>
    CUTLASS_DEVICE
    static auto
    compute_ptr(Tensor<Engine, Layout> &tensor, TensorC const &tRows,
                cutlass::FastDivmod const &qhead_per_khead_divmod, int const thread_idx, int const m_block) {
        // tensor of shape ((qhead_per_khead, seqlen_q))
        static constexpr int NumPtrPerThread = cute::ceil_div(CUTE_STATIC_V(cute::size(tRows)), NumThreadsPerRow);
        using TensorType = typename Engine::value_type;
        Tensor tPrPtr = make_tensor<TensorType const*>(Shape<Int<NumPtrPerThread>>{});
        #pragma unroll
        for (int i = 0; i < NumPtrPerThread; ++i) {
            int const row = i * NumThreads + get<0>(tRows(thread_idx % NumThreadsPerRow));
            int m_idx, h_idx;
            if constexpr (Is_QSA && QsaConfig::DirectGroupIndex) {
                // One QSA CTA handles one query; only rows below group are valid.
                m_idx = m_block;
                h_idx = row < qhead_per_khead_divmod.divisor ? row : 0;
            } else {
                int const idx = m_block * (Is_QSA ? (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor) : kBlockM) + row;
                if constexpr (QsaConfig::FixedGroup) { m_idx = idx / QsaConfig::Group; h_idx = idx % QsaConfig::Group; }
                else { m_idx = qhead_per_khead_divmod.divmod(h_idx, idx); }
            }
            tPrPtr[i] = &tensor(make_coord(make_coord(h_idx, m_idx)));
        }
        return tPrPtr;
    }


    template <bool Sm80TsmSwzl=false, typename TensormQ, typename TensorsQ>
    CUTLASS_DEVICE
    static void
    load_Q(TensormQ const &mQ,  // ((qhead_per_khead, seqlen_q), headdim)
           TensorsQ &sQ,  // (kBlockM, kHeadDim)
           cutlass::FastDivmod const &qhead_per_khead_divmod,
           int const thread_idx, int const seqlen_q, int const m_block
          )
    {
        GmemTiledCopyQCpAsync gmem_tiled_copy_Q_cp_async;
        // GmemTiledCopyQCpAsyncNew gmem_tiled_copy_Q_cp_async;
        auto gmem_thr_copy_Q_cp_async = gmem_tiled_copy_Q_cp_async.get_thread_slice(thread_idx);
        Tensor cQ = make_identity_tensor(make_shape(size<0>(sQ), size<1>(sQ)));    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        Tensor tQcQ = gmem_thr_copy_Q_cp_async.partition_S(cQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        Tensor tQsQ = gmem_thr_copy_Q_cp_async.partition_D(sQ);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Tensor tQcQ_ = gmem_thr_copy_Q_cp_async.partition_S(cute::flat_divide(cQ, _64{}));       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Tensor tQsQ_ = gmem_thr_copy_Q_cp_async.partition_D(cute::flat_divide(sQ, _64{}));       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        // Tensor tQcQ = group_modes<1, rank(tQcQ_) - 1>(tQcQ_);
        // Tensor tQsQ = group_modes<1, rank(tQsQ_) - 1>(tQsQ_);
        Tensor tQpQ = make_tensor<bool>(make_shape(size<2>(tQsQ)));
        #pragma unroll
        for (int k = 0; k < size(tQpQ); ++k) { tQpQ(k) = get<1>(tQcQ(_0{}, _0{}, k)) < size<1>(mQ); }

        // Similar to loading K and V when PagedKV, it's expensive to compute the pointers for Q.
        // We split the work among threads loading the same row of Q, then __shfl_sync the pointers.
        Tensor mQ_0 = mQ(_, _0{});
        Tensor tQcQ_row = tQcQ(_0{}, _, _0{});
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100 && defined(USE_PPU)
        if constexpr (kUseComputeOffset) {
            Element const* const q_base = cute::raw_pointer_cast(mQ_0.data());
            Tensor tPrQOff = compute_offset(mQ_0, tQcQ_row, qhead_per_khead_divmod, thread_idx, m_block);
            int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
            #pragma unroll
            for (int m = 0; m < size<1>(tQsQ); ++m) {
                int idx = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(tQcQ(_0{}, m, _0{}));
                Element const* q_ptr = q_base + __shfl_sync(0xffffffff, tPrQOff(m / kGmemThreadsPerRow), m % kGmemThreadsPerRow, kGmemThreadsPerRow);
                if constexpr (Is_QSA && QsaConfig::DirectGroupIndex && QsaConfig::Warps == 1 && QsaConfig::PredicatedQ) {
                    Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
                    Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
                    bool const valid_row = get<0>(tQcQ(_0{}, m, _0{})) < qhead_per_khead;
                    #pragma unroll
                    for (int k = 0; k < size<2>(tQsQ); ++k) {
                        int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                        cute::copy(gmem_tiled_copy_Q_cp_async.with(valid_row), mQ_cur_copy(_, ki), tQsQ(_, m, k));
                    }
                } else if (Is_QSA ? get<0>(tQcQ(_0{}, m, _0{})) < qhead_per_khead : idx < seqlen_q * qhead_per_khead) {
                    Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
                    Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
                    #pragma unroll
                    for (int k = 0; k < size<2>(tQsQ); ++k) {
                        int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                        cute::copy(gmem_tiled_copy_Q_cp_async.with(QsaConfig::FixedGroup || QsaConfig::DirectGroupIndex || tQpQ(k)), mQ_cur_copy(_, ki), tQsQ(_, m, k));
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < size<2>(tQsQ); ++k) { cute::clear(tQsQ(_, m, k)); }
                }
            }
            return;
        }
#endif
#endif
        Tensor tPrQPtr = compute_ptr(mQ_0, tQcQ_row, qhead_per_khead_divmod, thread_idx, m_block);
        int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
        #pragma unroll
        for (int m = 0; m < size<1>(tQsQ); ++m) {
            int idx = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(tQcQ(_0{}, m, _0{}));
            Element const* q_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrQPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if constexpr (Is_QSA && QsaConfig::DirectGroupIndex && QsaConfig::Warps == 1 && QsaConfig::PredicatedQ) {
                Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
                Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
                bool const valid_row = get<0>(tQcQ(_0{}, m, _0{})) < qhead_per_khead;
                #pragma unroll
                for (int k = 0; k < size<2>(tQsQ); ++k) {
                    int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    cute::copy(gmem_tiled_copy_Q_cp_async.with(valid_row), mQ_cur_copy(_, ki), tQsQ(_, m, k));
                }
            } else if constexpr (Sm80TsmSwzl) {
                static_assert(sizeof(Element) == 2 && kGmemElemsPerLoad == 8 && kHeadDim == 128 && (kBlockM == 128 || kBlockM == 64));
                int const row = get<0>(tQcQ(_0{}, m, _0{}));
                int const line = row >> 2;
                Element* sQ_base = cute::raw_pointer_cast(sQ.data());
                Tensor mQ_cur_copy = cute::tiled_divide(
                    make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{}),
                    Shape<Int<kGmemElemsPerLoad>>{});
                #pragma unroll
                for (int k = 0; k < size<2>(tQsQ); ++k) {
                    // Match the 16-byte vector order of PPU0010_TSM_LD_SWZL.
                    int const col = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    int const cube = col >> 3;
                    int const slice = (col & 7) >> 1;
                    int const vec = (((row & 3) << 1) | (col & 1)) ^ (line & 1);
                    int const slice_start = (((slice & 1) << 1) | ((slice & 2) >> 1)) << 1;
                    int const offset = (((cube * 4 + slice) * (kBlockM >> 2) + line) * 8
                                        + ((vec + slice_start) & 7)) * kGmemElemsPerLoad;
                    if (idx < seqlen_q * qhead_per_khead) {
                        Tensor dst = make_tensor(make_smem_ptr(sQ_base + offset), Shape<Int<kGmemElemsPerLoad>>{});
                        cute::copy(gmem_tiled_copy_Q_cp_async.with(tQpQ(k)), mQ_cur_copy(_, col), dst);
                    } else {
                        *reinterpret_cast<cute::uint128_t*>(sQ_base + offset) = cute::uint128_t{0};
                    }
                }
            } else if (Is_QSA ? get<0>(tQcQ(_0{}, m, _0{})) < qhead_per_khead : idx < seqlen_q * qhead_per_khead) {
                // if (thread_idx == 0) { printf("m: %d, m_idx: %d, h_idx: %d, q_ptr = %p, q_ptr_og = %p\n", m, m_idx, h_idx, q_ptr, &mQ_copy(0, make_coord(h_idx, m_idx), 0));}
                Tensor mQ_cur = make_tensor(make_gmem_ptr(q_ptr), Shape<Int<kHeadDim>>{});
                Tensor mQ_cur_copy = cute::tiled_divide(mQ_cur, Shape<Int<kGmemElemsPerLoad>>{});
                #pragma unroll
                for (int k = 0; k < size<2>(tQsQ); ++k) {
                    int ki = get<1>(tQcQ(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    // the "tiled_copy.with(tQpQ(k))"" will fill in zero for columns where tQpQ(k) is false
                    // TODO: check this
                    cute::copy(gmem_tiled_copy_Q_cp_async.with(QsaConfig::FixedGroup || QsaConfig::DirectGroupIndex || tQpQ(k)), mQ_cur_copy(_, ki), tQsQ(_, m, k));
                }
            } else {
                // Invalid rows still participate in the softmax (e.g. the warp-collective sm89 hdim256 fast path),
                // and their scores feed the need_rescale decision in Softmax::max_get_scale_skip.
                // Zero them so uninitialized Q doesn't poison the rescale decision for valid rows.
                #pragma unroll
                for (int k = 0; k < size<2>(tQsQ); ++k) { cute::clear(tQsQ(_, m, k)); }
            }
        }
    };

    template <typename TensormLSE, typename TensorsLSE, typename TiledMma>
    CUTLASS_DEVICE
    static void
    store_LSE(TensormLSE &mLSE,  // ((qhead_per_khead, seqlen_q))
              TensorsLSE const &tLSErLSE,  // (kBlockM) split across threads according to tiled_mma
              TiledMma tiled_mma,
              cutlass::FastDivmod const &qhead_per_khead_divmod,
              int const thread_idx, int const seqlen_o, int const m_block
             )
    {
        Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)
        Tensor taccOcO_row = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()))(_, _0{});
        CUTE_STATIC_ASSERT_V(size(tLSErLSE) == size(taccOcO_row));                     // MMA_M

        // If PackGQA, we split the work of compute divmod among threads in the same row
        static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
        static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
        static_assert(CUTE_STATIC_V(size(tLSErLSE)) <= kMmaThreadsPerRow);
        static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);

#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100 && defined(USE_PPU)
        if constexpr (kUseComputeOffset) {
            float* const lse_base = cute::raw_pointer_cast(mLSE.data());
            Tensor tPrLSEOff = compute_offset<kMmaThreadsPerRow>(mLSE, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
            static_assert(CUTE_STATIC_V(size(tPrLSEOff)) == 1);
            int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
            #pragma unroll
            for (int mi = 0; mi < size(tLSErLSE); ++mi) {
                int const row = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(taccOcO_row(mi));
                float* ptr_LSE_cur = lse_base + __shfl_sync(0xffffffff, tPrLSEOff[0], mi % kMmaThreadsPerRow, kMmaThreadsPerRow);
                if (get<1>(taccOcO_row(_0{})) == 0 && (Is_QSA ? get<0>(taccOcO_row(mi)) < qhead_per_khead : row < seqlen_o * qhead_per_khead)) {
                    *ptr_LSE_cur = tLSErLSE(mi);
                }
            }
            return;
        }
#endif
#endif
        Tensor tPrLSEPtr = compute_ptr<kMmaThreadsPerRow>(mLSE, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
        static_assert(CUTE_STATIC_V(size(tPrLSEPtr)) == 1);
#ifdef FLASHATTENTION_QSA_FAST_TU

#endif
        int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
        #pragma unroll
        for (int mi = 0; mi < size(tLSErLSE); ++mi) {
            int const row = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(taccOcO_row(mi));
            float* ptr_LSE_cur = reinterpret_cast<float*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrLSEPtr[0]), mi % kMmaThreadsPerRow, kMmaThreadsPerRow));
            if (get<1>(taccOcO_row(_0{})) == 0 && (Is_QSA ? get<0>(taccOcO_row(mi)) < qhead_per_khead : row < seqlen_o * qhead_per_khead)) {
                *ptr_LSE_cur = tLSErLSE(mi);
            }
        }
    };

    template <typename TensormO, typename TensorrO>
    CUTLASS_DEVICE
    static void
    store_O(TensormO &mO,  // ((qhead_per_khead, seqlen_o), headdim)
            TensorrO const &tOrO,  // (kBlockM, kHeadDim) split across threads according to gmem_tiled_copy_O
            cutlass::FastDivmod const &qhead_per_khead_divmod,
            int const thread_idx, int const seqlen_o, int const m_block
          )
    {
        GmemTiledCopyO gmem_tiled_copy_O;
        auto gmem_thr_copy_O = gmem_tiled_copy_O.get_thread_slice(thread_idx);
        Tensor cO = make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});    // (BLK_M,BLK_K) -> (blk_m,blk_k)
        Tensor tOcO = gmem_thr_copy_O.partition_D(cO);       // (ACPY,ACPY_M,ACPY_K) -> (blk_m,blk_k)
        Tensor tOpO = make_tensor<bool>(make_shape(size<2>(tOcO)));
        #pragma unroll
        for (int k = 0; k < size(tOpO); ++k) { tOpO(k) = get<1>(tOcO(_0{}, _0{}, k)) < size<1>(mO); }

        // Similar to loading K and V when PagedKV, it's expensive to compute the pointers for O.
        // We split the work among threads loading the same row of O, then __shfl_sync the pointers.
        Tensor mO_0 = mO(_, _0{});
        Tensor tOcO_row = tOcO(_0{}, _, _0{});
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100 && defined(USE_PPU)
        if constexpr (kUseComputeOffset) {
            Element* const o_base = cute::raw_pointer_cast(mO_0.data());
            Tensor tPrOOff = compute_offset(mO_0, tOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
            int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
            #pragma unroll
            for (int m = 0; m < size<1>(tOrO); ++m) {
                int idx = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(tOcO(_0{}, m, _0{}));
                Element* o_ptr = o_base + __shfl_sync(0xffffffff, tPrOOff(m / kGmemThreadsPerRow), m % kGmemThreadsPerRow, kGmemThreadsPerRow);
                if (Is_QSA ? get<0>(tOcO(_0{}, m, _0{})) < qhead_per_khead : idx < seqlen_o * qhead_per_khead) {
                    Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
                    Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStore>>{});
                    #pragma unroll
                    for (int k = 0; k < size<2>(tOrO); ++k) {
                        int ki = get<1>(tOcO(_0{}, _0{}, k)) / kGmemElemsPerStore;
                        if (QsaConfig::FixedGroup || QsaConfig::DirectGroupIndex || tOpO(k)) {
                            cute::copy(gmem_tiled_copy_O, tOrO(_, m, k), mO_cur_copy(_, ki));
                        }
                    }
                }
            }
            return;
        }
#endif
#endif
        Tensor tPrOPtr = compute_ptr(mO_0, tOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
        int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
        #pragma unroll
        for (int m = 0; m < size<1>(tOrO); ++m) {
            int idx = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(tOcO(_0{}, m, _0{}));
            Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            if (Is_QSA ? get<0>(tOcO(_0{}, m, _0{})) < qhead_per_khead : idx < seqlen_o * qhead_per_khead) {
                Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
                Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStore>>{});
                #pragma unroll
                for (int k = 0; k < size<2>(tOrO); ++k) {
                    int ki = get<1>(tOcO(_0{}, _0{}, k)) / kGmemElemsPerStore;
                    if (QsaConfig::FixedGroup || QsaConfig::DirectGroupIndex || tOpO(k)) {
                        cute::copy(gmem_tiled_copy_O, tOrO(_, m, k), mO_cur_copy(_, ki));
                    }
                }
            }
        }
    };

    template <typename TensormO, typename TensorrO, typename TiledMma>
    CUTLASS_DEVICE
    static void
    store_O_direct(TensormO &mO,  // ((qhead_per_khead, seqlen_o), headdim)
                   TensorrO const &tOrO,  // (kBlockM, kHeadDim) split across threads according to tiled_mma
                   TiledMma tiled_mma,
                   cutlass::FastDivmod const &qhead_per_khead_divmod,
                   int const thread_idx, int const seqlen_o, int const m_block
                 )
    {
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100 && defined(USE_PPU)
        static constexpr int kGmemElemsPerStoreDirect = 1;
        cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<sizeof(Element) * 8>, Element> gmem_copy_direct;
#else
        static constexpr int kGmemElemsPerStoreDirect = 2;
        cute::Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element> gmem_copy_direct;
#endif
        // Reshape acc from ((2, 2, V), MMA_M, MMA_N) to (nrow=(2, MMA_M), ncol=(2, V, MMA_N))
        Tensor tOrO_rowcol = make_tensor(tOrO.data(), flash::convert_layout_acc_rowcol(tOrO.layout()));
        Tensor tOrO_copy = cute::tiled_divide(tOrO_rowcol, Shape<_1, Int<kGmemElemsPerStoreDirect>>{});

        Tensor caccO = cute::make_identity_tensor(Shape<Int<kBlockM>, Int<kHeadDim>>{});
        auto thread_mma = tiled_mma.get_thread_slice(thread_idx);
        Tensor taccOcO = thread_mma.partition_C(caccO);                           // (MMA,MMA_M,MMA_K)
        Tensor taccOcO_rowcol = make_tensor(taccOcO.data(), flash::convert_layout_acc_rowcol(taccOcO.layout()));
        Tensor taccOcO_row = taccOcO_rowcol(_, _0{});
        Tensor taccOcO_col = taccOcO_rowcol(_0{}, _);

        // If PackGQA, we split the work of compute divmod among threads in the same row
        static constexpr int kMmaThreadsPerRow = size<0, 0>(typename TiledMma::AtomLayoutC_TV{});
        static_assert(cutlass::NumThreadsPerWarp % kMmaThreadsPerRow == 0);
        static_assert(CUTE_STATIC_V(size(taccOcO_row)) <= kMmaThreadsPerRow);

        // Similar to loading K and V when PagedKV, it's expensive to compute the pointers for O.
        // We split the work among threads loading the same row of O, then __shfl_sync the pointers.
        Tensor mO_0 = mO(_, _0{});
#ifdef FLASHATTENTION_QSA_FAST_TU
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ == 100 && defined(USE_PPU)
        if constexpr (kUseComputeOffset) {
            Element* const o_base = cute::raw_pointer_cast(mO_0.data());
            Tensor tPrOOff = compute_offset<kMmaThreadsPerRow>(mO_0, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
            static_assert(CUTE_STATIC_V(size(tPrOOff)) == 1);
            int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
            #pragma unroll
            for (int m = 0; m < size<1>(tOrO_copy); ++m) {
                int row = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(taccOcO_row(m));
                Element* o_ptr = o_base + __shfl_sync(0xffffffff, tPrOOff[0], m % kMmaThreadsPerRow, kMmaThreadsPerRow);
                if (Is_QSA ? get<0>(taccOcO_row(m)) < qhead_per_khead : row < seqlen_o * qhead_per_khead) {
                    Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
                    Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStoreDirect>>{});
                    #pragma unroll
                    for (int k = 0; k < size<2>(tOrO_copy); ++k) {
                        int col = get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect));
                        if ((Is_QSA && QsaConfig::M == 8 && kHeadDim == 256) || col < size<1>(mO)) {
                            cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), mO_cur_copy(_, col / kGmemElemsPerStoreDirect));
                        }
                    }
                }
            }
            return;
        }
#endif
#endif
        Tensor tPrOPtr = compute_ptr<kMmaThreadsPerRow>(mO_0, taccOcO_row, qhead_per_khead_divmod, thread_idx, m_block);
        static_assert(CUTE_STATIC_V(size(tPrOPtr)) == 1);

        int const qhead_per_khead = (QsaConfig::FixedGroup ? QsaConfig::Group : qhead_per_khead_divmod.divisor);
#ifdef FLASHATTENTION_QSA_FAST_TU

#endif
        #pragma unroll
        for (int m = 0; m < size<1>(tOrO_copy); ++m) {
            int row = m_block * (Is_QSA ? qhead_per_khead : kBlockM) + get<0>(taccOcO_row(m));
            Element* o_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrOPtr[0]), m % kMmaThreadsPerRow, kMmaThreadsPerRow));
            if (Is_QSA ? get<0>(taccOcO_row(m)) < qhead_per_khead : row < seqlen_o * qhead_per_khead) {
                Tensor mO_cur = make_tensor(make_gmem_ptr(o_ptr), Shape<Int<kHeadDim>>{});
                Tensor mO_cur_copy = cute::tiled_divide(mO_cur, Shape<Int<kGmemElemsPerStoreDirect>>{});
                #pragma unroll
                for (int k = 0; k < size<2>(tOrO_copy); ++k) {
                    int col = get<1>(taccOcO_col(k * kGmemElemsPerStoreDirect));
                    // The M8 decode dispatch requires an exact D256 output.
                    if ((Is_QSA && QsaConfig::M == 8 && kHeadDim == 256) || col < size<1>(mO)) {
                        cute::copy(gmem_copy_direct, tOrO_copy(_, m, k), mO_cur_copy(_, col / kGmemElemsPerStoreDirect));
                    }
                }
            }
        }
    };

};

} // namespace flash
