/******************************************************************************
 * Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
 * Copyright (c) 2024, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.
 ******************************************************************************/

#pragma once

#include <cute/tensor.hpp>

#include "cutlass/fast_math.h"  // For cutlass::FastDivmod

#include "utils.h"
#include "qsa/dispatch.h"
#if defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
#include "paired_kv_fwd_sm80.hpp"
#endif

namespace flash {

using namespace cute;

#if defined(USE_PPU) && USE_AIU
struct Fp8Mtp5PrefetchConfig;
struct Bf16Mtp5LongConfig;
struct Bf16Mtp5DenseConfig;
struct Bf16Mtp5PageEdgeConfig;
struct Bf16Mtp5ReducedPrefetchConfig;
struct Bf16Mtp5PrefetchConfig;
struct Bf16Mtp5StaticConfig;

template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter=false, int LoadsPerRow_LB=1, bool PagedKVAiu=false, int kBlockNPagedPerAiuLoad=16, bool Is_QSA=false
          , class QsaConfig = flash::QsaConfig
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
          , bool ReuseQsaTokenIndex=false
#endif
          , bool UniformAiuPageIds=false
          , bool PairedKV=false
          >
#else
template <int kBlockN, int kHeadDim, int kHeadDimV, int NumThreads, typename Element, bool KV_Same_Iter=false, int LoadsPerRow_LB=1, bool Is_QSA=false
          , class QsaConfig = flash::QsaConfig
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
          , bool ReuseQsaTokenIndex=false
#endif
          >
#endif
struct PagedKVManager {
    // If KV_Same_Iter=false, then we do load_page_table(0), load_K(0), load_page_table(1), load_K(1), load_V(0),
    // load_page_table(2), load_K(2), load_V(1), etc.
    // So we need to compute the V pointers for the previous iteration.

    // LoadsPerRow_LB is the lower bound on number of loads per row in the K direction. This is useful for
    // rotary where we want each thread to have at least 2 loads per row.

    static constexpr bool SameHeadDim = (kHeadDim == kHeadDimV);
    static constexpr int kHeadDimGCD = cute::gcd(kHeadDim, kHeadDimV);

    // We use CpAsync for K and V if PagedKV, since TMA doesn't work there
    static constexpr int kGmemElemsPerLoad = sizeof(cute::uint128_t) / sizeof(Element);
    static_assert(kHeadDimGCD % kGmemElemsPerLoad == 0, "Headdim and HeaddimV must be a multiple of kGmemElemsPerLoad");
    // We want each "row" to have 64 elements (128 bytes, i.e. 1 cache line). E.g. if hdim=128, we want each
    // thread to have 4 loads in the M direction and 2 vectorized load in the K direction.
    // In the case of PackGQA, this reduces the number of times we need to call divmod.
    static_assert(kHeadDimGCD % LoadsPerRow_LB == 0, "Headdim and HeaddimV must be a multiple of LoadsPerRow_LB");
    static constexpr int kBytePerRow = kHeadDimGCD / LoadsPerRow_LB * sizeof(Element);
    // A wider per-row group keeps each async request on fewer random token rows.
    static constexpr int kBlockKGmem = (QsaConfig::RowBytes ? QsaConfig::RowBytes
        : (kBytePerRow % 128 == 0 ? 128 : (kBytePerRow % 64 == 0 ? 64 : 32))) / sizeof(Element);
    static constexpr int kGmemThreadsPerRow = kBlockKGmem / kGmemElemsPerLoad;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    // Keep the existing fixed-group schedule. Its Q/K/V pipeline has different register pressure.
    static constexpr bool InterleaveUnionRow = Is_QSA && QsaConfig::GroupPrefix && !QsaConfig::FixedGroup
        && QsaConfig::CacheKVInL1 && (QsaConfig::RowBytes == 64 || QsaConfig::RowBytes == 128) && kBlockN == 32 && (NumThreads == 128 || NumThreads == 256);
    static_assert(!QsaConfig::NativeK || (Is_QSA && QsaConfig::Stages == 1
        && QsaConfig::RowBytes == 128
        && ((NumThreads == 32 && kBlockN == 16) || (NumThreads == 64 && (kBlockN == 16 || kBlockN == 32)))
        && kHeadDim == 256 && kGmemElemsPerLoad == 8
        && std::is_same_v<Element, cutlass::bfloat16_t>));
#endif
    static_assert(NumThreads % kGmemThreadsPerRow == 0, "NumThreads must be a multiple of kGmemThreadsPerRow");
    // We assume threads loading the same row are in the same warp. This is for an optimization in PagedKV where
    // these threads share the same page table entry and share the work of computing pointers to paged K and paged V.
    static_assert(cutlass::NumThreadsPerWarp % kGmemThreadsPerRow == 0, "kGmemThreadsPerRow must divide NumThreadsPerWarp");
    using GmemCopyAtomCpAsync = cute::Copy_Atom<std::conditional_t<QsaConfig::CacheKVInL1,
        PPU_CP_ASYNC_CACHEALWAYS_ZFILL<uint128_t>, PPU_CP_ASYNC_CACHEREADONLY_ZFILL<uint128_t>>, Element>;
    using GmemLayoutAtomKVCpAsync = Layout<Shape <Int<NumThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
                                           Stride<Int<kGmemThreadsPerRow>, _1>>;
    using GmemTiledCopyKVCpAsync = decltype(
        make_tiled_copy(GmemCopyAtomCpAsync{},
                        GmemLayoutAtomKVCpAsync{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load
    using GmemTiledCopyKVStore = decltype(
        make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                        GmemLayoutAtomKVCpAsync{},
                        Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{}));  // Val layout, 8 or 16 vals per load

    using ShapeKV = cute::Shape<int32_t, int32_t, int32_t, int32_t>;  // (seqlen, d, head, batch)
    using StrideKV = cute::Stride<int64_t, _1, int64_t, int64_t>;
    using ShapePageTable = cute::Shape<int32_t, int32_t>;  // (batch, max_num_pages_per_seq)
    using StridePageTable = cute::Stride<int64_t, _1>;

#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    using TensorPageTable = decltype(make_tensor(make_gmem_ptr(static_cast<int const*>(nullptr)), ShapePageTable{}, StridePageTable{})(int(0), _));
#else
    using TensorPageTable = decltype(make_tensor(make_gmem_ptr(static_cast<int64_t const*>(nullptr)), ShapePageTable{}, StridePageTable{})(int(0), _));
#endif

    using TensorKV = decltype(make_tensor(make_gmem_ptr(static_cast<Element*>(nullptr)), ShapeKV{}, StrideKV{})(_, _, int(0), _));
    using GmemThrCopyKVCpAsync = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)));
    using TensortKcK = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{})));
    using TensortKpK = decltype(make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{}));
    using TensortVcV = decltype(GmemTiledCopyKVCpAsync{}.get_thread_slice(int(0)).partition_D(cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{})));
    using TensortVpV = decltype(make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{}));

    // For PagedKV, it's expensive the calculate the pointers to K and V for each page table entry,
    // since those require int64_t arithmetic. We optimize by having threads split this work.
    // Typically there are 8 threads loading per row (e.g. hdim 64 and 128), and there are 11 rows
    // that each thread needs to load for the case of hdim 128 and kBlockN = 176.
    // So each of those 8 threads will calculate the K_ptr and V_ptr for 11 / 8 = 2 rows.
    // We then use __shfl_sync to broadcast the pointers to the other threads in the warp.
    static_assert(CUTE_STATIC_V(size<1>(TensortKcK{})) == CUTE_STATIC_V(size<1>(TensortVcV{})));
    static constexpr int kPageEntryPerThread = cute::ceil_div(size<1>(TensortKcK{}), kGmemThreadsPerRow);
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    using TensorPageOffset = decltype(make_tensor<cute::tuple<int, int>>(Shape<Int<kPageEntryPerThread>>{}));
#else
    using TensorPageOffset = decltype(make_tensor<cute::tuple<int64_t, int>>(Shape<Int<kPageEntryPerThread>>{}));
#endif
    using TensorKVPtr = decltype(make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{}));
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    // Native K and V use the same swizzled tile. Each lane copies 16 bytes.
    CUTLASS_DEVICE uint32_t native_kv_copy_base() const {
        if constexpr (QsaConfig::NativeK) {
            uint32_t const lane = NumThreads == 64 ? (uint32_t(thread_idx) & 31u) : uint32_t(thread_idx);
            return (lane & 6u) * uint32_t(kBlockN * 8)
                | ((((lane >> 3) + (lane & 2u) + ((lane >> 2) & 1u)) & 3u) << 4)
                | ((lane & 1u) << 3);
        } else {
            return 0u;
        }
    }

    CUTLASS_DEVICE uint32_t native_kv_copy_offset(uint32_t base, int row, int column) const {
        uint32_t const packet = NumThreads == 64 ? uint32_t(thread_idx / 32 + row * 2) : uint32_t(row);
        return (base ^ ((packet & 1u) << 3)) + (packet << 6) + uint32_t(column * kBlockN * 64);
    }

    // Stage 1 reuses each K token index for V.
    static_assert(!ReuseQsaTokenIndex || (Is_QSA && QsaConfig::Stages == 1 && KV_Same_Iter
        && QsaConfig::DirectIndex && (QsaConfig::RowBytes == 128 || QsaConfig::RowBytes == 64)
        && ((kBlockN == 16 && NumThreads == 32) || ((kBlockN == 16 || kBlockN == 32) && (NumThreads == 64 || NumThreads == 128))
            || (QsaConfig::GroupPrefix && kBlockN == 32 && NumThreads == 256))
        && kHeadDim == 256 && kHeadDimV == 256
        && std::is_same_v<Element, cutlass::bfloat16_t>));
#if defined(USE_PPU) && USE_AIU
    static_assert(!ReuseQsaTokenIndex || !PagedKVAiu);
#endif
    using TensorQsaTokens = decltype(make_tensor<int>(make_shape(size<1>(TensortKcK{}))));
    std::conditional_t<Is_QSA && ReuseQsaTokenIndex, TensorQsaTokens, cute::tuple<>> qsa_tokens;

    template <bool Prefetched>
    using QsaTokenArgument = std::conditional_t<Is_QSA && Prefetched, TensorQsaTokens, cute::tuple<>>;
#endif


    GmemTiledCopyKVCpAsync gmem_tiled_copy_kv;
    cutlass::FastDivmod const &page_size_divmod;
    cutlass::FastDivmod const &blockN_per_page_size_divmod;
    int const thread_idx;
    int const seqlen_k;
    int const leftpad_k;
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    int const* const ptr_page_table;
#else
    int64_t const* const ptr_page_table;
#endif
    GmemThrCopyKVCpAsync const gmem_thr_copy_kv;
    TensorPageTable mPageTable;
    TensorKV mK_paged, mV_paged;
    TensortKpK tKpK;
    TensortVpV tVpV;
#ifndef FA3_HLLM_BUILD
    TensorPageOffset tPrPageOffset;
#else
    TensorPageOffset tPrHllmKPageOffset;
    TensorPageOffset tPrHllmVPageOffset;
#endif // FA3_HLLM_BUILD
    TensorKVPtr tPrVPtr;
    int bidb_kv_idx, bidb_kv_idx_prev, n_block_idx, n_block_idx_prev;  // Only used for TMA
#if defined(__HGGC_ARCH__) && defined(USE_PPU) && USE_AIU
    static constexpr int bits_per_aiu_KV = kBlockNPagedPerAiuLoad * kBlockKGmem * sizeof(Element) * 8;
#if __HGGC_ARCH__ == 100
    using Gmem_copy_struct_KV = PPU0010_AIU_LOAD<cute::C<bits_per_aiu_KV>, Element, false>;
#elif __HGGC_ARCH__ == 150
    using Gmem_copy_struct_KV = PPU0015_AIU_LOAD<cute::C<bits_per_aiu_KV>, Element, false, kBlockNPagedPerAiuLoad, kBlockKGmem>;
#endif
    using GmemTiledCopyKVAiu = decltype(
        make_tiled_copy(Copy_Atom<Gmem_copy_struct_KV, Element>{},
                        Layout<Shape <_1,_1>,
                               Stride<_1,_1>>{},
                        Layout<Shape <Int<kBlockNPagedPerAiuLoad>, Int<kBlockKGmem>>>{}));
    using GmemThrCopyKVAiu = decltype(GmemTiledCopyKVAiu{}.get_thread_slice(int(0)));
    static constexpr int kNWarps = NumThreads / 32;
    int const warp_idx;
    static constexpr int kNAiuLoads = cute::ceil_div(kBlockN, kBlockNPagedPerAiuLoad);
    static constexpr int kPageEntryPerWarp = cute::ceil_div(kNAiuLoads, kNWarps);
    static_assert(!UniformAiuPageIds || (PagedKVAiu && KV_Same_Iter && !Is_QSA
        && kBlockNPagedPerAiuLoad == 16 && ((kNWarps == 4 && (kBlockN == 64 || kBlockN == 128))
                                          || (kNWarps == 5 && kBlockN == 128))));
    std::conditional_t<UniformAiuPageIds, cute::array<cute::tuple<int, int>, kPageEntryPerWarp>, cute::tuple<>> uniform_page_offsets;
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
    using TensorPageOffsetAiu = cute::tuple<int, int>;
#else
    using TensorPageOffsetAiu = cute::tuple<int64_t, int>;
#endif
    using TensorKVPtrAiu = Element*;
    GmemTiledCopyKVAiu gmem_tiled_copy_k_aiu;
    GmemTiledCopyKVAiu gmem_tiled_copy_v_aiu;
    GmemThrCopyKVAiu const gmem_thr_copy_k_aiu;
    GmemThrCopyKVAiu const gmem_thr_copy_v_aiu;
#ifndef FA3_HLLM_BUILD
    TensorPageOffsetAiu tPrPageOffsetAiu;
    // Only the BF16 M80 long-KV path carries a prefetched page ID
    // between consecutive tiles of the same partition.
    int next_bf16_page = 0;
#else
    TensorPageOffsetAiu tPrHllmKPageOffsetAiu;
    TensorPageOffsetAiu tPrHllmVPageOffsetAiu;
#endif // FA3_HLLM_BUILD
    TensorKVPtrAiu tPrVPtrAiu;
#endif

#if defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR)
    // for holmes-llm
    int bidh_offset_k;
    int bidh_offset_v;
#endif

    CUTLASS_DEVICE
    PagedKVManager(
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
                   int const* const ptr_page_table_,
#else
                   int64_t const* const ptr_page_table_,
#endif
                   ShapePageTable const &shape_pagetable, StridePageTable const &stride_pagetable,
                   Element* const ptr_K, ShapeKV const &shape_K, StrideKV const &stride_K,
                   Element* const ptr_V, int const headdim_v, StrideKV const &stride_V,
                   cutlass::FastDivmod const &page_size_divmod,
                   cutlass::FastDivmod const &blockN_per_page_size_divmod,
                   int const bidb, int const bidh, int const thread_idx, int const seqlen_k, int const leftpad_k,
                   int bidb_kv_idx,
                   int const offset_q = 0, int const m_block = 0
                   )
        : page_size_divmod(page_size_divmod)
        , blockN_per_page_size_divmod(blockN_per_page_size_divmod)
        , thread_idx(thread_idx)
        , seqlen_k(seqlen_k)
        , leftpad_k(leftpad_k)
        , ptr_page_table(ptr_page_table_)
#if defined(__HGGC_ARCH__) &&  __HGGC_ARCH__ >= 100 && defined(USE_PPU) && USE_AIU
        , warp_idx(__ppu_read_firstlane(thread_idx / 32))
        , gmem_thr_copy_k_aiu(gmem_tiled_copy_k_aiu.get_thread_slice(warp_idx * 32))
        , gmem_thr_copy_v_aiu(gmem_tiled_copy_v_aiu.get_thread_slice(warp_idx * 32))
#endif
        , gmem_thr_copy_kv(gmem_tiled_copy_kv.get_thread_slice(thread_idx))
        , bidb_kv_idx(bidb_kv_idx)
        , bidb_kv_idx_prev(bidb_kv_idx)

    {
        int const page_table_row = Is_QSA ? offset_q + m_block : bidb;
#ifndef FA3_HLLM_BUILD
        mPageTable = make_tensor(make_gmem_ptr(ptr_page_table), shape_pagetable, stride_pagetable)(page_table_row, _);
#else
        mPageTable = make_tensor(make_gmem_ptr(ptr_page_table), make_shape(get<0>(shape_pagetable), get<1>(shape_pagetable) * 2),
            make_stride(get<0>(stride_pagetable) * 2, _1{}))(page_table_row, _);
#endif // FA3_HLLM_BUILD
        mK_paged = make_tensor(make_gmem_ptr(ptr_K), shape_K, stride_K)(_, _, bidh, _);
        auto shape_V = make_shape(get<0>(shape_K), headdim_v, get<2>(shape_K), get<3>(shape_K));
        mV_paged = make_tensor(make_gmem_ptr(ptr_V), shape_V, stride_V)(_, _, bidh, _);
        tKpK = make_tensor<bool>(make_shape(size<1>(TensortKcK{}), size<2>(TensortKcK{})), Stride<_0, _1>{});
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        #pragma unroll
        for (int k = 0; k < size<1>(tKpK); ++k) { tKpK(_0{}, k) = get<1>(tKcK(_0{}, _0{}, k)) < get<1>(shape_K); }
        Tensor tVpV_ = make_tensor<bool>(make_shape(size<1>(TensortVcV{}), size<2>(TensortVcV{})), Stride<_0, _1>{});
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        #pragma unroll
        for (int k = 0; k < size<1>(tVpV_); ++k) { tVpV_(_0{}, k) = get<1>(tVcV(_0{}, _0{}, k)) < get<1>(shape_V); }
        tVpV = cute::conditional_return<SameHeadDim>(tKpK, tVpV_);
#if defined(__HGGC_ARCH__) && defined(USE_PPU) && USE_AIU
#if __HGGC_ARCH__ == 100
        int aiu_offset_k = get<1>(shape_K) == kHeadDim ? 0 : (get<0>(stride_K) - get<1>(shape_K));
        int aiu_offset_v = get<1>(shape_V) == kHeadDimV ? 0 : (get<0>(stride_V) - get<1>(shape_V));
        gmem_tiled_copy_k_aiu.desc_ = AiuDesc{nullptr, kBlockNPagedPerAiuLoad, get<0>(stride_K), kBlockNPagedPerAiuLoad, kBlockKGmem, aiu_offset_k};
        gmem_tiled_copy_v_aiu.desc_ = AiuDesc{nullptr, kBlockNPagedPerAiuLoad, get<0>(stride_V), kBlockNPagedPerAiuLoad, kBlockKGmem, aiu_offset_v};
#elif __HGGC_ARCH__ == 150
        gmem_tiled_copy_k_aiu.desc_.init(nullptr, kBlockNPagedPerAiuLoad, get<1>(shape_K), get<0>(stride_K));
        gmem_tiled_copy_v_aiu.desc_.init(nullptr, kBlockNPagedPerAiuLoad, get<1>(shape_V), get<0>(stride_V));
#endif
#endif

#if defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR)
        bidh_offset_k = bidh * get<2>(stride_K);
        bidh_offset_v = bidh * get<2>(stride_V);
#endif
    };

#if defined(__HGGC_ARCH__) &&  __HGGC_ARCH__ >= 100 && defined(USE_PPU) && USE_AIU
    // mK_paged and mV_paged already include the KV head offset. Use
    // 64-bit element offsets even when the physical cache exceeds 4 GiB.
    CUTLASS_DEVICE
    TensorKVPtrAiu tile_ptr(TensorKV& paged, int row, int page) const {
        if constexpr (cute::is_same_v<QsaConfig, Bf16Mtp5DenseConfig> ||
                      cute::is_same_v<QsaConfig, Bf16Mtp5ReducedPrefetchConfig> ||
                      cute::is_same_v<QsaConfig, Bf16Mtp5PageEdgeConfig>) {
            return cute::raw_pointer_cast(paged.data()) + (int64_t(page) * 272 + row) * 512;
        } else {
            return &paged(row, _0{}, page);
        }
    }

    CUTLASS_DEVICE
    TensorKVPtrAiu compute_K_ptr_aiu() {
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
#ifndef FA3_HLLM_BUILD
        auto [page, page_offset] = tPrPageOffsetAiu;
#else
        auto [page, page_offset] = tPrHllmKPageOffsetAiu;
#endif // FA3_HLLM_BUILD
        TensorKVPtrAiu tPrKPtrAiu = tile_ptr(mK_paged, page_offset, page);
        return tPrKPtrAiu;
#else
        auto [page_ptr, page_offset] = tPrHllmKPageOffsetAiu;
        TensorKVPtrAiu tPrKPtrAiu = reinterpret_cast<Element*>(page_ptr +
            static_cast<int64_t>(get<0>(stride(mK_paged.layout())) * page_offset + bidh_offset_k) * sizeof(Element));
        return tPrKPtrAiu;
#endif
    };

    CUTLASS_DEVICE
    void compute_V_ptr_aiu() {
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
#ifndef FA3_HLLM_BUILD
        auto [page, page_offset] = tPrPageOffsetAiu;
#else
        auto [page, page_offset] = tPrHllmVPageOffsetAiu;
#endif // FA3_HLLM_BUILD
        tPrVPtrAiu = tile_ptr(mV_paged, page_offset, page);
#else
        auto [page_ptr, page_offset] = tPrHllmVPageOffsetAiu;
        tPrVPtrAiu = reinterpret_cast<Element*>(page_ptr +
            static_cast<int64_t>(get<0>(stride(mV_paged.layout())) * page_offset + bidh_offset_v) * sizeof(Element));
#endif
    };
#endif

#if defined(__HGGC_ARCH__) &&  __HGGC_ARCH__ >= 100 && defined(USE_PPU) && USE_AIU
    CUTLASS_DEVICE
    void prefetch_page_table(const int n_block) {
#ifndef FA3_HLLM_BUILD
        if constexpr (PagedKVAiu) {
            int const page_entry_idx = thread_idx % kPageEntryPerWarp;
            int const row = (page_entry_idx * kNWarps + warp_idx) * kBlockNPagedPerAiuLoad;
            int const row_idx = n_block * kBlockN + row;
            if constexpr (Is_QSA) {
                bool const flag = (row < kBlockN) && (row_idx < seqlen_k);
                int const token_index = flag ? __ldg(&mPageTable[row_idx]) : -1;
                int page_offset_local;
                int const page = token_index >= 0 ? page_size_divmod.divmod(page_offset_local, token_index) : -1;
                if (page >= 0) {
                    __ppu_prefetch_nonebulk_LLC(&mK_paged(page_offset_local, _0{}, page));
                    __ppu_prefetch_nonebulk_LLC(&mV_paged(page_offset_local, _0{}, page));
                }
                return;
            }
            int page_idx, page_offset;
            page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
            int const page = (row < kBlockN) && (row_idx < seqlen_k) ? mPageTable[page_idx] : 0;
            if (page > 0) {
                TensorKVPtrAiu tPrKPtrAiu_next = &mK_paged(page_offset, _0{}, page);
                TensorKVPtrAiu tPrVPtrAiu_next = &mV_paged(page_offset, _0{}, page);
                __ppu_prefetch_nonebulk_LLC(tPrKPtrAiu_next);
                __ppu_prefetch_nonebulk_LLC(tPrVPtrAiu_next);
            }
            return;
        }
#endif
    };
#endif

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(USE_PPU) && USE_AIU && !defined(FA3_HLLM_BUILD)
    // Bounds for one split's regular descending prefetches, in 48-row tiles.
    int edge_min = 0, edge_max = -1;
    template<bool PrefetchK>
    CUTLASS_DEVICE int prefetch_bf16_mtp5(int block) {
        // A 272-token page contains exactly 17 aligned 16-row AIU groups.
        // The caller only passes full tiles below the current one.
        static_assert(kBlockN == 48 && kBlockNPagedPerAiuLoad == 16 && !Is_QSA);
        if (warp_idx < kNAiuLoads) {
            constexpr int kPageSize = 272;
            int const first = block * kBlockN + warp_idx * kBlockNPagedPerAiuLoad;
            int const page = __ld_smem(&mPageTable[first / kPageSize]);
            if constexpr (cute::is_same_v<QsaConfig, Bf16Mtp5PageEdgeConfig> && PrefetchK) {
                // Issue the last 16 rows of the preceding page one iteration
                // early. Suppress the original hint only if that iteration ran.
                // Always return the current page for the demand load.
                constexpr int shift = kBlockN, width = kBlockNPagedPerAiuLoad;
                int const pos = first % kPageSize;
                int const lane = thread_idx & (width - 1);
                bool const pull = unsigned(pos - (shift - width)) < width && block >= edge_min + 1;
                bool const sent = pos >= kPageSize - width && block >= edge_min && block + 1 <= edge_max;
                if (!sent) {
                    __ppu_prefetch_nonebulk_LLC(tile_ptr(mK_paged, pos + lane, page));
                    __ppu_prefetch_nonebulk_LLC(tile_ptr(mV_paged, pos + lane, page));
                }
                if (pull) {
                    int const prev = __ld_smem(&mPageTable[first / kPageSize - 1]);
                    __ppu_prefetch_nonebulk_LLC(tile_ptr(mK_paged, pos + kPageSize - shift + lane, prev));
                    __ppu_prefetch_nonebulk_LLC(tile_ptr(mV_paged, pos + kPageSize - shift + lane, prev));
                }
                return page;
            }
            // Merge one hint per stripe. The AIU demand load still reads all 16 rows.
            int const lane = thread_idx & 15;
            int const row = first % kPageSize + (cute::is_same_v<QsaConfig, Bf16Mtp5ReducedPrefetchConfig>
                ? (lane < 15 ? lane : 0) : thread_idx % kBlockNPagedPerAiuLoad);
            if constexpr (PrefetchK) { __ppu_prefetch_nonebulk_LLC(tile_ptr(mK_paged, row, page)); }
            __ppu_prefetch_nonebulk_LLC(tile_ptr(mV_paged, row, page));
            return page;
        }
        return 0;
    }
#endif

    template <bool Seqlenk_mask=false, bool First_iter=false>
    CUTLASS_DEVICE
    void load_page_table(const int n_block) {
#if defined(__HGGC_ARCH__) &&  __HGGC_ARCH__ >= 100 && defined(USE_PPU) && USE_AIU
        if constexpr (PagedKVAiu) {
#ifndef FA3_HLLM_BUILD
#if __HGGC_ARCH__ >= 150
            if constexpr (cute::is_same_v<QsaConfig, Bf16Mtp5PrefetchConfig>) {
                if (n_block > 0) { prefetch_bf16_mtp5<true>(n_block - 1); }
            } else if constexpr (cute::is_same_v<QsaConfig, Bf16Mtp5StaticConfig> && !Seqlenk_mask) {
                if (n_block > 0) { prefetch_bf16_mtp5<false>(n_block - 1); }
            }
            if constexpr (std::is_base_of_v<Bf16Mtp5LongConfig, QsaConfig>) {
                // Seed each split from the masked tile. The remaining
                // tiles run in descending order, so the prefetch supplies
                // the exact page ID for the next K and V loads.
                static_assert(kBlockN == 48 && kBlockNPagedPerAiuLoad == 16 && kPageEntryPerWarp == 1
                              && KV_Same_Iter && !Is_QSA);
                int const first = n_block * kBlockN + min(warp_idx, kNAiuLoads - 1) * kBlockNPagedPerAiuLoad;
                int const page = Seqlenk_mask
                    ? (first < seqlen_k ? __ld_smem(&mPageTable[first / 272]) : 0)
                    : next_bf16_page;
                tPrPageOffsetAiu = {page, first % 272};
                if (n_block > 0) { next_bf16_page = prefetch_bf16_mtp5<true>(n_block - 1); }
                return;
            }
#endif
            if constexpr (UniformAiuPageIds) {
                // Each warp shares the page and offset of every AIU group it copies.
                #pragma unroll
                for (int i = 0; i < kPageEntryPerWarp; ++i) {
                    if constexpr (kNWarps == 5) {
                        // M80 covers eight pages with five warps. Clamp the two
                        // unused lookups to the last page of this tile. The K/V
                        // copies already skip those slots and the masked tail.
                        int const slot = warp_idx + i * kNWarps;
                        int const page_idx = n_block * kNAiuLoads + min(slot, kNAiuLoads - 1);
                        int const page = !Seqlenk_mask || page_idx * kBlockNPagedPerAiuLoad < seqlen_k
                            ? __ld_smem(&mPageTable[page_idx]) : 0;
                        uniform_page_offsets[i] = {page, 0};
#if __HGGC_ARCH__ >= 150
                        if constexpr (!Seqlenk_mask && cute::is_same_v<QsaConfig, Fp8Mtp5PrefetchConfig>) {
                            // After QK, warm both page slots of every warp. The last
                            // two slots repeat the final valid page of this tile.
                            __ppu_prefetch_nonebulk_LLC(&mK_paged(8, _0{}, page));
                            __ppu_prefetch_nonebulk_LLC(&mV_paged(8, _0{}, page));
                        }
#endif
                        continue;
                    }
                    int const group_idx = n_block * kNAiuLoads + warp_idx + i * kNWarps;
                    int const row_idx = group_idx * kBlockNPagedPerAiuLoad;
                    int page_idx = group_idx, page_offset = 0;
                    if (page_size_divmod.divisor != kBlockNPagedPerAiuLoad) {
                        page_idx = page_size_divmod.divmod(page_offset, row_idx);
                    }
                    int const page = !Seqlenk_mask || row_idx < seqlen_k
                        ? __ld_smem(&mPageTable[page_idx]) : 0;
                    uniform_page_offsets[i] = {page, page_offset};
                }
                return;
            }
#endif
            int const page_entry_idx = thread_idx % kPageEntryPerWarp;
            int const row = (page_entry_idx * kNWarps + warp_idx) * kBlockNPagedPerAiuLoad;
            int const row_idx = n_block * kBlockN + row;
            if constexpr (Is_QSA) {
                bool flag = (row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k);
#ifndef FA3_HLLM_BUILD
                int const token_index = flag ? __ldg(&mPageTable[row_idx]) : 0;
                int page_offset_local;
                int const page = token_index >= 0 ? page_size_divmod.divmod(page_offset_local, token_index) : -1;
                tPrPageOffsetAiu = {page, page_offset_local};
#else
#ifndef FA3_HLLM_USE_ADDR
                int const token_index_k = flag ? __ldg(&mPageTable[row_idx]) : 0;
                int const token_index_v = flag ? __ldg(&mPageTable[row_idx + get<0>(shape(mPageTable.layout())) / 2]) : 0;
                int page_offset_k, page_offset_v;
                int const page_k = token_index_k >= 0 ? page_size_divmod.divmod(page_offset_k, token_index_k) : -1;
                int const page_v = token_index_v >= 0 ? page_size_divmod.divmod(page_offset_v, token_index_v) : -1;
                tPrHllmKPageOffsetAiu = {page_k, page_offset_k};
                tPrHllmVPageOffsetAiu = {page_v, page_offset_v};
#else
                int64_t const token_index_k = flag ? __ldg(&mPageTable[row_idx]) : int64_t(-1);
                int64_t const token_index_v = flag ? __ldg(&mPageTable[row_idx + get<0>(shape(mPageTable.layout())) / 2]) : int64_t(-1);
                int page_offset_k, page_offset_v;
                int const page_k = token_index_k >= 0 ? page_size_divmod.divmod(page_offset_k, (int)token_index_k) : -1;
                int const page_v = token_index_v >= 0 ? page_size_divmod.divmod(page_offset_v, (int)token_index_v) : -1;
                tPrHllmKPageOffsetAiu = {page_k, page_offset_k};
                tPrHllmVPageOffsetAiu = {page_v, page_offset_v};
#endif // FA3_HLLM_USE_ADDR
#endif // FA3_HLLM_BUILD
            } else {
            int page_idx, page_offset;
            page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
#ifndef FA3_HLLM_BUILD
            int const page = (row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? __ldg(&mPageTable[page_idx]) : 0;
            tPrPageOffsetAiu = {page, page_offset};
#else
            bool flag = (row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k);
#ifndef FA3_HLLM_USE_ADDR
            int const page_k = flag ? __ldg(&mPageTable[page_idx]) : 0;
            int const page_v = flag ? __ldg(&mPageTable[page_idx + get<0>(shape(mPageTable.layout())) / 2]) : 0;
            tPrHllmKPageOffsetAiu = {page_k, page_offset};
            tPrHllmVPageOffsetAiu = {page_v, page_offset};
#else
            int64_t const page_ptr_k = flag ? __ldg(&mPageTable[page_idx]) : __ldg(&mPageTable[0]);
            // note mPageTable's dim is 1
            int64_t const page_ptr_v = flag ? __ldg(&mPageTable[page_idx + get<0>(shape(mPageTable.layout())) / 2]) : __ldg(&mPageTable[get<0>(shape(mPageTable.layout())) / 2]);
            tPrHllmKPageOffsetAiu = {page_ptr_k, page_offset};
            tPrHllmVPageOffsetAiu = {page_ptr_v, page_offset};
#endif // FA3_HLLM_USE_ADDR
#endif // FA3_HLLM_BUILD
            }
            if constexpr (First_iter && !KV_Same_Iter) { compute_V_ptr_aiu(); }
            return;
        }
#endif
        // The uncoalesced gmem load is intentional. This is so that each thread only loads the page table entries
        // it needs, and we don't need any sync between warps.
        // Assuming 8 threads per row, and 176 rows, then the rows from 0 to 175 are loaded by
        // threads 0, 8, 16, ..., 120, 1, 9, ..., 121, 2, 10, ..., 122, etc.
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) {
            int const row = i * NumThreads + (thread_idx % kGmemThreadsPerRow) * (NumThreads / kGmemThreadsPerRow) + (thread_idx / kGmemThreadsPerRow);
            int const row_idx = n_block * kBlockN + row;
            if constexpr (Is_QSA) {
                bool flag = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k);
#ifndef FA3_HLLM_BUILD
                int const token_index = flag ? __ldg(&mPageTable[row_idx]) : 0;
                // The QSA dispatcher requires contiguous physical K and V pages.
                // Every QSA index is still loaded independently; no index continuity assumption.
                if constexpr (QsaConfig::RowBytes) {
                    tPrPageOffset[i] = {token_index >= 0 ? 0 : -1, token_index >= 0 ? token_index : 0};
                } else {
                    int page_offset_local = 0;
                    int const page = token_index >= 0 ? page_size_divmod.divmod(page_offset_local, token_index) : -1;
                    tPrPageOffset[i] = {page, page_offset_local};
                }
#else
#ifndef FA3_HLLM_USE_ADDR
                int const token_index_k = flag ? __ldg(&mPageTable[row_idx]) : 0;
                int const token_index_v = flag ? __ldg(&mPageTable[row_idx + get<0>(shape(mPageTable.layout())) / 2]) : 0;
                int page_offset_k, page_offset_v;
                int const page_k = token_index_k >= 0 ? page_size_divmod.divmod(page_offset_k, token_index_k) : -1;
                int const page_v = token_index_v >= 0 ? page_size_divmod.divmod(page_offset_v, token_index_v) : -1;
                tPrHllmKPageOffset[i] = {page_k, page_offset_k};
                tPrHllmVPageOffset[i] = {page_v, page_offset_v};
#else
                int64_t const token_index_k = flag ? __ldg(&mPageTable[row_idx]) : int64_t(-1);
                int64_t const token_index_v = flag ? __ldg(&mPageTable[row_idx + get<0>(shape(mPageTable.layout())) / 2]) : int64_t(-1);
                int page_offset_k, page_offset_v;
                int const page_k = token_index_k >= 0 ? page_size_divmod.divmod(page_offset_k, (int)token_index_k) : -1;
                int const page_v = token_index_v >= 0 ? page_size_divmod.divmod(page_offset_v, (int)token_index_v) : -1;
                tPrHllmKPageOffset[i] = {page_k, page_offset_k};
                tPrHllmVPageOffset[i] = {page_v, page_offset_v};
#endif // FA3_HLLM_USE_ADDR
#endif // FA3_HLLM_BUILD
            } else {
            int page_idx, page_offset;
            page_idx = page_size_divmod.divmod(page_offset, row_idx + leftpad_k);
            // Add the condition (i + 1) * NumThreads <= kBlockN since that is an upper bound of row
            // and is known at compile time. It avoids branching when e.g., kBlockN = 176 and i = 0.
#ifndef FA3_HLLM_BUILD
#ifdef USE_PPU
            int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? __ldg(&mPageTable[page_idx]) : 0;
#else
            int const page = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k) ? mPageTable[page_idx] : 0;
#endif
            tPrPageOffset[i] = {page, page_offset};
#else
            bool flag = ((i + 1) * NumThreads <= kBlockN || row < kBlockN) && (!Seqlenk_mask || row_idx < seqlen_k);
#ifndef FA3_HLLM_USE_ADDR
            int const page_k = flag ? __ldg(&mPageTable[page_idx]) : 0;
            int const page_v = flag ? __ldg(&mPageTable[page_idx + get<0>(shape(mPageTable.layout())) / 2]) : 0;
            tPrHllmKPageOffset[i] = {page_k, page_offset};
            tPrHllmVPageOffset[i] = {page_v, page_offset};
#else
            int64_t const page_ptr_k = flag ? __ldg(&mPageTable[page_idx]) : __ldg(&mPageTable[0]);
            // note mPageTable's dim is 1
            int64_t const page_ptr_v = flag ? __ldg(&mPageTable[page_idx + get<0>(shape(mPageTable.layout())) / 2]) : __ldg(&mPageTable[get<0>(shape(mPageTable.layout())) / 2]);
            tPrHllmKPageOffset[i] = {page_ptr_k, page_offset};
            tPrHllmVPageOffset[i] = {page_ptr_v, page_offset};
#endif // FA3_HLLM_USE_ADDR
#endif // FA3_HLLM_BUILD
            // if (cute::thread0()) { printf("row = %d, page_idx = %d, page_offset = %d, page = %d, leftpad_k = %d, seqlen_k = %d\n", row, page_idx, page_offset, page, leftpad_k, seqlen_k); }
            }
        }
        if constexpr (First_iter && !KV_Same_Iter) { compute_V_ptr(); }
    };

    template <bool First_iter=false>
    CUTLASS_DEVICE
    void load_page_table_TMA(const int n_block) {
        // We require that page size is a multiple of kBlockN, and there's no leftpad_k
        if (ptr_page_table) {
            bidb_kv_idx = mPageTable[blockN_per_page_size_divmod.divmod(n_block_idx, n_block)];
        } else {
            n_block_idx = n_block;
        }
        if constexpr (First_iter && !KV_Same_Iter) {
            bidb_kv_idx_prev = bidb_kv_idx;
            n_block_idx_prev = n_block_idx;
        }
    };

    CUTLASS_DEVICE
    cute::tuple<int, int> get_indices_for_K_TMA() {
        return {n_block_idx, bidb_kv_idx};
    };

    CUTLASS_DEVICE
    cute::tuple<int, int> get_indices_for_V_TMA() {
        if constexpr (KV_Same_Iter) {
            return {n_block_idx, bidb_kv_idx};
        } else {
            cute::tuple<int, int> const indices = {n_block_idx_prev, bidb_kv_idx_prev};
            bidb_kv_idx_prev = bidb_kv_idx;
            n_block_idx_prev = n_block_idx;
            return indices;
        }
    };

    CUTLASS_DEVICE
    TensorKVPtr compute_K_ptr() {
        Tensor tPrKPtr = make_tensor<Element*>(Shape<Int<kPageEntryPerThread>>{});
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) {
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
#ifndef FA3_HLLM_BUILD
            auto [page, page_offset] = tPrPageOffset[i];
#else
            auto [page, page_offset] = tPrHllmKPageOffset[i];
#endif // FA3_HLLM_BUILD
            if constexpr (Is_QSA) {
                if constexpr (QsaConfig::DirectIndex) {
                    tPrKPtr[i] = page >= 0 ? raw_pointer_cast(mK_paged.data()) + int64_t(page_offset) * (QsaConfig::KVStride ? QsaConfig::KVStride : get<0>(stride(mK_paged.layout()))) : nullptr;
                } else { tPrKPtr[i] = page >= 0 ? &mK_paged(page_offset, _0{}, page) : nullptr; }
            } else {
                tPrKPtr[i] = &mK_paged(page_offset, _0{}, page);
            }
#else
            auto [page_ptr, page_offset] = tPrHllmKPageOffset[i];
            if constexpr (Is_QSA) {
                tPrKPtr[i] = page_ptr >= 0 ? reinterpret_cast<Element*>(page_ptr +
                    static_cast<int64_t>(get<0>(stride(mK_paged.layout())) * page_offset + bidh_offset_k) * sizeof(Element)) : nullptr;
            } else {
                tPrKPtr[i] = reinterpret_cast<Element*>(page_ptr +
                    static_cast<int64_t>(get<0>(stride(mK_paged.layout())) * page_offset + bidh_offset_k) * sizeof(Element));
            }
#endif
        }
        return tPrKPtr;
    };

    CUTLASS_DEVICE
    void compute_V_ptr() {
        #pragma unroll
        for (int i = 0; i < kPageEntryPerThread; ++i) {
#if !(defined(FA3_HLLM_BUILD) && defined(FA3_HLLM_USE_ADDR))
#ifndef FA3_HLLM_BUILD
            auto [page, page_offset] = tPrPageOffset[i];
#else
            auto [page, page_offset] = tPrHllmVPageOffset[i];
#endif // FA3_HLLM_BUILD
            if constexpr (Is_QSA) {
                if constexpr (QsaConfig::DirectIndex) {
                    tPrVPtr[i] = page >= 0 ? raw_pointer_cast(mV_paged.data()) + int64_t(page_offset) * (QsaConfig::KVStride ? QsaConfig::KVStride : get<0>(stride(mV_paged.layout()))) : nullptr;
                } else { tPrVPtr[i] = page >= 0 ? &mV_paged(page_offset, _0{}, page) : nullptr; }
            } else {
                tPrVPtr[i] = &mV_paged(page_offset, _0{}, page);
            }
#else
            auto [page_ptr, page_offset] = tPrHllmVPageOffset[i];
            if constexpr (Is_QSA) {
                tPrVPtr[i] = page_ptr >= 0 ? reinterpret_cast<Element*>(page_ptr +
                    static_cast<int64_t>(get<0>(stride(mV_paged.layout())) * page_offset + bidh_offset_v) * sizeof(Element)) : nullptr;
            } else {
                tPrVPtr[i] = reinterpret_cast<Element*>(page_ptr +
                    static_cast<int64_t>(get<0>(stride(mV_paged.layout())) * page_offset + bidh_offset_v) * sizeof(Element));
            }
#endif
        }
    };

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
    // A four-warp half owns 32 private rows. For the shared 48-row tile,
    // all eight warps copy two N16 panels and cooperate on the third.
    template <bool Shared>
    CUTLASS_DEVICE int2 union_indices(int first, int tail = 0) const {
        static_assert(Is_QSA && QsaConfig::GroupPrefix && QsaConfig::DirectIndex);
        static_assert(NumThreads == 256 && kBlockN == 32 && kGmemThreadsPerRow == 8);
        int const row = (thread_idx >> 3) & (Shared ? 31 : 15);
        int const other = Shared ? tail + (thread_idx >> 4) : first + row + 16;
        return make_int2(__ldg(&mPageTable[first + row]), __ldg(&mPageTable[other]));
    }

    template <bool Shared, bool IsK, class StageTensor>
    CUTLASS_DEVICE void load_union_tile(int2 ids, StageTensor&& stage) {
        static_assert(kHeadDim == 256 && kHeadDimV == 256 && kGmemElemsPerLoad == 8);
        static_assert(std::is_same_v<Element, cutlass::bfloat16_t>);
        using Vec = cute::uint128_t;
        auto const& paged = IsK ? mK_paged : mV_paged;
        uint64_t const step = uint64_t(QsaConfig::KVStride ? QsaConfig::KVStride
            : get<0>(stride(paged.layout()))) * sizeof(Element);
        uint64_t const base = reinterpret_cast<uint64_t>(raw_pointer_cast(paged.data()));
        auto src = [&](int id) {
            return reinterpret_cast<Vec const*>(base + uint64_t(uint32_t(id)) * step);
        };
        auto* const out = reinterpret_cast<Vec*>(cute::raw_pointer_cast(stage.data()));
        auto send = [&](Vec const* ptr, int r, int c) {
            constexpr int row_stride = !Shared && IsK ? 512 : 256;
            constexpr int col_stride = Shared || IsK ? 1024 : 512;
            int const dst = (r & 15) * 8 + (r >> 4) * row_stride + ((c >> 3) & 1) * 128
                + (c >> 4) * col_stride + ((c ^ r) & 7);
            cute::PPU_CP_ASYNC_CACHEALWAYS<Vec>::copy(ptr[c], out[dst]);
        };
        int const row = (thread_idx >> 3) & (Shared ? 31 : 15);
        auto const* x = src(ids.x);
        auto const* y = src(ids.y);
        if constexpr (Shared) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                send(y, 32 + (thread_idx >> 4), (thread_idx & 15) + 16 * i);
            }
        }
        // Stagger the 128-byte stripes issued by the two four-warp groups.
        int const rotation = (thread_idx >> 7) ^ ((row >> 1) & 1);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int const col = (thread_idx & 7) + 8 * (((i >> 1) + 2 * (i & 1)) ^ rotation);
            send(x, row, col);
            if constexpr (!Shared) { send(y, row + 16, col); }
        }
    }

    template <bool Seqlenk_mask=false>
    CUTLASS_DEVICE
    void prefetch_K_tokens(const int n_block, TensorQsaTokens &tokens) {
        static_assert(Is_QSA && QsaConfig::DirectIndex);
        static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);
        int const seqlenk_row_limit = -int(get<0>(tKcK(_0{}, _0{}, _0{}))) + (EvenN
            ? seqlen_k - n_block * kBlockN
            : (!Seqlenk_mask ? kBlockN : std::min(seqlen_k - n_block * kBlockN, kBlockN)));
        #pragma unroll
        for (int m = 0; m < size(tokens); ++m) {
            bool const should_load = EvenN
                ? (!Seqlenk_mask || get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit)
                : get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
            int const row_idx = n_block * kBlockN + get<0>(tKcK(_0{}, m, _0{}));
            if constexpr (QsaConfig::RowBytes == 512) {
                static_assert(kGmemThreadsPerRow == 32);
                tokens(m) = __ppu_read_firstlane(should_load)
                    ? __ld_smem(&mPageTable[__ppu_read_firstlane(row_idx)]) : -1;
            } else {
                tokens(m) = should_load ? __ldg(&mPageTable[row_idx]) : -1;
            }
        }
    }
#endif

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150 && defined(USE_PPU) && USE_AIU && FLASHATTENTION_ENABLE_DECOUPLED
    // A producer warp owns one logical stripe; its source may start anywhere
    // within a physical page, while the paired destination is page-independent.
    template <bool PadPartialStripe, bool Seqlenk_mask, typename StageTensor>
    CUTLASS_DEVICE void load_paired_kv(int n_block, StageTensor const& stage,
                                      TensorKVPtrAiu source, AiuDesc descriptor) {
        using Copy = cute::PPU0015_D256_PairedKVLoad<Element, false>;
        static_assert(PairedKV && PagedKVAiu && KV_Same_Iter && !UniformAiuPageIds);
        static_assert(kBlockN == Copy::Rows && kHeadDim == 256 && kHeadDimV == 256
            && kBlockNPagedPerAiuLoad == Copy::StripeRows && kNWarps == 4 && kPageEntryPerWarp == 1);
        auto* destination = cute::raw_pointer_cast(stage.data());
        if constexpr (Seqlenk_mask) {
            int const valid_rows = std::min(Copy::StripeRows,
                seqlen_k - (n_block * kBlockN + warp_idx * Copy::StripeRows));
            // The first PV skips fully invalid stripes. AIU pads a partial V stripe.
            if (valid_rows <= 0) { return; }
            if constexpr (PadPartialStripe) { descriptor.dim_h = valid_rows; }
        }
        #pragma unroll
        for (int band = 0; band < Copy::Bands; ++band) {
            Copy::copy_stripe(destination, source, descriptor, warp_idx, band);
        }
    }
#endif

    template <bool Seqlenk_mask=false,
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
              bool PrefetchedTokens=false, bool ValidatedUnion=false,
#endif
              typename TensorK>
    CUTLASS_DEVICE
    void load_K(const int n_block, TensorK &&sK
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                , QsaTokenArgument<PrefetchedTokens> const& prefetched_tokens = {}
#endif
    ) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        static_assert(!PrefetchedTokens || (Is_QSA && QsaConfig::DirectIndex));
#endif
#if defined(__HGGC_ARCH__) &&  __HGGC_ARCH__ >= 100 && defined(USE_PPU) && USE_AIU
#if __HGGC_ARCH__ >= 150 && FLASHATTENTION_ENABLE_DECOUPLED
        if constexpr (PairedKV) {
            load_paired_kv<false, Seqlenk_mask>(n_block, sK, compute_K_ptr_aiu(),
                                               gmem_tiled_copy_k_aiu.desc_);
            return;
        } else
#endif
        if constexpr (PagedKVAiu) {
            TensorKVPtrAiu tPrKPtrAiu = nullptr;
            if constexpr (!UniformAiuPageIds) { tPrKPtrAiu = compute_K_ptr_aiu(); }
            Tensor tKsK = gmem_thr_copy_k_aiu.partition_D(sK);
            #pragma unroll
            for (int m = 0; m < kPageEntryPerWarp; m++) {
                int row_idx = warp_idx + m * kNWarps;
                int row_page = row_idx * kBlockNPagedPerAiuLoad;
                if (row_page >= kBlockN) { break; }
                if constexpr (Seqlenk_mask) {
                    if (n_block * kBlockN + row_page >= seqlen_k) { break; }
                }
                // it's safe for load_K to read without predicate, thus no need to set AIU boundary.
                Element* k_ptr;
                if constexpr (UniformAiuPageIds) {
                    auto [page, page_offset] = uniform_page_offsets[m];
                    k_ptr = &mK_paged(page_offset, _0{}, page);
                } else if constexpr (kPageEntryPerWarp > 1) {
                    k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtrAiu), m));
                } else {
                    k_ptr = tPrKPtrAiu;
                }
                if constexpr (Is_QSA) {
                    if (k_ptr == nullptr) { continue; }
                }
                Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), make_shape(kBlockNPagedPerAiuLoad, shape<1>(mK_paged)), select<0, 1>(stride(mK_paged)));
                Tensor mK_paged_cur_copy = cute::tiled_divide(make_mix_tensor_like(mK_paged_cur), Shape<Int<kBlockNPagedPerAiuLoad>, Int<kBlockKGmem>>{})(_, _0{}, _);
                cute::copy(gmem_tiled_copy_k_aiu, mK_paged_cur_copy, tKsK(_, row_idx, _));
            }
            return;
        }
#endif
        // Do we need bound check to make sure the row doesn't go above kBlockN
        static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;

        Tensor tPrKPtr = compute_K_ptr();
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor tKsK = gmem_thr_copy_kv.partition_D(sK);
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        uint32_t const qsa_native_k_base = native_kv_copy_base();
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        uint64_t const qsa_k_stride_bytes = [&] {
            if constexpr (Is_QSA && QsaConfig::DirectIndex) {
                return uint64_t(QsaConfig::KVStride ? QsaConfig::KVStride
                    : get<0>(stride(mK_paged.layout()))) * uint64_t(sizeof(Element));
            } else { return uint64_t(0); }
        }();
#endif

        // We want to use the row indices of thread0 to compare, since that is known at compile time.
        // So we subtract the limit by the first row index of this thread (get<0>(tKcK(_0{}, _0{}, _0{})))
        int const seqlenk_row_limit = -int(get<0>(tKcK(_0{}, _0{}, _0{}))) + (EvenN
            ? seqlen_k - n_block * kBlockN
            : (!Seqlenk_mask ? kBlockN : std::min(seqlen_k - n_block * kBlockN, kBlockN)));
        #pragma unroll
        for (int m = 0; m < size<1>(tKsK); ++m) {
            bool const should_load = EvenN
                ? (!Seqlenk_mask || get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit)
                : get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
            Element const* k_ptr;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            bool token_valid = true;
#endif
            if constexpr (QsaConfig::DirectIndex) {
                int const row_idx = n_block * kBlockN + get<0>(tKcK(_0{}, m, _0{}));
                int token;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (PrefetchedTokens) {
                    token = prefetched_tokens(m);
                } else
#endif
                if constexpr (QsaConfig::RowBytes == 512) {
                    // A whole warp copies one row; its index and predicate are uniform.
                    static_assert(kGmemThreadsPerRow == 32);
                    token = __ppu_read_firstlane(should_load)
                        ? __ld_smem(&mPageTable[__ppu_read_firstlane(row_idx)]) : -1;
                } else {
                    token = should_load ? __ldg(&mPageTable[row_idx]) : -1;
                }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (ReuseQsaTokenIndex) { qsa_tokens(m) = token; }
#endif
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                if constexpr (Is_QSA) {
                    token_valid = token >= 0;
                    k_ptr = reinterpret_cast<Element const*>(
                        reinterpret_cast<uint64_t>(raw_pointer_cast(mK_paged.data()))
                        + uint64_t(uint32_t(token)) * qsa_k_stride_bytes);
                } else
#endif
                {
                    k_ptr = token >= 0 ? raw_pointer_cast(mK_paged.data()) + int64_t(token) * (QsaConfig::KVStride ? QsaConfig::KVStride : get<0>(stride(mK_paged.layout()))) : nullptr;
                }
            } else { k_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow)); }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            static_assert(!ValidatedUnion || (Is_QSA && QsaConfig::GroupPrefix && !Seqlenk_mask));
            bool const qsa_valid = !Is_QSA || ValidatedUnion || (token_valid && k_ptr != nullptr);
#else
            bool const qsa_valid = !Is_QSA || k_ptr != nullptr;
#endif
            if constexpr (Is_QSA && !QsaConfig::RowBytes) {
                if (!qsa_valid) { continue; }
            }
            Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
            Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
            if (QsaConfig::RowBytes || should_load) {
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                // Prepare guarantees real page IDs even for padding in validated union tiles.
                // Interleave the two halves of the row without changing the CUTE mapping.
                constexpr bool Interleave = InterleaveUnionRow && ValidatedUnion && EvenN && !QsaConfig::NativeK
                    && decltype(size<2>(tKsK))::value >= 4;
#else
                constexpr bool Interleave = false;
#endif
                #pragma unroll
                for (int issue = 0; issue < size<2>(tKsK); ++issue) {
                    int const issue_stripe = Interleave ? (issue >> 1) + (issue & 1) * (size<2>(tKsK) / 2) : issue;
                    // Permute the four 128-byte copies identically in source and destination.
                    int const k = (Interleave && NumThreads == 256 && kGmemThreadsPerRow == 8 && size<2>(tKsK) == 4)
                        ? (issue_stripe ^ ((thread_idx >> 4) & 1)) : issue_stripe;
                    int const ki = (Is_QSA && QsaConfig::GroupPrefix)
                        ? int(uint32_t(get<1>(tKcK(_0{}, _0{}, k))) / uint32_t(kGmemElemsPerLoad))
                        : get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (Interleave) {
                        using Atom = cute::Copy_Atom<cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>, Element>;
                        cute::copy(Atom{}, mK_paged_cur_copy(_, ki), tKsK(_, m, k));
                    } else if constexpr (QsaConfig::NativeK) {
                        // Offset within the native K tile; preserve the tensor's base.
                        uint32_t const offset = native_kv_copy_offset(qsa_native_k_base, m, k);
                        auto dst = make_tensor(make_smem_ptr(&sK(_0{}, _0{})) + offset, Shape<_8>{});
                        cute::copy(gmem_tiled_copy_kv.with(QsaConfig::RowBytes ? should_load && qsa_valid : tKpK(_0{}, k)), mK_paged_cur_copy(_, ki), dst);
                    } else
#endif
                    {
                    cute::copy(gmem_tiled_copy_kv.with(QsaConfig::RowBytes ? should_load && qsa_valid : tKpK(_0{}, k)), mK_paged_cur_copy(_, ki), tKsK(_, m, k));
                    }
                }
            }  // Don't need to clear out the rest of the smem since we'll mask out the scores anyway
        }
    };

    template <bool Seqlenk_mask=false, bool SkipFullVTailClear=false,
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
              bool ValidatedUnion=false,
#endif
              typename TensorV>
    CUTLASS_DEVICE
    void load_V(const int n_block, TensorV &&sV) {
#if defined(__HGGC_ARCH__) &&  __HGGC_ARCH__ >= 100 && defined(USE_PPU) && USE_AIU
#if __HGGC_ARCH__ >= 150 && FLASHATTENTION_ENABLE_DECOUPLED
        if constexpr (PairedKV) {
            compute_V_ptr_aiu();
            load_paired_kv<true, Seqlenk_mask>(n_block, sV, tPrVPtrAiu,
                                              gmem_tiled_copy_v_aiu.desc_);
            return;
        } else
#endif
        if constexpr (PagedKVAiu) {
            if constexpr (KV_Same_Iter && !UniformAiuPageIds) { compute_V_ptr_aiu(); }
            Tensor tVsV = gmem_thr_copy_v_aiu.partition_D(sV);
            if constexpr (!Seqlenk_mask) {
                gmem_tiled_copy_v_aiu.desc_.dim_h = kBlockNPagedPerAiuLoad;
            } else if constexpr (!SkipFullVTailClear) {
                // The masked AIU copy zeros a partially valid group. Only
                // issue explicit clears if an entire group is missing.
                constexpr bool bf16_mtp5 = cute::is_same_v<QsaConfig, Bf16Mtp5StaticConfig>
                                       || std::is_base_of_v<Bf16Mtp5LongConfig, QsaConfig>;
                if (!bf16_mtp5 || seqlen_k - n_block * kBlockN <= kBlockN - kBlockNPagedPerAiuLoad) {
                    static constexpr bool EvenN_cp = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;
                    auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
                    Tensor tVsV_cp = gmem_thr_copy_kv.partition_D(sV);
                    Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});
                    Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
                    Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);
                    int const clear_row_limit = cute::ceil_div(seqlen_k - n_block * kBlockN, kBlockNPagedPerAiuLoad) * kBlockNPagedPerAiuLoad - get<0>(tVcV(_0{}, _0{}, _0{}));
                    #pragma unroll
                    for (int m = 0; m < size<1>(tVsV_cp); ++m) {
                        if (EvenN_cp || m < size<1>(tVsV_cp) - 1 || get<0>(tVcV(_0{}, m, _0{})) < kBlockN) {
                            if (get<0>(t0VcV(_0{}, m, _0{})) >= clear_row_limit) {
                                #pragma unroll
                                for (int k = 0; k < size<2>(tVsV_cp); ++k) {
                                    cute::clear(tVsV_cp(_, m, k));
                                }
                            }
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < kPageEntryPerWarp; m++) {
                int row_idx = warp_idx + m * kNWarps;
                int row_page = row_idx * kBlockNPagedPerAiuLoad;
                if (row_page >= kBlockN) { break; }
                if constexpr (Seqlenk_mask) {
                    int row = n_block * kBlockN + row_page;
                    // Fully invalid groups are cleared above or skipped by the first PV.
                    if (row >= seqlen_k) { break; }
                    gmem_tiled_copy_v_aiu.desc_.dim_h = std::min(kBlockNPagedPerAiuLoad, seqlen_k - row);
                }
                Element* v_ptr;
                if constexpr (UniformAiuPageIds) {
                    auto [page, page_offset] = uniform_page_offsets[m];
                    v_ptr = &mV_paged(page_offset, _0{}, page);
                } else if constexpr (kPageEntryPerWarp > 1) {
                    v_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtrAiu), m));
                } else {
                    v_ptr = tPrVPtrAiu;
                }
                if constexpr (Is_QSA) {
                    if (v_ptr == nullptr) { continue; }
                }
                Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), make_shape(kBlockNPagedPerAiuLoad, shape<1>(mV_paged)), select<0, 1>(stride(mV_paged)));
                Tensor mV_paged_cur_copy = cute::tiled_divide(make_mix_tensor_like(mV_paged_cur), Shape<Int<kBlockNPagedPerAiuLoad>, Int<kBlockKGmem>>{})(_, _0{}, _);
                cute::copy(gmem_tiled_copy_v_aiu, mV_paged_cur_copy, tVsV(_, row_idx, _));
            }
            if constexpr (!KV_Same_Iter) { compute_V_ptr_aiu(); }
            return;
        }
#endif
        // Do we need bound check to make sure the row doesn't go above kBlockN
        static constexpr bool EvenN = kBlockN % CUTE_STATIC_V(shape<0>(GmemLayoutAtomKVCpAsync{})) == 0;

        if constexpr (KV_Same_Iter) { compute_V_ptr(); }
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor tVsV = gmem_thr_copy_kv.partition_D(sV);
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        uint64_t const qsa_v_stride_bytes = [&] {
            if constexpr (Is_QSA && QsaConfig::DirectIndex) {
                return uint64_t(QsaConfig::KVStride ? QsaConfig::KVStride
                    : get<0>(stride(mV_paged.layout()))) * uint64_t(sizeof(Element));
            } else { return uint64_t(0); }
        }();
#endif

#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        static constexpr bool NativeV = QsaConfig::NativeK && QsaConfig::TsmKV;
        static_assert(!NativeV || (NumThreads == 64 && kBlockN == 32 && kHeadDimV == 256));
        uint32_t const native_base = NativeV ? native_kv_copy_base() : 0u;
#endif
        int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tVcV(_0{}, _0{}, _0{}));
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
        static constexpr bool QsaVIndexWindow = Is_QSA && QsaConfig::DirectIndex && !ReuseQsaTokenIndex
            && QsaConfig::TsmQ && (QsaConfig::Stages != 1 || QsaConfig::TsmKV || QsaConfig::RowBytes != 256);
        // Keep only this call's next four V indices live.
        using VCallTokens = std::conditional_t<QsaVIndexWindow,
            decltype(make_tensor<int>(Shape<Int<4>>{})), cute::tuple<>>;
        VCallTokens v_call_tokens;
        auto fetch_v_token = [&](int m) {
            if constexpr (QsaVIndexWindow) {
                if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tVcV(_0{}, m, _0{})) < kBlockN) {
                    bool const should_load = !Seqlenk_mask || get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
                    int const row_idx = n_block * kBlockN + get<0>(tVcV(_0{}, m, _0{}));
                    if constexpr (QsaConfig::RowBytes == 512) {
                        static_assert(kGmemThreadsPerRow == 32);
                        return __ppu_read_firstlane(should_load)
                            ? __ld_smem(&mPageTable[__ppu_read_firstlane(row_idx)]) : -1;
                    } else {
                        return should_load ? __ldg(&mPageTable[row_idx]) : -1;
                    }
                }
            }
            return -1;
        };
        if constexpr (QsaVIndexWindow) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                if (p < size<1>(tVsV)) { v_call_tokens(p) = fetch_v_token(p); }
            }
#ifdef USE_PPU
            __ppu_sched_bound();
#endif
        }
#endif
        #pragma unroll
        for (int m = 0; m < size<1>(tVsV); ++m) {
            // Faster to rely on the cp.async to clear smem that are out of bound,
            // rather than calling cute::clear directly.
            // We have to be careful not to write to smem past `kBlockN` if !EvenN.
            // If kBlockN doesn't evenly divide the tiled copy, only the last `m` needs to checked
            if (EvenN || m < size<1>(tVsV) - 1 || get<0>(tVcV(_0{}, m, _0{})) < kBlockN) {
                bool const should_load = !Seqlenk_mask || get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
                Element const* v_ptr;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                bool token_valid = true;
#endif
                if constexpr (QsaConfig::DirectIndex) {
                    int token;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (ReuseQsaTokenIndex) {
                        token = qsa_tokens(m);
                    } else if constexpr (QsaVIndexWindow) {
                        token = v_call_tokens(m % 4);
                    } else
#endif
                    {
                        int const row_idx = n_block * kBlockN + get<0>(tVcV(_0{}, m, _0{}));
                        if constexpr (QsaConfig::RowBytes == 512) {
                            static_assert(kGmemThreadsPerRow == 32);
                            token = __ppu_read_firstlane(should_load)
                                ? __ld_smem(&mPageTable[__ppu_read_firstlane(row_idx)]) : -1;
                        } else {
                            token = should_load ? __ldg(&mPageTable[row_idx]) : -1;
                        }
                    }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (Is_QSA) {
                        token_valid = token >= 0;
                        v_ptr = reinterpret_cast<Element const*>(
                            reinterpret_cast<uint64_t>(raw_pointer_cast(mV_paged.data()))
                            + uint64_t(uint32_t(token)) * qsa_v_stride_bytes);
                    } else
#endif
                    {
                        v_ptr = token >= 0 ? raw_pointer_cast(mV_paged.data()) + int64_t(token) * (QsaConfig::KVStride ? QsaConfig::KVStride : get<0>(stride(mV_paged.layout()))) : nullptr;
                    }
                } else { v_ptr = reinterpret_cast<Element const*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow)); }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                static_assert(!ValidatedUnion || (Is_QSA && QsaConfig::GroupPrefix && !Seqlenk_mask));
                bool const qsa_valid = !Is_QSA || ValidatedUnion || (token_valid && v_ptr != nullptr);
#else
                bool const qsa_valid = Is_QSA ? (v_ptr != nullptr) : true;
#endif
                Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
                Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                // Prepare guarantees real page IDs even for padding in validated union tiles.
                // Interleave the two halves of the row without changing the CUTE mapping.
                constexpr bool Interleave = InterleaveUnionRow && ValidatedUnion && EvenN && !NativeV
                    && decltype(size<2>(tVsV))::value >= 4;
#else
                constexpr bool Interleave = false;
#endif
                #pragma unroll
                for (int issue = 0; issue < size<2>(tVsV); ++issue) {
                    int const issue_stripe = Interleave ? (issue >> 1) + (issue & 1) * (size<2>(tVsV) / 2) : issue;
                    // Permute the four 128-byte copies identically in source and destination.
                    int const k = (Interleave && NumThreads == 256 && kGmemThreadsPerRow == 8 && size<2>(tVsV) == 4)
                        ? (issue_stripe ^ ((thread_idx >> 4) & 1)) : issue_stripe;
                    int const ki = (Is_QSA && QsaConfig::GroupPrefix)
                        ? int(uint32_t(get<1>(tVcV(_0{}, _0{}, k))) / uint32_t(kGmemElemsPerLoad))
                        : get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
                    if constexpr (Interleave) {
                        using Atom = cute::Copy_Atom<cute::PPU_CP_ASYNC_CACHEALWAYS<cute::uint128_t>, Element>;
                        cute::copy(Atom{}, mV_paged_cur_copy(_, ki), tVsV(_, m, k));
                    } else if constexpr (NativeV) {
                        uint32_t const offset = native_kv_copy_offset(native_base, m, k);
                        auto dst = make_tensor(make_smem_ptr(&sV(_0{}, _0{})) + offset, Shape<_8>{});
                        cute::copy(gmem_tiled_copy_kv.with(should_load && qsa_valid), mV_paged_cur_copy(_, ki), dst);
                    } else
#endif
                    {
                        cute::copy(gmem_tiled_copy_kv.with((QsaConfig::RowBytes || tVpV(_0{}, k)) && should_load && qsa_valid), mV_paged_cur_copy(_, ki), tVsV(_, m, k));
                    }
                }
            }
#if defined(USE_PPU) && defined(FLASHATTENTION_ENABLE_QSA)
            if constexpr (QsaVIndexWindow) {
                if (m + 4 < size<1>(tVsV)) { v_call_tokens(m % 4) = fetch_v_token(m + 4); }
            }
#endif
        }
        if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
    };

    template <typename TensorK>
    CUTLASS_DEVICE
    void store_K(const int n_block, TensorK &&tKrK) {
        Tensor tPrKPtr = compute_K_ptr();
        // We're using the same partitioning as GmemTiledCopyKVCpAsync (used for loading)
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor cK = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDim>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tKcK = gmem_thr_copy_kv.partition_S(cK);
        Tensor t0KcK = gmem_thr0_copy_kv.partition_S(cK);

        GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
        // We want to use the row indices of thread0 to compare, since that is known at compile time.
        // So we subtract the limit by the first row index of this thread (get<0>(tKcK(_0{}, _0{}, _0{})))
        // int const seqlenk_row_limit = seqlen_k - n_block * kBlockN - get<0>(tKcK(_0{}, _0{}, _0{}));
        int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tKcK(_0{}, _0{}, _0{}));
        // if (threadIdx.x == 128) { printf("bidx = %d, bidy = %d, bidz = %d, seqlen_k = %d, seqlenk_row_limit = %d\n", blockIdx.x, blockIdx.y, blockIdx.z, seqlen_k, seqlenk_row_limit); }
        #pragma unroll
        for (int m = 0; m < size<1>(tKrK); ++m) {
            bool const should_load = get<0>(t0KcK(_0{}, m, _0{})) < seqlenk_row_limit;
            Element* k_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrKPtr(m / kGmemThreadsPerRow)), (m % kGmemThreadsPerRow), kGmemThreadsPerRow));
            Tensor mK_paged_cur = make_tensor(make_gmem_ptr(k_ptr), Shape<Int<kHeadDim>>{});
            Tensor mK_paged_cur_copy = cute::tiled_divide(mK_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
            if (should_load) {
                #pragma unroll
                for (int k = 0; k < size<2>(tKrK); ++k) {
                    int const ki = get<1>(tKcK(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    if (tKpK(_0{}, k)) {
                        cute::copy(gmem_tiled_copy_kv_store, tKrK(_, m, k), mK_paged_cur_copy(_, ki));
                    }
                }
            }
        }
    };

    template <typename TensorV>
    CUTLASS_DEVICE
    void store_V(const int n_block, TensorV &&tVrV) {
        if constexpr (KV_Same_Iter) { compute_V_ptr(); }
        // Only for index calculation, since all the indices of thread 0 are known at compile time
        auto gmem_thr0_copy_kv = gmem_tiled_copy_kv.get_thread_slice(_0{});
        Tensor cV = cute::make_identity_tensor(Shape<Int<kBlockN>, Int<kHeadDimV>>{});  // (BLK_N,BLK_K) -> (blk_n,blk_k)
        // Repeat the partitioning with identity layouts
        Tensor tVcV = gmem_thr_copy_kv.partition_S(cV);
        Tensor t0VcV = gmem_thr0_copy_kv.partition_S(cV);

        GmemTiledCopyKVStore gmem_tiled_copy_kv_store;
        int const seqlenk_row_limit = std::min(seqlen_k - n_block * kBlockN, kBlockN) - get<0>(tVcV(_0{}, _0{}, _0{}));
        #pragma unroll
        for (int m = 0; m < size<1>(tVrV); ++m) {
            bool const should_load = get<0>(t0VcV(_0{}, m, _0{})) < seqlenk_row_limit;
            Element* v_ptr = reinterpret_cast<Element*>(__shfl_sync(0xffffffff, reinterpret_cast<uint64_t>(tPrVPtr(m / kGmemThreadsPerRow)), m % kGmemThreadsPerRow, kGmemThreadsPerRow));
            Tensor mV_paged_cur = make_tensor(make_gmem_ptr(v_ptr), Shape<Int<kHeadDimV>>{});
            Tensor mV_paged_cur_copy = cute::tiled_divide(mV_paged_cur, Shape<Int<kGmemElemsPerLoad>>{});
            if (should_load) {
                #pragma unroll
                for (int k = 0; k < size<2>(tVrV); ++k) {
                    int const ki = get<1>(tVcV(_0{}, _0{}, k)) / kGmemElemsPerLoad;
                    if (tVpV(_0{}, k)) {
                        cute::copy(gmem_tiled_copy_kv_store, tVrV(_, m, k), mV_paged_cur_copy(_, ki));
                    }
                }
            }
        }
        if constexpr (!KV_Same_Iter) { compute_V_ptr(); }
    };


};

} // namespace flash
