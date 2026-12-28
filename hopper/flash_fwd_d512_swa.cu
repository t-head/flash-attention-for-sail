#include "flash_fwd_d512_swa.h"

#ifdef FLASHATTENTION_PPU_D512_SWA
#include "softmax.h"

namespace flash_d512_detail {

using namespace cute;
struct D512SwaParams {
    const uint16_t* q;
    const uint16_t* k;
    const uint16_t* v;
    uint16_t* o;
    float* lse;
    const float* sink;
    const int* page_table;
    const int* lengths;
    const int* cu_q;
    const int* cu_k;
    const int* used_q;
    int64_t q_token_stride;
    int64_t q_head_stride;
    int64_t q_batch_stride;
    int64_t k_token_stride;
    int64_t v_token_stride;
    int64_t k_page_stride;
    int64_t v_page_stride;
    int64_t page_table_stride;
    int q_length;
    int total_q;
    int num_heads;
    int batch;
    int page_size;
    float scale;
    float* partial_o;
    float* partial_lse;
    int64_t partial_o_split_stride;
    int64_t partial_o_batch_stride;
    int64_t partial_o_row_stride;
    int64_t partial_o_head_stride;
    int64_t partial_lse_split_stride;
    int64_t partial_lse_batch_stride;
    int64_t partial_lse_head_stride;
    int num_splits;
};

// Each CTA covers 64 heads of one query and one KV partition. Warps 0-3
// and 4-7 compute the two D256 partial scores for the same head rows; after
// summing scores, each group accumulates its own D256 output columns.
constexpr int kHeadsPerCTA = 64;
constexpr int kDim = 512;
constexpr int kTileN = 32;
constexpr int kCubeW = 64;
constexpr int kThreads = 256;
constexpr int kQElements = kHeadsPerCTA * kDim;
constexpr int kKvElements = kTileN * kDim;
constexpr int kScoreElements = kThreads * 16 * sizeof(float) / sizeof(uint16_t);
constexpr int kVElements = 2 * kKvElements;
// Q is cached in registers before this space becomes two V buffers plus
// partial-score scratch. K uses one buffer throughout the KV loop.
constexpr int kQvElements = kVElements + kScoreElements;
constexpr int kSmemBytes = (kQvElements + kKvElements) * sizeof(uint16_t);
static_assert(kSmemBytes <= 128 * 1024);
constexpr int kAtoms = 16;
constexpr int kHalfWarpGroup = kThreads / 2;

__device__ __forceinline__ int d512_staged_start(int q_start, int batch) {
    return (q_start + kD512GatherRows - 1) / kD512GatherRows * kD512GatherRows
        + batch * kD512GatherSuffix;
}

using BF16 = cutlass::bfloat16_t;

#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
template <bool Transpose, bool AOperand>
__device__ __forceinline__ void read_matrix(uint32_t (&out)[4], int addr) {
    constexpr int lbo = AOperand || Transpose ? 1 : 64;
    constexpr int sbo = AOperand || Transpose ? 64 : 1;
    PPU0015_TSM_LD_SWZL_IMPL<BF16, Transpose>{}(
        reinterpret_cast<int*>(out), addr, lbo, sbo, 0);
}

__device__ __forceinline__ void mma(float (&out)[8], uint32_t const (&a)[4], uint32_t const (&b)[4]) {
    asm volatile(
        "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
        "{%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+r"(out[0]), "+r"(out[1]), "+r"(out[2]), "+r"(out[3]),
          "+r"(out[4]), "+r"(out[5]), "+r"(out[6]), "+r"(out[7])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]), "r"(b[2]), "r"(b[3]));
}

template <int Rows>
__device__ __forceinline__ void copy_cube(
        uint16_t* dst, uint16_t const* src, int rows, int64_t stride, int cube) {
    AiuDesc desc;
    desc.init(nullptr, rows, kDim, stride);
    PPU0015_AIU_LOAD_IMPL<Int<Rows * kCubeW * 16>, 16, Rows, kCubeW, true>{}(
        dst + cube * Rows * kCubeW, src, desc, cube * kCubeW, 0, 0);
}

template <int Rows>
__device__ __forceinline__ void load_tile(
        uint16_t* dst, uint16_t const* src, int rows, int64_t stride, int warp) {
    copy_cube<Rows>(dst, src, rows, stride, warp);
    cute::cp_async_fence();
}

__device__ __forceinline__ int operand_offset(int dim_atom, int key_atom) {
    return dim_atom / 4 * 256 + dim_atom % 4 * 2 + key_atom * 128;
}

struct PagedTile {
    int first_page;
    int second_page;
    int in_page;
    int prefix;
    int tail;
};

__device__ __forceinline__ PagedTile translate_paged_tile(
        int const* table, int page_size, int start, int valid_rows) {
    static_assert(kTileN <= 64);
    int const shift = page_size == 64 ? 6 : 7;
    int const in_page = start & (page_size - 1);
    int const prefix = min(valid_rows, page_size - in_page);
    int const first = __ldg(table + (start >> shift));
    int const second = valid_rows > prefix ? __ldg(table + (start >> shift) + 1) : 0;
    return {first, second, in_page, prefix, valid_rows - prefix};
}

__device__ __forceinline__ void load_paged_tile(
        uint16_t* dst, uint16_t const* src, int64_t token_stride, int64_t page_stride,
        int page_size, int warp, PagedTile const& mapped) {
    static_assert(kThreads == kTileN * 8);
    auto const* page = src + int64_t(mapped.first_page) * page_stride;
    auto* destination = dst + warp * kTileN * kCubeW;
    uint32_t const address = static_cast<uint32_t>(__cvta_generic_to_shared(destination));
    uint64_t const stride_w = token_stride * 2;
    uint64_t const stride_n = stride_w * page_size;
    asm volatile(
        "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
        "[%0], [%1], {%2, %3, %4}, {%5, %6, %7}, {%8, %9}, {%10, %11, %12}, %13;\n"
        :: "r"(address), "l"(page), "r"(kDim), "r"(page_size), "r"(1),
           "r"(kCubeW), "r"(mapped.prefix), "r"(1), "l"(stride_w), "l"(stride_n),
           "r"(warp * kCubeW), "r"(mapped.in_page), "r"(0), "r"(0));
    int const key = threadIdx.x / 8;
    int const row = mapped.prefix + key;
    int const lane = threadIdx.x % 8;
    if (row < kTileN) {
        bool const valid = key < mapped.tail;
        int64_t const input = valid
            ? int64_t(mapped.second_page) * page_stride + int64_t(key) * token_stride : 0;
        int const shared_offset = (row * kCubeW + lane * 8) ^ ((row & 7) << 3);
        #pragma unroll
        for (int cube = 0; cube < kDim / kCubeW; ++cube) {
            __ppu_pipeline_memcpy_async_zfill(
                dst + cube * kTileN * kCubeW + shared_offset,
                src + input + cube * kCubeW + lane * 8, 16, valid ? 0 : 16, 1);
        }
    }
    cute::cp_async_fence();
}

#endif

__device__ __forceinline__ int find_query_batch(int const* cu_q, int batch, int query) {
    int lo = 0, hi = batch;
    while (lo + 1 < hi) {
        int const mid = (lo + hi) / 2;
        if (cu_q[mid] <= query) { lo = mid; }
        else { hi = mid; }
    }
    return lo;
}

// Keep the two FP32 softmax fragments and the unnormalized PV accumulator
// in their original per-thread order across a Verify4 handoff.
enum class WindowStage { Whole, Prefix, Finish };
constexpr int kWindowState = (kAtoms * 8 + 4) * kThreads;
constexpr int kWindowCut = 7;
constexpr int kVerifyQueries = 4;
constexpr int kWindowSlots = 2 * 39;  // Two resident CTAs per CU on M890P.
constexpr int kPrefixTasks = 3;

// One task covers one query position and 64 heads. If W full waves leave E
// tasks, E CTAs each take W+1 tasks and the rest take W. Shorten three
// tasks on each of the E CTAs, keeping the prefix launch within one wave.
struct WindowSchedule {
    int waves;
    int extra;

    __device__ __forceinline__ int task(int block, int item) const {
        int const count = kPrefixTasks - 1 + int(block < extra);
        if (item < count) {
            // The first 3*extra tasks own the saved states, in prefix order.
            return (kPrefixTasks - 1) * block + min(block, extra) + item;
        }
        // Every remaining wave assigns one full task to each CTA.
        return (item - int(block < extra)) * kWindowSlots + extra + block;
    }
};

__host__ __device__ constexpr WindowSchedule window_schedule(int batch, int heads) {
    int const tasks = batch * kVerifyQueries * (heads / kHeadsPerCTA);
    return {tasks / kWindowSlots, tasks % kWindowSlots};
}

template <int WindowLeft, bool Paged, bool VarlenQ = !Paged, bool DirectPaged = false,
          bool SplitKV = false, WindowStage Stage = WindowStage::Whole>
__global__ __launch_bounds__(kThreads, 2) void d512_swa_fwd(D512SwaParams p) {
    constexpr bool prefix = Stage == WindowStage::Prefix;
    constexpr bool finish = Stage == WindowStage::Finish;
    static_assert(Stage == WindowStage::Whole || (DirectPaged && !VarlenQ && !SplitKV));
    static_assert(!DirectPaged || Paged);
    static_assert(!SplitKV || Paged);
#if defined(__HGGC_ARCH__) && __HGGC_ARCH__ >= 150
    int const tid = threadIdx.x;
    int const lane = tid % 32;
    int const warp = __ppu_read_firstlane(tid / 32);
    int const d_half = warp / 4;
    int const q_head0 = (warp % 4) * 16 + lane / 4;
    bool const paired = p.num_heads == 2 * kHeadsPerCTA;
    int const block = blockIdx.x;
    WindowSchedule const schedule = finish ? window_schedule(p.batch, p.num_heads) : WindowSchedule{};
    int const count = finish ? schedule.waves + int(block < schedule.extra) : 1;
    #pragma unroll 1
    for (int item = 0; item < count; ++item) {
        if constexpr (finish) {
            if (item != 0) { __syncthreads(); }
        }
        // Both stages use the same task id for the query, head slice and FP32 state.
        int const task = finish ? schedule.task(block, item) : block;
        int const head_offset = paired ? (task % 2) * kHeadsPerCTA : 0;
        int const token = paired ? task / 2 : task;
        int const query_idx = (prefix || finish) ? token % kVerifyQueries : token;
        int batch = blockIdx.y;
        bool resume = false;
        if constexpr (VarlenQ) {
            batch = find_query_batch(p.cu_q, p.batch, query_idx);
        } else if constexpr (prefix || finish) {
            batch = token / kVerifyQueries;
            // Recheck device lengths on every graph replay, including short histories.
            bool const full = p.lengths[batch] >= WindowLeft + kVerifyQueries;
            if constexpr (prefix) {
                if (!full) { return; }
            } else {
                resume = full && task < kPrefixTasks * schedule.extra;
            }
        }
        int const query = VarlenQ ? query_idx - p.cu_q[batch] : query_idx;
        int const q_start = VarlenQ ? p.cu_q[batch] : 0;
        int const q_capacity = VarlenQ ? p.cu_q[batch + 1] - q_start : p.q_length;
        int const q_count = p.used_q ? p.used_q[batch] : q_capacity;
        if (!SplitKV && query >= q_count) { continue; }
        int const staged_start = VarlenQ ? d512_staged_start(q_start, batch) : batch * (p.q_length + WindowLeft);
        int const k_start = DirectPaged ? max(0, p.lengths[batch] - (q_count + WindowLeft))
                                        : (Paged ? staged_start : p.cu_k[batch]);
        int const k_count = Paged ? min(p.lengths[batch], q_count + WindowLeft)
            : (p.lengths ? p.lengths[batch] : p.cu_k[batch + 1] - k_start);
        int right = query + k_count - q_count;
        int left = max(right - WindowLeft, 0);
        if constexpr (SplitKV) {
            // Partition only this query's visible keys. Each CTA starts at a
            // 32-key boundary so that at most the last nonempty split needs masking.
            int const tiles = max(0, (right - left + kTileN) / kTileN);
            int const begin = tiles * int(blockIdx.z) / p.num_splits;
            int const end = tiles * (int(blockIdx.z) + 1) / p.num_splits;
            right = min(right, left + end * kTileN - 1);
            left += begin * kTileN;
        }
        int const output_token = VarlenQ ? q_start + query : batch * p.q_length + query;
        auto* out = reinterpret_cast<uint4*>(p.o + (int64_t(output_token) * p.num_heads + head_offset) * kDim);
        float* partial_out = nullptr;
        auto* lse = p.lse + (VarlenQ ? query_idx : int64_t(batch) * p.num_heads * p.q_length + query);
        int64_t const lse_stride = SplitKV ? p.partial_lse_head_stride : (VarlenQ ? p.total_q : p.q_length);
        if constexpr (SplitKV) {
            partial_out = p.partial_o + int64_t(blockIdx.z) * p.partial_o_split_stride
                + int64_t(batch) * p.partial_o_batch_stride + int64_t(query_idx) * p.partial_o_row_stride
                + int64_t(head_offset) * p.partial_o_head_stride;
            lse = p.partial_lse + int64_t(blockIdx.z) * p.partial_lse_split_stride
                + int64_t(batch) * p.partial_lse_batch_stride + query_idx;
        }
        lse += int64_t(head_offset) * lse_stride;
        if (right < left || (SplitKV && query >= q_count)) {
            if constexpr (SplitKV) {
                for (int i = tid; i < kQElements / 4; i += kThreads) {
                    int const head = i / (kDim / 4);
                    auto* dst = reinterpret_cast<float4*>(partial_out + int64_t(head) * p.partial_o_head_stride);
                    dst[i % (kDim / 4)] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            } else {
                #pragma unroll
                for (int i = tid; i < kQElements / 8; i += kThreads) { out[i] = make_uint4(0, 0, 0, 0); }
            }
            if (tid < kHeadsPerCTA) { lse[int64_t(tid) * lse_stride] = -INFINITY; }
            continue;
        }

        extern __shared__ __align__(128) uint16_t shared[];
        auto* qv_smem = shared;
        auto* k_smem = shared + kQvElements;
        auto* score_smem = reinterpret_cast<float4*>(shared + kVElements);
        auto const* q_src = p.q + int64_t(batch) * p.q_batch_stride + int64_t(query_idx) * p.q_token_stride
            + int64_t(head_offset) * p.q_head_stride;
        auto mapped_for_tile = [&](int tile) {
            if constexpr (DirectPaged) {
                int const row = left + tile * kTileN;
                return translate_paged_tile(p.page_table + int64_t(batch) * p.page_table_stride,
                    p.page_size, k_start + row, min(kTileN, right + 1 - row));
            } else {
                return PagedTile{};
            }
        };
        auto copy_kv = [&](uint16_t* dst, uint16_t const* src, int64_t token_stride,
                           int tile, int64_t page_stride, PagedTile const& mapped) {
            int const row = left + tile * kTileN;
            int const valid_end = right + 1;
            if constexpr (DirectPaged) {
                load_paged_tile(dst, src, token_stride, page_stride, p.page_size, warp, mapped);
            } else {
                src += int64_t(k_start + row) * token_stride;
                load_tile<kTileN>(dst, src, min(kTileN, valid_end - row), token_stride, warp);
            }
        };

        int const first_tile = resume ? kWindowCut : 0;
        int const last_tile = prefix ? kWindowCut - 1 : (right - left) / kTileN;
        load_tile<kHeadsPerCTA>(qv_smem, q_src, kHeadsPerCTA, p.q_head_stride, warp);
        auto const first = mapped_for_tile(first_tile);
        copy_kv(k_smem, p.k, p.k_token_stride, first_tile, p.k_page_stride, first);
        flash::cp_async_wait<0>();
        __syncthreads();

        int const qv_base = __ppu_read_firstlane(reinterpret_cast<uintptr_t>(qv_smem) / 16);
        int const k_base = __ppu_read_firstlane(reinterpret_cast<uintptr_t>(k_smem) / 16) + d_half * 1024;
        int const v_base = qv_base + d_half * 1024;
        int const q_base = qv_base + d_half * 2048 + (warp % 4) * 128;
        uint32_t q_reg[kAtoms][4];
        #pragma unroll
        for (int d = 0; d < kAtoms; ++d) {
            read_matrix<false, true>(q_reg[d], q_base + d / 4 * 512 + d % 4 * 2);
        }
        __syncthreads();
        copy_kv(qv_smem, p.v, p.v_token_stride, first_tile, p.v_page_stride, first);
        flash::cp_async_wait<0>();
        __syncthreads();

        float output[kAtoms][8];
        auto out_acc = make_tensor(make_rmem_ptr(&output[0][0]),
            make_layout(Shape<Shape<_2, _2, _2>, _1, _16>{}));
        clear(out_acc);
        flash::Softmax<2> softmax(p.scale * float(M_LOG2E));
        fill(softmax.row_max, -INFINITY);
        clear(softmax.row_sum);
        if (resume) {
            float const* state = p.partial_o + task * kWindowState;
            #pragma unroll
            for (int j = 0; j < kAtoms * 8; ++j) output[j / 8][j % 8] = state[j * kThreads + tid];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                softmax.row_max(j) = state[(kAtoms * 8 + j) * kThreads + tid];
                softmax.row_sum(j) = state[(kAtoms * 8 + 2 + j) * kThreads + tid];
            }
        }

        #pragma unroll 1
        for (int tile = first_tile; tile <= last_tile; ++tile) {
            float scores[2][8];
            auto score = make_tensor(make_rmem_ptr(&scores[0][0]),
                make_layout(Shape<Shape<_2, _2, _2>, _1, _2>{}));
            clear(score);
            int const bank = (tile - first_tile) & 1;
            int const inactive = bank ^ 1;
            int const v_addr = v_base + bank * (kKvElements / 8);

            uint32_t kb[kAtoms][2][4];
            auto load_k = [&](int d) {
                read_matrix<false, false>(kb[d][0], k_base + operand_offset(d, 0));
                read_matrix<false, false>(kb[d][1], k_base + operand_offset(d, 1));
            };
            #pragma hggc mmatiestrictly
            {
                load_k(0);
                #pragma unroll
                for (int d = 0; d < kAtoms; ++d) {
                    if (d + 1 < kAtoms) { load_k(d + 1); }
                    mma(scores[0], q_reg[d], kb[d][0]);
                    mma(scores[1], q_reg[d], kb[d][1]);
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int const key = i / 2;
                int const v = (i % 2) * 4;
                score_smem[i * kThreads + tid] = make_float4(
                    scores[key][v], scores[key][v + 1], scores[key][v + 2], scores[key][v + 3]);
            }
            // The K readers and score producers have finished. The previous
            // V slot is free and the current V slot was filled one tile ahead.
            __syncthreads();
            if (tile < last_tile) {
                auto const next = mapped_for_tile(tile + 1);
                copy_kv(k_smem, p.k, p.k_token_stride, tile + 1, p.k_page_stride, next);
                copy_kv(qv_smem + inactive * kKvElements, p.v, p.v_token_stride, tile + 1, p.v_page_stride, next);
            }

            int const peer = tid ^ kHalfWarpGroup;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 const x = score_smem[i * kThreads + peer];
                int const key = i / 2;
                int const v = (i % 2) * 4;
                scores[key][v] += x.x;
                scores[key][v + 1] += x.y;
                scores[key][v + 2] += x.z;
                scores[key][v + 3] += x.w;
            }
            bool const needs_mask = tile == last_tile && left + (tile + 1) * kTileN > right + 1;
            if (needs_mask) {
                int const key_base = left + tile * kTileN + (lane % 4) * 2;
                #pragma unroll
                for (int key = 0; key < 2; ++key) {
                    #pragma unroll
                    for (int v = 0; v < 8; ++v) {
                        int const idx = key_base + key * 16 + (v % 2) + (v / 4) * 8;
                        if (idx > right) { scores[key][v] = -INFINITY; }
                    }
                }
            }
            auto previous_max = make_fragment_like(softmax.row_max);
            cute::copy(softmax.row_max, previous_max);
            auto score_rows = make_tensor(score.data(), flash::convert_layout_acc_rowcol(score.layout()));
            flash::template reduce_max<false>(score_rows, softmax.row_max);

            // The first tile has no prior softmax contributions to rescale.
            if (tile != 0 && (softmax.row_max(0) > previous_max(0) || softmax.row_max(1) > previous_max(1))) {
                flash::Softmax<2>::TensorT scales;
                #pragma unroll
                for (int row = 0; row < 2; ++row) {
                    float const current_max = softmax.row_max(row) == -INFINITY ? 0.0f : softmax.row_max(row);
                    scales(row) = exp2f((previous_max(row) - current_max) * softmax.softmax_scale_log2);
                    softmax.row_sum(row) *= scales(row);
                }
                softmax.rescale_o(out_acc, scales);
            }
            softmax.template online_softmax<false, true>(score);
            uint32_t p_reg[2][4];
            auto p_bf16 = make_tensor(make_rmem_ptr(reinterpret_cast<BF16*>(&p_reg[0][0])),
                                      make_layout(Shape<Shape<_2, _2, _2>, _1, _2>{}));
            flash::convert_type_out(score, p_bf16);

            uint32_t vb[2][kAtoms][4];
            auto load_v = [&](int step) {
                int const col = step / 8 * 4 + step % 4;
                int const key = step % 8 / 4;
                read_matrix<true, false>(vb[key][col], v_addr + operand_offset(col, key));
            };
            #pragma hggc mmatiestrictly
            {
                #pragma unroll
                for (int step = 0; step < 4; ++step) { load_v(step); }
                #pragma unroll
                for (int step = 0; step < 2 * kAtoms; ++step) {
                    if (step + 4 < 2 * kAtoms) { load_v(step + 4); }
                    int const col = step / 8 * 4 + step % 4;
                    int const key = step % 8 / 4;
                    mma(output[col], p_reg[key], vb[key][col]);
                }
            }
            flash::cp_async_wait<0>();
            __syncthreads();
        }

        if constexpr (prefix) {
            float* state = p.partial_o + task * kWindowState;
            // Preserve FP32 state before the lane reduction, the sink and the BF16 store.
            #pragma unroll
            for (int j = 0; j < kAtoms * 8; ++j) state[j * kThreads + tid] = output[j / 8][j % 8];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                state[(kAtoms * 8 + j) * kThreads + tid] = softmax.row_max(j);
                state[(kAtoms * 8 + 2 + j) * kThreads + tid] = softmax.row_sum(j);
            }
            return;
        }

        auto final_scale = [&] {
            if constexpr (SplitKV) { return softmax.finalize(); }
            if (!p.sink) { return softmax.finalize(); }
            // Include the sink in the maximum. The sink contributes to the
            // denominator only, so the numerator needs the same key rescaling.
            flash::SumOp<float> sum_op;
            flash::quad_allreduce_(softmax.row_sum, softmax.row_sum, sum_op);
            flash::Softmax<2>::TensorT scales;
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                float const key_max = softmax.row_max(row) * (softmax.softmax_scale_log2 * float(M_LN2));
                float const sink = p.sink[head_offset + q_head0 + row * 8];
                float const maximum = fmaxf(key_max, sink);
                float const key_scale = expf(key_max - maximum);
                float const sum = softmax.row_sum(row) * key_scale + expf(sink - maximum);
                scales(row) = key_scale / sum;
                softmax.row_sum(row) = maximum + __logf(sum);
            }
            return scales;
        }();
        softmax.rescale_o(out_acc, final_scale);
        if (d_half == 0 && (lane % 4) == 0) {
            lse[int64_t(q_head0) * lse_stride] = softmax.row_sum(0);
            lse[int64_t(q_head0 + 8) * lse_stride] = softmax.row_sum(1);
        }
        if constexpr (SplitKV) {
            // Store adjacent FP32 pairs directly from each lane's MMA fragment.
            #pragma unroll
            for (int col = 0; col < kAtoms; ++col) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int const head = q_head0 + (v % 2) * 8;
                    int const d = d_half * 256 + col * 16 + (lane % 4) * 2 + (v / 2) * 8;
                    *reinterpret_cast<float2*>(partial_out + int64_t(head) * p.partial_o_head_stride + d)
                        = make_float2(output[col][v * 2], output[col][v * 2 + 1]);
                }
            }
        } else {
            uint32_t converted[kAtoms][4];
            auto out_bf16 = make_tensor(make_rmem_ptr(reinterpret_cast<BF16*>(&converted[0][0])), out_acc.layout());
            flash::convert_type_out(out_acc, out_bf16);
            // The former Q/V and K tiles are dead, so use the same buffer for coalesced output.
            #pragma unroll
            for (int col = 0; col < kAtoms; ++col) {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    int const row = q_head0 + (v % 2) * 8;
                    int const feature = d_half * 256 + col * 16 + (lane % 4) * 2 + (v / 2) * 8;
                    reinterpret_cast<uint32_t*>(shared)[(row * kDim + feature) / 2] = converted[col][v];
                }
            }
            __syncthreads();
            #pragma unroll
            for (int i = tid; i < kQElements / 8; i += kThreads) {
                out[i] = reinterpret_cast<uint4 const*>(shared)[i];
            }
        }
    }
#else
    // Keep the same entry points in each device image of a mixed wheel.
    CUTE_INVALID_CONTROL_PATH("D512 SWA requires PPU0015");
#endif
}

template <int WindowLeft>
void launch_balanced_window(D512SwaParams p, float* state, hggcStream_t stream) {
    auto const schedule = window_schedule(p.batch, p.num_heads);
    // This path uses one KV partition, so its FP32 scratch is otherwise unused.
    p.partial_o = state;
    auto first = d512_swa_fwd<WindowLeft, true, false, true, false, WindowStage::Prefix>;
    auto last = d512_swa_fwd<WindowLeft, true, false, true, false, WindowStage::Finish>;
    CHECK_CUDA(hggcFuncSetAttribute(reinterpret_cast<void const*>(first),
                                  hggcFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    CHECK_CUDA(hggcFuncSetAttribute(reinterpret_cast<void const*>(last),
                                  hggcFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    first<<<kPrefixTasks * schedule.extra, kThreads, kSmemBytes, stream>>>(p);
    CHECK_CUDA(hggcGetLastError());
    last<<<kWindowSlots, kThreads, kSmemBytes, stream>>>(p);
}

// Each batch stages only the union of its exact sliding windows. Inactive
// rows are outside the staged length and the AIU pads the final tile.
template <int WindowLeft, bool VarlenQ, typename Element>
__global__ void gather_active_suffix(D512SwaParams p, uint16_t* k_dst, uint16_t* v_dst) {
    constexpr int Rows = kD512GatherRows;
    constexpr int ElementsPerCopy = sizeof(Element) / sizeof(uint16_t);
    constexpr int CopiesPerRow = kDim / ElementsPerCopy;
    int b = blockIdx.y;
    int row_base = blockIdx.x * Rows;
    if constexpr (VarlenQ) {
        int lo = 0, hi = p.batch;
        while (lo + 1 < hi) {
            int const mid = (lo + hi) / 2;
            if (d512_staged_start(p.cu_q[mid], mid) <= row_base) { lo = mid; }
            else { hi = mid; }
        }
        b = lo;
        row_base -= d512_staged_start(p.cu_q[b], b);
    }
    int const q_start = VarlenQ ? p.cu_q[b] : 0;
    int const q_capacity = VarlenQ ? p.cu_q[b + 1] - q_start : p.q_length;
    int const q_count = p.used_q ? p.used_q[b] : q_capacity;
    if (q_count == 0) { return; }
    int const capacity = q_count + WindowLeft;
    int const dst_start = VarlenQ ? d512_staged_start(q_start, b) : b * (p.q_length + WindowLeft);
    int const length = p.lengths[b];
    int const start = max(0, length - capacity);
    int const active = length - start;
    if (row_base >= active) { return; }
    int const shift = p.page_size == 64 ? 6 : 7;
    auto const* table = p.page_table + int64_t(b) * p.page_table_stride;
    for (int i = threadIdx.x; i < Rows * CopiesPerRow; i += blockDim.x) {
        int const row = row_base + i / CopiesPerRow;
        if (row < active) {
            int const token = start + row;
            int const page = table[token >> shift];
            int const in_page = token & (p.page_size - 1);
            int const col = (i % CopiesPerRow) * ElementsPerCopy;
            auto const* k = p.k + int64_t(page) * p.k_page_stride + int64_t(in_page) * p.k_token_stride + col;
            auto const* v = p.v + int64_t(page) * p.v_page_stride + int64_t(in_page) * p.v_token_stride + col;
            int64_t const dst = (int64_t(dst_start) + row) * kDim + col;
            *reinterpret_cast<Element*>(k_dst + dst) = *reinterpret_cast<Element const*>(k);
            *reinterpret_cast<Element*>(v_dst + dst) = *reinterpret_cast<Element const*>(v);
        }
    }
}

template <int NumSplits>
__global__ __launch_bounds__(kThreads) void d512_swa_merge(D512SwaParams p) {
    int const flat_query = p.cu_q ? blockIdx.x : blockIdx.z * p.q_length + blockIdx.x;
    int const batch = blockIdx.z;
    int const partial_query = blockIdx.x;
    // Packed partials are indexed by the flat query and have zero batch
    // stride. Only a used-length mask needs the request index in this case.
    if (p.used_q) {
        int request = batch;
        int query = blockIdx.x;
        if (p.cu_q) {
            request = find_query_batch(p.cu_q, p.batch, flat_query);
            query -= p.cu_q[request];
        }
        if (query >= p.used_q[request]) { return; }
    }
    int const lane = threadIdx.x % 32;
    int const head = blockIdx.y * (kThreads / 32) + threadIdx.x / 32;
    int64_t const lse_base = int64_t(batch) * p.partial_lse_batch_stride
        + int64_t(head) * p.partial_lse_head_stride + partial_query;
    // Partial O is normalized within each split. Merge using FP32 LSE,
    // adding the sink exactly once and retaining the empty-window convention.
    float weights[NumSplits];
    float combined_lse = -INFINITY;
    float maximum = -INFINITY;
    #pragma unroll
    for (int split = 0; split < NumSplits; ++split) {
        weights[split] = p.partial_lse[lse_base + int64_t(split) * p.partial_lse_split_stride];
        maximum = fmaxf(maximum, weights[split]);
    }
    if (maximum != -INFINITY) {
        if (p.sink) { maximum = fmaxf(maximum, p.sink[head]); }
        float denominator = p.sink ? expf(p.sink[head] - maximum) : 0.0f;
        #pragma unroll
        for (int split = 0; split < NumSplits; ++split) {
            weights[split] = expf(weights[split] - maximum);
            denominator += weights[split];
        }
        float const inverse = 1.0f / denominator;
        #pragma unroll
        for (int split = 0; split < NumSplits; ++split) { weights[split] *= inverse; }
        combined_lse = maximum + logf(denominator);
    } else {
        #pragma unroll
        for (int split = 0; split < NumSplits; ++split) { weights[split] = 0.0f; }
    }
    if (lane == 0) {
        int64_t const destination = p.cu_q
            ? int64_t(head) * p.total_q + flat_query
            : (int64_t(batch) * p.num_heads + head) * p.q_length + partial_query;
        p.lse[destination] = combined_lse;
    }
    int64_t const input = int64_t(batch) * p.partial_o_batch_stride
        + int64_t(partial_query) * p.partial_o_row_stride + int64_t(head) * p.partial_o_head_stride;
    auto* destination = reinterpret_cast<BF16*>(p.o)
        + (int64_t(flat_query) * p.num_heads + head) * kDim;
    #pragma unroll
    for (int col = lane * 4; col < kDim; col += 32 * 4) {
        float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int split = 0; split < NumSplits; ++split) {
            float4 const part = *reinterpret_cast<float4 const*>(
                p.partial_o + input + int64_t(split) * p.partial_o_split_stride + col);
            value.x += weights[split] * part.x;
            value.y += weights[split] * part.y;
            value.z += weights[split] * part.z;
            value.w += weights[split] * part.w;
        }
        uint2 packed;
        auto* converted = reinterpret_cast<BF16*>(&packed);
        converted[0] = BF16(value.x);
        converted[1] = BF16(value.y);
        converted[2] = BF16(value.z);
        converted[3] = BF16(value.w);
        *reinterpret_cast<uint2*>(destination + col) = packed;
    }
}

template <int NumSplits>
void launch_d512_merge(D512SwaParams const& inputs, hggcStream_t stream) {
    int const head_blocks = inputs.num_heads / (kThreads / 32);
    dim3 const grid = inputs.cu_q ? dim3(inputs.total_q, head_blocks)
                                  : dim3(inputs.q_length, head_blocks, inputs.batch);
    d512_swa_merge<NumSplits><<<grid, kThreads, 0, stream>>>(inputs);
}

inline dim3 d512_fwd_grid(D512SwaParams const& inputs) {
    int const queries = inputs.cu_q ? inputs.total_q : inputs.q_length;
    return dim3(queries * (inputs.num_heads / kHeadsPerCTA), inputs.cu_q ? 1 : inputs.batch, inputs.num_splits);
}

template <int WindowLeft, bool DirectPaged, bool SplitKV = false>
void launch_d512_paged(D512SwaParams const& inputs, hggcStream_t stream) {
    auto kernel = inputs.cu_q ? d512_swa_fwd<WindowLeft, true, true, DirectPaged, SplitKV>
                              : d512_swa_fwd<WindowLeft, true, false, DirectPaged, SplitKV>;
    CHECK_CUDA(hggcFuncSetAttribute(reinterpret_cast<void const*>(kernel),
                                    hggcFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    kernel<<<d512_fwd_grid(inputs), kThreads, kSmemBytes, stream>>>(inputs);
}

template <int WindowLeft, typename Element>
void stage_d512_suffix(D512SwaParams& inputs, uint16_t* k, uint16_t* v, int64_t rows, hggcStream_t stream) {
    if (inputs.cu_q) {
        gather_active_suffix<WindowLeft, true, Element><<<rows / kD512GatherRows, kThreads, 0, stream>>>(inputs, k, v);
    } else {
        dim3 grid((inputs.q_length + WindowLeft + kD512GatherRows - 1) / kD512GatherRows, inputs.batch);
        gather_active_suffix<WindowLeft, false, Element><<<grid, kThreads, 0, stream>>>(inputs, k, v);
    }
    inputs.k = k;
    inputs.v = v;
    inputs.k_token_stride = kDim;
    inputs.v_token_stride = kDim;
}

template <int WindowLeft>
void launch_d512_packed(D512SwaParams const& inputs, hggcStream_t stream) {
    CHECK_CUDA(hggcFuncSetAttribute(reinterpret_cast<void const*>(d512_swa_fwd<WindowLeft, false>), hggcFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes));
    d512_swa_fwd<WindowLeft, false><<<d512_fwd_grid(inputs), kThreads, kSmemBytes, stream>>>(inputs);
}

template <int WindowLeft>
void launch_d512(D512SwaParams inputs, flash::D512KVPlan plan, void* workspace, hggcStream_t stream) {
    using Layout = flash::D512KVPlan::Layout;
    if (plan.layout == Layout::Packed) {
        launch_d512_packed<WindowLeft>(inputs, stream);
        return;
    }

    if (plan.state_floats > 0) {
        launch_balanced_window<WindowLeft>(inputs, static_cast<float*>(workspace), stream);
        return;
    }
    bool const split = inputs.num_splits > 1;
    if (plan.layout == Layout::DirectPaged) {
        if (split) { launch_d512_paged<WindowLeft, true, true>(inputs, stream); }
        else { launch_d512_paged<WindowLeft, true>(inputs, stream); }
    } else {
        auto* k = static_cast<uint16_t*>(workspace);
        auto* v = k + plan.workspace_tokens * kDim;
        if (plan.layout == Layout::UnalignedPaged) {
            stage_d512_suffix<WindowLeft, uint16_t>(inputs, k, v, plan.workspace_tokens, stream);
        } else {
            stage_d512_suffix<WindowLeft, uint4>(inputs, k, v, plan.workspace_tokens, stream);
        }
        if (split) { launch_d512_paged<WindowLeft, false, true>(inputs, stream); }
        else { launch_d512_paged<WindowLeft, false>(inputs, stream); }
    }
    switch (inputs.num_splits) {
        case 2: launch_d512_merge<2>(inputs, stream); break;
        case 4: launch_d512_merge<4>(inputs, stream); break;
        case 8: launch_d512_merge<8>(inputs, stream); break;
    }
}

}  // namespace flash_d512_detail

int64_t d512_swa_state_floats(Flash_fwd_params const& p) {
    using namespace flash_d512_detail;
    // Only direct, aligned pages reach this planner. Bound the task count
    // before computing the grid with 32-bit device indices.
    if (p.num_sm != kWindowSlots / 2 || p.num_splits != 1 || p.page_size != 64 ||
        !p.s_aux_ptr || p.cu_seqlens_q || p.seqused_q || p.seqlen_q != kVerifyQueries ||
        p.b <= 0 || p.b > 5 * kWindowSlots / kVerifyQueries) {
        return 0;
    }
    auto const schedule = window_schedule(p.b, p.h);
    int const prefix_tasks = kPrefixTasks * schedule.extra;
    if (prefix_tasks == 0 || prefix_tasks > kWindowSlots) { return 0; }
    if (p.h == kHeadsPerCTA) {
        if (p.window_size_left != 511 || schedule.waves != 2) { return 0; }
    } else {
        if (p.h != 2 * kHeadsPerCTA || schedule.waves < 2 || schedule.waves > 4) { return 0; }
        // With exactly 512 keys, a tail below eight tasks costs less than
        // saving and restoring state. A 513th key adds a masked iteration.
        if (p.window_size_left == 511 && schedule.extra < 8) { return 0; }
    }
    return prefix_tasks * kWindowState;
}

void run_flash_fwd_d512_swa(Flash_fwd_params const& params, flash::D512KVPlan plan,
                            void* workspace, hggcStream_t stream) {
    flash_d512_detail::D512SwaParams inputs{};
    inputs.q = static_cast<uint16_t const*>(params.q_ptr);
    inputs.k = static_cast<uint16_t const*>(params.k_ptr);
    inputs.v = static_cast<uint16_t const*>(params.v_ptr);
    inputs.o = static_cast<uint16_t*>(params.o_ptr);
    inputs.lse = static_cast<float*>(params.softmax_lse_ptr);
    inputs.sink = static_cast<float const*>(params.s_aux_ptr);
    inputs.page_table = params.page_table;
    inputs.lengths = params.seqused_k;
    inputs.cu_q = params.cu_seqlens_q;
    inputs.cu_k = params.cu_seqlens_k;
    inputs.used_q = params.seqused_q;
    inputs.q_token_stride = params.q_row_stride;
    inputs.q_head_stride = params.q_head_stride;
    inputs.q_batch_stride = params.q_batch_stride;
    inputs.k_token_stride = params.k_row_stride;
    inputs.v_token_stride = params.v_row_stride;
    inputs.k_page_stride = params.k_batch_stride;
    inputs.v_page_stride = params.v_batch_stride;
    inputs.page_table_stride = params.page_table_batch_stride;
    inputs.q_length = params.seqlen_q;
    inputs.total_q = params.total_q;
    inputs.num_heads = params.h;
    inputs.batch = params.b;
    inputs.page_size = params.page_table ? params.page_size : 0;
    inputs.scale = params.scale_softmax;
    inputs.num_splits = params.num_splits;
    inputs.partial_o = static_cast<float*>(params.oaccum_ptr);
    inputs.partial_lse = static_cast<float*>(params.softmax_lseaccum_ptr);
    inputs.partial_o_split_stride = params.oaccum_split_stride;
    inputs.partial_o_batch_stride = params.oaccum_batch_stride;
    inputs.partial_o_row_stride = params.oaccum_row_stride;
    inputs.partial_o_head_stride = params.oaccum_head_stride;
    inputs.partial_lse_split_stride = params.lseaccum_split_stride;
    inputs.partial_lse_batch_stride = params.lseaccum_batch_stride;
    inputs.partial_lse_head_stride = params.lseaccum_head_stride;
    if (params.window_size_left == 511) {
        flash_d512_detail::launch_d512<511>(inputs, plan, workspace, stream);
    } else {
        flash_d512_detail::launch_d512<512>(inputs, plan, workspace, stream);
    }
}
#endif
