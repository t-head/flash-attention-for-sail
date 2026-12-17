#include "mimo_d512_decode_bench.cu"

extern "C" int mimo_d512_packed(
        void* q, void* k, void* v, void* out, float* lse, float* sink,
        int* cu_q, int* cu_k, int batch, int max_queries, int total_queries,
        int total_keys, int window_left, void* stream) {
    Flash_fwd_params params{};
    params.q_ptr = q;
    params.k_ptr = k;
    params.v_ptr = v;
    params.o_ptr = out;
    params.softmax_lse_ptr = lse;
    params.s_aux_ptr = sink;
    params.cu_seqlens_q = cu_q;
    params.cu_seqlens_k = cu_k;
    params.b = batch;
    params.seqlen_q = max_queries;
    params.total_q = total_queries;
    params.total_k = total_keys;
    params.h = 64;
    params.h_k = 1;
    params.d = params.dv = 512;
    params.window_size_left = window_left;
    params.scale_softmax = 1.0f / sqrtf(512.0f);
    params.q_head_stride = 512;
    params.q_row_stride = 64 * 512;
    params.k_row_stride = params.v_row_stride = 512;
    params.num_splits = 1;
    run_flash_fwd_d512_swa(params, nullptr, reinterpret_cast<hggcStream_t>(stream));
    return static_cast<int>(hggcGetLastError());
}

extern "C" int mimo_d512_occupancy(int* packed, int* direct, int* staged) {
    using namespace flash_d512_detail;
    auto a = d512_swa_fwd<512, false>;
    auto b = d512_swa_fwd<512, true, false, true>;
    auto c = d512_swa_fwd<512, true, false, false>;
    for (auto kernel : {reinterpret_cast<void const*>(a), reinterpret_cast<void const*>(b),
                        reinterpret_cast<void const*>(c)}) {
        hggcError_t const status = hggcFuncSetAttribute(kernel,
            hggcFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
        if (status != hggcSuccess) { return static_cast<int>(status); }
    }
    hggcError_t status = hggcOccupancyMaxActiveBlocksPerMultiprocessor(packed, reinterpret_cast<void const*>(a), kThreads, kSmemBytes);
    if (status != hggcSuccess) { return static_cast<int>(status); }
    status = hggcOccupancyMaxActiveBlocksPerMultiprocessor(direct, reinterpret_cast<void const*>(b), kThreads, kSmemBytes);
    if (status != hggcSuccess) { return static_cast<int>(status); }
    return static_cast<int>(hggcOccupancyMaxActiveBlocksPerMultiprocessor(staged, reinterpret_cast<void const*>(c), kThreads, kSmemBytes));
}
