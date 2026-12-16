#include "flash_fwd_d512_swa.cu"

extern "C" int mimo_d512_decode(
        void* q, void* k, void* v, void* out, float* lse, float* sink,
        int* page_table, int* lengths, float* partial_out, float* partial_lse,
        void* kv_workspace, int batch, int queries, int pages_per_sequence,
        int page_size, int window_left, int num_splits, void* stream) {
    Flash_fwd_params params{};
    params.q_ptr = q;
    params.k_ptr = k;
    params.v_ptr = v;
    params.o_ptr = out;
    params.softmax_lse_ptr = lse;
    params.s_aux_ptr = sink;
    params.page_table = page_table;
    params.seqused_k = lengths;
    params.page_table_batch_stride = pages_per_sequence;
    params.page_size = page_size;
    params.b = batch;
    params.seqlen_q = queries;
    params.total_q = batch * queries;
    params.h = 64;
    params.h_k = 1;
    params.d = params.dv = 512;
    params.window_size_left = window_left;
    params.scale_softmax = 1.0f / sqrtf(512.0f);
    params.q_head_stride = 512;
    params.q_row_stride = 64 * 512;
    params.q_batch_stride = int64_t(queries) * params.q_row_stride;
    params.k_row_stride = params.v_row_stride = 512;
    params.k_batch_stride = params.v_batch_stride = int64_t(page_size) * 512;
    params.num_splits = num_splits;
    params.oaccum_ptr = partial_out;
    params.softmax_lseaccum_ptr = partial_lse;
    params.oaccum_row_stride = 512;
    params.oaccum_head_stride = int64_t(queries) * 512;
    params.oaccum_batch_stride = int64_t(64) * queries * 512;
    params.oaccum_split_stride = int64_t(batch) * params.oaccum_batch_stride;
    params.lseaccum_head_stride = queries;
    params.lseaccum_batch_stride = int64_t(64) * queries;
    params.lseaccum_split_stride = int64_t(batch) * 64 * queries;
    run_flash_fwd_d512_swa(params, kv_workspace, reinterpret_cast<hggcStream_t>(stream));
    return static_cast<int>(hggcGetLastError());
}
