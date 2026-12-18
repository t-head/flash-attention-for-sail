#pragma once

#include "flash.h"

#ifdef FLASHATTENTION_PPU_D512_SWA
constexpr int kD512DirectPagedMaxQueries = 4;
constexpr bool d512_valid_split_count(int count) {
    return count == 2 || count == 4 || count == 8;
}
// AIU and vector copies require 16-byte alignment at every BF16 token.
inline bool d512_paged_kv_aligned(Flash_fwd_params const& p) {
    auto aligned = [](void const* base, int64_t page_stride, int64_t token_stride) {
        return reinterpret_cast<uintptr_t>(base) % 16 == 0
            && page_stride % 8 == 0 && token_stride % 8 == 0;
    };
    return aligned(p.k_ptr, p.k_batch_stride, p.k_row_stride)
        && aligned(p.v_ptr, p.v_batch_stride, p.v_row_stride);
}
// Reserve up to a 512-token prefix plus enough padding to align every request
// start to the 16-row gather grid, including empty requests.
constexpr int kD512GatherRows = 16;
constexpr int kD512GatherSuffix = 528;
constexpr int64_t d512_swa_workspace_tokens(int64_t total_q, int batch) {
    return (total_q + kD512GatherRows - 1) / kD512GatherRows * kD512GatherRows
        + int64_t(batch) * kD512GatherSuffix;
}

int64_t d512_swa_state_floats(Flash_fwd_params const& p);

namespace flash {

struct D512KVPlan {
    enum class Layout { Packed, DirectPaged, StagedPaged, UnalignedPaged };
    Layout layout;
    int64_t workspace_tokens;
    int64_t state_floats = 0;

    bool staged() const { return workspace_tokens != 0; }
};

inline D512KVPlan plan_d512_kv(Flash_fwd_params const& p, bool paged) {
    using Layout = D512KVPlan::Layout;
    if (!paged) { return {Layout::Packed, 0}; }
    bool const aligned = d512_paged_kv_aligned(p);
    if (aligned && p.seqlen_q <= kD512DirectPagedMaxQueries) {
        return {Layout::DirectPaged, 0, d512_swa_state_floats(p)};
    }
    return {aligned ? Layout::StagedPaged : Layout::UnalignedPaged,
            d512_swa_workspace_tokens(p.total_q, p.b)};
}

}  // namespace flash

void run_flash_fwd_d512_swa(Flash_fwd_params const& params, flash::D512KVPlan plan,
                            void* workspace, hggcStream_t stream);
#endif
