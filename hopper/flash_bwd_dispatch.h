#pragma once
#include "flash.h"

namespace flash {

// Fixed SM89 MHA with two mutually exclusive ways to partition work.
// Every buffer size below counts 32-bit words, including the flag area.
struct Hd128BwdWorkspace {
    // ZW-M890P can run two 128 KiB CTAs per CU. Split 76 columns of
    // the initial wave into two jobs. The header holds one flag per pair.
    static constexpr int kWidth = 2 * 39;
    static constexpr int kPieces = kWidth - 2;
    static constexpr int kHeader = 128;
    static constexpr int kWords = 2 * 128 * 128;
    static constexpr int kStorage = kHeader + kWords * kPieces;

    static_assert(kPieces <= kHeader && kWords == 2 * 128 * 128);

    static bool fixed_mha(Flash_bwd_params const& p, int dispatch_arch) {
        return dispatch_arch == 89 && p.arch == 89 && p.b > 0 && p.h > 0 && p.h == p.h_k
            && p.d == 128 && p.dv == 128 && p.d_rounded == 128 && p.dv_rounded == 128
            && !p.is_causal && !p.is_local && p.softcap == 0.f && !p.cu_seqlens_q
            && !p.cu_seqlens_k && !p.seqused_q && !p.seqused_k;
    }

    // A few short queries with many K tiles would otherwise serialize
    // dQ updates. Limit the independent FP32 planes to 32 MiB in total.
    static int plane_words(Flash_bwd_params const& p, int dispatch_arch) {
        if (!p.deterministic || !fixed_mha(p, dispatch_arch)) { return 0; }
        int64_t const heads = int64_t(p.b) * p.h;
        int64_t const m = (int64_t(p.seqlen_q) + 63) / 64;
        int64_t const n = (int64_t(p.seqlen_k) + 127) / 128;
        if (heads > 4 || m < 1 || m > 4 || n < 16 || heads * m > 1024 / n) { return 0; }
        return kHeader + int(heads * m * n) * 64 * 128;
    }

    static bool split_q(Flash_bwd_params const& p, int dispatch_arch) {
        if (p.deterministic || !fixed_mha(p, dispatch_arch) || p.num_sm != kWidth / 2 ||
            p.b != 1 || p.seqlen_q < 3072 || p.seqlen_k <= 128) {
            return false;
        }
        int64_t const tasks = ((int64_t(p.seqlen_k) + 127) / 128) * p.h;
        int64_t const waves = (tasks + kWidth - 1) / kWidth;
        // Cover the cost of resuming partial dK/dV only when at least
        // one sixth of the slots in the unsplit grid would be idle.
        return waves >= 2 && waves <= 5 && tasks * 6 <= 5 * waves * kWidth
            && ((int64_t(p.seqlen_q) + 63) / 64) * p.h >= kWidth;
    }
};
} // namespace flash
