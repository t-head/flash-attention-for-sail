import os
import shutil
import subprocess
import tempfile
import unittest

import torch
import torch.nn.functional as F

import flash_attn_interface as fai


def _sdpa_ref_fp32(q_bf16, k_cache_bf16, v_cache_bf16, pt, seqlens, scale):
    b, _, hq, d = q_bf16.shape
    _, ps, hkv, _ = k_cache_bf16.shape
    g = hq // hkv
    outs = []
    for i in range(b):
        sl = int(seqlens[i].item())
        pages = pt[i, : (sl + ps - 1) // ps]
        k = (
            k_cache_bf16[pages]
            .reshape(-1, hkv, d)[:sl]
            .float()
            .repeat_interleave(g, dim=1)
            .transpose(0, 1)
        )
        v = (
            v_cache_bf16[pages]
            .reshape(-1, hkv, d)[:sl]
            .float()
            .repeat_interleave(g, dim=1)
            .transpose(0, 1)
        )
        q = q_bf16[i, 0].float().unsqueeze(1)
        probs = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * scale, dim=-1)
        outs.append(torch.matmul(probs, v).squeeze(1))
    return torch.stack(outs, dim=0).unsqueeze(1)


class TestPpuDecodeNumSplitsHost(unittest.TestCase):
    def test_cpp_heuristics_and_clzll_ub(self):
        cxx = os.environ.get("CXX", "g++")
        if shutil.which(cxx) is None:
            self.skipTest(f"C++ compiler '{cxx}' not available")
        hopper_dir = os.path.dirname(os.path.abspath(__file__))
        src = r"""
#include <cassert>
#include <iostream>
#include "heuristics.h"
#include "decode_scratch.h"

int main() {
    // Regression for __builtin_clzll(0) UB when num_splits_worktile_balanced == 1:
    // total_mblocks=280, num_SMs=39*8=312 -> eff=0.8974 <= 0.9, so the second loop
    // selects num_splits=1 -> num_splits_worktile_balanced=1.
    int s_ub = num_splits_heuristic(280, 39, 8, 5, 1, 1024, true, 128);
    assert(s_ub == 1);

    // Eligibility guard checks (short/moderate KV <= 2048, total_mblocks >= 4, !paged || page_size >= 64)
    assert(use_ppu_decode_split_heuristic(89, 1, 1024, 4, 256, 256, true, 64, false, false, false));
    assert(use_ppu_decode_split_heuristic(89, 1, 2048, 16, 256, 256, true, 272, false, false, false));
    assert(use_ppu_decode_split_heuristic(89, 1, 1024, 16, 256, 256, false, 0, false, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 4096, 16, 256, 256, true, 64, false, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 1024, 2, 256, 256, true, 64, false, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 1024, 16, 128, 128, true, 16, false, false, false));
    assert(!use_ppu_decode_split_heuristic(80, 1, 1024, 16, 256, 256, true, 64, false, false, false));
    assert(!use_ppu_decode_split_heuristic(90, 1, 1024, 16, 256, 256, true, 64, false, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 2, 1024, 16, 256, 256, true, 64, false, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 1024, 16, 64, 512, true, 64, false, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 1024, 16, 256, 256, true, 64, true, false, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 1024, 16, 256, 256, true, 64, false, true, false));
    assert(!use_ppu_decode_split_heuristic(89, 1, 1024, 16, 256, 256, true, 64, false, false, true));

    // Effective occupancy checks (FP8 hd>=256 halved inside combine-aware path)
    assert(ppu_effective_decode_occ(16, 256, true) == 8);
    assert(ppu_effective_decode_occ(16, 256, false) == 16);
    assert(ppu_effective_decode_occ(8, 128, true) == 8);

    // FP8 decode: bound merge work, skip empty tails, and preserve long scans.
    assert(limit_ppu_fp8_decode_splits(116, 256, 72, 256) < 72);
    assert(limit_ppu_fp8_decode_splits(32, 256, 18, 256) == 18);
    assert(limit_ppu_fp8_decode_splits(29, 32, 24, 256) == 29);
    assert(limit_ppu_fp8_decode_splits(44, 3072, 24, 256) == 44);

    // Edge cases
    assert(num_splits_heuristic_ppu_decode(0, 39, 8, 64, 128) == 1);
    assert(num_splits_heuristic_ppu_decode(16, 0, 8, 64, 128) == 1);
    assert(num_splits_heuristic_ppu_decode(16, 39, 0, 64, 128) == 1);
    assert(num_splits_heuristic_ppu_decode(16, 39, 8, 4, 128) == 1);
    assert(num_splits_heuristic_ppu_decode(16, 39, 8, 64, 1) == 1);

    // occ-driven target CTA checks on 39 CUs
    assert(ppu_decode_target_ctas(39, 16) == 507); // BF16 hd=256 (occ=16)
    assert(ppu_decode_target_ctas(39, 8) == 253);  // FP8 hd=256 (eff_occ=8) / hd=128 (occ=8)
    assert(ppu_decode_target_ctas(39, 5) == 158);  // hd=192 (occ=5)
    assert(ppu_decode_target_ctas(39, 10) == 316); // hd=96 (occ=10)

    // 39-CU FP8 hd=256 (eff_occ=8) wave targeting (~253 target CTAs)
    assert(num_splits_heuristic_ppu_decode(32, 39, 8, 64, 128) == 8);
    assert(num_splits_heuristic_ppu_decode(64, 39, 8, 64, 128) == 4);
    assert(num_splits_heuristic_ppu_decode(128, 39, 8, 64, 128) == 2);
    assert(num_splits_heuristic_ppu_decode(256, 39, 8, 64, 128) == 1);

    // 39-CU BF16 hd=256 (occ=16) wave targeting (~507 target CTAs)
    assert(num_splits_heuristic_ppu_decode(32, 39, 16, 64, 128) == 16);
    assert(num_splits_heuristic_ppu_decode(128, 39, 16, 64, 128) == 4);

    // Empty-partition elimination under hopper/block.h ceiling-based split ranges:
    // 17 blocks with 16 splits -> 2 blocks/split -> 9 nonempty splits (no 7 empty tails).
    assert(num_splits_heuristic_ppu_decode(16, 39, 8, 17, 128) == 9);
    assert(num_splits_heuristic_ppu_decode(16, 39, 8, 16, 128) == 16);
    assert(num_splits_heuristic_ppu_decode(32, 39, 8, 9, 128) == 5);

    // Tiny-batch (B=1) long-KV scales up cleanly to max_splits without arbitrary 16/32 cap
    assert(num_splits_heuristic_ppu_decode(2, 39, 8, 512, 128) == 128);
    assert(num_splits_heuristic_ppu_decode(4, 39, 8, 512, 128) == 64);
    assert(num_splits_heuristic_ppu_decode(1, 80, 8, 512, 128) == 128);

    // Scratch cap prevents multi-GB allocations at large batch sizes (e.g. B=992, H=64, dv=256)
    int bounded = flash::bound_decode_scratch_splits(128, 992, 64, 256);
    assert(bounded >= 1 && bounded <= 16);

    std::cout << "HOST_HEURISTICS_OK\n";
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as td:
            cpp_path = os.path.join(td, "test_h.cpp")
            bin_path = os.path.join(td, "test_h")
            with open(cpp_path, "w") as f:
                f.write(src)
            base_cmd = [
                cxx,
                "-std=c++17",
                "-DUSE_PPU",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{hopper_dir}",
                cpp_path,
                "-o",
                bin_path,
            ]
            # Enable UBSan when supported so __builtin_clzll(0) aborts immediately.
            ubsan_cmd = base_cmd + ["-fsanitize=undefined", "-fno-sanitize-recover=all"]
            res = subprocess.run(ubsan_cmd, capture_output=True, text=True)
            if res.returncode != 0:
                subprocess.run(base_cmd, check=True)
            out = subprocess.check_output([bin_path], text=True)
            self.assertIn("HOST_HEURISTICS_OK", out)


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA/PPU device")
class TestPpuDecodeNumSplitsDevice(unittest.TestCase):
    def test_fp32_accuracy_and_cuda_graph(self):
        cases = [
            (torch.float8_e4m3fn, 16, 2, 256, 1, [1024]),
            (torch.float8_e4m3fn, 16, 2, 256, 1, [16384]),
            (torch.float8_e4m3fn, 16, 2, 256, 16, [1024] * 16),
            (torch.float8_e4m3fn, 16, 2, 256, 64, [1024] * 64),
            (torch.float8_e4m3fn, 16, 2, 256, 128, [1024] * 128),
            (torch.float8_e4m3fn, 16, 2, 256, 128, [8192] + [256] * 127),
            (torch.float8_e4m3fn, 16, 2, 256, 256, [1024] * 256),
            (torch.float8_e4m3fn, 16, 4, 256, 32, [1024] * 32),
            (torch.float8_e4m3fn, 16, 2, 256, 32, [128] * 32),
            (torch.float8_e4m3fn, 16, 2, 256, 16, [4096] + [256] * 15),
            (torch.float8_e4m3fn, 32, 4, 128, 16, [2048] * 16),
            (torch.bfloat16, 32, 4, 128, 1, [16384]),
            (torch.bfloat16, 32, 4, 128, 16, [2048] * 16),
            (torch.bfloat16, 32, 4, 128, 16, [4096] + [256] * 15),
            (torch.bfloat16, 16, 2, 256, 64, [1024] * 64),
        ]
        torch.manual_seed(0)
        for dt, qh, kvh, hd, b, seqs in cases:
            ps = 64
            max_sl = max(seqs)
            npg = (max_sl + ps - 1) // ps
            tot = b * npg
            q_bf16 = torch.randn((b, 1, qh, hd), dtype=torch.bfloat16, device="cuda") * 0.1
            k_bf16 = torch.randn((tot, ps, kvh, hd), dtype=torch.bfloat16, device="cuda") * 0.1
            v_bf16 = torch.randn((tot, ps, kvh, hd), dtype=torch.bfloat16, device="cuda") * 0.1
            pt = torch.arange(tot, dtype=torch.int32, device="cuda").view(b, npg)
            sl_t = torch.tensor(seqs, dtype=torch.int32, device="cuda")
            scale = hd ** -0.5

            if dt == torch.float8_e4m3fn:
                q, kc, vc = q_bf16.to(dt), k_bf16.to(dt), v_bf16.to(dt)
                ref = _sdpa_ref_fp32(q.bfloat16(), kc.bfloat16(), vc.bfloat16(), pt, sl_t, scale)
                ds = torch.ones((b, kvh), dtype=torch.float32, device="cuda")
                cos_thresh = 0.999
                max_abs_thresh = 0.01
            else:
                q, kc, vc = q_bf16, k_bf16, v_bf16
                ref = _sdpa_ref_fp32(q, kc, vc, pt, sl_t, scale)
                ds = None
                cos_thresh = 0.9999
                max_abs_thresh = 0.002

            kw = dict(
                q=q,
                k_cache=kc,
                v_cache=vc,
                page_table=pt,
                cache_seqlens=sl_t,
                softmax_scale=scale,
                causal=True,
                num_splits=0,
                q_descale=ds,
                k_descale=ds,
                v_descale=ds,
            )
            out = fai.flash_attn_with_kvcache(**kw)
            cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
            max_abs = (out.float() - ref).abs().max().item()
            self.assertGreater(cos, cos_thresh, f"Low cos {cos} for {(dt, qh, kvh, hd, b, max_sl)}")
            self.assertLess(max_abs, max_abs_thresh, f"High max_abs {max_abs} for {(dt, qh, kvh, hd, b, max_sl)}")

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = fai.flash_attn_with_kvcache(**kw)
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(out, out_g), f"CUDA Graph mismatch for {(dt, qh, kvh, hd, b)}")

    def test_bf16_hd256_dynamic_decode_isolation(self):
        # Verify #119's BF16 paged D=Dv=256 decode=True path stays functional and accurate.
        torch.manual_seed(1)
        b, qh, kvh, hd, ps, sl = 32, 32, 4, 256, 64, 1024
        npg = sl // ps
        tot = b * npg
        q = torch.randn((b, 1, qh, hd), dtype=torch.bfloat16, device="cuda") * 0.1
        kc = torch.randn((tot, ps, kvh, hd), dtype=torch.bfloat16, device="cuda") * 0.1
        vc = torch.randn((tot, ps, kvh, hd), dtype=torch.bfloat16, device="cuda") * 0.1
        pt = torch.arange(tot, dtype=torch.int32, device="cuda").view(b, npg)
        sl_t = torch.full((b,), sl, dtype=torch.int32, device="cuda")
        scale = hd ** -0.5
        out = fai.flash_attn_with_kvcache(
            q=q, k_cache=kc, v_cache=vc,
            cache_seqlens=sl_t, page_table=pt,
            softmax_scale=scale, causal=True, num_splits=0, decode=True,
        )
        ref = _sdpa_ref_fp32(q, kc, vc, pt, sl_t, scale)
        cos = F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
        max_abs = (out.float() - ref).abs().max().item()
        self.assertGreater(cos, 0.9999)
        self.assertLess(max_abs, 0.002)


if __name__ == "__main__":
    unittest.main()
