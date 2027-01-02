import math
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

    // Uniform GQA16 MTP: keep single-token and underfilled short scans on M16.
    assert(!use_ppu_mtp_wide_q(16, 256, 65536, 39, false));
    assert(!use_ppu_mtp_wide_q(32, 256, 65536, 39, true));
    assert(!use_ppu_mtp_wide_q(96, 256, 65536, 39, false));
    assert(!use_ppu_mtp_wide_q(80, 256, 1024, 39, false));
    assert(!use_ppu_mtp_wide_q(80, 8, 8192, 39, false));
    assert(use_ppu_mtp_wide_q(48, 8, 17408, 39, false));
    assert(use_ppu_mtp_wide_q(64, 16, 8192, 39, false));
    assert(use_ppu_mtp_wide_q(80, 156, 2176, 39, false));
    assert(ppu_bf16_mtp5_split_capacity(1, 131072, 39) == 58);
    assert(ppu_bf16_mtp5_split_capacity(2, 131072, 39) == 29);
    assert(ppu_bf16_mtp5_split_capacity(3, 131072, 39) == 19);
    assert(ppu_bf16_mtp5_split_capacity(1, 8160, 39) == 29);
    assert(ppu_bf16_mtp5_split_capacity(1, 8432, 39) == 58);
    assert(ppu_bf16_mtp5_split_capacity(7, 8160, 39) == 8);
    assert(ppu_bf16_mtp5_split_capacity(7, 8432, 39) == 16);
    assert(ppu_bf16_mtp5_split_capacity(8, 8432, 39) == 21);
    assert(ppu_bf16_mtp5_long_splits(255, 65536, 39) == 0);
    assert(ppu_bf16_mtp5_long_splits(256, 65535, 39) == 0);
    assert(ppu_bf16_mtp5_long_splits(256, 65536, 39) == 5);
    assert(ppu_bf16_mtp5_long_splits(288, 65536, 39) == 3);
    assert(ppu_bf16_mtp5_long_splits(320, 131072, 39) == 4);
    assert(ppu_bf16_mtp5_long_splits(993, 65536, 39) == 0);
    assert(ppu_bf16_mtp5_long_splits(256, 65536, 40) == 0);
    assert(!use_ppu_mtp_wide_q(64, 16, 4096, 39, true));
    assert(use_ppu_mtp_wide_q(64, 8, 8192, 39, true));
    assert(use_ppu_mtp_wide_q(48, 32, 2000, 39, true));
    assert(use_ppu_mtp_wide_q(80, 16, 8192, 39, true));
    assert(use_ppu_mtp_wide_q(48, 32, 4096, 39, true));
    assert(!use_ppu_mtp_wide_q(80, 32, 2000, 39, true));
    assert(use_ppu_fp8_mtp5_tile(256, 2000, 39));
    assert(!use_ppu_fp8_mtp5_tile(32, 2000, 39));
    assert(!use_ppu_fp8_mtp5_tile(8, 16384, 39));
    assert(use_ppu_fp8_mtp5_tile(8, 32768, 39));
    assert(use_ppu_fp8_mtp5_tile(2, 65536, 39));

    // M80 split capacity is bounded by length, available work and the
    // number of partitions needed to balance the long KV scans.
    assert(ppu_mtp5_split_capacity(256, 16384, 39) == 1);
    assert(ppu_mtp5_split_capacity(128, 8192, 39) == 1);
    assert(ppu_mtp5_split_capacity(128, 8193, 39) == 3);
    assert(ppu_mtp5_split_capacity(64, 65536, 39) == 8);
    assert(ppu_mtp5_split_capacity(2, 131072, 39) == 58);
    assert(ppu_mtp5_split_capacity(6, 100080, 39) == 19);
    assert(ppu_mtp5_split_capacity(32, 19824, 39) == 3);
    assert(ppu_mtp5_split_capacity(32, 32768, 39) == 8);
    assert(ppu_mtp5_split_capacity(256, 65536, 39) == 5);
    assert(ppu_mtp5_split_capacity(800, 131072, 39) == 4);
    assert(ppu_mtp5_split_capacity(1372, 76416, 39) == 3);
    assert(ppu_mtp5_split_capacity(1024, 65520, 39) == 1);
    assert(ppu_mtp5_split_capacity(1024, 65536, 39) == 2);
    assert(ppu_mtp5_split_capacity(4096, 131072, 39) == 1);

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
    assert(flash::bound_decode_scratch_splits(116, 128 * 5, 32, 256) == 51);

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
    def test_fp8_mtp5_small_batch_splits(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires SM89")
        # Two reusable pages give an exact uniform-attention reference.
        # Only head 0 of page 0 and head 1 of page 1 carry a nonzero value.
        dt = torch.float8_e4m3fn
        k = torch.zeros(2, 16, 2, 128, device="cuda", dtype=dt)
        v = torch.zeros_like(k, dtype=torch.bfloat16)
        v[0, :, 0] = 1
        v[1, :, 1] = 1
        v = v.to(dt)
        for b, capacity in [(1, 131072), (2, 65536), (3, 131072), (12, 131072),
                            (13, 131072), (24, 131072), (25, 131072), (3, 65520),
                            (256, 131072), (384, 98304), (512, 65536),  # 4/3/2 FP32 partials
                            (1024, 65552)]:  # Above the dynamic planner limit, counts is null
            with self.subTest(batch=b, capacity=capacity):
                q = torch.zeros(b * 5, 32, 128, device="cuda", dtype=dt)
                scale = torch.ones(b, 2, device="cuda")
                pages = torch.arange(capacity // 16, device="cuda", dtype=torch.int32)
                req = torch.arange(b, device="cuda", dtype=torch.int32)
                prefix = (req * 97 + capacity // 48) * 16
                lengths = [capacity - 1, capacity // 2 + 1, 0, 1, 16, 129, 1024, 1025]
                mixed = torch.tensor(lengths, device="cuda", dtype=torch.int32)[req.long() % len(lengths)]
                cases = [(mixed, 1.), (req * 0, 1.), (req * 0 + capacity, 1.)]
                if b in (12, 24, 256, 512):
                    # A non-power-of-two value exposes loss of small PV
                    # contributions even before the running sum saturates.
                    cases.append((req * 0 + capacity, 0.875))
                for lens, value in cases:
                    pt = (pages[None, :] * 16 >= prefix[:, None]).int()
                    pt.masked_fill_(pages[None, :] * 16 >= lens[:, None], -1)
                    out, lse, *_ = fai.flash_attn_with_kvcache(
                        q=q, k_cache=k, v_cache=(v.float() * value).to(dt), page_table=pt, cache_seqlens=lens,
                        cu_seqlens_q=torch.arange(0, b * 5 + 1, 5, device="cuda", dtype=torch.int32),
                        max_seqlen_q=5, causal=False, return_softmax_lse=True,
                        q_descale=scale, k_descale=scale, v_descale=scale,
                    )
                    first = torch.minimum(lens, prefix)
                    frac = value * torch.stack((first, lens - first), dim=1) / lens.clamp_min(1)[:, None]
                    actual = out.float().reshape(b, 5, 2, 16, 128)
                    torch.testing.assert_close(actual, frac[:, None, :, None, None].expand_as(actual),
                                               rtol=0, atol=0.004)
                    torch.testing.assert_close(lse.T.reshape(b, 5, 32),
                                               lens.float().log()[:, None, None].expand(b, 5, 32),
                                               rtol=0, atol=0.001)

    def test_mtp5_padded_query_offsets_and_alignment(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39):
            self.skipTest("Requires 39-CU SM89")
        # The first request has three queries, the rest have five. Two
        # padding rows at the end keep Q's capacity at exactly 5 * batch.
        # Cover the tiny kernels and both larger-batch combine paths.
        for b, d, offset, head_pad, row_pad in [
            (2, 256, 0, 0, 0), (96, 256, 0, 0, 0), (256, 128, 0, 0, 0),
            (2, 128, 0, 0, 0), (2, 128, 1, 0, 0), (2, 128, 0, 1, 0), (2, 128, 0, 0, 1),
        ]:
            with self.subTest(batch=b, dim=d, offset=offset, head_pad=head_pad, row_pad=row_pad):
                dtype, page = (torch.float8_e4m3fn, 16) if d == 128 else (torch.bfloat16, 272)
                rows, live = b * 5, b * 5 - 2
                opts = dict(device="cuda", dtype=torch.bfloat16)
                # V tags the request. Every key selects Q's first element,
                # so LSE also checks query addressing for each row and head.
                k = torch.zeros(2, page, 2, d, **opts)
                k[..., 0] = 1
                v = torch.ones_like(k)
                v[1].neg_()
                scores = (torch.arange(rows * 32, device="cuda").view(rows, 32) % 15 + 1).float()
                strides = (32 * (d + head_pad) + row_pad, d + head_pad, 1)
                buf = torch.zeros(rows * strides[0] + offset, **opts)
                buf.as_strided((rows, 32, d), strides, offset)[..., 0] = scores
                q = buf.to(dtype).as_strided((rows, 32, d), strides, offset)
                cu_q = torch.arange(0, rows + 1, 5, device="cuda", dtype=torch.int32)
                cu_q[1:] -= 2
                lens = torch.full((b,), 129, device="cuda", dtype=torch.int32)
                lens[1] = 65536
                capacity = 131072 if b == 256 else 65536
                pages = (capacity + page - 1) // page
                pt = (torch.arange(b, device="cuda", dtype=torch.int32) % 2)[:, None].expand(b, pages).contiguous()
                scale = torch.ones(b, 2, device="cuda")
                descale = dict(q_descale=scale, k_descale=scale, v_descale=scale) if d == 128 else {}
                out, lse, *_ = fai.flash_attn_with_kvcache(
                    q=q, k_cache=k.to(dtype), v_cache=v.to(dtype), page_table=pt, cache_seqlens=lens,
                    cu_seqlens_q=cu_q, max_seqlen_q=5, causal=False, softmax_scale=1., return_softmax_lse=True,
                    **descale,
                )
                req = (torch.arange(live, device="cuda") + 2) // 5
                expected = (1 - 2 * (req % 2)).float()[:, None, None]
                torch.testing.assert_close(out[:live].float(), expected.expand_as(out[:live]), rtol=0, atol=0.004)
                torch.testing.assert_close(lse[:, :live], scores[:live].T + lens[req].float().log(),
                                           rtol=0, atol=0.001)

    def test_fp8_mtp5_partial_rows(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # All requests have 1024 tiles, with distinct tails and V scales.
        # B=1 launches 58 splits but only 57 contain data.
        dt = torch.float8_e4m3fn
        k = torch.zeros(1, 16, 2, 128, device="cuda", dtype=dt)
        v = torch.ones_like(k, dtype=torch.bfloat16).to(dt)
        for b, splits in [(1, 58), (2, 29), (3, 19)]:
            with self.subTest(batch=b):
                lens = torch.tensor([131071, 131063, 130951][:b], device="cuda", dtype=torch.int32)
                scale = torch.ones(b, 2, device="cuda")
                values = torch.arange(1, 2 * b + 1, device="cuda", dtype=torch.float32).view(b, 2) / 8
                out, lse, partial, partial_lse = fai.flash_attn_with_kvcache(
                    q=torch.zeros(b * 5, 32, 128, device="cuda", dtype=dt), k_cache=k, v_cache=v,
                    page_table=torch.zeros(b, 8192, device="cuda", dtype=torch.int32),
                    cache_seqlens=lens, cu_seqlens_q=torch.arange(0, 5 * b + 1, 5, device="cuda", dtype=torch.int32),
                    max_seqlen_q=5, causal=False, return_softmax_lse=True,
                    q_descale=scale, k_descale=scale, v_descale=values,
                )
                self.assertEqual(partial.shape, (58, 32, b * 5, 128))
                self.assertEqual(partial_lse.shape, (58, 32, b * 5))
                width = ((1024 + splits - 1) // splits) * 128
                starts = torch.arange(splits, device="cuda")[:, None] * width
                lengths = (lens[None, :] - starts).clamp(0, width)
                expected_lse = lengths.float().log().repeat_interleave(5, dim=1)
                torch.testing.assert_close(partial_lse[:splits], expected_lse[:, None, :].expand(-1, 32, -1),
                                           atol=0.001, rtol=0)
                # Empty splits define only LSE. Avoid reading their partial O.
                live = (131072 + width - 1) // width
                expected = values.repeat_interleave(5, dim=0).repeat_interleave(16, dim=1)
                torch.testing.assert_close(partial[:live], expected.T[None, :, :, None].expand_as(partial[:live]),
                                           atol=0.001, rtol=0)
                torch.testing.assert_close(out.float(), expected[:, :, None].expand_as(out), atol=0.004, rtol=0)
                torch.testing.assert_close(lse, lens.float().log().repeat_interleave(5)[None, :].expand_as(lse),
                                           atol=0.001, rtol=0)

    def test_fp8_mtp5_replan_on_graph_replay(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires SM89")
        # A fixed page table with changing live lengths exercises both
        # direct and split writes on the same captured graph.
        b, capacity = 3, 131072
        dt = torch.float8_e4m3fn
        q = torch.zeros(b * 5, 32, 128, device="cuda", dtype=dt)
        k = torch.zeros(1, 16, 2, 128, device="cuda", dtype=dt)
        v = torch.full_like(k, 0.875, dtype=torch.bfloat16).to(dt)
        pages = torch.zeros(b, capacity // 16, device="cuda", dtype=torch.int32)
        lens = torch.full((b,), capacity, device="cuda", dtype=torch.int32)
        cu_q = torch.arange(0, 5 * b + 1, 5, device="cuda", dtype=torch.int32)
        scale = torch.ones(b, 2, device="cuda")

        def run():
            return fai.flash_attn_with_kvcache(
                q=q, k_cache=k, v_cache=v, page_table=pages, cache_seqlens=lens,
                cu_seqlens_q=cu_q, max_seqlen_q=5, causal=False, return_softmax_lse=True,
                q_descale=scale, k_descale=scale, v_descale=scale,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out, lse, *_ = run()
        # 1024 + 1024 + 968 tiles need span 54. Both 52 and 53 exceed
        # the 58-partition budget after rounding each request up.
        for lengths in ([131072, 131072, 123904], [1, 0, 129], [0, 131071, 1025], [65537, 1, 0]):
            lens.copy_(torch.tensor(lengths, dtype=torch.int32, device="cuda"))
            graph.replay()
            actual = out.float().reshape(b, 5, 32, 128)
            expected = 0.875 * (lens > 0).float()
            torch.testing.assert_close(actual, expected[:, None, None, None].expand_as(actual), atol=0.004, rtol=0)
            torch.testing.assert_close(lse.T.reshape(b, 5, 32), lens.float().log()[:, None, None].expand(b, 5, 32),
                                       atol=0.001, rtol=0)

    def test_fp8_mtp5_unsplit_pv(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires SM89")
        # Many independent KV heads select the unsplit M80 path. Opposite
        # end tiles cancel, leaving only the small interior values.
        for b, length in [(32, 2048), (1024, 65536)]:
            with self.subTest(batch=b, length=length):
                dt = torch.float8_e4m3fn
                q = torch.zeros(b * 5, 32, 128, device="cuda", dtype=dt)
                k = torch.zeros(3, 16, 2, 128, device="cuda", dtype=dt)
                v = torch.ones_like(k, dtype=torch.bfloat16)
                v[0].fill_(-128)
                v[2].fill_(128)
                pt = torch.ones(b, length // 16, device="cuda", dtype=torch.int32)
                pt[0, :8] = 0
                pt[0, -8:] = 2
                lens = torch.full((b,), 128, device="cuda", dtype=torch.int32)
                lens[0] = length
                scale = torch.ones(b, 2, device="cuda")
                out, lse, *_ = fai.flash_attn_with_kvcache(
                    q=q, k_cache=k, v_cache=v.to(dt), page_table=pt, cache_seqlens=lens,
                    cu_seqlens_q=torch.arange(0, b * 5 + 1, 5, device="cuda", dtype=torch.int32),
                    max_seqlen_q=5, causal=False, return_softmax_lse=True,
                    q_descale=scale, k_descale=scale, v_descale=scale,
                )
                torch.testing.assert_close(out[:5], torch.full_like(out[:5], 1 - 256 / length), rtol=0, atol=0.004)
                torch.testing.assert_close(lse[:, :5], torch.full_like(lse[:, :5], math.log(length)), rtol=0, atol=0.001)

    def test_fp8_mtp5_rescale_and_page_tail(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires SM89")
        # Scan backwards over identical tiles. Only head 8 in each GQA
        # group sees a new maximum when the first 128 keys are reached.
        b, t, h, d = 64, 5, 32, 128
        dtype = torch.float8_e4m3fn
        q = torch.zeros(b * t, h, d, device="cuda", dtype=torch.bfloat16)
        q[:, 8::16, 0] = 1
        k = torch.zeros(2, 16, 2, d, device="cuda", dtype=torch.bfloat16)
        k[0, :, :, 0] = 1
        v = torch.zeros_like(k)
        v[1] = 1
        lens = 2049 + 16 * (torch.arange(b, device="cuda", dtype=torch.int32) % 8)
        pages = torch.arange(136, device="cuda", dtype=torch.int32)
        pt = (pages >= 8).int().expand(b, -1).clone()
        pt.masked_fill_(16 * pages[None, :] >= lens[:, None], -1)
        scale = torch.ones((b, 2), device="cuda")
        out, lse, *_ = fai.flash_attn_with_kvcache(
            q=q.to(dtype), k_cache=k.to(dtype), v_cache=v.to(dtype), page_table=pt, cache_seqlens=lens,
            cu_seqlens_q=torch.arange(0, b * t + 1, t, device="cuda", dtype=torch.int32),
            max_seqlen_q=t, causal=False, softmax_scale=math.log(2), return_softmax_lse=True,
            q_descale=scale, k_descale=scale, v_descale=scale,
        )
        # Page 0 has twice the weight on those heads, and zero value.
        denom = lens.float()[:, None].expand(b, h).clone()
        denom[:, 8::16] += 128
        expected = (lens[:, None] - 128) / denom
        torch.testing.assert_close(out.float().view(b, t, h, d),
                                   expected[:, None, :, None].expand(b, t, h, d), atol=0.004, rtol=0)
        torch.testing.assert_close(lse.T.reshape(b, t, h), denom.log()[:, None, :].expand(b, t, h),
                                   atol=0.001, rtol=0)

    def test_bf16_mtp5_long_kv(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39):
            self.skipTest("Requires 39-CU SM89")
        # Zero scores give an analytic check of every head, including the
        # tail of a 272-token page, very short sequences and empty requests.
        page, d, t = 272, 256, 5
        k = torch.zeros(1, page, 2, d, dtype=torch.bfloat16, device="cuda")
        v = torch.ones_like(k)
        v[:, :, 1].neg_()
        mixed = [65536, 0, 1, 47, 48, 49, 271, 272, 273, 32768] + [1024] * 246
        for lens, splits in [([131072], 58), ([131072, 273], 58), ([131071, 1, 0], 58),
                             (mixed, 5)]:
            with self.subTest(lengths=lens):
                b = len(lens)
                q = torch.zeros(b * t, 32, d, dtype=k.dtype, device="cuda")
                pt = torch.zeros(b, (max(lens) + page - 1) // page, dtype=torch.int32, device="cuda")
                used = torch.tensor(lens, dtype=torch.int32, device="cuda")
                kw = dict(q=q, k_cache=k, v_cache=v, page_table=pt, cache_seqlens=used,
                          cu_seqlens_q=torch.arange(0, b * t + 1, t, dtype=torch.int32, device="cuda"),
                          max_seqlen_q=t, causal=False, return_softmax_lse=True)
                out, lse, partial, _ = fai.flash_attn_with_kvcache(**kw)
                if os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") != "TRUE":
                    self.assertEqual(partial.shape[0], splits)
                expected = torch.ones_like(q)
                expected[:, 16:].neg_()
                expected[used.repeat_interleave(t) == 0] = 0
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
                torch.testing.assert_close(lse, used.float().log().repeat_interleave(t).expand_as(lse),
                                           atol=1e-5, rtol=1e-6)
                plan = fai.flash_attn_with_kvcache(**kw, prepare_only=True)
                if b == 256 and os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") != "TRUE":
                    self.assertEqual(plan[:10].tolist(), [5] + [1] * 8 + [3])
                    self.assertEqual(plan[b].item(), 5)
                saved = plan.clone()
                prepared, stats, workspace, _ = fai.flash_attn_with_kvcache(**kw, scheduler_metadata=plan)
                self.assertTrue(torch.equal(plan, saved))
                if b <= 3 and os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") != "TRUE":
                    self.assertEqual(workspace.shape[0], 58 // b)
                torch.testing.assert_close(prepared, expected, atol=0, rtol=0)
                torch.testing.assert_close(stats, lse, atol=1e-5, rtol=1e-6)

    def test_bf16_mtp5_ragged_wave_budget(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # One physical page suffices for an analytic check. Poison unused
        # page IDs to exercise the last 16-row load of each partial tile.
        page = 272
        k = torch.zeros(1, page, 2, 256, device="cuda", dtype=torch.bfloat16)
        v = torch.ones_like(k)
        v[:, :, 1].neg_()
        for b, budget in [(4, 58), (6, 58), (7, 115), (8, 115), (9, 115), (16, 115),
                          (19, 115), (20, 175), (31, 175),
                          (32, 230), (39, 230), (40, 290), (64, 290), (78, 290), (79, 520),
                          (96, 520), (127, 520), (128, 520)]:
            with self.subTest(batch=b):
                lengths = [131071, 65537, 110017, 0] + [96001 + i * 271 for i in range(b - 4)]
                used = torch.tensor(lengths, device="cuda", dtype=torch.int32)
                pages = (max(lengths) + page - 1) // page
                pt = torch.zeros(b, pages, device="cuda", dtype=torch.int32)
                pt.masked_fill_(torch.arange(pages, device="cuda")[None, :] * page >= used[:, None], -1)
                q = torch.zeros(b * 5, 32, 256, dtype=k.dtype, device="cuda")
                kw = dict(q=q, k_cache=k, v_cache=v, page_table=pt, cache_seqlens=used,
                          cu_seqlens_q=torch.arange(0, b * 5 + 1, 5, device="cuda", dtype=torch.int32),
                          max_seqlen_q=5, return_softmax_lse=True)
                plan = fai.flash_attn_with_kvcache(**kw, prepare_only=True)
                saved = plan.clone()
                out, lse, partial, _ = fai.flash_attn_with_kvcache(**kw, scheduler_metadata=plan)
                self.assertTrue(torch.equal(plan, saved))
                blocks = [(n + 47) // 48 for n in lengths]
                # Independently find the first feasible span, including an
                # output slot for the empty request and the workspace bound.
                for span in range(8, max(blocks) + 1):
                    parts = [max(1, (n + span - 1) // span) for n in blocks]
                    if sum(parts) <= budget and max(parts) <= partial.shape[0]:
                        break
                self.assertEqual(plan.tolist(), parts + [max(parts)])
                expected = torch.ones_like(q)
                expected[:, 16:].neg_()
                expected[used.repeat_interleave(5) == 0] = 0
                torch.testing.assert_close(out, expected, atol=0, rtol=0)
                torch.testing.assert_close(lse, used.float().log().repeat_interleave(5).expand_as(lse),
                                           atol=1e-5, rtol=1e-6)
                direct, stats, *_ = fai.flash_attn_with_kvcache(**kw)
                torch.testing.assert_close(direct, out, atol=0, rtol=0)
                torch.testing.assert_close(stats, lse, atol=1e-5, rtol=1e-6)

                if b < 20:
                    # A few long requests borrow slots from short or empty ones.
                    pt.zero_()
                    live = 1 if b == 4 else 2
                    used.fill_(512)
                    used[:live] = 131071
                    used[-1] = 0
                    counts = fai.flash_attn_with_kvcache(**kw, prepare_only=True).tolist()
                    self.assertEqual(partial.shape[0], 32)
                    per_long = min(32, (58 - (b - live)) // live)
                    self.assertEqual(counts[:-1], [per_long] * live + [1] * (b - live))
                    self.assertEqual(counts[-1], per_long)
                    expected.fill_(1)
                    expected[:, 16:].neg_()
                    expected[-5:] = 0
                    out, stats, *_ = fai.flash_attn_with_kvcache(**kw)
                    torch.testing.assert_close(out, expected, atol=0, rtol=0)
                    torch.testing.assert_close(stats, used.float().log().repeat_interleave(5).expand_as(stats),
                                               atol=1e-5, rtol=1e-6)
                    # Equal and short lengths retain the old cap.
                    for n in (131071, 273):
                        used.fill_(n)
                        uniform = fai.flash_attn_with_kvcache(**kw, prepare_only=True)
                        self.assertLessEqual(uniform.max().item(), (117 if b < 8 else 175) // b)
                if b == 32:
                    # Exercise the third and fourth LSE per lane even when
                    # the default balanced plan uses very few partitions.
                    many = partial.shape[0]
                    self.assertGreater(many, 96)
                    custom = [many, 65, 97, 1] + [1] * (b - 4) + [many]
                    meta = torch.tensor(custom, device="cuda", dtype=torch.int32)
                    wide, stats, *_ = fai.flash_attn_with_kvcache(**kw, scheduler_metadata=meta)
                    self.assertEqual(meta.tolist(), custom)
                    torch.testing.assert_close(wide, expected, atol=0, rtol=0)
                    torch.testing.assert_close(stats, lse, atol=1e-5, rtol=1e-6)

    def test_bf16_mtp5_span_search_boundaries(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # With 14 long requests and 5 empty ones, 1429 tiles first fit at
        # candidate 31. At 1478 tiles the first feasible span is candidate
        # 32 and the search must continue outside the warp.
        page = 272
        k = torch.zeros(1, page, 2, 256, device="cuda", dtype=torch.bfloat16)

        def plan(lengths):
            batch = len(lengths)
            pages = (max(lengths) + page - 1) // page
            pt = torch.zeros(batch, pages, device="cuda", dtype=torch.int32)
            q = torch.zeros(batch * 5, 32, 256, device="cuda", dtype=k.dtype)
            return fai.flash_attn_with_kvcache(
                q=q, k_cache=k, v_cache=k, page_table=pt, max_seqlen_q=5, prepare_only=True,
                cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                cu_seqlens_q=torch.arange(0, batch * 5 + 1, 5, device="cuda", dtype=torch.int32)
            ).tolist()

        for batch, live, tiles in [(7, 6, 1366), (19, 14, 1429), (19, 14, 1478),
                                   (10, 8, 4096), (11, 8, 4097), (9, 2, 2731), (4, 1, 1366)]:
            with self.subTest(batch=batch, live=live, tiles=tiles):
                lengths = [48 * tiles - 1] * live + [0] * (batch - live)
                # Equal nonempty requests share the slots left by empty requests.
                budget = 58 if batch <= 6 or 2 * live < batch else 115
                count = min(32, (budget - batch + live) // live)
                self.assertEqual(plan(lengths), [count] * live + [1] * (batch - live) + [count])

        # Two tied maxima receive 25 slots each. Their span is 110
        # tiles, so the shorter request needs another slot at tile 111.
        longest = 48 * 2731 - 1
        for tiles, expected in [(110, 1), (111, 2)]:
            with self.subTest(short_tiles=tiles):
                lengths = [48 * tiles, longest, longest] + [0] * 6
                self.assertEqual(plan(lengths), [expected, 25, 25] + [1] * 6 + [25])

    def test_bf16_mtp5_persistent_replay(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # Reuse the same graph allocation. A stale ticket counter would
        # skip the second wave and leave live rows missing on replay.
        k = torch.zeros(1, 272, 2, 256, device="cuda", dtype=torch.bfloat16)
        v = torch.ones_like(k)
        for b in (8, 9, 31, 32):
            with self.subTest(batch=b):
                n = torch.arange(b, device="cuda", dtype=torch.int32)
                used = n * 1931 + 65536
                kw = dict(q=torch.zeros(5 * b, 32, 256, device="cuda", dtype=k.dtype),
                          k_cache=k, v_cache=v, cache_seqlens=used,
                          page_table=torch.zeros(b, 482, device="cuda", dtype=torch.int32),
                          cu_seqlens_q=torch.arange(0, 5 * b + 1, 5, device="cuda", dtype=torch.int32),
                          max_seqlen_q=5, return_softmax_lse=True)
                fai.flash_attn_with_kvcache(**kw)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    out, lse, partial, stats = fai.flash_attn_with_kvcache(**kw)
                for lengths in (n * 0, n * 0 + 129, 131071 - n * 1739, 65536 + n * 1931):
                    used.copy_(lengths)
                    for buf in (out, lse, partial, stats):
                        buf.fill_(float("nan"))
                    graph.replay()
                    expected = (used > 0).repeat_interleave(5)[:, None, None].to(k.dtype)
                    torch.testing.assert_close(out, expected.expand_as(out), rtol=0, atol=0)
                    torch.testing.assert_close(lse, used.float().log().repeat_interleave(5).expand_as(lse),
                                               rtol=1e-6, atol=1e-5)

    def test_bf16_mtp5_sparse_split_tickets(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # A long run of padding separates the first and last live tickets.
        # Check both KV heads and every split, including the short tail.
        b, page = 9, 272
        opts = dict(device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(b, page, 2, 256, **opts)
        tags = torch.arange(1, 2 * b + 1, device="cuda").view(b, 1, 2, 1).to(k.dtype)
        v = tags.expand_as(k).contiguous()
        used = torch.arange(b, device="cuda", dtype=torch.int32) * 371 + 65537
        pt = torch.arange(b, device="cuda", dtype=torch.int32)[:, None].expand(b, 256).contiguous()
        args = dict(q=torch.zeros(5 * b, 32, 256, **opts), k_cache=k, v_cache=v,
                    page_table=pt, cache_seqlens=used, return_softmax_lse=True,
                    cu_seqlens_q=torch.arange(0, 5 * b + 1, 5, device="cuda", dtype=torch.int32),
                    max_seqlen_q=5, causal=False)
        counts = [2, 1, 3, 1, 1, 2, 1, 1, 16]
        for plan in (counts, counts[::-1]):
            meta = torch.tensor(plan + [max(plan)], device="cuda", dtype=torch.int32)
            out, lse, _, parts = fai.flash_attn_with_kvcache(**args, scheduler_metadata=meta)
            self.assertEqual(meta.tolist(), plan + [max(plan)])
            expected = tags.expand(b, 5, 2, 256).reshape(b * 5, 2, 256).repeat_interleave(16, dim=1)
            torch.testing.assert_close(out, expected, atol=0, rtol=0)
            torch.testing.assert_close(lse, used.float().log().repeat_interleave(5).expand_as(lse),
                                       atol=1e-5, rtol=1e-6)
            for i, (n, count) in enumerate(zip(used.tolist(), plan)):
                if count == 1:
                    continue  # A single partition writes directly to the output.
                # Long KV rounds the partition span up to a whole 48-row tile.
                span = math.ceil(n / (48 * count)) * 48
                sizes = [min(span, max(n - j * span, 0)) for j in range(count)]
                ref = torch.tensor(sizes, dtype=torch.float32, device="cuda")[:, None, None]
                actual = parts[:count, :, 5 * i:5 * (i + 1)].exp()
                torch.testing.assert_close(actual, ref.expand_as(actual), atol=0, rtol=2e-6)

    def test_bf16_mtp5_wave_replay(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # With zero QK scores exp(partial LSE) is the exact size of that
        # partition up to FP32 roundoff. Only inspect the active slots.
        page, d, t = 272, 256, 5
        k = torch.zeros(1, page, 2, d, dtype=torch.bfloat16, device="cuda")
        v = torch.ones_like(k)
        cases = [
            [([68015, 44956], [35, 23]), ([1, 131072], [2, 56]), ([0, 0], [29, 29])],
            [([83168, 101328, 116205], [16, 20, 22]), ([1, 131072, 0], [2, 54, 2]),
             ([1, 0, 131072], [2, 2, 54]), ([0, 0, 0], [19, 20, 19]),
             ([65536] * 3, [19, 20, 19])],
            # Exchange two requests between replays. Verify that each live
            # split still describes the current request, including its tail.
            [([72000, 65232, 62448, 66096, 57600, 69264, 67104, 71472],
              [15, 14, 14, 14, 12, 15, 14, 15]),
             ([72000, 65232, 62448, 66096, 57600, 67104, 69264, 71472],
              [15, 14, 14, 14, 12, 14, 15, 15])],
            [([72000, 65232, 62448, 66096, 57600, 71472, 67104, 69264, 64704],
              [14, 13, 12, 13, 11, 14, 13, 13, 12]),
             ([72000, 65232, 62448, 66096, 57600, 71472, 69264, 67104, 64704],
              [14, 13, 12, 13, 11, 14, 13, 13, 12])],
        ]
        for batch_cases in cases:
            b = len(batch_cases[0][0])
            used = torch.tensor(batch_cases[0][0], device="cuda", dtype=torch.int32)
            pt = torch.zeros(b, (131072 + page - 1) // page, device="cuda", dtype=torch.int32)
            kw = dict(q=torch.zeros(b * t, 32, d, device="cuda", dtype=k.dtype),
                      k_cache=k, v_cache=v, page_table=pt, cache_seqlens=used,
                      cu_seqlens_q=torch.arange(0, b * t + 1, t, device="cuda", dtype=torch.int32),
                      max_seqlen_q=t, causal=False, return_softmax_lse=True)
            fai.flash_attn_with_kvcache(**kw)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out, lse, _, parts = fai.flash_attn_with_kvcache(**kw)
            for lens, counts in batch_cases:
                used.copy_(torch.tensor(lens, dtype=torch.int32))
                pt.zero_().masked_fill_(torch.arange(pt.size(1), device="cuda") * page >= used[:, None], -1)
                parts.fill_(float("nan"))
                graph.replay()
                expected = (used > 0).repeat_interleave(t)[:, None, None].to(k.dtype)
                torch.testing.assert_close(out, expected.expand_as(out), rtol=0, atol=0)
                torch.testing.assert_close(lse, used.float().log().repeat_interleave(t).expand_as(lse),
                                           rtol=1e-6, atol=1e-5)
                for i, (n, count) in enumerate(zip(lens, counts)):
                    if b <= 3:
                        span, extra = divmod((n + 47) // 48, count)
                        sizes = [48 * (span + (j < extra)) for j in range(count)]
                        if n % 48:
                            sizes[min(count, (n + 47) // 48) - 1] -= 48 - n % 48
                    else:
                        # Persistent CTAs round the regular span up to whole tiles.
                        span = math.ceil(n / (48 * count)) * 48
                        sizes = [min(span, max(n - j * span, 0)) for j in range(count)]
                    torch.testing.assert_close(parts[:count, 0, i * t].exp(),
                                               torch.tensor(sizes, dtype=torch.float32, device="cuda"),
                                               rtol=2e-6, atol=0)

    def test_bf16_mtp5_page_lookahead_and_merge(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # Each query selects two equal maxima in distant partitions. The first
        # crosses tile and page boundaries, the second is in a short final page.
        page, d = 272, 256
        opts = dict(device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(6, page, 2, d, **opts)
        v = torch.zeros_like(k)
        q = torch.zeros(5, 32, d, **opts)
        expected = torch.empty(3, 5, 32, d, **opts)
        # Distinguish both KV heads and both 128-column combine blocks.
        tag = torch.tensor([[1, 2], [-1, -2]], **opts).repeat_interleave(128, dim=1)
        for t, token in enumerate((47, 48, 271, 272, 288)):
            p, r = (2, token) if token < page else (1, token - page)
            q[t, :, t] = 16
            k[p, r, :, t] = 128
            v[p, r] = tag * (t + 1)
            for i in range(3):
                k[3 + i, t, :, t] = 128
                v[3 + i, t] = tag * (2 * i + 7)
                expected[i, t] = (tag * ((t + 8 + 2 * i) / 2)).repeat_interleave(16, dim=0)
        for b in (1, 2, 3):
            last = [241, 167, 93][:b]
            pt = torch.zeros(b, last[0] + 1, dtype=torch.int32, device="cuda")
            pt[:, 0], pt[:, 1] = 2, 1
            for i, pos in enumerate(last):
                pt[i, pos] = 3 + i
                pt[i, pos+1:] = -1
            used = torch.tensor([n * page + 5 for n in last], dtype=torch.int32, device="cuda")
            out, lse, _, stats = fai.flash_attn_with_kvcache(
                q=q.repeat(b, 1, 1), k_cache=k, v_cache=v, page_table=pt, cache_seqlens=used,
                cu_seqlens_q=torch.arange(0, b * 5 + 1, 5, dtype=torch.int32, device="cuda"),
                max_seqlen_q=5, causal=False, return_softmax_lse=True)
            self.assertEqual(stats.size(0), 58)
            torch.testing.assert_close(out, expected[:b].flatten(0, 1), atol=0, rtol=0)
            torch.testing.assert_close(lse, torch.full_like(lse, 128 + math.log(2)), atol=2e-5, rtol=0)

    def test_bf16_mtp5_masked_v_groups(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # Start the last page on a 48-row tile boundary. Select its final
        # valid row and poison all padding across the 16-row AIU boundaries.
        page, last = 272, 243
        opts = dict(device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(2, page, 2, 256, **opts)
        v = torch.zeros_like(k)
        q = torch.zeros(5, 32, 256, **opts)
        q[:, :, 0] = 16
        pt = torch.zeros(1, last + 1, dtype=torch.int32, device="cuda")
        pt[0, last] = 1
        cu_q = torch.tensor([0, 5], dtype=torch.int32, device="cuda")
        for tail in (1, 15, 16, 17, 31, 32, 33, 47, 48, 49):
            with self.subTest(tail=tail):
                k[1].zero_()
                k[1, tail - 1, :, 0] = 128
                v[1, :tail].zero_()
                v[1, tail - 1].fill_(1)
                v[1, tail:].fill_(float("nan"))
                used = torch.tensor([last * page + tail], dtype=torch.int32, device="cuda")
                out, lse, _, stats = fai.flash_attn_with_kvcache(
                    q=q, k_cache=k, v_cache=v, page_table=pt, cache_seqlens=used,
                    cu_seqlens_q=cu_q, max_seqlen_q=5, causal=False, return_softmax_lse=True)
                self.assertEqual(stats.size(0), 58)
                torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
                torch.testing.assert_close(lse, torch.full_like(lse, 128), rtol=0, atol=2e-5)

    def test_bf16_mtp5_dense_and_padded_kv(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # Poison the gaps so a dense offset used for just one strided operand
        # cannot pass. Reuse seven physical pages to keep the fixture small.
        opts = dict(device="cuda", dtype=torch.bfloat16)
        rng = torch.Generator(device="cuda").manual_seed(42)
        k = torch.randn(7, 272, 2, 256, generator=rng, **opts)
        v = torch.randn(7, 272, 2, 256, generator=rng, **opts)
        kp = torch.full((7, 273, 2, 256), float("nan"), **opts)[:, :272].copy_(k)
        vp = torch.full((7, 272, 3, 256), float("nan"), **opts)[:, :, :2].copy_(v)
        # B=64 crosses 8 GiB at 244 pages. At 98 the uniform plan
        # leaves only three CTAs for the final wave, while 104 leaves 39.
        # Check both sides of the reduced-prefetch interval (55 through 62).
        batches = (5, 6, 8, 11, 54, 55, 62, 63, 64, 94, 95, 98, 104, 128)
        for b, n in [(b, 244) for b in batches] + [(49, 482), (53, 290), (53, 291), (53, 482), (60, 268), (60, 409)]:
            q = torch.randn(b * 5, 32, 256, generator=rng, **opts)
            pages = torch.arange(b * n, device="cuda", dtype=torch.int32).view(b, n) % 7
            lens = 243 * 272 + 33 - torch.arange(b, device="cuda", dtype=torch.int32) * 17
            args = dict(q=q, page_table=pages, cache_seqlens=lens, max_seqlen_q=5,
                        cu_seqlens_q=torch.arange(0, 5 * b + 1, 5, device="cuda", dtype=torch.int32),
                        causal=False, return_softmax_lse=True)
            ref = fai.flash_attn_with_kvcache(k_cache=k, v_cache=v, **args)[:2]
            for key, value in ((kp, v), (k, vp), (kp, vp)):
                with self.subTest(batch=b, k_stride=key.stride(), v_stride=value.stride()):
                    result = fai.flash_attn_with_kvcache(k_cache=key, v_cache=value, **args)[:2]
                    for actual, expected in zip(result, ref):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_bf16_mtp5_long_q_layout_and_v_tail(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # Exercise the persistent M80 path. Reuse the all-zero page, then
        # give the final live key an overwhelming score that varies by row.
        b, page, last = 8, 272, 243
        opts = dict(device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(2, page, 2, 256, **opts)
        v = torch.zeros_like(k)
        pt = torch.zeros(b, last + 1, dtype=torch.int32, device="cuda")
        pt[:, last] = 1
        cu_q = torch.arange(0, 5 * b + 1, 5, device="cuda", dtype=torch.int32)
        scores = 128 + torch.arange(5 * b * 32, device="cuda").reshape(5 * b, 32) % 128
        for tail in (16, 17, 32, 33, 47, 48):
            k[1].zero_()
            k[1, tail - 1, :, 0] = 16
            v[1, :tail].fill_(1)
            v[1, tail:].fill_(float("nan"))
            used = torch.full((b,), last * page + tail, dtype=torch.int32, device="cuda")
            for pitch, offset in ((256, 0), (272, 0), (257, 0), (272, 1)):
                with self.subTest(tail=tail, pitch=pitch, offset=offset):
                    buf = torch.full((5 * b, 32, pitch), float("nan"), **opts)
                    q = buf[:, :, offset:offset + 256].zero_()
                    q[:, :, 0] = scores
                    out, lse, *_ = fai.flash_attn_with_kvcache(
                        q=q, k_cache=k, v_cache=v, page_table=pt, cache_seqlens=used,
                        cu_seqlens_q=cu_q, max_seqlen_q=5, causal=False, return_softmax_lse=True)
                    torch.testing.assert_close(out, torch.ones_like(out), rtol=0, atol=0)
                    torch.testing.assert_close(lse, scores.T.float(), rtol=0, atol=3e-5)

    def test_bf16_mtp5_query_layout_and_partial_rows(self):
        if (torch.cuda.get_device_capability() != (8, 9)
                or torch.cuda.get_device_properties(0).multi_processor_count != 39
                or os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"):
            self.skipTest("Requires SplitKV on 39-CU SM89")
        # Give each query head a distinct score. A one-token KV makes
        # LSE exactly that score and only the first partial is nonempty.
        page, d = 272, 256
        opts = dict(device="cuda", dtype=torch.bfloat16)
        k = torch.zeros(1, page, 2, d, **opts)
        k[:, :, :, 0] = 16
        v = torch.zeros_like(k)
        v[:, :, 0, :] = 1
        v[:, :, 1, :] = -1
        for lengths in ([1], [1, 131072], [0, 1, 65537]):
            b = len(lengths)
            row = slice(5 * lengths.index(1), 5 * (lengths.index(1) + 1))
            q = torch.zeros(b * 5, 32, d, **opts)
            q[:, :, 0] = torch.arange(160, device="cuda").reshape(5, 32).repeat(b, 1)
            kw = dict(k_cache=k, v_cache=v, causal=False, return_softmax_lse=True,
                      cache_seqlens=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
                      page_table=torch.zeros(b, (131072 + page - 1) // page, dtype=torch.int32, device="cuda"),
                      cu_seqlens_q=torch.arange(0, 5*b+1, 5, dtype=torch.int32, device="cuda"),
                      max_seqlen_q=5)
            for pitch, offset in [(256, 0), (272, 0), (257, 0), (272, 1)]:
                with self.subTest(lengths=lengths, pitch=pitch, offset=offset):
                    buf = torch.full((5*b, 32, pitch), float("nan"), **opts)
                    view = buf[:, :, offset:offset+d].copy_(q)
                    out, lse, partial, stats = fai.flash_attn_with_kvcache(q=view, **kw)
                    ref = v[0, 0].repeat_interleave(16, dim=0)
                    torch.testing.assert_close(out[row], ref.expand(5, -1, -1), atol=0, rtol=0)
                    torch.testing.assert_close(lse[:, row], q[row, :, 0].T.float(), atol=1e-5, rtol=1e-6)
                    torch.testing.assert_close(partial[0, :, row], ref.float()[:, None].expand(-1, 5, -1),
                                               atol=1e-5, rtol=0)
                    torch.testing.assert_close(stats[0, :, row], lse[:, row], atol=0, rtol=0)
                    self.assertTrue(stats[1, :, row].isneginf().all())

    def test_paged_mtp_gqa16(self):
        if torch.cuda.get_device_capability() != (8, 9):
            self.skipTest("Requires SM89")
        torch.manual_seed(23)
        for fp8, b, t, length in [
            (False, 19, 5, 1632),  # Last batch with a dedicated M80 split budget
            (False, 20, 5, 1632),  # Direct M80 grid on 39-CU SM89
            (False, 80, 5, 2103),  # Single BF16 M80 tile on 39-CU SM89
            (False, 8, 5, 9761),   # BF16 with dynamic splits
            (False, 8, 3, 9761),
            (True, 32, 3, 2031),   # Two-stage M64 without splits
            (True, 16, 4, 4865),
            (True, 8, 5, 9761),
            (True, 128, 5, 2049),   # M80, masked last KV page, no split
            (True, 64, 5, 9821),    # M80, 1-3 splits per request
            (True, 12, 5, 65537),   # M80, balance uneven long KV, partial last page
            (False, 215, 5, 3927),  # BF16 M80 prefetch, unsplit, partial page
            (False, 8, 5, 32771),   # BF16 M80 prefetch, dynamic splits
        ]:
            with self.subTest(fp8=fp8, batch=b, tokens=t, length=length):
                page, d, dtype = (16, 128, torch.float8_e4m3fn) if fp8 else (272, 256, torch.bfloat16)
                n = (length + page - 1) // page
                lens = torch.linspace(length, length // 3, b, device="cuda", dtype=torch.int32)
                pt = torch.randperm(b * n, dtype=torch.int32, device="cuda").view(b, n)
                q = torch.randn(b * t, 32, d, device="cuda", dtype=torch.bfloat16).to(dtype)
                k, v = [torch.randn(b * n, page, 2, d, device="cuda", dtype=torch.bfloat16).to(dtype)
                        for _ in range(2)]
                scales = [torch.empty(b, 2, device="cuda").uniform_(0.4, 0.9) for _ in range(3)] if fp8 else [None] * 3
                kw = dict(
                    q=q, k_cache=k, v_cache=v, page_table=pt, cache_seqlens=lens,
                    cu_seqlens_q=torch.arange(0, b * t + 1, t, device="cuda", dtype=torch.int32),
                    max_seqlen_q=t, causal=False, return_softmax_lse=True,
                    q_descale=scales[0], k_descale=scales[1], v_descale=scales[2],
                )
                out, lse, partial, _ = fai.flash_attn_with_kvcache(**kw)
                if (fp8 and t == 5 and b >= 64 and torch.cuda.get_device_properties(0).multi_processor_count == 39
                        and os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") != "TRUE"):
                    self.assertEqual(partial.shape[0] if partial.numel() else 1, 1 if b == 128 else 3)
                if fp8 and t <= 4 and not partial.numel():
                    # Explicit splits bypass the MTP override. With one KV
                    # partition M64 and M128 must give the same FP8 result.
                    original, original_lse, *_ = fai.flash_attn_with_kvcache(**kw, num_splits=1)
                    torch.testing.assert_close(out, original, atol=0, rtol=0)
                    torch.testing.assert_close(lse, original_lse, atol=0, rtol=0)
                if not fp8:
                    plan = fai.flash_attn_with_kvcache(**kw, prepare_only=True)
                    prepared, prepared_lse, *_ = fai.flash_attn_with_kvcache(**kw, scheduler_metadata=plan)
                    torch.testing.assert_close(prepared, out)
                    torch.testing.assert_close(prepared_lse, lse)

                # Reconstruct the longest and shortest requests in FP32 without
                # replicating the KV cache for all 16 Q heads in each group.
                for i in (0, b - 1):
                    size = int(lens[i])
                    qi = q.view(b, t, 2, 16, d)[i].float().transpose(0, 1).reshape(2, t * 16, d)
                    ki, vi = [x.view(torch.uint8)[pt[i]].view(dtype).reshape(-1, 2, d)[:size].float().transpose(0, 1)
                              for x in (k, v)]
                    if fp8:
                        qi, ki, vi = [x * s[i, :, None, None] for x, s in zip((qi, ki, vi), scales)]
                    scores = (qi @ ki.transpose(1, 2)) * (d ** -0.5)
                    ref = (scores.softmax(-1) @ vi).view(2, t, 16, d).transpose(0, 1).reshape(t, 32, d)
                    ref_lse = scores.logsumexp(-1).view(2, t, 16).transpose(0, 1).reshape(t, 32)
                    sl = slice(i * t, (i + 1) * t)
                    actual = out[sl].float()
                    if fp8:
                        # Match the FP8 decode accuracy criteria below.
                        cos = F.cosine_similarity(actual.flatten(), ref.flatten(), dim=0)
                        self.assertGreater(cos.item(), 0.999)
                        self.assertLess((actual - ref).abs().max().item(), 0.01)
                    else:
                        torch.testing.assert_close(actual, ref, atol=0.001, rtol=0.03)
                    torch.testing.assert_close(lse[:, sl].T, ref_lse, atol=0.001, rtol=0.0001)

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
