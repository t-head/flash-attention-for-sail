"""Sampled FP32 reference checks for SM89 BF16 D192/V128 causal prefill."""

import math
import unittest
from itertools import accumulate

import numpy as np
import torch

from flash_attn_interface import flash_attn_varlen_func


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (8, 9)
    and torch.cuda.get_device_name().startswith("ZW-"),
    "Requires an SM89 PPU",
)
class TestD192Prefill(unittest.TestCase):
    @torch.no_grad()
    def check_prefill(self, length, heads):
        # The two shorter sequences have different bottom-right diagonals.
        # Total and maximum lengths are equal across Q and K.
        q_lengths = [length, 257, 1]
        k_lengths = [length, 1, 257]
        cu_q = list(accumulate(q_lengths, initial=0))
        cu_k = list(accumulate(k_lengths, initial=0))
        rng = torch.Generator(device="cuda").manual_seed(192)
        scale = 1 / math.sqrt(192)

        def tensor(d):
            return torch.randn(cu_q[-1], heads, d, dtype=torch.bfloat16, device="cuda", generator=rng)

        def offsets(cu):
            return torch.tensor(cu, dtype=torch.int32, device="cuda")

        q, k, v = tensor(192), tensor(192), tensor(128)
        # Force a late change of scale in the last fragment of a 112-key tile.
        q[:, 0] = 0
        q[:, 0, 0] = 1
        k[223, 0, 0] = 256
        out, lse = flash_attn_varlen_func(
            q, k, v, offsets(cu_q), offsets(cu_k), length, length,
            softmax_scale=scale, causal=True, return_attn_probs=True,
        )
        self.assertEqual(out.shape, (cu_q[-1], heads, 128))
        self.assertEqual(lse.shape, (heads, cu_q[-1]))
        self.assertTrue((out[length:length + 256] == 0).all().item())
        self.assertTrue(torch.isneginf(lse[:, length:length + 256]).all().item())

        # Check the team boundaries, K tile transitions and grouped-grid tail
        # without materializing a quadratic attention matrix.
        boundary = ((length + 63) // 64 - 78 * 4) * 64
        samples = [0, 63, 64, 111, 112, 222, 223, 255, 256, boundary - 1, boundary, length - 1]
        rows = [r for r in samples if 0 <= r < length]
        for i, (nq, nk) in enumerate(zip(q_lengths, k_lengths)):
            idx = torch.tensor(rows if i == 0 else [nq - 1])
            for h in (0, heads // 2, heads - 1):
                qr = q[cu_q[i]:cu_q[i + 1], h].cpu().float()[idx]
                keys = k[cu_k[i]:cu_k[i + 1], h].cpu().float()
                values = v[cu_k[i]:cu_k[i + 1], h].cpu().float()
                scores = (qr @ keys.T) * scale
                scores.masked_fill_(torch.arange(nk) > idx[:, None] + nk - nq, -torch.inf)
                ref = scores.softmax(-1) @ values
                actual = out[cu_q[i]:cu_q[i + 1], h].cpu().float()[idx]
                logsum = lse[h, cu_q[i]:cu_q[i + 1]].cpu()[idx]
                torch.testing.assert_close(actual, ref, atol=0.04, rtol=0)
                ref_lse = np.logaddexp.reduce(scores.numpy(), axis=-1, dtype=np.float64)
                torch.testing.assert_close(logsum, torch.from_numpy(ref_lse).float(), atol=0.001, rtol=0)

    def test_regular_grid(self):
        self.check_prefill(8193, 8)

    def test_grouped_grid(self):
        self.check_prefill(24577, 64)


if __name__ == "__main__":
    unittest.main()
