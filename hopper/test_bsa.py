# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

from flash_attn_interface import flash_attn_bsa_func


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() != (8, 9)
    or not torch.cuda.get_device_name().startswith("ZW-")
    or not hasattr(torch.ops.flash_attn_3, "bsa_fwd"),
    reason="Requires a PPU SM89 device and a build with bsa_fwd",
)


def _reference(q, k, v, indices, sizes, counts, scale):
    # Gather only the selected tokens, including repeats. Compute a single
    # FP32 softmax per query on the CPU, independently of the kernel tiling.
    q, k, v = (x.cpu().float() for x in (q, k, v))
    out = torch.zeros_like(q)
    lse = torch.full((q.size(0), q.size(2), q.size(1)), -torch.inf)
    for b in range(q.size(0)):
        for h in range(q.size(2)):
            for i, row in enumerate(indices[b, h].tolist()):
                count = max(0, int(counts[b, h, i]))
                tokens = [
                    block * 64 + j
                    for block in row[:count] if 0 <= block < len(sizes)
                    for j in range(min(64, sizes[block]))
                ]
                if tokens:
                    s = slice(64 * i, 64 * (i + 1))
                    scores = (q[b, s, h] @ k[b, tokens, h].T) * scale
                    out[b, s, h] = scores.softmax(-1) @ v[b, tokens, h]
                    lse[b, h, s] = scores.logsumexp(-1)
    return out, lse


@pytest.mark.parametrize("mode", ["full", "fixed", "variable"])
def test_bsa_forward(mode):
    torch.manual_seed(42)
    q = torch.randn(2, 128, 2, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 2, 320, 2, 128, device="cuda", dtype=q.dtype).unbind()
    indices = torch.tensor([
        [[[4, 2, 0, 1], [0, 3, 3, 2]], [[2, 1, 0, 3], [0, 0, 0, 0]]],
        [[[1, 0, 4, 2], [4, 3, 2, 0]], [[3, 4, 2, 1], [-1, 5, 2, 1]]],
    ], dtype=torch.int32)
    sizes = [64] * 5 if mode == "full" else [0, 1, 17, 63, 64]
    for i, length in enumerate(sizes):
        k[:, i * 64 + length:(i + 1) * 64] = torch.nan
        v[:, i * 64 + length:(i + 1) * 64] = torch.nan
    counts = torch.full(indices.shape[:-1], 4, dtype=torch.int32)
    scale = 128 ** -0.5
    kwargs = {}
    if mode != "full":
        kwargs["block_sizes"] = torch.tensor(sizes, dtype=torch.int32, device="cuda")
    if mode == "fixed":
        kwargs["block_sparse_num"] = 3
        counts.fill_(3)
    if mode == "variable":
        counts = torch.tensor([[[0, 4], [2, 1]], [[1, 3], [5, -1]]], dtype=torch.int32)
        scale = 0.2
        kwargs.update(q2k_block_nums=counts.cuda(), softmax_scale=scale)

    ids = indices.cuda()
    out, lse = flash_attn_bsa_func(q, k, v, ids, return_softmax_lse=True, **kwargs)
    ref, ref_lse = _reference(q, k, v, indices, sizes, counts, scale)
    assert out.dtype == q.dtype and lse.dtype == torch.float32
    torch.testing.assert_close(out.cpu().float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=2e-4, rtol=1e-5)
    torch.testing.assert_close(flash_attn_bsa_func(q, k, v, ids, **kwargs), out, atol=0, rtol=0)


@pytest.mark.parametrize("keys", [(1.0,), (1.0, 1.0), (0.5, 1.0)])
def test_bsa_large_scale(keys):
    # 128 * scale fits in FP32, but converting that maximum to log2 overflows.
    # Exercise tied and changing maxima across blocks, for both signs of Q.
    scale = 2e36
    q = torch.ones(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.cat([q * key for key in keys], dim=1)
    v = torch.cat([q * (2 * i + 1) for i in range(len(keys))], dim=1)
    q[:, 32:] = -1
    width = len(keys)
    ids = torch.arange(width, dtype=torch.int32).view(1, 1, 1, width)
    out, lse = flash_attn_bsa_func(q, k, v, ids.cuda(), softmax_scale=scale, return_softmax_lse=True)
    ref, ref_lse = _reference(q, k, v, ids, [64] * width, torch.full((1, 1, 1), width), scale)
    torch.testing.assert_close(out.cpu().float(), ref, atol=0, rtol=0)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=0, rtol=1e-6)


def test_bsa_linear_prefix_and_replay():
    # One query in the last warp sees a late maximum that overflows exp2
    # relative to the first tile. The entire CTA must retry before storing.
    q = torch.zeros(1, 192, 1, 128, device="cuda", dtype=torch.bfloat16)
    q[:, 127] = 1
    k = torch.zeros(1, 128, 1, 128, device="cuda", dtype=q.dtype)
    k[:, 96:] = 1
    v = torch.ones_like(k)
    v[:, 64:] = 3
    ids = torch.tensor([[[[0, 1], [0, 1], [1, 1]]]], dtype=torch.int32)
    out, lse = flash_attn_bsa_func(q, k, v, ids.cuda(), softmax_scale=1.0, return_softmax_lse=True)
    ref, ref_lse = _reference(q, k, v, ids, [64, 64], torch.full((1, 1, 3), 2), 1.0)
    torch.testing.assert_close(out.cpu().float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=2e-4, rtol=1e-5)


def test_bsa_long_row():
    # Four empty blocks precede the first update. A late maximum requires
    # rescaling the contributions from all preceding blocks.
    torch.manual_seed(7)
    sizes = [0] * 4 + [1, 15, 16, 17, 31, 32, 33, 63, 64] * 21
    width = len(sizes)
    q = torch.ones(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.randn(2, 1, 64 * width, 1, 128, device="cuda", dtype=q.dtype).unbind()
    k[:, -1] = 1
    ids = torch.arange(width, dtype=torch.int32).view(1, 1, 1, width)
    out, lse = flash_attn_bsa_func(
        q, k, v, ids.cuda(), torch.tensor(sizes, dtype=torch.int32, device="cuda"),
        return_softmax_lse=True,
    )
    ref, ref_lse = _reference(q, k, v, ids, sizes, torch.full((1, 1, 1), width), 128 ** -0.5)
    torch.testing.assert_close(out.cpu().float(), ref, atol=0.01, rtol=0.01)
    torch.testing.assert_close(lse.cpu(), ref_lse, atol=2e-4, rtol=1e-5)


@pytest.mark.parametrize("width", [0, 2])
def test_bsa_empty(width):
    q = torch.randn(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((1, 1, 1, width), device="cuda", dtype=torch.int32)
    out, lse = flash_attn_bsa_func(q, q, q, ids, block_sparse_num=0, return_softmax_lse=True)
    assert (out == 0).all() and torch.isneginf(lse).all()


def test_bsa_graph_replay():
    q = torch.zeros(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.cat([q, q], dim=1)
    v = torch.cat([q + 1, q + 3], dim=1)
    ids = torch.tensor([[[[0, 1]]]], device="cuda", dtype=torch.int32)
    counts = torch.ones_like(ids[..., 0])
    sizes = torch.tensor([65, -1], device="cuda", dtype=torch.int32)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = flash_attn_bsa_func(q, k, v, ids, sizes, q2k_block_nums=counts)
    graph.replay()
    assert (out == 1).all()
    counts.fill_(2)
    graph.replay()
    assert (out == 1).all()
    sizes.fill_(64)
    graph.replay()
    assert (out == 2).all()
    ids.fill_(1)
    graph.replay()
    assert (out == 3).all()


def test_bsa_validation():
    q = torch.zeros(1, 64, 1, 128, device="cuda", dtype=torch.bfloat16)
    ids = torch.zeros((1, 1, 1, 1), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="block_sparse_num"):
        flash_attn_bsa_func(q, q, q, ids, block_sparse_num=2)
    with pytest.raises(RuntimeError, match="only one"):
        flash_attn_bsa_func(q, q, q, ids, q2k_block_nums=ids[..., 0], block_sparse_num=1)
    with pytest.raises(RuntimeError, match="q2k_block_index"):
        flash_attn_bsa_func(q, q, q, ids.long())
    with pytest.raises(RuntimeError, match="block_sizes"):
        flash_attn_bsa_func(q, q, q, ids, ids)
    with pytest.raises(RuntimeError, match="multiples of 64"):
        flash_attn_bsa_func(q[:, :63], q, q, ids)
    with pytest.raises(RuntimeError, match="softmax_scale"):
        flash_attn_bsa_func(q, q, q, ids, softmax_scale=0)
    with pytest.raises(RuntimeError, match="inference"):
        flash_attn_bsa_func(q.requires_grad_(), q, q, ids)
