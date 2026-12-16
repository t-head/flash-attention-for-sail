"""Bitwise checks for short paged D512 queries against the staged path."""

import pytest
import torch

from flash_attn_interface import flash_attn_with_kvcache


def _check_bits(actual, expected):
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("left", [511, 512])
@pytest.mark.parametrize("queries", [1, 2, 3, 4, None])
@torch.inference_mode()
def test_mimo_paged_swa(page, left, queries):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    torch.manual_seed(512)
    batch, pages = 8, 1024 // page
    table = torch.randperm(batch * pages, device="cuda").int().view(batch, pages)
    lengths = torch.tensor([0, 1, 65, 511, 512, 513, 701, 1024], device="cuda", dtype=torch.int32)
    # Sibling views exercise non-contiguous page and token strides.
    kv = torch.randn(batch * pages, page, 2, 512, device="cuda", dtype=torch.bfloat16)
    k, v = kv.split(1, dim=2)
    sink = torch.randn(64, device="cuda") if left == 511 else None
    if queries is None:
        cu = torch.tensor([0, 1, 1, 3, 7, 8, 8, 11, 15], device="cuda", dtype=torch.int32)
        q = kv.new_empty((15, 64, 512)).normal_()
    else:
        cu = None
        q = kv.new_empty((batch, queries, 64, 512)).normal_()

    def forward(x, max_q=None):
        return flash_attn_with_kvcache(
            x, k, v, cache_seqlens=lengths, page_table=table,
            causal=True, window_size=(left, 0), num_splits=1, s_aux=sink,
            return_softmax_lse=True, cu_seqlens_q=cu, max_seqlen_q=max_q,
        )[:2]

    def staged():
        if cu is not None:
            return forward(q, 5)
        # Left padding the query batch preserves bottom-right causal alignment
        # for the live rows and selects the original gather path.
        padded = torch.cat((q.new_zeros(batch, 5 - queries, 64, 512), q), dim=1)
        out, lse = forward(padded)
        return out[:, -queries:], lse[..., -queries:]

    max_q = 4 if cu is not None else None
    _check_bits(forward(q, max_q), staged())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        results = forward(q, max_q)
    for offset in range(0, 32, batch):
        # Sweep all possible 32-row tile offsets across a page boundary.
        lengths.copy_(torch.arange(batch, device="cuda", dtype=torch.int32) + 960 + offset)
        table.copy_(table.roll(1, dims=1))
        q.neg_()
        graph.replay()
        _check_bits(results, staged())


@pytest.mark.parametrize("queries", [1, 4])
@pytest.mark.parametrize("decode", [False, True])
@torch.inference_mode()
def test_mimo_paged_swa_auto_split(queries, decode):
    """Automatic scheduling and decode hints preserve the D512 inference path."""
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    torch.manual_seed(513)
    q = torch.randn(2, queries, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(32, 64, 1, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.randperm(32, device="cuda", dtype=torch.int32).view(2, 16)
    lengths = torch.tensor([513, 1024], device="cuda", dtype=torch.int32)
    sink = torch.randn(64, device="cuda", dtype=torch.float32)
    kwargs = dict(cache_seqlens=lengths, page_table=table, causal=True,
                  window_size=(512, 0), s_aux=sink, return_softmax_lse=True)
    expected = flash_attn_with_kvcache(q, k, v, num_splits=1, **kwargs)[:2]

    def forward():
        return flash_attn_with_kvcache(q, k, v, num_splits=0, decode=decode, **kwargs)[:2]

    _check_bits(forward(), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = forward()
    graph.replay()
    _check_bits(actual, expected)
