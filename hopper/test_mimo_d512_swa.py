"""D512 paged decode checks against staged attention and an FP32 reference."""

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


def _split_reference(q, k, v, table, lengths, query_counts, left, sink):
    query = q.reshape(-1, 64, 512).float().cpu()
    keys, values = k.float().cpu(), v.float().cpu()
    mapping, sizes = table.cpu(), lengths.cpu().tolist()
    sink = sink.cpu() if sink is not None else None
    expected = torch.zeros_like(query)
    expected_lse = torch.full(query.shape[:2], -float("inf"))
    offset = 0
    page = k.shape[1]
    for batch, count in enumerate(query_counts):
        for index in range(count):
            end = sizes[batch] - count + index + 1
            begin = max(0, end - left - 1)
            if end <= begin:
                continue
            positions = torch.arange(begin, end)
            physical = mapping[batch, positions // page].long()
            key = keys[physical, positions % page, 0]
            value = values[physical, positions % page, 0]
            scores = query[offset + index] @ key.T * (512 ** -0.5)
            logits = torch.cat((scores, sink[:, None]), dim=1) if sink is not None else scores
            denominator = torch.logsumexp(logits, dim=1)
            expected[offset + index] = (scores - denominator[:, None]).exp() @ value
            expected_lse[offset + index] = denominator
        offset += count
    return expected, expected_lse


@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("left", [511, 512])
@pytest.mark.parametrize("queries", [1, 2, 3, 4, None])
@pytest.mark.parametrize("splits", [2, 4, 8])
@pytest.mark.parametrize("has_sink", [False, True])
@torch.inference_mode()
def test_mimo_decode_split_kv(page, left, queries, splits, has_sink):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    torch.manual_seed(513)
    batch, pages = 4, 1024 // page
    table = torch.randperm(batch * pages, device="cuda").int().view(batch, pages)
    lengths = torch.tensor([0, 1, 65, 1024], device="cuda", dtype=torch.int32)
    kv = torch.randn(batch * pages, page, 2, 512, device="cuda", dtype=torch.bfloat16)
    k, v = kv.split(1, dim=2)
    sink = torch.linspace(-4.003, 14.019, 64, device="cuda") if has_sink else None
    if queries is None:
        counts = [1, 2, 0, 4]
        cu = torch.tensor([0, 1, 3, 3, 7], device="cuda", dtype=torch.int32)
        q = kv.new_empty((7, 64, 512)).normal_()
    else:
        counts = [queries] * batch
        cu = None
        q = kv.new_empty((batch, queries, 64, 512)).normal_()

    def forward():
        return flash_attn_with_kvcache(
            q, k, v, cache_seqlens=lengths, page_table=table,
            causal=True, window_size=(left, 0), num_splits=splits, s_aux=sink,
            return_softmax_lse=True, cu_seqlens_q=cu,
            max_seqlen_q=4 if cu is not None else None,
        )[:2]

    def check(result):
        out, lse = result
        expected, expected_lse = _split_reference(q, k, v, table, lengths, counts, left, sink)
        actual = out.reshape_as(expected).float().cpu()
        assert torch.isfinite(actual).all()
        assert (actual - expected).norm() / expected.norm().clamp_min(1e-12) < 0.01
        empty = torch.isneginf(expected_lse)
        torch.testing.assert_close(actual[empty], expected[empty], rtol=0, atol=0)
        actual_lse = lse.T.cpu() if cu is not None else lse.transpose(1, 2).reshape(-1, 64).cpu()
        torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-5, atol=5e-4)

    check(forward())
    if page == 64 and left == 512 and has_sink:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = forward()
        lengths.copy_(torch.tensor([2, 17, 511, 1024], device="cuda", dtype=torch.int32))
        table.copy_(table.roll(1, dims=1))
        q.neg_()
        graph.replay()
        check(result)


@pytest.mark.parametrize("varlen", [False, True])
@torch.inference_mode()
def test_mimo_split_kv_used_queries(varlen):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    from flash_attn_interface import flash_attn_3_cuda

    torch.manual_seed(514)
    batch, queries, page, pages = 3, 4, 64, 16
    counts = [4, 1, 0]
    q = torch.randn(batch, queries, 64, 513, device="cuda", dtype=torch.bfloat16)[..., 1:]
    out = torch.full_like(q, 17.0)
    k = torch.randn(batch * pages, page, 1, 513, device="cuda", dtype=torch.bfloat16)[..., 1:]
    v = torch.randn_like(k)
    table = torch.randperm(batch * pages, device="cuda").int().view(batch, pages)
    lengths = torch.tensor([1024, 65, 0], device="cuda", dtype=torch.int32)
    used = torch.tensor(counts, device="cuda", dtype=torch.int32)
    sink = torch.linspace(-4.003, 14.019, 64, device="cuda")
    kwargs = {}
    if varlen:
        q, out = q.reshape(-1, 64, 512), out.reshape(-1, 64, 512)
        kwargs = dict(cu_seqlens_q=torch.arange(0, 13, 4, device="cuda", dtype=torch.int32),
                      max_seqlen_q=4)
    result, lse, partial_out, partial_lse = flash_attn_3_cuda.fwd(
        q, k, v, out=out, page_table=table, seqused_k=lengths,
        seqused_q=used, is_causal=True, window_size_left=512, window_size_right=0,
        softmax_scale=512 ** -0.5, num_splits=4, s_aux=sink, **kwargs,
    )
    assert result.data_ptr() == out.data_ptr()
    assert partial_out.dtype == partial_lse.dtype == torch.float32
    assert partial_out.shape == (*partial_lse.shape, 512)
    partials = partial_out.cpu()
    split_lse = partial_lse.cpu()
    if varlen:
        partials = partials.view(4, 64, batch, queries, 512).transpose(1, 2)
        split_lse = split_lse.view(4, 64, batch, queries).transpose(1, 2)
    for index, count in enumerate(counts):
        assert not partials[:, index, :, count:].count_nonzero()
        assert torch.isneginf(split_lse[:, index, :, count:]).all()
    # Request 1 has 65 keys. With four partitions the first one is empty.
    assert not partials[0, 1, :, 0].count_nonzero()
    assert torch.isneginf(split_lse[0, 1, :, 0]).all()
    assert torch.isfinite(split_lse[1:, 1, :, 0]).all()
    actual = result.view(batch, queries, 64, 512).float().cpu()
    normalizers = lse.T.reshape(batch, queries, 64).cpu() if varlen else lse.transpose(1, 2).cpu()
    flat_q = q.reshape(batch, queries, 64, 512)
    for index, count in enumerate(counts):
        torch.testing.assert_close(actual[index, count:], torch.full_like(actual[index, count:], 17.0),
                                   rtol=0, atol=0)
        if not count:
            continue
        expected, expected_lse = _split_reference(flat_q[index, :count], k, v,
                                                 table[index:index+1], lengths[index:index+1],
                                                 [count], 512, sink)
        assert (actual[index, :count] - expected).norm() / expected.norm() < 0.01
        torch.testing.assert_close(normalizers[index, :count], expected_lse, rtol=1e-5, atol=5e-4)


@pytest.mark.parametrize("queries,splits", [(1, 3), (1, 16), (5, 2)])
@torch.inference_mode()
def test_mimo_invalid_split_kv(queries, splits):
    if not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name():
        pytest.skip("requires an M890P")
    q = torch.zeros(1, queries, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((1, 64, 1, 512))
    lengths = torch.tensor([64], device="cuda", dtype=torch.int32)
    table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="D512 split-KV requires paged decode"):
        flash_attn_with_kvcache(
            q, k, k, cache_seqlens=lengths, page_table=table,
            causal=True, window_size=(512, 0), num_splits=splits,
        )
