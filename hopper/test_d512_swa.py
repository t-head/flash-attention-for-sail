"""M890P BF16 D512 sliding-window attention, including packed and paged inputs."""

import itertools
import math
import os

import pytest
import torch

from flash_attn_interface import flash_attn_3_cuda, flash_attn_varlen_func, flash_attn_with_kvcache

DISABLE_PAGEDKV = os.getenv("FLASH_ATTENTION_DISABLE_PAGEDKV") == "TRUE"
DISABLE_SPLIT = os.getenv("FLASH_ATTENTION_DISABLE_SPLIT") == "TRUE"
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or "M890" not in torch.cuda.get_device_name()
    or any(os.getenv("FLASH_ATTENTION_DISABLE_" + feature) == "TRUE"
           for feature in ("LOCAL", "VARLEN", "SM89", "SM8x")),
    reason="requires M890P D512 sliding-window attention",
)
requires_paged = pytest.mark.skipif(DISABLE_PAGEDKV, reason="paged KV disabled")
requires_split = pytest.mark.skipif(DISABLE_SPLIT, reason="split-KV disabled")


def _check_bits(actual, expected):
    for a, b in zip(actual, expected):
        assert a.shape == b.shape and a.dtype == b.dtype
        assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@requires_paged
@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("left", [511, 512])
@pytest.mark.parametrize("queries", [1, 2, 3, 4, None])
@torch.inference_mode()
def test_d512_paged_swa(page, left, queries):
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


@requires_paged
@pytest.mark.parametrize("queries", [1, 4])
@pytest.mark.parametrize("decode", [False, True])
@torch.inference_mode()
def test_d512_paged_swa_auto_split(queries, decode):
    """Automatic scheduling and decode hints preserve the D512 inference path."""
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
    query = q.reshape(-1, q.shape[-2], 512).float().cpu()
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


@requires_paged
@pytest.mark.parametrize("page", [64, 128])
@pytest.mark.parametrize("left", [511, 512])
@pytest.mark.parametrize("queries", [1, 2, 3, 4, None])
@requires_split
@pytest.mark.parametrize("splits", [2, 4, 8])
@pytest.mark.parametrize("has_sink", [False, True])
@pytest.mark.parametrize("heads", [64, 128])
@torch.inference_mode()
def test_d512_decode_split_kv(page, left, queries, splits, has_sink, heads):
    torch.manual_seed(513)
    batch, pages = 4, 1024 // page
    table = torch.randperm(batch * pages, device="cuda").int().view(batch, pages)
    lengths = torch.tensor([0, 1, 65, 1024], device="cuda", dtype=torch.int32)
    kv = torch.randn(batch * pages, page, 2, 512, device="cuda", dtype=torch.bfloat16)
    k, v = kv.split(1, dim=2)
    sink = torch.linspace(-4.003, 14.019, heads, device="cuda") if has_sink else None
    if queries is None:
        counts = [1, 2, 0, 4]
        cu = torch.tensor([0, 1, 3, 3, 7], device="cuda", dtype=torch.int32)
        q = kv.new_empty((7, heads, 512)).normal_()
    else:
        counts = [queries] * batch
        cu = None
        q = kv.new_empty((batch, queries, heads, 512)).normal_()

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
        actual_lse = lse.T.cpu() if cu is not None else lse.transpose(1, 2).reshape(-1, heads).cpu()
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


@requires_paged
@requires_split
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("heads", [64, 128])
@torch.inference_mode()
def test_d512_split_kv_used_queries(varlen, heads):
    torch.manual_seed(514)
    batch, queries, page, pages = 3, 4, 64, 16
    counts = [4, 1, 0]
    q = torch.randn(batch, queries, heads, 513, device="cuda", dtype=torch.bfloat16)[..., 1:]
    out = torch.full_like(q, 17.0)
    k = torch.randn(batch * pages, page, 1, 513, device="cuda", dtype=torch.bfloat16)[..., 1:]
    v = torch.randn_like(k)
    table = torch.randperm(batch * pages, device="cuda").int().view(batch, pages)
    lengths = torch.tensor([1024, 65, 0], device="cuda", dtype=torch.int32)
    used = torch.tensor(counts, device="cuda", dtype=torch.int32)
    sink = torch.linspace(-4.003, 14.019, heads, device="cuda")
    kwargs = {}
    if varlen:
        q, out = q.reshape(-1, heads, 512), out.reshape(-1, heads, 512)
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
        partials = partials.view(4, heads, batch, queries, 512).transpose(1, 2)
        split_lse = split_lse.view(4, heads, batch, queries).transpose(1, 2)
    for index, count in enumerate(counts):
        assert not partials[:, index, :, count:].count_nonzero()
        assert torch.isneginf(split_lse[:, index, :, count:]).all()
    # Request 1 has 65 keys. With four partitions the first one is empty.
    assert not partials[0, 1, :, 0].count_nonzero()
    assert torch.isneginf(split_lse[0, 1, :, 0]).all()
    assert torch.isfinite(split_lse[1:, 1, :, 0]).all()
    actual = result.view(batch, queries, heads, 512).float().cpu()
    normalizers = lse.T.reshape(batch, queries, heads).cpu() if varlen else lse.transpose(1, 2).cpu()
    flat_q = q.reshape(batch, queries, heads, 512)
    for index, count in enumerate(counts):
        torch.testing.assert_close(actual[index, count:], torch.full_like(actual[index, count:], 17.0),
                                   rtol=0, atol=0)
        assert torch.isneginf(normalizers[index, count:]).all()
        if not count:
            continue
        expected, expected_lse = _split_reference(flat_q[index, :count], k, v,
                                                 table[index:index+1], lengths[index:index+1],
                                                 [count], 512, sink)
        assert (actual[index, :count] - expected).norm() / expected.norm() < 0.01
        torch.testing.assert_close(normalizers[index, :count], expected_lse, rtol=1e-5, atol=5e-4)


@requires_paged
@pytest.mark.parametrize("queries,splits", [(1, 3), (1, 16), (5, 2)])
@torch.inference_mode()
def test_d512_invalid_split_kv(queries, splits):
    q = torch.zeros(1, queries, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((1, 64, 1, 512))
    lengths = torch.tensor([64], device="cuda", dtype=torch.int32)
    table = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="D512 split-KV requires paged decode"):
        flash_attn_with_kvcache(
            q, k, k, cache_seqlens=lengths, page_table=table,
            causal=True, window_size=(512, 0), num_splits=splits,
        )


@pytest.fixture
def d512_fwd():
    def forward(q, k, v, **kwargs):
        kwargs.setdefault("softmax_scale", 512 ** -0.5)
        kwargs.setdefault("num_splits", 1)
        return flash_attn_3_cuda.fwd(
            q, k, v, window_size_left=512, window_size_right=0, is_causal=True, **kwargs,
        )[:2]

    return forward


@pytest.mark.parametrize("scale", [0.0, -0.125, float("nan"), float("inf"), 1e-60, 3e38, 1e100])
def test_d512_invalid_scale(d512_fwd, scale):
    q = torch.zeros(1, 1, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((1, 64, 1, 512))
    with pytest.raises(RuntimeError, match="D512 softmax_scale"):
        d512_fwd(q, k, k, softmax_scale=scale,
                 page_table=torch.zeros(1, 1, device="cuda", dtype=torch.int32),
                 seqused_k=torch.tensor([17], device="cuda", dtype=torch.int32))


@requires_paged
@pytest.mark.parametrize("splits", [1] if DISABLE_SPLIT else [1, 2, 8])
def test_d512_extreme_sink(d512_fwd, splits):
    # All key logits are zero. For each head, O = 513 / (513 + exp(sink)).
    q = torch.zeros(1, 1, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_zeros((9, 64, 1, 512))
    v = torch.ones_like(k)
    sink = torch.tensor([-100., 0., 6., 10., 20., 80., 100., 1e30], device="cuda").repeat(8)
    out, lse = d512_fwd(q, k, v, s_aux=sink, num_splits=splits,
                        page_table=torch.arange(9, device="cuda", dtype=torch.int32)[None],
                        seqused_k=torch.tensor([513], device="cuda", dtype=torch.int32))
    ref_lse = torch.logaddexp(torch.tensor(513.).log(), sink.cpu())
    ref_out = 513 * torch.exp(-ref_lse.double())
    assert torch.isfinite(lse).all() and torch.isfinite(out).all()
    torch.testing.assert_close(lse.flatten().cpu(), ref_lse, rtol=1e-6, atol=1e-5)
    torch.testing.assert_close(out[0, 0].double().cpu(), ref_out[:, None].expand(64, 512),
                               rtol=0.005, atol=1e-37)


@pytest.mark.parametrize("used", [None, [1, 0]])
@pytest.mark.parametrize("supply_out", [True, False])
def test_d512_empty_packed_kv(d512_fwd, used, supply_out):
    q = torch.randn(4, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_empty((0, 1, 512))
    out = torch.full_like(q, 17) if supply_out else None
    lengths = None if used is None else torch.tensor(used, device="cuda", dtype=torch.int32)
    result, lse = d512_fwd(
        q, k, k, out=out, seqused_q=lengths, max_seqlen_q=2, max_seqlen_k=0,
        cu_seqlens_q=torch.tensor([0, 2, 4], device="cuda", dtype=torch.int32),
        cu_seqlens_k=torch.zeros(3, device="cuda", dtype=torch.int32),
    )
    if supply_out:
        assert result.data_ptr() == out.data_ptr()
    live = 4 if used is None else 1
    assert torch.isneginf(lse).all()
    assert (result[:live] == 0).all()
    assert (result[live:] == (17 if supply_out else 0)).all()


@requires_paged
@pytest.mark.parametrize("alias", ["k", "v"])
def test_d512_overlapping_output(d512_fwd, alias):
    torch.manual_seed(515)
    q = torch.randn(2, 4, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(8, 64, 1, 512, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    # Both requests read the same pages. DLPack gives out independent
    # Storage metadata over exactly the same bytes as the input cache.
    out = torch.from_dlpack(k if alias == "k" else v).view_as(q)
    kwargs = dict(page_table=torch.arange(8, device="cuda", dtype=torch.int32).repeat(2, 1),
                  seqused_q=torch.tensor([3, 4], device="cuda", dtype=torch.int32),
                  seqused_k=torch.tensor([512, 512], device="cuda", dtype=torch.int32))
    ref, ref_lse = d512_fwd(q, k, v, out=out.clone(), **kwargs)
    result, lse = d512_fwd(q, k, v, out=out, **kwargs)
    assert result.data_ptr() == out.data_ptr()
    _check_bits((result, lse[0, :, :3], lse[1]), (ref, ref_lse[0, :, :3], ref_lse[1]))


@requires_paged
@pytest.mark.parametrize("layout", ["base", "token", "page"])
@pytest.mark.parametrize("splits", [1] if DISABLE_SPLIT else [1, 4])
def test_d512_unaligned_paged_suffix(d512_fwd, layout, splits):
    torch.manual_seed(516)
    q = torch.randn(2, 2, 64, 512, device="cuda", dtype=torch.bfloat16)
    pages, page = 256, 64
    token_stride = 512 + int(layout == "token")
    page_stride = page * token_stride + int(layout == "page")
    buf = q.new_empty(pages * page_stride + 1)
    k = buf.as_strided((pages, page, 1, 512), (page_stride, token_stride, 512, 1),
                       storage_offset=int(layout == "base")).normal_()
    v = torch.randn(k.shape, device="cuda", dtype=q.dtype)
    kwargs = dict(page_table=torch.randperm(pages, device="cuda", dtype=torch.int32).view(2, -1),
                  seqused_k=torch.tensor([8192, 511], device="cuda", dtype=torch.int32),
                  num_splits=splits)
    ref = d512_fwd(q, k.clone(memory_format=torch.contiguous_format), v, **kwargs)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    result = d512_fwd(q, k, v, **kwargs)
    # The active K/V suffix, output, LSE and four partials together fit
    # below the size of even one full physical cache.
    peak = torch.cuda.max_memory_allocated() - before
    assert peak < k.numel() * k.element_size()
    _check_bits(result, ref)


@requires_paged
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("splits", [1] if DISABLE_SPLIT else [1, 4])
def test_d512_empty_page_table(d512_fwd, varlen, splits):
    q = torch.randn(2, 1, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_empty((0, 64, 1, 512))
    table = torch.empty(2, 0, device="cuda", dtype=torch.int32)
    lengths = torch.zeros(2, device="cuda", dtype=torch.int32)
    kwargs = {}
    if varlen:
        q = q.flatten(0, 1)
        kwargs.update(cu_seqlens_q=torch.arange(3, dtype=torch.int32, device="cuda"), max_seqlen_q=1)
    with pytest.raises(RuntimeError, match="at least one page-table column"):
        d512_fwd(q, k, k, page_table=table, seqused_k=lengths, num_splits=splits, **kwargs)


@requires_paged
@pytest.mark.parametrize("varlen", [False, True])
@pytest.mark.parametrize("splits", [1] if DISABLE_SPLIT else [1, 4])
@pytest.mark.parametrize("supply_out", [False, True])
def test_d512_inactive_queries(d512_fwd, varlen, splits, supply_out):
    q = torch.zeros(2, 2, 64, 512, device="cuda", dtype=torch.bfloat16)
    k = q.new_ones((1, 64, 1, 512))
    lengths = torch.ones(2, device="cuda", dtype=torch.int32)
    used = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    table = torch.zeros(2, 1, device="cuda", dtype=torch.int32)
    kwargs = {}
    if varlen:
        q = q.flatten(0, 1)
        kwargs.update(cu_seqlens_q=torch.arange(0, 5, 2, dtype=torch.int32, device="cuda"), max_seqlen_q=2)
    out = torch.full_like(q, 17) if supply_out else None
    result, lse = d512_fwd(q, k, k, out=out, page_table=table, seqused_k=lengths,
                           seqused_q=used, num_splits=splits, **kwargs)
    result = result.reshape(4, 64, 512)
    lse = lse.transpose(-1, -2).reshape(4, 64)
    assert (result[0] == 1).all() and (lse[0] == 0).all()
    assert (result[1:] == (17 if supply_out else 0)).all()
    assert torch.isneginf(lse[1:]).all()


@pytest.mark.parametrize("layout,splits", [
    ("packed", 1),
    pytest.param("paged", 1, marks=requires_paged),
    pytest.param("paged", 4, marks=[requires_paged, requires_split]),
])
@torch.inference_mode()
def test_d512_h128_matches_two_h64_calls(layout, splits):
    """Both head ranges must retain their own Q, sink, output and LSE."""
    torch.manual_seed(128)
    sink = torch.linspace(-4, 12, 128, device="cuda")
    opts = dict(device="cuda", dtype=torch.bfloat16)
    common = dict(causal=True, window_size=(512, 0), num_splits=splits)
    if layout == "packed":
        cu = torch.tensor([0, 7, 7, 522], device="cuda", dtype=torch.int32)
        q = torch.randn(522, 128, 512, **opts)
        k, v = torch.randn(2, 522, 1, 512, **opts)

        def forward(x, s):
            return flash_attn_varlen_func(x, k, v, cu, cu, 515, 515, s_aux=s,
                                          return_attn_probs=True, **common)[:2]
    else:
        q = torch.randn(3, 4, 128, 512, **opts)
        k, v = torch.randn(2, 48, 64, 1, 512, **opts)
        table = torch.randperm(48, device="cuda", dtype=torch.int32).view(3, 16)
        lengths = torch.tensor([0, 33, 1024], device="cuda", dtype=torch.int32)

        def forward(x, s):
            return flash_attn_with_kvcache(x, k, v, cache_seqlens=lengths, page_table=table,
                                           s_aux=s, return_softmax_lse=True, **common)[:2]

    out, lse = forward(q, sink)
    for start in (0, 64):
        heads = slice(start, start + 64)
        _check_bits((out[..., heads, :], lse[..., heads, :]), forward(q[..., heads, :], sink[heads]))


@pytest.mark.parametrize("layout,page_size", [("packed", 0), ("paged", 64), ("paged", 128),
                                             ("paged_varlen", 64), ("paged_varlen", 128)])
@pytest.mark.parametrize("window_left", [511, 512])
@pytest.mark.parametrize("has_sink", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("heads", [64, 128])
@torch.inference_mode()
def test_d512_swa(layout, page_size, window_left, has_sink, strided, heads):
    """Full FP32 reference for ragged windows, paged layouts and FP32 sink."""
    torch.manual_seed(512)
    qs = [17] * 4 if layout == "paged" else [17, 3, 0, 33]
    ks = [601, 0, 97, 513]
    live_q = [max(n - 1, 0) for n in qs] if strided else qs
    live_k = [max(n - 3, 0) for n in ks] if strided else ks
    q = (torch.randn(sum(qs), heads, 512) * 0.3).bfloat16().cuda()
    k = (torch.randn(sum(ks), 1, 512) * 0.3).bfloat16()
    v = torch.randn_like(k) * 0.3
    cu_q = torch.tensor([0, *itertools.accumulate(qs)], dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0, *itertools.accumulate(ks)], dtype=torch.int32, device="cuda")
    sink = torch.linspace(-4.003, 6.019, heads) if has_sink else None
    kwargs = dict(causal=True, window_size=(window_left, 0), num_splits=1,
                  s_aux=sink.cuda() if sink is not None else None)
    def operand(tensor):
        if not strided:
            return tensor
        storage = torch.empty((*tensor.shape[:-1], tensor.shape[-1] + 1),
                              dtype=tensor.dtype, device=tensor.device)
        result = storage[..., 1:]
        result.copy_(tensor)
        return result
    q = operand(q)
    supplied_out = operand(torch.empty_like(q).fill_(17)) if strided else None
    if supplied_out is not None:
        out_view = supplied_out.view(len(qs), qs[0], heads, 512) if layout == "paged" else supplied_out
        lowlevel = dict(out=out_view, softmax_scale=512 ** -0.5, is_causal=True, num_splits=1,
                        window_size_left=window_left, window_size_right=0, s_aux=kwargs["s_aux"],
                        seqused_q=torch.tensor(live_q, dtype=torch.int32, device="cuda"))
    if page_size:
        if DISABLE_PAGEDKV:
            pytest.skip("Paged KV disabled")
        counts = [(n + page_size - 1) // page_size for n in ks]
        table = torch.full((len(qs), max(counts)), -1, dtype=torch.int32)
        physical = torch.randperm(sum(counts))
        pk = torch.full((sum(counts), page_size, 1, 512), float("nan"), dtype=k.dtype)
        pv = torch.full_like(pk, float("nan"))
        offset = page_offset = 0
        for b, (length, count) in enumerate(zip(ks, counts)):
            table[b, :count] = physical[page_offset:page_offset + count]
            for start in range(0, length, page_size):
                valid = min(page_size, length - start)
                page = int(table[b, start // page_size])
                pk[page, :valid] = k[offset + start:offset + start + valid]
                pv[page, :valid] = v[offset + start:offset + start + valid]
            offset += length
            page_offset += count
        pk, pv, table = operand(pk.cuda()), operand(pv.cuda()), table.cuda()
        lengths = torch.tensor(live_k, dtype=torch.int32, device="cuda")
        query = q.view(len(qs), qs[0], heads, 512) if layout == "paged" else q
        varlen = {} if layout == "paged" else dict(cu_seqlens_q=cu_q, max_seqlen_q=max(qs))
        def run():
            if supplied_out is not None:
                return flash_attn_3_cuda.fwd(query, pk, pv, page_table=table, seqused_k=lengths,
                                           **varlen, **lowlevel)
            return flash_attn_with_kvcache(query, pk, pv, page_table=table, cache_seqlens=lengths,
                                          return_softmax_lse=True, **varlen, **kwargs)
    else:
        dk, dv = operand(k.cuda()), operand(v.cuda())
        def run():
            if supplied_out is not None:
                return flash_attn_3_cuda.fwd(q, dk, dv, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
                                           max_seqlen_q=max(qs), max_seqlen_k=max(ks),
                                           seqused_k=torch.tensor(live_k, dtype=torch.int32, device="cuda"), **lowlevel)
            return flash_attn_varlen_func(q, dk, dv, cu_q, cu_k, max(qs), max(ks),
                                         return_attn_probs=True, **kwargs)

    def check(result):
        out, lse = result[:2]
        expected_o, expected_lse, live_rows = [], [], []
        qo = ko = 0
        for q_capacity, k_capacity, nq, nk in zip(qs, ks, live_q, live_k):
            scores = torch.einsum("qhd,kd->hqk", q[qo:qo+nq].float().cpu(),
                                  k[ko:ko+nk, 0].float()) / math.sqrt(512)
            ends = torch.arange(nq)[:, None] + nk - nq
            keys = torch.arange(nk)[None, :]
            valid = (keys <= ends) & (keys >= ends - window_left)
            scores.masked_fill_(~valid[None], -torch.inf)
            denominator = scores.logsumexp(-1)
            if sink is not None:
                denominator = torch.logaddexp(denominator, sink[:, None])
            weights = (scores - denominator[..., None]).exp().masked_fill(~valid[None], 0)
            full_o = torch.full((q_capacity, heads, 512), 17.0)
            full_o[:nq] = torch.einsum("hqk,kd->qhd", weights, v[ko:ko+nk, 0].float())
            expected_o.append(full_o)
            denominator[:, ~valid.any(-1)] = -torch.inf
            full_lse = torch.zeros(q_capacity, heads)
            full_lse[:nq] = denominator.T
            expected_lse.append(full_lse)
            live_rows.append(torch.arange(q_capacity) < nq)
            qo += q_capacity
            ko += k_capacity
        ref = torch.cat(expected_o)
        actual = out.reshape_as(q).float().cpu()
        if supplied_out is not None:
            assert out.data_ptr() == supplied_out.data_ptr()
        assert torch.isfinite(actual).all()
        live = torch.cat(live_rows)
        assert (actual[live] - ref[live]).norm() / ref[live].norm().clamp_min(1e-12) < 0.01
        torch.testing.assert_close(actual[~live], ref[~live], rtol=0, atol=0)
        actual_lse = lse.transpose(-1, -2).reshape(sum(qs), heads).cpu()
        torch.testing.assert_close(actual_lse[live], torch.cat(expected_lse)[live], atol=3e-4, rtol=1e-5)

    check(run())
    if layout == "paged_varlen" and page_size == 64 and window_left == 511 and has_sink:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            result = run()
        q.normal_(0, 0.3)
        graph.replay()
        torch.cuda.synchronize()
        check(result)


@requires_paged
@pytest.mark.parametrize("heads,left,batch", [
    *((64, 511, b) for b in (39, 40, 41, 42, 43, 44, 45, 46, 60)),
    *((128, left, b) for left in (511, 512)
      for b in (19, 20, 21, 22, 23, 29, 30, 31, 32, 33, 39, 40, 41, 42, 43)),
])
@pytest.mark.parametrize("contiguous", [False, True])
@pytest.mark.parametrize("splits", [1] if DISABLE_SPLIT else [1, 4])
@torch.inference_mode()
def test_verify4_tail(heads, left, batch, contiguous, splits):
    """Compare whole and partitioned queries across graph replays."""
    torch.manual_seed(512)
    table = torch.randperm(batch * 16, device="cuda").int().view(batch, 16)
    lengths = torch.full((batch,), 996, device="cuda", dtype=torch.int32)
    kv = torch.randn(batch * 16, 64, 2, 512, device="cuda", dtype=torch.bfloat16)
    k, v = kv.split(1, dim=2)
    if contiguous:
        k, v = k.contiguous(), v.contiguous()
    q = kv.new_empty((batch, 4, heads, 512)).normal_()
    sink = torch.randn(heads, device="cuda")

    def forward(start, end):
        return flash_attn_with_kvcache(
            q[start:end], k, v, cache_seqlens=lengths[start:end], page_table=table[start:end],
            causal=True, window_size=(left, 0), num_splits=splits, s_aux=sink, return_softmax_lse=True,
        )[:2]

    forward(0, batch)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = forward(0, batch)
    for step in range(5):
        if step:
            lengths.random_(left + 4, 1025)
            if step == 2:
                lengths[:13] = lengths.new_tensor([0, 1, 2, 3, 4, 128, 510, 511, 512, 513, 514, 515, 516])
            q.normal_()
            sink.normal_()
            sink[0] = 1000.0
            table.copy_(table.roll(1, dims=1))
        graph.replay()
        # Smaller batches never use the two-pass Verify4 schedule.
        parts = [forward(i, i + 16) for i in range(0, batch, 16)]
        _check_bits(output, [torch.cat(chunk) for chunk in zip(*parts)])
