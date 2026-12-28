"""Paged FP8 QSA regression tests for the PPU1.5 FA3 build."""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9)
    or not torch.cuda.get_device_name().startswith("ZW-"),
    reason="requires PPU1.5",
)


# Query heads to KV heads for the supported test layouts.
KV_HEADS = {3: 1, 6: 1, 8: 1, 12: 1, 16: 1, 24: 2, 32: 2, 64: 4}


@pytest.fixture(scope="module", autouse=True)
def require_fp8_qsa():
    pytest.importorskip("flash_attn_3._C")
    if not hasattr(torch.ops.flash_attn_3, "qsa_fp8_verify"):
        pytest.skip("FP8 QSA was disabled at build time")


@pytest.mark.parametrize(
    "rows,heads,kv_heads,splits",
    [(9, 8, 1, 0), (39, 12, 1, 2), (52, 8, 1, 3), (320, 12, 1, 0),
     (516, 6, 1, 1), (252, 24, 2, 0), (40, 24, 2, 2), (8192, 6, 1, 0), (8193, 24, 2, 1)],
)
def test_qsa_fp8_slot_multiplicity(rows, heads, kv_heads, splits):
    from flash_attn_interface import flash_attn_with_kvcache

    # Zero logits make the result the average of the selected values.
    # Give each physical slot and KV head a distinct, exactly representable value.
    device = "cuda"
    dtype = torch.float8_e4m3fn
    q = torch.zeros((rows, heads, 256), device=device).to(dtype)
    k = torch.zeros((32, 64, kv_heads, 256), device=device).to(dtype)
    v = torch.zeros_like(k, dtype=torch.float32)
    v[0, 1] = 1
    v[0, 2] = 4
    if kv_heads == 2:
        v[:, :, 1].neg_()
    v = v.to(dtype)
    table = torch.full((rows, 1, 2051), -1, device=device, dtype=torch.int32)
    table[:, 0, :3] = torch.tensor([1, 1, 2], device=device)
    counts = torch.full((rows,), 3, device=device, dtype=torch.int32)
    counts[0] = 0
    # Rows rejected by the Union planner still have to ignore holes
    # and out-of-pool IDs without discarding the following valid slot.
    table[1::3, 0, :5] = torch.tensor([1, -1, 1, 2048, 2], device=device)
    counts[1::3] = 5
    cu = torch.arange(rows + 1, device=device, dtype=torch.int32)
    scale = torch.ones((rows, kv_heads), device=device)
    out = flash_attn_with_kvcache(
        q,
        k,
        v,
        cache_seqlens=counts,
        page_table=table,
        cu_seqlens_q=cu,
        max_seqlen_q=1,
        max_seqlen_k=2051,
        softmax_scale=1 / 16,
        causal=True,
        num_splits=splits,
        pack_gqa=True,
        qsa_allow_aiu=False,
        q_descale=scale,
        k_descale=scale,
        v_descale=scale,
    )
    expected = torch.full_like(out, 2)
    if kv_heads == 2:
        expected[:, heads // 2 :] = -2
    expected[0] = 0
    torch.testing.assert_close(out, expected, rtol=0, atol=0.02)


@pytest.mark.parametrize("batch,queries", [(1, 3), (8, 3), (16, 5), (32, 12)])
def test_qsa_fp8_verify_replay(batch, queries):
    verify = torch.ops.flash_attn_3.qsa_fp8_verify
    rows = batch * queries
    device = "cuda"
    q = torch.zeros((rows, 6, 256), dtype=torch.bfloat16, device=device)
    k = torch.zeros((64, 1, 256), device=device).to(torch.float8_e4m3fn)
    v = (
        torch.arange(64, device=device)
        .view(64, 1, 1)
        .expand(-1, 1, 256)
        .contiguous()
        .to(k.dtype)
    )
    row = torch.arange(rows, dtype=torch.int32, device=device)
    req = row // queries
    lengths = torch.full_like(row, 7)
    pos = lengths - 1
    slots = torch.arange(64, dtype=torch.int32, device=device).repeat(batch, 1)
    blocks = torch.full((rows, 512), -1, dtype=torch.int32, device=device)
    blocks[:, 0] = 0
    tokens = torch.full((rows, 2051), -1, dtype=torch.int32, device=device)
    tokens[:, :7] = torch.arange(7, dtype=torch.int32, device=device)

    def run(indices, positions, scale=1 / 16):
        return verify(
            q, k, v, indices, row, req, lengths, slots, scale, positions, queries
        )

    with pytest.raises(RuntimeError, match="scale"):
        run(blocks, pos, 1e39)
    run(blocks, pos)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = run(blocks, pos)
    for offset in (0, 4):
        if offset:
            slots.add_(offset)
            lengths[0] = 0
            pos[0] = -1
            blocks[0].fill_(-1)
            tokens[0].fill_(-1)
        graph.replay()
        expanded = run(tokens, None)
        expected = torch.full_like(q, 3 + offset)
        if offset:
            expected[0].zero_()
        torch.testing.assert_close(result, expanded, rtol=0, atol=0)
        torch.testing.assert_close(result, expected, rtol=0, atol=0.04)


@pytest.mark.parametrize(
    "batch,queries",
    [(8, 16), (24, 10), (30, 10), (32, 4), (32, 7), (32, 14), (39, 10)],
)
def test_qsa_fp8_verify_overlap_replay(batch, queries):
    # Keep the graph and selector shapes fixed while changing both hints.
    torch.manual_seed(192)
    rows, capacity = batch * queries, 16384
    device = "cuda"
    row = torch.arange(rows, dtype=torch.int32, device=device)
    req = row // queries
    q = torch.randn(rows, 6, 256, dtype=torch.bfloat16, device=device)
    k, v = [
        (torch.randn(capacity, 1, 256, device=device) * 0.5).to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    keys, values = k[:, 0].float(), v[:, 0].float()
    slots = torch.randperm(capacity, dtype=torch.int32, device=device).repeat(batch, 1)
    lengths = torch.full_like(row, 8192)
    pos = lengths - 1
    blocks = torch.arange(512, dtype=torch.int32, device=device).repeat(rows, 1)
    cols = torch.arange(4, device=device)

    def run():
        return torch.ops.flash_attn_3.qsa_fp8_verify(
            q, k, v, blocks, row, req, lengths, slots, 1 / 16, pos, queries
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for length, shared, mixed in [
        (8192, 128, False), (16384, 128, False), (8192, 0, True),
        (8192, 0, False), (8192, 512, False), (8192, 128, False),
    ]:
        lengths.fill_(length)
        if mixed:
            lengths[queries:] = 4096
        pos.copy_(lengths - 1)
        # The first two lists share exactly 'shared' blocks, spread over the sample.
        blocks[1::2] = blocks[::2] + 512 - shared
        blocks[1::2] = blocks[1::2].view(-1, 4, 128).transpose(1, 2).reshape(-1, 512)
        graph.replay()
        assert torch.equal(out, run())
        for i in (0, 1, queries - 1, rows - 1):
            ids = slots[i // queries, (blocks[i, :, None] * 4 + cols).flatten()].long()
            scores = q[i].float() @ keys[ids].T / 16
            ref = scores.softmax(-1) @ values[ids]
            assert (out[i].float() - ref).norm() <= 0.03677587 * ref.norm()


@pytest.mark.parametrize("page,grouped", [(16, True), (64, True), (64, False)])
def test_qsa_fp8_union_replay(page, grouped):
    from flash_attn_interface import flash_attn_with_kvcache

    torch.manual_seed(127)
    rows, width = 1024, 2048
    device, dtype = "cuda", torch.float8_e4m3fn
    row = torch.arange(rows, device=device, dtype=torch.int32)
    q = (torch.randn(rows, 6, 256, device=device) * 0.5).to(dtype)
    k, v = [(torch.randn(4096 // page, page, 1, 256, device=device) * 0.5).to(dtype)
            for _ in range(2)]
    idx = torch.arange(width, device=device, dtype=torch.int32)[None, :] + row[:, None] % 5
    counts = torch.full_like(row, width)
    cu = torch.arange(rows + 1, device=device, dtype=torch.int32)
    loc = cu[::rows].contiguous() if grouped else None
    unit = torch.ones((rows, 1), device=device)
    scale = (0.5 + (row % 4).float() / 2)[:, None]

    def run():
        return flash_attn_with_kvcache(
            q, k, v, cache_seqlens=counts, page_table=idx[:, None, :], cu_seqlens_q=cu,
            max_seqlen_q=1, max_seqlen_k=width, softmax_scale=1 / 16, causal=True,
            pack_gqa=True, q_descale=scale, k_descale=unit, v_descale=unit,
            qsa_query_loc=loc, return_softmax_lse=True,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse, *_ = run()
    # The same capture must also handle groups with a short first row.
    for length in (width, 13):
        counts[::5] = length
        idx[::5, length:] = -1
        scale.mul_(0.75)
        graph.replay()
        for i in (0, 1, 2, 3, 31, 511, rows - 1):
            ids = idx[i, :length if i % 5 == 0 else width].long()
            keys, values = (x.float().view(-1, 256)[ids] for x in (k, v))
            scores = q[i].float() @ keys.T * (scale[i] / 16)
            ref = scores.softmax(-1) @ values
            assert (out[i].float() - ref).norm() <= 0.04 * ref.norm()
            torch.testing.assert_close(lse[:, i], scores.logsumexp(-1), atol=0.04, rtol=0)


@pytest.mark.parametrize("pages,width", [(192, 256), (600, 512), (1088, 256), (128, 1024)])
def test_qsa_fp8_invalid_pair_slots(pages, width):
    from flash_attn_interface import flash_attn_with_kvcache

    rows = 1024
    device, dtype = "cuda", torch.float8_e4m3fn
    q = torch.zeros((rows, 6, 256), device=device).to(dtype)
    kv = torch.ones((pages, 64, 1, 256), device=device)
    kv[0, 0] = torch.nan
    k = v = kv.to(dtype)
    table = torch.full((rows, 1, 2048), -1, device=device, dtype=torch.int32)
    table[:, 0, :width] = torch.arange(1, width + 1, device=device)
    table[:, 0, 1] = -1
    counts = torch.full((rows,), width, device=device, dtype=torch.int32)
    cu = torch.arange(rows + 1, device=device, dtype=torch.int32)
    scale = torch.ones((rows, 1), device=device)
    out = flash_attn_with_kvcache(
        q, k, v, cache_seqlens=counts, page_table=table, cu_seqlens_q=cu,
        max_seqlen_q=1, max_seqlen_k=2048, softmax_scale=1 / 16, causal=True,
        pack_gqa=True, q_descale=scale, k_descale=scale, v_descale=scale,
    )
    torch.testing.assert_close(out, torch.ones_like(out), atol=0.01, rtol=0)


@pytest.mark.parametrize("context", [64, 8192])
def test_qsa_fp8_verify_interior_padding(context):
    torch.manual_seed(174)
    rows, queries = 48, 3
    device, dtype = "cuda", torch.float8_e4m3fn
    row = torch.arange(rows, dtype=torch.int32, device=device)
    req = row // queries
    slots = torch.arange(context, dtype=torch.int32, device=device).repeat(rows // queries, 1)
    lengths = torch.full_like(row, context - 1)
    blocks = torch.full((rows, 512), -1, device=device, dtype=torch.int32)
    blocks[:, 0], blocks[:, 2] = 0, 1
    tokens = torch.full((rows, 2051), -1, device=device, dtype=torch.int32)
    ids = torch.tensor([*range(8), *range(context - 4, context - 1)], device=device)
    tokens[:, :11] = ids
    k, v = [(torch.randn(context, 1, 256, device=device) * 0.5).to(dtype) for _ in range(2)]
    for gain in (1 / 16, 1e-35):
        q = torch.randn(rows, 6, 256, dtype=torch.bfloat16, device=device)
        if gain < 1e-30:
            q.zero_()
        scores = (q.float() @ k.float()[ids, 0].T) * gain
        ref = scores.softmax(-1) @ v.float()[ids, 0]
        for selectors, pos in ((blocks, lengths - 1), (tokens, None)):
            out = torch.ops.flash_attn_3.qsa_fp8_verify(
                q, k, v, selectors, row, req, lengths, slots, gain, pos, queries
            )
            assert (out.float() - ref).norm() <= 0.05 * ref.norm()


@pytest.mark.parametrize("batch,queries", [(1, 3), (8, 3), (1, 1), (8, 1), (16, 1), (24, 1)])
def test_qsa_fp8_verify_partial_suffix(batch, queries):
    torch.manual_seed(177)
    rows = batch * queries
    device = "cuda"
    q = torch.randn(rows, 6, 256, device=device, dtype=torch.bfloat16)
    k, v = [(torch.randn(1024, 1, 256, device=device) * 0.5).to(torch.float8_e4m3fn) for _ in range(2)]
    row = torch.arange(rows, device=device, dtype=torch.int32)
    lengths = 978 + row % 3
    slots = torch.arange(4096 if queries == 1 else 1024, device=device, dtype=torch.int32).repeat(batch, 1)
    blocks = torch.arange(512, device=device, dtype=torch.int32).expand(rows, -1)
    blocks = blocks.masked_fill(blocks >= lengths[:, None] // 4, -1)
    tokens = torch.arange(2051, device=device, dtype=torch.int32).expand(rows, -1)
    tokens = tokens.masked_fill(tokens >= lengths[:, None], -1)

    def run(indices, positions):
        args = (q, k, v, indices, row, row // queries, lengths, slots, 1 / 16, positions)
        if queries == 1:
            return torch.ops.flash_attn_3.qsa_fp8_paged(*args)
        return torch.ops.flash_attn_3.qsa_fp8_verify(*args, queries)

    assert torch.equal(run(blocks, lengths - 1), run(tokens, None))


@pytest.mark.parametrize("heads,page,rows,size", [
    (8, 64, 27, 8192), (12, 64, 42, 8192), (8, 64, 175, 8192),
    (3, 64, 519, 8192), (8, 64, 523, 8192), (12, 64, 519, 8192),
    (16, 64, 513, 8192), (32, 64, 517, 8192), (64, 64, 517, 8192),
    (12, 64, 4096, 8192), (16, 64, 4096, 8192), (32, 64, 4096, 8192), (64, 64, 4096, 8192),
    (12, 64, 516, 262144), (24, 64, 516, 262144),
    (24, 64, 256, 65536), (24, 64, 64, 65536),
    (16, 64, 3073, 5120), (32, 64, 3073, 5120), (64, 64, 3073, 5120),
    (24, 64, 197, 16384), (24, 64, 1027, 16384),
    (24, 64, 8193, 16384), (24, 64, 13943, 16384),
    (6, 64, 197, 16384), (6, 64, 2783, 16384), (6, 64, 8193, 16384),
    (6, 16, 8193, 16384), (24, 16, 8193, 16384), (24, 64, 2073, 8192),
    (6, 64, 1024, 9216), (6, 64, 1024, 33792), (6, 64, 8193, 4097 * 64),
])
def test_qsa_fp8_flat_prefix_replay(heads, page, rows, size):
    from flash_attn_interface import flash_attn_with_kvcache

    torch.manual_seed(139)
    device, dtype = "cuda", torch.float8_e4m3fn
    width = 2048 if rows == 1024 else 2051
    kv = KV_HEADS[heads]
    q = (torch.randn(rows, heads, 256, device=device) * 0.5).to(dtype)
    k, v = [(torch.randn(size // page, page, kv, 256, device=device) * 0.5).to(dtype)
            for _ in range(2)]
    cu = torch.arange(rows + 1, device=device, dtype=torch.int32)
    row, col = cu[:-1], torch.arange(width, device=device, dtype=torch.int32)
    counts = 2048 + row % (width - 2047)
    slots = col[None, :] + (col >= 1780) * (row[:, None] % 4096)
    q_scale, k_scale, v_scale = [torch.rand(rows, kv, device=device) + 0.5 for _ in range(3)]

    def run():
        return flash_attn_with_kvcache(
            q, k, v, cache_seqlens=counts, page_table=slots[:, None, :], cu_seqlens_q=cu,
            max_seqlen_q=1, max_seqlen_k=width, softmax_scale=1 / 16, causal=True,
            pack_gqa=True, q_descale=q_scale, k_descale=k_scale, v_descale=v_scale,
            return_softmax_lse=True,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out, lse, *_ = run()
    # Alternate shared lists and sliding windows without recapturing. One
    # interior mismatch, repeated slots and a short row must survive the probe.
    for shared in (True, False, True):
        if size == 5120:
            # Replay dense causal segments with row-specific Q scales.
            # Breaking just one physical slot or KV scale must cancel reuse.
            counts.copy_(row % 128 + 1)
            slots.copy_(col[None, :] + (row[:, None] // 128) * 192)
            k_scale.fill_(1)
            v_scale.fill_(0.75)
            if not shared:
                slots[2, 1] = 0
                slots[14, 4] = -1
                v_scale[15, 0] = 1.25
        elif shared:
            counts.copy_(2048 + row % (width - 2047))
            slots.copy_(col[None, :] + (col >= 1780) * (row[:, None] % 4096))
            slots[:, 33] = 32
            slots[2, 600] = 4097
            counts[6] = 13
            slots[11, 55] = -1
        elif size == 65536 and heads == 24:
            # Offset the common span in both directions. A hole and a
            # repeated slot must not drop any of the private occurrences.
            counts.copy_(2048 + row % 4)
            offsets = (row % 4) * 16
            offsets[::4] = 24
            slots.copy_(col[None, :] + 128 - offsets[:, None])
            slots[1, 3] = -1
            slots[3, 2040] = slots[3, 2041]
            slots[6, 512] = 4097
            slots[14, 2048] = 8193
            slots[16, 2024] = slots[16, 2023]
        elif size > 4096 * 64:
            # Alternate ordered and permuted groups with the same causal
            # lengths. Keep a partial group at the end of the captured grid.
            order = torch.where((row // 10) % 2 == 0, row % 10, 0)
            slots.copy_((col + 4 * order[:, None]) % 2048)
            counts.copy_(2048 + row % 4)
        elif size == 8192:
            counts.copy_(row % 1024 + 1)
            slots.copy_(col[None, :] + (row[:, None] // 1024) * 2048)
            slots[11, 3] = -1
        else:
            counts.fill_(width)
            slots.copy_(col[None, :] + row[:, None])
        q_scale.mul_(0.875)
        graph.replay()
        for i in (0, 2, 6, 11, 14, 15, 16, rows // 2, rows - 1):
            ids = slots[i, :int(counts[i])].long()
            ids = ids[ids >= 0]
            keys, values = (x.view(-1, kv, 256).float()[ids].transpose(0, 1) for x in (k, v))
            scores = q[i].float().view(kv, heads // kv, 256) @ keys.transpose(1, 2)
            scores *= (q_scale[i] * k_scale[i] / 16)[:, None, None]
            ref = (scores.softmax(-1) @ values) * v_scale[i, :, None, None]
            assert (out[i].float() - ref.reshape(heads, 256)).norm() <= 0.04 * ref.norm()
            torch.testing.assert_close(lse[:, i], scores.logsumexp(-1).flatten(), atol=0.04, rtol=0)


@pytest.mark.parametrize("heads,rows", [
    (6, 1), (6, 8), (6, 32), (6, 128),
    (16, 1), (16, 97), (32, 10), (32, 128), (64, 7), (64, 196),
    (24, 1), (24, 3), (24, 6), (24, 8), (24, 19), (24, 32), (24, 128),
])
@pytest.mark.parametrize("width", [512, 2048, 2051])
def test_qsa_fp8_paged_replay(heads, rows, width):
    """Exercise holes, repeated slots, per-head scales and live request metadata."""
    torch.manual_seed(113)
    dev = "cuda"
    kv = KV_HEADS[heads]
    q = torch.randn(rows, heads, 256, device=dev, dtype=torch.bfloat16)
    if kv > 1:
        q[:, heads // 2 :] *= 0.125
    capacity = 512 if rows > 32 else 256
    k, v = [(torch.randn(capacity, kv, 256, device=dev) / 2).to(torch.float8_e4m3fn) for _ in range(2)]
    for tensor in (k, v):
        tensor[0].view(torch.uint8).fill_(127)
    rows_to_batch = torch.arange(rows, device=dev, dtype=torch.int32) % min(rows, 2)
    req = torch.arange(min(rows, 2), device=dev, dtype=torch.int32)
    lengths = torch.full_like(req, 127)
    slots = torch.arange(2 * 137, device=dev, dtype=torch.int32).reshape(2, 137)[:, :128] % 251 + 1
    selectors = torch.full((rows, width), -1, device=dev, dtype=torch.int32)
    pos = torch.full((rows,), 126, device=dev, dtype=torch.int32) if width == 512 else None
    selectors[:, [0, 2, 3, 4, 5]] = torch.tensor([1, 1, 3, 2048, 2], dtype=torch.int32, device=dev)

    def run():
        return torch.ops.flash_attn_3.qsa_fp8_paged(q, k, v, selectors, rows_to_batch, req, lengths, slots, 1 / 16, pos)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for replay in range(3):
        if replay == 1:
            req.copy_(req.flip(0))
            lengths[0] = 13
            slots[:, 3] = -1
            slots[:, 11] = capacity
            if rows > 1:
                rows_to_batch[-1] = -1
            selectors[:, -1] = 2
        if replay == 2:
            req.fill_(2)
        graph.replay()
        logical = selectors.long()
        if pos is not None:
            col = torch.arange(4, device=dev)
            logical = torch.where(logical[..., None] < 0, -1, logical[..., None] * 4 + col).flatten(1)
            tail = 2048 if replay else 24
            logical = torch.nn.functional.pad(logical, (0, 3), value=-1)
            logical[:, tail : tail + 3] = torch.arange(124, 127, device=dev)
        batch = rows_to_batch.clamp_min(0).long()
        request = req[batch].long()
        ids = slots[request.clamp_max(1)[:, None], logical.clamp(0, 127)]
        valid = ((logical >= 0) & (logical < lengths[batch, None]) & (ids > 0) & (ids < capacity)
                 & (rows_to_batch[:, None] >= 0) & (request[:, None] < 2))
        # Include padded rows and check every live selector, even after holes.
        for i in range(rows):
            selected = ids[i, valid[i]].long()
            if not selected.numel():
                assert torch.count_nonzero(out[i]) == 0
                continue
            kk, vv = (x.float()[selected].transpose(0, 1) for x in (k, v))
            scores = q[i].float().view(kv, -1, 256) @ kk.transpose(1, 2)
            expected = ((scores / 16).softmax(-1) @ vv).reshape(heads, 256)
            assert (out[i].float() - expected).norm() < 0.055 * expected.norm()


@pytest.mark.parametrize("heads,kv", [(6, 1), (24, 2)])
def test_qsa_fp8_paged_scatter_replay(heads, kv):
    """Switch gather paths in one graph, keeping duplicates and interior holes."""
    torch.manual_seed(719)
    dev = "cuda"
    rows, width, context = 252, 2048, 8192
    q = torch.randn(rows, heads, 256, dtype=torch.bfloat16, device=dev)
    k, v = [(torch.randn(65536 + context, kv, 256, device=dev) / 2).to(torch.float8_e4m3fn)
            for _ in range(2)]
    row = torch.arange(rows, dtype=torch.int32, device=dev)
    length = torch.full_like(row, context)
    ids = torch.randint(context, (rows, width), dtype=torch.int32, device=dev)
    ids[:, :5] = torch.tensor([0, 65, -1, 0, 129], dtype=torch.int32, device=dev)
    local = torch.arange(context, dtype=torch.int32, device=dev)
    table = local.repeat(rows, 1)

    def run():
        return torch.ops.flash_attn_3.qsa_fp8_paged(q, k, v, ids, row, row, length, table, 1 / 16)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for delta in (0, 65536, 0):
        table.copy_(local + ((local // 64) % 3 == 2).int() * delta)
        graph.replay()
        for i in (0, rows // 2, rows - 1):
            slots = table[i, ids[i, ids[i] >= 0].long()].long()
            kk, vv = (x.view(torch.uint8)[slots].view(x.dtype).float().transpose(0, 1) for x in (k, v))
            scores = q[i].float().view(kv, -1, 256) @ kk.transpose(1, 2)
            ref = ((scores / 16).softmax(-1) @ vv).reshape(heads, 256)
            assert (out[i].float() - ref).norm() < 0.055 * ref.norm()


@pytest.mark.parametrize("heads,rows,capacity", [(6, 218, 1792), (24, 436, 1792), (24, 1658, 2816)])
def test_qsa_fp8_nested_replay(heads, rows, capacity):
    from flash_attn_interface import flash_attn_with_kvcache

    dev, fp = "cuda", torch.float8_e4m3fn
    kv = KV_HEADS[heads]
    q = torch.zeros(rows, heads, 256, device=dev).to(fp)
    k = torch.zeros(capacity, kv, 256, device=dev).to(fp)
    v = torch.arange(capacity, device=dev).float().remainder(8)[:, None, None].expand(-1, kv, 256).to(fp).contiguous()
    unit = torch.ones(rows, kv, device=dev)
    cu = torch.arange(rows + 1, device=dev, dtype=torch.int32)
    counts = 111 + cu[:-1] % 18
    ids = torch.arange(2051, device=dev, dtype=torch.int32).expand(rows, -1).clone()

    def run():
        return flash_attn_with_kvcache(
            q, k.view(-1, 64, kv, 256), v.view(-1, 64, kv, 256),
            cache_seqlens=counts, page_table=ids[:, None, :], cu_seqlens_q=cu,
            max_seqlen_q=1, max_seqlen_k=2051, softmax_scale=1 / 16, causal=True,
            num_splits=1, pack_gqa=True, q_descale=unit, k_descale=unit, v_descale=unit,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for replay in range(3):
        if replay == 1:
            ids[::3, :3] = torch.tensor([7, -1, 7], dtype=torch.int32, device=dev)
            counts[0] = 0
        if replay == 2:
            counts.fill_(2051)
            counts[-1] = 2049
        graph.replay()
        valid = (torch.arange(2051, device=dev)[None, :] < counts[:, None]) & (ids >= 0) & (ids < capacity)
        expected = ((ids % 8) * valid).sum(1) / valid.sum(1).clamp_min(1)
        torch.testing.assert_close(out.float(), expected[:, None, None].expand_as(out), atol=0.016, rtol=0)


@pytest.mark.parametrize("heads,context", [(24, 3584), (24, 8192), (6, 8192)])
def test_qsa_fp8_paged_prefix_replay(heads, context):
    """Replay nested groups, a partial prefix and a group without a common slot."""
    dev = "cuda"
    rows, kv = 1031 if context < 4096 else 200, 1 if heads == 6 else 2
    q = torch.zeros(rows, heads, 256, device=dev, dtype=torch.bfloat16)
    k = torch.zeros(context, kv, 256, device=dev).to(torch.float8_e4m3fn)
    slots = torch.arange(context, device=dev, dtype=torch.int32).flip(0)[None, :]
    v = (slots[0] % 7).float()[:, None, None].expand(-1, kv, 256).to(k.dtype).contiguous()
    row = torch.zeros(rows, device=dev, dtype=torch.int32)
    req = row[:1]
    length = torch.full_like(req, context)
    col = torch.arange(2051, device=dev, dtype=torch.int32)[None, :]
    shift = torch.arange(rows, device=dev, dtype=torch.int32)[:, None]
    ids = torch.where(col < 181 + shift % 17, col, -1)

    def run():
        return torch.ops.flash_attn_3.qsa_fp8_paged(q, k, v, ids, row, req, length, slots, 1 / 16)

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = run()
    for replay in range(3):
        if replay == 1:
            ids.copy_(torch.where(col < 1780, col, (col + shift) % context))
        if replay == 2:
            ids.copy_((col + shift) % context)
            ids[0].fill_(-1)
            ids[1, 0] = ids[1, 2]
        graph.replay()
        valid = ids >= 0
        expected = ((ids % 7) * valid).sum(1) / valid.sum(1).clamp_min(1)
        torch.testing.assert_close(out.float(), expected[:, None, None].expand_as(out), atol=0.016, rtol=0)
