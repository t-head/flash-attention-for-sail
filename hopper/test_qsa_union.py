# Copyright (c) 2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="QSA requires a CUDA-compatible device")


@torch.no_grad()
def test_qsa_short_table_fallback():
    from flash_attn_interface import flash_attn_with_kvcache

    torch.manual_seed(0)
    device = "cuda"
    rows, heads, width = 4096, 8, 19
    q = torch.randn(rows, heads, 256, device=device, dtype=torch.bfloat16)
    k = torch.randn(16, 16, 1, 256, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    starts = (torch.arange(rows, device=device)[:, None] % 4
              + torch.arange(5, device=device)[None, :]) * 4
    table = (starts[..., None] + torch.arange(4, device=device)).reshape(rows, -1)[:, :width].contiguous().int()
    counts = (torch.arange(rows, device=device) % 20).int()
    table[17, 4:8] = table[17, :4]
    table[41, 0] = 127
    counts[99] = width + 13
    cu_q = torch.arange(rows + 1, device=device, dtype=torch.int32)

    def forward(loc=None, splits=0):
        return flash_attn_with_kvcache(
            q, k, v, page_table=table[:, None, :], cache_seqlens=counts,
            cu_seqlens_q=cu_q, max_seqlen_q=1, causal=True, pack_gqa=True,
            num_splits=splits, return_softmax_lse=True, qsa_query_loc=loc,
        )

    native = forward()
    locations = torch.tensor([0, 5, 5, 31, rows], device=device, dtype=torch.int32)
    grouped = forward(locations)
    kk, vv = k.flatten(0, 1)[table.long()], v.flatten(0, 1)[table.long()]
    kk = kk[:, :, 0].unsqueeze(1)
    vv = vv[:, :, 0].unsqueeze(1)
    valid = torch.arange(width, device=device)[None, None, :] < counts[:, None, None]

    def oracle(dtype):
        scores = torch.matmul(q.to(dtype).unsqueeze(2), kk.to(dtype).transpose(-2, -1)).squeeze(2) / 16
        scores = scores.masked_fill(~valid, -torch.inf)
        probabilities = torch.nan_to_num(torch.softmax(scores, dim=-1))
        return torch.matmul(probabilities.unsqueeze(2), vv.to(dtype)).squeeze(2)

    reference, baseline = oracle(torch.float32), oracle(torch.bfloat16).float()
    rounding = (baseline - reference).abs()
    for result in (native, grouped):
        error = (result[0].float() - reference).abs()
        assert error.max() <= 2 * rounding.max() + 1e-5
        assert error.mean() <= 2 * rounding.mean() + 1e-6
        assert torch.count_nonzero(result[0][counts == 0]) == 0
        assert torch.isneginf(result[1][:, counts == 0]).all()
    torch.testing.assert_close(grouped[1], native[1], rtol=1e-5, atol=1e-4)
    assert torch.equal(grouped[0][17], native[0][17])
    assert torch.equal(grouped[0][41], native[0][41])

    malformed = torch.tensor([0, 31, 5, rows], device=device, dtype=torch.int32)
    rejected = forward(malformed)
    assert torch.equal(rejected[0], native[0])
    assert torch.equal(rejected[1], native[1])
    split_native, split_opt_in = forward(splits=2), forward(locations, splits=2)
    assert torch.equal(split_native[0], split_opt_in[0])
    assert torch.equal(split_native[1], split_opt_in[1])


@torch.no_grad()
def test_qsa_union_overlap_graph():
    from flash_attn_interface import flash_attn_with_kvcache

    torch.manual_seed(0)
    rows, heads, width = 4096, 16, 128
    q = torch.randn(rows, heads, 256, device="cuda", dtype=torch.bfloat16)
    native_q = torch.empty(rows, heads + 1, 256, device="cuda", dtype=q.dtype)[:, :heads]
    native_q.copy_(q)
    k = torch.randn(256, 16, 1, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.empty(rows, 1, width, device="cuda", dtype=torch.int32)
    counts = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    locations = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    inputs = dict(q=q, k_cache=k, v_cache=v, page_table=table, cache_seqlens=counts,
                  cu_seqlens_q=torch.arange(rows + 1, device="cuda", dtype=torch.int32),
                  max_seqlen_q=1, causal=True, pack_gqa=True, num_splits=1, return_softmax_lse=True)

    def select(shared):
        private = width // 4 - shared
        ids = (torch.arange(rows, device="cuda")[:, None] * private
               + torch.arange(private, device="cuda")[None, :]) % (1024 - shared)
        blocks = torch.cat((torch.arange(shared, device="cuda").expand(rows, -1), shared + ids), dim=1)
        table.copy_((blocks[..., None] * 4 + torch.arange(4, device="cuda")).reshape_as(table).int())

    select(width // 4)
    flash_attn_with_kvcache(**inputs, qsa_query_loc=locations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flash_attn_with_kvcache(**inputs, qsa_query_loc=locations)

    def check():
        graph.replay()
        native = flash_attn_with_kvcache(**dict(inputs, q=native_q))
        torch.testing.assert_close(captured[0], native[0], atol=2e-2, rtol=8e-3)
        torch.testing.assert_close(captured[1], native[1], atol=1e-3, rtol=1e-4)
        assert torch.isfinite(captured[0]).all() and torch.isfinite(captured[1]).all()

    for overlap in (100, 90, 75, 50, 25, 0):
        select((width // 4) * overlap // 100)
        check()
    select(24)
    counts.fill_(100)
    counts[::4] = 96
    check()
    counts.fill_(width - 1)
    check()
    counts.fill_(width)
    select(width // 4)
    check()
    locations[0] = 1
    graph.replay()
    native = flash_attn_with_kvcache(**dict(inputs, q=native_q))
    assert torch.equal(captured[0], native[0]) and torch.equal(captured[1], native[1])
    locations[0] = 0
    check()


@pytest.mark.parametrize("width", [2048, 2049, 2050, 2051])
@torch.no_grad()
def test_device_qsa_query_loc_replay(width):
    from flash_attn_interface import flash_attn_with_kvcache

    torch.manual_seed(0)
    rows, heads, capacity = 512, 12, 16384
    q = torch.randn(rows, heads, 256, device="cuda", dtype=torch.bfloat16)
    native_q = torch.empty(rows, heads + 1, 256, device="cuda", dtype=q.dtype)[:, :heads]
    native_q.copy_(q)
    k = torch.randn(capacity // 16, 16, 1, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.empty(rows, 1, width, device="cuda", dtype=torch.int32)
    counts = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    locations = torch.tensor([0, 31, 31, rows], device="cuda", dtype=torch.int32)
    inputs = dict(q=q, k_cache=k, v_cache=v, page_table=table, cache_seqlens=counts,
                  cu_seqlens_q=torch.arange(rows + 1, device="cuda", dtype=torch.int32),
                  max_seqlen_q=1, causal=True, pack_gqa=True, num_splits=1, return_softmax_lse=True)
    position = torch.arange(width, device="cuda")[None, :]
    row = torch.arange(rows, device="cuda")[:, None]

    def select(mode):
        locations.copy_(torch.tensor([0, 31, 31, rows], device="cuda", dtype=torch.int32))
        counts.fill_(width)
        if mode == "permuted":
            blocks = width // 4
            ids = ((torch.arange(blocks, device="cuda")[None, :] + row * 17) % blocks)
            values = (ids[..., None] * 4 + torch.arange(4, device="cuda")).reshape(rows, -1)
            values = torch.cat((values, position[:, blocks * 4:].expand(rows, -1)), dim=1)
        else:
            shared = width * 85 // 100 if mode == "partial" else (0 if mode == "fallback" else width)
            suffix = shared + ((row * 512 + position - shared) % (capacity - shared))
            values = torch.where(position < shared, position, suffix)
        table.copy_(values.reshape_as(table).int())
        if mode == "invalid":
            locations[1] = rows + 1
        elif mode == "duplicate":
            table[:, :, 4:8].copy_(table[:, :, :4])
        elif mode == "counts":
            counts[::7] = 0
            counts[1::7] = width - 1

    select("full")
    for _ in range(3):
        flash_attn_with_kvcache(**inputs, qsa_query_loc=locations)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flash_attn_with_kvcache(**inputs, qsa_query_loc=locations)
    for mode in ("full", "partial", "permuted", "fallback", "invalid", "duplicate", "counts", "full"):
        select(mode)
        graph.replay()
        native = flash_attn_with_kvcache(**dict(inputs, q=native_q))
        torch.testing.assert_close(captured[0], native[0], atol=2e-2, rtol=8e-3)
        torch.testing.assert_close(captured[1], native[1], atol=1e-3, rtol=1e-4)
        assert torch.isfinite(captured[0]).all() and not torch.isnan(captured[1]).any()
        if mode == "invalid":
            assert torch.equal(captured[0], native[0]) and torch.equal(captured[1], native[1])
        if mode == "counts":
            assert torch.count_nonzero(captured[0][counts == 0]) == 0
            assert torch.isneginf(captured[1][:, counts == 0]).all()


def qwen38_inputs(rows=512, heads=12, kv_heads=1, width=2048, page=16,
                  dtype=torch.bfloat16, padded=False, lengths=None, cache=None):
    torch.manual_seed(38)
    capacity = max(width * (4 if padded else 128), rows * 4)
    pages = (capacity + page - 1) // page
    q = torch.randn(rows, heads, 256, device="cuda", dtype=dtype)
    native_q = torch.empty(rows, heads + 1, 256, device="cuda", dtype=dtype)[:, :heads]
    native_q.copy_(q)
    if padded:
        k = torch.randn(pages, page + 8, kv_heads + 1, 264, device="cuda", dtype=dtype)[:, :page, :kv_heads, :256]
        v = torch.randn(pages, page + 16, kv_heads + 2, 272, device="cuda", dtype=dtype)[:, :page, :kv_heads, :256]
    else:
        k = torch.randn(pages, page, kv_heads, 256, device="cuda", dtype=dtype)
        v = torch.randn_like(k)
    table = torch.arange(width, device="cuda", dtype=torch.int32).expand(rows, 1, -1).contiguous()
    if lengths is None:
        cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
        counts = torch.full((rows,), width, device="cuda", dtype=torch.int32)
        maximum = 1
    else:
        assert sum(lengths) == rows
        cu = torch.tensor([0] + list(__import__("itertools").accumulate(lengths)), device="cuda", dtype=torch.int32)
        counts = torch.tensor(cache if cache is not None else [width] * len(lengths), device="cuda", dtype=torch.int32)
        maximum = max(lengths)
    return dict(q=q, _native_q=native_q, k_cache=k, v_cache=v, page_table=table, cache_seqlens=counts,
                cu_seqlens_q=cu, max_seqlen_q=maximum, causal=True,
                num_splits=0, pack_gqa=None, return_softmax_lse=True)


def qwen38_select(inputs, mode="prefix", overlap=100):
    table = inputs["page_table"]
    rows, _, width = table.shape
    capacity = inputs["k_cache"].shape[0] * inputs["k_cache"].shape[1]
    row = torch.arange(rows, device="cuda")[:, None]
    position = torch.arange(width, device="cuda")[None, :]
    shared = width * overlap // 100
    private = width - shared
    values = torch.where(position < shared, position,
                         shared + (row * max(1, private) + position - shared) % (capacity - shared))
    if mode == "permuted":
        values = values.gather(1, (position + row * 17) % width)
    elif mode == "suffix":
        values = values.roll(private, 1)
    elif mode == "scattered":
        permutation = torch.randperm(width, device="cuda")
        values = values[:, permutation]
    elif mode == "independent":
        values = (row // 256) * width + position
    table.copy_(values.reshape_as(table).int())


def qwen38_forward(inputs, native=False, loc=None):
    from flash_attn_interface import flash_attn_with_kvcache

    options = dict(inputs)
    native_q = options.pop("_native_q")
    if native:
        options.update(q=native_q, num_splits=1, pack_gqa=True)
    elif loc is not None:
        options["qsa_query_loc"] = loc
    return flash_attn_with_kvcache(**options)


def qwen38_check(inputs, actual, reference=True):
    native = qwen38_forward(inputs, native=True)
    torch.testing.assert_close(actual[0], native[0], atol=2e-2, rtol=8e-3)
    torch.testing.assert_close(actual[1], native[1], atol=1e-3, rtol=1e-4)
    assert torch.isfinite(actual[0]).all() and not torch.isnan(actual[1]).any()
    if reference:
        from test_qsa_cases import sparse_attention_ref

        ref, pt, lse = sparse_attention_ref(inputs["q"], inputs["k_cache"], inputs["v_cache"],
                                          inputs["page_table"][:, 0], inputs["cu_seqlens_q"],
                                          inputs["cache_seqlens"], return_lse=True)
        diff, rounding = (actual[0].float() - ref.float()).abs(), (pt.float() - ref.float()).abs()
        assert diff.max() <= 2 * rounding.max() + 1e-5
        assert diff.mean() <= 2 * rounding.mean() + 1e-6
        torch.testing.assert_close(actual[1], lse, atol=1e-3, rtol=1e-4)
    return native


@pytest.mark.parametrize("heads,kv_heads", [(48, 4), (24, 2), (12, 1), (12, 2), (6, 1),
                                            (6, 2), (3, 1), (16, 1), (16, 2), (8, 1), (2, 2)])
@torch.no_grad()
def test_qwen38_default_entry_and_tp(heads, kv_heads):
    inputs = qwen38_inputs(rows=256, heads=heads, kv_heads=kv_heads, width=128)
    actual = qwen38_forward(inputs)
    qwen38_check(inputs, actual)
    locations = torch.tensor([0, 256], device="cuda", dtype=torch.int32)
    grouped = qwen38_forward(inputs, loc=locations)
    torch.testing.assert_close(grouped[0], actual[0], atol=2e-2, rtol=8e-3)
    torch.testing.assert_close(grouped[1], actual[1], atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("width", [64, 128, 512, 1024, 2048, 2049, 2050, 2051, 4096, 8192])
@torch.no_grad()
def test_qwen38_topk_and_short_prefill(width):
    inputs = qwen38_inputs(rows=64, width=width)
    qwen38_check(inputs, qwen38_forward(inputs))
    inputs = qwen38_inputs(rows=64, width=width)
    locations = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    qwen38_check(inputs, qwen38_forward(inputs, loc=locations))


@pytest.mark.parametrize("rows,heads,kv_heads", [(32768, 12, 1), (32768, 24, 2),
                                                (65536, 12, 1), (65536, 24, 2), (131072, 48, 4)])
@torch.no_grad()
def test_qwen38_long_prefill_workspace(rows, heads, kv_heads):
    inputs = qwen38_inputs(rows=rows, heads=heads, kv_heads=kv_heads)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    actual = qwen38_forward(inputs)
    torch.cuda.synchronize()
    output_bytes = rows * heads * 516
    workspace_peak = torch.cuda.max_memory_allocated() - before - output_bytes
    assert workspace_peak <= (512 << 20)
    qwen38_check(inputs, actual, reference=False)


@torch.no_grad()
def test_qwen38_strided_query_preserves_auto_splits(monkeypatch):
    import flash_attn_interface as interface

    forward = interface._flash_attn_forward
    splits = []

    def capture_splits(*args, **kwargs):
        result = forward(*args, **kwargs)
        splits.append(result[2].shape[0] if result[2].numel() else 1)
        return result

    monkeypatch.setattr(interface, "_flash_attn_forward", capture_splits)
    inputs = qwen38_inputs(rows=64, heads=24, width=2048)
    inputs["q"] = inputs.pop("_native_q")
    actual = interface.flash_attn_with_kvcache(**inputs)
    expected = interface.flash_attn_with_kvcache(**dict(inputs, num_splits=4, pack_gqa=True))
    assert splits == [4, 4]
    torch.testing.assert_close(actual[0], expected[0], atol=2e-2, rtol=8e-3)
    torch.testing.assert_close(actual[1], expected[1], atol=1e-3, rtol=1e-4)


@torch.no_grad()
def test_qwen38_large_query_location_grid():
    rows = 65536
    inputs = qwen38_inputs(rows=rows, heads=3, width=128)
    locations = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    qwen38_forward(inputs, loc=locations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = qwen38_forward(inputs, loc=locations)
    for _ in range(2):
        graph.replay()
        qwen38_check(inputs, actual, reference=False)


@pytest.mark.parametrize("mode,overlap", [(mode, overlap) for mode in
                                          ("prefix", "permuted", "suffix", "scattered")
                                          for overlap in (100, 85, 70)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@torch.no_grad()
def test_qwen38_unordered_shared_sets(mode, overlap, dtype):
    inputs = qwen38_inputs(rows=256, width=2051, dtype=dtype)
    qwen38_select(inputs, mode, overlap)
    qwen38_check(inputs, qwen38_forward(inputs))


@torch.no_grad()
def test_qwen38_zero_overlap_fallback():
    inputs = qwen38_inputs(rows=256, width=2048)
    qwen38_select(inputs, "prefix", 0)
    actual = qwen38_forward(inputs)
    native = qwen38_check(inputs, actual)
    assert torch.equal(actual[0], native[0]) and torch.equal(actual[1], native[1])


@torch.no_grad()
def test_qwen38_duplicate_shared_token_rejected():
    inputs = qwen38_inputs(rows=256, width=512)
    qwen38_select(inputs, "permuted")
    inputs["page_table"][1, 0, 1] = inputs["page_table"][1, 0, 0]
    actual = qwen38_forward(inputs)
    native = qwen38_check(inputs, actual)
    assert torch.equal(actual[0], native[0]) and torch.equal(actual[1], native[1])


@pytest.mark.parametrize("cache", [2048, 16384, 131072])
@torch.no_grad()
def test_qwen38_standard_varlen_causal_ramp(cache):
    inputs = qwen38_inputs(rows=16384, lengths=[16384], cache=[cache])
    qwen38_check(inputs, qwen38_forward(inputs))


@torch.no_grad()
def test_qwen38_standard_varlen_multiple_requests():
    inputs = qwen38_inputs(rows=1024, lengths=[31, 1, 256, 736], cache=[64, 0, 2051, 512], width=2051)
    qwen38_select(inputs, "suffix", 85)
    qwen38_check(inputs, qwen38_forward(inputs))
    qwen38_check(inputs, qwen38_forward(inputs, loc=inputs["cu_seqlens_q"]))


@pytest.mark.parametrize("prefill,decodes", [(8192, 512), (2048, 600)])
@torch.no_grad()
def test_qwen38_pnd_mixed_batch(prefill, decodes):
    rows = prefill + decodes
    inputs = qwen38_inputs(rows=rows)
    loc = torch.cat((torch.tensor([0], device="cuda", dtype=torch.int32),
                     torch.arange(prefill, rows + 1, device="cuda", dtype=torch.int32)))
    inputs["page_table"][prefill:] = (torch.arange(decodes, device="cuda")[:, None, None] * 2048
                                    + torch.arange(2048, device="cuda")[None, None, :]) % 262144
    qwen38_check(inputs, qwen38_forward(inputs, loc=loc), reference=False)


@pytest.mark.parametrize("page", [1, 16, 64, 128, 544])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize("width", [4096, 8192])
@torch.no_grad()
def test_qwen38_padded_kv_pages(page, dtype, width):
    inputs = qwen38_inputs(rows=64, width=width, page=page, padded=True, dtype=dtype)
    qwen38_check(inputs, qwen38_forward(inputs))


@torch.no_grad()
def test_qwen38_single_graph_dynamic_routes():
    inputs = qwen38_inputs(rows=512, width=2051)
    locations = torch.tensor([0, 512], device="cuda", dtype=torch.int32)
    qwen38_forward(inputs, loc=locations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = qwen38_forward(inputs, loc=locations)
    for mode, overlap in [("prefix", 100), ("permuted", 100), ("suffix", 85), ("scattered", 90),
                          ("prefix", 0), ("duplicate", 100), ("invalid", 100), ("prefix", 100)]:
        qwen38_select(inputs, "prefix" if mode in ("duplicate", "invalid") else mode, overlap)
        locations[0] = 1 if mode == "invalid" else 0
        if mode == "duplicate":
            inputs["page_table"][:, :, 1] = inputs["page_table"][:, :, 0]
        graph.replay()
        qwen38_check(inputs, captured, reference=False)


@torch.no_grad()
def test_qwen38_kv_slot_exhaustion():
    inputs = qwen38_inputs(rows=32768, heads=3, width=8192)
    qwen38_select(inputs, "independent")
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)


@pytest.mark.parametrize("rows,heads,kv_heads,width", [
    (8192, 8, 1, 2051), (8192, 16, 2, 2051), (6144, 12, 1, 2051), (8192, 16, 1, 2051),
    (4096, 8, 1, 2051), (4096, 12, 1, 2051), (4096, 16, 1, 2051), (4096, 8, 1, 1027),
    (4096, 8, 1, 515), (8192, 8, 1, 515), (8192, 12, 1, 515), (8192, 16, 1, 1027),
    # Narrow and irregular selections must still use the existing routes.
    (4096, 1, 1, 1027), (4160, 6, 2, 2051), (8192, 6, 1, 1027),
    (4096, 17, 1, 2051), (4096, 32, 1, 1027),
    # The same selection may be stored in a wider, padded table.
    (5184, 8, 1, 2052), (6144, 24, 2, 4096), (4160, 16, 1, 8192),
    # Odd row counts can shift the aligned bitmap start by one int.
    (4353, 16, 1, 2051), (8191, 12, 1, 2051),
    # Odd counts of 64-key tiles require padding between 16-bit mask rows.
    (5184, 8, 1, 2051), (4160, 12, 1, 2051), (5120, 16, 1, 1027),
])
@torch.no_grad()
def test_qsa_paged_csa_mask(rows, heads, kv_heads, width):
    """Check gapped four-token selections and the fallback after a repeated block."""
    page = 1 if rows % 16 else 16
    inputs = qwen38_inputs(rows=rows, heads=heads, kv_heads=kv_heads, width=width, page=page)
    for name in ("k_cache", "v_cache"):
        inputs[name] = inputs[name][:rows // page]
    table = inputs["page_table"][:, 0]
    visible = inputs["cu_seqlens_q"][1:, None]
    blocks = visible // 4
    budget = min(width - 3, 2048)
    used = blocks.clamp_max(budget // 4) * 4
    cols = torch.arange(table.shape[1], device="cuda", dtype=torch.int32)[None, :]
    # The complete blocks rotate between queries. The last 0-3 tokens belong
    # to a partial causal block and must keep their physical token IDs.
    ids = (cols // 4 + visible * 17) % blocks.clamp_min(1)
    ids = torch.where(visible <= budget, cols // 4, ids)
    count = used + visible % 4
    tokens = torch.where(cols < used, ids * 4 + cols % 4, blocks * 4 + cols - used)
    table.copy_(tokens.masked_fill(cols >= count, 0))
    inputs["cache_seqlens"].copy_(count[:, 0])
    inputs.update(num_splits=1, pack_gqa=True)
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)
    table[-9, 4:8].copy_(table[-9, :4])
    # Repeat a block across two 256-token iterations of the bitmap check.
    table[-8, 256:260].copy_(table[-8, :4])
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)

    # Reuse the same graph for irregular keys, a duplicate, a common
    # prefix and complete four-token blocks. Cross both 32- and 64-bit edges.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = qwen38_forward(inputs)
    if rows % 4 == 0 and budget == 2048:
        # Keep the block structure while excluding the last physical key.
        table.copy_(tokens.masked_fill(cols >= count, 0))
        table[-1, :budget] = cols[0, :budget]
        tail = inputs["v_cache"][-1, -1]
        saved = tail.clone()
        tail.fill_(float("nan"))
        graph.replay()
        qwen38_check(inputs, output, reference=False)
        tail.copy_(saved)
    spaced = (visible - 1) - 2 * cols
    sizes = ((visible + 1) // 2).clamp_max(budget)
    table.copy_(spaced.masked_fill(cols >= sizes, 0))
    inputs["cache_seqlens"].copy_(sizes[:, 0])
    graph.replay()
    qwen38_check(inputs, output, reference=False)
    # No earlier query can address the last physical token. Exclude it
    # from the last row too, then check that a masked NaN cannot leak.
    tail = inputs["v_cache"][-1, -1]
    saved = tail.clone()
    table[-1, 0] = 0
    tail.fill_(float("nan"))
    graph.replay()
    qwen38_check(inputs, output, reference=False)
    tail.copy_(saved)
    table[-1, 0] = rows - 1
    table[-3, 64] = table[-3, 31]
    graph.replay()
    qwen38_check(inputs, output, reference=False)

    # Same capacity, fewer live keys. Replay must use the current prefixes.
    inputs["cache_seqlens"].clamp_max_(128)
    graph.replay()
    qwen38_check(inputs, output, reference=False)

    inputs["cache_seqlens"].copy_(count[:, 0])
    table.copy_(tokens.masked_fill(cols >= count, 0))
    table[budget + 3:, :budget] = cols[:, :budget]
    graph.replay()
    qwen38_check(inputs, output, reference=False)
    table.copy_(tokens.masked_fill(cols >= count, 0))
    graph.replay()
    qwen38_check(inputs, output, reference=False)


@torch.no_grad()
def test_qsa_union_mixed_prefix_and_set_chunks():
    """A subtile scanning one chunk must not corrupt another chunk's key set."""
    rows, width = 4096, 1027
    inputs = qwen38_inputs(rows=rows, heads=12, kv_heads=1, width=width)
    for name in ("k_cache", "v_cache"):
        inputs[name] = inputs[name][:rows // 16]
    row = inputs["cu_seqlens_q"][:-1, None]
    inputs["cache_seqlens"].copy_((row[:, 0] + 1).clamp_max(128))
    # Dense prefixes surround two 256-row chunks with partially shared keys.
    # Keep both end rows intact and vary the four-token gap in between.
    col = torch.arange(128, device="cuda", dtype=torch.int32)[None, :]
    gap = 24 + 4 * ((row // 4) % 2)
    change = (row >= 2048) & (row < 2560) & (row % 256 > 0) & (row % 256 < 255)
    inputs["page_table"][:, 0, :128] = torch.where(change & (col >= gap), col + 4, col)
    inputs.update(num_splits=1, pack_gqa=True)
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)


def group4_prefix_select(inputs):
    table = inputs["page_table"]
    rows, _, width = table.shape
    capacity = inputs["k_cache"].shape[0] * inputs["k_cache"].shape[1]
    for start in range(0, rows, 4):
        lead = (torch.randperm(width, device="cuda") + start // 4 * width) % capacity
        table[start:start + 4, 0] = lead.int()
    if inputs["max_seqlen_q"] == 1:
        lengths = torch.tensor([width - 7, width, max(16, width - 63), width - 2], device="cuda", dtype=torch.int32)
        inputs["cache_seqlens"].copy_(lengths.repeat((rows + 3) // 4)[:rows])


@pytest.mark.parametrize("heads,kv_heads", [(64, 4), (32, 2), (16, 1), (8, 1),
                                            (24, 2), (12, 1), (6, 1), (3, 1), (32, 1), (1, 1)])
@pytest.mark.parametrize("width", [128, 2051])
@torch.no_grad()
def test_group4_prefix_opforge_topologies(heads, kv_heads, width):
    inputs = qwen38_inputs(rows=128, heads=heads, kv_heads=kv_heads, width=width)
    group4_prefix_select(inputs)
    qwen38_check(inputs, qwen38_forward(inputs))
    inputs["page_table"][2::4, 0, 7] = inputs["page_table"][2::4, 0, 8]
    qwen38_check(inputs, qwen38_forward(inputs))


@torch.no_grad()
def test_group4_prefix_request_boundaries():
    inputs = qwen38_inputs(rows=512, heads=64, kv_heads=4, width=128,
                           lengths=[1, 255, 2, 254], cache=[128, 512, 128, 512])
    group4_prefix_select(inputs)
    qwen38_check(inputs, qwen38_forward(inputs))
    qwen38_check(inputs, qwen38_forward(inputs, loc=inputs["cu_seqlens_q"]))
    locations = torch.tensor([0, 257, 259, 512], device="cuda", dtype=torch.int32)
    qwen38_check(inputs, qwen38_forward(inputs, loc=locations))


@torch.no_grad()
def test_group4_prefix_graph_tier_switching():
    inputs = qwen38_inputs(rows=768, heads=24, kv_heads=2, width=128)
    locations = torch.tensor([0, 768], device="cuda", dtype=torch.int32)
    qwen38_forward(inputs, loc=locations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = qwen38_forward(inputs, loc=locations)
    for mode in ("micro", "mixed", "prefix", "fallback", "micro", "invalid", "mixed"):
        inputs["cache_seqlens"].fill_(128)
        locations[0] = 1 if mode == "invalid" else 0
        if mode in ("micro", "mixed"):
            group4_prefix_select(inputs)
            if mode == "mixed":
                inputs["page_table"][:256, 0] = torch.arange(128, device="cuda", dtype=torch.int32)
                inputs["cache_seqlens"][:256] = 128
                inputs["page_table"][512:, 0] = (torch.arange(256, device="cuda")[:, None] * 128
                                                   + torch.arange(128, device="cuda")[None, :]) % 16384
                inputs["cache_seqlens"][512] = 0
        else:
            qwen38_select(inputs, "prefix", 0 if mode == "fallback" else 100)
        graph.replay()
        qwen38_check(inputs, actual, reference=False)


@torch.no_grad()
def test_group4_prefix_shifted_short_counts():
    inputs = qwen38_inputs(rows=1024, heads=12, width=2051)
    row = torch.arange(1024, device="cuda")
    group = (row + 1) // 4
    inputs["page_table"].copy_((group[:, None, None] * 64
                              + torch.arange(2051, device="cuda")[None, None, :]).int())
    inputs["cache_seqlens"].copy_((row % 15 + 1).int())
    locations = torch.tensor([0, 15, 255, 513, 1024], device="cuda", dtype=torch.int32)
    qwen38_check(inputs, qwen38_forward(inputs, loc=locations), reference=False)
    inputs["cache_seqlens"][::17] = 0
    inputs["page_table"][:, 0, 1] = inputs["page_table"][:, 0, 0]
    inputs["page_table"][3, 0, 2] = -1
    qwen38_check(inputs, qwen38_forward(inputs, loc=locations), reference=False)


@pytest.mark.parametrize("heads", [3, 6, 12, 16])
@torch.no_grad()
def test_group4_prefix_colliding_first_tokens(heads):
    inputs = qwen38_inputs(rows=257, heads=heads, width=2051)
    row = torch.arange(257, device="cuda")
    inputs["page_table"].copy_(((row // 4)[:, None, None] * 64
                              + torch.arange(2051, device="cuda")[None, None, :]).int())
    inputs["page_table"][:, 0, 0] = 0
    inputs["cache_seqlens"].copy_((row % 15 + 1).int())
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)
    inputs["cache_seqlens"][::17] = 0
    inputs["page_table"][5, 0, 2] = -1
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)


@torch.no_grad()
def test_qwen38_private_invalid_and_repeated_tokens():
    inputs = qwen38_inputs(rows=256, width=2048)
    qwen38_select(inputs, "suffix", 85)
    inputs["page_table"][1, 0, 0] = -1
    inputs["page_table"][2, 0, 1] = inputs["page_table"][2, 0, 0]
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)


@pytest.mark.parametrize("heads,kv_heads", [(24, 2), (12, 1), (6, 1), (3, 1),
                                            (64, 4), (32, 2), (16, 1), (8, 1)])
@torch.no_grad()
def test_qwen38_small_cache_wave(heads, kv_heads):
    inputs = qwen38_inputs(rows=24, heads=heads, kv_heads=kv_heads, width=2051)
    inputs["k_cache"] = inputs["k_cache"][:13]
    inputs["v_cache"] = inputs["v_cache"][:13]
    inputs["page_table"].clamp_(max=13 * 16 - 1)
    inputs["cache_seqlens"].copy_(torch.arange(171, 195, device="cuda", dtype=torch.int32))
    qwen38_check(inputs, qwen38_forward(inputs))
    inputs["cache_seqlens"][::7] = 0
    inputs["page_table"][:, 0, 1] = 0
    qwen38_check(inputs, qwen38_forward(inputs))
    inputs["num_splits"] = 4
    qwen38_check(inputs, qwen38_forward(inputs))


@torch.no_grad()
def test_qsa_union_zero_max_priv_rows_no_oob():
    # 65,792 queries, GQA16, TopK64 forces max_priv_rows=0; cyclic shifts hit
    # detect_sets fast path and must not write private_table markers out of bounds.
    rows, heads, kv_heads, width = 65792, 16, 1, 64
    torch.manual_seed(38)
    q = torch.randn(rows, heads, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(16, 16, kv_heads, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    row = torch.arange(rows, device="cuda", dtype=torch.int32)[:, None]
    pos = torch.arange(width, device="cuda", dtype=torch.int32)[None, :]
    table = ((pos + row) % width)[:, None, :].contiguous()
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    counts = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    native_q = torch.empty(rows, heads + 1, 256, device="cuda", dtype=torch.bfloat16)[:, :heads]
    native_q.copy_(q)
    inputs = dict(q=q, _native_q=native_q, k_cache=k, v_cache=v, page_table=table,
                  cache_seqlens=counts, cu_seqlens_q=cu, max_seqlen_q=1, causal=True,
                  num_splits=0, pack_gqa=None, return_softmax_lse=True)
    actual = qwen38_forward(inputs)
    torch.cuda.synchronize()
    qwen38_check(inputs, actual, reference=False)


@torch.no_grad()
def test_qsa_union_private_combine_repeat():
    # Repeated partial-overlap RunConfig combine verifies epilogue barrier safety
    # before writing LSE scratch into smem_o overlapping Q.
    inputs = qwen38_inputs(rows=512, heads=12, kv_heads=1, width=2048)
    qwen38_select(inputs, "suffix", 85)
    first = qwen38_forward(inputs)
    qwen38_check(inputs, first, reference=False)
    for _ in range(15):
        out = qwen38_forward(inputs)
        assert torch.equal(out[0], first[0]) and torch.equal(out[1], first[1])


@torch.no_grad()
def test_qsa_union_zero_softmax_scale():
    # Legal softmax_scale=0 with heterogeneous group selected lengths [32,64,96,128]
    # must fall back cleanly instead of producing -INF * 0 = NaN.
    rows, heads, kv_heads, width = 128, 16, 1, 128
    inputs = qwen38_inputs(rows=rows, heads=heads, kv_heads=kv_heads, width=width)
    lengths = torch.tensor([32, 64, 96, 128], device="cuda", dtype=torch.int32).repeat(rows // 4)
    inputs["cache_seqlens"].copy_(lengths)
    inputs["softmax_scale"] = 0.0
    actual = qwen38_forward(inputs)
    assert torch.isfinite(actual[0]).all() and torch.isfinite(actual[1]).all()
    qwen38_check(inputs, actual, reference=False)
    v_flat = inputs["v_cache"].reshape(-1, kv_heads, 256).float()
    for row_idx, sel in enumerate((32, 64, 96, 128)):
        expected = v_flat[:sel, 0].mean(dim=0, keepdim=True).expand(heads, 256)
        torch.testing.assert_close(actual[0][row_idx].float(), expected, atol=2e-2, rtol=8e-3)
