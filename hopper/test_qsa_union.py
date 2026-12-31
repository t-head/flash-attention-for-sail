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


@pytest.mark.parametrize("heads,page", [(16, 1), (24, 64)])
@torch.no_grad()
def test_qwen38_varlen_compact_replay(heads, page):
    rows = 2053
    inputs = qwen38_inputs(rows=rows, heads=heads, kv_heads=2, width=2051, page=page,
                           lengths=[1, 2048, 4], cache=[0, 8192, 4])
    qwen38_select(inputs, "scattered", 90)
    table = inputs["page_table"][:, 0]
    # Negative columns inside the causal bound have zero K/V. Let the
    # PyTorch reference gather these via its ordinary -1 indexing.
    for key in ("k_cache", "v_cache"):
        inputs[key][-1, -1].zero_()
    table[:, -3:] = -1
    table[2, 1] = table[2, 0]
    qwen38_forward(inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = qwen38_forward(inputs)
    # Change request boundaries within a tile and replay a cached chunk.
    for ends, cache in [([1, 2049], [0, 8192, 4]), ([341, 1027], [341, 0, 32768]),
                        ([2, 2050], [2, 6144, 2])]:
        inputs["cu_seqlens_q"][1:3].copy_(table.new_tensor(ends))
        inputs["cache_seqlens"].copy_(table.new_tensor(cache))
        graph.replay()
        qwen38_check(inputs, result)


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


@pytest.mark.parametrize("capacity,page,width", [
    (65535, 1, 1024), (65536, 1, 1024), (65537, 1, 1024), (65536, 1, 2048),
    (65536, 16, 1024), (65536, 16, 2048), (65536, 64, 1024), (65536, 64, 2048),
])
@torch.no_grad()
def test_qsa_shared_prefix_replay(capacity, page, width):
    inputs = qwen38_inputs(rows=4096, heads=8, width=width, page=page)
    for key in ("k_cache", "v_cache"):
        inputs[key] = inputs[key][:capacity // page]
    table = inputs["page_table"][:, 0]
    table.add_(capacity - 4096 - table.shape[1])
    table[:, -1] += torch.arange(len(table), device="cuda", dtype=table.dtype) + 1
    qwen38_forward(inputs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = qwen38_forward(inputs)
    # A late mismatch outside the sampled pair must invalidate the entire run.
    for delta in (0, 1, 0):
        table[-1, 0] = table[0, 0] - delta
        graph.replay()
        qwen38_check(inputs, actual, reference=False)


@torch.no_grad()
def test_qwen38_compact_chunks():
    # Even the full 256 MiB KV workspace cannot hold all padded tile tables.
    inputs = qwen38_inputs(rows=32771, heads=8, width=2051, page=1)
    table = inputs["page_table"]
    # Slots 0 and 8192 collide. Repeat the latter in the last partial tile.
    table[:, 0, -1] += torch.arange(table.shape[0], device="cuda", dtype=table.dtype) + 8192
    table[:, :, -2] = 8192
    # A short final row makes dropping either copy visible above BF16 noise.
    inputs["cache_seqlens"][-1] = 3
    table[-1, 0, 1:3] = 8192
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)
    # The builder must also reject a negative ID in a later chunk.
    table[-1, 0, 1] = -1
    qwen38_check(inputs, qwen38_forward(inputs), reference=False)


@pytest.mark.parametrize("rows,heads,width,page", [
    (512, 12, 2051, 16), (2053, 8, 513, 16), (2053, 12, 513, 16),
    (2053, 8, 513, 64), (2053, 12, 513, 64), (2053, 10, 2049, 1), (2053, 16, 2049, 1),
])
@torch.no_grad()
def test_qwen38_single_graph_dynamic_routes(rows, heads, width, page):
    inputs = qwen38_inputs(rows=rows, heads=heads, width=width, page=page)
    locations = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    qwen38_forward(inputs, loc=locations)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = qwen38_forward(inputs, loc=locations)
    routes = [("prefix", 100), ("permuted", 100), ("suffix", 85), ("scattered", 90)]
    if width in (513, 2049):
        routes.append(("nonfinite", None))
        if page == 1 or page == 64:
            routes.append(("negative", None))
    routes.extend([("prefix", 0), ("duplicate", 100), ("invalid", 100), ("prefix", 100)])

    table = inputs["page_table"]
    counts = inputs["cache_seqlens"]
    for mode, overlap in routes:
        locations[0] = 1 if mode == "invalid" else 0
        counts.fill_(width)
        if mode in ("negative", "nonfinite"):
            # Keep one private token per query after a shared prefix.
            table.copy_(torch.arange(1, width + 1, device=table.device, dtype=table.dtype))
            table[:, 0, -1] += torch.arange(rows, device=table.device, dtype=table.dtype)
            if mode == "negative":
                # Only the first -1 in this unsampled row is selected.
                table[-1, 0, 1:] = -1
                counts[-1] = 2
            else:
                # N32 padding reads slot zero. A masked 0 * NaN must not leak into PV.
                slot_zero = inputs["v_cache"][0, 0]
                saved = slot_zero.clone()
                slot_zero.fill_(float("nan"))
        else:
            qwen38_select(inputs, "prefix" if mode in ("duplicate", "invalid") else mode, overlap)
            if mode == "duplicate":
                table[:, :, 1] = table[:, :, 0]
            elif mode == "scattered":
                # Keep multiplicities and empty rows even on a partial final tile.
                table[-1, :, 1] = table[-1, :, 0]
                counts[:2] = 0

        graph.replay()
        if mode == "negative":
            # A selected negative ID represents a zero K/V column. Use an
            # explicit zero slot in the reference, independent of its loader.
            inputs["k_cache"][0, 0].zero_()
            inputs["v_cache"][0, 0].zero_()
            table[-1, 0, 1] = 0
        qwen38_check(inputs, captured, reference=False)
        if mode == "nonfinite":
            slot_zero.copy_(saved)
            # Only the last query selects the final physical slot. Its tile
            # neighbors must stay finite even if the sample missed this page.
            v = inputs["v_cache"].flatten(0, 1)
            table[-1, 0, -1] = len(v) - 1
            saved = v[-1].clone()
            v[-1].fill_(float("nan"))
            graph.replay()
            native = qwen38_forward(inputs, native=True)
            torch.testing.assert_close(captured[0], native[0], equal_nan=True, atol=2e-2, rtol=8e-3)
            torch.testing.assert_close(captured[1], native[1], atol=1e-3, rtol=1e-4)
            assert torch.isfinite(captured[0][:-1]).all()
            v[-1].copy_(saved)


@torch.no_grad()
def test_qwen38_kv_slot_exhaustion():
    inputs = qwen38_inputs(rows=32768, heads=3, width=8192)
    qwen38_select(inputs, "independent")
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


@pytest.mark.parametrize("group,kv_heads,window", [(12, 2, 4096), (16, 4, 4096), (16, 1, 32768)])
@torch.no_grad()
def test_qsa_union_sparse_suffix_replay(group, kv_heads, window):
    # The request boundary and the last group are both partial. Start each
    # request with a causal prefix, then slide the sparse selection by 64 quads.
    cut, rows = 4093, 8185
    inputs = qwen38_inputs(rows=rows, heads=group * kv_heads, kv_heads=kv_heads, width=2051)
    for key in ("k_cache", "v_cache"):
        inputs[key] = inputs[key][:2 * window // 16]
    loc = torch.tensor([0, cut, rows], device="cuda", dtype=torch.int32)
    table = inputs["page_table"][:, 0]
    for start, end, origin in ((0, cut, 0), (cut, rows, window)):
        visible = torch.arange(1, end - start + 1, device="cuda", dtype=torch.int32)
        inputs["cache_seqlens"][start:end] = torch.where(visible <= 2048, visible, 2048 + visible % 4)
        table[start:end] += origin
        length = visible[2048:, None]
        quads = (torch.randperm(512, device="cuda") + 64 * length) % (length // 4).clamp_max(768)
        tokens = origin + 4 * quads[..., None] + torch.arange(4, device="cuda")
        table[start + 2048:end, :2048] = tokens.flatten(1)
        table[start + 2048:end, 2048:] = origin + 4 * (length // 4) + torch.arange(3, device="cuda")

    # A duplicate quad must fall back without leaving stale routes on replay.
    qwen38_check(inputs, qwen38_forward(inputs, loc=loc), reference=False)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = qwen38_forward(inputs, loc=loc)
    saved = table[-1, :4].clone()
    for quad in (table[-1, 4:8].clone(), saved):
        table[-1, :4] = quad
        graph.replay()
        qwen38_check(inputs, result, reference=False)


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
    # A short row matches both long signatures, which disagree at column 16.
    inputs["cache_seqlens"][:4] = torch.tensor([16, 32, 32, 32], device="cuda")
    inputs["page_table"][2:4, 0, 16] = 32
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


def _fp8_qsa_union_make_inputs(rows, heads, kv_heads, width, capacity=16384, seed=17):
    torch.manual_seed(seed)
    q = (torch.randn(rows, heads, 256, device="cuda", dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    native_q = torch.empty(rows, heads + 1, 256, device="cuda", dtype=torch.float8_e4m3fn)[:, :heads]
    native_q.copy_(q)
    k = (torch.randn(capacity // 16, 16, kv_heads, 256, device="cuda", dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    v = (torch.randn(capacity // 16, 16, kv_heads, 256, device="cuda", dtype=torch.float32) * 0.5).to(torch.float8_e4m3fn)
    table = torch.empty(rows, 1, width, device="cuda", dtype=torch.int32)
    counts = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    cu = torch.arange(rows + 1, device="cuda", dtype=torch.int32)
    qd = torch.full((rows, kv_heads), 1.125, device="cuda", dtype=torch.float32)
    kd = torch.full((rows, kv_heads), 0.875, device="cuda", dtype=torch.float32)
    vd = torch.full((rows, kv_heads), 1.25, device="cuda", dtype=torch.float32)
    return dict(
        q=q, _native_q=native_q, k_cache=k, v_cache=v, page_table=table,
        cache_seqlens=counts, cu_seqlens_q=cu, max_seqlen_q=1, causal=True,
        q_descale=qd, k_descale=kd, v_descale=vd, num_splits=0, pack_gqa=True,
        return_softmax_lse=True,
    )


def _fp8_qsa_union_check(inputs, actual, atol=3e-2, rtol=3e-2):
    from flash_attn_interface import flash_attn_with_kvcache

    ref_in = {k: v for k, v in inputs.items() if not k.startswith("_") and k != "qsa_query_loc"}
    ref_in["q"] = inputs["_native_q"]
    ref_in["num_splits"] = 1
    native = flash_attn_with_kvcache(**ref_in)
    counts = inputs["cache_seqlens"]
    nz = counts > 0
    assert torch.isfinite(actual[0]).all()
    assert torch.equal(torch.isneginf(actual[1]), torch.isneginf(native[1]))
    if (~nz).any():
        assert torch.count_nonzero(actual[0][~nz]) == 0
    if nz.any():
        diff = (actual[0][nz].float() - native[0][nz].float())
        rel_l2 = diff.norm().item() / max(native[0][nz].float().norm().item(), 1e-6)
        assert rel_l2 <= 0.04, f"FP8 union rel_l2={rel_l2:.5f} max_abs={diff.abs().max().item():.5f}"
        torch.testing.assert_close(actual[0][nz].float(), native[0][nz].float(), atol=atol, rtol=rtol)
        torch.testing.assert_close(actual[1][:, nz], native[1][:, nz], atol=2.5e-2, rtol=5e-3)


@pytest.mark.parametrize("heads,kv_heads", [(3, 1), (6, 1), (8, 1), (12, 1), (16, 1), (32, 2)])
@pytest.mark.parametrize("mode", ["dense", "masked", "micro_overlap", "non_uniform_descale"])
@torch.no_grad()
def test_fp8_qsa_union_modes_and_gqa(heads, kv_heads, mode):
    from flash_attn_interface import flash_attn_with_kvcache

    rows = 256
    width = 256 if mode == "dense" else 2051
    capacity = 16384
    inputs = _fp8_qsa_union_make_inputs(rows, heads, kv_heads, width, capacity=capacity)
    pos = torch.arange(width, device="cuda")[None, :]
    row = torch.arange(rows, device="cuda")[:, None]
    if mode == "dense":
        # Strictly causal prefix within <=2048
        counts = torch.clamp(torch.arange(1, rows + 1, device="cuda", dtype=torch.int32), max=width)
        counts[::31] = 0
        inputs["cache_seqlens"].copy_(counts)
        inputs["page_table"].copy_(pos.expand(rows, -1).unsqueeze(1).int())
        loc = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    elif mode == "masked":
        # Two requests with contiguous causal prefixes spanning >2048 -> Fp8MaskedCausalM64
        inputs["page_table"].copy_(pos.expand(rows, -1).unsqueeze(1).int())
        inputs["cache_seqlens"][::29] = 0
        loc = torch.tensor([0, 128, rows], device="cuda", dtype=torch.int32)
    else:
        # High-overlap (87%) sparse suffix -> Fp8Group4PrefixM64 (or per-batch descale split)
        shared = (width * 87 // 100) & ~3
        priv_cnt = width - shared
        suffix = shared + ((row // 4) * 128 + (pos - shared)) % (capacity - shared)
        values = torch.where(pos < shared, pos, suffix)
        inputs["page_table"].copy_(values.unsqueeze(1).int())
        inputs["cache_seqlens"][::37] = 0
        loc = torch.tensor([0, 128, rows], device="cuda", dtype=torch.int32)
        if mode == "non_uniform_descale":
            # Distinct per-request and intra-request descales exercise fused 78-block validation.
            inputs["q_descale"][128:].mul_(1.5)
            inputs["k_descale"][64:128].mul_(0.75)
            inputs["v_descale"][::5].mul_(1.25)

    call_in = {k: v for k, v in inputs.items() if not k.startswith("_")}
    actual = flash_attn_with_kvcache(**call_in, qsa_query_loc=loc)
    _fp8_qsa_union_check(inputs, actual)


@torch.no_grad()
def test_fp8_qsa_union_const_v_determinism_and_graph():
    from flash_attn_interface import flash_attn_with_kvcache

    rows, heads, kv_heads, width, capacity = 256, 16, 1, 2051, 16384
    inputs = _fp8_qsa_union_make_inputs(rows, heads, kv_heads, width, capacity=capacity, seed=42)
    pos = torch.arange(width, device="cuda")[None, :]
    row = torch.arange(rows, device="cuda")[:, None]
    loc = torch.tensor([0, 64, 64, rows], device="cuda", dtype=torch.int32)

    def set_mode(kind):
        inputs["cache_seqlens"].fill_(width)
        if kind == "dense":
            inputs["cache_seqlens"].copy_(torch.clamp(torch.arange(1, rows + 1, device="cuda", dtype=torch.int32), max=512))
            inputs["page_table"].copy_(pos.expand(rows, -1).unsqueeze(1).int())
        elif kind == "micro":
            shared = (width * 87 // 100) & ~3
            suffix = shared + ((row // 4) * 128 + (pos - shared)) % (capacity - shared)
            inputs["page_table"].copy_(torch.where(pos < shared, pos, suffix).unsqueeze(1).int())
        elif kind == "permuted":
            blocks = width // 4
            ids = (torch.arange(blocks, device="cuda")[None, :] + row * 13) % blocks
            vals = (ids[..., None] * 4 + torch.arange(4, device="cuda")).reshape(rows, -1)
            vals = torch.cat((vals, pos[:, blocks * 4:].expand(rows, -1)), dim=1)
            inputs["page_table"].copy_(vals.unsqueeze(1).int())
        elif kind == "invalid":
            loc[1] = rows + 1
            return
        loc.copy_(torch.tensor([0, 64, 64, rows], device="cuda", dtype=torch.int32))

    call_in = {k: v for k, v in inputs.items() if not k.startswith("_")}

    # 1. Exact constant-V preservation (v=2.0 in E4M3, v_descale=0.5 -> exact 1.0)
    v_const = torch.full_like(inputs["v_cache"].float(), 2.0).to(torch.float8_e4m3fn)
    vd_half = torch.full_like(inputs["v_descale"], 0.5)
    for kind in ("dense", "micro", "permuted"):
        set_mode(kind)
        inputs["cache_seqlens"][::23] = 0
        out_c = flash_attn_with_kvcache(**dict(call_in, v_cache=v_const, v_descale=vd_half), qsa_query_loc=loc)[0]
        nz = inputs["cache_seqlens"] > 0
        assert torch.equal(out_c[nz], torch.ones_like(out_c[nz])), f"constV failed on {kind}"
        assert torch.count_nonzero(out_c[~nz]) == 0

    # 2. Repeat-call bitwise determinism
    set_mode("micro")
    first = flash_attn_with_kvcache(**call_in, qsa_query_loc=loc)
    _fp8_qsa_union_check(inputs, first)
    for _ in range(15):
        again = flash_attn_with_kvcache(**call_in, qsa_query_loc=loc)
        assert torch.equal(again[0], first[0]) and torch.equal(again[1], first[1])

    # 3. CUDA Graph capture & replay across modes including invalid loc fallback
    for _ in range(2):
        flash_attn_with_kvcache(**call_in, qsa_query_loc=loc)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flash_attn_with_kvcache(**call_in, qsa_query_loc=loc)
    for kind in ("micro", "dense", "permuted", "invalid", "micro"):
        set_mode(kind)
        graph.replay()
        _fp8_qsa_union_check(inputs, captured)
