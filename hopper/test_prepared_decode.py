"""SM89 PPU precision regression for prepared decode reuse and internal prepare."""

import pytest
import torch

from flash_attn_interface import flash_attn_with_kvcache


CASES = [
    ([1], [64], 16),
    ([1], [2048], 32),
    ([1], [4096], 128),
    ([1, 1, 1, 1], [128, 512, 2048, 4096], 16),
    ([1, 2, 4, 6], [128, 768, 1024, 4096], 16),
    ([0, 1, 3], [128, 1024, 4096], 32),
]


def _inputs(q_lengths, kv_lengths, group):
    device = "cuda"
    torch.manual_seed(1234)
    page_size, kv_heads, dim = 272, 2, 256
    pages = (max(kv_lengths) + page_size - 1) // page_size
    batch = len(q_lengths)
    q = torch.randn(sum(q_lengths), kv_heads * group, dim, device=device, dtype=torch.bfloat16)
    k = torch.randn(batch * pages, page_size, kv_heads, dim, device=device, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    table = torch.randperm(batch * pages, device=device, dtype=torch.int32).reshape(batch, pages)
    cu = torch.tensor([0] + q_lengths, dtype=torch.int32, device=device).cumsum(0, dtype=torch.int32)
    args = dict(
        q=q, k_cache=k, v_cache=v, page_table=table,
        cu_seqlens_q=cu, max_seqlen_q=max(q_lengths),
        cache_seqlens=torch.tensor(kv_lengths, dtype=torch.int32, device=device),
        causal=True, return_softmax_lse=True,
    )
    return args


def _reference(args, q_lengths, kv_lengths):
    outputs, lses = [], []
    offset = 0
    kv_heads = args["k_cache"].shape[2]
    group = args["q"].shape[1] // kv_heads
    for request, (qlen, klen) in enumerate(zip(q_lengths, kv_lengths)):
        query = args["q"][offset:offset + qlen].float().reshape(qlen, kv_heads, group, 256)
        offset += qlen
        if qlen == 0:
            continue
        pages = args["page_table"][request].long()
        key = args["k_cache"][pages].reshape(-1, kv_heads, 256)[:klen].float()
        value = args["v_cache"][pages].reshape(-1, kv_heads, 256)[:klen].float()
        scores = torch.einsum("qngd,knd->ngqk", query, key) / 16
        positions = torch.arange(klen, device=query.device)
        visible = klen - qlen + torch.arange(qlen, device=query.device)
        scores.masked_fill_(positions[None, None, None, :] > visible[None, None, :, None], -torch.inf)
        lses.append(scores.logsumexp(-1).reshape(kv_heads * group, qlen))
        outputs.append(torch.einsum("ngqk,knd->qngd", scores.softmax(-1), value).reshape(qlen, kv_heads * group, 256))
    return torch.cat(outputs), torch.cat(lses, dim=1)


@pytest.mark.parametrize("q_lengths,kv_lengths,group", CASES)
@pytest.mark.parametrize("num_splits", [0, 1, 4])
def test_prepared_decode_reuses_plan_and_matches_internal_prepare(
    q_lengths, kv_lengths, group, num_splits
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires an SM89 PPU")
    args = _inputs(q_lengths, kv_lengths, group)
    args.update(decode=True, num_splits=num_splits)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        reference, reference_lse = _reference(args, q_lengths, kv_lengths)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    internal, internal_lse, *_ = flash_attn_with_kvcache(**args)
    plan = flash_attn_with_kvcache(**args, prepare_only=True)
    original = plan.clone()
    for _ in range(3):
        workspace = torch.zeros(32, dtype=torch.int32, device=args["q"].device)
        output, lse, *_ = flash_attn_with_kvcache(**args, scheduler_metadata=plan, scheduler_workspace=workspace)
        torch.testing.assert_close(output.float(), reference, atol=0.004, rtol=0.025)
        torch.testing.assert_close(lse, reference_lse, atol=0.025, rtol=0.002)
        torch.testing.assert_close(output, internal, atol=0.004, rtol=0.025)
        torch.testing.assert_close(lse, internal_lse, atol=0.025, rtol=0.002)
    torch.testing.assert_close(plan, original, atol=0, rtol=0)


def test_prepared_decode_rebuilds_after_lengths_change():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires an SM89 PPU")
    for lengths in ([64, 512], [128, 1024]):
        args = _inputs([1, 1], lengths, 16)
        plan = flash_attn_with_kvcache(**args, decode=True, prepare_only=True)
        output, lse, *_ = flash_attn_with_kvcache(**args, decode=True, scheduler_metadata=plan)
        internal, internal_lse, *_ = flash_attn_with_kvcache(**args, decode=True)
        torch.testing.assert_close(output, internal, atol=0.004, rtol=0.025)
        torch.testing.assert_close(lse, internal_lse, atol=0.025, rtol=0.002)


@pytest.mark.parametrize("batch", [1, 2, 32])
@pytest.mark.parametrize("max_q_hint", [0, 8])
@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("num_splits", [0, 1, 4])
def test_all_empty_queries_produce_safe_reusable_plans(
    batch, max_q_hint, decode, num_splits
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires an SM89 PPU")
    lengths = [64 + 128 * (index % 4) for index in range(batch)]
    args = _inputs([0] * batch, lengths, 16)
    args.update(max_seqlen_q=max_q_hint, num_splits=num_splits)
    original_out, original_lse, *_ = flash_attn_with_kvcache(**args)
    plan = flash_attn_with_kvcache(**args, decode=decode, prepare_only=True)
    if decode and num_splits <= 0:
        torch.testing.assert_close(
            plan[:batch + 1], torch.ones(batch + 1, dtype=torch.int32, device="cuda")
        )
        assert plan[batch + 1].item() == 0
    elif num_splits <= 0 and 1 < batch <= 992:
        assert plan.shape == (batch + 1,)
        torch.testing.assert_close(plan, torch.ones_like(plan))
    else:
        assert plan.numel() == 0
    saved_plan = plan.clone()
    for _ in range(3):
        counters = torch.zeros(32, dtype=torch.int32, device=args["q"].device)
        out, lse, *_ = flash_attn_with_kvcache(
            **args, decode=decode, scheduler_metadata=plan,
            scheduler_workspace=counters
        )
        assert out.shape == (0, args["q"].shape[1], 256)
        assert lse.shape == (args["q"].shape[1], 0)
        assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
        torch.testing.assert_close(out, original_out, atol=0, rtol=0)
        torch.testing.assert_close(lse, original_lse, atol=0, rtol=0)
        torch.testing.assert_close(counters, torch.zeros_like(counters))
        torch.testing.assert_close(plan, saved_plan, atol=0, rtol=0)
    torch.cuda.synchronize()


@pytest.mark.parametrize("decode", [False, True])
def test_zero_used_queries_preserve_caller_output(decode):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("Requires an SM89 PPU")
    args = _inputs([2, 3], [128, 512], 16)
    output = torch.full_like(args["q"], 7)
    native = dict(
        q=args["q"], k=args["k_cache"], v=args["v_cache"], out=output,
        cu_seqlens_q=args["cu_seqlens_q"],
        seqused_q=torch.zeros(2, dtype=torch.int32, device="cuda"),
        seqused_k=args["cache_seqlens"], max_seqlen_q=3,
        page_table=args["page_table"], is_causal=True, num_splits=0, decode=decode,
    )
    fwd = torch.ops.flash_attn_3.fwd
    plan = fwd(**native, prepare_only=True)[0]
    assert plan.shape == (3,)
    assert torch.all(plan[:2] >= 1).item()
    assert plan[2].item() == plan[:2].max().item()
    saved_plan = plan.clone()
    for _ in range(3):
        counters = torch.zeros(32, dtype=torch.int32, device="cuda")
        result = fwd(**native, scheduler_metadata=plan, scheduler_workspace=counters)
        torch.testing.assert_close(result[0], torch.full_like(output, 7), atol=0, rtol=0)
        torch.testing.assert_close(plan, saved_plan, atol=0, rtol=0)
    torch.cuda.synchronize()
