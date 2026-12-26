"""PPU FA3 BF16 chunk invariance with sliding windows and softcapping."""

import math
import os

import pytest
import torch

from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache


device_name = torch.cuda.get_device_name() if torch.cuda.is_available() else ""
pytestmark = pytest.mark.skipif(
    not any(model in device_name for model in ("810E", "M890"))
    or any(os.getenv(f"FLASH_ATTENTION_DISABLE_{flag}") == "TRUE" for flag in ("VARLEN", "PAGEDKV")),
    reason="requires 810E or M890 BF16 varlen and paged KV forward",
)


@pytest.fixture(autouse=True)
def use_determinism():
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def causal_reference(q, k, v, left, softcap):
    # Compute the unchunked reference in FP64 from the same BF16 inputs on CPU.
    groups = q.size(1) // k.size(1)
    k = k.double().repeat_interleave(groups, dim=1)
    v = v.double().repeat_interleave(groups, dim=1)
    logits = torch.einsum("qhd,khd->hqk", q.double(), k) / math.sqrt(q.size(-1))
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    pos = torch.arange(len(q))
    distance = pos[:, None] - pos[None, :]
    masked = distance < 0
    if left >= 0:
        masked |= distance > left
    weights = logits.masked_fill(masked, -torch.inf).softmax(-1)
    return torch.einsum("hqk,khd->qhd", weights, v)


@pytest.mark.parametrize("dim", [128, 256])
@pytest.mark.parametrize("left,softcap", [(64, 0.0), (-1, 2.0), (64, 2.0)], ids=["local", "softcap", "both"])
@pytest.mark.parametrize("pack", [False, None])
def test_bf16_local_softcap_chunks(dim, left, softcap, pack):
    if os.getenv(f"FLASH_ATTENTION_DISABLE_HDIM{dim}") == "TRUE":
        pytest.skip(f"HD{dim} disabled")
    if left >= 0 and os.getenv("FLASH_ATTENTION_DISABLE_LOCAL") == "TRUE":
        pytest.skip("local attention disabled")
    if softcap and os.getenv("FLASH_ATTENTION_DISABLE_SOFTCAP") == "TRUE":
        pytest.skip("softcap disabled")

    length, page = 193, 16
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(length, 4, dim, generator=rng).bfloat16()
    k, v = torch.randn(2, length, 2, dim, generator=rng).bfloat16().unbind(0)
    ref = causal_reference(q, k, v, left, softcap)
    q, k, v = q.cuda(), k.cuda(), v.cuda()
    cu = torch.tensor([0, length], dtype=torch.int32, device=q.device)
    opts = dict(causal=True, window_size=(left, 0), softcap=softcap, num_splits=1, pack_gqa=pack)
    full = flash_attn_varlen_func(q, k, v, cu, cu, length, length, **opts)
    # Allow BF16 output rounding and a small absolute error near cancellation.
    torch.testing.assert_close(full.cpu().double(), ref, rtol=4e-3, atol=5e-5)

    pages = math.ceil(length / page)
    cache = q.new_zeros(2, pages, page, 2, dim)
    cache.flatten(1, 2)[:, :length] = torch.stack((k, v))
    kp, vp = cache.flip(1).unbind(0)
    table = torch.arange(pages - 1, -1, -1, dtype=torch.int32, device=q.device)[None]
    # A left window of 64 includes the current key and 64 predecessors.
    # The prefix at 65 is still fully causal. At 66 the first key drops out.
    start = 0
    for end in (1, 17, 34, 65, 66, 130, length):
        width = end - start
        part = flash_attn_with_kvcache(
            q[start:end], kp, vp, page_table=table, cache_seqlens=cu.new_tensor([end]),
            cu_seqlens_q=cu.new_tensor([0, width]), max_seqlen_q=width, max_seqlen_k=end, **opts,
        )
        assert torch.equal(part.view(torch.int16), full[start:end].view(torch.int16)), (start, end)
        start = end
