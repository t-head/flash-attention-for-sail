"""Cross-chunk invariance and a separate near-cancellation check for PPU FA3 BF16."""

import math
import os

import pytest
import torch

from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache


device_name = torch.cuda.get_device_name() if torch.cuda.is_available() else ""
pytestmark = pytest.mark.skipif(
    not any(model in device_name for model in ("810E", "M890"))
    or any(os.getenv(f"FLASH_ATTENTION_DISABLE_{flag}") == "TRUE" for flag in ("HDIM256", "VARLEN", "PAGEDKV")),
    reason="requires 810E or M890 BF16 HD256 varlen and paged KV forward",
)


@pytest.fixture(autouse=True)
def use_determinism():
    previous = torch.get_deterministic_debug_mode()
    try:
        torch.use_deterministic_algorithms(True)
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def offsets(*values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def paged(q, k, v, table, size, pack, bound=None):
    return flash_attn_with_kvcache(
        q, k, v, page_table=table, cache_seqlens=offsets(size),
        cu_seqlens_q=offsets(0, len(q)), max_seqlen_q=bound or len(q),
        max_seqlen_k=size, causal=True, softmax_scale=1 / 16, num_splits=1, pack_gqa=pack,
    )


@pytest.mark.parametrize("kv_heads", [4, 2])
@pytest.mark.parametrize("page", [1, 16, 64])
@pytest.mark.parametrize("pack", [False, None])
@pytest.mark.parametrize("length", [87, 257])
def test_hd256_chunked_cache_matches_varlen(kv_heads, page, pack, length):
    # Identical inputs regardless of device. Scatter the physical pages.
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(length, 16, 256, generator=rng).bfloat16().cuda()
    k, v = torch.randn(2, length, kv_heads, 256, generator=rng).bfloat16().cuda().unbind(0)
    num_pages = math.ceil(length / page)
    table = torch.arange(num_pages - 1, -1, -1, dtype=torch.int32, device=q.device)[None]
    pages = q.new_zeros((2, num_pages, page, kv_heads, 256))
    pages.flatten(1, 2)[:, :length] = torch.stack([k, v])
    kp, vp = pages.flip(1).unbind(0)
    cu = offsets(0, length)
    expected = flash_attn_varlen_func(
        q, k, v, cu, cu, length, length, causal=True, softmax_scale=1 / 16, num_splits=1, pack_gqa=pack,
    )
    assert torch.isfinite(expected).all()
    for width in (1, 16, 17, 64, length):
        chunks = []
        for start in range(0, length, width):
            end = min(start + width, length)
            chunks.append(paged(q[start:end], kp, vp, table, end, pack))
        got = torch.cat(chunks)
        assert torch.equal(got.view(torch.int16), expected.view(torch.int16)), (width, (got != expected).sum().item())
    padded = paged(q[-17:], kp, vp, table, length, pack, bound=length)
    assert torch.equal(padded.view(torch.int16), expected[-17:].view(torch.int16))


def test_hd256_bf16_cancellation():
    q = torch.zeros(87, 16, 256, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 16
    kv = q.new_zeros(2, 6, 16, 4, 256)
    k, v = kv.flatten(1, 2).unbind(0)
    k[:87, :, 0] = -2
    k[86, :, 0] = 0
    k[70, :, 0] = 1
    v[86, :, 0] = 16
    v[70, :, 0] = -5.875
    expected = (16 * math.exp(-1) - 5.875) / (1 + math.exp(-1) + 85 * math.exp(-3))
    table = torch.arange(6, device=q.device, dtype=torch.int32)[None]
    for n in (1, 16, 17, 87):
        out = paged(q[-n:], kv[0], kv[1], table, 87, False)
        assert (out[-1, :, 0].float() - expected).abs().max().item() < 5e-5
