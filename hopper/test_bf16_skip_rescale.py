"""BF16 query-chunking and runtime dispatch regressions for #112."""

import math
import os

import pytest
import torch

from flash_attn_interface import flash_attn_func, flash_attn_varlen_func, flash_attn_with_kvcache
from test_hggc_graph import capture_graph


device_name = torch.cuda.get_device_name() if torch.cuda.is_available() else ""
disable_hd128 = os.getenv("FLASH_ATTENTION_DISABLE_HDIM128") == "TRUE"
pytestmark = pytest.mark.skipif(
    not any(model in device_name for model in ("810E", "M890"))
    or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN") == "TRUE",
    reason="requires 810E or M890 BF16 varlen forward",
)


@pytest.fixture(autouse=True)
def restore_determinism():
    previous = torch.get_deterministic_debug_mode()
    try:
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def offsets(*values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


@pytest.mark.skipif(os.getenv("FLASH_ATTENTION_DISABLE_HDIM256") == "TRUE", reason="requires HD256")
def test_hd256_forward():
    # SM89 uses the four-team kernel. The last query sees key 0 in the final KV tile.
    n = 96
    q = torch.zeros(1, n, 16, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(1, n, 2, 256, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    q[..., 0] = 1
    k[:, 0, :, 0] = 0.75
    v[:, 0, :, 0] = 1

    def forward():
        return flash_attn_func(q, k, v, causal=True, softmax_scale=1.0, num_splits=1)[0, -1, :, 0]

    # Updating the maximum makes key 0's unnormalized weight exactly one before BF16 conversion.
    expected = torch.tensor(1 / (1 + (n - 1) * math.exp(-0.75)), dtype=torch.bfloat16).item()
    torch.use_deterministic_algorithms(False)
    default = forward()
    assert (default != expected).all()
    torch.use_deterministic_algorithms(True)
    assert (forward() == expected).all()
    torch.use_deterministic_algorithms(False)
    assert torch.equal(forward(), default)


@pytest.mark.skipif(disable_hd128, reason="requires HD128")
@pytest.mark.skipif(os.getenv("FLASH_ATTENTION_DISABLE_PAGEDKV") == "TRUE", reason="requires paged KV")
def test_varlen_vs_paged_chunks():
    # Original #112 reproducer, including the final partial chunk.
    n = 93
    generator = torch.Generator(device="cuda").manual_seed(73)

    def draw(heads):
        return torch.randn(n, heads, 128, dtype=torch.bfloat16, device="cuda", generator=generator)

    q, k, v = draw(16), draw(8), draw(8)
    cu = offsets(0, n)
    torch.use_deterministic_algorithms(True)
    full = flash_attn_varlen_func(q, k, v, cu, cu, n, n, causal=True)
    # Bottom-right causal alignment gives the suffix the same visible keys as in full.
    for width in (31, 65):
        suffix = flash_attn_varlen_func(
            q[-width:], k, v, offsets(0, width), cu, width, n, causal=True, num_splits=1,
        )
        assert torch.equal(suffix.view(torch.int16), full[-width:].view(torch.int16))

    pages = torch.arange(n, dtype=torch.int32, device="cuda")[None]
    chunks = []
    for start in range(0, n, 4):
        end = min(start + 4, n)
        chunks.append(flash_attn_with_kvcache(
            q[start:end], k[:, None], v[:, None], page_table=pages,
            cache_seqlens=offsets(end), cu_seqlens_q=offsets(0, end - start),
            max_seqlen_q=end - start, causal=True, num_splits=1, pack_gqa=False,
        ))
    assert torch.equal(full.view(torch.int16), torch.cat(chunks).view(torch.int16))


@pytest.mark.skipif(disable_hd128, reason="requires HD128")
@pytest.mark.parametrize("mode", [False, True])
def test_graph_keeps_capture_policy(mode):
    # The last key sets the initial maximum to -0.125. The first tile raises it to 0.
    q = torch.zeros(65, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(65, 8, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    q[..., 0] = 1
    k[:64, :, 0] = (-(torch.arange(64) % 7) / 4).to(k)[:, None]
    k[-1, :, 0] = -0.125
    v[:64, :, :64] = torch.eye(64).to(v)[:, None]
    v[-1, :, 64] = 1
    cu = offsets(0, 65)

    def forward():
        return flash_attn_varlen_func(
            q, k, v, cu, cu, 65, 65, causal=True, softmax_scale=1.0, num_splits=1,
        )

    torch.use_deterministic_algorithms(mode)
    expected = forward()
    graph, output = capture_graph(forward)
    torch.use_deterministic_algorithms(not mode)
    assert not torch.equal(forward(), expected)
    output.fill_(float("nan"))
    graph.replay()
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(disable_hd128, reason="requires HD128")
def test_hd128_cancellation_across_query_lengths():
    # Same cancellation and tolerance as test_flash_attn_hd128_bf16_skip_softmax_cancellation.
    # The short and long query paths must agree AND retain the small, nonzero result.
    n = 4096
    q = torch.zeros(2, n, 16, 128, device="cuda", dtype=torch.bfloat16)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    q[..., 0] = 8.0
    k[:, :64:2, :, 0], k[:, 1:64:2, :, 0] = 5.28125, 6.34375
    v[:, :64:2, :, 0], v[:, 1:64:2, :, 0] = 16.0, -7.5625

    a = math.exp(8.0 * 5.28125 / math.sqrt(128))
    b = math.exp(8.0 * 6.34375 / math.sqrt(128))
    expected = 32 * (16.0 * a - 7.5625 * b) / (32 * (a + b) + n - 64)
    torch.use_deterministic_algorithms(True)
    full = flash_attn_func(q, k, v, causal=False, num_splits=1)
    single = flash_attn_func(q[:, :1], k, v, causal=False, num_splits=1)
    assert torch.equal(full.view(torch.int16), single.expand_as(full).view(torch.int16))
    assert (full[..., 0].float() - expected).abs().max().item() < 5e-5


@pytest.mark.skipif(disable_hd128, reason="requires HD128")
def test_hd128_noncausal_query_suffixes():
    # Short and long Q must use the same key tiles, including a partial last tile.
    gen = torch.Generator(device="cuda").manual_seed(293)

    def draw(heads):
        return torch.randn(1, 93, heads, 128, device="cuda", dtype=torch.bfloat16, generator=gen)

    q, k, v = draw(16), draw(8), draw(8)

    def forward(width):
        return flash_attn_func(q[:, -width:], k, v, causal=False, num_splits=1, pack_gqa=False)

    torch.use_deterministic_algorithms(True)
    full = forward(93)
    for width in (1, 31, 32, 64):
        assert torch.equal(forward(width).view(torch.int16), full[:, -width:].view(torch.int16))


@pytest.fixture
def hd128_team_inputs():
    if disable_hd128 or "M890" not in device_name:
        pytest.skip("requires M890 HD128 team kernels")
    # 8K queries and 16 heads give both dense and paged team kernels enough work.
    n = 8192
    rng = torch.Generator().manual_seed(42)
    q = torch.randn(n, 16, 128, generator=rng).bfloat16().cuda()
    k, v = torch.randn(2, n, 8, 128, generator=rng).bfloat16().cuda().unbind()
    return q, k, v


def check_hd128_team_dispatch(forward, n):
    torch.use_deterministic_algorithms(False)
    default = forward(n).view(torch.int16)

    torch.use_deterministic_algorithms(True)
    full = forward(n).view(torch.int16)
    # This input distinguishes the default team kernel from compensated forward.
    assert not torch.equal(full, default)
    for width in (1, 31, 65):
        assert torch.equal(forward(width).view(torch.int16), full[-width:]), width

    torch.use_deterministic_algorithms(False)
    assert torch.equal(forward(n).view(torch.int16), default)


def test_hd128_dense_team_deterministic(hd128_team_inputs):
    q, k, v = hd128_team_inputs

    def forward(width):
        return flash_attn_func(
            q[None, -width:], k[None], v[None], causal=True, num_splits=1, pack_gqa=False,
        )[0]

    check_hd128_team_dispatch(forward, len(q))


@pytest.mark.skipif(os.getenv("FLASH_ATTENTION_DISABLE_PAGEDKV") == "TRUE", reason="requires paged KV")
def test_hd128_paged_team_deterministic(hd128_team_inputs):
    q, k, v = hd128_team_inputs
    n, page = len(q), 16
    table = torch.arange(n // page, dtype=torch.int32, device=q.device)[None]
    k_cache, v_cache = (x.unflatten(0, (-1, page)) for x in (k, v))
    lengths = offsets(n)

    def forward(width):
        return flash_attn_with_kvcache(
            q[-width:], k_cache, v_cache, page_table=table, cache_seqlens=lengths,
            cu_seqlens_q=offsets(0, width), max_seqlen_q=width, max_seqlen_k=n,
            causal=True, num_splits=1, pack_gqa=False,
        )

    check_hd128_team_dispatch(forward, n)
