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


def inputs(sq, sk, page_size=1):
    # The last key sets the initial max to -0.125. The first tile raises it to 0.
    # Intervening keys have zero weight in FP32, so all shapes share a reference.
    capacity = (sk + page_size - 1) // page_size * page_size
    q = torch.zeros(sq, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(capacity, 8, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros_like(k)
    q[:, :, 0] = 1
    k[:, :, 0] = -1000
    k[:64, :, 0] = (-(torch.arange(64) % 7) / 4).to(k)[:, None]
    k[sk - 1, :, 0] = -0.125
    v[:64, :, :64] = torch.eye(64).to(v)[:, None]
    v[sk - 1, :, 64] = 1
    return q, k, v


@pytest.fixture
def varlen():
    if disable_hd128:
        pytest.skip("requires HD128")
    q, k, v = inputs(65, 65)
    cu_k = offsets(0, 65)
    cu_q = {width: offsets(0, width) for width in (31, 65)}

    def forward(width):
        return flash_attn_varlen_func(
            q[:width], k, v, cu_q[width], cu_k, width, 65,
            causal=True, softmax_scale=1.0, num_splits=1,
        )

    return forward


def check_switch(varlen, forward):
    torch.use_deterministic_algorithms(False)
    reference = varlen(31)[-1, 0].view(torch.int16)
    default = forward().view(torch.int16)
    assert not torch.equal(default, reference), "expected the skip-rescale reproducer to trigger"
    torch.use_deterministic_algorithms(True)
    assert torch.equal(varlen(31)[-1, 0].view(torch.int16), reference)
    assert torch.equal(forward().view(torch.int16), reference)
    torch.use_deterministic_algorithms(False)
    assert torch.equal(forward().view(torch.int16), default)


def test_query_chunking(varlen):
    check_switch(varlen, lambda: varlen(65)[-1, 0])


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
    pages = torch.arange(n, dtype=torch.int32, device="cuda")[None]
    torch.use_deterministic_algorithms(True)
    full = flash_attn_varlen_func(q, k, v, cu, cu, n, n, causal=True)
    chunks = []
    for start in range(0, n, 4):
        end = min(start + 4, n)
        chunks.append(flash_attn_with_kvcache(
            q[start:end], k[:, None], v[:, None], page_table=pages,
            cache_seqlens=offsets(end), cu_seqlens_q=offsets(0, end - start),
            max_seqlen_q=end - start, causal=True, num_splits=1, pack_gqa=False,
        ))
    assert torch.equal(full.view(torch.int16), torch.cat(chunks).view(torch.int16))


@pytest.mark.parametrize("paged", [False, True], ids=["dense", "paged"])
def test_hd128_forward(varlen, paged):
    # These shapes exercise the SM89 team kernels on M890 and the SM80 mainloop on 810E.
    if paged and os.getenv("FLASH_ATTENTION_DISABLE_PAGEDKV") == "TRUE":
        pytest.skip("requires paged KV")
    options = dict(softmax_scale=1.0, num_splits=1, pack_gqa=False)
    if paged:
        sq, sk, page_size = 4097, 8193, 16
        q, k, v = inputs(sq, sk, page_size)
        pages = torch.arange(len(k) // page_size, dtype=torch.int32, device="cuda")[None]
        cu_q, lengths = offsets(0, sq), offsets(sk)

        def forward():
            return flash_attn_with_kvcache(
                q, k.view(-1, page_size, 8, 128), v.view(-1, page_size, 8, 128),
                page_table=pages, cu_seqlens_q=cu_q, max_seqlen_q=sq,
                cache_seqlens=lengths, causal=True, **options,
            )[-1, 0]
    else:
        q, k, v = inputs(4096, 4097)

        def forward():
            return flash_attn_func(q[None], k[None], v[None], causal=False, **options)[0, -1, 0]

    check_switch(varlen, forward)


@pytest.mark.parametrize("mode", [False, True])
def test_graph_keeps_capture_policy(varlen, mode):
    torch.use_deterministic_algorithms(mode)
    expected = varlen(65)
    graph, output = capture_graph(lambda: varlen(65))
    torch.use_deterministic_algorithms(not mode)
    assert not torch.equal(varlen(65), expected)
    output.fill_(float("nan"))
    graph.replay()
    assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
