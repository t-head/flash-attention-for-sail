import os
import math
import itertools
import re

import pytest
import torch
import torch.nn.functional as F
from torch._C import parse_schema

from einops import rearrange, repeat
try:
    from flash_attn.layers.rotary import apply_rotary_emb
except ImportError:
    apply_rotary_emb = None

from padding import pad_input, unpad_input
from test_util import (
    attention_ref,
    generate_qkv,
    generate_random_padding_mask,
)

from flash_attn_interface import flash_attn_func, flash_attn_varlen_func, flash_attn_combine
from flash_attn_interface import flash_attn_with_kvcache, get_scheduler_metadata

cuda_cap = 80
is_sm89_ppu = False
if torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability(torch.cuda.current_device())
    cuda_cap = major * 10 + minor
    is_sm89_ppu = (major, minor) == (8, 9) and torch.get_device_module().get_device_name().startswith("ZW-")

DISABLE_BACKWARD = os.getenv("FLASH_ATTENTION_DISABLE_BACKWARD", "FALSE") == "TRUE"
DISABLE_SPLIT = os.getenv("FLASH_ATTENTION_DISABLE_SPLIT", "FALSE") == "TRUE"
DISABLE_PAGEDKV = os.getenv("FLASH_ATTENTION_DISABLE_PAGEDKV", "FALSE") == "TRUE"
DISABLE_APPENDKV = os.getenv("FLASH_ATTENTION_DISABLE_APPENDKV", "FALSE") == "TRUE"
DISABLE_LOCAL = os.getenv("FLASH_ATTENTION_DISABLE_LOCAL", "FALSE") == "TRUE"
DISABLE_SOFTCAP = os.getenv("FLASH_ATTENTION_DISABLE_SOFTCAP", "FALSE") == "TRUE"
DISABLE_PACKGQA = os.getenv("FLASH_ATTENTION_DISABLE_PACKGQA", "FALSE") == "TRUE"
DISABLE_FP16 = os.getenv("FLASH_ATTENTION_DISABLE_FP16", "FALSE") == "TRUE"
DISABLE_FP8 = os.getenv("FLASH_ATTENTION_DISABLE_FP8", ("TRUE" if cuda_cap < 89 else "FALSE")) == "TRUE"
DISABLE_SM8x = os.getenv("FLASH_ATTENTION_DISABLE_SM8x", "FALSE") == "TRUE"
DISABLE_SM89 = os.getenv("FLASH_ATTENTION_DISABLE_SM89", "FALSE") == "TRUE"
ENABLE_FP8_E5M2 = (
    os.getenv("FLASH_ATTENTION_ENABLE_FP8_E5M2", "FALSE") == "TRUE"
    and not DISABLE_FP8
    and not DISABLE_SM89
    and not DISABLE_SM8x
    and is_sm89_ppu
)
DISABLE_HDIM64 = os.getenv("FLASH_ATTENTION_DISABLE_HDIM64", "FALSE") == "TRUE"
DISABLE_HDIM96 = os.getenv("FLASH_ATTENTION_DISABLE_HDIM96", "FALSE") == "TRUE"
DISABLE_HDIM128 = os.getenv("FLASH_ATTENTION_DISABLE_HDIM128", "FALSE") == "TRUE"
DISABLE_HDIM192 = os.getenv("FLASH_ATTENTION_DISABLE_HDIM192", "FALSE") == "TRUE"
DISABLE_HDIM256 = os.getenv("FLASH_ATTENTION_DISABLE_HDIM256", "FALSE") == "TRUE"
DISABLE_HDIMV = os.getenv("FLASH_ATTENTION_DISABLE_HDIMV", "FALSE") == "TRUE"

COMPILED_HDIMS = (
    []
    + ([64] if not DISABLE_HDIM64 else [])
    + ([96] if not DISABLE_HDIM96 else [])
    + ([128] if not DISABLE_HDIM128 else [])
    + ([192] if not DISABLE_HDIM192 else [])
    + ([256] if not DISABLE_HDIM256 else [])
)


# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([torch.float16] if not DISABLE_FP16 else []) + ([torch.float8_e4m3fn] if not DISABLE_FP8 else []))
# @pytest.mark.parametrize("dtype", [torch.bfloat16])
# @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
# @pytest.mark.parametrize("has_qv", [False, True])
@pytest.mark.parametrize("has_qv", [False])
# @pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("deterministic", [False])
@pytest.mark.parametrize("softcap", [0.0] + ([15.0] if not DISABLE_SOFTCAP else []))
# @pytest.mark.parametrize("softcap", [0.0])
@pytest.mark.parametrize("local", [False] + ([True] if not DISABLE_LOCAL else []))
# @pytest.mark.parametrize("local", [False])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize("causal", [True])
# @pytest.mark.parametrize("V_colmajor", [False, True])
@pytest.mark.parametrize("V_colmajor", [False])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192, 256])
# @pytest.mark.parametrize('d', [32, 64, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize("d", [64, 128, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128])
# @pytest.mark.parametrize("d", [64, 96, 128, 192])
@pytest.mark.parametrize("d", COMPILED_HDIMS)
# @pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 1),
        (64, 128),
        (128, 192),
        (256, 256),
        (239, 1),
        (799, 3),
        (113, 203),
        (113, 128),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (384, 256),
        (640, 128),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (4096, 4096),
        (4224, 4224),
    ],
)
# @pytest.mark.parametrize('seqlen_q,seqlen_k', [(128, 128)])
def test_flash_attn_output(
        seqlen_q, seqlen_k, d, causal, local, softcap, V_colmajor, deterministic, has_qv, mha_type, dtype
):
    if V_colmajor and (seqlen_k % 16 != 0 or dtype != torch.float8_e4m3fn):
        pytest.skip("V_colmajor requires seqlen_k to be a multiple of 16 and dtype to be float8_e4m3fn")
    if d == 96 and dtype == torch.float8_e4m3fn:
        pytest.skip("head dim 96 not support for dtype float8_e4m3fn now")
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    # batch_size = 40
    # nheads = 16
    batch_size = 9 if seqlen_k <= 2048 else 2
    nheads = 6
    # nheads = 1
    nheads_kv = nheads if mha_type == "mha" else (2 if mha_type == "gqa" else 1)
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    if DISABLE_HDIMV or dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if not DISABLE_LOCAL else [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        q_ref = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref)
        if softcap > 0.0:
            # Ensure the values of qk are at least within softcap range.
            q_ref = (q_ref * softcap / 4)
        q_ref = q_ref.to(dtype).to(dtype_ref).requires_grad_()
        k_ref = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref).requires_grad_()
        v_ref = torch.randn(batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref).requires_grad_()
        if has_qv:
            qv_ref = torch.randn(batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
        else:
            qv_ref = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,)).tolist()
        # window_size = (-1, -1) if not local else (16, 0)
        if dtype == torch.float8_e4m3fn:
            q_descale, k_descale, v_descale = [torch.rand(batch_size, nheads_kv, device=device, dtype=torch.float32) * 2 for _ in range(3)]
        else:
            q_descale, k_descale, v_descale = None, None, None
        q, k, v = [x.detach().to(dtype).requires_grad_() for x in (q_ref, k_ref, v_ref)]
        qv = qv_ref.detach().to(dtype).requires_grad_() if has_qv else None
        if V_colmajor:
            v = rearrange(rearrange(v.detach(), "b s h d -> b h d s").contiguous(), "b h d s -> b s h d").requires_grad_()
        out_ref, attn_ref = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            None,
            None,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            softcap=softcap
        )
        out_pt, attn_pt = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            None,
            None,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )

        # qk = torch.einsum('bshd,bthd->bhst', q_ref, k_ref).float()
        # if qv is not None:
        #     qk += torch.einsum('bshd,bthd->bhst', qv_ref, v_ref).float()
        # m = qk.amax(-1, keepdim=True)
        # s_tmp = torch.exp((qk - m) / math.sqrt(d))
        # exp_sum = s_tmp.sum(-1)
        # qk = torch.einsum('bthd,bshd->bhts', q_ref.float() / math.sqrt(d), k_ref.float())
        # lse_ref = torch.logsumexp(qk, dim=-1)

        # Numerical error if we just do any arithmetic on out_ref
        fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
        rtol = 2 if softcap == 0.0 else 3

        print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
        print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
        pack_gqa_vals = [False, True] if not DISABLE_PACKGQA else [False]
        num_splits_vals = [1, 3] if not DISABLE_SPLIT else [1]
        for pack_gqa, num_splits in itertools.product(pack_gqa_vals, num_splits_vals):
            out = flash_attn_func(
                q,
                k,
                v,
                causal=causal,
                qv=qv,
                q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
                window_size=window_size,
                attention_chunk=attention_chunk,
                softcap=softcap,
                pack_gqa=pack_gqa,
                num_splits=num_splits
            )
            print(f"Output max diff: {(out - out_ref).abs().max().item()}")
            print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
            # if not causal:
            #     print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
            # breakpoint()

            # Check that FlashAttention's numerical error is at most twice the numerical error
            # of a Pytorch implementation.
            assert (out - out_ref).abs().max().item() <= rtol * (out_pt - out_ref).abs().max().item() + fwd_atol

        if (
            not DISABLE_BACKWARD
            and dtype != torch.float8_e4m3fn
            and not V_colmajor
            and not has_qv
            and not dv > 256
            and not attention_chunk != 0
        ):
            g = torch.randn_like(out)
            do_o = ((g.float() * out.float()).sum(-1)).transpose(1, 2)
            # import flash_attn_3_cuda
            # dq, dk, dv, softmax_d, dq_accum, dk_accum, dv_accum = flash_attn_3_cuda.bwd(
            #     g,
            #     q,
            #     k,
            #     v,
            #     out,
            #     lse,
            #     None,
            #     None,
            #     None,
            #     d ** (-0.5),
            #     causal,
            #     window_size[0], window_size[1],
            #     softcap,
            #     deterministic,
            #     0,  # sm_margin
            # )
            dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            # print(f"dO_O max diff: {(softmax_d - do_o).abs().max().item()}")
            # assert (softmax_d - do_o).abs().max().item() <= 1e-5
            # assert dq_accum.abs().max().item() == 0.0

            # dS = torch.einsum('bthd,bshd->bhts', g.float(), v.float())
            # P = torch.softmax(qk, -1)
            # dP = P * (dS - do_o.transpose(1, 2).unsqueeze(1))
            # dQ = torch.einsum('bhts,bshd->bthd', dP, k.float())
            # dV = torch.einsum('bhts,bthd->bshd', P, g.float())
            # dK = torch.einsum('bhts,bthd->bshd', dP, q.float())

            # dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)
            dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q_ref, k_ref, v_ref), g)
            print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
            print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
            print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
            print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
            print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
            print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
            print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
            print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
            print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
            print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
            print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
            print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")
            # breakpoint()
            dq_atol = 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item() + (0 if softcap == 0 else 3e-4)
            assert (dq - dq_ref).abs().max().item() <= rtol * (dq_pt - dq_ref).abs().max().item() + dq_atol
            dk_atol = 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item() + (0 if softcap == 0 else 3e-4)
            assert (dk - dk_ref).abs().max().item() <= rtol * (dk_pt - dk_ref).abs().max().item() + dk_atol
            dv_atol = 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item() + (0 if softcap == 0 else 3e-4)
            assert (dv - dv_ref).abs().max().item() <= rtol * (dv_pt - dv_ref).abs().max().item() + dv_atol


# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([torch.float16] if not DISABLE_FP16 else []) + ([torch.float8_e4m3fn] if not DISABLE_FP8 else []))
# @pytest.mark.parametrize("dtype", [torch.bfloat16])
# @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
# @pytest.mark.parametrize("has_qv", [False, True])
@pytest.mark.parametrize("has_qv", [False])
# @pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("deterministic", [False])
@pytest.mark.parametrize("softcap", [0.0] + ([15.0] if not DISABLE_SOFTCAP else []))
# @pytest.mark.parametrize("softcap", [0.0])
@pytest.mark.parametrize("local", [False] + ([True] if not DISABLE_LOCAL else []))
# @pytest.mark.parametrize("local", [False])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize("causal", [False])
@pytest.mark.parametrize("add_unused_qkv", [False, True])
# @pytest.mark.parametrize("add_unused_qkv", [True])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192, 256])
# @pytest.mark.parametrize('d', [32, 64, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128])
# @pytest.mark.parametrize("d", [64, 96, 128])
@pytest.mark.parametrize("d", COMPILED_HDIMS)
# @pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 1),
        (1, 3),
        (2, 1),
        (511, 1),
        (3, 513),
        (64, 128),
        (128, 128),
        (256, 256),
        (113, 203),
        (128, 217),
        (113, 211),
        (108, 256),
        (256, 512),
        (307, 256),
        (640, 128),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
    ],
)
def test_flash_attn_varlen_output(
        seqlen_q, seqlen_k, d, add_unused_qkv, causal, local, softcap, deterministic, has_qv, mha_type, dtype
):
    if d == 96 and dtype == torch.float8_e4m3fn:
        pytest.skip("head dim 96 not support for dtype float8_e4m3fn now")
    device = "cuda"
    # set seed
    torch.random.manual_seed(seqlen_q + seqlen_k + d + int(causal) * 2 + int(local))
    # batch_size = 40
    # nheads = 16
    batch_size = 9 if seqlen_q <= 2048 else 2
    nheads = 6
    # batch_size = 2
    # nheads = 1
    nheads_kv = nheads if mha_type == "mha" else (2 if mha_type == "gqa" else 1)
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    if DISABLE_HDIMV or dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if seqlen_q <= seqlen_k and not DISABLE_LOCAL else [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        q_ref = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref)
        if softcap > 0.0:
            # Ensure the values of qk are at least within softcap range.
            q_ref = (q_ref * softcap / 4).detach().requires_grad_()
        q_ref = q_ref.to(dtype).to(dtype_ref).requires_grad_()
        k_ref = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref).requires_grad_()
        v_ref = torch.randn(batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref).requires_grad_()
        if has_qv:
            qv_ref = torch.randn(batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
        else:
            qv_ref = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))
        if dtype == torch.float8_e4m3fn:
            q_descale, k_descale, v_descale = [torch.rand(batch_size, nheads_kv, device=device, dtype=torch.float32) * 2 for _ in range(3)]
        else:
            q_descale, k_descale, v_descale = None, None, None
        q, k, v = [x.detach().requires_grad_() for x in (q_ref, k_ref, v_ref)]
        qv = qv_ref.detach() if has_qv else None
        query_padding_mask = generate_random_padding_mask(
            seqlen_q, batch_size, device, mode="random", zero_lengths=False
        )
        key_padding_mask = generate_random_padding_mask(
            seqlen_k, batch_size, device, mode="random", zero_lengths=True
        )

        def _gen_unused_masks(padding_mask, add_unused, max_seq_len, bs, device):
            if add_unused:
                another_mask = generate_random_padding_mask(max_seq_len, bs, device)
                attn_mask = torch.logical_and(padding_mask, another_mask)
                unused_mask = torch.logical_xor(
                    torch.logical_or(padding_mask, another_mask), attn_mask
                )
            else:
                attn_mask = padding_mask
                unused_mask = None
            return attn_mask, unused_mask

        query_padding_mask, query_unused_mask = _gen_unused_masks(
            query_padding_mask, add_unused_qkv, seqlen_q, batch_size, q.device
        )
        key_padding_mask, key_unused_mask = _gen_unused_masks(
            key_padding_mask, add_unused_qkv, seqlen_k, batch_size, k.device
        )

        (
            q_unpad,
            k_unpad,
            v_unpad,
            qv_unpad,
            cu_seqlens_q,
            cu_seqlens_k,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            q,
            k,
            v,
            qv,
            output_pad_fn,
            dq_pad_fn,
            dk_pad_fn,
        ) = generate_qkv(q, k, v, query_padding_mask, key_padding_mask, qv=qv, kvpacked=False,
                        query_unused_mask=query_unused_mask, key_unused_mask=key_unused_mask)
        q_unpad, k_unpad, v_unpad = [x.detach().to(dtype).requires_grad_() for x in (q_unpad, k_unpad, v_unpad)]
        out_ref, attn_ref = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            softcap=softcap
        )
        out_pt, attn_pt = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale, k_descale=k_descale, v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )


        print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
        print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

        if query_unused_mask is not None:
            q_zero_masking = rearrange(query_unused_mask, "b s -> b s 1 1")

        # Numerical error if we just do any arithmetic on out_ref
        fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
        rtol = 2 if softcap == 0.0 else 3

        pack_gqa_vals = [False, True] if not DISABLE_PACKGQA else [False]
        num_splits_vals = [1, 3] if not DISABLE_SPLIT else [1]
        for pack_gqa, num_splits in itertools.product(pack_gqa_vals, num_splits_vals):
            out_unpad = flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                causal=causal,
                qv=qv_unpad,
                q_descale=q_descale,
                k_descale=k_descale, v_descale=v_descale,
                window_size=window_size,
                attention_chunk=attention_chunk,
                softcap=softcap,
            )
            out = output_pad_fn(out_unpad)
            if query_unused_mask is not None:
                out.masked_fill_(q_zero_masking, 0.0)
            print(f"Output max diff: {(out - out_ref).abs().max().item()}")
            print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
            # if not causal:
            #     print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
            # breakpoint()

            # Check that FlashAttention's numerical error is at most 3x the numerical error
            # of a Pytorch implementation.
            assert (out - out_ref).abs().max().item() <= rtol * (out_pt - out_ref).abs().max().item() + fwd_atol


        if (
            not DISABLE_BACKWARD
            and dtype != torch.float8_e4m3fn
            and not has_qv
            and not dv > 256
            and not attention_chunk != 0
        ):
            g_unpad = torch.randn_like(out_unpad)
            do_o = ((g_unpad.float() * out_unpad.float()).sum(-1)).transpose(-1, -2)
            # import flash_attn_3_cuda
            # dq_unpad, dk_unpad, dv_unpad, softmax_d, dq_accum, lse_log2 = flash_attn_3_cuda.bwd_varlen(
            #     g_unpad,
            #     q_unpad,
            #     k_unpad,
            #     v_unpad,
            #     out_unpad,
            #     lse,
            #     None,
            #     None,
            #     None,
            #     cu_seqlens_q,
            #     cu_seqlens_k,
            #     None, None,
            #     max_seqlen_q,
            #     max_seqlen_k,
            #     d ** (-0.5),
            #     causal,
            #     window_size[0], window_size[1],
            #     softcap,
            #     deterministic,
            #     0,  # sm_margin
            # )
            dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(out_unpad, (q_unpad, k_unpad, v_unpad), g_unpad)
            dq = dq_pad_fn(dq_unpad)
            dk = dk_pad_fn(dk_unpad)
            dv = dk_pad_fn(dv_unpad)
            if key_unused_mask is not None:
                k_zero_masking = rearrange(key_unused_mask, "b s -> b s 1 1")
                dk.masked_fill_(k_zero_masking, 0.0)
                dv.masked_fill_(k_zero_masking, 0.0)
            if query_unused_mask is not None:
                dq.masked_fill_(q_zero_masking, 0.0)
            # print(f"dO_O max diff: {(softmax_d - do_o).abs().max().item()}")
            # assert (softmax_d - do_o).abs().max().item() <= 1e-5
            # assert dq_accum.abs().max().item() == 0.0
            g = output_pad_fn(g_unpad)

            # qk = torch.einsum('bthd,bshd->bhts', q / (d ** 0.5), k).float()
            # qk = torch.masked_fill(qk, rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
            # dS = torch.einsum('bthd,bshd->bhts', g.float(), v.float())
            # P = torch.softmax(qk, -1)
            # dP = P * (dS - (g.float() * out.float()).sum(-1).transpose(1, 2).unsqueeze(-1))
            # dQ = torch.einsum('bhts,bshd->bthd', dP, k.float())
            # dV = torch.einsum('bhts,bthd->bshd', P, g.float())
            # dK = torch.einsum('bhts,bthd->bshd', dP, q.float())


            # dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            dq_ref, dk_ref, dv_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), g)
            dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q_ref, k_ref, v_ref), g)
            print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
            print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
            print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
            print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
            print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
            print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
            print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
            print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
            print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
            print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
            print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
            print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")
            # breakpoint()
            dq_atol = 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item() + (0 if softcap == 0 else 3e-4)
            assert (dq - dq_ref).abs().max().item() <= rtol * (dq_pt - dq_ref).abs().max().item() + dq_atol
            dk_atol = 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item() + (0 if softcap == 0 else 3e-4)
            assert (dk - dk_ref).abs().max().item() <= rtol * (dk_pt - dk_ref).abs().max().item() + dk_atol
            dv_atol = 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item() + (0 if softcap == 0 else 3e-4)
            assert (dv - dv_ref).abs().max().item() <= rtol * (dv_pt - dv_ref).abs().max().item() + dv_atol


# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([torch.float8_e4m3fn] if not DISABLE_FP8 else []))
# @pytest.mark.parametrize("dtype", [torch.bfloat16])
# @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
@pytest.mark.parametrize("new_kv", [False] + ([True] if not DISABLE_APPENDKV else []))
# @pytest.mark.parametrize("new_kv", [True])
@pytest.mark.parametrize("causal,local", [(False, False), (True, False)] + ([(False, True)] if not DISABLE_LOCAL else []))
# @pytest.mark.parametrize("causal,local", [(False, False), (True, False)])
# @pytest.mark.parametrize("causal,local", [(False, False)])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True, False] if not DISABLE_APPENDKV else [True])
# @pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True])
@pytest.mark.parametrize("has_rotary_seqlens", [False, True])
# @pytest.mark.parametrize("has_rotary_seqlens", [False])
@pytest.mark.parametrize("rotary_interleaved", [False, True] if not DISABLE_APPENDKV else [False])
# @pytest.mark.parametrize("rotary_interleaved", [True])
@pytest.mark.parametrize("rotary_fraction", [0.0, 0.5, 1.0] if (not DISABLE_APPENDKV) and (apply_rotary_emb is not None) else [0.0])
# @pytest.mark.parametrize("rotary_fraction", [0.0])
@pytest.mark.parametrize("page_size", [None] + ([1, 16, 64] if not DISABLE_PAGEDKV else []))
# @pytest.mark.parametrize("page_size", [None])
@pytest.mark.parametrize("has_leftpad", [False, True])
# @pytest.mark.parametrize("has_leftpad", [False])
@pytest.mark.parametrize("has_batch_idx", [False, True])
# @pytest.mark.parametrize("has_batch_idx", [False])
@pytest.mark.parametrize("varlen_q", [False, True])
# @pytest.mark.parametrize("varlen_q", [False])
# @pytest.mark.parametrize("d", [32, 59, 64, 80, 128, 256])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
@pytest.mark.parametrize("d", [128, 192])
# @pytest.mark.parametrize("d", [192])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 128),
        (1, 339),
        (3, 1024),
        (64, 800),
        (64, 256),
        (3, 799),
        (64, 2048),
        (16, 20000),
        # (1, 128 * 1024),
        # (16, 128 * 1024),
        (128, 128),
        (256, 512),  # To test appending KV with more than 1 block
        (2048, 3577),  # Enough tile to test persistent scheduler
    ],
)
# @pytest.mark.parametrize('seqlen_q,seqlen_k', [(256, 128)])
def test_flash_attn_kvcache(
    seqlen_q,
    seqlen_k,
    d,
    varlen_q,
    has_batch_idx,
    has_leftpad,
    page_size,
    rotary_fraction,
    rotary_interleaved,
    has_rotary_seqlens,
    seqlen_new_eq_seqlen_q,
    causal,
    local,
    new_kv,
    mha_type,
    dtype,
):
    if page_size is not None and seqlen_k % page_size != 0:
        pytest.skip()
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip()
    if not new_kv and rotary_fraction > 0.0:
        pytest.skip()
    if rotary_fraction == 0.0 and has_rotary_seqlens:
        pytest.skip()
    if dtype == torch.float8_e4m3fn:
        if cuda_cap < 89:
            pytest.skip()
        if d == 96:
            pytest.skip()
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 5
    # batch_size = 1
    batch_size_cache = batch_size if not has_batch_idx else batch_size * 2
    nheads = 6
    # nheads = 1
    # rotary_dim must be a multiple of 16, and must be <= d
    rotary_dim = math.floor(int(rotary_fraction * d) / 16) * 16
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 3)
    assert nheads % nheads_k == 0
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    if DISABLE_HDIMV or dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if (causal or local) and not DISABLE_LOCAL else [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        # has_qv = d == 64 and dv >= 256
        has_qv = False   # for sm80
        q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
        if has_qv:
            qv = torch.randn(batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
        else:
            qv = None
        if varlen_q:
            query_padding_mask = generate_random_padding_mask(seqlen_q, batch_size, device, mode="random")
            q_unpad, indices_q, cu_seqlens_q, max_seqlen_q, *rest = unpad_input(q, query_padding_mask)
            output_pad_fn = lambda output_unpad: pad_input(
                output_unpad, indices_q, batch_size, seqlen_q
            )
            qv_unpad = rearrange(qv, "b s ... -> (b s) ...")[indices_q] if has_qv else None
        else:
            query_padding_mask = None
            q_unpad = q
            qv_unpad = qv
            cu_seqlens_q, max_seqlen_q = None, None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (-1, -1) if not local else torch.randint(0, seqlen_k, (2,))

        seqlen_new = seqlen_q if seqlen_new_eq_seqlen_q else torch.randint(1, seqlen_q + 1, (1,)).item()
        cu_seqlens_k_new = None
        key_new_padding_mask = None
        if new_kv:
            k = torch.randn(batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
            v = torch.randn(batch_size, seqlen_new, nheads_k, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
            if varlen_q:  # k & v are also varlen
                key_new_padding_mask = generate_random_padding_mask(seqlen_new, batch_size, device, mode="random")
                k_unpad, indices_k, cu_seqlens_k_new, *rest = unpad_input(k, key_new_padding_mask)
                v_unpad, *rest = unpad_input(v, key_new_padding_mask)
            else:
                k_unpad, v_unpad = k, v
        else:
            k, v, k_unpad, v_unpad = None, None, None, None
        if page_size is None:
            k_cache = torch.randn(batch_size_cache, seqlen_k, nheads_k, d, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
            v_cache = torch.randn(batch_size_cache, seqlen_k, nheads_k, dv, device=device, dtype=dtype_ref).to(dtype).to(dtype_ref)
            page_table = None
        else:
            (
                k_cache,
                v_cache,
                page_table,
                k_cache_paged,
                v_cache_paged,
                num_blocks,
            ) = _generate_block_kvcache(
                seqlen_k, page_size, batch_size_cache, nheads_k, d, dv, device, dtype, dtype_ref
            )
        cache_seqlens = torch.randint(
            0 if new_kv else 1,
            # If we don't use seqlen_q in the case of causal and rotary, cos/sin won't be long enough
            (
                (seqlen_k - (seqlen_q if (causal or local) and rotary_dim > 1 else seqlen_new) + 1)
                if new_kv
                else (seqlen_k + 1)
            ),
            (batch_size,),
            dtype=torch.int32,
            device=device,
        )
        if has_leftpad:
            cache_leftpad = torch.cat([torch.randint(0, cache_seqlens[i].item(), (1,), dtype=torch.int32, device=device)
                                    if cache_seqlens[i].item() > 0 else torch.zeros(1, dtype=torch.int32, device=device)
                                    for i in range(batch_size)])
        else:
            cache_leftpad = None
        if has_batch_idx:
            cache_batch_idx = torch.randperm(batch_size_cache, dtype=torch.int32, device=device)[
                :batch_size
            ]
        else:
            cache_batch_idx = None
        arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
        cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
        if not new_kv:
            key_padding_mask = arange < cache_seqlens_expanded
        else:
            k_new_seqlens = key_new_padding_mask.sum(-1, keepdims=True) if varlen_q else seqlen_new
            key_padding_mask = arange < cache_seqlens_expanded + k_new_seqlens
        if has_leftpad:
            key_padding_mask = torch.logical_and(
                key_padding_mask, arange >= cache_leftpad.unsqueeze(-1).expand(-1, seqlen_k)
            )
        # cache_seqlens = torch.tensor([64], dtype=torch.int32, device=device)
        rotary_seqlens = cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2
        if rotary_dim > 0:
            angle = (
                torch.rand(
                    seqlen_k if page_size is None else num_blocks * page_size,
                    rotary_dim // 2,
                    device=device,
                )
                * 2
                * math.pi
            )
            cos = torch.cos(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            sin = torch.sin(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            if causal or local:
                q_ro = apply_rotary_emb(
                    q, cos, sin, seqlen_offsets=rotary_seqlens, interleaved=rotary_interleaved
                )
            else:
                q_ro = rearrange(
                    apply_rotary_emb(
                        rearrange(q, "b s h d -> b 1 (s h) d"),
                        cos,
                        sin,
                        seqlen_offsets=rotary_seqlens,
                        interleaved=rotary_interleaved,
                    ),
                    "b 1 (s h) d -> b s h d",
                    s=seqlen_q,
                )
            # q_ro = q
            k_ro = apply_rotary_emb(
                k, cos, sin, seqlen_offsets=rotary_seqlens, interleaved=rotary_interleaved
            )
        else:
            cos, sin = None, None
            q_ro, k_ro = q, k
        # k_cache[:, 64:] = -1
        k_cache_ref = (k_cache if not has_batch_idx else k_cache[cache_batch_idx]).clone()
        v_cache_ref = (v_cache if not has_batch_idx else v_cache[cache_batch_idx]).clone()
        if new_kv:
            update_mask = torch.logical_and(
                cache_seqlens_expanded <= arange, arange < cache_seqlens_expanded + k_new_seqlens
            )
            k_to_update = rearrange(k_ro, "b s ... -> (b s) ...")
            v_to_update = rearrange(v, "b s ... -> (b s) ...")
            if varlen_q:
                k_to_update = k_to_update[indices_k]
                v_to_update = v_to_update[indices_k]
            k_cache_ref[update_mask] = k_to_update
            v_cache_ref[update_mask] = v_to_update
        k_cache_rep = repeat(k_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k)
        v_cache_rep = repeat(v_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k)
        out_ref, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            attention_chunk=attention_chunk,
            key_leftpad=cache_leftpad,
        )
        out_pt, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            attention_chunk=attention_chunk,
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None
        )
        q = q.to(dtype)
        q_unpad = q_unpad.to(dtype) if varlen_q else None
        k_cache = k_cache.to(dtype)
        v_cache = v_cache.to(dtype)
        k_cache_paged = k_cache_paged.to(dtype) if page_size is not None else None
        v_cache_paged = v_cache_paged.to(dtype) if page_size is not None else None
        k = k.to(dtype) if k is not None else None
        v = v.to(dtype) if v is not None else None
        k_unpad = k_unpad.to(dtype) if k_unpad is not None else None
        v_unpad = v_unpad.to(dtype) if v_unpad is not None else None
        qv = qv.to(dtype) if qv is not None else None
        qv_unpad = qv_unpad.to(dtype) if (varlen_q and qv is not None) else None
        cos = cos.to(dtype) if cos is not None else None
        sin = sin.to(dtype) if sin is not None else None
        k_cache_saved = k_cache.clone() if page_size is None else k_cache_paged.clone()
        v_cache_saved = v_cache.clone() if page_size is None else v_cache_paged.clone()
        num_splits_vals = [1, 0] if not DISABLE_SPLIT else [1]
        precompute_metadata_vals = [False, True]
        for num_splits, precompute_metadata in itertools.product(num_splits_vals, precompute_metadata_vals):
            if precompute_metadata:
                scheduler_metadata = get_scheduler_metadata(
                    batch_size, max_seqlen_q if varlen_q else seqlen_q, seqlen_k, nheads, nheads_k, d,
                    cache_seqlens, q.dtype, headdim_v=dv, cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=cu_seqlens_k_new, cache_leftpad=cache_leftpad,
                    max_seqlen_k_new=seqlen_new, page_size=page_size,
                    causal=causal, window_size=window_size, attention_chunk=attention_chunk,
                    num_splits=num_splits
                )
            else:
                scheduler_metadata = None
            # Repeat to test metadata reuse
            for _ in range(1 if not precompute_metadata else 2):
                if page_size is None:
                    k_cache.copy_(k_cache_saved)
                    v_cache.copy_(v_cache_saved)
                else:
                    k_cache_paged.copy_(k_cache_saved)
                    v_cache_paged.copy_(v_cache_saved)
                out, lse, *rest = flash_attn_with_kvcache(
                    q if not varlen_q else q_unpad,
                    k_cache if page_size is None else k_cache_paged,
                    v_cache if page_size is None else v_cache_paged,
                    k if not new_kv or not varlen_q else k_unpad,
                    v if not new_kv or not varlen_q else v_unpad,
                    qv=qv if not varlen_q else qv_unpad,
                    rotary_cos=cos,
                    rotary_sin=sin,
                    cache_seqlens=cache_seqlens,
                    cache_batch_idx=cache_batch_idx,
                    cache_leftpad=cache_leftpad,
                    page_table=page_table,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k_new=cu_seqlens_k_new,
                    max_seqlen_q=max_seqlen_q,
                    rotary_seqlens=rotary_seqlens,
                    causal=causal,
                    window_size=window_size,
                    attention_chunk=attention_chunk,
                    rotary_interleaved=rotary_interleaved,
                    scheduler_metadata=scheduler_metadata,
                    num_splits=num_splits,
                    return_softmax_lse=True
                )
                if varlen_q:
                    out = output_pad_fn(out)
                # out = flash_attn_with_kvcache(
                #     q, k_cache, v_cache, cache_seqlens=cache_seqlens, causal=causal, window_size=window_size
                # )
                # out = flash_attn_with_kvcache(q, k_cache, v_cache, causal=causal, window_size=window_size)
                # qk = torch.einsum("bqhd,bkhd->bhqk", q, k_cache_ref)
                # m = qk.amax(-1, keepdim=True)
                # s_tmp = torch.exp((qk - m) / math.sqrt(d))
                # o1 = torch.einsum('bhst,bthd->bshd', s_tmp, v_cache_ref)
                # lse_ref = torch.logsumexp(qk / math.sqrt(d), -1)
                # probs = torch.softmax(qk, dim=-1)
                print(f"Output max diff: {(out - out_ref).abs().max().item()}")
                print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
                print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
                print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
                # breakpoint()

                # Check that FlashAttention's numerical error is at most twice the numerical error
                # of a Pytorch implementation.
                if new_kv:
                    if page_size is None:
                        k_cache_select = (
                            k_cache.to(dtype_ref) if not has_batch_idx else k_cache.to(dtype_ref)[cache_batch_idx]
                        )
                        v_cache_select = (
                            v_cache.to(dtype_ref) if not has_batch_idx else v_cache.to(dtype_ref)[cache_batch_idx]
                        )
                    else:
                        k_cache_select = rearrange(
                            k_cache_paged.to(dtype_ref)[(page_table if not has_batch_idx else page_table[cache_batch_idx]).flatten()],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                        v_cache_select = rearrange(
                            v_cache_paged.to(dtype_ref)[(page_table if not has_batch_idx else page_table[cache_batch_idx]).flatten()],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                    k_cache_ref = k_cache_ref.to(dtype).to(dtype_ref)
                    v_cache_ref = v_cache_ref.to(dtype).to(dtype_ref)
                    if dtype is not torch.float8_e4m3fn:
                        assert torch.equal(v_cache_select, v_cache_ref)
                    else:
                        assert torch.allclose(v_cache_select, v_cache_ref, rtol=1e-3, atol=1e-3)
                    # breakpoint()
                    # if rotary_dim == 0 and dtype is not torch.float8_e4m3fn:
                    if rotary_dim == 0:
                        assert torch.equal(k_cache_select, k_cache_ref)
                    else:
                        # if not torch.allclose(k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3):
                        #     breakpoint()
                        if dtype is not torch.float8_e4m3fn:
                            assert torch.allclose(k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3)
                        else:
                            assert torch.allclose(k_cache_select, k_cache_ref, rtol=1e-1, atol=1e-1)
                mult = 4 if dtype == torch.float8_e4m3fn else 2
                assert (out - out_ref).abs().max().item() <= mult * (out_pt - out_ref).abs().max().item() + 1e-5
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (out_pt - out_ref).abs().mean().item()


def _generate_block_kvcache(seqlen_k, page_size, batch_size, nheads_k, d, dv, device, dtype, dtype_ref):
    num_blocks = math.ceil(seqlen_k / page_size) * batch_size * 3
    k_cache_paged = torch.randn(
        num_blocks, page_size, nheads_k, d, device=device, dtype=dtype_ref
    ).to(dtype).to(dtype_ref)
    v_cache_paged = torch.randn(
        num_blocks, page_size, nheads_k, dv, device=device, dtype=dtype_ref
    ).to(dtype).to(dtype_ref)
    page_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks


@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize('causal', [False])
@pytest.mark.parametrize('d', [128])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (64, 8192),
    ],
)
def test_flash_attn_cluster(seqlen_q, seqlen_k, d, causal, dtype):
    device = "cuda"
    torch.random.manual_seed(0)
    batch_size = 2
    nheads = 16
    nheads_kv = 4
    # There was a bug where this would cause "unspecified launch failure" due to Cluster
    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    k = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    v = torch.randn(batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype)
    for _ in range(100):
        flash_attn_func(q, k, v, causal=causal)


# @pytest.mark.parametrize("dtype", ([torch.float16] if is_sm75 else [torch.float16, torch.bfloat16]))
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize('causal', [False])
@pytest.mark.parametrize("d", [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize("d", [32, 40, 59, 64, 80, 96, 111, 128])
# @pytest.mark.parametrize('d', [32, 56, 64, 80, 96, 128])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [80])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 239),
        (239, 1),
        (3, 799),
        (799, 3),
        (1024, 128),
        (97, 97),
        (128, 128),
        (200, 200),
        (256, 256),
        (257, 257),
        (384, 384),
        (512, 512),
        (768, 768),
        (1024, 1024),
        (2048, 2048),
    ],
)
def test_flash_attn_race_condition(seqlen_q, seqlen_k, d, causal, dtype):
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    # Simulate under memory load
    dummy = torch.empty(70 * 1024 ** 3, dtype=torch.uint8, device=device)
    batch_size = 60  # Sometimes we need large batch size for the race conditions to trigger
    nheads = 4
    try:
        q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(batch_size, seqlen_k, nheads, d, device=device, dtype=dtype, requires_grad=True)
        torch.random.manual_seed(42)
        out0 = flash_attn_func(q, k, v, causal=causal)
        g = torch.randn_like(out0)
        dq0, dk0, dv0 = torch.autograd.grad(out0, (q, k, v), g)
        # Numerical error if we just do any arithmetic on dq
        dq_atol = 2 * ((dq0 + 0.3 - 0.3) - dq0).abs().max().item()

        for i in range(1000):
            torch.random.manual_seed(42)
            out = flash_attn_func(q, k, v, causal=causal)
            assert torch.equal(out, out0)
            # assert torch.equal(lse, lse0)

            dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            dq_equal = torch.allclose(dq, dq0, atol=dq_atol)
            if not dq_equal:
                print(f"Iter {i}, {dq_atol = }, dQ max diff: {(dq - dq0).abs().max().item()}")
                # breakpoint()
            assert torch.equal(dv, dv0)
            assert torch.equal(dk, dk0)
            assert dq_equal
    finally:
        del dummy, q, k, v
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

def attention_combine_ref(out_partial, lse_partial):
    """
    out_partial: (num_splits, batch_size, seqlen, nheads, d)
    lse_partial: (num_splits, batch_size, nheads, seqlen)
    """
    lse = torch.logsumexp(lse_partial, dim=0)
    scale = torch.exp(lse_partial - lse)
    scale = torch.where(torch.isinf(scale) | torch.isnan(scale), torch.zeros_like(scale), scale)
    out = (scale.unsqueeze(-1) * out_partial).sum(0)
    return out, lse


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
# @pytest.mark.parametrize("dtype", [torch.float32])
# @pytest.mark.parametrize("d", [32, 40, 59, 64, 80, 96, 111, 128, 160, 192, 224, 256])
@pytest.mark.parametrize("d", [64, 96, 128, 192, 256, 512])
# @pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("seqlen", [1, 2, 3, 32, 64, 256, 113, 108, 640, 1024])
# @pytest.mark.parametrize("seqlen", [12, 32, 64, 256, 112, 108, 640, 1024, 2048, 8192])
# @pytest.mark.parametrize("seqlen", [15])
@pytest.mark.parametrize("num_splits", [2, 3, 5, 17, 32, 55, 97, 133])   # bug fix: combine kernel does not support num_splits=1
# @pytest.mark.parametrize("num_splits", [1, 2, 3, 5, 11])
# @pytest.mark.parametrize("num_splits", [128])
def test_flash_attn_combine(num_splits, seqlen, d, dtype):
    if DISABLE_SPLIT:
        pytest.skip()
    device = "cuda"
    # set seed
    torch.random.manual_seed(1)
    batch_size = 5
    nheads = 16
    # batch_size = 1
    # nheads = 1
    out_partial = torch.randn(num_splits * 2, batch_size, nheads, seqlen, d, device=device, dtype=torch.float32).transpose(2, 3)[:num_splits]  # To test non-contiguous tensor
    lse_partial = torch.randn(num_splits, batch_size, nheads * 2, seqlen, device=device, dtype=torch.float32).transpose(-1, -2)[:, :, :, :nheads]  # To test non-contiguous tensor
    # To test short-circuiting based on num_splits
    lse_partial[num_splits // 2:, :batch_size // 3] = -float("inf")
    out, lse = flash_attn_combine(out_partial, lse_partial, out_dtype=dtype)
    out_ref, lse_ref = attention_combine_ref(out_partial, lse_partial)
    out_pt = out_ref.to(dtype)

    print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
    print(f"LSE mean diff: {(lse - lse_ref).abs().mean().item()}")
    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
    # breakpoint()

    assert torch.allclose(lse, lse_ref, atol=1e-5, rtol=1e-5)
    multiple = 2
    assert ((out - out_ref).abs().max().item() <= multiple * (out_pt - out_ref).abs().max().item()) or torch.allclose(out, out_pt, atol=1e-5, rtol=1e-5)

    # from flash_attn.utils.benchmark import pytorch_profiler
    # # pytorch_profiler(torch.sum, lse_partial)
    # pytorch_profiler(flash_attn_combine, out_partial, lse_partial)
    # pytorch_profiler(torch.sum, out_partial)

@pytest.mark.skipif(DISABLE_BACKWARD, reason="backward is disabled")
@pytest.mark.parametrize("d", [d for d in (64, 96) if d in COMPILED_HDIMS])
@pytest.mark.parametrize("softcap", [0.0] + ([] if DISABLE_SOFTCAP else [15.0]))
@pytest.mark.parametrize("seqlen", [1, 113, 1153])
def test_flash_attn_bwd_fake_shape(seqlen, d, softcap):
    # torch.compile sizes the backward scratch from the fake op, so it must match mha_bwd's tile.
    from flash_attn_interface import _flash_attn_backward_fake
    q, k, v, out, dout = (torch.randn(2, seqlen, 4, d, device="cuda", dtype=torch.bfloat16) for _ in range(5))
    lse = torch.randn(2, 4, seqlen, device="cuda", dtype=torch.float32)
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    real = torch.ops.flash_attn_3.bwd(dout, q, k, v, out, lse, dq, dk, dv, softcap=softcap)[3]
    fake = _flash_attn_backward_fake(dout, q, k, v, out, lse, softcap=softcap)
    assert fake.shape == real.shape


@pytest.mark.skipif(DISABLE_BACKWARD, reason="backward is disabled")
@pytest.mark.parametrize("d", [d for d in (128, 192) if d in COMPILED_HDIMS])
@pytest.mark.parametrize("window", [(-1, -1)] + ([] if DISABLE_LOCAL else [(33, 17)]))
def test_flash_attn_bwd_fixed_gqa_deterministic_request(d, window):
    # Multiple batches and partial tiles exercise the fixed strides when the
    # backward kernel also accepts packed inputs with cu_seqlens.
    torch.manual_seed(42)
    inputs = [
        torch.randn(2, s, h, d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for s, h in ((201, 4), (277, 2), (277, 2))
    ]
    refs = [x.detach().float().requires_grad_() for x in inputs]
    out_ref, _ = attention_ref(*refs, window_size=window)
    out = flash_attn_func(*inputs, window_size=window, deterministic=True)
    dout = torch.randn_like(out)
    expected = torch.autograd.grad(out_ref, refs, dout.float())
    grads = torch.autograd.grad(out, inputs, dout, retain_graph=True)
    for grad, ref in zip(grads, expected):
        assert (grad.float() - ref).norm() < 0.015 * ref.norm()
    # Sliding windows still use the non-deterministic fallback.
    if window == (-1, -1):
        for grad, repeat_grad in zip(grads, torch.autograd.grad(out, inputs, dout)):
            assert torch.equal(grad, repeat_grad)


@pytest.mark.skipif(DISABLE_HDIM64, reason="requires HD64")
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16])
)
@pytest.mark.parametrize("sq,kv_heads", [(4096, 16), (4095, 4), (1153, 16)])
def test_flash_attn_hd64_strided_kv(sq, kv_heads, dtype):
    torch.manual_seed(42)
    heads, d, sk = 16, 64, 8192
    # Exercise a large row stride without a quadratic reference tensor.
    q = torch.randn(3, sq, heads, d, device="cuda", dtype=dtype)
    k, v = (
        torch.empty(3, sk, 512, d, device="cuda", dtype=dtype)
        .narrow(2, 0, kv_heads)
        .normal_()
        for _ in range(2)
    )
    rows = [0, 63, 64, 127, 128, sq - 1]
    head_ids = torch.arange(heads, device=q.device) // (heads // kv_heads)
    scores = torch.einsum(
        "bqhd,bkhd->bhqk", q[:, rows].float(), k[:, :, head_ids].float()
    ) / math.sqrt(d)
    ref = torch.einsum(
        "bhqk,bkhd->bqhd", scores.softmax(dim=-1), v[:, :, head_ids].float()
    )
    for key, value in [(k, v), (k.contiguous(), v.contiguous())]:
        out, lse, *_ = flash_attn_func(q, key, value, return_attn_probs=True)
        torch.testing.assert_close(
            out[:, rows].float(), ref, rtol=1e-2, atol=5e-4
        )
        torch.testing.assert_close(
            lse[:, :, rows], scores.logsumexp(dim=-1), rtol=1e-5, atol=2e-4
        )


@pytest.mark.skipif(cuda_cap != 89 or DISABLE_HDIM128, reason="requires SM89 HD128")
@pytest.mark.parametrize("kv_heads", [2, 4])
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16]))
def test_flash_attn_hd128_cross_attention(kv_heads, dtype):
    torch.manual_seed(42)
    heads, d = 4, 128
    sq = 3 * 128 * torch.cuda.get_device_properties("cuda").multi_processor_count + 1
    sk = sq + 2048
    qkv = torch.randn(1, sk, 3, heads, d, device="cuda", dtype=dtype)
    q, k, v = qkv[:, :sq, 0], qkv[:, :, 1, :kv_heads], qkv[:, :, 2, :kv_heads]
    out, lse, *_ = flash_attn_func(q, k, v, return_attn_probs=True)
    rows = [0, 127, 128, sq // 2, sq - 1]
    head_ids = torch.arange(heads, device=q.device) // (heads // kv_heads)
    scores = torch.einsum("bqhd,bkhd->bhqk", q[:, rows].float(), k[:, :, head_ids].float()) / math.sqrt(d)
    ref = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(dim=-1), v[:, :, head_ids].float())
    torch.testing.assert_close(out[:, rows].float(), ref, rtol=1e-2, atol=5e-4)
    torch.testing.assert_close(lse[:, :, rows], scores.logsumexp(dim=-1), rtol=1e-5, atol=2e-4)


@pytest.mark.skipif(cuda_cap != 89 or DISABLE_HDIM128, reason="requires SM89 HD128")
@pytest.mark.parametrize("heads,kv_heads,causal,window", [
    (16, 16, False, (-1, -1)),
    (16, 4, True, (-1, 0)),
    (14, 14, False, (-1, -1)),
    (7, 7, False, (-1, -1)),
    (16, 8, False, (512, 0)),
])
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16]))
def test_flash_attn_hd128_team_stagger(heads, kv_heads, causal, window, dtype):
    torch.manual_seed(17)
    b, s, d = 2, 4096, 128
    q = torch.randn(b, s, heads, d, device="cuda", dtype=dtype)
    k = torch.randn(b, s, kv_heads, d, device="cuda", dtype=dtype)
    v = torch.randn(b, s, kv_heads, d, device="cuda", dtype=dtype)
    out = flash_attn_func(q, k, v, causal=causal, window_size=window)
    out_ref, _ = attention_ref(q.float(), k.float(), v.float(), causal=causal, window_size=window)
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    assert (out.float() - out_ref).abs().max().item() < tol


@pytest.mark.skipif(cuda_cap != 89 or DISABLE_HDIM128 or DISABLE_PAGEDKV, reason="requires SM89 HD128 paged KV")
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16]))
def test_flash_attn_hd128_paged_team(dtype):
    torch.manual_seed(23)
    sq, sk, h, hk, d, page_size = 4097, 8193, 16, 4, 128, 16
    num_pages = (sk + page_size - 1) // page_size
    q = torch.randn(sq, h, d, device="cuda", dtype=dtype)
    k_cache = torch.randn(num_pages, page_size, hk, d, device="cuda", dtype=dtype)
    v_cache = torch.randn(num_pages, page_size, hk, d, device="cuda", dtype=dtype)
    perm = torch.randperm(num_pages, device="cuda", dtype=torch.int32)
    cu_q = torch.tensor([0, sq], device="cuda", dtype=torch.int32)
    seqused_k = torch.tensor([sk], device="cuda", dtype=torch.int32)
    from flash_attn_interface import flash_attn_with_kvcache
    out = flash_attn_with_kvcache(
        q, k_cache, v_cache, cache_seqlens=seqused_k, cu_seqlens_q=cu_q, max_seqlen_q=sq,
        page_table=perm.unsqueeze(0), causal=True,
    )
    k_lin = k_cache[perm].reshape(-1, hk, d)[:sk]
    v_lin = v_cache[perm].reshape(-1, hk, d)[:sk]
    rows = [0, 127, 128, sq // 2, sq - 1]
    head_ids = torch.arange(h, device=q.device) // (h // hk)
    scores = torch.einsum("qhd,khd->hqk", q[rows].float(), k_lin[:, head_ids].float()) / math.sqrt(d)
    key_idx = torch.arange(sk, device=q.device)[None, None, :]
    row_idx = torch.tensor(rows, device=q.device)[None, :, None]
    scores = scores.masked_fill(key_idx > row_idx + (sk - sq), float("-inf"))
    ref = torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), v_lin[:, head_ids].float())
    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    assert (out[rows].float() - ref).abs().max().item() < tol


@pytest.mark.skipif(
    cuda_cap != 89 or DISABLE_HDIM256 or DISABLE_FP8 or DISABLE_PAGEDKV
    or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE",
    reason="requires SM89 FP8 HD256 paged KV with variable cache lengths",
)
@pytest.mark.parametrize("d", [208, 224, 240, 256])
@pytest.mark.parametrize("window", [-1] if DISABLE_LOCAL else [-1, 127])
@pytest.mark.parametrize("splits", [1] if DISABLE_SPLIT else [0, 1, 7])
def test_flash_attn_fp8_hd256_paged_decode(d, window, splits):
    torch.manual_seed(47)
    lengths = torch.tensor([1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 257], device="cuda", dtype=torch.int32)
    batch, page, columns = lengths.numel(), 128, 3
    table = torch.randperm(batch * columns, device="cuda", dtype=torch.int32).view(batch, columns)
    q = torch.randn(batch, 1, 32, d, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    kv = torch.randn(batch * columns, page, 2, 1, d, device="cuda", dtype=torch.bfloat16).to(torch.float8_e4m3fn)
    k, v = kv.unbind(2)

    def run(k, v, pages):
        return flash_attn_with_kvcache(
            q, k, v, cache_seqlens=lengths, page_table=pages, window_size=(window, -1),
            num_splits=splits, return_softmax_lse=True,
        )[:2]

    # Re-express each physical page as four 32-token pages. This preserves
    # the logical sequence and split policy but uses the per-column loader.
    small_pages = table.unsqueeze(-1) * 4 + torch.arange(4, dtype=torch.int32, device="cuda")
    ref, ref_lse = run(k.reshape(-1, 32, 1, d), v.reshape(-1, 32, 1, d), small_pages.flatten(1))
    out, lse = run(k, v, table)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    torch.testing.assert_close(lse, ref_lse, rtol=0, atol=0)


@pytest.mark.skipif(DISABLE_BACKWARD or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE" or 128 not in COMPILED_HDIMS, reason="requires backward and varlen")
@pytest.mark.parametrize("packed", [(False, False, False), (True, False, False), (False, True, True)])
@pytest.mark.parametrize("causal", [False, True])
def test_flash_attn_bwd_seqused(packed, causal):
    # Backward with seqused_q/seqused_k, both padded and mixed with cu_seqlens.
    torch.manual_seed(0)
    q_lengths = [64, 17, 131]
    k_lengths = [70, 33, 195]
    batch_size, max_q, max_k, heads, kv_heads, d = len(q_lengths), 192, 256, 4, 2, 128
    padded = [torch.randn(batch_size, s, h, d, device="cuda", dtype=torch.bfloat16)
              for s, h in ((max_q, heads), (max_k, kv_heads), (max_k, kv_heads))]
    dout = torch.randn_like(padded[0])
    cu_q = torch.tensor([0, *itertools.accumulate(q_lengths)], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, *itertools.accumulate(k_lengths)], device="cuda", dtype=torch.int32)
    seq_q = torch.tensor(q_lengths, device="cuda", dtype=torch.int32)
    seq_k = torch.tensor(k_lengths, device="cuda", dtype=torch.int32)

    def pack(tensor, lengths, is_packed):
        if not is_packed:
            return tensor.detach().clone()
        return torch.cat([tensor[i, :n] for i, n in enumerate(lengths)], dim=0).detach().clone()

    def valid(tensor, batch, lengths, is_packed):
        if not is_packed:
            return tensor[batch : batch + 1, : lengths[batch]]
        start = sum(lengths[:batch])
        return tensor[start : start + lengths[batch]].unsqueeze(0)

    inputs = [pack(x, ls, p).requires_grad_() for x, ls, p in zip(padded, (q_lengths, k_lengths, k_lengths), packed)]
    dout_in = pack(dout, q_lengths, packed[0])
    if any(packed):
        out = flash_attn_varlen_func(
            *inputs,
            cu_q if packed[0] else None,
            cu_k if packed[1] else None,
            max(q_lengths),
            max(k_lengths),
            seqused_q=None if packed[0] else seq_q,
            seqused_k=None if packed[1] else seq_k,
            causal=causal,
        )
        grads = torch.autograd.grad(out, inputs, dout_in)
    else:
        out, lse = torch.ops.flash_attn_3.fwd(
            *inputs,
            seqused_q=seq_q,
            seqused_k=seq_k,
            softmax_scale=d ** -0.5,
            is_causal=causal,
            window_size_left=-1,
            window_size_right=0 if causal else -1,
            num_splits=1,
        )[:2]
        dq, dk, dv = [torch.empty_like(x) for x in inputs]
        torch.ops.flash_attn_3.bwd(
            dout_in, *inputs, out, lse, dq, dk, dv,
            seqused_q=seq_q,
            seqused_k=seq_k,
            softmax_scale=d ** -0.5,
            is_causal=causal,
            window_size_left=-1,
            window_size_right=0 if causal else -1,
        )
        grads = (dq, dk, dv)

    lengths = (q_lengths, k_lengths, k_lengths)
    for batch in range(batch_size):
        refs = [valid(x, batch, ls, False).float().requires_grad_() for x, ls in zip(padded, lengths)]
        out_ref, _ = attention_ref(*refs, causal=causal)
        grads_ref = torch.autograd.grad(out_ref, refs, valid(dout, batch, q_lengths, False))
        for got, want, ls, p in zip(grads, grads_ref, lengths, packed):
            actual = valid(got, batch, ls, p).float()
            assert (actual - want).norm() < 0.015 * want.norm()
        for grad, ls, p in zip(grads, lengths, packed):
            if not p:
                assert grad[batch, ls[batch]:].count_nonzero() == 0


@pytest.mark.skipif(cuda_cap != 89 or DISABLE_HDIM128 or DISABLE_FP16, reason="requires SM89 FP16 HD128")
@pytest.mark.parametrize("seqlen_k,kv_heads", [(4096, 16), (4224, 16), (4096, 4), (4112, 8)])
def test_flash_attn_hd128_fp16_recompute(seqlen_k, kv_heads):
    # Replay the same graph with and without a late score spike that requires rescaling.
    torch.manual_seed(153)
    q, k, v = [torch.randn(2, s, h, 128, device="cuda", dtype=torch.float16)
               for s, h in ((4096, 16), (seqlen_k, kv_heads), (seqlen_k, kv_heads))]
    head_ids = torch.arange(16, device=q.device) // (16 // kv_heads)
    q[..., 0] = 1
    original = k[:, 23, :, 0].clone()
    rows = [0, 2035, 4095]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        flash_attn_func(q, k, v, num_splits=1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            out, lse = flash_attn_func(q, k, v, num_splits=1, return_attn_probs=True)
        for spike in (True, False):
            k[:, 23, :, 0].copy_(torch.full_like(original, 220) if spike else original)
            graph.replay()
            scores = (q[:, rows].double().transpose(1, 2) @ k[:, :, head_ids].double().permute(0, 2, 3, 1)) * 128 ** -0.5
            expected = (scores.softmax(-1) @ v[:, :, head_ids].double().transpose(1, 2)).transpose(1, 2)
            torch.testing.assert_close(out[:, rows].double(), expected, rtol=0.002, atol=0.002)
            torch.testing.assert_close(lse[:, :, rows].double(), scores.logsumexp(-1), rtol=2e-6, atol=2e-5)


@pytest.mark.skipif(cuda_cap != 89 or DISABLE_HDIM128, reason="requires SM89 HD128")
def test_flash_attn_hd128_bf16_skip_softmax_cancellation():
    # Keep row_max unchanged when every element satisfies z <= 8.0 (matching Softmax::max_get_scale_skip)
    # even if the 16-column thread probability sum exceeds 256.
    q = torch.zeros(2, 4096, 16, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros(2, 4096, 16, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.zeros(2, 4096, 16, 128, device="cuda", dtype=torch.bfloat16)
    q[..., 0] = 8.0
    k[:, 0:64:2, :, 0] = 5.28125
    k[:, 1:64:2, :, 0] = 6.34375
    v[:, 0:64:2, :, 0] = 16.0
    v[:, 1:64:2, :, 0] = -7.5625
    out = flash_attn_func(q, k, v, causal=False, num_splits=1)
    scores = (q[0, :1, 0].double() @ k[0, :, 0].double().T) * (128 ** -0.5)
    expected = (scores.softmax(-1) @ v[0, :, 0].double())[0, 0].item()
    got = out[0, 0, 0, 0].item()
    assert abs(got - expected) < 5e-5, f"expected ~{expected:.8f}, got {got:.8f}"


@pytest.mark.skipif(128 not in COMPILED_HDIMS, reason="requires HD128")
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16])
)
@pytest.mark.parametrize("seqlen_k", [4097, 4103, 4111])
@pytest.mark.parametrize("varlen", [False, True])
def test_flash_attn_hd128_partial_tail_and_rescale(dtype, seqlen_k, varlen):
    if (
        varlen
        and os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE"
    ):
        pytest.skip("varlen disabled")
    torch.manual_seed(211)
    sq, nh, nhk, d = 4096, 16, 8, 128
    q = torch.randn(1, sq, nh, d, device="cuda", dtype=dtype)
    k = torch.randn(1, seqlen_k, nhk, d, device="cuda", dtype=dtype)
    v = torch.randn(1, seqlen_k, nhk, d, device="cuda", dtype=dtype)
    # Inject a late interior score spike after the tiny partial tail tile.
    q[:, 0:32, :, 0] = 8.0
    k[:, 1024:1040, :, 0] = 12.0
    if varlen:
        cu_q = torch.tensor([0, sq], device="cuda", dtype=torch.int32)
        cu_k = torch.tensor([0, seqlen_k], device="cuda", dtype=torch.int32)
        out, lse = flash_attn_varlen_func(
            q.squeeze(0), k.squeeze(0), v.squeeze(0), cu_q, cu_k, sq, seqlen_k,
            causal=False, num_splits=1, return_attn_probs=True,
        )[:2]
        out = out.unsqueeze(0)
        lse = lse.unsqueeze(0)
    else:
        out, lse = flash_attn_func(
            q, k, v, causal=False, num_splits=1, return_attn_probs=True
        )[:2]
    rows = [0, 15, 2048, sq - 1]
    h_idx = torch.arange(nh, device=q.device) // (nh // nhk)
    scores = (
        q[:, rows].double().transpose(1, 2)
        @ k[:, :, h_idx].double().permute(0, 2, 3, 1)
    ) * (d ** -0.5)
    expected = (
        scores.softmax(-1) @ v[:, :, h_idx].double().transpose(1, 2)
    ).transpose(1, 2)
    tol = 0.02 if dtype == torch.bfloat16 else 0.003
    torch.testing.assert_close(
        out[:, rows].double(), expected, rtol=tol, atol=tol
    )
    torch.testing.assert_close(
        lse[:, :, rows].double(), scores.logsumexp(-1), rtol=2e-5, atol=2e-4
    )


@pytest.mark.skipif(128 not in COMPILED_HDIMS, reason="requires HD128")
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16])
)
def test_flash_attn_hd128_unpaired_query_tile(dtype):
    # Odd heads and 97 query tiles leave one tile without a partner.
    # Uniform probabilities must cancel alternating 64-row V tiles exactly.
    q = torch.zeros(1, 97 * 128 - 1, 5, 128, device="cuda", dtype=dtype)
    k = torch.zeros(1, 32768, 5, 128, device="cuda", dtype=dtype)
    v = torch.ones_like(k)
    v.view(1, -1, 128, 5, 128)[:, :, 64:].neg_()
    for _ in range(8):
        out = flash_attn_func(q, k, v, num_splits=1)
        assert torch.count_nonzero(out[:, -127:]).item() == 0


requires_sm89_d256_forward = pytest.mark.skipif(
    not is_sm89_ppu
    or os.getenv("FLASH_ATTENTION_DISABLE_SM8x") == "TRUE" or os.getenv("FLASH_ATTENTION_DISABLE_SM89") == "TRUE"
    or DISABLE_HDIM256 or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE",
    reason="requires PPU SM89 HD256",
)


def _d256_forward_with_dispatch_check(run, expected_team):
    with torch.profiler.profile() as profiler:
        result = run()
        torch.accelerator.synchronize()
    kernels = [event.name for event in profiler.events()
               if event.device_type != torch.autograd.DeviceType.CPU]
    assert kernels, "the profiler did not record a device launch"
    teams = [name for name in kernels if "FlashAttnFwdD256Team" in name]
    compact = any("D256PackedGQAScheduler" in name for name in kernels)
    if expected_team == "compact_pack":
        assert compact and not teams, kernels
    elif expected_team == "direct_pack":
        assert any("FlashAttnFwdSm80" in name and "SingleTileScheduler<false, false, true," in name
                   for name in kernels), kernels
    elif expected_team is None:
        assert not teams and not compact, kernels
    else:
        varlen, single_kv = (str(flag).lower() for flag in expected_team)
        specialization = rf"SingleTileScheduler<{varlen},[^>]*>,\s*{single_kv}>"
        assert any(re.search(specialization, name) for name in teams), kernels
    return result


@requires_sm89_d256_forward
@pytest.mark.parametrize("layout,q_lengths,k_lengths,pack_gqa,expect_team", [
    ("fixed", (2049, 2049), (2049, 2049), False, True),
    ("fixed", (129, 129), (65, 65), False, True),
    ("varlen", (1,), (1,), False, True),
    ("varlen", (8193,), (8193,), False, True),
    ("varlen", (129, 513, 2048), (129, 513, 2048), False, True),
    ("varlen", (129, 257, 1025), (0, 129, 1025), False, True),
    ("varlen", (8193, 8193), (8193, 8193), False, True),
    ("fixed", (8,) * 8, (2048,) * 8, None, True),
    ("fixed", (8,) * 64, (2048,) * 64, None, DISABLE_PACKGQA),
    ("fixed", (8,) * 64, (2048,) * 64, False, True),
    ("fixed", (129,) * 32, (65,) * 32, None, DISABLE_PACKGQA),
    ("fixed", (1,) * 4, (1,) * 4, None, False),
    ("fixed", (7,) * 12, (7,) * 12, None, False if DISABLE_PACKGQA else "direct_pack"),
    ("fixed", (16,) * 13, (16,) * 13, None, "direct_pack"),
    ("fixed", (49,) * 10, (49,) * 10, None, "direct_pack"),
    ("fixed", (40,) * 8, (40,) * 8, None, "single_kv"),
    ("fixed", (48,) * 8, (48,) * 8, False, "single_kv"),
    ("fixed", (49,) * 8, (49,) * 8, False, True),
    ("fixed", (40,) * 8, (48,) * 8, False, True),
    ("varlen", (40,) * 8, (40,) * 8, False, True),
    ("fixed", (56,) * 128, (56,) * 128, None, False),
    ("fixed", (64,) * 128, (64,) * 128, None, False),
    ("fixed", (64,) * 32, (64,) * 32, None, True),
    ("fixed", (41,) * 128, (41,) * 128, None, DISABLE_PACKGQA),
    ("fixed", (80,) * 14, (80,) * 14, None, "direct_pack"),
    ("fixed", (104,) * 17, (104,) * 17, None, "direct_pack"),
    ("fixed", (97,) * 18, (97,) * 18, None, "direct_pack"),
    ("fixed", (81,) * 19, (81,) * 19, None, "direct_pack"),
    ("fixed", (81,) * 19, (81,) * 19, False, True),
    ("fixed", (104,) * 17, (104,) * 17, True, False),
    ("fixed", (113,) * 18, (113,) * 18, None, True),
    ("fixed", (81,) * 20, (81,) * 20, None, DISABLE_PACKGQA),
    ("fixed", (89,) * 39, (89,) * 39, None, DISABLE_PACKGQA),
    ("fixed", (96,) * 32, (96,) * 32, None, True),
    ("fixed", (112,) * 32, (112,) * 32, None, True),
    ("fixed", (96,) * 128, (96,) * 128, None, DISABLE_PACKGQA),
    ("fixed", (113,) * 128, (113,) * 128, None, False),
    ("fixed", (120,) * 160, (120,) * 160, None, False),
    ("fixed", (65,) * 64, (65,) * 64, None, DISABLE_PACKGQA),
    ("fixed", (65,) * 64, (65,) * 64, False, True),
    ("fixed", (73,) * 128, (73,) * 128, None, DISABLE_PACKGQA),
    ("fixed", (128,) * 64, (128,) * 64, None, True),
    ("varlen", (16,) * 16, (8192,) * 16, None, DISABLE_PACKGQA),
    ("varlen", (64,) * 32, (2048,) * 32, None, True),
    ("varlen", (65,) * 32, (2048,) * 32, None, DISABLE_PACKGQA),
    ("varlen", (3,) * 255 + (1025,), (3,) * 255 + (1025,), None, DISABLE_PACKGQA),
    ("varlen", (64,) * 63 + (1536,), (64,) * 63 + (1536,), None, True),
    ("varlen", (2048,) + (32,) * 63, (2048,) + (32,) * 63, None, True),
    ("varlen", (64,) * 63 + (2048,), (64,) * 63 + (2048,), None, True),
    ("varlen", (32,) * 255 + (4096,), (32,) * 255 + (4096,), None, True),
    ("varlen", (64,) * 255 + (4096,), (64,) * 255 + (4096,), None, True),
    ("varlen", (64,) * 255 + (4097,), (64,) * 255 + (4097,), None, True),
    ("varlen", (65,) * 255 + (4096,), (65,) * 255 + (4096,), None, "compact_pack"),
    ("varlen", (4097,) + (65,) * 255, (4097,) + (65,) * 255, None, "compact_pack"),
    ("varlen", (66,) * 255 + (4097,), (66,) * 255 + (4097,), None, "compact_pack"),
    ("varlen", (97,) * 255 + (4097,), (97,) * 255 + (4097,), None, "compact_pack"),
    ("varlen", (4097,) + (97,) * 255, (4097,) + (97,) * 255, None, "compact_pack"),
    ("varlen", (0, 194) * 127 + (97, 4097), (0, 194) * 127 + (97, 4097), None, "compact_pack"),
    ("varlen", (97,) * 255 + (4097,), (97,) * 255 + (4097,), False, True),
    ("varlen", (97,) * 255 + (4097,), (97,) * 255 + (4097,), True, False),
    ("varlen", (113,) * 255 + (4097,), (113,) * 255 + (4097,), None, True),
    ("varlen", (129,) * 255 + (4097,), (129,) * 255 + (4097,), None, "compact_pack"),
    ("varlen", (65,) * 63 + (4097,), (65,) * 63 + (4097,), None, True),
    ("varlen", (23,) * 63 + (2048,), (23,) * 63 + (2048,), None, DISABLE_PACKGQA),
    ("varlen", (24,) * 63 + (2048,), (24,) * 63 + (2048,), None, True),
    ("varlen", (31,) * 63 + (2048,), (31,) * 63 + (2048,), None, True),
    ("varlen", (0, 64) * 31 + (32, 2048), (0, 64) * 31 + (32, 2048), None, True),
    ("varlen", (24, 72) * 95 + (48, 3072), (24, 72) * 95 + (48, 3072), None, DISABLE_PACKGQA),
    ("varlen", (32,) * 191 + (3072,), (32,) * 191 + (3072,), None, True),
    ("varlen", (0, 1, 63, 65, 128, 0), (0, 1, 63, 65, 128, 0), False, True),
    ("varlen", (65,) * 63 + (2048,), (65,) * 63 + (2048,), None, DISABLE_PACKGQA),
    ("varlen", (64,) * 63 + (1025,), (64,) * 63 + (1025,), None, DISABLE_PACKGQA),
    ("varlen", (3,) * 255 + (4096,), (3,) * 255 + (4096,), None, DISABLE_PACKGQA),
    ("varlen", (64,) * 63 + (2048,), (32,) * 63 + (2048,), None, DISABLE_PACKGQA),
    ("varlen", (8193,) + (3,) * 255, (8193,) + (3,) * 255, None, True),
])
def test_d256_causal_training_forward(layout, q_lengths, k_lengths, pack_gqa, expect_team):
    torch.manual_seed(0)
    options = {"device": torch.accelerator.current_accelerator(), "dtype": torch.bfloat16}
    kwargs = {"causal": True, "num_splits": 1, "pack_gqa": pack_gqa, "return_attn_probs": True}
    offsets_q = list(itertools.accumulate(q_lengths, initial=0))
    if layout == "fixed":
        q = torch.randn(len(q_lengths), q_lengths[0], 16, 256, **options)
        k, v = (torch.randn(len(k_lengths), k_lengths[0], 2, 256, **options) for _ in range(2))
        op, args = flash_attn_func, (q, k, v)
    else:
        offsets_k = list(itertools.accumulate(k_lengths, initial=0))
        cu_q = torch.tensor(offsets_q, device=options["device"], dtype=torch.int32)
        cu_k = cu_q if q_lengths == k_lengths else torch.tensor(offsets_k, device=options["device"], dtype=torch.int32)
        q = torch.randn(offsets_q[-1], 16, 256, **options)
        k, v = (torch.randn(offsets_k[-1], 2, 256, **options) for _ in range(2))
        op, args = flash_attn_varlen_func, (q, k, v, cu_q, cu_k, max(q_lengths), max(k_lengths))

    packed = layout == "varlen" and len(q_lengths) > 1
    expected = (packed or max(k_lengths) >= 8192, False) if expect_team else None
    if expect_team == "single_kv":
        expected = (False, True)
    elif expect_team in ("direct_pack", "compact_pack") and not DISABLE_PACKGQA:
        expected = expect_team
    output, lse = _d256_forward_with_dispatch_check(lambda: op(*args, **kwargs), expected)
    again, lse_again = op(*args, **kwargs)
    reference, reference_lse = op(*args, **kwargs, sm_margin=1)
    assert torch.equal(output.view(torch.int16), again.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), lse_again.view(torch.int32))
    delta = torch.linalg.vector_norm(output.float() - reference.float())
    assert delta <= 0.004 * torch.linalg.vector_norm(reference.float())
    torch.testing.assert_close(lse, reference_lse, rtol=0.0005, atol=0.002)

    for batch, (sq, sk) in enumerate(zip(q_lengths, k_lengths)):
        masked_rows = max(sq - sk, 0)
        if masked_rows == 0:
            continue
        if layout == "fixed":
            masked_out, masked_lse = output[batch, :masked_rows], lse[batch, :, :masked_rows]
        else:
            rows = slice(offsets_q[batch], offsets_q[batch] + masked_rows)
            masked_out, masked_lse = output[rows], lse[:, rows]
        assert torch.count_nonzero(masked_out).item() == 0
        assert torch.isneginf(masked_lse).all().item()


@requires_sm89_d256_forward
@pytest.mark.parametrize("heads,kv_heads,causal,length,expected", [
    (4, 2, True, 2047, False),
    (4, 2, True, 4096, True),
    (4, 2, False, 4096, True),
    (4, 1, True, 2048, True),
    (6, 2, True, 4097, True),
    (3, 1, True, 4096, False),
    (4, 4, False, 4096, False),
    (2, 1, True, 2049, False),
    (2, 1, False, 2049, True),
    (8, 4, False, 2049, True),
    (12, 4, True, 4097, True),
    (16, 2, False, 2048, True),
    (16, 8, True, 8192, True),
    (32, 2, True, 2048, True),
    (32, 2, False, 2049, True),
    (32, 16, False, 2049, True),
    (64, 4, True, 2048, True),
    (2, 1, True, 8193, True),
    (2, 1, False, 8193, True),
    (1, 1, False, 4096, False),
])
def test_d256_causal_training_forward_dense_gqa(heads, kv_heads, causal, length, expected):
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, length, h, 256, dtype=torch.bfloat16, device=torch.accelerator.current_accelerator())
               for h in (heads, kv_heads, kv_heads))

    def run(margin=0):
        return flash_attn_func(q, k, v, causal=causal, num_splits=1, return_attn_probs=True, sm_margin=margin)

    team = (causal and (length >= 8192 or heads % 4 != 0), False) if expected else None
    out, lse = _d256_forward_with_dispatch_check(run, team)
    again, again_lse = run()
    assert torch.equal(out.view(torch.int16), again.view(torch.int16))
    assert torch.equal(lse.view(torch.int32), again_lse.view(torch.int32))
    ref, ref_lse = run(margin=1)
    assert (out.float() - ref.float()).norm() <= 0.004 * ref.float().norm()
    torch.testing.assert_close(lse, ref_lse, rtol=0.0005, atol=0.002)


@requires_sm89_d256_forward
def test_d256_training_fwd_large_stride():
    # A truncated descriptor sees the zero padding instead of row 1.
    opts = {"device": torch.accelerator.current_accelerator(), "dtype": torch.bfloat16}
    stride = (1 << 32) + 8192
    storage = torch.empty(stride + 8192, **opts)
    storage[:16384].zero_()
    storage[stride:].fill_(1)
    q = storage.as_strided((2, 2, 16, 256), (4096, stride, 256, 1))
    k = torch.zeros(2, 2, 2, 256, **opts)
    k[:, 1].fill_(1)
    for pack in ((None, False) if DISABLE_PACKGQA else (None, False, True)):
        out, lse = flash_attn_func(q, k, k, causal=True, num_splits=1, pack_gqa=pack, return_attn_probs=True)
        torch.testing.assert_close(out, q.contiguous(), rtol=0, atol=0)
        torch.testing.assert_close(lse, q[..., 0].transpose(1, 2).float() * 16, rtol=0, atol=1e-5)


@requires_sm89_d256_forward
@pytest.mark.parametrize("batch", [65535, 65536])
def test_d256_training_fwd_grid_z_limit(batch):
    options = {"device": torch.accelerator.current_accelerator(), "dtype": torch.bfloat16}
    q = torch.zeros(1, 2, 16, 256, **options).expand(batch, -1, -1, -1)
    k = torch.zeros(1, 2, 2, 256, **options).expand(batch, -1, -1, -1)
    v = torch.zeros(1, 2, 2, 256, **options)
    v[:, 1].fill_(2)
    v = v.expand(batch, -1, -1, -1)
    expected_team = (False, True) if batch == 65535 else None
    output, lse = _d256_forward_with_dispatch_check(
        lambda: flash_attn_func(q, k, v, causal=True, num_splits=1, pack_gqa=False, return_attn_probs=True),
        expected_team,
    )
    expected_out = torch.tensor([0, 1], **options).view(1, 2, 1, 1).expand(2, 2, 16, 256)
    expected_lse = torch.tensor([0., math.log(2)], device=q.device).view(1, 1, 2).expand(2, 16, 2)
    torch.testing.assert_close(output[[0, -1]], expected_out, rtol=0, atol=0)
    torch.testing.assert_close(lse[[0, -1]], expected_lse, rtol=0, atol=1e-5)


def test_flash3_bw_compatibility() -> None:
    # Let's try to always stay backward compatible! This will make life easier
    # for downstream libaries, users, and exported models.
    # 1/ Instead of removing arguments, error out if their value is no longer supported
    # 2/ When adding arguments, add them at the end with a default value
    assert torch.ops.flash_attn_3.fwd.default._schema.is_backward_compatible_with(parse_schema(
        "flash_attn_3::fwd(Tensor q, Tensor k, Tensor v, Tensor(k_new!)? k_new=None, "
        "Tensor(v_new!)? v_new=None, Tensor? q_v=None, Tensor(out!)? out=None, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, "
        "Tensor? cu_seqlens_k_new=None, Tensor? seqused_q=None, Tensor? seqused_k=None, "
        "int? max_seqlen_q=None, int? max_seqlen_k=None, Tensor? page_table=None, "
        "Tensor? kv_batch_idx=None, Tensor? leftpad_k=None, Tensor? rotary_cos=None, Tensor? rotary_sin=None, "
        "Tensor? seqlens_rotary=None, Tensor? q_descale=None, Tensor? k_descale=None, Tensor? v_descale=None, "
        "float? softmax_scale=None, bool is_causal=False, int window_size_left=-1, int window_size_right=-1, "
        "int attention_chunk=0, float softcap=0., bool is_rotary_interleaved=False, "
        "Tensor? scheduler_metadata=None, int num_splits=0, bool? pack_gqa=None, int sm_margin=0) "
        "-> (Tensor(out!), Tensor, Tensor, Tensor)"
    ))
    assert torch.ops.flash_attn_3.bwd.default._schema.is_backward_compatible_with(parse_schema(
        "flash_attn_3::bwd(Tensor dout, Tensor q, Tensor k, Tensor v, Tensor out, Tensor softmax_lse, "
        "Tensor(dq!)? dq=None, Tensor(dk!)? dk=None, Tensor(dv!)? dv=None, Tensor? cu_seqlens_q=None, "
        "Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, int? max_seqlen_q=None, "
        "int? max_seqlen_k=None, float? softmax_scale=None, bool is_causal=False, int window_size_left=-1, "
        "int window_size_right=-1, float softcap=0., bool deterministic=False, int sm_margin=0) "
        "-> (Tensor(dq!), Tensor(dk!), Tensor(dv!), Tensor, Tensor, Tensor, Tensor, Tensor)"
    ))
    assert torch.ops.flash_attn_3.fwd_combine.default._schema.is_backward_compatible_with(parse_schema(
        "flash_attn_3::fwd_combine(Tensor out_partial, Tensor lse_partial, Tensor(out!)? out=None, "
        "ScalarType? out_dtype=None) -> (Tensor(out!), Tensor)"
    ))
    assert torch.ops.flash_attn_3.get_scheduler_metadata.default._schema.is_backward_compatible_with(parse_schema(
        "flash_attn_3::get_scheduler_metadata(int batch_size, int max_seqlen_q, int max_seqlen_k, "
        "int num_heads, int num_heads_k, int headdim, int headdim_v, ScalarType qkv_dtype, Tensor seqused_k, "
        "Tensor? cu_seqlens_q=None, Tensor? cu_seqlens_k=None, Tensor? cu_seqlens_k_new=None, "
        "Tensor? seqused_q=None, Tensor? leftpad_k=None, int? page_size=None, int max_seqlen_k_new=0, "
        "bool is_causal=False, int window_size_left=-1, int window_size_right=-1, "
        "int attention_chunk=0, bool has_softcap=False, int num_splits=0, bool? pack_gqa=None, "
        "int sm_margin=0) -> Tensor"
    ))


@pytest.mark.skipif(DISABLE_HDIM128, reason="hdim 128 is disabled")
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16]),
)
@pytest.mark.parametrize("varlen", [False, True], ids=["fixed", "varlen"])
@pytest.mark.parametrize("kv_heads,causal,pack_gqa,softcap,seq_q", [
    (32, False, False, 0.0, 513),
    (8, False, False, 0.0, 513),
    (32, True, False, 0.0, 513),
    pytest.param(4, False, True, 50.0, 48, marks=pytest.mark.skipif(
        DISABLE_PACKGQA or DISABLE_SOFTCAP,
        reason="pack_gqa or softcap is disabled",
    )),
    pytest.param(4, False, True, 50.0, 513, marks=pytest.mark.skipif(
        DISABLE_PACKGQA or DISABLE_SOFTCAP,
        reason="pack_gqa or softcap is disabled",
    )),
])
@torch.inference_mode()
def test_flash_attn_hd128_forward(
    dtype, varlen, kv_heads, causal, pack_gqa, softcap, seq_q,
):
    if varlen and os.getenv("FLASH_ATTENTION_DISABLE_VARLEN") == "TRUE":
        pytest.skip("varlen is disabled")
    torch.manual_seed(700)
    heads, seq_k = 32, 577 if causal else 257
    q = (4.0 if softcap > 0 else 1.0) * torch.randn(
        2, seq_q, heads, 128, device="cuda", dtype=dtype,
    )
    k = torch.randn(2, seq_k, kv_heads, 128, device="cuda", dtype=dtype)
    v = torch.randn_like(k)
    opts = dict(
        causal=causal, pack_gqa=pack_gqa, softcap=softcap,
        num_splits=1, return_attn_probs=True,
    )
    if varlen:
        q0, q2, k0, k2 = seq_q, seq_q - 5, seq_k, seq_k - 9
        cu_q = torch.tensor(
            [0, q0, q0, q0 + q2], device="cuda", dtype=torch.int32
        )
        cu_k = torch.tensor(
            [0, k0, k0, k0 + k2], device="cuda", dtype=torch.int32
        )
        out, lse = flash_attn_varlen_func(
            q.flatten(0, 1)[:q0 + q2], k.flatten(0, 1)[:k0 + k2],
            v.flatten(0, 1)[:k0 + k2], cu_q, cu_k, seq_q, seq_k, **opts,
        )
        items = [
            (out[:q0].unsqueeze(0), lse[:, :q0].unsqueeze(0),
             q[:1], k[:1], v[:1]),
            (out[q0:].unsqueeze(0), lse[:, q0:].unsqueeze(0),
             q[1:, :q2], k[1:, :k2], v[1:, :k2]),
        ]
    else:
        out, lse = flash_attn_func(q, k, v, **opts)
        items = [(out, lse, q, k, v)]

    tol = 2e-2 if dtype == torch.bfloat16 else 3e-3
    for out_i, lse_i, q_i, k_i, v_i in items:
        out_ref, _ = attention_ref(
            q_i.float(), k_i.float(), v_i.float(),
            causal=causal, softcap=softcap,
        )
        assert torch.isfinite(out_i).all() and torch.isfinite(lse_i).all()
        assert (out_i.float() - out_ref).abs().max().item() < tol
        k_rep = repeat(
            k_i.float(), "b s h d -> b s (h g) d", g=heads // kv_heads
        )
        scores = torch.einsum("bqhd,bkhd->bhqk", q_i.float(), k_rep) / 128**0.5
        if softcap > 0:
            scores = torch.tanh(scores / softcap) * softcap
        if causal:
            sq_i, sk_i = q_i.shape[1], k_i.shape[1]
            mask = torch.ones((sq_i, sk_i), dtype=torch.bool, device=q.device)
            scores = scores.masked_fill(
                mask.triu(sk_i - sq_i + 1), float("-inf")
            )
        assert (lse_i - scores.logsumexp(dim=-1)).abs().max().item() <= 1e-2


@pytest.mark.skipif(
    not is_sm89_ppu or ENABLE_FP8_E5M2,
    reason="verifies builds without fp8_e5m2 reject float8_e5m2 cleanly",
)
def test_flash_attn_fp8_e5m2_disabled_error():
    q = torch.zeros(1, 16, 4, 128, device="cuda", dtype=torch.float8_e5m2)
    if DISABLE_FP8:
        expected_msg = r"does not support FP8\."
    elif DISABLE_SM89 or DISABLE_SM8x:
        expected_msg = r"does not support fp8_e5m2\.$"
    else:
        expected_msg = "FLASH_ATTENTION_ENABLE_FP8_E5M2=TRUE"
    with pytest.raises(RuntimeError, match=expected_msg):
        flash_attn_func(q, q, q)


@pytest.mark.skipif(
    not ENABLE_FP8_E5M2 or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE",
    reason="requires SM89 build with FLASH_ATTENTION_ENABLE_FP8_E5M2=TRUE and varlen",
)
@pytest.mark.parametrize("d", [d for d in COMPILED_HDIMS if d != 96])
@pytest.mark.parametrize("sq", [1, 64])
@pytest.mark.parametrize("page_size", [None] + ([16, 64] if not DISABLE_PAGEDKV else []))
@pytest.mark.parametrize("num_splits", [1] if DISABLE_SPLIT else [0, 1, 4])
def test_flash_attn_fp8_e5m2_kvcache(d, sq, page_size, num_splits):
    torch.manual_seed(42)
    device = "cuda"
    b, max_sk, h, hk = 2, 512, 8, 2
    seqlens = torch.tensor([193, 480], dtype=torch.int32, device=device)
    # Scale > 448 exceeds E4M3fn max (448) to verify E5M2 dynamic range end-to-end.
    # sq=1 exercises M16 decode; sq=64 exercises multi-warp tiles including d=256 Fp8PvNsplit.
    q = (torch.randn(b, sq, h, d, device=device) * 500.0).to(torch.float8_e5m2)
    k_full = (torch.randn(b, max_sk, hk, d, device=device) * 500.0).to(torch.float8_e5m2)
    v_full = (torch.randn(b, max_sk, hk, d, device=device) * 1000.0).to(torch.float8_e5m2)
    qd = torch.full((b, hk), 1e-3, device=device, dtype=torch.float32)
    kd = torch.full((b, hk), 1e-3, device=device, dtype=torch.float32)
    vd = torch.full((b, hk), 1e-3, device=device, dtype=torch.float32)
    if page_size is None:
        k_cache, v_cache, page_table = k_full, v_full, None
    else:
        blocks_per_seq = max_sk // page_size
        num_blocks = b * blocks_per_seq
        page_table = torch.randperm(num_blocks, dtype=torch.int32, device=device).view(b, blocks_per_seq)
        k_cache = torch.empty(num_blocks, page_size, hk, d, device=device, dtype=torch.float8_e5m2)
        v_cache = torch.empty(num_blocks, page_size, hk, d, device=device, dtype=torch.float8_e5m2)
        for bi in range(b):
            for pi in range(blocks_per_seq):
                k_cache[page_table[bi, pi]] = k_full[bi, pi * page_size:(pi + 1) * page_size]
                v_cache[page_table[bi, pi]] = v_full[bi, pi * page_size:(pi + 1) * page_size]
    out, lse = flash_attn_with_kvcache(
        q, k_cache, v_cache,
        cache_seqlens=seqlens,
        page_table=page_table,
        causal=True,
        num_splits=num_splits,
        q_descale=qd, k_descale=kd, v_descale=vd,
        return_softmax_lse=True,
    )[:2]
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    assert torch.isfinite(lse).all()
    kpm = torch.arange(max_sk, device=device)[None, :] < seqlens[:, None]
    out_ref, _ = attention_ref(
        q.float(),
        k_full.float(),
        v_full.float(),
        key_padding_mask=kpm,
        causal=True,
        q_descale=qd,
        k_descale=kd,
        v_descale=vd,
    )
    assert (out.float() - out_ref.float()).abs().max().item() <= 5e-2
    assert (out.float() - out_ref.float()).abs().mean().item() <= 5e-3


@pytest.mark.skipif(
    not ENABLE_FP8_E5M2,
    reason="requires SM89 build with FLASH_ATTENTION_ENABLE_FP8_E5M2=TRUE",
)
def test_flash_attn_fp8_e5m2_parity_and_variants():
    torch.manual_seed(7)
    device = "cuda"
    varlen_ok = os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") != "TRUE"
    if not DISABLE_HDIM128:
        # 1) Deterministic E5M2 subnormal preservation (2^-16 < E4M3fn min 2^-9, no FTZ).
        q0 = torch.zeros(1, 16, 4, 128, device=device, dtype=torch.float8_e5m2)
        v_sub = torch.full((1, 64, 2, 128), 2.0 ** -16, device=device, dtype=torch.float8_e5m2)
        out_sub = flash_attn_func(q0, q0[:, :, :2].repeat(1, 4, 1, 1), v_sub)
        torch.testing.assert_close(
            out_sub.float(), torch.full_like(out_sub.float(), 2.0 ** -16), rtol=1e-2, atol=0.0
        )

        # 2) Bit-exact E4M3/E5M2 output + LSE parity on shared representable inputs.
        q = torch.randint(-3, 4, (2, 128, 8, 128), device=device).float() * 0.5
        k = torch.randint(-3, 4, (2, 128, 2, 128), device=device).float() * 0.5
        v = torch.randint(-3, 4, (2, 128, 2, 128), device=device).float() * 0.5
        softcap = 0.0 if DISABLE_SOFTCAP else 50.0
        window = (-1, -1) if DISABLE_LOCAL else (64, 0)
        for causal, sc, win in ((True, softcap, (-1, -1)), (False, 0.0, window)):
            o4, l4 = flash_attn_func(
                q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn),
                causal=causal, softcap=sc, window_size=win, return_attn_probs=True,
            )[:2]
            o5, l5 = flash_attn_func(
                q.to(torch.float8_e5m2), k.to(torch.float8_e5m2), v.to(torch.float8_e5m2),
                causal=causal, softcap=sc, window_size=win, return_attn_probs=True,
            )[:2]
            assert torch.equal(o4, o5)
            assert torch.equal(l4, l5)

        if varlen_ok and not DISABLE_PAGEDKV:
            # Paged split KV parity + AppendKV + non-interleaved rotary_dim=16 rejection.
            b, sk, ps = 2, 256, 64
            nb = b * (sk // ps)
            pt = torch.randperm(nb, dtype=torch.int32, device=device).view(b, sk // ps)
            kc = torch.randint(-3, 4, (nb, ps, 2, 128), device=device).float() * 0.5
            vc = torch.randint(-3, 4, (nb, ps, 2, 128), device=device).float() * 0.5
            qd = torch.randint(-3, 4, (b, 1, 8, 128), device=device).float() * 0.5
            sl = torch.tensor([131, 240], dtype=torch.int32, device=device)
            sp = 1 if DISABLE_SPLIT else 4
            o4, l4 = flash_attn_with_kvcache(
                qd.to(torch.float8_e4m3fn), kc.to(torch.float8_e4m3fn), vc.to(torch.float8_e4m3fn),
                cache_seqlens=sl, page_table=pt, causal=True, num_splits=sp, return_softmax_lse=True,
            )[:2]
            o5, l5 = flash_attn_with_kvcache(
                qd.to(torch.float8_e5m2), kc.to(torch.float8_e5m2), vc.to(torch.float8_e5m2),
                cache_seqlens=sl, page_table=pt, causal=True, num_splits=sp, return_softmax_lse=True,
            )[:2]
            assert torch.equal(o4, o5)
            assert torch.equal(l4, l5)

            if not DISABLE_APPENDKV:
                kn = torch.zeros(b, 1, 2, 128, device=device, dtype=torch.float8_e5m2)
                cos16 = torch.ones(sk, 8, device=device, dtype=torch.float8_e5m2)
                with pytest.raises(RuntimeError, match="divisible by 32"):
                    flash_attn_with_kvcache(
                        qd.to(torch.float8_e5m2), kc.to(torch.float8_e5m2), vc.to(torch.float8_e5m2),
                        k=kn, v=kn, rotary_cos=cos16, rotary_sin=cos16,
                        cache_seqlens=sl, page_table=pt, rotary_interleaved=False,
                    )

        if varlen_ok:
            cu_q = torch.tensor([0, 32, 96], dtype=torch.int32, device=device)
            cu_k = torch.tensor([0, 64, 160], dtype=torch.int32, device=device)
            vq = torch.randint(-3, 4, (96, 8, 128), device=device).float() * 0.5
            vk = torch.randint(-3, 4, (160, 2, 128), device=device).float() * 0.5
            vv = torch.randint(-3, 4, (160, 2, 128), device=device).float() * 0.5
            vo4, vl4 = flash_attn_varlen_func(
                vq.to(torch.float8_e4m3fn), vk.to(torch.float8_e4m3fn), vv.to(torch.float8_e4m3fn),
                cu_q, cu_k, 64, 96, causal=True, return_attn_probs=True,
            )[:2]
            vo5, vl5 = flash_attn_varlen_func(
                vq.to(torch.float8_e5m2), vk.to(torch.float8_e5m2), vv.to(torch.float8_e5m2),
                cu_q, cu_k, 64, 96, causal=True, return_attn_probs=True,
            )[:2]
            assert torch.equal(vo4, vo5)
            assert torch.equal(vl4, vl5)

    if not DISABLE_HDIM192:
        q = torch.randint(-3, 4, (2, 64, 8, 192), device=device).float() * 0.5
        k = torch.randint(-3, 4, (2, 128, 2, 192), device=device).float() * 0.5
        v = torch.randint(-3, 4, (2, 128, 2, 128), device=device).float() * 0.5
        o4, l4 = flash_attn_func(
            q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn),
            causal=True, return_attn_probs=True,
        )[:2]
        o5, l5 = flash_attn_func(
            q.to(torch.float8_e5m2), k.to(torch.float8_e5m2), v.to(torch.float8_e5m2),
            causal=True, return_attn_probs=True,
        )[:2]
        assert o5.shape == (2, 64, 8, 128)
        assert torch.equal(o4, o5)
        assert torch.equal(l4, l5)


def test_flash_attn_fp8_e5m2_fake_op():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from flash_attn_interface import _flash_attn_forward

    with FakeTensorMode():
        fq = torch.empty(2, 16, 8, 128, device="cuda", dtype=torch.float8_e5m2)
        fk = torch.empty(2, 32, 2, 128, device="cuda", dtype=torch.float8_e5m2)
        fv = torch.empty(2, 32, 2, 128, device="cuda", dtype=torch.float8_e5m2)
        fout, _, _, _ = _flash_attn_forward(fq, fk, fv, num_splits=1)
        assert fout.dtype == torch.bfloat16


def test_flash3_bwd_public_schema():
    expected = parse_schema(
        "flash_attn_3::bwd(Tensor dout, Tensor q, Tensor k, Tensor v, Tensor out, Tensor softmax_lse, "
        "Tensor(dq!)? dq=None, Tensor(dk!)? dk=None, Tensor(dv!)? dv=None, Tensor? cu_seqlens_q=None, "
        "Tensor? cu_seqlens_k=None, Tensor? seqused_q=None, Tensor? seqused_k=None, int? max_seqlen_q=None, "
        "int? max_seqlen_k=None, float? softmax_scale=None, bool is_causal=False, int window_size_left=-1, "
        "int window_size_right=-1, float softcap=0., bool deterministic=False, int sm_margin=0) "
        "-> (Tensor(dq!), Tensor(dk!), Tensor(dv!), Tensor, Tensor, Tensor, Tensor, Tensor)"
    )
    assert str(torch.ops.flash_attn_3.bwd.default._schema) == str(expected)


requires_sm89_d256_varlen_backward = pytest.mark.skipif(
    cuda_cap != 89 or not torch.cuda.get_device_name().startswith("ZW-")
    or DISABLE_BACKWARD or DISABLE_HDIM256
    or not hasattr(torch.ops.flash_attn_3, "_bwd_autograd")
    or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE",
    reason="requires the opt-in PPU SM89 D256 backward path",
)


@requires_sm89_d256_varlen_backward
def test_d256_private_bwd_requires_gradients():
    from flash_attn_interface import _flash_attn_backward

    qkv = tuple(torch.randn(1, 128, h, 256, device="cuda", dtype=torch.bfloat16) for h in (2, 1, 1))
    out, lse = flash_attn_func(*qkv, return_attn_probs=True)
    dout = torch.randn_like(out)
    reference = _flash_attn_backward(dout, *qkv, out, lse, deterministic=True)
    for missing in range(3):
        buffers = [torch.empty_like(x) for x in qkv]
        buffers[missing] = None
        actual = _flash_attn_backward(
            dout, *qkv, out, lse, dq=buffers[0], dk=buffers[1], dv=buffers[2], deterministic=True,
        )
        assert torch.equal(actual, reference)
        with pytest.raises((TypeError, RuntimeError), match="Tensor|requires dq"):
            torch.ops.flash_attn_3._bwd_autograd(
                dout, *qkv, out, lse, *buffers, None, None, None, None, None, None,
                None, False, -1, -1, 0.0, True, 0,
            )


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("lengths,capacity,heads,causal", [
    ((127, 129), 8192, (16, 2), False),
    ((127, 129), 65536, (16, 2), False),
    ((0, 127, 0, 129), 8192, (16, 2), False),
    ((4096, 8193), 8193, (16, 2), False),
    ((32769, 0), 32769, (2, 1), False),
    ((65536,), 65536, (4, 1), True),
])
def test_d256_packed_workspace(lengths, capacity, heads, causal):
    torch.manual_seed(0)
    cu = torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    qkv = tuple(torch.randn(sum(lengths), h, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                for h in (heads[0], heads[1], heads[1]))
    dout = torch.randn_like(qkv[0])

    def step(cu_k, *, public=False):
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.memory_allocated()
        out, lse = flash_attn_varlen_func(
            *qkv, cu, cu_k, capacity, capacity, causal=causal, deterministic=True,
            num_splits=1, return_attn_probs=True,
        )
        if public:
            with torch.no_grad():
                grads = torch.ops.flash_attn_3.bwd(
                    dout, *qkv, out, lse, cu_seqlens_q=cu, cu_seqlens_k=cu_k,
                    max_seqlen_q=capacity, max_seqlen_k=capacity, is_causal=causal, deterministic=True,
                )[:3]
        else:
            grads = torch.autograd.grad(out, qkv, dout)
        return (out.detach(), lse, *grads), torch.cuda.max_memory_allocated() - start

    reference, baseline = step(cu, public=True)
    actual, peak = step(cu)
    _assert_d256_bitwise(actual, step(cu.clone())[0])
    # Bidirectional packed plans reuse the regular FP32 budget.
    allowance_mib = 256 if causal else 8
    assert peak <= baseline + allowance_mib * 1024**2
    _assert_d256_bitwise(actual, step(cu)[0])
    for name, got, ref in zip(("out", "LSE", "dQ", "dK", "dV"), actual, reference):
        _assert_d256_close(got, ref, name)


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("heads,kv_heads,dtype", [(3, 3, torch.bfloat16), (6, 2, torch.float16), (5, 1, torch.bfloat16)])
@pytest.mark.parametrize("causal", [False, True])
def test_d256_independent_packed_lengths(heads, kv_heads, dtype, causal):
    torch.manual_seed(42)
    lengths = (0, 63, 129, 1, 4097, 0, 8193, 257, 0)
    cu = torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    cu_k = cu.clone()
    qkv = tuple(torch.randn(sum(lengths), h, 264, device="cuda", dtype=dtype)[..., :256].requires_grad_()
                for h in (heads, kv_heads, kv_heads))
    dout = torch.randn_like(qkv[0])

    def step():
        out, lse = flash_attn_varlen_func(
            *qkv, cu, cu_k, max(lengths), max(lengths), causal=causal, deterministic=True,
            sm_margin=2, num_splits=1, return_attn_probs=True,
        )
        return out.detach(), lse, *torch.autograd.grad(out, qkv, dout)

    for sizes in (lengths, lengths[::-1]):
        cu_k.copy_(torch.tensor(list(itertools.accumulate(sizes, initial=0)), device="cuda", dtype=torch.int32))
        actual = step()
        _assert_d256_bitwise(actual, step())
        with torch.no_grad():
            reference = torch.ops.flash_attn_3.bwd(
                dout, *qkv, *actual[:2], cu_seqlens_q=cu, cu_seqlens_k=cu_k,
                max_seqlen_q=max(lengths), max_seqlen_k=max(lengths), is_causal=causal, deterministic=True,
            )
        for name, got, ref in zip(("dQ", "dK", "dV"), actual[2:], reference[:3]):
            _assert_d256_close(got, ref, name)


@requires_sm89_d256_varlen_backward
def test_d256_varlen_bwd_distinct_cu_seqlens():
    torch.random.manual_seed(0)
    capacity = 32768
    live_q = capacity - 128
    options = {"device": "cuda", "dtype": torch.bfloat16, "requires_grad": True}
    q, k, v = (torch.randn(capacity, heads, 256, **options) for heads in (16, 2, 2))
    cu_q = torch.tensor([0, live_q], device=q.device, dtype=torch.int32)
    cu_k = torch.tensor([0, capacity], device=q.device, dtype=torch.int32)

    # Equal buffer sizes hide the live length difference. With bottom-right
    # causal alignment, the first Q tile already sees the second K partition.
    out, lse = flash_attn_varlen_func(
        q, k, v, cu_q, cu_k, capacity, capacity, causal=True, pack_gqa=False,
        sm_margin=1, deterministic=True, return_attn_probs=True,
    )
    dout = torch.randn_like(out)
    options = dict(
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k, max_seqlen_q=capacity,
        max_seqlen_k=capacity, is_causal=True, deterministic=True,
    )
    with torch.no_grad():
        reference = torch.ops.flash_attn_3.bwd(dout, q, k, v, out, lse, **options)
    assert len(reference) == 8
    assert all(t.dtype == torch.float32 for t in reference[5:])
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), dout)
    for name, tensor, expected in zip(
        ("dQ", "dK", "dV"), (dq[:live_q], dk, dv),
        (reference[0][:live_q], reference[1], reference[2]),
    ):
        assert torch.equal(tensor.view(torch.int16), expected.view(torch.int16)), name


def _d256_varlen_forward(qkv, cu, deterministic, *, sm_margin=0, max_seqlen=None):
    max_seqlen = qkv[0].shape[0] if max_seqlen is None else max_seqlen
    return flash_attn_varlen_func(
        *qkv, cu, cu, max_seqlen, max_seqlen, causal=True,
        deterministic=deterministic, sm_margin=sm_margin, return_attn_probs=True,
    )


def _d256_varlen_step(qkv, cu, dout, deterministic, *, max_seqlen=None):
    out, lse = _d256_varlen_forward(qkv, cu, deterministic, max_seqlen=max_seqlen)
    return (out.detach(), lse, *torch.autograd.grad(out, qkv, dout))


def _assert_d256_close(actual, reference, name):
    assert actual.shape == reference.shape
    reference = reference.float()
    error = torch.linalg.vector_norm(actual.float() - reference)
    relative_l2 = error / torch.linalg.vector_norm(reference).clamp_min(1e-12)
    assert relative_l2.item() <= 0.01, f"{name} relative L2 error: {relative_l2.item():.6g}"


def _assert_d256_bitwise(actual, reference):
    for name, tensor, expected in zip(("out", "LSE", "dQ", "dK", "dV"), actual, reference):
        bits = torch.int32 if tensor.dtype == torch.float32 else torch.int16
        assert torch.equal(tensor.contiguous().view(bits), expected.contiguous().view(bits)), name


@pytest.mark.skipif(
    cuda_cap != 89 or not torch.cuda.get_device_name().startswith("ZW-")
    or DISABLE_BACKWARD or DISABLE_HDIM256
    or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE",
    reason="requires PPU SM89 D256 varlen backward",
)
@pytest.mark.parametrize("q_lengths,seqlen_k,causal", [
    pytest.param((257,), 257, True, id="b1-causal"),
    pytest.param((129, 257), 385, True, id="b2-causal"),
    pytest.param((129, 257), 385, False, id="b2-full"),
    pytest.param((63, 64), 128, True, id="b2-tile-boundaries"),
    pytest.param((257, 65), 129, True, id="b2-q-longer-than-k"),
    pytest.param((129, 0, 257), 131, True, id="b3-empty-query"),
    pytest.param((1, 63, 64, 65), 129, False, id="b4-full"),
])
@pytest.mark.parametrize("deterministic", [False, True])
def test_d256_varlen_bwd_packed_q_fixed_kv(q_lengths, seqlen_k, causal, deterministic):
    torch.random.manual_seed(0)
    batch_size, max_seqlen_q = len(q_lengths), max(q_lengths)
    q_offsets = list(itertools.accumulate(q_lengths, initial=0))
    options = dict(device="cuda", dtype=torch.bfloat16, requires_grad=True)
    q = torch.randn(q_offsets[-1], 16, 256, **options)
    k, v = (torch.randn(batch_size, seqlen_k, 2, 256, **options) for _ in range(2))
    cu_q = torch.tensor(q_offsets, device=q.device, dtype=torch.int32)
    dout = torch.randn_like(q)

    def step():
        out, lse = flash_attn_varlen_func(
            q, k, v, cu_q, None, max_seqlen_q, seqlen_k,
            causal=causal, deterministic=deterministic, return_attn_probs=True,
        )
        return out.detach(), lse, *torch.autograd.grad(out, (q, k, v), dout)

    actual = step()
    if deterministic:
        for _ in range(3):
            _assert_d256_bitwise(actual, step())

    # Each public gradient buffer has its own batch stride and untouched padding.
    dk_storage = k.new_full((batch_size, seqlen_k + 1, 2, 256), float("nan"))
    dv_storage = v.new_full((batch_size, seqlen_k + 2, 2, 256), float("nan"))
    dk = dk_storage[:, :seqlen_k]
    dv = dv_storage[:, :seqlen_k]
    with torch.no_grad():
        public = torch.ops.flash_attn_3.bwd(
            dout, q, k, v, *actual[:2], dk=dk, dv=dv, cu_seqlens_q=cu_q,
            max_seqlen_q=max_seqlen_q, max_seqlen_k=seqlen_k,
            is_causal=causal, deterministic=deterministic,
        )
    assert len(public) == 8
    assert public[1].data_ptr() == dk.data_ptr() and public[2].data_ptr() == dv.data_ptr()
    assert dk_storage[:, seqlen_k:].isnan().all()
    assert dv_storage[:, seqlen_k:].isnan().all()
    if deterministic:
        _assert_d256_bitwise(actual, (*actual[:2], *public[:3]))

    q_ref, k_ref, v_ref = (t.detach().float().cpu().requires_grad_() for t in (q, k, v))
    out_ref = torch.cat([
        attention_ref(q_batch.unsqueeze(0), k_ref[i:i + 1], v_ref[i:i + 1], causal=causal)[0].squeeze(0)
        for i, q_batch in enumerate(q_ref.split(q_lengths))
    ])
    grads_ref = torch.autograd.grad(out_ref, (q_ref, k_ref, v_ref), dout.float().cpu())
    _assert_d256_close(actual[0], out_ref.to(q.device), "out")
    for name, grad, public_grad, ref in zip(("dQ", "dK", "dV"), actual[2:], public[:3], grads_ref):
        ref = ref.to(q.device)
        _assert_d256_close(grad, ref, name)
        _assert_d256_close(public_grad, ref, f"public {name}")


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("batch,seqlen_q,seqlen_k", [
    (2, 129, 129),
    (4, 2048, 2048),
    (2, 4097, 4097),
    (2, 8192, 8192),
    (1, 8193, 8193),  # Full attention uses multiple Q stripes with the same K range.
    (2, 8193, 8193),
    (3, 129, 257),
    (2, 257, 129),
])
@pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_d256_batched_fixed_training(batch, seqlen_q, seqlen_k, deterministic, causal):
    torch.random.manual_seed(0)
    options = {"device": "cuda", "dtype": torch.bfloat16, "requires_grad": True}
    qkv = tuple(torch.randn(batch, rows, heads, 256, **options) for rows, heads in (
        (seqlen_q, 16), (seqlen_k, 2), (seqlen_k, 2)
    ))
    dout = torch.randn_like(qkv[0])

    def step():
        out, lse = flash_attn_func(*qkv, causal=causal, deterministic=deterministic, return_attn_probs=True)
        return out.detach(), lse, *torch.autograd.grad(out, qkv, dout)

    packed = tuple(t.detach().flatten(0, 1).requires_grad_() for t in qkv)
    cu_q = torch.arange(0, (batch + 1) * seqlen_q, seqlen_q, device=dout.device, dtype=torch.int32)
    # Exercise independently allocated offsets for bidirectional attention.
    cu_k = cu_q if causal and seqlen_q == seqlen_k else torch.arange(
        0, (batch + 1) * seqlen_k, seqlen_k, device=dout.device, dtype=torch.int32
    )
    ref_out, ref_lse = flash_attn_varlen_func(
        *packed, cu_q, cu_k, seqlen_q, seqlen_k,
        causal=causal, deterministic=True, return_attn_probs=True,
    )
    ref_grads = torch.autograd.grad(ref_out, packed, dout.flatten(0, 1))
    ref_tensors = [tensor.reshape_as(qkv[i]) for i, tensor in enumerate(ref_grads)]
    actual = step()
    torch.testing.assert_close(
        actual[1], ref_lse.reshape(16, batch, seqlen_q).transpose(0, 1),
        rtol=1e-5, atol=1e-4,
    )
    for name, result, reference in zip(("out", "dQ", "dK", "dV"), (actual[0], *actual[2:]),
                                       (ref_out.reshape_as(dout), *ref_tensors)):
        _assert_d256_close(result, reference, name)
    if deterministic:
        _assert_d256_bitwise(actual, step())


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("q_lengths,k_lengths", [
    ((0, 63, 512, 513, 7), None),
    ((0, 31, 129, 257, 65), (96, 0, 257, 194, 65)),
    ((3, 3, 2049, 3, 3, 3, 3, 3), None),
    ((8192, 8192), None),
    ((8193, 4097), None),
    ((0, 8192, 1), None),
    ((4096, 8193), None),
    ((16384,) * 4, None),
], ids=["packed-gaps", "independent-q-k", "packed-skew", "two-equal", "two-ragged", "long-skew",
        "striped-tail", "four-equal"])
@pytest.mark.parametrize("deterministic", [False, True])
def test_d256_packed_varlen_training(q_lengths, k_lengths, deterministic):
    torch.random.manual_seed(0)
    options = {"device": "cuda", "dtype": torch.bfloat16}
    q_offsets = list(itertools.accumulate(q_lengths, initial=0))
    k_offsets = q_offsets if k_lengths is None else list(itertools.accumulate(k_lengths, initial=0))
    max_q, max_k = max(q_lengths), max(q_lengths if k_lengths is None else k_lengths)
    qkv = tuple(torch.randn(rows, heads, 256, **options, requires_grad=True) for rows, heads in (
        (q_offsets[-1], 16), (k_offsets[-1], 2), (k_offsets[-1], 2)
    ))
    cu_q = torch.tensor(q_offsets, device="cuda", dtype=torch.int32)
    cu_k = cu_q if k_lengths is None else torch.tensor(k_offsets, device="cuda", dtype=torch.int32)
    dout = torch.randn_like(qkv[0])
    args = (*qkv, cu_q, cu_k, max_q, max_k)

    def step():
        out, lse = flash_attn_varlen_func(*args, causal=True, deterministic=deterministic, return_attn_probs=True)
        return out.detach(), lse, *torch.autograd.grad(out, qkv, dout)

    with torch.no_grad():
        ref_out, ref_lse = flash_attn_varlen_func(*args, causal=True, sm_margin=1, return_attn_probs=True)
        ref_grads = torch.ops.flash_attn_3.bwd(
            dout, *qkv, ref_out, ref_lse, cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
            max_seqlen_q=max_q, max_seqlen_k=max_k, is_causal=True, deterministic=True,
        )[:3]
    actual = step()
    torch.testing.assert_close(actual[1], ref_lse, rtol=1e-5, atol=1e-4)
    for name, result, reference in zip(("out", "dQ", "dK", "dV"), (actual[0], *actual[2:]),
                                       (ref_out, *ref_grads)):
        _assert_d256_close(result, reference, name)
    if deterministic:
        _assert_d256_bitwise(actual, step())


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("seqlen", [1, 513, 2048, 4096, 4097, 8192, 8193])
@pytest.mark.parametrize("deterministic", [False, True])
def test_d256_fixed_training_numerics(seqlen, deterministic):
    torch.random.manual_seed(0)
    qkv = tuple(torch.randn(1, seqlen, heads, 256, device="cuda",
                            dtype=torch.bfloat16, requires_grad=True) for heads in (16, 2, 2))
    # Full fixed tiles can bypass padding. Exercise a contiguous but
    # misaligned gradient against an independently aligned THD reference.
    dout = torch.randn(qkv[0].numel() + 1, device="cuda", dtype=qkv[0].dtype)[1:].view_as(qkv[0])
    cu = torch.tensor([0, seqlen], device=dout.device, dtype=torch.int32)

    def fixed_step():
        out, lse = flash_attn_func(*qkv, causal=True, deterministic=deterministic, return_attn_probs=True)
        return out.detach(), lse, *torch.autograd.grad(out, qkv, dout)

    actual = fixed_step()
    flat = tuple(t.detach().squeeze(0).requires_grad_() for t in qkv)
    reference = tuple(t.unsqueeze(0) for t in _d256_varlen_step(flat, cu, dout.squeeze(0).clone(), deterministic))
    torch.testing.assert_close(actual[1], reference[1], rtol=1e-6, atol=5e-6)
    for name, got, expected in zip(("out", "dQ", "dK", "dV"), (actual[0], *actual[2:]),
                                  (reference[0], *reference[2:])):
        if seqlen == 1 and name in ("dQ", "dK"):
            torch.testing.assert_close(got, expected, rtol=0, atol=5e-6)
        else:
            _assert_d256_close(got, expected, name)
    if deterministic:
        _assert_d256_bitwise(actual, fixed_step())


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("dtype", [torch.bfloat16] + ([] if DISABLE_FP16 else [torch.float16]))
@pytest.mark.parametrize("lengths", [(513,), (257, 513)], ids=["single-sequence", "two-sequences"])
def test_d256_varlen_general_bwd_deterministic(dtype, lengths):
    torch.random.manual_seed(0)
    offsets = list(itertools.accumulate(lengths, initial=0))
    qkv = tuple(
        torch.randn(offsets[-1], heads, 256, device="cuda", dtype=dtype, requires_grad=True)
        for heads in (4, 2, 2)
    )
    cu = torch.tensor(offsets, device=qkv[0].device, dtype=torch.int32)
    dout = torch.randn_like(qkv[0])
    max_seqlen = max(lengths)

    actual = _d256_varlen_step(qkv, cu, dout, deterministic=True, max_seqlen=max_seqlen)
    repeated = _d256_varlen_step(qkv, cu, dout, deterministic=True, max_seqlen=max_seqlen)
    _assert_d256_bitwise(actual, repeated)

    # Run dense FP32 attention separately for each sequence as the reference
    # for the general SM89 backward path.
    ref_qkv = tuple(t.detach().float().requires_grad_() for t in qkv)
    ref_out = torch.cat([
        attention_ref(*(t.unsqueeze(0) for t in seq), causal=True)[0].squeeze(0)
        for seq in zip(*(t.split(lengths) for t in ref_qkv))
    ])
    ref_grads = torch.autograd.grad(ref_out, ref_qkv, dout.float())
    for name, result, reference in zip(("out", "dQ", "dK", "dV"), (actual[0], *actual[2:]),
                                       (ref_out, *ref_grads)):
        _assert_d256_close(result, reference, name)


@requires_sm89_d256_varlen_backward
@pytest.mark.parametrize("seqlen,heads,kv_heads", [
    *((s, 16, 2) for s in (1, 129, 32767, 32768, 32769, 131073)),
    (4097, 12, 2), (4097, 24, 4),  # Above the single-sequence deterministic phase threshold.
])
@pytest.mark.parametrize("deterministic", [False, True])
def test_d256_varlen_training_numerics(seqlen, heads, kv_heads, deterministic):
    torch.random.manual_seed(0)
    qkv = tuple(
        torch.randn(seqlen, h, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for h in (heads, kv_heads, kv_heads)
    )
    cu = torch.tensor([0, seqlen], device=qkv[0].device, dtype=torch.int32)
    dout = torch.randn_like(qkv[0])

    # Reserve a CU for the general forward path and use the public backward
    # operator for the oracle.
    with torch.no_grad():
        ref_out, ref_lse = _d256_varlen_forward(qkv, cu, deterministic=True, sm_margin=1)
        ref_grads = torch.ops.flash_attn_3.bwd(
            dout, *qkv, ref_out, ref_lse, cu_seqlens_q=cu, cu_seqlens_k=cu,
            max_seqlen_q=seqlen, max_seqlen_k=seqlen, is_causal=True,
            deterministic=True,
        )[:3]

    def check(gradient):
        actual = _d256_varlen_step(qkv, cu, gradient, deterministic)
        torch.testing.assert_close(actual[1], ref_lse, rtol=1e-5, atol=1e-4)
        for name, result, reference in zip(("out", "dQ", "dK", "dV"), (actual[0], *actual[2:]),
                                           (ref_out, *ref_grads)):
            if seqlen == 1 and name in ("dQ", "dK"):
                # A one-key softmax is constant. Check residual roundoff against zero.
                torch.testing.assert_close(result, torch.zeros_like(result), rtol=0, atol=1e-5)
            else:
                _assert_d256_close(result, reference, name)
        if deterministic:
            _assert_d256_bitwise(actual, _d256_varlen_step(qkv, cu, gradient, deterministic))

    check(dout)
    if seqlen == 32769:
        # Equal values must give the same result for either storage offset.
        offset_dout = dout.new_empty(dout.numel() + 1)[1:].view_as(dout)
        offset_dout.copy_(dout)
        assert offset_dout.is_contiguous() and offset_dout.data_ptr() % 16 != 0
        check(offset_dout)


@pytest.mark.skipif(cuda_cap != 89 or DISABLE_BACKWARD or DISABLE_HDIM256
                    or os.getenv("FLASH_ATTENTION_DISABLE_VARLEN", "FALSE") == "TRUE"
                    or not torch.cuda.get_device_name().startswith("ZW-"), reason="requires PPU SM89 HD256 varlen")
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads,kv_heads", [(12, 2), (4, 4)])
def test_hd256_packed_tail(causal, heads, kv_heads):
    torch.manual_seed(73)
    # The long segment starts and ends inside a K tile. Include empty neighbours.
    lengths = [0, 17, 128, 33] * 7 + [0, 2049, 0]
    cu = torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    qkv = [torch.randn(sum(lengths), h, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
           for h in (heads, kv_heads, kv_heads)]
    dout = torch.randn_like(qkv[0])

    def step(det):
        out = flash_attn_varlen_func(*qkv, cu, cu, max(lengths), max(lengths), causal=causal, deterministic=det)
        return torch.autograd.grad(out, qkv, dout)

    for x, y, z in zip(step(True), step(True), step(False)):
        assert torch.equal(x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8))
        assert (x.float() - z.float()).norm() <= 0.01 * z.float().norm()


@requires_sm89_d256_varlen_backward
def test_d256_more_packed_groups_than_workers():
    # Leave one worker to split work among four sequences and two heads per KV.
    torch.manual_seed(37)
    margin = torch.cuda.get_device_properties(0).multi_processor_count - 1
    lengths = (8192, 0, 8192, 6145)
    cu = torch.tensor(list(itertools.accumulate(lengths, initial=0)), device="cuda", dtype=torch.int32)
    qkv = tuple(torch.randn(sum(lengths), h, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                for h in (8, 4, 4))
    dout = torch.randn_like(qkv[0])

    def step(cu_k):
        out, lse = flash_attn_varlen_func(
            *qkv, cu, cu_k, max(lengths), max(lengths), causal=True, deterministic=True,
            sm_margin=margin, num_splits=1, return_attn_probs=True,
        )
        return out.detach(), lse, *torch.autograd.grad(out, qkv, dout)

    actual = step(cu)
    _assert_d256_bitwise(actual, step(cu))
    for name, got, expected in zip(("out", "LSE", "dQ", "dK", "dV"), actual, step(cu.clone())):
        _assert_d256_close(got, expected, name)
