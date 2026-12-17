# MiMo D512 sliding-window attention on M890P

The implementation uses the existing FA3 Python API for BF16, 64 Q heads,
one KV head, D512/V512, left window 511 or 512, and page sizes 64 or 128.

| Input | KV access |
| --- | --- |
| Paged, up to four query positions per request, aligned K/V | Direct paged reads with cached K/V page translation |
| Paged, unaligned K/V | Gather only the active suffix using BF16 loads |
| Paged, more than four positions | Gather the active suffix into a temporary buffer |
| Packed variable-length K/V | Packed AIU kernel |

For variable-length queries, dispatch uses the supplied maximum query length.
Direct reads require 16-byte alignment of the base address and all page and
token strides for both K and V. The fallback stages at most the current
query length plus the left window per request, independent of cache capacity.
It supports the same split counts for short queries.

The softmax scale must be positive and finite after FP32 conversion to
base 2. Sink normalization uses the larger of the maximum scaled score
and the FP32 sink. The sink contributes only to the denominator. A
caller-provided output that overlaps Q, K or V is copied back after all
attention reads complete. Unused query positions retain their original
values, including when packed K/V is empty.

Each 32-key block spans at most two pages. AIU loads its contiguous prefix and
eight threads per remaining key issue 16-byte asynchronous copies with reused
addresses. Page IDs are shared between K and V. Invalid keys are zero-filled,
and unused page-table entries are not read.

## Split-KV for short paged decode

Pass `num_splits=2`, `4`, or `8` to `flash_attn_with_kvcache` when the
maximum query length per request is 1–4. Both `0` (default) and `1` use
one partition. Packed K/V and longer queries require a single partition.

```python
out = flash_attn_with_kvcache(
    q, k_cache, v_cache, cache_seqlens=lengths, page_table=page_table,
    causal=True, window_size=(512, 0), s_aux=sink, num_splits=4,
)
```

The kernel partitions each query's visible keys at 32-key boundaries.
For a 513-key window and four partitions, the counts are 128, 128, 128
and 129. Each CTA reads one partition from the paged cache and computes
all 64 heads. It writes normalized FP32 output and log-sum-exp (LSE)
for that partition. `d512_swa_merge` combines them in FP32, accounts for
the optional sink once, and writes the final BF16 output and FP32 LSE.
Empty partitions contribute zero. A query with no visible keys has
zero output and LSE of negative infinity.

Partial buffers cost `num_splits × total_queries × 64 × (512 + 1) × 4`
bytes. Splitting changes the online softmax reduction order and can
change BF16 rounding. Keep one partition for bitwise reproducibility
with unsplit decode. The best count depends on the number of queries
and visible keys. See the [split-KV measurements](../benchmarks/MIMO_D512_SPLIT_KV.md).

## Build and verify

Use an isolated PPU Torch environment and initialize the recorded Actlize
submodule. The helper builds only the M890P D512 BF16 inference subset.

```bash
git submodule update --init csrc/actlize
bash hopper/build_mimo_d512.sh
python -m pip install --no-deps --force-reinstall hopper/dist/flash_attn_3-*.whl
python -m pytest -q hopper/test_mimo_d512_swa.py hopper/test_flash_attn.py::test_d512_swa
```

Restart workers and recapture CUDA Graphs when changing the compiled extension.
Short direct decode launches `d512_swa_fwd` and, when split, `d512_swa_merge`.
Unaligned paged K/V and longer paged queries also launch `gather_active_suffix`.

For B32 × Q4, KV16384/page64, native attention timing is **100.75 µs / 20.58% MFU**
using 415 TF/s, versus 154.84 µs for the original hybrid. See the
[full measurements, correctness checks and reproduction](../benchmarks/MIMO_D512_REUSE.md).
