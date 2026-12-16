# MiMo D512 sliding-window attention on M890P

The implementation uses the existing FA3 Python API for BF16, 64 Q heads,
one KV head, D512/V512, left window511/512, and page sizes64/128.

| Input | KV access |
| --- | --- |
| Paged, up to four query positions per request | Direct paged reads with cached K/V page translation |
| Paged, more than four positions | Gather the active suffix into a temporary buffer |
| Packed variable-length K/V | Packed AIU kernel |

For variable-length queries, dispatch uses the supplied maximum query length.
Each 32-key block spans at most two pages. AIU loads its contiguous prefix;
eight threads per remaining key issue 16-byte asynchronous copies with reused
addresses. Page IDs are shared between K and V. Invalid keys are zero-filled,
and unused page-table entries are not read. The loader preserves the attention
math, traversal, rounding and synchronization of baseline `6475ff7`.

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
Short direct decode contains `d512_swa_fwd`; longer paged queries also contain
`gather_active_suffix`.

For B32 × Q4, KV16384/page64, native attention timing is **100.75 µs / 20.58% MFU**
using 415 TF/s, versus 154.84 µs for the original hybrid. See the
[full measurements, correctness checks and reproduction](../benchmarks/MIMO_D512_REUSE.md).
