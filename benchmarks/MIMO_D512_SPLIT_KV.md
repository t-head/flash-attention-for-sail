# D512 paged decode with split-KV on M890P

For one query per request, eight splits cut latency by 49.2% at batch 1.
Four splits won at batch 8 and two won at batch 16. At batch 32, keep a
single partition for both one and four query positions per request.

## Latency including merge

All times are microseconds per call. B is the request count and Q is the
number of query positions per request. The four latency columns use the
same build and inputs. Savings are relative to one partition.

| B | Q | 1 | 2 | 4 | 8 | Best split count | Best MFU | Latency saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 35.67 | 26.10 | 20.95 | **18.12** | 8 | 0.89% | 49.2% |
| 4 | 1 | 37.24 | 28.21 | 22.39 | **20.25** | 8 | 3.20% | 45.6% |
| 8 | 1 | 38.22 | 29.21 | **24.36** | 27.49 | 4 | 5.32% | 36.3% |
| 16 | 1 | 38.97 | **31.30** | 35.27 | 48.26 | 2 | 8.28% | 19.7% |
| 20 | 1 | 39.36 | **37.26** | 44.45 | 56.28 | 2 | 8.70% | 5.3% |
| 24 | 1 | **40.19** | 42.37 | 52.95 | 64.02 | 1 | 9.68% | 0.0% |
| 32 | 1 | **40.36** | 45.02 | 60.27 | 80.21 | 1 | 12.85% | 0.0% |
| 1 | 4 | 36.15 | 26.97 | 20.72 | **18.93** | 8 | 3.42% | 47.6% |
| 4 | 4 | 36.47 | **28.67** | 30.49 | 45.15 | 2 | 9.04% | 21.4% |
| 8 | 4 | **36.98** | 40.11 | 54.95 | 79.33 | 1 | 14.02% | 0.0% |
| 16 | 4 | **51.88** | 76.16 | 98.37 | 148.66 | 1 | 19.99% | 0.0% |
| 32 | 4 | **100.36** | 134.57 | 178.34 | 259.54 | 1 | 20.66% | 0.0% |

A separate CUDA Graph trace at B32 × Q1 measured 39.67 µs for unsplit
attention. Two splits reduced the attention kernel to 36.19 µs but added
8.05 µs for merging. At B8 × Q1, four splits reduced attention from
37.94 to 18.19 µs and the merge took 5.46 µs. These are medians of
individual kernel durations. The table uses elapsed CUDA event time
including the interval between launches.

## Setup

One idle M890P with 39 SMs, Torch 2.13.0, BF16 D512/V512, 64 query heads,
one KV head, an FP32 attention sink, and shuffled 64-token pages. Each
request has 16,384 cached tokens. Each query sees 513 keys including its
own position. Inputs and scratch buffers are allocated before timing.
Each CUDA Graph contains 32 native attention calls. The benchmark rotates
variant order and reports the median of nine samples after warmup.

MFU uses `2 × B × Q × 64 × 513 × (512 + 512)` useful FLOPs divided by
elapsed seconds and 415 × 10¹² FLOP/s. Timing excludes Python dispatch,
allocation and the rest of the model.

The unsplit kernel matched the prior loader's BF16 output and FP32 LSE
bit for bit on the measured inputs. Across the sampled split outputs,
maximum relative L2 error was 0.00219 and maximum absolute LSE error
was 1.91 × 10⁻⁶ against an FP32 reference. The [GPU tests](../hopper/test_mimo_d512_swa.py)
also cover empty partitions, fixed and variable query lengths, partial
query usage, both page sizes, optional sinks, and graph replay with
different lengths and page mappings.

## Python API check

A second M890P replayed graphs captured through the installed wheel's
`flash_attn_with_kvcache` with `decode=True`. With 16,384 cached tokens
and one query per request, the fastest counts were again 8, 4, 2 and 1
for batches 1, 8, 16 and 32 respectively. With only 32 cached tokens at
batch 1, one partition took 11.36 µs versus 16.13 µs for eight. A small
batch alone does not guarantee a benefit. The default keeps one partition.

## Reproduce

Initialize Actlize and the PPU SDK, then expose one idle M890P.
Use the same native library for the unsplit control and the split sweep.
To compare against a separate build, change the baseline path.

```bash
python benchmarks/build_mimo_d512_decode.py --source . --output /tmp/mimo_d512.so
python benchmarks/bench_mimo_d512_decode.py \
    --baseline /tmp/mimo_d512.so --candidate /tmp/mimo_d512.so \
    --batch 32 --queries 1 --kv-length 16384 --page-size 64 --window-left 512 \
    --splits 1 2 4 8 --iterations 32 --rounds 9 --peak-tflops 415 \
    --output /tmp/mimo_b32q1.jsonl --trace /tmp/mimo_b32q1.trace.json
```
