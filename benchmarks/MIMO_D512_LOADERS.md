# D512 direct-paged loader comparison on M890P

For the measured B32 × Q4 paging case, replacing the AIU-plus-vector-fallback loader with an all-vector asynchronous-copy loader **increases latency by 43.43%**, from **154.82 µs / 13.40% MFU** to **222.05 µs / 9.34% MFU**. The original hybrid loader wins this comparison. The earlier cross-device hypothesis that switching to cp.async alone would explain or fix the PPU utilization gap is not supported by this test.

## Controlled change

The baseline is the clean `D512-accurate` source at `6475ff7979c307af2dfcc1984ec4ea10b66c4a36`. The all-vector control at `099e410` changes only `load_paged_tile` and removes its now-unused warp argument at the call site. Instead of using AIU for the in-page prefix and 16-byte per-thread asynchronous copies for the rest, it uses that same existing asynchronous-copy loop for every key. The shared-memory swizzle, validity checks and zero-fill semantics remain the same.

The attention loop is byte-identical: no change to QK/PV MMA instructions, online-softmax order, tile traversal, prefetch depth, barriers, block boundaries, grid dimensions or number of threads. There is no split-KV. Packed prefill and staged-decode loaders are unchanged. Both binaries use identical compiler flags, native wrapper code and Actlize revision. This report describes the untuned all-vector control at `099e410`. The production hybrid implementation and its results are documented in [MIMO_D512_REUSE.md](MIMO_D512_REUSE.md).

This comparison tests two concrete loaders inside the existing PPU pipeline. It does not port H200's dedicated producer/consumer scheduling, and does not establish an intrinsic throughput ranking for the copy instructions on all shapes.

## Method and results

One idle M890P GPU, 39 SMs, PPU SDK 2.2.1, Torch 2.13. Both loaders receive the exact same BF16 Q/K/V allocations, shuffled page table, live lengths, FP32 sink and scale. Shapes: 64 Q heads, one KV head, D512/V512, causal left window 512 (513 valid keys per query). Native timing uses preallocated buffers, CUDA Graphs with 32 calls, rotating loader order and nine timed samples after warmup. MFU uses **415 TF/s**, counting useful QK+PV FLOPs only. Reference checks and input construction are outside timing.

Each cell is **latency in µs / MFU**.

| Workload | AIU prefix + vector fallback | Asynchronous vectors only | Latency change |
| --- | ---: | ---: | ---: |
| B32 × Q4, page64, KV16384 | 154.82 / 13.40% | 222.05 / 9.34% | +43.43% |
| B16 × Q4, page64, KV16384 | 80.55 / 12.87% | 112.43 / 9.22% | +39.58% |
| B32 × Q4, page128, KV16384 | 124.12 / 16.71% | 222.13 / 9.34% | +78.96% |
| B32 × Q4, page64, KV16384; capacity16448 | 153.85 / 13.48% | 222.05 / 9.34% | +44.33% |

An independent first run of the primary case measured 154.29 µs versus 220.67 µs (+43.02%). The repeat above uses CPU FP32 reference checks to avoid runtime compilation of reference GEMMs. The candidate and baseline receive identical inputs within each run.

Runtime occupancy queries report **two resident CTAs per SM for both**. The compiled direct kernels use:

| Resource | Hybrid | Async-only |
| --- | ---: | ---: |
| Vector registers/thread | 248 | 256 |
| Scalar registers | 160 | 128 |
| Stack bytes | 0 | 0 |
| Threads/CTA | 256 | 256 |
| Dynamic shared memory/CTA | 112 KiB | 112 KiB |

The source-level backend change naturally changes compiler register allocation; no register cap or occupancy setting was independently tuned. Both variants retain the same measured residency and have zero stack allocation.

The single-GPU trace records median kernel durations of 153.75 µs for the hybrid and 221.27 µs for async-only over 32 calls. CUDA-event graph timing in the table is the performance result; profiler durations are supporting evidence.

## Correctness and limits

- Outputs and LSE match **bit-for-bit** between loaders on every completed case, including graph replay.
- The primary run includes **32 edge configurations / 1,280 query positions**: page64/128, left windows 511/512, Q1/2/3/4, with/without FP32 sink. Each configuration contains request lengths `[0, 1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 511, 512, 513, 516, 1024]`; unused page-table entries are set to -1. All query outputs and LSE are checked against an independent CPU FP32 attention reference.
- The sampled primary relative L2 error against FP32 is 0.00219623 for both loaders. Zero-length attention outputs are checked exactly, with LSE=-infinity.
- One additional alignment case (KV length16388, capacity16448, otherwise B32/Q4/page64) **exited with code139 before correctness results or timing**. Its failing component is not isolated. A diagnostic retry was refused by the idle guard because another user's job had occupied the machine. This case is unresolved and is not included as a timing or correctness result.
- Every completed measurement's availability log records an idle machine before and after its run. GPU work stopped when the machine became busy. Only our own containers were stopped/removed.

## Reproduction and artifacts

Canonical repository on beavor: `/home/admin/dev/t-head/dev/flash-attention-d512-loader-comparison`, branch `D512-loader-comparison`. Raw timing JSONL, complete logs, availability evidence, trace, native libraries, compiler commands and source/binary hashes are archived at `/home/admin/dev/t-head/dev/d512-loader-results-20261211`.

```bash
python benchmarks/build_mimo_d512_decode.py --source /path/to/baseline-6475ff7 --wrapper benchmarks/csrc/mimo_d512_unsplit_bench.cu --output /path/to/libd512_hybrid.so
python benchmarks/build_mimo_d512_decode.py --source "$PWD" --wrapper benchmarks/csrc/mimo_d512_unsplit_bench.cu --output /path/to/libd512_async.so
python benchmarks/bench_mimo_d512_loaders.py --hybrid /path/to/libd512_hybrid.so --async-only /path/to/libd512_async.so --check-edge-cases --output /path/to/new-results.jsonl --trace /path/to/new-trace.json
```

Expose exactly one idle M890P. For container runs, `benchmarks/run_mimo_d512_if_idle.py` supervises availability and stops only the named container if an unrelated GPU process appears. Reproduction must not overwrite earlier result files.
