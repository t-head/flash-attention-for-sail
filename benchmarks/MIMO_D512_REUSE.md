# D512 paged KV copy address reuse on M890P

The optimized hybrid loader reduces native B32 × Q4 direct-paged attention latency from **154.84 µs to 100.75 µs** (34.93% lower, 1.54× throughput). MFU rises from **13.39% to 20.58%**, using **415 TF/s** as the denominator. The existing attention computation, prefetch depth and synchronization schedule are preserved.

## Implementation

A 32-key block spans at most two pages for the supported 64/128-token page sizes. The loader computes the two uniform physical page IDs once in the prefetch code and reuses them for K and V. The second ID is read only when valid keys cross the page boundary; unused page-table entries are never needed.

AIU loads the contiguous prefix. For the remaining keys, **eight copy threads cooperate per key**. Each thread reuses its source/shared-memory address calculation across eight 16-byte copies along the D512 head dimension. Eight threads × eight copies × 16 bytes = 1024 bytes, covering one 512-element BF16 key or value vector. The existing shared-memory XOR swizzle and invalid-key zero fill are retained.

The translated page IDs are shared by K and V, including the initial K/V loads and each subsequent paired prefetch. No temporary global buffer, additional kernel, dedicated producer warpgroup, or deeper staging buffer is introduced. The kernel still has 256 threads, 112 KiB dynamic shared memory, and one CTA per query position covering all 64 Q heads. QK/PV MMA instructions, key traversal, online-softmax updates, BF16 rounding and output layout are unchanged. These loader measurements use one KV partition. See [split-KV decode](MIMO_D512_SPLIT_KV.md) for the multi-partition results.

Packed prefill and longer paged queries retain their existing AIU/gather paths. The final implementation is an ordinary compiled loader, with no environment-based experimental selection.

## Controlled measurements

Measured on **cnp56 GPU 0**, an idle M890P with 39 SMs, driver 2.2.1-rc0f8b, SDK 2.2.1, Torch 2.13. Both the production baseline and all optimized variants were measured together on that card. No clocks or power settings were changed. The guard monitors the selected physical card; activity on other GPUs does not reject an otherwise free card.

Every variant receives identical BF16 Q/K/V allocations, shuffled physical page mappings, live lengths, FP32 sink and scale. Main workload: B32 × Q4, KV length16384, page64, 64 Q heads, one KV head, D512/V512, left window512 (513 valid keys per query). Use preallocated buffers, CUDA Graphs containing 32 calls, rotating variant order, and the median of nine timed samples after warmup. Input creation and correctness checks are outside timing. Useful FLOPs are `2 × B × Q × 64 × 513 × (512 + 512)`; all MFU values divide useful TF/s by **415**.

These are native attention-kernel measurements, not model end-to-end or Python API latency. The original hybrid baseline is the clean `D512-accurate` source at `6475ff7979c307af2dfcc1984ec4ea10b66c4a36`; the untuned all-vector baseline is `099e410`.

| Loader | Latency (µs) | MFU | Latency vs original |
| --- | ---: | ---: | ---: |
| Original AIU prefix + fallback | 154.84 | 13.39% | +0.00% |
| Unmodified vector-copy loop for all keys | 222.25 | 9.33% | +43.54% |
| Eight lanes/key, address reuse across D512 | 104.96 | 19.76% | -32.21% |
| Eight lanes/key plus K/V translation reuse | 104.65 | 19.82% | -32.41% |
| Optimized AIU prefix + vector fallback | 100.75 | 20.58% | -34.93% |

The eight-lanes-per-key layout, fixed unrolled copy sequence and reused per-key addressing account for most of the gain. Sharing translation between K and V adds a smaller, workload-dependent improvement. Retaining the AIU prefix gives the best result among the tested implementations and avoids the pure-vector regression on the well-aligned window.

| Additional workload | Original time / MFU | Optimized hybrid time / MFU | Latency change |
| --- | ---: | ---: | ---: |
| B16 × Q4, page64, KV16384 | 80.55 / 12.87% | 52.27 / 19.84% | -35.11% |
| B32 × Q4, page128, KV16384 | 124.00 / 16.73% | 96.26 / 21.54% | -22.37% |
| B32 × Q1, page64, KV16384 | 67.63 / 7.67% | 40.85 / 12.69% | -39.61% |
| B32 × Q4, page64, KV16388; capacity16448 | 101.43 / 20.45% | 92.67 / 22.38% | -8.64% |

An earlier four-way run measured 155.14 µs original, 221.81 µs untuned all-vector, 106.12 µs mapped, and 104.70 µs mapped plus K/V reuse. Its independent repeat measured 155.44 / 220.71 / 105.37 / 105.29 µs respectively. All copy variants keep the same attention pipeline; this experiment does not port H200's separate loading/compute thread pipeline or establish a general intrinsic-speed ranking for AIU and cp.async.

## Prefill regression check

Measured on 2026-12-13 on idle **node215 GPU 0**, M890P (39 SMs), driver 2.3.0-r95ae4, SDK 2.2.1 and Torch 2.13.0. Both builds were measured together on the same card, with the whole machine monitored for unrelated compute activity. This is a separate run from the cnp56 decode measurements above; absolute timings across these machines are not a controlled comparison.

Workload: B1, Q=KV=4096, 64 Q heads, one KV head, BF16 D512/V512, FP32 sink, left window512, no split-KV. Packed and paged inputs contain identical logical K/V; paged uses shuffled 64-token physical pages. Each variant shares the same input, output, LSE and staging allocations. CUDA Graphs contain 32 calls, with rotated measurement order and nine samples per variant. Timing excludes input creation and correctness checks, and includes the existing gather for paged prefill.

| Prefill path | Original (µs) | Optimized build (µs) | Latency change | Original MFU | Optimized MFU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed contiguous KV | 1864.90 | 1865.34 | +0.023% | 33.362% | 33.354% |
| Paged KV, including gather | 1859.44 | 1859.50 | +0.003% | 33.460% | 33.459% |

These differences are within the measured sample variation. The loader optimization introduces no measurable prefill regression in these cases. Packed prefill retains its AIU path; long-query paged prefill retains gather followed by the AIU attention path. The modified direct-paged loader applies to at most four queries per sequence.

All 4096 query positions × 64 heads have **bitwise-identical outputs and LSE across all four variants**, including CUDA Graph replay. Sampled independent NumPy FP32 reference checks pass with relative L2 error 0.00176282. Useful FLOPs are `2 × 64 × (512 + 512) × sum(min(i + 1, 513), i=0..4095)` = 258,201,354,240; MFU divides useful TF/s by **415**.

The trace contains 32 attention calls per build/path: one attention kernel per packed call, and one gather plus one attention kernel per paged call. No additional launch is introduced by the optimized build. The selected physical card is GPU 0; the whole-machine process guard recorded no unrelated compute process during the run.

Raw measurements, source copies, the single-GPU trace, library hashes and availability logs are saved on beavor under `/home/admin/dev/t-head/dev/d512-prefill-results-20261213/node215/`: `prefill-check.jsonl`, `prefill-check.trace.json` and `prefill-check.availability.json`.

```bash
python benchmarks/bench_mimo_d512_prefill.py --baseline /path/to/hybrid.so --candidate /path/to/optimized.so --queries 4096 --page-size 64 --rounds 9 --iterations 32 --output /path/to/new-prefill.jsonl --trace /path/to/new-prefill.trace.json
```

## Resources and correctness

The final direct kernel uses **256 vector registers/thread and zero stack bytes**; the original hybrid uses 248 registers. Runtime occupancy queries report **two resident CTAs per SM for every tested variant**. Compiler options and memory allocation policy are identical across builds; no register cap was separately tuned.

- **60 public API tests passed** using the final installed `cpblend.torch2.13.0.d512` subset wheel: 20 direct-versus-staged bitwise checks plus 40 packed/paged regression cases. These cover strided K/V, caller-provided outputs, ragged queries, FP32 sinks, both page sizes/windows and CUDA Graph replay.
- **32 native edge configurations / 1,280 query positions passed** for all five variants. Each configuration contains lengths `[0, 1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 511, 512, 513, 516, 1024]`; combinations cover page64/128, left511/512, Q1/2/3/4, with/without sink. Unused page-table entries are set to -1.
- Outputs and LSE are **bitwise identical to the original hybrid** on all completed correctness cases and graph replays. Independent NumPy CPU FP32 attention checks pass; main sampled relative L2 is approximately 0.002196 for every variant.
- The earlier extra-alignment crash was traced to `torch.logsumexp` in the CPU checker, before loader execution. The independent checker now uses NumPy FP32 reductions and `einsum(optimize=False)`; the previously failing KV16388/capacity16448 case passes for all five loaders. This is a checker change outside GPU timing.
- GPU-0 availability logs show no unrelated process before or after the completed runs. Testing was moved from cnp63 before any kernel ran there when another job took its GPU 0.

## Artifacts and reproduction

Production source on beavor: `/home/admin/dev/t-head/dev/flash-attention-d512-accurate`, branch `D512-accurate`. The original baseline is pinned to `6475ff7979c307af2dfcc1984ec4ea10b66c4a36`; the validated loader implementation is identical to `357f65d`.

Raw JSONL measurements, source snapshots for each variant, library/build hashes, compiler commands, both validated wheels, test logs and single-GPU traces are saved on beavor at `/home/admin/dev/t-head/dev/d512-reuse-results-20261211`. Final comparison: `blend-main.jsonl`; trace: `blend-main.trace.json`; final API tests: `public-tests-blend.log`. The trace contains separate annotated regions for each loader, with 32 attention calls each.

```bash
python benchmarks/build_mimo_d512_decode.py --source /path/to/baseline-6475ff7 --wrapper benchmarks/csrc/mimo_d512_unsplit_bench.cu --output /path/to/hybrid.so
python benchmarks/build_mimo_d512_decode.py --source /path/to/untuned/099e410 --wrapper benchmarks/csrc/mimo_d512_unsplit_bench.cu --output /path/to/naive.so
python benchmarks/build_mimo_d512_decode.py --source "$PWD" --wrapper benchmarks/csrc/mimo_d512_unsplit_bench.cu --output /path/to/optimized.so
python benchmarks/bench_mimo_d512_loaders.py --hybrid /path/to/hybrid.so --async-only /path/to/naive.so --variant optimized=/path/to/optimized.so --check-edge-cases --output /path/to/new-results.jsonl --trace /path/to/new-trace.json
```

For a named container on physical GPU 0, supervise the command with `python3 benchmarks/run_mimo_d512_if_idle.py --container CONTAINER --gpu-index 0 --log NEW_LOG -- COMMAND...`. The guard stops only our named container if another process appears on that card. Benchmark outputs refuse overwrite.
