"""Compare paged D512 KV loaders with identical attention computation."""
import argparse
import ctypes
import datetime
import hashlib
import json
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np
import torch

from bench_mimo_d512_decode import Variant, emit

HEADS, DIM = 64, 512


def inputs(config, lengths=None):
    capacity = getattr(config, "cache_capacity", None) or config.kv_length
    pages_per_sequence = (capacity + config.page_size - 1) // config.page_size
    pages = config.batch * pages_per_sequence
    data = lambda *shape: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    q = data(config.batch, config.queries, HEADS, DIM)
    k, v = data(pages, config.page_size, 1, DIM), data(pages, config.page_size, 1, DIM)
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(config.batch, -1)
    sizes = torch.tensor(lengths or [config.kv_length] * config.batch, device="cuda", dtype=torch.int32)
    if lengths is not None:
        active = torch.div(sizes + config.page_size - 1, config.page_size, rounding_mode="floor")
        table.masked_fill_(torch.arange(pages_per_sequence, device="cuda")[None] >= active[:, None], -1)
    sink = None if config.no_sink else torch.randn(HEADS, device="cuda", dtype=torch.float32)
    return q, k, v, sink, table, sizes


def oracle(tensors, config, ids):
    q, k, v, sink, table, lengths = tensors
    sizes = lengths.cpu().tolist()
    cpu_sink = sink.cpu().numpy() if sink is not None else None
    outputs, lse = [], []
    for index in ids:
        batch, query = divmod(index, config.queries)
        end = sizes[batch] - config.queries + query + 1
        if end <= 0:
            outputs.append(torch.zeros((HEADS, DIM)))
            lse.append(torch.full((HEADS,), -float("inf")))
            continue
        positions = torch.arange(max(0, end - config.window_left - 1), end,
                                 device="cuda", dtype=torch.int64)
        pages = table[batch, positions // config.page_size].long()
        key = k[pages, positions % config.page_size, 0].cpu().float().numpy()
        value = v[pages, positions % config.page_size, 0].cpu().float().numpy()
        query_values = q[batch, query].cpu().float().numpy()
        scores = np.einsum("hd,kd->hk", query_values, key, optimize=False,
                           dtype=np.float32) * np.float32(DIM ** -0.5)
        logits = np.concatenate((scores, cpu_sink[:, None]), axis=1) if cpu_sink is not None else scores
        maximum = logits.max(axis=1, keepdims=True)
        denominator = maximum[:, 0] + np.log(np.exp(logits - maximum).sum(axis=1, dtype=np.float32))
        probability = np.exp(scores - denominator[:, None])
        output = np.einsum("hk,kd->hd", probability, value, optimize=False, dtype=np.float32)
        outputs.append(torch.from_numpy(output))
        lse.append(torch.from_numpy(denominator))
    return torch.stack(outputs), torch.stack(lse)


def check(variants, tensors, config, all_queries=False):
    total = config.batch * config.queries
    ids = list(range(total)) if all_queries else sorted(set([0, min(3, total - 1), total // 2, total - 1]))
    diagnostic = lambda stage: print(json.dumps({"type": "diagnostic", "stage": stage}), flush=True) if getattr(config, "diagnostics", False) else None
    diagnostic("reference_begin")
    expected, expected_lse = oracle(tensors, config, ids)
    diagnostic("reference_complete")
    errors = {}
    for name, variant in variants.items():
        diagnostic(name + "_begin")
        variant.out.fill_(float("nan"))
        variant.lse.fill_(float("nan"))
        variant.launch()
        torch.cuda.synchronize()
        actual = variant.out.reshape(-1, HEADS, DIM)[ids].cpu().float()
        assert torch.isfinite(variant.out).all(), name
        actual_lse = variant.lse.transpose(1, 2).reshape(-1, HEADS)[ids].cpu()
        relative = ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()
        assert relative < 0.01, (name, relative)
        torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-5, atol=5e-4)
        empty = torch.isneginf(expected_lse)
        torch.testing.assert_close(actual[empty], expected[empty], rtol=0, atol=0)
        errors[name] = relative
        diagnostic(name + "_complete")
    baseline = next(iter(variants.values()))
    for name, candidate in variants.items():
        assert torch.equal(baseline.out, candidate.out), name + ": loader outputs differ"
        assert torch.equal(baseline.lse, candidate.lse), name + ": loader LSE differs"
    return errors


def variants(libraries, tensors, config):
    return {name: Variant(name, path, 1, False, tensors, config) for name, path in libraries.items()}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", type=Path, required=True)
    parser.add_argument("--async-only", type=Path, required=True)
    parser.add_argument("--variant", action="append", default=[], metavar="NAME=LIBRARY")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--queries", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--kv-length", type=int, default=16384)
    parser.add_argument("--cache-capacity", type=int)
    parser.add_argument("--page-size", type=int, default=64, choices=(64, 128))
    parser.add_argument("--window-left", type=int, default=512, choices=(511, 512))
    parser.add_argument("--no-sink", action="store_true")
    parser.add_argument("--check-edge-cases", action="store_true")
    parser.add_argument("--diagnostics", action="store_true")
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--seed", type=int, default=4319)
    args = parser.parse_args()
    if args.output.exists() or (args.trace and args.trace.exists()):
        parser.error("refusing to overwrite results")
    if min(args.batch, args.iterations, args.rounds) < 1 or args.kv_length < args.window_left + args.queries:
        parser.error("positive batch/rounds/iterations and full attention windows required")
    if args.cache_capacity is not None and args.cache_capacity < args.kv_length:
        parser.error("cache capacity must cover the live KV length")
    assert torch.cuda.device_count() == 1
    properties = torch.cuda.get_device_properties(0)
    assert "M890" in properties.name
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    libraries = {"hybrid_aiu_async": args.hybrid, "async_only": args.async_only}
    for item in args.variant:
        name, separator, path = item.partition("=")
        if not separator or not name or not path or name in libraries:
            parser.error("each variant must have a unique NAME=LIBRARY")
        libraries[name] = Path(path)
    residency = {}
    for name, path in libraries.items():
        library = ctypes.CDLL(str(path.resolve()), mode=ctypes.RTLD_LOCAL)
        function = library.mimo_d512_occupancy
        function.argtypes = [ctypes.POINTER(ctypes.c_int)] * 3
        function.restype = ctypes.c_int
        counts = [ctypes.c_int() for _ in range(3)]
        assert function(*(ctypes.byref(x) for x in counts)) == 0
        residency[name] = dict(zip(("packed", "direct", "staged"), (x.value for x in counts)))
    emit({"type": "metadata", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "device": properties.name, "sm_count": properties.multi_processor_count,
          "torch": torch.__version__, "batch": args.batch, "queries": args.queries,
          "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          "kv_length": args.kv_length, "cache_capacity": args.cache_capacity,
          "page_size": args.page_size, "window_left": args.window_left,
          "heads": HEADS, "dimension": DIM, "num_splits": 1, "seed": args.seed,
          "iterations": args.iterations, "rounds": args.rounds, "sink": not args.no_sink,
          "peak_reference_tflops": 415.0, "reference_device": "NumPy CPU FP32", "occupancy_ctas_per_sm": residency,
          "library_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for name, path in libraries.items()}}, args.output)
    if args.check_edge_cases:
        lengths = [0, 1, 2, 3, 4, 31, 32, 33, 63, 64, 65, 511, 512, 513, 516, 1024]
        for page in (64, 128):
            for left in (511, 512):
                for queries in (1, 2, 3, 4):
                    for no_sink in (False, True):
                        config = SimpleNamespace(batch=len(lengths), queries=queries, page_size=page,
                                                 window_left=left, kv_length=1024, no_sink=no_sink)
                        tensors = inputs(config, lengths)
                        pair = variants(libraries, tensors, config)
                        errors = check(pair, tensors, config, all_queries=True)
                        emit({"type": "edge_correctness", "page_size": page, "window_left": left,
                              "queries": queries, "sink": not no_sink, "request_lengths": lengths,
                              "output_and_lse_bitwise_equal": True, "fp32_relative_l2": errors}, args.output)
    tensors = inputs(args)
    pair = variants(libraries, tensors, args)
    errors = check(pair, tensors, args)
    emit({"type": "correctness", "output_and_lse_bitwise_equal": True,
          "fp32_relative_l2": errors}, args.output)
    snapshots = {name: variant.out.clone() for name, variant in pair.items()}
    graphs = {name: variant.capture(args.iterations) for name, variant in pair.items()}
    for graph in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in pair}
    names = list(pair)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for round_index in range(args.rounds + len(names)):
        shift = round_index % len(names)
        for name in names[shift:] + names[:shift]:
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            if round_index >= len(names):
                samples[name].append(start.elapsed_time(end) * 1000 / args.iterations)
    flops = 2 * HEADS * (DIM + DIM) * args.batch * args.queries * (args.window_left + 1)
    baseline = statistics.median(samples[names[0]])
    for name, variant in pair.items():
        assert torch.equal(variant.out, snapshots[name])
        latency = statistics.median(samples[name])
        tflops = flops / (latency * 1e6)
        emit({"type": "benchmark", "variant": name, "median_us": latency,
              "samples_us": samples[name], "useful_flops": flops, "useful_tflops": tflops,
              "mfu_percent": tflops / 415.0 * 100, "relative_latency_percent": (latency / baseline - 1) * 100,
              "speedup": baseline / latency, "graph_output_bitwise_stable": True}, args.output)
    if args.trace:
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            for name in names:
                with torch.profiler.record_function(name):
                    graphs[name].replay()
                    torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.trace))


if __name__ == "__main__":
    main()
