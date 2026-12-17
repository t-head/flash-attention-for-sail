"""Check packed and paged prefill for regressions after D512 loader changes."""
import argparse
import ctypes
import datetime
import hashlib
from pathlib import Path
import statistics
from types import SimpleNamespace

import torch

from bench_mimo_d512_decode import Variant, emit
from bench_mimo_d512_loaders import oracle

HEADS, DIM = 64, 512


class Case:
    def __init__(self, name, library, paged, tensors, out, lse, workspace, cu):
        self.name = name
        self.library = ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_LOCAL)
        q, k, v, pk, pv, sink, table, lengths = tensors
        queries = q.shape[0]
        if paged:
            self.function = self.library.mimo_d512_decode
            self.function.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            buffers = (q, pk, pv, out, lse, sink, table, lengths, None, None, workspace)
            self.arguments = (*(x.data_ptr() if x is not None else None for x in buffers),
                              1, queries, table.shape[1], pk.shape[1], 512, 1)
        else:
            self.function = self.library.mimo_d512_packed
            self.function.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            buffers = (q, k, v, out, lse, sink, cu, cu)
            self.arguments = (*(x.data_ptr() for x in buffers), 1, queries, queries, queries, 512)
        self.function.restype = ctypes.c_int
        self.paged = paged

    def launch(self):
        status = self.function(*self.arguments, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"{self.name}: native launch failed: {status}")

    capture = Variant.capture


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--queries", type=int, default=4096)
    parser.add_argument("--page-size", type=int, default=64, choices=(64, 128))
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--seed", type=int, default=4319)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    if args.output.exists() or (args.trace and args.trace.exists()):
        parser.error("refusing to overwrite results")
    if args.queries < 513 or args.queries % args.page_size or min(args.rounds, args.iterations) < 1:
        parser.error("queries must be at least 513 and fill whole pages; rounds/iterations must be positive")
    assert torch.cuda.device_count() == 1
    properties = torch.cuda.get_device_properties(0)
    assert "M890" in properties.name
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    qlen = args.queries
    data = lambda *shape: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    sink = torch.randn(HEADS, device="cuda", dtype=torch.float32)
    q, k, v = data(qlen, HEADS, DIM), data(qlen, 1, DIM), data(qlen, 1, DIM)
    pages = qlen // args.page_size
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(1, pages)
    pk, pv = data(pages, args.page_size, 1, DIM), data(pages, args.page_size, 1, DIM)
    pk[table[0].long()] = k.view_as(pk)
    pv[table[0].long()] = v.view_as(pv)
    lengths = torch.tensor([qlen], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, qlen], device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)
    lse = torch.empty((HEADS, qlen), device="cuda", dtype=torch.float32)
    rows = (qlen + 15) // 16 * 16 + 528
    workspace = torch.empty((2, rows, DIM), device="cuda", dtype=torch.bfloat16)
    tensors = (q, k, v, pk, pv, sink, table, lengths)
    cases = {}
    for paged, mode in [(False, "packed"), (True, "paged")]:
        for label, library in [("baseline", args.baseline), ("candidate", args.candidate)]:
            name = label + "_" + mode
            cases[name] = Case(name, library, paged, tensors, out, lse, workspace, cu)
    emit({"type": "metadata", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
          "device": properties.name, "sm_count": properties.multi_processor_count,
          "torch": torch.__version__, "queries": qlen, "kv_length": qlen, "batch": 1,
          "heads": HEADS, "dimension": DIM, "window_left": 512, "page_size": args.page_size,
          "num_splits": 1, "seed": args.seed, "rounds": args.rounds, "iterations": args.iterations,
          "peak_reference_tflops": 415.0, "reference": "NumPy CPU FP32",
          "shared_input_output_and_staging_allocations": True,
          "library_sha256": {name: hashlib.sha256(path.read_bytes()).hexdigest()
                             for name, path in [("baseline", args.baseline), ("candidate", args.candidate)]},
          "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, args.output)
    config = SimpleNamespace(queries=qlen, page_size=args.page_size, window_left=512)
    ids = sorted(set([0, 31, 511, 512, qlen // 2, qlen - 1]))
    expected, expected_lse = oracle((q.view(1, qlen, HEADS, DIM), pk, pv, sink, table, lengths), config, ids)
    baseline_out, baseline_lse = None, None
    for name, case in cases.items():
        out.fill_(float("nan"))
        lse.fill_(float("nan"))
        case.launch()
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), name
        actual = out[ids].cpu().float()
        relative = ((actual - expected).norm() / expected.norm()).item()
        assert relative < 0.01, (name, relative)
        torch.testing.assert_close(lse.T[ids].cpu(), expected_lse, rtol=1e-5, atol=5e-4)
        if baseline_out is None:
            baseline_out, baseline_lse = out.clone(), lse.clone()
        else:
            assert torch.equal(out, baseline_out), name + ": output differs"
            assert torch.equal(lse, baseline_lse), name + ": LSE differs"
        emit({"type": "correctness", "variant": name, "fp32_relative_l2": relative,
              "all_outputs_and_lse_bitwise_equal": True}, args.output)
    graphs = {name: case.capture(args.iterations) for name, case in cases.items()}
    for name, graph in graphs.items():
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, baseline_out) and torch.equal(lse, baseline_lse), name
        for _ in range(4):
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in cases}
    names = list(cases)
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
    pairs = sum(min(index + 1, 513) for index in range(qlen))
    flops = 2 * HEADS * (DIM + DIM) * pairs
    for name, case in cases.items():
        latency = statistics.median(samples[name])
        reference_name = "baseline_paged" if case.paged else "baseline_packed"
        baseline = statistics.median(samples[reference_name])
        tflops = flops / (latency * 1e6)
        emit({"type": "benchmark", "variant": name, "median_us": latency,
              "mfu_percent": tflops / 415.0 * 100, "useful_tflops": tflops, "useful_flops": flops,
              "relative_latency_percent": (latency / baseline - 1) * 100,
              "external_kv_gather_included": case.paged, "samples_us": samples[name],
              "graph_output_bitwise_stable": True}, args.output)
    assert torch.equal(out, baseline_out) and torch.equal(lse, baseline_lse)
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
