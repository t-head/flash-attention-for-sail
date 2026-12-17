"""Compare production D512 decode kernels with preallocated buffers and CUDA Graphs."""
import argparse
import ctypes
import datetime
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch


HEADS, DIM = 64, 512


def emit(record, path):
    line = json.dumps(record, sort_keys=True)
    print(line, flush=True)
    with path.open("a") as stream:
        stream.write(line + "\n")


class Variant:
    def __init__(self, name, library, splits, staged, inputs, args):
        self.name, self.splits, self.staged = name, splits, staged
        self.library = ctypes.CDLL(str(library.resolve()), mode=ctypes.RTLD_LOCAL)
        self.function = self.library.mimo_d512_decode
        self.function.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        self.function.restype = ctypes.c_int
        q, k, v, sink, table, lengths = inputs
        self.out = torch.empty_like(q)
        self.lse = torch.empty((args.batch, HEADS, args.queries), device="cuda", dtype=torch.float32)
        self.partial_out = torch.empty((splits, args.batch, HEADS, args.queries, DIM),
                                       device="cuda", dtype=torch.float32) if splits > 1 else None
        self.partial_lse = torch.empty((splits, args.batch, HEADS, args.queries),
                                       device="cuda", dtype=torch.float32) if splits > 1 else None
        total = args.batch * args.queries
        rows = (total + 15) // 16 * 16 + args.batch * 528
        self.workspace = torch.empty((2, rows, DIM), device="cuda", dtype=torch.bfloat16) if staged else None
        buffers = (q, k, v, self.out, self.lse, sink, table, lengths,
                   self.partial_out, self.partial_lse, self.workspace)
        self.buffers = buffers
        self.arguments = (*(x.data_ptr() if x is not None else None for x in buffers),
                          args.batch, args.queries, table.shape[1], args.page_size,
                          args.window_left, splits)

    def launch(self):
        status = self.function(*self.arguments, torch.cuda.current_stream().cuda_stream)
        if status:
            raise RuntimeError(f"{self.name}: native launch failed: {status}")

    def capture(self, iterations):
        for _ in range(4):
            self.launch()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(iterations):
                self.launch()
        return graph


def reference(inputs, args, ids):
    q, k, v, sink, table, lengths = inputs
    outputs, normalizers = [], []
    for index in ids:
        batch, query = divmod(index, args.queries)
        end = args.kv_length - args.queries + query + 1
        begin = max(0, end - args.window_left - 1)
        positions = torch.arange(begin, end, device="cuda", dtype=torch.int64)
        physical = table[batch, positions // args.page_size].long()
        keys = k[physical, positions % args.page_size, 0].float()
        values = v[physical, positions % args.page_size, 0].float()
        scores = q[batch, query].float() @ keys.T / math.sqrt(DIM)
        logits = torch.cat((scores, sink[:, None]), dim=1) if sink is not None else scores
        denominator = torch.logsumexp(logits, dim=1)
        outputs.append((scores - denominator[:, None]).exp() @ values)
        normalizers.append(denominator)
    return torch.stack(outputs), torch.stack(normalizers)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--splits", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--staged-control", action="store_true")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--queries", type=int, default=4, choices=(1, 2, 3, 4))
    parser.add_argument("--kv-length", type=int, default=16384)
    parser.add_argument("--page-size", type=int, default=64, choices=(64, 128))
    parser.add_argument("--window-left", type=int, default=512, choices=(511, 512))
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--peak-tflops", type=float, default=415.0)
    parser.add_argument("--seed", type=int, default=4319)
    parser.add_argument("--no-sink", action="store_true")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("refusing to overwrite an existing result file")
    if min(args.batch, args.rounds, args.iterations) < 1:
        parser.error("batch, rounds and iterations must be positive")
    if args.kv_length < args.window_left + args.queries or args.kv_length % args.page_size:
        parser.error("KV length must fill every window and be a multiple of the page size")
    assert torch.cuda.device_count() == 1, "Expose exactly one idle M890P"
    properties = torch.cuda.get_device_properties(0)
    assert "M890" in properties.name, properties
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(args.seed)
    data = lambda *shape: torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    sink = None if args.no_sink else torch.randn(HEADS, device="cuda", dtype=torch.float32)
    pages = args.batch * args.kv_length // args.page_size
    table = torch.randperm(pages, device="cuda", dtype=torch.int32).view(args.batch, -1)
    lengths = torch.full((args.batch,), args.kv_length, device="cuda", dtype=torch.int32)
    q = data(args.batch, args.queries, HEADS, DIM)
    k, v = data(pages, args.page_size, 1, DIM), data(pages, args.page_size, 1, DIM)
    inputs = (q, k, v, sink, table, lengths)
    variants = {"baseline_direct": Variant("baseline_direct", args.baseline, 1, False, inputs, args)}
    if args.staged_control:
        variants["baseline_staged"] = Variant("baseline_staged", args.baseline, 1, True, inputs, args)
    if args.candidate:
        for splits in args.splits:
            if splits not in (1, 2, 4, 8):
                parser.error("supported split counts: 1, 2, 4, 8")
            name = "candidate_split" + str(splits)
            variants[name] = Variant(name, args.candidate, splits, False, inputs, args)
    emit({
        "type": "metadata", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "device": properties.name, "sm_count": properties.multi_processor_count,
        "torch": torch.__version__, "batch": args.batch, "queries": args.queries,
        "kv_length": args.kv_length, "page_size": args.page_size, "window_left": args.window_left,
        "heads": HEADS, "dimension": DIM, "seed": args.seed,
        "iterations": args.iterations, "rounds": args.rounds, "sink": not args.no_sink,
        "peak_reference_tflops": args.peak_tflops, "peak_reference_kind": "BF16 reference ceiling",
        "library_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (args.baseline, args.candidate) if p is not None},
    }, args.output)
    total = args.batch * args.queries
    ids = sorted(set([0, min(3, total - 1), total // 2, total - 1]))
    expected, expected_lse = reference(inputs, args, ids)
    snapshots = {}
    for name, variant in variants.items():
        variant.out.fill_(float("nan"))
        variant.lse.fill_(float("nan"))
        variant.launch()
        torch.cuda.synchronize()
        assert torch.isfinite(variant.out).all().item(), name
        assert torch.isfinite(variant.lse).all().item(), name
        actual = variant.out.view(-1, HEADS, DIM)[ids].float()
        delta = actual - expected
        relative = (delta.norm() / expected.norm()).item()
        assert relative < 0.01, (name, relative)
        actual_lse = variant.lse.transpose(1, 2).reshape(total, HEADS)[ids]
        torch.testing.assert_close(actual_lse, expected_lse, rtol=1e-5, atol=5e-4)
        snapshots[name] = variant.out.view(-1, HEADS, DIM)[ids].clone()
        emit({"type": "sanity", "variant": name, "relative_l2": relative,
              "max_absolute_error": delta.abs().max().item(),
              "max_lse_error": (actual_lse - expected_lse).abs().max().item()}, args.output)
    if "candidate_split1" in variants:
        assert torch.equal(variants["candidate_split1"].out, variants["baseline_direct"].out)
        assert torch.equal(variants["candidate_split1"].lse, variants["baseline_direct"].lse)
    if "baseline_staged" in variants:
        assert torch.equal(variants["baseline_staged"].out, variants["baseline_direct"].out)
        assert torch.equal(variants["baseline_staged"].lse, variants["baseline_direct"].lse)
    graphs = {name: variant.capture(args.iterations) for name, variant in variants.items()}
    for graph in graphs.values():
        for _ in range(5):
            graph.replay()
    torch.cuda.synchronize()
    samples = {name: [] for name in variants}
    names = list(variants)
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
    if args.trace:
        if args.trace.exists():
            raise FileExistsError(args.trace)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            for name in names:
                with torch.profiler.record_function(name):
                    graphs[name].replay()
                    torch.cuda.synchronize()
        profile.export_chrome_trace(str(args.trace))
    pairs = total * (args.window_left + 1)
    flops = 2 * HEADS * (DIM + DIM) * pairs
    baseline = statistics.median(samples["baseline_direct"])
    for name, variant in variants.items():
        latency = statistics.median(samples[name])
        tflops = flops / (latency * 1e-6) / 1e12
        assert torch.equal(variant.out.view(-1, HEADS, DIM)[ids], snapshots[name])
        emit({"type": "benchmark", "variant": name, "splits": variant.splits,
              "external_kv_gather": variant.staged, "median_us": latency, "samples_us": samples[name],
              "useful_flops": flops, "useful_tflops": tflops,
              "mfu_percent": tflops / args.peak_tflops * 100,
              "relative_latency_percent": (latency / baseline - 1) * 100,
              "speedup": baseline / latency, "graph_output_bitwise_stable": True}, args.output)


if __name__ == "__main__":
    main()
