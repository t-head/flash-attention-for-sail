"""Time D512 SWA through the public FA3 API on M890P."""

import argparse
import statistics

import torch

from flash_attn_interface import flash_attn_varlen_func, flash_attn_with_kvcache


def measure(forward, iterations, rounds):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            forward()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            result = forward()
        graph.replay()
        if not torch.isfinite(result).all().item():
            raise RuntimeError("nonfinite attention output")
        start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        samples = []
        for _ in range(rounds):
            start.record()
            for _ in range(iterations):
                graph.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop) * 1000 / iterations)
    return statistics.median(samples)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 8, 16, 32])
    parser.add_argument("--heads", type=int, choices=[64, 128], default=64)
    parser.add_argument("--page-size", type=int, choices=[64, 128], default=64)
    parser.add_argument("--kv", type=int, default=16384)
    parser.add_argument("--prefill", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=9)
    args = parser.parse_args()
    if min(*args.batch, args.prefill, args.iterations, args.rounds) <= 0 or args.kv < 4:
        parser.error("positive sizes and at least four KV positions are required")
    torch.manual_seed(512)
    opts = dict(dtype=torch.bfloat16, device="cuda")
    common = dict(causal=True, window_size=(512, 0), s_aux=torch.randn(args.heads, device="cuda"))
    print("mode,batch,queries,kv,heads,splits,median_us,mfu_percent")

    def report(mode, batch, queries, kv, splits, forward):
        us = measure(forward, args.iterations, args.rounds)
        visible = sum(min(513, pos + 1) for pos in range(kv - queries, kv))
        flops = 4 * batch * args.heads * 512 * visible
        mfu = 100 * flops / (us * 1e-6 * 415e12)
        print(f"{mode},{batch},{queries},{kv},{args.heads},{splits},{us:.2f},{mfu:.2f}", flush=True)

    n = args.prefill
    cu = torch.tensor([0, n], dtype=torch.int32, device="cuda")
    q = torch.randn(n, args.heads, 512, **opts)
    k, v = torch.randn(2, n, 1, 512, **opts)
    report("packed", 1, n, n, 1,
           lambda: flash_attn_varlen_func(q, k, v, cu, cu, n, n, num_splits=1, **common))

    pages = (args.kv + args.page_size - 1) // args.page_size
    for batch in args.batch:
        table = torch.randperm(batch * pages, dtype=torch.int32, device="cuda").view(batch, pages)
        lengths = torch.full((batch,), args.kv, dtype=torch.int32, device="cuda")
        k, v = torch.randn(2, batch * pages, args.page_size, 1, 512, **opts)
        for queries in (1, 4):
            q = torch.randn(batch, queries, args.heads, 512, **opts)
            for splits in (1, 2, 4, 8):
                report("paged", batch, queries, args.kv, splits,
                       lambda: flash_attn_with_kvcache(q, k, v, page_table=table,
                                                       cache_seqlens=lengths, num_splits=splits, **common))


if __name__ == "__main__":
    main()
