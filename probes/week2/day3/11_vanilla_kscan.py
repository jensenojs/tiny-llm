"""vanilla 三版的 K 扫描: 固定 N=2560、M=1, 只改输出个数 K。

每个 dispatch 的时间 = 连续 20 次 dispatch 的总时间 / 20, 25 批取中位 (p25-p75)。
每轮核对第 3 版与第 2 版逐位相等。

跑法 (仓库根目录):
    PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/11_vanilla_kscan.py [标签]
画图:
    python3 probes/week2/day3/7_kscan_plot.py
原始输出: docs/evidence/day3-vanilla-kscan-v123.txt
"""

import statistics
import sys
import time

import mlx.core as mx

from tiny_llm.quantize import quantized_matmul_vanilla

R = 20
VERSIONS = (1, 2, 3)


def t_batch(fn):
    mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(R):
        mx.eval(fn())
    mx.synchronize()
    return (time.perf_counter() - t0) * 1e6 / R


def bench(fn, warmup=3, iters=25):
    for _ in range(warmup):
        mx.eval(fn())
    ts = sorted(t_batch(fn) for _ in range(iters))
    return statistics.median(ts), ts[len(ts) // 4], ts[3 * len(ts) // 4]


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else ""
    N, M = 2560, 1
    with mx.stream(mx.gpu):
        tiny = mx.zeros((4,))
        overhead = bench(lambda: tiny + 1)[0]
        print(f"[{label}] N={N} M={M}; 空调用开销 {overhead:.1f} us")
        head = " | ".join(f"v{v} us (p25-p75)".rjust(24) for v in VERSIONS)
        print(f"{'K':>6} | {head} | v3==v2")
        for K in (1, 16, 256, 1024, 2048, 4096, 8192, 16384):
            mx.random.seed(0)
            w = mx.random.normal((K, N)).astype(mx.bfloat16)
            x = mx.random.normal((M, N)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=128, bits=4)
            mx.eval(wq, sc, bi, x)
            f = {
                v: (lambda v=v: quantized_matmul_vanilla(
                    sc, bi, 128, 4, x, wq, transpose_b=True, vanilla_version=v))
                for v in VERSIONS
            }
            same = mx.array_equal(f[2](), f[3]()).item()
            cells = []
            for v in VERSIONS:
                median, lo, hi = bench(f[v])
                cells.append(f"{median:8.1f} ({lo:7.1f}-{hi:7.1f})".rjust(24))
            print(f"{K:>6} | " + " | ".join(cells) + f" | {same}")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
