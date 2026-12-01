"""vanilla 各版 kernel 每步代价的 N 扫描, 三个版本在同一张表里对照。

固定 K=1024 (输出个数), 只改每个线程的步数 N, 每步时间 = (耗时 - 调用开销) / N。
调用开销用一次极小的 MLX 运算测 (同样走 eval + synchronize)。

三版都走模型路径 (quantized_matmul_vanilla -> 扩展 -> cpp 的 vanilla 分支), 派发几何是同一份代码,
只是 kernel 名不同: vanilla_version=1 派发 quantized_matmul_vanilla_w4a16_g128 (Day 2 的逐 n 循环),
2 派发 _v2 (三层循环), 3 派发 _v3 (第 2 版的解码不做整数转 float)。模型默认用 3。
各版的源码与实测对照见 src/extensions/src/quantized_matmul.metal 里各 kernel 上下的注释。

这里的「每步」是 K=1024 个输出同时在算时总时间摊到每一步上的值, 等于
「一个线程走一步的时间 ÷ 平均同时在算的输出个数 × 1024」; 只有平均并发等于 1024 时
它才是一个线程单独走一步的时间。

跑法: PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/5_vanilla_step_scan.py [标签]

读法: N 小时调用开销的抖动被放大 (开销约 0.2 ms, 本身抖 0.02 ms, 在 N=640 上就是每步 30 ns),
以 N>=5120 为准。

本机实测 (M4, 2026-11-23, 每步 ns, 三次, 当时只有前两版):
    N       第 1 版                 第 2 版
    640     516 / 250 / 265         193 /  41 / 100
    1280    441 / 231 / 271         160 /  65 /  84
    2560    433 / 254 / 248         128 /  73 /  81
    5120    280 / 242 / 249          88 /  85 /  85
    10240   249 / 257 / 246          85 /  76 /  82
三次里两版输出都逐位相等。第 1 版约 240 到 280 ns, 第 2 版约 76 到 88 ns。
落地第 3 版后, 2026-11-24 三版并排补测 (每步 ns, 三次):
    N       第 1 版                 第 2 版               第 3 版
    5120    251 / 242 / 251         90 / 100 / 89         61 / 68 / 54
    10240   247 / 258 / 244         85 /  82 / 82         60 / 57 / 56
三版逐位相等, 第 3 版对 mx.quantized_matmul 的最大绝对误差不超过 0.0005。
更细的口径与逐行代价见 docs/day3-kernel-deep-dive.md「把重复取数提出循环」。
"""

import statistics
import sys
import time

import mlx.core as mx

from tiny_llm.quantize import quantized_matmul_vanilla

VERSIONS = (1, 2, 3)


def bench(fn, warmup=5, iters=50):
    for _ in range(warmup):
        mx.eval(fn())
    samples = []
    for _ in range(iters):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def main():
    label = sys.argv[1] if len(sys.argv) > 1 else ""
    K = 1024
    with mx.stream(mx.gpu):
        tiny = mx.zeros((4,))
        overhead = bench(lambda: tiny + 1)
        print(f"[{label}] K={K}, 调用开销 {overhead:.3f} ms")
        head = "".join(f"  第{v}版 ms  每步 ns" for v in VERSIONS)
        print(f"{'N':>6}{head}  各版逐位相等  第 3 版对 mx.quantized_matmul 的 max_abs_err")
        for N in (640, 1280, 2560, 5120, 10240):
            mx.random.seed(0)
            w = mx.random.normal((K, N)).astype(mx.bfloat16)
            x = mx.random.normal((1, N)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=128, bits=4)
            mx.eval(w, x, wq, sc, bi)
            run = lambda v: quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True, vanilla_version=v)
            ref = mx.quantized_matmul(x, wq, sc, bi, transpose=True, group_size=128, bits=4)
            outs = [run(v) for v in VERSIONS]
            mx.eval(*outs, ref)
            same = all(bool(mx.all(o == outs[0]).item()) for o in outs[1:])
            err = float(mx.max(mx.abs(outs[-1].astype(mx.float32) - ref.astype(mx.float32))).item())
            cells = ""
            for v in VERSIONS:
                t = bench(lambda: run(v))
                cells += f"  {t:>9.3f} {(t - overhead) * 1e6 / N:>8.1f}"
            print(f"{N:>6}{cells}  {same!s:>12}  {err:.4f}")


if __name__ == "__main__":
    main()
