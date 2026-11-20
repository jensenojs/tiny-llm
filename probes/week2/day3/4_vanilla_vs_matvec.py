"""Decode 形状下 vanilla kernel 与 matvec kernel 的耗时对比。

同一份量化权重/激活, M=1 (decode), 分别调用:
  quantized_matmul_vanilla  — 一条线程算一个输出 (Day 2 的 kernel)
  quantized_matvec_custom   — 一个 SIMD group 算一个输出 (Day 3 的 kernel)
mx.eval 同步计时, 多轮取中位。两者都走 Python->C++->Metal 的完整路径。

跑法: PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/4_vanilla_vs_matvec.py

本机实测 (M4, 2026-11-20), 50 轮中位:
  K      vanilla    matvec    speedup   max_abs_err
  512    1.130 ms   0.212 ms   5.34x     0.000
  1024   1.178 ms   0.312 ms   3.78x     0.000
  2048   1.425 ms   0.250 ms   5.70x     0.000
  4096   2.253 ms   0.286 ms   7.87x     0.000
  M=2/4/8 @ K=2048:  5.30x / 6.16x / 3.76x

max_abs_err 多数为 0, 证明两个 kernel 数值一致, matvec 真在工作。

预测复核: 事前预测"十几到二十倍、贴 roof(70 GB/s)", 实测 3.8~7.9x。
matvec K=2048 读权重 2.6MB / 0.25ms ≈ 10.5 GB/s, 仍远低于 roof。
抬并发 (2048→65536 线程) 拿到 5x 量级, 但没贴 roof; 剩余瓶颈未定位
(B=1 每输出一组、grid 2048 组的调度开销是候选), 属实测暴露的新问题。
"""

import statistics
import sys
from pathlib import Path

import mlx.core as mx

SRC = Path(__file__).resolve().parents[3] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tiny_llm.quantize import quantized_matmul_vanilla, quantized_matvec_custom


def bench(fn, warmup=5, iters=50):
    for _ in range(warmup):
        mx.eval(fn())
    samples = []
    for _ in range(iters):
        mx.synchronize()
        import time
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def run_case(name, M, K, N=2560):
    """M 行激活, K 行权重, N=点积长度 (qwen3 hidden size 取 2560)."""
    mx.random.seed(0)
    w = mx.random.normal((K, N)).astype(mx.bfloat16)
    x = mx.random.normal((M, N)).astype(mx.bfloat16)
    w_q, scales, biases = mx.quantize(w, group_size=128, bits=4)
    mx.eval(w_q, scales, biases, x)

    def vanilla():
        return quantized_matmul_vanilla(
            scales, biases, 128, 4, x, w_q, transpose_b=True
        )

    def matvec():
        return quantized_matvec_custom(
            scales, biases, 128, 4, x, w_q, transpose_b=True
        )

    # 先核对数值一致 (matvec 只支持 M<=8)
    a = mx.eval(vanilla())[0] if False else vanilla()
    b = matvec()
    mx.eval(a, b)
    err = float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))).item())
    tv = bench(vanilla)
    tm = bench(matvec)
    print(
        f"{name:24s} M={M:<3d} K={K:<5d} "
        f"vanilla={tv:8.3f} ms  matvec={tm:8.3f} ms  "
        f"speedup={tv / tm:5.2f}x  max_abs_err={err:.3f}"
    )


def main():
    with mx.stream(mx.gpu):
        print("decode 形状 (M=1), 不同输出维度 K:")
        for K in (512, 1024, 2048, 4096):
            run_case("decode", 1, K)
        print("\nM 边界 (matvec 只支持 M<=8):")
        for M in (2, 4, 8):
            run_case("small-M", M, 2048)


if __name__ == "__main__":
    main()
