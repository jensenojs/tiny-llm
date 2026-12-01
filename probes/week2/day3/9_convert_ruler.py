"""尺子: 整台 GPU 每秒最多完成多少次整数转 float。

跑法 (仓库根目录): PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/9_convert_ruler.py

要回答的问题: 第 2 版右段每秒做的整数转 float, 离这台机器做这件事的上限有多近。
上限不能从 kernel 里推, 要单独测: 让大量线程只做互相独立的转换, 线程数逐档加大,
每秒完成的条数停住的地方就是上限 (服务速率)。

每个线程跑 ITERS 轮, 每轮推进 8 条互相独立的链, 每条链做一次 (下面三种写法之一):
    convert  acc += float(c & 0xF)                                    整数转 float
    trick    acc += as_type<float>(0x4B000000 | (c & 0xF)) - 2^23     第 3 版的写法
    base     acc += as_type<float>(0x3F800000 | (c & 0xF))            不转换, 只留按位与/或和浮点加
三种写法都另有一次 c += 常数。8 条链让一个线程自己就有 8 条不互相等待的指令。
base 是对照: convert 与 base 的差来自转换本身。

两种派发几何, 干活的线程数相同:
    full  每个 threadgroup 256 个线程, 全部干活
    v2    照抄扩展第 2 版在 M=1 时的派发: threadgroup 16 x 64, 只有 x=0 的线程干活, 其余立刻返回
v2 几何下测得的上限, 才能直接与第 2 版的转换条数比较。
"""

import statistics
import time

import mlx.core as mx

ITERS = 4096
CHAINS = 8

STEP = {
    "convert": "float(c{j} & 0xFu)",
    "trick": "(as_type<float>(0x4B000000u | (c{j} & 0xFu)) - 8388608.0f)",
    "base": "as_type<float>(0x3F800000u | (c{j} & 0xFu))",
}


HEAD = {
    "full": "    uint gid = thread_position_in_grid.x;",
    "v2": "    if (thread_position_in_grid.x != 0) return;\n    uint gid = thread_position_in_grid.y;",
}


def body(expr, layout):
    decl = "\n".join(f"    uint c{j} = seed[0] + gid * {CHAINS} + {j}; float acc{j} = 0.0f;" for j in range(CHAINS))
    step = "\n".join(f"        acc{j} += {expr.format(j=j)}; c{j} += 0x9E3779B9u;" for j in range(CHAINS))
    total = " + ".join(f"acc{j}" for j in range(CHAINS))
    return f"""
{HEAD[layout]}
{decl}
    for (int i = 0; i < {ITERS}; ++i) {{
{step}
    }}
    out[gid] = {total};
"""


KERNELS = {
    (layout, tag): mx.fast.metal_kernel(
        name=f"convert_ruler_{layout}_{tag}", input_names=["seed"], output_names=["out"], source=body(expr, layout)
    )
    for layout in HEAD
    for tag, expr in STEP.items()
}


def run(layout, tag, seed, workers):
    if layout == "full":
        grid, tg = (workers, 1, 1), (256, 1, 1)
    else:
        grid, tg = (16, workers, 1), (16, 64, 1)
    return KERNELS[(layout, tag)](
        inputs=[seed], grid=grid, threadgroup=tg, output_shapes=[(workers,)], output_dtypes=[mx.float32]
    )[0]


def bench(fn, warmup=3, iters=7):
    for _ in range(warmup):
        mx.eval(fn())
    ts = []
    for _ in range(iters):
        mx.synchronize()
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts)


def main():
    seed = mx.array([12345], dtype=mx.uint32)
    print(f"每个干活的线程 {ITERS} 轮 x {CHAINS} 条链; 每格 7 次取中位")
    print("条/ns = 干活线程数 x 轮数 x 链数 / 时间 (时间含约 0.15 ms 调用开销)")
    with mx.stream(mx.gpu):
        for layout in HEAD:
            print(f"\n== 派发几何 {layout}")
            print(f"{'干活线程':>8} | " + " | ".join(f"{t:>8} ms  条/ns" for t in STEP))
            for workers in (1024, 2560, 5120, 10240, 20480, 40960, 81920, 163840, 327680):
                cells = []
                for tag in STEP:
                    t = bench(lambda: run(layout, tag, seed, workers))
                    rate = workers * ITERS * CHAINS / (t * 1e9)
                    cells.append(f"{t * 1e3:11.3f} {rate:6.1f}")
                print(f"{workers:>8} | " + " | ".join(cells))


if __name__ == "__main__":
    main()
