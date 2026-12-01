"""第 3 版的时间卡在 F32 流水线的吞吐上，还是卡在每个线程自己的依赖链上。

跑法 (仓库根目录): PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/10_v3_dependency.py

用 mx.fast.metal_kernel 复刻第 3 版，派发几何照抄扩展 (每组 16 x 64 线程, 只有 x=0 的线程干活)，
只改最内层的累加方式，三种写法:
    base   与第 3 版相同: 一个 acc, 每步 acc += a*w, 每步都要等上一步的 acc
    split  四个累加器 acc[s & 3], 最后相加: 浮点运算条数不变, 依赖链缩短到四分之一
    extra  base 再加一条与 acc 无关的累加 acc2 += w*w: 依赖链长度不变, 每步多一条浮点乘加
两个候选的预测:
    F32 吞吐到顶       split 时间不变;  extra 时间按多出的浮点条数上涨
    等依赖链上的结果   split 时间下降;  extra 时间基本不变
split 改变了加法顺序, 结果与 base 不逐位相等, 只报最大差。

实测 (M4, 2026-11-24, N=2560 M=1, 两次运行; 单位 us, 括号内是与 base 的比值):
    K      ext v3        base          split                      extra
    1024   334 / 348     291 / 316     327 (1.12) / 334 (1.05)    387 (1.33) / 392 (1.24)
    4096   685 / 831     705 / 758     736 (1.04) / 761 (1.00)    828 (1.17) / 856 (1.13)
    16384  2174 / 2133   2046 / 2469   2239 (1.09) / 3387 (1.37)  2529 (1.24) / 3240 (1.31)
base 与扩展 v3 每档逐位相等; split 最大差 0.0001 到 0.125 (bf16 舍入量级)。
第二次运行 K=16384 一行 base 自身从 2046 跳到 2469, 机器上有别的负载, 该行不作数。
读法: split 不变快, 依赖链不是主要限制; extra 慢 13% 到 33%, 与最内层每步 4 条浮点指令
(v3.ll 65 号块: fadd、两条 fmuladd、fpext) 多一条约 +25% 同量级, 与「某种吞吐到顶」相符。
多出的那条乘加同时加在 F32 流水线和整体发射上, 这组实验区分不了两者。
"""

import statistics
import time

import mlx.core as mx
from tiny_llm.quantize import quantized_matmul_vanilla

HEAD = """
    uint m = thread_position_in_grid.x;
    uint k = thread_position_in_grid.y;
    if (m >= uint(M) || k >= uint(K)) return;
    const int words_per_row  = N / 8;
    const int groups_per_row = N / 128;
    const device uint32_t*   b_row = b + k * words_per_row;
    const device bfloat16_t* s_row = scales + k * groups_per_row;
    const device bfloat16_t* z_row = biases + k * groups_per_row;
    const device bfloat16_t* a_row = a + m * N;
"""
LOOP = """
    for (int g = 0; g < groups_per_row; ++g) {
        const float scale = float(s_row[g]);
        const float bias  = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;
                const float w = q * scale + bias;
                STEP
            }
        }
    }
"""
VARIANTS = {
    "base": ("float acc = 0.0f;", "acc += float(a_row[word * 8 + s]) * w;", "acc"),
    "split": ("float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};",
              "acc[s & 3] += float(a_row[word * 8 + s]) * w;",
              "(acc[0] + acc[1]) + (acc[2] + acc[3])"),
    "extra": ("float acc = 0.0f; float acc2 = 0.0f;",
              "acc += float(a_row[word * 8 + s]) * w; acc2 += w * w;",
              "acc + acc2 * 1e-30f"),
}


def source(init, step, result):
    return HEAD + "    " + init + LOOP.replace("STEP", step) + f"    out[m * K + k] = bfloat16_t({result});\n"


KERNELS = {
    tag: mx.fast.metal_kernel(
        name=f"v3_dep_{tag}", input_names=["scales", "biases", "a", "b"], output_names=["out"],
        source=source(*parts))
    for tag, parts in VARIANTS.items()
}


def run(tag, sc, bi, x, wq, M, N, K):
    return KERNELS[tag](
        inputs=[sc, bi, x, wq], template=[("M", M), ("N", N), ("K", K)],
        grid=(16, ((K + 63) // 64) * 64, 1), threadgroup=(16, 64, 1),
        output_shapes=[(M, K)], output_dtypes=[mx.bfloat16])[0]


R = 20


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
    return statistics.median(t_batch(fn) for _ in range(iters))


def main():
    N, M = 2560, 1
    with mx.stream(mx.gpu):
        print("每格: 每个 dispatch 的 us (连续 20 次平均, 25 批取中位); 括号里是与 base 的比值")
        print(f"{'K':>6} | {'ext v3':>8} | {'base':>8} | {'split':>16} | {'extra':>16} | base==ext  split 最大差")
        for K in (1024, 4096, 16384):
            mx.random.seed(0)
            w = mx.random.normal((K, N)).astype(mx.bfloat16)
            x = mx.random.normal((M, N)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=128, bits=4)
            mx.eval(wq, sc, bi, x)
            ext = lambda: quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True, vanilla_version=3)
            f = {t: (lambda t=t: run(t, sc, bi, x, wq, M, N, K)) for t in VARIANTS}
            ye, yb, ys = ext(), f["base"](), f["split"]()
            same = mx.array_equal(ye, yb).item()
            diff = mx.max(mx.abs(ys.astype(mx.float32) - yb.astype(mx.float32))).item()
            te = bench(ext)
            t = {tag: bench(fn) for tag, fn in f.items()}
            print(f"{K:>6} | {te:8.1f} | {t['base']:8.1f} | {t['split']:8.1f} ({t['split']/t['base']:4.2f}) | "
                  f"{t['extra']:8.1f} ({t['extra']/t['base']:4.2f}) | {same!s:<9}  {diff:.4f}")


if __name__ == "__main__":
    main()
