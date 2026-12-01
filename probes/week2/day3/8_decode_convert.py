"""第 2 版 kernel 的解码一行换一种写法, 其余不动, 看时间变不变。

跑法 (仓库根目录): PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/8_decode_convert.py

动机: K=1024 与 K=16384 的采样里, 第 2 版的 Integer and Complex Limiter 是 96% 到 98%,
是唯一贴近上限的执行部件 (docs/evidence/day3-vanilla-counters.md)。解码一行
    q = float((packed >> (4*s)) & 0xF)
里有一次整数转 float (AIR 里是 air.convert.f.f32.u.i32)。这里只改这一处:
    A  与第 2 版同式
    B  把 4 位码放进 float 的尾数再减去 2^23: as_type<float>(0x4B000000 | q) - 8388608.0f
       q 在 0..15 内两式结果逐位相同, B 用一次按位或和一次浮点减法代替整数转 float。
两版用 mx.fast.metal_kernel 编译, 派发几何照抄扩展里的第 2 版 (每组 16 x 64 线程,
x 方向只有 m=0 的线程干活), 再与扩展本身的第 2 版对照, 确认 A 复现了扩展的时间。
"""

import statistics
import time

import mlx.core as mx
from tiny_llm.quantize import quantized_matmul_vanilla

BODY = """
    uint m = thread_position_in_grid.x;
    uint k = thread_position_in_grid.y;
    if (m >= uint(M) || k >= uint(K)) return;
    const int words_per_row  = N / 8;
    const int groups_per_row = N / 128;
    const device uint32_t*   b_row = b + k * words_per_row;
    const device bfloat16_t* s_row = scales + k * groups_per_row;
    const device bfloat16_t* z_row = biases + k * groups_per_row;
    const device bfloat16_t* a_row = a + m * N;
    float acc = 0.0f;
    for (int g = 0; g < groups_per_row; ++g) {
        const float scale = float(s_row[g]);
        const float bias  = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {
                const float q = DECODE;
                const float w = q * scale + bias;
                acc += float(a_row[word * 8 + s]) * w;
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
"""

DECODES = {
    "A": "float((packed >> (4 * s)) & 0xF)",
    "B": "(as_type<float>(0x4B000000u | ((packed >> (4 * s)) & 0xFu)) - 8388608.0f)",
}

KERNELS = {
    tag: mx.fast.metal_kernel(
        name=f"decode_probe_{tag}",
        input_names=["scales", "biases", "a", "b"],
        output_names=["out"],
        source=BODY.replace("DECODE", expr),
    )
    for tag, expr in DECODES.items()
}


def run_probe(tag, sc, bi, x, wq, M, N, K):
    return KERNELS[tag](
        inputs=[sc, bi, x, wq],
        template=[("M", M), ("N", N), ("K", K)],
        grid=(16, ((K + 63) // 64) * 64, 1),
        threadgroup=(16, 64, 1),
        output_shapes=[(M, K)],
        output_dtypes=[mx.bfloat16],
    )[0]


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
        print("K       ext v2 us   A us      B us      B/A     A==ext  B==A")
        for K in (256, 1024, 4096, 16384):
            mx.random.seed(0)
            w = mx.random.normal((K, N)).astype(mx.bfloat16)
            x = mx.random.normal((M, N)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=128, bits=4)
            mx.eval(wq, sc, bi, x)
            ext = lambda: quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True, vanilla_version=2)
            pa = lambda: run_probe("A", sc, bi, x, wq, M, N, K)
            pb = lambda: run_probe("B", sc, bi, x, wq, M, N, K)
            ya, yb, ye = pa(), pb(), ext()
            mx.eval(ya, yb, ye)
            same_ext = mx.array_equal(ya, ye).item()
            same_ab = mx.array_equal(ya, yb).item()
            te, ta, tb = bench(ext), bench(pa), bench(pb)
            print(f"{K:<7} {te:9.1f}  {ta:8.1f}  {tb:8.1f}  {tb / ta:6.3f}   {same_ext!s:<6}  {same_ab}")


if __name__ == "__main__":
    main()
