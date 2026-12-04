#include <metal_stdlib>

#include "mlx/backend/metal/kernels/utils.h"

using namespace metal;

// Starter interface map. Implement the named kernels at these checkpoints;
// their argument lists are defined by the matching C++ encoder you complete.
//
// Week 2, Day 2:
//   quantized_matmul_vanilla_w4a16_g128
// Week 2, Day 3:
//   quantized_matvec_x4_fast_w4a16_g128
// Week 2, Day 4:
//   quantized_matmul_simdgroup_w4a16_g128
// Week 3, Day 4:
//   quantized_embedding_w4a16_g128
//
// The x2/x8 tuning variants in the reference extension are deliberately not
// starter interfaces. Add an experimental variant only while running the
// optional scheduling comparison, then keep the selected course path.

// Week 2, Day 2 / Task 3: vanilla 版。一条线程负责一个输出元素 out[m,k],
// 串行扫完整条长度为 N 的点积。解包结果只活在寄存器里, 不物化权重矩阵。
// 第 1 版 decode 的有效带宽约 3.0 GB/s, 离 roof 70 到 90 GB/s 差二十多倍。
// 最初按 Little's law 解释为在途加载太少 (M=1 时 K 线程 x 4B ≈ 8 KB, 灌满带宽
// 要 80 GB/s x 280 ns ≈ 22 KB), 这条解释假设每一步都在等一次 DRAM 往返; 把数据
// 缩进缓存后每步仍是 230 ns, 假设不成立。之后两次改动都由实测定位:
//   第 1 版 -> 第 2 版: 每步 4 次取数里约 71% 重复读上一步的地址, 按数据换新的
//     节奏拆成三层循环, 每步约 250 ns -> 约 83 ns (K=1024 时的平均)。
//   第 2 版 -> 第 3 版: Integer and Complex 流水线在 96% 到 98%, 是唯一贴近上限的
//     执行部件; 解码里的整数转 float 换成按位或加浮点减法, 时间再降约三成。
// 推导与证据见 docs/day3-kernel-deep-dive.md。
// 槽位契约与 quantized_matmul.cpp 的 eval_gpu 一一对应:
//   数组 0 scales / 1 biases / 2 a / 3 b, 输出 4, 标量 5 M / 6 N / 7 K.
// dispatch 的 x 维沿 m、y 维沿 k, 组数向上取整, 越界线程直接返回。
//
// 循环体有三版, 上下并列, 参数表相同。每版上方只写它做了什么;
// 实测数字放在各自函数的下方, 读完循环再对照。
//   quantized_matmul_vanilla_w4a16_g128      第 1 版 (Day 2): 逐 n 一层循环
//   quantized_matmul_vanilla_w4a16_g128_v2   第 2 版: 按数据换新的节奏分三层
//   quantized_matmul_vanilla_w4a16_g128_v3   第 3 版: 第 2 版的解码不再做整数转 float
// 模型默认派发第 3 版: quantized_matmul.cpp 的 vanilla 分支按 vanilla_version 选 kernel 名。

// 第 1 版: 逐 n 一层循环。每一步重新定位 n 住在哪个字、属于哪一组, 再取四次:
// packed、scale、bias、a。四个地址只由 n、k、m 算出。
kernel void quantized_matmul_vanilla_w4a16_g128(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*  b       [[buffer(3)]],
    device bfloat16_t*      out     [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint m = tid.x;
    uint k = tid.y;
    if (m >= uint(M) || k >= uint(K)) return;

    const int words_per_row  = N / 8;    // b 每行的 uint32 数, 8 个 4bit 码一个字
    const int groups_per_row = N / 128;  // scales/biases 每行的组数, 128 个元素一组

    float acc = 0.0f;
    for (int n = 0; n < N; ++n) {
        // 对照 quantize.py 的 step1: Python 版对整个数组一次算完,
        // weight[..., None] >> shifts 靠广播把每个 uint32 同时右移
        // [0,4,...,28] 八种量, 得到 (K, M, 8) 再摊平。
        // 这里一条线程只负责一个元素 n, 不需要广播: 先定位 n 住在哪个字
        // (第 n/8 个 uint32, 行首偏移 k*words_per_row), 再只算它自己的
        // 那一次移位。n%8 就是这个元素在字里的槽位, 低位优先, 所以
        // 移位量是 4*(n%8)——对应 Python 里 shifts[n%8] 那一项。
        uint32_t packed = b[k * words_per_row + n / 8];
        uint q = (packed >> (4 * (n % 8))) & 0xF;  // 0xF 就是 Python 的 mask
        /*
         * 缩小来看，N=16、K=3，每行 2 个字：
         *  b:  [ w0  w1 | w2  w3 | w4  w5 ]
         *        行0      行1      行2
         *  行 1 的行首 = 1 * 2 = 2
         *  第 k 行里，第 n 个 4bit 码住在第 n/8 个字里（每个字装 8 个码），在这个字里是第 n%8 个槽。合起来，地址是 k*words_per_row + n/8。
         *  在字里取码时，槽 s (通过余数去取)占第 4s 到 4s+3 位，低位在前。>> (4*s) 把这 4 位挪到最低位，& 0xF 把其余位清零：
         *  packed = 0x87654321
         *  槽:       7 6 5 4 3 2 1 0
         *  s=0: 0x87654321 & 0xF          = 1
         *  s=2: (0x87654321 >> 8)  & 0xF  = 3
         *  scales[k*groups_per_row + n/128] 是同一个结构：scales 是 K 行的表，每行 groups_per_row = N/128 个，n 属于第 n/128 组。
         */

        // 对照 step2: Python 版把 q reshape 成 (K, G, S) 再让 scales 广播;
        // 这里用下标直接算出 n 属于第几组 (n/128), 行首偏移 k*groups_per_row。
        // 公式相同: w = q*scale + bias。
        float w = float(q) * float(scales[k * groups_per_row + n / 128])
                + float(biases[k * groups_per_row + n / 128]);
        acc += float(a[m * N + n]) * w;
    }
    out[m * K + k] = bfloat16_t(acc);
}

// 第 1 版实测 (M4, macOS 27.2.1, MLX 0.32.4)。
//
// 编译产物 (AIR, xcrun metal -S -emit-llvm): 循环只有一个基本块, 里面 4 条
// device load, 每次迭代各执行一次。packed 的地址是 n>>3, scale、bias 的地址是
// n>>7, 两个移位都在循环里算。scale 与 bias 共用同一个下标, 取数仍是两条。
// 产物: docs/evidence/day3-vanilla-air/v1.ll, 每条指令前标着它来自哪一行源码。
//
// 每步时间 (K=1024, 每步 = (耗时 - 调用开销) / N, 50 轮中位): 约 250 ns (N>=5120, 三次并排实测 242 到 280 ns)。
//
// 逐行代价 (单 kernel 采样, K=1024、N=2560、60 次 dispatch, 2026-11-22;
// 占比按时间读, 每步约 = 占比 x 230 ns; 指令数是归到这一行的静态机器指令条数):
//
//   这一行在一步里做什么                          占比     每步约   指令数
//   取 scale, q 与 scale 转 float, 相乘           27.2%    62 ns     4
//   取 a, 转 float, 乘 w, 累加进 acc              24.5%    56 ns     6
//   n < N 比较, ++n, 跳回循环头                   24.4%    56 ns     9
//   算字下标 n/8, 取 packed                       18.0%    41 ns     3
//   取 bias, 转 float, 相加                        5.1%    12 ns     2
//   没有源码行的编译器指令                          0.9%     2 ns    11
//
// 证据: docs/evidence/day3-vanilla-k1024-x60-source-costs/source-costs.csv。
// 一行里取数与运算各占多少, 这张表没有拆。

// 第 2 版: 循环按数据换新的节奏分三层。
// 第 n 个码住在第 n/8 个字的第 n%8 个槽; 第 n 个元素属于第 n/128 组。
// 所以 packed 每 8 步才换一个字, scale/bias 每 128 步才换一组, 只有 a 每步都是新的。
// 外层每组取一次 scale/bias, 中层每个字取一次 packed, 内层从寄存器里的 packed
// 解出 8 个码, 每步只取 a 一次。累加顺序仍是 n = 0..N-1, 与第 1 版相同。
kernel void quantized_matmul_vanilla_w4a16_g128_v2(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*  b       [[buffer(3)]],
    device bfloat16_t*      out     [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint m = tid.x;
    uint k = tid.y;
    if (m >= uint(M) || k >= uint(K)) return;

    const int words_per_row  = N / 8;    // b 每行的 uint32 数, 8 个 4bit 码一个字
    const int groups_per_row = N / 128;  // scales/biases 每行的组数, 128 个元素一组

    // 第 k 行的行首。b、scales、biases 都是 K 行的表摊平成一维, 行首 = k * 行长;
    // a 是 M 行, 行首 = m * N。缩小来看, N=16、K=3, 每行 2 个字:
    //   b:  [ w0  w1 | w2  w3 | w4  w5 ]
    //         行0      行1      行2        行 1 的行首 = 1 * 2 = 2
    const device uint32_t*   b_row = b + k * words_per_row;
    const device bfloat16_t* s_row = scales + k * groups_per_row;
    const device bfloat16_t* z_row = biases + k * groups_per_row;
    const device bfloat16_t* a_row = a + m * N;

    float acc = 0.0f;
    for (int g = 0; g < groups_per_row; ++g) {            // 每 128 步: 一组
        const float scale = float(s_row[g]);
        const float bias  = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {                 // 每 8 步: 一组 128 个码 = 16 个字
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {                 // 每步: 字里第 s 个码
                // 槽 s 占第 4s 到 4s+3 位, 低位在前。>> (4*s) 挪到最低位, & 0xF 清掉其余位:
                //   packed = 0x87654321, 槽 7..0 依次是 8..1
                //   s=0: 0x87654321 & 0xF = 1;  s=2: (0x87654321 >> 8) & 0xF = 3
                // 对照 quantize.py: Python 版用 shifts = [0,4,...,28] 广播, 一次解开整个数组。
                const float q = float((packed >> (4 * s)) & 0xF);
                const float w = q * scale + bias;          // 与 Python 版 w = q*scale + bias 同式
                acc += float(a_row[word * 8 + s]) * w;
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}

// 第 2 版实测 (与第 1 版同机同条件)。
//
// 编译产物 (AIR): 三个循环头各挂自己的取数。最外层每组 2 条 (scale、bias),
// 中层每 8 步 1 条 (packed), 最内层每步 1 条 (a)。
// 产物: docs/evidence/day3-vanilla-air/v2.ll, 每条指令前标着它来自哪一行源码。
//
// 数值: 5 组形状 (M/K/N = 1/1024/640、1/1024/2560、1/1024/10240、4/512/2560、
// 16/256/1024, seed 0) 的输出与第 1 版逐位相等。
//
// 每步时间 (同上条件): 约 83 ns (N>=5120, 三次并排实测 76 到 88 ns)。
//
// 逐行代价 (同条件采样, 2026-11-23; 每步约 = 占比 x 86 ns):
//
//   这一行在一步里做什么                          占比     每步约   指令数
//   解码: 移位, 掩码, 转 float                    48.0%    41 ns    44
//   取 a, 转 float, 乘 w, 累加进 acc              25.0%    22 ns    60
//   q * scale + bias                             24.0%    21 ns    43
//   中层循环控制                                  1.3%     1 ns     5
//   取 packed                                     0.3%    0.3 ns     2
//   取 scale, 取 bias                            ~0        ~0      1, 1
//
// 证据: docs/evidence/day3-vanilla-rewrite-k1024-x60-source-costs/source-costs.csv。
// 解码器报的静态指令数从 53 条涨到 213 条; AIR 里最内层仍是 8 次的循环。
//
// 往上两层:
//   60 次 dispatch 的 pipeline 时间   12.70 ms -> 4.26 ms
//   projections (decode 128)        109.3 ms -> 41.0 ms
//   有效带宽                          3.0 -> 约 7.7 GB/s
//   e2e decode (in 128 / out 129)    6.88 -> 16.35 tok/s
// 口径与未解释的部分见 docs/day3-kernel-deep-dive.md「把重复取数提出循环」。
// 复现: probes/week2/day3/5_vanilla_step_scan.py (各版并排测每步时间),
//       probes/week2/day3/6_vanilla_air.py (编成 AIR, 指令前穿插源码行)。

// 第 3 版: 循环与第 2 版相同, 只改解码一行里整数转 float 的写法。
//
// 为什么改这一行。第 2 版 K>=1024 以后时间与 K 成正比, 每多一个输出多花的时间固定,
// 属于吞吐受限: 某个部件已经按它的上限在服务。按部件逐个看 counter, 只有一项接近上限:
// Integer and Complex Limiter 在 K=1024 是 96.09%, K=16384 是 97.87%; 同一张表里
// Integer and Conditional 约 11%, ALU Utilization 约 31%, 带宽离 roof 两个数量级。
// 三份读数各缩小一层: counter 缩到 Integer and Complex 这条流水线; 逐行代价缩到解码一行
// (占 48%); AIR 缩到这一行编出的 4 条指令: shl、lshr、and 三条整数运算和一条
// air.convert.f.f32.u.i32。移位与掩码推断记在 Integer and Conditional (11%) 上, 所以先换
// 转换这一条。换完读数按预测移动 (见下表), 由此推断整数转 float 在本机走 Integer and
// Complex 流水线; Apple 的文档里没有明写。
//
// 两版解码一行的对照 (counter 与时间来自 probes/week2/day3/8_decode_convert.py 的等价
// kernel, 派发几何同扩展):
//
//                              第 2 版                         第 3 版
//   源码                       float((packed >> 4s) & 0xF)     as_type<float>(0x4B000000 | code) - 2^23
//   AIR 里这一行的指令          shl lshr and convert            shl lshr and or bitcast fadd
//   最内层 65 号块指令条数       16                              18 (bitcast 只改类型解释)
//   Integer and Complex Limiter 97.87%                          48.12%        (K=16384)
//   F32 Limiter                 32.25%                          89.47%        (K=16384)
//   ALU Utilization             31.90%                          52.07%        (K=16384)
//   GPU Bandwidth               6.21 GiB/s                      9.91 GiB/s    (K=16384)
//   每多一个输出多花             155 到 161 ns                   109 到 114 ns
//   每步 (K=1024, 平均)          约 83 ns                        约 58 ns
//
// 读法: 换掉一条指令, Integer and Complex 减半、时间降约三成, 压力移到 F32 (89%)。
//
// 替换的写法: float 2^23 的位模式是 0x4B000000 (指数 150, 尾数全 0)。在这个指数下
// 尾数最低位代表 1.0, 所以把 0..15 的码按位或进尾数的低 4 位, 得到的 float 恰好是
// 2^23 + q; 再减去 2^23 得到 q。两步都没有舍入, 结果与 float(q) 逐位相同。
// 一条整数转 float 换成一次整数按位或和一次浮点减法。
kernel void quantized_matmul_vanilla_w4a16_g128_v3(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*  b       [[buffer(3)]],
    device bfloat16_t*      out     [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint m = tid.x;
    uint k = tid.y;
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
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;  // == float(code)
                const float w = q * scale + bias;
                acc += float(a_row[word * 8 + s]) * w;
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}

// 第 3 版实测 (与前两版同机, 2026-11-24)。
//
// 编译产物 (AIR): 循环结构与取数位置同第 2 版。最内层 65 号块里
// air.convert.f.f32.u.i32 换成 or、bitcast、fadd 三条, 其余指令不变。
// 产物: docs/evidence/day3-vanilla-air/v3.ll。
//
// 数值: 与前两版逐位相等 (5_vanilla_step_scan.py 的五档 N, K=1024)。
//
// 每步时间 (K=1024, 三次并排): 约 58 ns (N>=5120, 54 到 68 ns); 第 2 版同次约 83 ns。
// counter 与上限的对照见 kernel 上方的表。
//
// e2e decode (in 128 / out 129, 2026-11-24): 26.58 tok/s (docs/evidence/day3-vanilla-v3-e2e.json)。
// 第 2 版的 16.35 tok/s 测于 2026-11-23, 跨日漂移约 20%, 两数只按量级比。
// 口径见 docs/day3-kernel-deep-dive.md「第 3 版：一条执行流水线占满，解码不再做整数转 float」。

// 第 4 版：与第 3 版的唯一代码差异是坐标绑定与派发维度对调。
//
// diff vs v3:
//   - kernel 入口: tid.x/tid.y 从 (m = tid.x, k = tid.y) 对调为 (k = tid.x, m = tid.y)
//   - 派发端 (quantized_matmul.cpp): 线程组从 (x=16|32 沿 m, y=64|32 沿 k)
//     对调为 (x=64|32 沿 k, y=16|32 沿 m), 组数从 (ceil(M/x), ceil(K/y))
//     对调为 (ceil(K/x), ceil(M/y))
//   - 三层点积循环与按位或解码与第 3 版逐字相同
//
// 这一处对调在两个工况上分别消除了两种不同的硬件放大 (Metal 按 tid.x 优先每 32 线程捆成 SIMD group):
//   1. Decode (M=1): v3 每束 SIMD 跨 16 行 m × 2 列 k, 仅 2/32 lane 活跃 (Kernel ALU
//      Inefficiency 93.7%), K=16384 需 8192 束全进循环, F32 发射下界 1.25-1.67 ms 压过
//      内存下界 0.25-0.32 ms。v4 改为横切, 顶行 m=0 打包成 32/32 满活 SIMD (每组 2 束,
//      全网格 512 束), 其余 m >= M 的 30 束整束在入口 return 不进循环, F32 计费指令降为 1/16。
//   2. Prefill (M=128): 两版虽均为 32/32 满活 SIMD, 但循环内取数频率存在 8:1 不对称
//      (a_row[word*8+s] 每步 1 次, b_row[word] 每 8 步 1 次)。v3 同束 32 lane 跨 32 行 m,
//      高频的 a 读取每步做 32 路大跨步聚集 (相邻 lane 隔 2*N 字节); v4 同束共享同一行 m,
//      把每步 1 次的 a 读取变为 32 lane 统一标量广播, 32 路跨步退到每 8 步 1 次的 b 上。
kernel void quantized_matmul_vanilla_w4a16_g128_v4(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*  b       [[buffer(3)]],
    device bfloat16_t*      out     [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint k = tid.x;
    uint m = tid.y;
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
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;
                const float w = q * scale + bias;
                acc += float(a_row[word * 8 + s]) * w;
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}

// 第 4 版实测 (与第 3 版同机并排, 2026-12-01)。
//
// 数值: 24 组边界形状 (M∈{1,2,8,16,17,33}, K∈{1,64,65,1024}) 与第 3 版逐位相等 (max diff = 0.0)。
//
// 单 kernel GPU 时间戳 (batch20 中位数, 两次运行):
//   - Decode (K=16384, N=2560, M=1): v3 1528-1579 us → v4 256-329 us (有效带宽 68-87 GB/s,
//     落入本机参考带宽 70-90 GB/s; 产物: docs/evidence/day3-vanilla-v3-v4-gpu-timestamps.txt)。
//   - Prefill 28 层投影合计 (M=128): v3 270.88 ms → v4 145.96 ms (1.86x), 其中 down_proj
//     (K=1024, N=3072) 2453.9 → 1094.1 us (2.24x); 单变量探针 15_prefill_cause.mm 确认主因
//     为高频 a 从 32 路跨步聚集变为标量广播 (3069.5 → 1300.5 vs v4 1360.6 us;
//     产物: docs/evidence/day3-vanilla-prefill-v3-v4.txt, day3-vanilla-prefill-cause.txt)。
//
// 0.6B 端到端与归因 (128 in / 129 out / prefill-logits=last, 同日并排):
//   - decode:  v3 26.97 tok/s → v4 61.14 tok/s (2.27x); projections 回放 23.13 → 5.02 ms/tok (4.61x)
//   - prefill: v3 494.33 tok/s → v4 821.01 tok/s (1.66x)
//   - 产物: docs/evidence/day3-vanilla-v3-e2e-20261201.json, day3-vanilla-v4-e2e.json,
//     day3-vanilla-v3-attribution-20261201.json, day3-vanilla-v4-attribution.json。
// 口径与 v4 新瓶颈分析见 docs/day3-kernel-deep-dive.md「第 4 版：按硬件计费粒度重算下界与对调线程映射」。

// ============================================================================
// Week 2, Day 3 / Task 1: matvec 版 (decode 专用, M ≤ 8)
//
// 当前实现是最小可行版 (POC):
//   - 每束 SIMD group (32 个 lane 锁步) 协作算 1 个输出元素;
//   - 每个 threadgroup 只装 1 束 SIMD group (32 线程);
//   - 每个 lane 每轮循环读 1 个打包字 (uint32, 8 个 4bit 码), 步长 32 字;
//   - 循环结束用一次 simd_sum 把 32 份部分和归约成完整点积, lane 0 写回。
// 讲义参考版是「每束 SIMD 同时算 4 个输出、每组 2 束 (64 线程算 8 输出)、
// 每 lane 每轮读 2 个相邻字」; 函数名里的 x4 是 starter 接口名, 与当前
// 每束 1 输出的 POC 结构尚不对应。
//
// 为什么 decode (M ≤ 8) 在 v4 之外仍然需要 matvec
// ----------------------------------------------
// 早期注释曾误把 vanilla v1 的 3 GB/s 归因为「在途 8KB < 22KB」。
// 后续实测 (docs/day3-kernel-deep-dive.md 与 day3-v3-v4-matvec-gpudebug-study.md)
// 已纠正: v1-v3 的慢分别来自重复取数、整数转浮点和 x/y 坐标绑反引起的
// 16 倍空 lane 发射; 修完后的 vanilla v4 在大 K (4096/16384) 上能跑到
// 70.8-77.4 GB/s, 只落后 matvec 4%-14%。
//
// vanilla v4 在 decode 的中小 K 区间 (K ≤ 1024, 如 Qwen3-0.6B 主力层)
// 仍有两道结构性上限:
//   1. 单线程串行关键路径: 1 条线程独自跑完 N 步点积, N=2560 时耗时地板
//      约 22-34 us; 把 N 拆给 32 个 lane 并行后压到 4.2 us。
//   2. 并行束数不足: K=256 时 v4 只有 256/32 = 8 束活跃 SIMD, 铺不满 M4 的
//      10 个 GPU 核 (22.2 us / 15.7 GB/s); K=1024 时也只有 32 束。
//      matvec 把归约维 N 分给 32 lane, 同规模下活跃束数抬高 32 倍,
//      K=256 降至 4.2 us (83.6 GB/s), K=1024 降至 11.4 us (122.7 GB/s)。
//
// 同一次 load 的 32 路地址与 64B 有效传输粒度
// ------------------------------------------
// 1 个打包字 = 1 个 uint32 (32 bit = 4 字节, 装 8 个 4bit 权重码)。
// 本机最小有效传输粒度实测为 64 字节 = 16 个字 (probes/week2/day3/2_mtl_cache_line_stride.mm):
//   stride    4B    8B    16B   32B   64B   128B
//   带宽   96.9  50.1  25.2  11.0   5.8   5.8   (GB/s)
// stride 从 4B 翻倍到 64B 时带宽逐次减半, 64B 与 128B 持平在 5.8 GB/s
// (32 lane 各占 1 个 64B 块, 搬运 2048B 换 128B 有用数据, 放大 16 倍)。
//
// 代入 N=1024 (Qwen3-0.6B hidden_size 举例, 代码对任意 128 倍数 N 通用):
//   - 每行权重 = 1024 ÷ 8 = 128 个 uint32 字 = 128 × 4B = 512 字节 = 8 个 64B 块;
//   - 32 个 lane 锁步均分 128 个字, 每轮循环各读 1 字 (4B), 共跑 128 ÷ 32 = 4 轮循环。
//
//   地址尺子 (8 个 64B 块, 块号 = 字节偏移 ÷ 64 = 字号 ÷ 16):
//     [块0: 字0..15]  [块1: 字16..31]  [块2: 字32..47]  [块3: 字48..63]
//     [块4: 字64..79] [块5: 字80..95]  [块6: 字96..111] [块7: 字112..127]
//
//   (1) 跳着读 (当前写法 `for (int word = lane; word < packed_cols; word += 32)`):
//       单看 lane 0 依次读字 0, 32, 64, 96 (按 +32 跳步), 若按 CPU 单线程视角会误以为
//       块 0 里剩下的 60B (字 1..15) 被浪费了; 但在 GPU SIMT 锁步下, 第 1 轮循环的
//       同一瞬间, lane 0..31 一起读完字 0..31:
//         lane 0..15  → 字 0..15  (字节  0.. 60, 间隔 4B) → [块0: 16/16 字当场用满]
//         lane 16..31 → 字 16..31 (字节 64..124, 间隔 4B) → [块1: 16/16 字当场用满]
//       第 1 轮只碰 2 个 64B 块 (搬 128B = 用 128B, 零浪费), 用完即可离开 L1;
//       第 2/3/4 轮循环依次整齐用满 块2-3 / 块4-5 / 块6-7。
//
//   (2) 连着读 (若改为每 lane 连续拿自己那 4 字: `word = lane * 4 + i`, i = 0..3):
//       单看 lane 0 是连续读字 0,1,2,3, 但看第 1 轮循环 (i = 0) 同一瞬间 32 个 lane 的地址:
//         lane  0.. 3 → 字  0,  4,  8, 12 (字节   0, 16, 32, 48) → [块0: 只用 4/16 字]
//         lane  4.. 7 → 字 16, 20, 24, 28 (字节  64, 80, 96,112) → [块1: 只用 4/16 字]
//         lane  8..11 → 字 32, 36, 40, 44 (字节 128,144,160,176) → [块2: 只用 4/16 字]
//         ...
//         lane 28..31 → 字112,116,120,124 (字节 448,464,480,496) → [块7: 只用 4/16 字]
//       相邻 lane 间隔 16B, 第 1 轮同时戳进全部 8 个 64B 块 (搬 512B 换 128B, 放大 4 倍);
//       剩下 3/4 必须压在 L1 等第 2/3/4 轮 (i = 1, 2, 3) 命中。L1 留得住时总 DRAM 流量不变;
//       只有极端 L1 冲刷下 (3_mtl_l1_residency.mm) 才会慢约 10%。
//
//   (3) 对比 vanilla v4 (每线程算 1 输出, 第 1 轮 32 lane 读 32 行不同权重的字 0):
//       lane 0 → 行0字0 (字节 0), lane 1 → 行1字0 (字节 512), ..., lane 31 → 行31字0 (字节 15872)
//       间隔 512B ≥ 64B, 单次 load 触及 32 个互不重叠的 64B 块 (放大 16 倍),
//       全靠同 lane 后续 15 轮命中缓存吸收放大。
//
// 派发对照
// --------
//   vanilla v4 (默认对照组)           matvec (当前 POC: 每组 1 束, 每束 1 输出)
//   ──────────────────────           ────────────────────────────────────────
//   每线程算 1 输出 (k=tid.x, m=tid.y) 每组 32 lane 协作算 1 输出, 拆回 (row, column)
//   grid (ceil(K/x), ceil(M/y))      grid (M × K, 1, 1)
//   tgp  (64, 16) [M≤16]             tgp  (32, 1, 1)
//
// 循环体内的两个算术技巧 (每组只结算一次 scale/bias、uint16 掩码免右移) 见下方代码注释。
// ============================================================================

// knockout: 当前 POC 为每组 1 束 SIMD (32 线程)、每束 1 输出、每 lane 每轮 1 字;
// 中小 K (如 K=1024) 下派发 1024 个 32 线程小组会推高前端派发压力且无跨输出激活复用,
// 后续按讲义升级为每束 4 输出、每组 2 束 (64 线程 / 8 输出)、每 lane 每轮 2 字并实测对照。
// 名字里的 x4 是 starter 接口契约, cpp 按此字符串取 kernel, 不可改。
kernel void quantized_matvec_x4_fast_w4a16_g128(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a      [[buffer(2)]],
    device const uint32_t*  b       [[buffer(3)]],
    device bfloat16_t*      out     [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint output_tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr int bits = 4;
    constexpr int group_size = 128;
    constexpr int packs_per_item = 32 / bits;   // 8 个 4bit 码一个字
    // 当前 POC: 一个 threadgroup = 一束 SIMD group (32 线程) = 一个输出。
    // 工牌只有一个编号 output_tile, 拆回 (row, column) 两个坐标。
    const int row = output_tile / K;
    const int column = output_tile - row * K;
    // tile − row × K = 余数 = tile % K
    // 那为什么代码写减法和乘法、不直接写 %？因为 row 在上一行已经算出来了。除法在硬件上很贵，而商和余数是同一次除法能同时给出的两个结果。
    // 写成 tile - row*K 是显式复用已经算好的 row，省掉第二次除法/取模。编译器通常也会把相邻的 / 和 % 合并成一次运算，所以两种写法编译后大概率一样
    // 这里只是把复用写明了。
    if (row >= uint(M) || column >= uint(K)) return;

    // ---

    // 一个点积里的第 n 项，因为它们的打包率不同, 在不同数组里住在不同位置
    const int packed_cols = N / packs_per_item;   // 权重 b 每行的 uint32 字数, N=1024 时 128
    const int groups_per_row = N / group_size;    // scales/biases 每行的组数, 8
    const int a_base = row * N;                   // 激活 a 第 row 行的起点, a 没打包，所以它没有"每行的字数"这种变量，步长直接是 N。

    // 每 lane 养 1 个部分和, 对应本组认领的那个输出。
    float sum = 0.0f;

    // 按 32 lane 分摊循环: lane l 依次读字 l, l+32, l+64, l+96 (每轮每 lane 1 字 = 4B)。
    // 以 N=1024 为例: 1024/8 = 128 字, 共 128/32 = 4 轮; 第 1 轮 32 lane 锁步同读
    // 字 0..31 (字节 0..124, 间隔 4B), 恰好当场用满 2 个 64B 传输块 (共 128B, 零浪费)。
    for (int word = lane; word < packed_cols; word += 32) {
        // 一个量化组 = 128 个激活 = 128/8 = 16 个 uint32 字。所以：
        // group = word / 16        // group_size / packs_per_item = 128 / 8
        const int group = word / (group_size / packs_per_item);  // 16 字一组
        const int a_idx = a_base + word * packs_per_item;

        // Σ a·w = Σ a·(q·scale + bias)
        // = Σ a·q·scale + Σ a·bias
        // = scale · Σ(a·q)  +  bias · Σ a
        // scale 和 bias 对组内是常数，能提到求和号外。于是代码分别攒两笔：
        // activation_sum 累加 Σ a——纯激活之和, 在这里攒, 下面还要再攒一个 quantized_dot 累加 Σ(a·q)——激活乘量化码
        //
        // 份的激活侧: 8 个值装进寄存器, 攒 activation_sum。
        // 预除 2^(4*(value%4)): 字内 4bit 码按 4·v 位存放 (v = 字内槽位),
        // 用 0x000F/0x00F0/0x0F00/0xF000 掩码取码时带上了这些位移,
        // 激活先除掉同样的幂, 掩码取出的码免移位直接相乘。
        float scaled_activations[packs_per_item];
        float activation_sum = 0.0f;
        for (int value = 0; value < packs_per_item; ++value) {
            const float activation = static_cast<float>(a[a_idx + value]);
            activation_sum += activation;
            scaled_activations[value] =
                activation / static_cast<float>(1 << ((value & 3) * 4)); // 激活测需要预先除掉对应的倍数的原因见下
        // value & 3 让这个规律每 4 个槽循环一次，对两个 uint16 通用（所以注释说"低位在低半字，预除对两个半字通用"）。
        }

        // 第 0~15 字属于组 0，16~31 属于组 1。scales/biases 每行有 8 组（groups_per_row）
        // 第 column 行第 group 组：parameter_index = column * 8 + group        // 8 = groups_per_row
        // 本组只算 (row, column) 这一个输出, 无跨输出复用。
        // Σa·q 与 Σa 分保: scale/bias 在组内是常数, 先各攒总数,
        // 每份只做一次 scale·Σa·q + bias·Σa, 省掉逐元素的 scale/bias 乘加。
        const int parameter_index = column * groups_per_row + group;
        const float scale = static_cast<float>(scales[parameter_index]);
        const float bias = static_cast<float>(biases[parameter_index]);

        // N=1024、word=20、输出列 column=3：
        // - 权重：b[3*128 + 20]，这字装 n=160~167 的 8 个权重码
        // - 激活：a_idx = row*1024 + 20*8 = row*1024 + 160，取 a[a_idx .. +7] 即 n=160~167 的激活
        // - 参数：group = 20/16 = 1（n=160 落在第 128~255 这组），parameter_index = 3*8 + 1 = 25 → scales[25]

        // 一个字 = 两个 uint16, 字内槽位布局相同 (低位在低半字),
        // 所以 (value & 3) 的预除对两个半字通用。
        const device uint16_t* packed16 =
            reinterpret_cast<const device uint16_t*>(b + column * packed_cols + word);
        float quantized_dot = 0.0f;
        for (int halfword = 0; halfword < 2; ++halfword) {
            const uint weights = packed16[halfword];
            const int local = halfword * 4;
            quantized_dot +=
                scaled_activations[local + 0] * (weights & 0x000Fu)  // 0x000F → 第 0 个码，值 q
              + scaled_activations[local + 1] * (weights & 0x00F0u)  // 0x00F0 → 第 1 个码，取出是 q<<4  (即 q·16)
              + scaled_activations[local + 2] * (weights & 0x0F00u)  // 0x0F00 → 第 2 个码，取出是 q<<8  (即 q·256)
              + scaled_activations[local + 3] * (weights & 0xF000u); // 0xF000 → 第 3 个码，取出是 q<<12 (即 q·4096)
        } // 取出的码带着 << (4·槽位)，没右移回 q。激活侧就预先除掉同样的倍数：
        // scaled_activations[value] = a / 2^((value&3)*4)
        // value=0 → a
        // value=1 → a/16
        // value=2 → a/256
        // value=3 → a/4096
        // 相乘时两边的移位正好抵消。看 value=1：
        // 码取出是 q·16，激活是 a/16，乘积 (a/16)·(q·16) = a·q，
        // 移位一正一负互相消掉，省掉一次右移指令。
        sum += scale * quantized_dot + bias * activation_sum;
    }

    // 收尾: 一次 simd_sum 把 32 份部分和归成一个完整点积
    // (一条指令, 不过内存, 不要 barrier, 实测约 12ns), lane 0 写回。
    sum = simd_sum(sum);
    if (lane == 0) {
        out[row * K + column] = static_cast<bfloat16_t>(sum);
    }
}


