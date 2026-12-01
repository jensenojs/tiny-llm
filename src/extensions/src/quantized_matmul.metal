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
// kernel 本体在下文。这份代码是进行时, 下面各节混着地位不同的内容,
// 先分清再读:
//   已定 (讨论过): SIMD group = 32 lane 锁步; N=1024 → 128 字 → 每 lane
//     4 字 (算术); DRAM 按 128B 行计费 (探针实测); 收尾用 simd_sum。
//   当前取值 (跑通 POC 暂定, 尚未逐项确认): 份大小、领法、每 SIMD group
//     的输出数、每 threadgroup 的 SIMD group 数。这几项是待讨论的自由度,
//     改它们不影响数值, 只影响访存和同步的代价。
//
// "一拍" = 32 lane 同时执行一条 load: 32 个地址在同一瞬间递出, 内存
// 系统一次收到。每 lane 4 字分几拍读完就是份大小 —— 每拍 1 字用 4 拍,
// 每拍 2 字用 2 拍, 每拍 4 字用 1 拍, 数值相同。
//
// 为什么 vanilla 的组织方式要重做
// --------------------------------
// vanilla 的工牌只有 (m, k): 一条线程认领一个输出元素, 把 N=1024 次
// 累加在体内串行做完。点积的 n 维 (归约维) 整个藏在循环里, 不参与
// 线程分配, 干活线程总数 = M×K, M=1 时封顶 2048。每条约 1 条 4B 加载
// 在飞, 在途 ≈ 8KB, 灌不满带宽所需的 ≈ 22KB (Little's law,
// 80GB/s×280ns, 推导见 docs/week2-bottleneck-ladder.md)。
//
// matvec 把归约维也放上工牌: 一个输出的 1024 次累加切成 32 段,
// 分给一个 SIMD group 的 32 个 lane (lane 就是线程在组内的编号)。
//
// 为什么可以这样切: 两层「没有数据依赖」
// --------------------------------------
// 第一层, 点积内部: out[k] = Σ_n a[n]·w[k,n] 的 1024 个乘积互相
// 独立, 只有求和把它们耦合; 求和可交换可结合, 任意切分、任意顺序
// 都算出同一个数。把 N 维切给 32 个 lane 在正确性上成立, 剩余可
// 设计的是每种切法在硬件上的代价。
//
// 第二层, 输出之间: out[k..k+3] 这 4 个点积互相独立, 而且乘的是
// 同一个激活向量 a。一个 SIMD group 同时算这 4 个输出, lane 手上
// 的激活装进寄存器后被 4 行权重各用一遍, 一次加载服务 4 个点积,
// 激活流量省 4 倍 —— 「x4」名字的由来。
//
// 切法怎么选: 同一拍的地址形状
// ----------------------------
// 先定义三个词。一拍: 32 个 lane 锁步执行同一条 load 指令的那
// 一瞬间。一个字: 一个 uint32, 4 字节, 装 8 个 4bit 权重码。
// 一条 cache 行: 内存系统搬运数据的单位, 本机实测 128 字节
// (探针与判据见 probes/week2/day3/2_mtl_cache_line_stride.mm)。
//
// 一拍里每个 lane 取一个字, 32 个 lane 同时递出 32 个地址。
// 内存系统看这 32 个地址落在几条 cache 行里: 落在同一行的
// 合并成一次搬运。这一拍的代价 = 地址覆盖了几条行, 每行搬
// 128B, 不管这拍只要其中几个字节。
//
// 实测曲线 (32 lane 各读一个 uint32, stride 为步长):
//   stride    4B    8B    16B   32B   64B   128B
//   带宽   96.9  50.1  25.2  11.0   5.8   5.8   (GB/s)
// stride=4B 时 32 个地址跨 124B, 恰好一条行, 带宽贴设备峰值;
// stride 每翻倍, 覆盖的行数翻倍, 带宽减半; stride ≥ 128B 后
// 每个 lane 各占一条行, 落进 ~6 GB/s 的随机访问平台。
//
// 同一拍 32 个地址摆在 128B 尺子上 (当前 kernel 每拍 1 字)
// --------------------------------------------------------
// 尺子: 一个字 4 字节, 一条行 128 字节装 32 个字。
// 地址 = 字编号 × 4, 行编号 = 地址 ÷ 128。
// 一个输出要读 128 个字 (字 0..127), 正好住满 4 条行:
// 字 0..31 在行 0, 字 32..63 在行 1, 字 64..95 在行 2, 字 96..127 在行 3。
//
// 跳着拿 (当前 kernel `word = lane; word += 32`): 第 0 拍 lane l 拿字 l
//
//   字节  0    4    8                              124  128
//         |----|----|----  ...  ------------------|----|-------- ...
//   字    0    1    2                              31   32
//   lane  0    1    2                              31   (下一拍的 lane 0)
//         [========== 行 0: 字节 0~127 = 字 0~31 ==========]
//
//   32 个 lane 全落在行 0, 一次搬运, 128B 当拍用满。
//   第 1 拍拿字 l+32 (全在行 1), 第 2 拍字 l+64 (行 2),
//   第 3 拍字 l+96 (行 3)。每条行搬进来当拍用满, 用完即走。
//
// 连着拿: 第 0 拍 lane l 拿字 4l
//
//    lane 0 →字0/字节0      lane 8 →字32/字节128    lane16 →字64/字节256    lane24 →字96/字节384
//    lane 1 →字4/字节4      lane 9 →字36/字节132    lane17 →字68/字节260    lane25 →字100/字节400
//    lane 2 →字8/字节8       ...                     ...                     ...
//    lane 7 →字28/字节112    lane15→字60/字节240     lane23→字92/字节368     lane31→字124/字节496
//
//          [行0: 0~127]      [行1: 128~255]      [行2: 256~383]      [行3: 384~511]
//          8 个地址/行         8 个地址/行         8 个地址/行         8 个地址/行
//          只用 32B            32B                 32B                 32B
//
//   32 个 lane 散在 4 条行, 这一拍搬 4 次, 每条行只用 32B (128B 的 1/4)。
//   第 1/2/3 拍拿字 4l+1 / 4l+2 / 4l+3, 还在行 0/1/2/3, 从 L1 取, 不再搬运。
//
// 两种拿法把"相邻"放在两个方向上: 跳着拿让同一拍 32 个 lane 的地址相邻,
// 每个 lane 自己的 4 个字彼此相隔 128B; 连着拿让每个 lane 自己的 4 个字相邻,
// 同一拍 32 个 lane 彼此相隔 16B。两个方向不能同时相邻。一拍搬几条行由同一拍
// 的 32 个地址决定: 合并只发生在一条 load 指令内部, 32 个 lane 同时执行它,
// 硬件把 32 个地址一次合并; 单个 lane 的 4 个字分属 4 条 load 指令, 相隔 4 拍,
// 硬件不跨指令合并, 后几拍能否省掉搬运取决于 L1 是否还留着那几条行。
//
// 两种拿法的总搬运都是 4 次。要读的字固定是 0..127, 住在 4 条行里,
// 无论按什么顺序拿, 这 4 条行都得各搬一次。差别在一条行搬进来以后
// 要在 L1 里待多久: 跳着拿待 1 拍 (当拍用满), 连着拿待 4 拍 (分 4 拍用完)。
// 连着拿第 0 拍同时把 4 条行搬进 L1, 每条只用 1/4, 剩下 3/4 要留给后面
// 3 拍, 这 4 条行"用了一部分、还占着 L1 位置"地待 4 拍; 跳着拿每拍一条
// 行、当拍用满、用完即走, 只占 1 个行位。
//
// L1 留得住时两种拿法代价相同 (都搬 4 次), 本 kernel 每输出 512B,
// 4 行全在 L1/L2, 实测两者无差异 (探针 3, 见下)。L1 留不住的极端情形
// (工作集超 L2 + 512 行冲刷) 下连法稳定慢约 10%, 跳法持平; 幅度远小于
// "每拍重搬 4 行"的朴素预测, 说明复用大部分仍被缓存兜住。实测见
// probes/week2/day3/3_mtl_l1_residency.mm 注释头。
//
// (合并访存的完整推导见 docs/simd-lane-and-coalescing.md)
//
// 排队论收口 (框架见 docs/performance-attribution-layers.md): stride
// 实验把并发存量固定在充足区间 (26 万线程, 在途远超 22KB), 让利用率
// 成为唯一变量; 有效带宽 = 峰值 × (有用字节 ÷ 搬运字节)。vanilla 的
// 3 GB/s 是双因子叠加——线程不够 (存量不足) + 每线程独占行 (拍级
// 利用率 1/32, 行内重用由缓存兜底, 单独贡献未拆分测量); matvec 把
// 32 lane 收在同一个输出的 4 行内, 抬了存量也修了利用率。两者内部
// 具体怎么拿 (相邻或跳字) 在本规模下实测无差异, 不另算一份收益。
//
// vanilla 没有这个选择余地: 同一拍 warp 里 32 个 thread 各在不同的
// 输出行, 地址两两相隔 512B, 天生铺满 32 条行 —— 不同输出必须读
// 不同行。matvec 的 32 个 lane 围着同一个输出的那 4 行转, 才第一次
// 有了「选相邻」的自由。
//
// 工牌对照
// --------
//
//   vanilla                         matvec (B=1, C=1)
//   ───────                         ─────────────────
//   工牌  (m, k): 一个输出元素       工牌  tile: 一个输出, 拆回 (row, column)
//   n 维  藏在线程体内               n 维  由 lane 号分配
//
//   grid  (ceil(M/16), ceil(K/64))   grid  (M × K, 1, 1)   ← 一维
//   tgp   (16, 64)                   tgp   (32, 1, 1)
//   x=m, y=k; tid 即输出坐标         tile 只是平铺序号, 不对应矩阵的轴
//
// dispatch 从二维塌成一维, 因为工牌内容变了。vanilla 的工牌本身就是
// 矩阵坐标, 二维 grid 与 (M, K) 一一对应; matvec 一个 tile 就是一个
// 输出, 一维平铺就够, kernel 拿 tile 拆回 (row, column)。
//
// 一个 SIMD group 的一生 (当前 kernel: 每拍 1 字, 1 输出)
// ------------------------------------------------------------------
//   已定的算术: N=1024 → 128 字 → 每 lane 总共 4 字。份循环
//   `word = lane; word += 32`, 每拍全组取字 0..31 / 32..63 /
//   64..95 / 96..127, 共 4 拍。lane l 负责字 l, l+32, l+64, l+96。
//
//              第0拍        第1拍        第2拍        第3拍
//     lane  0: 字0           字32         字64         字96
//     lane  1: 字1           字33         字65         字97
//      ...
//     lane 31: 字31          字63         字95         字127
//
//   每拍 32 个地址是相邻的字 (间隔 4B), 落在一条 128B 行内。
//   每 lane 攒 1 个部分和 (B=1, 无跨输出复用)。
//
//   循环结束: 一次 simd_sum 把 32 份部分和归成完整点积
//   (一条指令, 不过内存, 不要 barrier, 实测 ≈12ns, 见
//   probes/week2/day3/1_mtl_sync_latency.mm 注释头);
//   lane 0 写回 out[row, column]。
//
//   自由度均已确认: 份大小取每拍 1 字 (POC 档, 可换); 每个输出一个
//   SIMD group (B=1)、一个 threadgroup (C=1); 跳字取在本规模与相邻取
//   实测无差异。x4 仅是 starter 接口名, 与当前结构不对应。
//
// 配额链 (B=1, C=1): 一个输出的全部分工压到一个 threadgroup
// -----------------------
//
//   32 lane (1 SIMD group) → 1 输出
//   1 threadgroup = 1 SIMD group = 32 线程 → 1 输出
//   grid = M × K 个 threadgroup, 一维平铺, tile 拆回 (row, column)
//
// M=1, K=2048 走一遍:
//
//   grid = 2048 组, 每组 32 线程, 干活线程 = 65536
//   = 输出数 × 32, 每条点积由 32 lane 分摊,
//   较 vanilla 的 2048 线程抬了 32 倍并发。
//
// 循环体里还有两个省 ALU 的算术重写 (bias 与 Σa 分保、0x00F0 掩码
// 免移位), 在下方 kernel 循环体内逐行注释。
// ============================================================================

// 份大小 = 每 lane 每拍 1 个字 (8 个值), 跑通 POC 暂取的档位, 尚未确认。
// 每拍 1 / 2 / 4 字在正确性上等价, 差别只在访存节奏, 可以之后做实验比较。
// knockout: 每拍 1 字是临时取值, 换档前先在这里记下动机与实测。
// 名字里的 x4 是 starter 接口契约, cpp 按此字符串取 kernel, 不可改;
// 当前 B=1, 一个 SIMD group 只算 1 个输出, 名字与实际结构已不对应。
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
    // C=1: 一个 threadgroup = 一个 SIMD group = 一个输出。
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

    // 份循环: lane l 领第 l, l+32, l+64, l+96 个字 (每拍 1 字)。
    // N=1024 时 128 字 / 每 lane 4 字 / 共 4 拍; 同一拍 32 lane 取字
    // 0..31, 地址 0,4,...,124, 间隔 4B, 落在一条 128B 行内。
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


