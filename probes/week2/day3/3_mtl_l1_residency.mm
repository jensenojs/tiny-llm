// probes/week2/day3/3_mtl_l1_residency.mm
//
// 测「连着拿时一条行在 4 拍之间留得住 / 留不住」的代价，跳着拿作对照。
//
// 机制：
//   一个输出读 128 个字 = 512B = 4 条 128B 行，分 4 拍。
//   跳: 第 b 拍读第 b 行全部 32 字，一条行当拍用满。每拍一条新行。
//   连: 第 b 拍读每条行的第 b 个四分之一（lane l 读字 4l+b），4 拍
//       把同样 4 行各读全。第 0 拍搬 4 行、每行只用 32B，后 3 拍
//       的 96B 要在 L1 里留住。
//   DRAM 搬运总量: 跳恒为 4 行 (每拍 1 新行); 连在 L1 留得住时也是
//       4 行 (第 0 拍搬、后 3 拍命中), 留不住时每拍重搬 4 行 = 16 行。
//
// 旋钮 = 每拍之间夹的冲刷读行数 F (另一块 256MB buffer)。F=0 时 L1
// 留得住; F 盖过 L1 容量时留不住。跳法每行当拍用完, 冲刷它不受影响。
//
// 带宽分子固定为 target 有用字节 (每拍 512B), 冲刷字节算在时间开销里
// (两种 mode 相同)。这样连法在 F 大时若发生重搬, 带宽会额外掉下去。
// 另打印 time_us 与 连/跳时间比, 比值直接暴露 target 重搬的代价。
//
// 第一版 (旋钮=并发组数, 8→8192, 已弃): 跳连几乎重合, 8192 组时
// 83.13 vs 70.69 GB/s, 512 组时 84.31 vs 83.21。原因: 一个输出只有
// 512B / 4 行, L1 轻松装下, 并发再高也挤不走, 所以差别测不出来。
// 这个结果本身有效: 在本 kernel 规模下跳连带宽无差别。本版改用显式
// 冲刷, 制造第一版达不到的 L1 压力, 看极端情况下连法退化多少。
//
// 本机实测输出 (M4, 2026-11-20):
//
//   mode  flush_lines  time_us   cont/jump
//   jump  0               42.0    1.000
//   jump  64            2409.0    1.000
//   jump  256           8027.1    1.000
//   jump  1024         19091.5    1.000
//   jump  4096         62058.9    1.000
//   cont  0               33.2    0.790
//   cont  64            1919.1    0.797
//   cont  256           5594.9    0.697
//   cont  1024         15464.1    0.810
//   cont  4096         60657.4    0.977
//
// 怎么读: cont/jump 是同冲刷量下连法与跳法的耗时比。所有点都 ≤ 1,
// 连法从未比跳法慢, F=0 时还快 21% (0.79), 冲刷加大后收敛到接近持平
// (F=4096 时 0.977)。结论: 连法在本 kernel 规模下没有因 L1 留不住而
// 退化, 原先"连法半满行被挤走、后 3 拍重搬、带宽掉下来"的推测未获
// 数据支持, 已标为未验证。
//
// BW 一列 (源码仍打印) 不可用于判断: F=0 时算出 199/253 GB/s, 超过
// 设备峰值约 97 GB/s, 因为 target 只碰 2MB 不同地址、全落 L2。判断
// 用 time_us 与 cont/jump 比值, 这两列可信。
//
// 增强实验二: 联动工作集 (tmask 限 target 范围, 对应 latency chase 的
// L1/L2/DRAM 三档) × 冲刷 (0/512), 跑三次看稳定性。只列 cont/jump:
//
//   ws    flush  run1    run2    run3
//   32KB  0      0.925   0.987   0.929   ← 连法稳定略快
//   32KB  512    0.689   0.795   0.913   ← 连法稳定快
//   1MB   0      0.832   0.822   0.924   ← 连法稳定略快
//   1MB   512    0.983   1.137   0.970   ← 抖动, 方向不定
//   8MB   0      0.845   4.539   0.927   ← 剧烈抖动, 不可复现
//   8MB   512    1.123   1.125   1.096   ← 稳定, 连法慢约 10%
//
// 怎么读:
//   工作集 ≤1MB 且无冲刷时, 连法稳定略快, 4 行全在 L1/L2, 复用成立。
//   8MB + 冲刷时连法稳定慢 ~10%, 方向符合"工作集超 L2 + 冲刷把半满行
//   挤走, 后 3 拍重搬"的推测; 但 10% 远小于朴素模型的 4 倍 (每拍重搬
//   4 行), 说明大部分复用仍被某层缓存兜住, 模型过粗。
//   8MB 无冲刷时 4.539 的尖峰无法复现 (另外两次 0.845/0.927), 属测量
//   平台噪声, 不作为证据。1MB+冲刷同样抖动。
//   总体: 连法退化只在"工作集超 L2 + 显式冲刷"的极端组合下稳定出现,
//   幅度温和 (~10%); 本 kernel 的实际规模 (每输出 512B) 下连法不退化。
//
// 编译:
//   clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/3_mtl_l1_residency.mm -o /tmp/3_mtl_l1_residency
// 运行: /tmp/3_mtl_l1_residency

#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <vector>

static NSString *kSrc = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void residency_bw(device const uint *target [[buffer(0)]],
                         device const uint *flush [[buffer(1)]],
                         device uint *out [[buffer(2)]],
                         constant uint &mode [[buffer(3)]],
                         constant uint &iters [[buffer(4)]],
                         constant uint &tmask [[buffer(5)]],
                         constant uint &fmask [[buffer(6)]],
                         constant uint &flush_lines [[buffer(7)]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint gid [[threadgroup_position_in_grid]])
{
    uint acc = 0u;
    uint m = mode;
    uint F = flush_lines;
    for (uint i = 0; i < iters; ++i) {
        uint block = gid * iters + i;
        for (uint b = 0; b < 4u; ++b) {
            uint word = (m == 0u)
                ? (block * 128u + b * 32u + lane)   // 跳: 整行
                : (block * 128u + lane * 4u + b);   // 连: 4 行各取 1/4
            acc += target[word & tmask];
            for (uint f = 0; f < F; ++f) {
                ulong fi = (ulong)(block * 4u + b) * F + f;
                uint fi_addr = (uint)((fi * 32u + lane) & fmask);
                acc += flush[fi_addr];
            }
        }
    }
    if (lane == 0u) out[gid] = acc;
}
)";

int main() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        fprintf(stderr, "No Metal device\n");
        return 1;
    }

    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:kSrc options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "Compile error: %s\n", err.localizedDescription.UTF8String);
        return 1;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:@"residency_bw"];
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "Pipeline error: %s\n", err.localizedDescription.UTF8String);
        return 1;
    }

    const uint32_t buf_words = 64u * 1024u * 1024u;  // 2^26 words = 256MB
    const size_t buf_bytes = (size_t)buf_words * sizeof(uint32_t);
    id<MTLBuffer> target = [device newBufferWithLength:buf_bytes
                                               options:MTLResourceStorageModeShared];
    id<MTLBuffer> flushb = [device newBufferWithLength:buf_bytes
                                               options:MTLResourceStorageModeShared];
    uint32_t *t = (uint32_t *)target.contents;
    uint32_t *fl = (uint32_t *)flushb.contents;
    for (uint32_t i = 0; i < buf_words; ++i) {
        t[i] = (i + 1u) % buf_words;
        fl[i] = (i + 7u) % buf_words;
    }

    id<MTLBuffer> out_buf = [device newBufferWithLength:sizeof(uint32_t) * 8192
                                                 options:MTLResourceStorageModeShared];

    const uint32_t groups = 2048u;
    const uint32_t iters = 8u;
    const uint32_t fmask = buf_words - 1u;
    // 工作集旋钮: tmask 限制 target 触及范围, 对应 latency chase 的
    // L1 (32KB) / L2 (1MB) / DRAM (8MB 超 L2) 三档。
    struct WsCfg { uint32_t tmask; const char *name; };
    WsCfg wss[] = {
        {8191u, "32KB"},      // 2^13 words
        {262143u, "1MB"},     // 2^18 words
        {2097151u, "8MB"},    // 2^21 words, 覆盖全部 block
    };
    std::vector<uint32_t> flushes = {0, 512};
    double tjump[3][2] = {{0}};

    printf("ws    flush  mode  time_us   cont/jump\n");
    for (size_t wi = 0; wi < 3; ++wi) {
        for (size_t fi = 0; fi < flushes.size(); ++fi) {
            uint32_t F = flushes[fi];
            for (uint32_t mode = 0; mode <= 1; ++mode) {
                id<MTLCommandQueue> queue = [device newCommandQueue];
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:target offset:0 atIndex:0];
                [enc setBuffer:flushb offset:0 atIndex:1];
                [enc setBuffer:out_buf offset:0 atIndex:2];
                [enc setBytes:&mode length:sizeof(mode) atIndex:3];
                [enc setBytes:&iters length:sizeof(iters) atIndex:4];
                [enc setBytes:&wss[wi].tmask length:sizeof(uint32_t) atIndex:5];
                [enc setBytes:&fmask length:sizeof(fmask) atIndex:6];
                [enc setBytes:&F length:sizeof(F) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];

                [cb commit];
                [cb waitUntilCompleted];

                double secs = cb.GPUEndTime - cb.GPUStartTime;
                if (mode == 0u) tjump[wi][fi] = secs;
                double ratio = secs / tjump[wi][fi];
                printf("%-5s %-6u %-5s %-8.1f %.3f\n",
                       wss[wi].name, F, mode == 0u ? "jump" : "cont",
                       secs * 1e6, mode == 0u ? 1.0 : ratio);
            }
        }
    }
    return 0;
}
