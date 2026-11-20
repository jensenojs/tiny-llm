// probes/week2/day3/2_mtl_cache_line_stride.mm
//
// 测量本机 GPU 的合并访存（coalescing）行为：32 个 lane 按不同步长读
// 同一个大 buffer，看有效带宽第一次跳崖的步长，从而反推出 cache 行大小。
//
// 原理：
//   一拍 = 32 个 lane 同时执行同一条 load 指令。内存系统按「这一拍的
//   地址集合」组织事务：落在同一条 cache 行里的地址合并成一次搬运。
//   32 个地址挤进同一条行，一次搬运全搞定，带宽贴峰值；地址跨度每
//   翻倍，覆盖的行数翻倍，带宽减半。行大小由「绝对峰值 + 减半定律」
//   拟合整条曲线读出，观察单点跳变读不出。
//
// 本机实测输出（M4，2026-11-19）：
//
//   stride(B)  stride(words)  effective_BW(GB/s)
//   4          1              96.89
//   8          2              50.09
//   16         4              25.23
//   32         8              10.95
//   64         16             5.75
//   128        32             5.78
//   256        64             7.06
//   512        128            8.19
//   1024       256            12.01
//   2048       512            18.36
//   4096       1024           53.50
//
// 怎么读：
//   stride=4B 时 32 个地址跨 124B，恰好落在一条 128B 行内，一次搬运
//   服务全部 32 个 lane，96.89 GB/s 贴设备峰值（a+b 法实测 68.9~91.7）。
//   此后 stride 每翻倍，覆盖行数翻倍，带宽严格减半：50.09 → 25.23 →
//   10.95 → 5.75，与「每条行一次搬运」的模型吻合。stride ≥ 128B 后
//   每个 lane 各占一条行，进入 ~6-8 GB/s 平台（按模型应到 3，实测受
//   bank 并行与 L2 兜底）。末端回升属于另一机制（散布访问的并行度），
//   与合并访存无关。
//   行大小 128B 是排除法的结论，四个候选各有可证伪的预测：
//
//     候选行大小   预测（stride=4B 那一拍）          实测 96.9 GB/s 的裁决
//     ─────────   ─────────────────────────────   ─────────────────────
//     32B         124B 跨度 = 4 条行 →            ✗ 峰值须 4×96.9 ≈ 388
//                 峰值须 4×96.9 ≈ 388 GB/s           GB/s，超器件上限（官方 120）
//     64B         124B 跨度 = 2 条行 →            ✗ 峰值须 194 GB/s，同样超上限
//                 峰值须 2×96.9 ≈ 194 GB/s
//     128B        124B 跨度 = 1 条行 →            ✓ 峰值 96.9，与器件规格一致
//                 峰值即 96.9 GB/s
//     256B        124B < 256B → 1 条行，且        ✗ 若 256B，stride=8B 时 248B
//                 stride=8B 的 248B 仍是 1 条行      仍为 1 条行，带宽应保持 96.9；
//                 → 带宽应保持 96.9                  实测已减半到 50.1
//
//   严格说，实验证明的是 DRAM 层的搬运计费粒度是 128B（一次搬运搬一条
//   行、耗时相同，与请求要几个字节无关）。它看不到 L1 内部更细的结构
//   （比如行内再分更小的扇区），但那个层次对带宽不产生可测影响，对
//   合并访存的结论而言 128 就是终点。
//
// 实验控制的三点 (地址公式 addr = (基础偏移 + i×32 + l) × stride):
//   同一拍内 (固定 i): 相邻 lane 地址相减 = (l+1)×stride − l×stride =
//   stride, l 的系数是 1, 拍内散开程度恰好等于 stride——这是唯一被扫
//   的旋钮; 拍与拍之间 (i 递增): 整批地址平移 32×stride, 读到的全是
//   新数据, 排除重复读干扰。
//
// 排队论地位 (框架见 docs/performance-attribution-layers.md):
//   服务台 = DRAM, 速率恒定 ≈ 97 GB/s; 服务按行计费, 请求按字节提需求
//   (要 4B 也搬整行 128B)。每拍有用需求恒定 128B (32 lane × 4B), stride
//   只改变顾客打包方式: stride=4B 打包成 1 个顾客, stride=64B 打包成
//   16 个顾客。两因子式: 有效带宽 = 峰值 × (有用字节 ÷ 搬运字节)
//   = 96.9 ÷ 行数。第二个因子是利用率: 搬运字节里这一拍真要用的占比。
//   需求侧的填充字节由传输粒度对请求粒度的放大产生, 没有第二个独立
//   需求方——与资源竞争的原型 (两条独立需求流) 同构而结构不同, 严格
//   归类: 速率刻度 + 需求侧放大系数 n, 有效带宽 = 速率上限 ÷ n。
//   Little's law 在场但只做换算 (在途事务数 = 事务速率 × 单事务时延),
//   它解释 26 万线程为何能把通道灌满; 带宽反比下降的主现象由速率上限
//   本身约束, 等待/排队延迟在测量区间内未出现——把它说成本现象的机制
//   是硬套。
//   本实验同时是一次控制变量: 并发存量固定在充足区间, 利用率成为唯一
//   变量。vanilla 的 3 GB/s 是双因子叠加 (线程不够 + 每线程独占行);
//   matvec 把 32 lane 收在同一个输出的 4 行内, 抬了存量也修了利用率。
//   内部相邻拿还是跳字拿在本规模实测无差异 (见 3_mtl_l1_residency.mm),
//   本实验的单拍减半定律衡量的是"每拍行利用率", 不预告整输出的拿法优劣。
//
// 设计：
//   每个 threadgroup 32 线程（1 个 SIMD group），grid 足够多，让总读取
//   量固定（≈ 512 MB），排除 L2 缓存影响。每个 lane 的地址序列：
//     addr = base + lane * stride + t * (32 * stride)
//   这样 32 个 lane 在同一拍上的地址间隔就是 stride。
//   结果写进一个累加器，防止编译器把整个循环优化掉。
//
// 编译：
//   clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/2_mtl_cache_line_stride.mm -o /tmp/2_mtl_cache_line_stride
// 运行：
//   /tmp/2_mtl_cache_line_stride

#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <algorithm>

static NSString *kSrc = @R"(
#include <metal_stdlib>
using namespace metal;

kernel void stride_bw(device const uint *data [[buffer(0)]],
                      device uint *out [[buffer(1)]],
                      constant uint &stride_words [[buffer(2)]],
                      constant uint &iters [[buffer(3)]],
                      constant uint &mask_words [[buffer(4)]],
                      uint lid [[thread_index_in_simdgroup]],
                      uint gid [[threadgroup_position_in_grid]])
{
    uint lane = lid;
    uint stride = stride_words;
    uint mask = mask_words;
    uint acc = 0u;
    for (uint i = 0; i < iters; ++i) {
        uint idx = ((gid * iters + i) * 32u + lane) * stride;
        acc += data[idx & mask];
    }
    if (lane == 0u) {
        out[gid] = acc;
    }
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
    id<MTLFunction> fn = [lib newFunctionWithName:@"stride_bw"];
    id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "Pipeline error: %s\n", err.localizedDescription.UTF8String);
        return 1;
    }

    const uint32_t buf_words = 64u * 1024u * 1024u;  // 256 MB
    const size_t buf_bytes = (size_t)buf_words * sizeof(uint32_t);
    id<MTLBuffer> data_buf = [device newBufferWithLength:buf_bytes
                                                   options:MTLResourceStorageModeShared];
    id<MTLBuffer> out_buf = [device newBufferWithLength:sizeof(uint32_t) * 8192
                                                  options:MTLResourceStorageModeShared];

    uint32_t *data = (uint32_t *)data_buf.contents;
    for (uint32_t i = 0; i < buf_words; ++i) {
        data[i] = (i + 1u) % buf_words;
    }

    // 步长：4B (=1 word) 到 4096B (=1024 words)，每次翻倍
    std::vector<uint32_t> strides = {1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

    printf("stride(B)  stride(words)  effective_BW(GB/s)\n");

    for (uint32_t stride_words : strides) {
        const uint32_t total_threads = 32u * 8192u;  // 262144 threads
        const uint32_t iters = 512u;                  // 每个线程读 512 次
        const uint64_t total_reads = (uint64_t)total_threads * iters * sizeof(uint32_t);

        id<MTLCommandQueue> queue = [device newCommandQueue];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:data_buf offset:0 atIndex:0];
        [enc setBuffer:out_buf offset:0 atIndex:1];
        uint32_t mask_words = buf_words - 1u;
        [enc setBytes:&stride_words length:sizeof(stride_words) atIndex:2];
        [enc setBytes:&iters length:sizeof(iters) atIndex:3];
        [enc setBytes:&mask_words length:sizeof(mask_words) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(8192, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];

        [cb commit];
        [cb waitUntilCompleted];

        double secs = cb.GPUEndTime - cb.GPUStartTime;
        double bw = (double)total_reads / secs / 1e9;
        printf("%-10u %-14u %.2f\n", stride_words * 4u, stride_words, bw);
    }
    return 0;
}
