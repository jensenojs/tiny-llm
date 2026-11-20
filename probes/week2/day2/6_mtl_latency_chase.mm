// probes/week2/day2/6_mtl_latency_chase.mm
//
// 测量本机 GPU 的内存访问延迟。动机：分析 decode 慢时用了 Little's law
// （灌满带宽需要在途字节 ≥ 带宽 × 延迟），其中延迟取的是 GDDR 文献典型值
// ~400 ns，不是本机实测。这个程序把它变成实测。
//
// 原理（指针追踪，pointer chasing）：
//   构造一个数组 next[]，使得 next[i] 是下一个要访问的下标。线程执行
//       i = next[i]; i = next[i]; ...
//   每一次加载的地址都依赖上一次加载的结果，因此硬件无法预取、无法并行：
//   两次加载之间必须等足一次完整的内存往返。把总时间除以步数，就是单次
//   访问延迟。
//
// 为什么要随机排列而不是顺序扫：
//   顺序访问会被硬件预取器和 cache 行（一次取回 128 字节 = 32 个 uint）
//   摊薄，测到的是带宽而不是延迟。随机排列让每一步落在不可预测的 cache
//   行上，预取器帮不上忙，剩下的就是裸延迟。
//
// 为什么用三种容量：
//   延迟不是常数，是层次。数据能在 L1 装下时测到 L1 延迟，溢出到 L2 时
//   测到 L2，再溢出到 DRAM。三个容量 32 KB / 1 MB / 256 MB 分别对应
//   「L1 内 / L1 外 L2 内 / 全在 DRAM」三种处境（M4 的 L1/L2 容量见
//   0_mtl_limits 与系统规格；32 KB 是 maxThreadgroupMemoryLength 的量级，
//   这里只要求三个数量级台阶，不要求精确贴 cache 边界）。
//
// 单线程就够：
//   延迟是「等一次往返」的属性，一个线程追一条链即可测出。多线程反而会
//   让多个链的往返互相重叠，测到的是带宽行为。
//
// 计时用 command buffer 的 GPU 时间戳（GPUStartTime/GPUEndTime），单位秒，
// 测的是 GPU 侧执行区间，不含主机提交开销。chain 长度取 1M 步，让总时长
// 远大于计时粒度。
//
// 编译（仓库根目录）：
//   clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day2/6_mtl_latency_chase.mm -o /tmp/6_mtl_latency_chase
// 运行：
//   /tmp/6_mtl_latency_chase
//
// 本机实测输出（M4，2026-11-22，每档 3 次取中位数，连跑两次）：
//
//   32 KB  (L1 量级)     44.55 /  44.05 ns/步   (1048576 步)
//   1 MB   (L2 量级)    112.21 / 110.81 ns/步   (1048576 步)
//   256 MB (DRAM 档)    306.83 / 274.29 ns/步   (1048576 步)
//   float 乘加 (fma)      2.00 /   2.00 ns/步   (8388608 步)
//   uint 乘加 (imad)      3.28 /   3.28 ns/步   (8388608 步)
//
// 2026-11-18 的旧输出（44.10 / 105.98 / 280.04）出自旧版中位数写法：三元
// 表达式在部分排列下取到的是最大值而不是中位数，现已改为排序后取中间值。
// DRAM 档两次相差约 10%，读数取「280 到 310 ns」这个量级，不取某一位小数。
//
// 运算链（fma_chain / imad_chain）是同一把尺子的另一头：单线程连续做乘加，
// 每一步都用上一步的结果，不碰内存，测的是一次运算从发出到结果可用的
// 时间。它和取数链放在一起，给「一步该花多久」提供两端的量级：纯运算
// 几纳秒，去一趟 DRAM 几百纳秒。边界：只测了 1M 圈这一个长度，没有扫
// 长度确认总时长与步数成正比。
//
// 怎么读这三行：
//   三档逐级升高，方向符合存储层次的预期：数据越小越可能命中近端 cache，
//   越大越要走到 DRAM。44 ns 是「数据已在近处」的往返；280 ns 是「必须去
//   DRAM」的往返。两级之间约 2.4 倍与 2.6 倍的台阶，就是 cache 存在的
//   理由——也是「数据局部性值多少钱」的实测答案。
//   280 ns 这个数字进期望值表：凡是要从 DRAM 取数的 kernel，每次独立
//   访问的等待就是这个量级。Little's law 判据（灌满 80 GB/s 需要在途
//   80e9 × 280e-9 ≈ 22 KB）用的就是它，推导见
//   docs/week2-bottleneck-ladder.md「贴着下界走还有一个前提」。
//   若三档几乎相同，说明随机化或步数有问题（比如 chain 太密落在同一批
//   cache 行）；若 DRAM 档明显低于 100 ns，多半是大页或预取起了作用，
//   需要缩小步长重新排查。

#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <random>

// Metal 侧 kernel：沿 next 链走 iters 步，把终点写进 out。
// 写 out 不是目的——没有它编译器会把整条链当死代码删掉。
static NSString *kSrc = @R"(
#include <metal_stdlib>
using namespace metal;
kernel void chase(device const uint *next [[buffer(0)]],
                  device uint *out [[buffer(1)]],
                  constant uint &iters [[buffer(2)]],
                  uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  uint i = 0;
  for (uint k = 0; k < iters; k++) i = next[i];
  out[0] = i;
}

// 运算链：每一步都用上一步的结果，不碰内存。每圈 8 步，摊薄循环控制。
kernel void fma_chain(device const float *ab [[buffer(0)]],
                      device float *out [[buffer(1)]],
                      constant uint &iters [[buffer(2)]],
                      uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  float a = ab[0], b = ab[1], acc = ab[2];
  for (uint k = 0; k < iters; k++) {
    acc = fma(acc, a, b); acc = fma(acc, a, b); acc = fma(acc, a, b); acc = fma(acc, a, b);
    acc = fma(acc, a, b); acc = fma(acc, a, b); acc = fma(acc, a, b); acc = fma(acc, a, b);
  }
  out[0] = acc;
}

kernel void imad_chain(device const uint *ab [[buffer(0)]],
                       device uint *out [[buffer(1)]],
                       constant uint &iters [[buffer(2)]],
                       uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  uint a = ab[0], b = ab[1], v = ab[2];
  for (uint k = 0; k < iters; k++) {
    v = v * a + b; v = v * a + b; v = v * a + b; v = v * a + b;
    v = v * a + b; v = v * a + b; v = v * a + b; v = v * a + b;
  }
  out[0] = v;
}
)";

// 生成一个覆盖 [0,n) 的随机单环：从任意点出发沿 next 恰好走 n 步回到起点。
// 单环保证追踪链能均匀踩遍整个数组，不会提前陷进小圈。
static std::vector<uint32_t> make_cycle(uint32_t n, std::mt19937 &rng) {
  std::vector<uint32_t> perm(n);
  for (uint32_t i = 0; i < n; i++) perm[i] = i;
  for (uint32_t i = n - 1; i > 0; i--) {   // Fisher–Yates
    std::uniform_int_distribution<uint32_t> d(0, i);
    std::swap(perm[i], perm[d(rng)]);
  }
  std::vector<uint32_t> next(n);
  for (uint32_t i = 0; i < n; i++) next[perm[i]] = perm[(i + 1) % n];
  return next;
}

// 同一个 dispatch 跑 3 次取中位数：第一次含管线与 cache 预热。
// 只发 1 个线程，计时用 command buffer 的 GPU 时间戳。
static double median_ns_per_step(id<MTLCommandQueue> q,
                                 id<MTLComputePipelineState> ps, uint32_t steps,
                                 void (^bind)(id<MTLComputeCommandEncoder>)) {
  double ts[3];
  for (int r = 0; r < 3; r++) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    bind(enc);
    [enc dispatchThreads:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    ts[r] = cb.GPUEndTime - cb.GPUStartTime;  // 秒
  }
  std::sort(ts, ts + 3);
  return ts[1] * 1e9 / steps;
}

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no Metal device\n"); return 1; }

    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
    if (!lib) { printf("lib: %s\n", [[err description] UTF8String]); return 1; }
    auto pipeline = [&](NSString *name) -> id<MTLComputePipelineState> {
      id<MTLComputePipelineState> p = [dev
          newComputePipelineStateWithFunction:[lib newFunctionWithName:name]
                                        error:&err];
      if (!p) { printf("ps: %s\n", [[err description] UTF8String]); exit(1); }
      return p;
    };
    id<MTLComputePipelineState> ps = pipeline(@"chase");

    id<MTLCommandQueue> q = [dev newCommandQueue];

    const uint32_t iters = 1u << 20;  // 1M 步
    struct Case { const char *name; uint32_t n; };  // n = 数组元素数
    // 32 KB = 8K 个 uint；1 MB = 256K；256 MB = 64M。
    Case cases[] = {{"32 KB  (L1 量级)", 8u << 10},
                    {"1 MB   (L2 量级)", 256u << 10},
                    {"256 MB (DRAM 档)", 64u << 20}};

    std::mt19937 rng(0);
    id<MTLBuffer> outBuf =
        [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> itersBuf =
        [dev newBufferWithBytes:&iters length:4
                        options:MTLResourceStorageModeShared];

    for (auto &c : cases) {
      std::vector<uint32_t> next = make_cycle(c.n, rng);
      id<MTLBuffer> buf =
          [dev newBufferWithBytes:next.data()
                           length:(size_t)c.n * 4
                          options:MTLResourceStorageModeShared];

      double ns = median_ns_per_step(q, ps, iters, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:buf offset:0 atIndex:0];
        [enc setBuffer:outBuf offset:0 atIndex:1];
        [enc setBuffer:itersBuf offset:0 atIndex:2];
      });
      printf("%-18s  %8.2f ns/步   (总时长 %.1f ms, %u 步)\n", c.name, ns,
             ns * iters * 1e-6, iters);
    }

    // 运算链：kernel 每圈 8 步，总步数 = iters × 8。
    const float fab[3] = {0.999f, 0.001f, 1.0f};
    const uint32_t iab[3] = {1664525u, 1013904223u, 1u};
    struct AluCase { const char *name; NSString *fn; const void *ab; };
    AluCase alus[] = {{"float 乘加 (fma)", @"fma_chain", fab},
                      {"uint 乘加 (imad)", @"imad_chain", iab}};
    const uint32_t steps = iters * 8;
    for (auto &a : alus) {
      id<MTLComputePipelineState> p = pipeline(a.fn);
      id<MTLBuffer> abBuf = [dev newBufferWithBytes:a.ab length:12
                                            options:MTLResourceStorageModeShared];
      double ns = median_ns_per_step(q, p, steps, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:abBuf offset:0 atIndex:0];
        [enc setBuffer:outBuf offset:0 atIndex:1];
        [enc setBuffer:itersBuf offset:0 atIndex:2];
      });
      printf("%-18s  %8.2f ns/步   (总时长 %.1f ms, %u 步)\n", a.name, ns,
             ns * steps * 1e-6, steps);
    }
  }
  return 0;
}
