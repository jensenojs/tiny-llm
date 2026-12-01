// Prefill (M=128) 单变量因果验证: 拆出 v3 比 v4 慢 2.24x 的真实根因。
//
// 固定 down_proj 形状: M=128, K=1024, N=3072, 全部使用相同 (32, 32) 线程组与 32/32 满活 SIMD。
// 并排测四个单变量对照 (运行时即时编译同一份 Metal 源码, 不污染生产 metallib):
//   1. v3_base        : m=tid.x, k=tid.y -> a[m*N + n] (32-way strided, 每步1次), b 广播 (每8步1次)
//   2. v3_a_coalesced : 同 v3, 仅把 a 改为转置连续布局 a_t[n*M + m] (相邻 lane 差 2B, 合并访存)
//   3. v3_a_broadcast : 同 v3, 仅把 a 改为广播 a[n] (32 lane 读同一地址, 仅测试访存代价)
//   4. v4_base        : k=tid.x, m=tid.y -> a[m*N + n] (广播, 每步1次), b[k*wpr + word] (32-way strided, 每8步1次)
//
// 判别标准:
//   - 若 v3_a_coalesced / v3_a_broadcast 从 ~2450 us 掉到 ~1090 us 附近: 证实主因是 v3 最内层每步
//     32-way 跨步取 a[m*N + n] (相邻 lane 跨 2*N = 6144 B);
//   - 若仍停在 ~2450 us: 排除 a 访存模式, 转查其他因素。

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static const char *kMetalSrc = R"(
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;

kernel void v3_base(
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
    uint m = tid.x, k = tid.y;
    if (m >= uint(M) || k >= uint(K)) return;
    const int wpr = N / 8, gpr = N / 128;
    const device uint32_t*   b_row = b + k * wpr;
    const device bfloat16_t* s_row = scales + k * gpr;
    const device bfloat16_t* z_row = biases + k * gpr;
    const device bfloat16_t* a_row = a + m * N;
    float acc = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        const float sc = float(s_row[g]), bi = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;
                acc += float(a_row[word * 8 + s]) * (q * sc + bi);
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}

kernel void v3_a_coalesced(
    device const bfloat16_t* scales [[buffer(0)]],
    device const bfloat16_t* biases [[buffer(1)]],
    device const bfloat16_t* a_t    [[buffer(2)]],
    device const uint32_t*  b       [[buffer(3)]],
    device bfloat16_t*      out     [[buffer(4)]],
    constant int& M [[buffer(5)]],
    constant int& N [[buffer(6)]],
    constant int& K [[buffer(7)]],
    uint2 tid [[thread_position_in_grid]])
{
    uint m = tid.x, k = tid.y;
    if (m >= uint(M) || k >= uint(K)) return;
    const int wpr = N / 8, gpr = N / 128;
    const device uint32_t*   b_row = b + k * wpr;
    const device bfloat16_t* s_row = scales + k * gpr;
    const device bfloat16_t* z_row = biases + k * gpr;
    float acc = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        const float sc = float(s_row[g]), bi = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;
                acc += float(a_t[(word * 8 + s) * M + m]) * (q * sc + bi);
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}

kernel void v3_a_broadcast(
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
    uint m = tid.x, k = tid.y;
    if (m >= uint(M) || k >= uint(K)) return;
    const int wpr = N / 8, gpr = N / 128;
    const device uint32_t*   b_row = b + k * wpr;
    const device bfloat16_t* s_row = scales + k * gpr;
    const device bfloat16_t* z_row = biases + k * gpr;
    float acc = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        const float sc = float(s_row[g]), bi = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;
                acc += float(a[word * 8 + s]) * (q * sc + bi);
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}

kernel void v4_base(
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
    uint k = tid.x, m = tid.y;
    if (m >= uint(M) || k >= uint(K)) return;
    const int wpr = N / 8, gpr = N / 128;
    const device uint32_t*   b_row = b + k * wpr;
    const device bfloat16_t* s_row = scales + k * gpr;
    const device bfloat16_t* z_row = biases + k * gpr;
    const device bfloat16_t* a_row = a + m * N;
    float acc = 0.0f;
    for (int g = 0; g < gpr; ++g) {
        const float sc = float(s_row[g]), bi = float(z_row[g]);
        for (int wi = 0; wi < 16; ++wi) {
            const int word = g * 16 + wi;
            const uint32_t packed = b_row[word];
            for (int s = 0; s < 8; ++s) {
                const uint32_t code = (packed >> (4 * s)) & 0xFu;
                const float q = as_type<float>(0x4B000000u | code) - 8388608.0f;
                acc += float(a_row[word * 8 + s]) * (q * sc + bi);
            }
        }
    }
    out[m * K + k] = bfloat16_t(acc);
}
)";

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (v[(n - 1) / 2] + v[n / 2]) / 2;
}

int main() {
  @autoreleasepool {
    NSError *err = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kMetalSrc) options:opts error:&err];
    if (!lib) { fprintf(stderr, "%s\n", err.description.UTF8String); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const int M = 128, K = 1024, N = 3072;
    const int wpr = N / 8, gpr = N / 128;
    id<MTLBuffer> sc = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bi = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> a  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b  = [dev newBufferWithLength:size_t(K) * wpr * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> o  = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
    memset(sc.contents, 0x3C, sc.length);
    memset(bi.contents, 0, bi.length);
    memset(a.contents, 0x3F, a.length);
    memset(b.contents, 0x55, b.length);

    struct Item { const char *name; bool swapped; };
    Item items[] = {
      {"v3_base",        false},
      {"v3_a_coalesced", false},
      {"v3_a_broadcast", false},
      {"v4_base",        true},
    };
    printf("M=%d K=%d N=%d, 全部线程组 (32, 32), batch10 GPU 时间戳中位数 (20 样本):\n", M, K, N);
    for (auto &it : items) {
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:
          [lib newFunctionWithName:@(it.name)] error:&err];
      int gx = it.swapped ? (K / 32) : (M / 32);
      int gy = it.swapped ? (M / 32) : (K / 32);
      auto run = [&](int reps) -> double {
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (int r = 0; r < reps; r++) {
            [e setComputePipelineState:pso];
            [e setBuffer:sc offset:0 atIndex:0];
            [e setBuffer:bi offset:0 atIndex:1];
            [e setBuffer:a offset:0 atIndex:2];
            [e setBuffer:b offset:0 atIndex:3];
            [e setBuffer:o offset:0 atIndex:4];
            [e setBytes:&M length:4 atIndex:5];
            [e setBytes:&N length:4 atIndex:6];
            [e setBytes:&K length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(32, 32, 1)];
          }
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
        }
      };
      for (int i = 0; i < 4; i++) run(1);
      std::vector<double> ts;
      for (int i = 0; i < 20; i++) ts.push_back(run(10));
      printf("  %-16s : %8.1f us\n", it.name, median(ts));
    }
  }
  return 0;
}
