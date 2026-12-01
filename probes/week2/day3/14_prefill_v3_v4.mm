// Prefill (M=128) 单变量排查: 对比 v3 与 v4 在 Qwen3-0.6B 全部投影形状上的 GPU 时间戳。
//
// M=128 时两版都满足 M > 16, 线程组尺寸完全相同: (32, 32) = 1024 线程, 32/32 满活 SIMD。
// 另单独列出 prefill_logits=last 末尾的 lm_head (M=1, K=151936, N=1024), 拆清有多少毫秒
// 来自 M=128 的 28 层投影, 有多少来自 M=1 的 lm_head。
//
// 编译与运行 (仓库根目录):
//   clang++ -O2 -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/14_prefill_v3_v4.mm -o "$TMPDIR/prefill_v3_v4"
//   "$TMPDIR/prefill_v3_v4" src/extensions/build/lib/tiny_llm_ext/tiny_llm_ext.metallib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static void require(bool ok, const char *msg) {
  if (!ok) { fprintf(stderr, "%s\n", msg); exit(1); }
}
static uint16_t to_bf16(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (v[(n - 1) / 2] + v[n / 2]) / 2;
}

struct ShapeCase {
  const char *name;
  int M, K, N;
  int count;  // 0.6B 28 层里的出现次数
};

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    require(argc == 2, "usage: prefill_v3_v4 METALLIB");
    NSError *error = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    require(lib != nil, error.description.UTF8String);
    id<MTLComputePipelineState> pso3 = [dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v3"] error:&error];
    id<MTLComputePipelineState> pso4 = [dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v4"] error:&error];
    require(pso3 != nil && pso4 != nil, "kernel not found");
    id<MTLCommandQueue> q = [dev newCommandQueue];

    auto measure = [&](id<MTLComputePipelineState> pso, bool swapped, int M, int K, int N,
                       id<MTLBuffer> sc, id<MTLBuffer> bi, id<MTLBuffer> a,
                       id<MTLBuffer> b, id<MTLBuffer> o) -> double {
      const int tgp = int(pso.maxTotalThreadsPerThreadgroup);
      int xs, ys, gx, gy;
      if (!swapped) {
        xs = (M <= 16) ? 16 : 32;
        ys = tgp / xs;
        gx = (M + xs - 1) / xs;
        gy = (K + ys - 1) / ys;
      } else {
        ys = (M <= 16) ? 16 : 32;
        xs = tgp / ys;
        gx = (K + xs - 1) / xs;
        gy = (M + ys - 1) / ys;
      }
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
              threadsPerThreadgroup:MTLSizeMake(xs, ys, 1)];
          }
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "cb failed");
          return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
        }
      };
      for (int i = 0; i < 4; i++) run(1);
      std::vector<double> ts;
      for (int i = 0; i < 20; i++) ts.push_back(run(10));
      return median(ts);
    };

    const std::vector<ShapeCase> cases = {
      {"q_proj",       128,   2048, 1024, 28},
      {"k/v_proj",     128,   1024, 1024, 56},
      {"o_proj",       128,   1024, 2048, 28},
      {"gate/up_proj", 128,   3072, 1024, 56},
      {"down_proj",    128,   1024, 3072, 28},
      {"lm_head(M=1)",   1, 151936, 1024,  1},
    };

    printf("%-14s %4s %6s %5s %3s | %10s %10s %7s | %10s %10s %9s\n",
           "layer", "M", "K", "N", "cnt",
           "v3 us", "v4 us", "v3/v4",
           "v3*cnt ms", "v4*cnt ms", "saved ms");

    double tot3_m128 = 0, tot4_m128 = 0, tot3_lm = 0, tot4_lm = 0;
    for (const auto &c : cases) {
      int wpr = c.N / 8, gpr = c.N / 128;
      id<MTLBuffer> sc = [dev newBufferWithLength:size_t(c.K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithLength:size_t(c.K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a  = [dev newBufferWithLength:size_t(c.M) * c.N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b  = [dev newBufferWithLength:size_t(c.K) * wpr * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o  = [dev newBufferWithLength:size_t(c.M) * c.K * 2 options:MTLResourceStorageModeShared];
      uint16_t *scp = (uint16_t *)sc.contents, *bip = (uint16_t *)bi.contents, *ap = (uint16_t *)a.contents;
      uint32_t *bp = (uint32_t *)b.contents;
      uint32_t seed = 12345;
      auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
      for (size_t i = 0; i < size_t(c.K) * gpr; i++) {
        scp[i] = to_bf16(0.01f); bip[i] = to_bf16(0.0f);
      }
      for (size_t i = 0; i < size_t(c.M) * c.N; i++) ap[i] = to_bf16(float(int(rnd() % 200) - 100) / 100.0f);
      for (size_t i = 0; i < size_t(c.K) * wpr; i++) bp[i] = rnd();

      double t3 = measure(pso3, false, c.M, c.K, c.N, sc, bi, a, b, o);
      double t4 = measure(pso4, true,  c.M, c.K, c.N, sc, bi, a, b, o);
      double s3 = t3 * c.count / 1000.0;
      double s4 = t4 * c.count / 1000.0;
      if (c.M == 128) { tot3_m128 += s3; tot4_m128 += s4; }
      else { tot3_lm += s3; tot4_lm += s4; }
      printf("%-14s %4d %6d %5d %3d | %10.1f %10.1f %6.2fx | %10.2f %10.2f %9.2f\n",
             c.name, c.M, c.K, c.N, c.count, t3, t4, t3 / t4, s3, s4, s3 - s4);
    }
    printf("----------------------------------------------------------------------------------------------------\n");
    printf("28层 M=128 合计: v3 = %.2f ms, v4 = %.2f ms, 节省 = %.2f ms (%.2fx)\n",
           tot3_m128, tot4_m128, tot3_m128 - tot4_m128, tot3_m128 / tot4_m128);
    printf("lm_head M=1    : v3 = %.2f ms, v4 = %.2f ms, 节省 = %.2f ms (%.2fx)\n",
           tot3_lm, tot4_lm, tot3_lm - tot4_lm, tot3_lm / tot4_lm);
    printf("总计            : v3 = %.2f ms, v4 = %.2f ms, 节省 = %.2f ms\n",
           tot3_m128 + tot3_lm, tot4_m128 + tot4_lm, (tot3_m128 + tot3_lm) - (tot4_m128 + tot4_lm));
  }
  return 0;
}
