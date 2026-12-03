// v3 vs v4 vs matvec 单 kernel GPU 时间戳并排对照 (M=1, N=2560, 扫 K)。
//
// 用于配合 gpudebug (K=1024, L2 常驻) 四层计数器表, 把「L2 命中区间 (K=1024)」与
// 「DRAM 外部带宽区间 (K=16384)」在普通运行 GPU 时间戳上并列呈现。
//
// 编译与运行:
//   clang++ -O2 -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/16_v3_v4_matvec_gpu_ts.mm -o "$TMPDIR/v3_v4_mv_ts"
//   "$TMPDIR/v3_v4_mv_ts" src/extensions/build/lib/tiny_llm_ext/tiny_llm_ext.metallib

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
static float from_bf16(uint16_t h) {
  uint32_t u = uint32_t(h) << 16; float f; memcpy(&f, &u, 4); return f;
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (v[(n - 1) / 2] + v[n / 2]) / 2;
}

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    require(argc == 2, "usage: v3_v4_mv_ts METALLIB");
    NSError *error = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    require(lib != nil, error.description.UTF8String);

    id<MTLComputePipelineState> pso3 = [dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v3"] error:&error];
    id<MTLComputePipelineState> pso4 = [dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v4"] error:&error];
    id<MTLComputePipelineState> psom = [dev newComputePipelineStateWithFunction:
        [lib newFunctionWithName:@"quantized_matvec_x4_fast_w4a16_g128"] error:&error];
    require(pso3 && pso4 && psom, "kernel not found");
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const int M = 1, N = 2560;
    const int wpr = N / 8, gpr = N / 128;

    auto bench = [&](id<MTLComputePipelineState> pso, MTLSize grid, MTLSize tg, int K,
                     id<MTLBuffer> sc, id<MTLBuffer> bi, id<MTLBuffer> a,
                     id<MTLBuffer> b, id<MTLBuffer> o) -> double {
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
            [e dispatchThreadgroups:grid threadsPerThreadgroup:tg];
          }
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "cb failed");
          return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
        }
      };
      for (int i = 0; i < 5; i++) run(1);
      std::vector<double> ts;
      for (int i = 0; i < 30; i++) ts.push_back(run(20));
      return median(ts);
    };

    printf("M=1, N=2560, batch20 GPU 时间戳中位数 (30 样本, us):\n");
    printf("%6s | %10s %10s %10s | %9s %9s | max|mv-v4|\n",
           "K", "v3(16,64)", "v4(64,16)", "matvec", "v4 GB/s", "mv GB/s");
    for (int K : {1, 256, 1024, 4096, 16384}) {
      id<MTLBuffer> sc = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b  = [dev newBufferWithLength:size_t(K) * wpr * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o4 = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> om = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      uint16_t *scp = (uint16_t *)sc.contents, *bip = (uint16_t *)bi.contents, *ap = (uint16_t *)a.contents;
      uint32_t *bp = (uint32_t *)b.contents;
      uint32_t seed = 12345;
      auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
      for (size_t i = 0; i < size_t(K) * gpr; i++) {
        scp[i] = to_bf16(float(rnd() % 1000) / 50000.0f + 0.001f);
        bip[i] = to_bf16(float(int(rnd() % 1000) - 500) / 5000.0f);
      }
      for (size_t i = 0; i < size_t(M) * N; i++) ap[i] = to_bf16(float(int(rnd() % 2000) - 1000) / 1000.0f);
      for (size_t i = 0; i < size_t(K) * wpr; i++) bp[i] = rnd();

      double t3 = bench(pso3, MTLSizeMake(1, (K + 63) / 64, 1), MTLSizeMake(16, 64, 1), K, sc, bi, a, b, o4);
      double t4 = bench(pso4, MTLSizeMake((K + 63) / 64, 1, 1), MTLSizeMake(64, 16, 1), K, sc, bi, a, b, o4);
      double tm = bench(psom, MTLSizeMake(K, 1, 1), MTLSizeMake(32, 1, 1), K, sc, bi, a, b, om);

      double max_diff = 0;
      uint16_t *p4 = (uint16_t *)o4.contents, *pm = (uint16_t *)om.contents;
      for (int k = 0; k < K; k++) {
        max_diff = std::max(max_diff, std::fabs(double(from_bf16(pm[k])) - double(from_bf16(p4[k]))));
      }
      double bytes = double(K) * 1360.0;
      printf("%6d | %10.1f %10.1f %10.1f | %9.1f %9.1f | %.6f\n",
             K, t3, t4, tm, bytes / (t4 * 1e3), bytes / (tm * 1e3), max_diff);
    }
  }
  return 0;
}
