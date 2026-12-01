// v3 与 v4 单变量对照: GPU 时间戳 (GPUStartTime / GPUEndTime) 并排实测。
//
// 实验一 (M=1, N=2560, 扫 K):
//   v3 (16, 64) : tid.x=m, tid.y=k (每 SIMD group 2/32 活, 8192 束 @ K=16384)
//   v4 (64, 16) : 纯对调 tid.x=k, tid.y=m (每组 2 束 32/32 满活 + 30 束入口 return)
//   v4 (64, 1)  : 去掉空线程 (每组 2 束, 256 组 = 512 束)
//   v4 (256, 1) : 去掉空线程且放大组尺寸 (每组 8 束, 64 组 = 512 束)
//   v4 (1024, 1): 去掉空线程且满组尺寸 (每组 32 束, 16 组 = 512 束)
//
// 实验二 (K=16384, N=2560, 扫 M=1,2,4,8,16):
//   对比 v3 (16, 64) 与 v4 (64, 16), 检验 M 增长时两者的时间斜率。
//
// 编译与运行 (仓库根目录):
//   clang++ -O2 -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/13_v3_v4_gpu_timestamps.mm -o "$TMPDIR/v3_v4_gpu_ts"
//   "$TMPDIR/v3_v4_gpu_ts" src/extensions/build/lib/tiny_llm_ext/tiny_llm_ext.metallib

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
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

struct Config {
  const char *label;
  id<MTLComputePipelineState> pso;
  bool swapped;  // false: x=m, y=k (v3); true: x=k, y=m (v4)
  int xs;
  int ys;
};

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    require(argc == 2, "usage: v3_v4_gpu_ts METALLIB");
    NSError *error = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "no Metal device");
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    require(lib != nil, error.description.UTF8String);

    id<MTLFunction> fn3 = [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v3"];
    id<MTLFunction> fn4 = [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v4"];
    require(fn3 != nil && fn4 != nil, "v3 or v4 kernel not found");
    id<MTLComputePipelineState> pso3 = [dev newComputePipelineStateWithFunction:fn3 error:&error];
    require(pso3 != nil, error.description.UTF8String);
    id<MTLComputePipelineState> pso4 = [dev newComputePipelineStateWithFunction:fn4 error:&error];
    require(pso4 != nil, error.description.UTF8String);
    id<MTLCommandQueue> q = [dev newCommandQueue];

    printf("v3 maxTgp=%lu execWidth=%lu | v4 maxTgp=%lu execWidth=%lu\n",
           (unsigned long)pso3.maxTotalThreadsPerThreadgroup,
           (unsigned long)pso3.threadExecutionWidth,
           (unsigned long)pso4.maxTotalThreadsPerThreadgroup,
           (unsigned long)pso4.threadExecutionWidth);

    const int N = 2560;
    const int wpr = N / 8, gpr = N / 128;

    auto bench_one = [&](const Config &cfg, int M, int K,
                         id<MTLBuffer> sc, id<MTLBuffer> bi, id<MTLBuffer> a,
                         id<MTLBuffer> b, id<MTLBuffer> o,
                         double &single_gpu_us, double &batch20_gpu_us) {
      int gx = cfg.swapped ? (K + cfg.xs - 1) / cfg.xs : (M + cfg.xs - 1) / cfg.xs;
      int gy = cfg.swapped ? (M + cfg.ys - 1) / cfg.ys : (K + cfg.ys - 1) / cfg.ys;
      auto run = [&](int reps) -> double {
        @autoreleasepool {
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (int r = 0; r < reps; r++) {
            [e setComputePipelineState:cfg.pso];
            [e setBuffer:sc offset:0 atIndex:0];
            [e setBuffer:bi offset:0 atIndex:1];
            [e setBuffer:a offset:0 atIndex:2];
            [e setBuffer:b offset:0 atIndex:3];
            [e setBuffer:o offset:0 atIndex:4];
            [e setBytes:&M length:4 atIndex:5];
            [e setBytes:&N length:4 atIndex:6];
            [e setBytes:&K length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
              threadsPerThreadgroup:MTLSizeMake(cfg.xs, cfg.ys, 1)];
          }
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          require(cb.status == MTLCommandBufferStatusCompleted, "command buffer failed");
          return (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
        }
      };
      for (int i = 0; i < 5; i++) run(1);
      std::vector<double> sg, bg;
      for (int i = 0; i < 30; i++) {
        sg.push_back(run(1));
        bg.push_back(run(20));
      }
      single_gpu_us = median(sg);
      batch20_gpu_us = median(bg);
    };

    // ------------------------------------------------------------------
    // 实验一: M=1, N=2560, K 扫描
    // ------------------------------------------------------------------
    printf("\n=== 实验一: M=1, N=2560, 扫 K (batch20 gpu_us 中位数, 30 样本) ===\n");
    std::vector<Config> cfgs1 = {
      {"v3(16,64)",  pso3, false, 16,   64},
      {"v4(64,16)",  pso4, true,  64,   16},
      {"v4(64,1)",   pso4, true,  64,   1},
      {"v4(256,1)",  pso4, true,  256,  1},
      {"v4(1024,1)", pso4, true,  1024, 1},
    };
    printf("%6s |", "K");
    for (auto &c : cfgs1) printf(" %11s", c.label);
    printf(" | max|v4-v3|\n");

    const int Ks[] = {1, 256, 1024, 4096, 16384};
    for (int K : Ks) {
      const int M = 1;
      id<MTLBuffer> sc = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b  = [dev newBufferWithLength:size_t(K) * wpr * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o3 = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o4 = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];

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

      printf("%6d |", K);
      double max_diff = 0.0;
      for (size_t idx = 0; idx < cfgs1.size(); idx++) {
        double sg = 0, bg = 0;
        id<MTLBuffer> out_buf = (idx == 0) ? o3 : o4;
        memset(out_buf.contents, 0, size_t(M) * K * 2);
        bench_one(cfgs1[idx], M, K, sc, bi, a, b, out_buf, sg, bg);
        printf(" %11.1f", bg);
        if (idx > 0) {
          uint16_t *p3 = (uint16_t *)o3.contents, *p4 = (uint16_t *)o4.contents;
          for (int k = 0; k < K; k++) {
            max_diff = std::max(max_diff, std::fabs(double(from_bf16(p4[k])) - double(from_bf16(p3[k]))));
          }
        }
      }
      printf(" | %.6f\n", max_diff);
    }

    // ------------------------------------------------------------------
    // 实验二: K=16384, N=2560, M 扫描 (M = 1, 2, 4, 8, 16)
    // ------------------------------------------------------------------
    printf("\n=== 实验二: K=16384, N=2560, 扫 M (batch20 gpu_us 中位数, 30 样本) ===\n");
    const int K = 16384;
    id<MTLBuffer> sc = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bi = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> b  = [dev newBufferWithLength:size_t(K) * wpr * 4 options:MTLResourceStorageModeShared];
    uint16_t *scp = (uint16_t *)sc.contents, *bip = (uint16_t *)bi.contents;
    uint32_t *bp = (uint32_t *)b.contents;
    uint32_t seed = 54321;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (size_t i = 0; i < size_t(K) * gpr; i++) {
      scp[i] = to_bf16(float(rnd() % 1000) / 50000.0f + 0.001f);
      bip[i] = to_bf16(float(int(rnd() % 1000) - 500) / 5000.0f);
    }
    for (size_t i = 0; i < size_t(K) * wpr; i++) bp[i] = rnd();

    Config c_v3 = {"v3(16,64)", pso3, false, 16, 64};
    Config c_v4 = {"v4(64,16)", pso4, true,  64, 16};
    printf("%4s | %12s | %12s | %10s | max|v4-v3|\n", "M", "v3(16,64)", "v4(64,16)", "v3 / v4");
    const int Ms[] = {1, 2, 4, 8, 16};
    for (int M : Ms) {
      id<MTLBuffer> a  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o3 = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o4 = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      uint16_t *ap = (uint16_t *)a.contents;
      for (size_t i = 0; i < size_t(M) * N; i++) ap[i] = to_bf16(float(int(rnd() % 2000) - 1000) / 1000.0f);

      double sg3 = 0, bg3 = 0, sg4 = 0, bg4 = 0;
      bench_one(c_v3, M, K, sc, bi, a, b, o3, sg3, bg3);
      bench_one(c_v4, M, K, sc, bi, a, b, o4, sg4, bg4);
      double max_diff = 0.0;
      uint16_t *p3 = (uint16_t *)o3.contents, *p4 = (uint16_t *)o4.contents;
      for (size_t i = 0; i < size_t(M) * K; i++) {
        max_diff = std::max(max_diff, std::fabs(double(from_bf16(p4[i])) - double(from_bf16(p3[i]))));
      }
      printf("%4d | %12.1f | %12.1f | %9.2fx | %.6f\n", M, bg3, bg4, bg3 / bg4, max_diff);
    }
  }
  return 0;
}
