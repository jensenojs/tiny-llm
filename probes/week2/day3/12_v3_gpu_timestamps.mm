// 第 3 版一次 dispatch 在普通运行下的 GPU 执行时间。
//
// 直接用 Metal 派发 metallib 里的 quantized_matmul_vanilla_w4a16_g128_v3, 槽位与
// 派发几何照抄 src/extensions/src/quantized_matmul.cpp (x_size = 16, y_size =
// maxTotalThreadsPerThreadgroup / 16), N=2560、M=1, 扫几档 K。每档两种提交方式:
//   single  一个 command buffer 只含一次 dispatch, 读 GPUStartTime/GPUEndTime
//   batch20 一个 command buffer 连续编 20 次 dispatch, GPU 时间除以 20
// 两种都同时记 CPU 侧墙钟 (commit 前到 waitUntilCompleted 返回)。
// 输出与 CPU 参考逐个比较 (bf16 舍入后最大误差), 不进计时。
//
// 编译与运行 (仓库根目录):
//   clang++ -O2 -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/12_v3_gpu_timestamps.mm -o "$TMPDIR/v3_gpu_ts"
//   "$TMPDIR/v3_gpu_ts" src/extensions/build/lib/tiny_llm_ext/tiny_llm_ext.metallib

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
  u += 0x7FFF + ((u >> 16) & 1);  // round to nearest even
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
    require(argc == 2, "usage: v3_gpu_ts METALLIB");
    NSError *error = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "no Metal device");
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
    require(lib != nil, error.description.UTF8String);
    id<MTLFunction> fn = [lib newFunctionWithName:@"quantized_matmul_vanilla_w4a16_g128_v3"];
    require(fn != nil, "kernel not found");
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&error];
    require(pso != nil, error.description.UTF8String);
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const int M = 1, N = 2560;
    const int tgp = int(pso.maxTotalThreadsPerThreadgroup);
    const int xs = 16, ys = tgp / xs;
    printf("maxTotalThreadsPerThreadgroup %d, threadgroup (%d, %d), threadExecutionWidth %lu\n",
           tgp, xs, ys, (unsigned long)pso.threadExecutionWidth);
    printf("N=%d M=%d; single = 每个 command buffer 一次 dispatch; batch20 = 一个 command buffer 20 次, 除以 20\n", N, M);
    printf("每格: 中位数 us (30 个样本)\n");
    printf("%6s | %10s %10s | %12s %12s | %s\n", "K", "single gpu", "single wall",
           "batch20 gpu", "batch20 wall", "max|err| vs CPU");

    const int Ks[] = {1, 16, 256, 1024, 2048, 4096, 8192, 16384};
    for (int K : Ks) {
      const int wpr = N / 8, gpr = N / 128;
      id<MTLBuffer> sc = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> bi = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> a  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
      id<MTLBuffer> b  = [dev newBufferWithLength:size_t(K) * wpr * 4 options:MTLResourceStorageModeShared];
      id<MTLBuffer> o  = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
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

      auto encode = [&](id<MTLComputeCommandEncoder> e) {
        [e setComputePipelineState:pso];
        [e setBuffer:sc offset:0 atIndex:0];
        [e setBuffer:bi offset:0 atIndex:1];
        [e setBuffer:a offset:0 atIndex:2];
        [e setBuffer:b offset:0 atIndex:3];
        [e setBuffer:o offset:0 atIndex:4];
        [e setBytes:&M length:4 atIndex:5];
        [e setBytes:&N length:4 atIndex:6];
        [e setBytes:&K length:4 atIndex:7];
        [e dispatchThreadgroups:MTLSizeMake((M + xs - 1) / xs, (K + ys - 1) / ys, 1)
          threadsPerThreadgroup:MTLSizeMake(xs, ys, 1)];
      };
      auto run = [&](int reps, double &gpu_us, double &wall_us) {
        @autoreleasepool {
          auto t0 = std::chrono::steady_clock::now();
          id<MTLCommandBuffer> cb = [q commandBuffer];
          id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
          for (int r = 0; r < reps; r++) encode(e);
          [e endEncoding];
          [cb commit];
          [cb waitUntilCompleted];
          auto t1 = std::chrono::steady_clock::now();
          require(cb.status == MTLCommandBufferStatusCompleted, "command buffer failed");
          gpu_us = (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / reps;
          wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
        }
      };

      double g, w;
      for (int i = 0; i < 5; i++) run(1, g, w);
      double err = 0;
      for (int k = 0; k < K; k++) {
        double acc = 0;
        for (int n = 0; n < N; n++) {
          uint32_t code = (bp[size_t(k) * wpr + n / 8] >> (4 * (n % 8))) & 0xF;
          float wv = float(code) * from_bf16(scp[size_t(k) * gpr + n / 128]) + from_bf16(bip[size_t(k) * gpr + n / 128]);
          acc += double(from_bf16(ap[n])) * wv;
        }
        double got = from_bf16(((uint16_t *)o.contents)[k]);
        err = std::max(err, std::fabs(got - acc) / std::max(1.0, std::fabs(acc)));
      }
      std::vector<double> sg, sw, bg, bw;
      for (int i = 0; i < 30; i++) {
        run(1, g, w); sg.push_back(g); sw.push_back(w);
        run(20, g, w); bg.push_back(g); bw.push_back(w);
      }
      printf("%6d | %10.1f %10.1f | %12.1f %12.1f | %.4f (相对)\n", K, median(sg), median(sw),
             median(bg), median(bw), err);
    }
  }
  return 0;
}
