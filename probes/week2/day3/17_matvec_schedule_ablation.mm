// Week 2 Day 3 matvec 三组单变量调度消融探针 (Apple M4, M=1, N=2560)。
//
// 验证三组单变量假设:
//   实验 1 (Threadgroup 打包粒度): 固定 outputs_per_warp=1, words_per_lane=1,
//           扫 warps_per_tg = 1, 2, 4, 8 (32/64/128/256 线程/组)
//   实验 2 (单束输出复用 vs 寄存器/片上池竞争): 固定 warps_per_tg=2, words_per_lane=1,
//           扫 outputs_per_warp = 1, 2, 4, 8, 16
//   实验 3 (每 lane 每轮字数): 固定 warps_per_tg=2, 在 outputs_per_warp=1, 4, 8 上
//           对比 words_per_lane = 1 vs 2 (2 个相邻字)
//
// Apple M4 实测结果 (2026-12-04, M=1, N=2560, batch20, 30 样本中位数, 单位 us;
// 全部变体相对 o1_w1_c1 数值误差 max_diff <= 0.000977):
//   有效权重字节 = K * 1360 B (1280B 打包码 + 80B scales/biases)
//
//   variant   (O,W,C) | K=256 (0.35MB)  | K=1024 (1.39MB) | K=4096 (5.57MB) | K=16384 (22.28MB)
//   ------------------+-----------------+-----------------+-----------------+------------------
//   o1_w1_c1  (1,1,1) |   6.20 ( 56.2)  |  10.68 (130.4)  |  64.63 ( 86.2)  |  278.13 ( 80.1 GB/s)
//   o1_w1_c2  (1,1,2) |   6.15 ( 56.6)  |  10.49 (132.7)  |  68.05 ( 81.9)  |  265.60 ( 83.9 GB/s)
//   o1_w1_c4  (1,1,4) |   6.56 ( 53.1)  |  10.42 (133.7)  |  64.84 ( 85.9)  |  272.53 ( 81.8 GB/s)
//   o1_w1_c8  (1,1,8) |   7.52 ( 46.3)  |  10.43 (133.6)  |  69.74 ( 79.9)  |  283.05 ( 78.7 GB/s)
//   o2_w1_c2  (2,1,2) |   6.99 ( 49.8)  |  10.27 (135.5)  |  66.98 ( 83.2)  |  285.49 ( 78.0 GB/s)
//   o4_w1_c2  (4,1,2) |   7.41 ( 47.0)  |  10.19 (136.6)  |  70.61 ( 78.9)  |  333.82 ( 66.7 GB/s)
//   o8_w1_c2  (8,1,2) |  12.24 ( 28.4)  |  14.15 ( 98.4)  |  78.89 ( 70.6)  |  295.03 ( 75.5 GB/s)
//   o16_w1_c2 (16,1,2)|  26.21 ( 13.3)  |  26.53 ( 52.5)  |  67.97 ( 82.0)  |  320.72 ( 69.5 GB/s)
//   o1_w2_c2  (1,2,2) |   3.30 (105.5)  |   9.10 (153.0)  |  48.42 (115.0)  |  305.29 ( 73.0 GB/s)
//   o4_w2_c2  (4,2,2) |   4.60 ( 75.7)  |   8.91 (156.3)  |  43.75 (127.3)  |  300.68 ( 74.1 GB/s)
//   o8_w2_c2  (8,2,2) |   8.56 ( 40.7)  |  10.39 (134.0)  |  61.96 ( 89.9)  |  290.44 ( 76.7 GB/s)
//   o4_w1_c1  (4,1,1) |   6.64 ( 52.4)  |  10.02 (139.0)  |  65.14 ( 85.5)  |  287.98 ( 77.4 GB/s)
//   o4_w1_c4  (4,1,4) |   6.55 ( 53.2)  |  10.73 (129.8)  |  68.69 ( 81.1)  |  282.59 ( 78.9 GB/s)
//
// K=1024 (60 次派发) gpudebug 关键计数器对照:
//   variant   | TempReg/Spill | SIMD_grps | launch(lim/util) | OM_target | occ    | L1_reg/buf | L1_miss | LLC GB/s
//   ----------+---------------+-----------+------------------+-----------+--------+------------+---------+---------
//   o1_w1_c1  |   29 / 0      |   61,329  | 13.27% /  2.42%  |  82.09%   | 40.98% | 0.03/37.27 | 11.68%  |  91.15
//   o1_w1_c2  |   30 / 0      |   61,528  | 16.20% /  2.45%  |  77.07%   | 42.43% | 0.01/35.77 | 11.31%  |  88.00
//   o4_w1_c2  |   32 / 0      |   15,756  |  0.65% /  0.65%  |  78.18%   | 18.18% | 0.00/39.50 | 27.22%  |  88.72
//   o8_w1_c2  |   38 / 0      |    8,180  |  0.25% /  0.25%  |  82.06%   | 11.34% | 0.00/35.11 | 36.13%  |  70.05
//   o16_w1_c2 |   45 / 0      |    4,434  |  0.07% /  0.07%  |  99.84%   |  6.29% | 0.00/37.30 | 43.20%  |  36.25
//   o4_w2_c2  |   45 / 0      |   15,756  |  0.72% /  0.72%  |  75.82%   | 16.27% | 0.00/37.23 | 19.85%  |  99.93
//
// 结论:
//   1. 实验 1 (C=1/2/4/8): K=1024 上普通运行耗时几乎持平 (10.68~10.42 us),
//      launch_utilization 仅 2.42%, 确认 32 线程小组并未打满前端发射口; K=256 上拉大至
//      C=8 反而因 grid=32 跨 10 核尾波不均变慢 21% (6.20 -> 7.52 us)。
//   2. 实验 2 (O=1..16): K=1024 上 o8/o16 暴跌 1.4x~2.5x 且 occupancy 跌至 6.29%,
//      但 Spill=0、l1_register_residency=0.00%、occupancy_manager_target 高达 99.84%,
//      排除了寄存器溢出与 Dynamic Caching 节流。根因是单 warp 揽 16 输出把总并行束数
//      从 1024 束压至 64 束 (每核 6.4 束) 且单束串行关键路径 D 拉长 16 倍: K=256 与 K=1024
//      同卡在 26.2/26.5 us 关键路径地板, 到 K=4096 补足 256 束后耗时立刻回落至 67.97 us。
//   3. 实验 3 (W=1 vs 2): 在片内缓存/L2 区间 (K=256/1024/4096), W=2 全面胜出
//      (K=256 快 1.86x, K=4096 快 1.61x), Temp registers 32->45 未溢出且 L1 miss
//      由 27.22% 降至 19.85%、ALU 指令降 9%、LLC 带宽升至 99.93 GB/s。跨过 L2 进入
//      DRAM 区间 (K=16384, 22.28 MB) 后发生反转, 轻量 o1_w1_c2 (265.6 us / 83.9 GB/s)
//      反超 o4_w2_c2 (300.7 us / 74.1 GB/s); K=16384 反转的精确主因未采重放,
//      待区分候选为较高寄存器压低 DRAM 在途束数或 8B 步长增大 L1 驻留压力。
//
// 编译:
//   clang++ -O2 -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/17_matvec_schedule_ablation.mm -o "$TMPDIR/matvec_ablation"
// 运行普通 GPU 时间戳基准:
//   "$TMPDIR/matvec_ablation" --bench
// 捕获单个变体用于 gpudebug 四层剖析 (需 METAL_CAPTURE_ENABLED=1):
//   METAL_CAPTURE_ENABLED=1 "$TMPDIR/matvec_ablation" --capture o4_w1_c2 1024 /tmp/o4_w1_c2.gputrace

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void require(bool ok, const char *msg) {
  if (!ok) {
    fprintf(stderr, "ERROR: %s\n", msg);
    exit(1);
  }
}

static uint16_t to_bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7FFF + ((u >> 16) & 1);
  return uint16_t(u >> 16);
}

static float from_bf16(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  return (v[(n - 1) / 2] + v[n / 2]) / 2.0;
}

static const char *kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;
using bfloat16_t = bfloat;

template <int OUTPUTS_PER_WARP, int WORDS_PER_LANE, int WARPS_PER_TG>
inline void matvec_body(
    device const bfloat16_t* scales,
    device const bfloat16_t* biases,
    device const bfloat16_t* a,
    device const uint32_t*   b,
    device bfloat16_t*       out,
    int M, int N, int K,
    uint tgp_id,
    uint simd_id,
    uint lane)
{
    constexpr int group_size = 128;
    constexpr int packs_per_word = 8;
    constexpr int words_per_group = group_size / packs_per_word; // 16
    constexpr int outputs_per_tg = OUTPUTS_PER_WARP * WARPS_PER_TG;

    const int col_tiles = (K + outputs_per_tg - 1) / outputs_per_tg;
    const int row = int(tgp_id) / col_tiles;
    const int col_tile = int(tgp_id) - row * col_tiles;
    const int col0 = col_tile * outputs_per_tg + int(simd_id) * OUTPUTS_PER_WARP;
    if (row >= M || col0 >= K) return;

    const int packed_cols = N / packs_per_word;
    const int groups_per_row = N / group_size;
    const int a_base = row * N;

    float sums[OUTPUTS_PER_WARP];
    #pragma unroll
    for (int o = 0; o < OUTPUTS_PER_WARP; ++o) {
        sums[o] = 0.0f;
    }

    constexpr int step_words = 32 * WORDS_PER_LANE;
    for (int base_word = int(lane) * WORDS_PER_LANE; base_word < packed_cols; base_word += step_words) {
        // WORDS_PER_LANE is 1 or 2; 16 words per quantization group, so even-aligned 2 words never cross a group.
        const int group = base_word / words_per_group;

        float scaled_a[WORDS_PER_LANE * packs_per_word];
        float act_sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < WORDS_PER_LANE; ++w) {
            const int a_idx = a_base + (base_word + w) * packs_per_word;
            #pragma unroll
            for (int v = 0; v < packs_per_word; ++v) {
                const float av = static_cast<float>(a[a_idx + v]);
                act_sum += av;
                scaled_a[w * packs_per_word + v] = av / static_cast<float>(1 << ((v & 3) * 4));
            }
        }

        #pragma unroll
        for (int o = 0; o < OUTPUTS_PER_WARP; ++o) {
            const int col = col0 + o;
            if (col < K) {
                const int param_idx = col * groups_per_row + group;
                const float sc = static_cast<float>(scales[param_idx]);
                const float bi = static_cast<float>(biases[param_idx]);

                float qdot = 0.0f;
                const device uint32_t* b_row = b + col * packed_cols + base_word;
                #pragma unroll
                for (int w = 0; w < WORDS_PER_LANE; ++w) {
                    const device uint16_t* p16 = reinterpret_cast<const device uint16_t*>(b_row + w);
                    const int wbase = w * packs_per_word;
                    #pragma unroll
                    for (int hw = 0; hw < 2; ++hw) {
                        const uint bits16 = p16[hw];
                        const int loc = wbase + hw * 4;
                        qdot += scaled_a[loc + 0] * (bits16 & 0x000Fu)
                              + scaled_a[loc + 1] * (bits16 & 0x00F0u)
                              + scaled_a[loc + 2] * (bits16 & 0x0F00u)
                              + scaled_a[loc + 3] * (bits16 & 0xF000u);
                    }
                }
                sums[o] += sc * qdot + bi * act_sum;
            }
        }
    }

    #pragma unroll
    for (int o = 0; o < OUTPUTS_PER_WARP; ++o) {
        const float total = simd_sum(sums[o]);
        const int col = col0 + o;
        if (lane == 0 && col < K) {
            out[row * K + col] = static_cast<bfloat16_t>(total);
        }
    }
}

#define DEFINE_MV(NAME, O, W, C) \
kernel void mv_##NAME( \
    device const bfloat16_t* scales [[buffer(0)]], \
    device const bfloat16_t* biases [[buffer(1)]], \
    device const bfloat16_t* a      [[buffer(2)]], \
    device const uint32_t*   b      [[buffer(3)]], \
    device bfloat16_t*       out    [[buffer(4)]], \
    constant int& M [[buffer(5)]], \
    constant int& N [[buffer(6)]], \
    constant int& K [[buffer(7)]], \
    uint tgp_id  [[threadgroup_position_in_grid]], \
    uint simd_id [[simdgroup_index_in_threadgroup]], \
    uint lane    [[thread_index_in_simdgroup]]) \
{ \
    matvec_body<O, W, C>(scales, biases, a, b, out, M, N, K, tgp_id, simd_id, lane); \
}

// Experiment 1: sweep warps_per_tg (O=1, W=1, C=1/2/4/8)
DEFINE_MV(o1_w1_c1, 1, 1, 1)
DEFINE_MV(o1_w1_c2, 1, 1, 2)
DEFINE_MV(o1_w1_c4, 1, 1, 4)
DEFINE_MV(o1_w1_c8, 1, 1, 8)

// Experiment 2: sweep outputs_per_warp (W=1, C=2, O=1/2/4/8/16)
DEFINE_MV(o2_w1_c2, 2, 1, 2)
DEFINE_MV(o4_w1_c2, 4, 1, 2)
DEFINE_MV(o8_w1_c2, 8, 1, 2)
DEFINE_MV(o16_w1_c2, 16, 1, 2)

// Experiment 3: words_per_lane = 2 at C=2, O=1/4/8
DEFINE_MV(o1_w2_c2, 1, 2, 2)
DEFINE_MV(o4_w2_c2, 4, 2, 2)
DEFINE_MV(o8_w2_c2, 8, 2, 2)

// Also test C=1 vs C=2 vs C=4 at O=4, W=1 (check whether TG granularity matters at O=4)
DEFINE_MV(o4_w1_c1, 4, 1, 1)
DEFINE_MV(o4_w1_c4, 4, 1, 4)
)METAL";

struct VariantSpec {
  std::string name;
  int O, W, C;
};

static const std::vector<VariantSpec> kVariants = {
    {"o1_w1_c1", 1, 1, 1},
    {"o1_w1_c2", 1, 1, 2},
    {"o1_w1_c4", 1, 1, 4},
    {"o1_w1_c8", 1, 1, 8},
    {"o2_w1_c2", 2, 1, 2},
    {"o4_w1_c2", 4, 1, 2},
    {"o8_w1_c2", 8, 1, 2},
    {"o16_w1_c2", 16, 1, 2},
    {"o1_w2_c2", 1, 2, 2},
    {"o4_w2_c2", 4, 2, 2},
    {"o8_w2_c2", 8, 2, 2},
    {"o4_w1_c1", 4, 1, 1},
    {"o4_w1_c4", 4, 1, 4},
};

static VariantSpec find_variant(const std::string &name) {
  for (const auto &v : kVariants) {
    if (v.name == name) return v;
  }
  fprintf(stderr, "Unknown variant: %s\n", name.c_str());
  exit(1);
}

int main(int argc, const char *argv[]) {
  @autoreleasepool {
    NSError *error = nil;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    require(dev != nil, "no Metal device");
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_1;
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(kMetalSource) options:opts error:&error];
    require(lib != nil, error ? error.description.UTF8String : "compile failed");
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const int M = 1, N = 2560;
    const int wpr = N / 8, gpr = N / 128;

    auto make_pso = [&](const std::string &name) -> id<MTLComputePipelineState> {
      std::string fn = "mv_" + name;
      id<MTLFunction> f = [lib newFunctionWithName:@(fn.c_str())];
      require(f != nil, ("function not found: " + fn).c_str());
      id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:f error:&error];
      require(pso != nil, error ? error.description.UTF8String : "pso failed");
      return pso;
    };

    auto alloc_data = [&](int K, __strong id<MTLBuffer> &sc, __strong id<MTLBuffer> &bi,
                          __strong id<MTLBuffer> &a, __strong id<MTLBuffer> &b, __strong id<MTLBuffer> &o) {
      sc = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      bi = [dev newBufferWithLength:size_t(K) * gpr * 2 options:MTLResourceStorageModeShared];
      a  = [dev newBufferWithLength:size_t(M) * N * 2 options:MTLResourceStorageModeShared];
      b  = [dev newBufferWithLength:size_t(K) * wpr * 4 options:MTLResourceStorageModeShared];
      o  = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];
      uint16_t *scp = (uint16_t *)sc.contents, *bip = (uint16_t *)bi.contents, *ap = (uint16_t *)a.contents;
      uint32_t *bp = (uint32_t *)b.contents;
      uint32_t seed = 12345;
      auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
      for (size_t i = 0; i < size_t(K) * gpr; i++) {
        scp[i] = to_bf16(float(rnd() % 1000) / 50000.0f + 0.001f);
        bip[i] = to_bf16(float(int(rnd() % 1000) - 500) / 5000.0f);
      }
      for (size_t i = 0; i < size_t(M) * N; i++) {
        ap[i] = to_bf16(float(int(rnd() % 2000) - 1000) / 1000.0f);
      }
      for (size_t i = 0; i < size_t(K) * wpr; i++) bp[i] = rnd();
    };

    // Capture mode: --capture <variant> <K> <trace_path>
    if (argc == 5 && strcmp(argv[1], "--capture") == 0) {
      VariantSpec vs = find_variant(argv[2]);
      int K = atoi(argv[3]);
      NSString *tracePath = @(argv[4]);
      id<MTLComputePipelineState> pso = make_pso(vs.name);
      id<MTLBuffer> sc, bi, a, b, o;
      alloc_data(K, sc, bi, a, b, o);

      const int out_per_tg = vs.O * vs.C;
      MTLSize grid = MTLSizeMake(M * ((K + out_per_tg - 1) / out_per_tg), 1, 1);
      MTLSize tg = MTLSizeMake(32 * vs.C, 1, 1);

      // Warmup
      {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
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
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      }

      [[NSFileManager defaultManager] removeItemAtPath:tracePath error:nil];
      MTLCaptureManager *cm = [MTLCaptureManager sharedCaptureManager];
      MTLCaptureDescriptor *desc = [[MTLCaptureDescriptor alloc] init];
      desc.captureObject = q;
      desc.destination = MTLCaptureDestinationGPUTraceDocument;
      desc.outputURL = [NSURL fileURLWithPath:tracePath];
      require([cm startCaptureWithDescriptor:desc error:&error],
              error ? error.description.UTF8String : "startCapture failed");

      // 60 consecutive dispatches (matches day3 gpudebug study protocol)
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      for (int r = 0; r < 60; r++) {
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
      [cm stopCapture];
      printf("Captured %s (K=%d, grid=%lu, tg=%lu) -> %s\n",
             vs.name.c_str(), K, (unsigned long)grid.width, (unsigned long)tg.width, argv[4]);
      return 0;
    }

    // Default benchmark mode
    auto bench_variant = [&](const VariantSpec &vs, int K,
                             id<MTLBuffer> sc, id<MTLBuffer> bi,
                             id<MTLBuffer> a, id<MTLBuffer> b,
                             id<MTLBuffer> o) -> double {
      id<MTLComputePipelineState> pso = make_pso(vs.name);
      const int out_per_tg = vs.O * vs.C;
      MTLSize grid = MTLSizeMake(M * ((K + out_per_tg - 1) / out_per_tg), 1, 1);
      MTLSize tg = MTLSizeMake(32 * vs.C, 1, 1);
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

    printf("Apple M4 matvec 三组单变量调度消融 (M=1, N=2560, batch20, 30 样本中位数, 单位 us)\n");
    printf("有效权重字节 = K * 1360 B (含 1280B 打包码 + 80B scales/biases)\n\n");

    const std::vector<int> Ks = {256, 1024, 4096, 16384};
    for (int K : Ks) {
      id<MTLBuffer> sc, bi, a, b, o_ref, o_cur;
      alloc_data(K, sc, bi, a, b, o_ref);
      o_cur = [dev newBufferWithLength:size_t(M) * K * 2 options:MTLResourceStorageModeShared];

      // Reference output from o1_w1_c1
      bench_variant(kVariants[0], K, sc, bi, a, b, o_ref);
      const uint16_t *refp = (const uint16_t *)o_ref.contents;

      printf("=== K = %d (权重 %.2f MB) ===\n", K, double(K) * 1360.0 / (1024.0 * 1024.0));
      printf("%-10s | %3s %3s %3s | %6s | %9s | %9s | %10s\n",
             "variant", "O", "W", "C", "grid", "time(us)", "BW(GB/s)", "max_diff");
      for (const auto &vs : kVariants) {
        double us = bench_variant(vs, K, sc, bi, a, b, o_cur);
        const uint16_t *curp = (const uint16_t *)o_cur.contents;
        double max_diff = 0.0;
        for (int k = 0; k < K; k++) {
          max_diff = std::max(max_diff, std::fabs(double(from_bf16(curp[k])) - double(from_bf16(refp[k]))));
        }
        int grid_n = (K + vs.O * vs.C - 1) / (vs.O * vs.C);
        double bw = (double(K) * 1360.0) / (us * 1e3);
        printf("%-10s | %3d %3d %3d | %6d | %9.2f | %9.1f | %.6f\n",
               vs.name.c_str(), vs.O, vs.W, vs.C, grid_n, us, bw, max_diff);
      }
      printf("\n");
    }
  }
  return 0;
}
