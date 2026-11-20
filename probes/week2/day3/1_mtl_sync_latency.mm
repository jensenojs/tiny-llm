// probes/week2/day3/1_mtl_sync_latency.mm
//
// 测量本机 GPU 三种同步/通信语义的延迟。动机：Day 3 的 matvec kernel 把
// 一个点积切成 32 份给 SIMD group 的 32 个 lane，收尾要把 32 个部分和
// 归并成一个数。候选通道有两条——simd_sum（lane 间原语）与 threadgroup
// shared memory + barrier。讲义说前者便宜，这个程序把「便宜多少」变成本机
// 实测。顺带测 atomic 冲突：它是「不分工、32 个 lane 硬往同一个地址加」
// 的对照组。
//
// 测法与 6_mtl_latency_chase.mm 同一个骨架：构造一条依赖链，让第 k+1 步
// 必须等第 k 步的同步完成才能开始，总时间 / 步数 = 单次同步延迟。
//
// 三条链各自的「依赖」是怎么串起来的：
//
//   simd_sum 链：32 个 lane（一个 SIMD group）。每轮
//       prev = simd_sum(local + prev)
//     simd_sum 的结果分发回每个 lane，下一轮的输入依赖上一轮的总和，
//     于是 iters 次归约排成一条串行链。
//
//   barrier 链：64 线程（两个 SIMD group，与 matvec kernel 的 threadgroup
//     同构）。每轮先写一个 threadgroup 共享单元，再一次
//     threadgroup_barrier。barrier 要求全组到齐，写操作保证屏障两侧有
//     真实的内存序约束，链长 = iters 次全组集合。
//
//   atomic 链：32 个 lane 每轮各自对同一个 device 地址 atomicAdd。
//     硬件对同一地址的原子操作只能串行处理，32 路冲突把每轮的 32 次
//     加法排成一串。每 op 延迟 = 总时间 / (iters × 32)。
//
// 为什么要空链对照：
//   链里除了同步原语还有循环、寄存器读写等固定开销。每个实验配一条结构
//   相同、只去掉原语的 kernel（ctrl_*），报告 实测 − 对照，剩下的才是
//   原语本身的代价。
//
// 防死代码消除的手法与 chase 相同：链的终值写进 out；simd 链用乘法衰减
// （×0.999）防止数值发散，同时保持依赖。
//
// 同步语义的分层（由近及远，越远的层越贵、语义越弱）：
//
//   SIMD group 内（32 lane 锁步）：同步免费，语义全是通信——
//     simd_shuffle / simd_sum / simd_ballot / simd_prefix_sum，
//     一条指令完成，不需要任何等待原语。
//   threadgroup 内（多个 SIMD group）：不再锁步，须显式等待——
//     threadgroup_barrier + threadgroup shared memory。
//   整个 grid（跨 threadgroup）：Metal 没有 grid 级 barrier，
//     只剩 device 内存 atomic（用互斥代替集合通信），或拆成多个
//     dispatch（command buffer 的顺序即天然的全网格 barrier）。
//   主机 ↔ 设备：command buffer 完成回调 / waitUntilCompleted。
//
// 本探针每层取一个代表：simd_sum（matvec 收尾归约所在层）、
// barrier（SIMD group 不够时的退路）、atomic 冲突（跨组唯一归约手段）。
//
// 编译（仓库根目录）：
//   clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
//     probes/week2/day3/1_mtl_sync_latency.mm -o /tmp/1_mtl_sync_latency
// 运行：
//   /tmp/1_mtl_sync_latency
//
// 怎么读输出：
//   每行一个语义：实测 ns/op、对照 ns/op、差值。差值即该原语的单次代价。
//   预期关系：simd_sum ≪ barrier ≪ atomic 冲突。若 simd_sum 与 barrier
//   接近，说明本机 SIMD group 归约没有专用便宜通路；若 atomic 反而便宜，
//     多半是 32 路冲突被硬件合并（某些 GPU 对同地址 atomicAdd 有聚合）。
//
// 本机实测输出（M4，2026-11-19）：
//
//   语义                 实测ns/op 对照ns/op 差值ns/op
//   simd_sum (32 lane)    25.64      13.37      12.27
//   barrier (64 线程)     77.76      12.68      65.08
//   atomic 冲突 (32 路)    4.29       0.40       3.89
//
//   怎么读这组数：
//   - simd_sum 差值 12.3 ns vs barrier 差值 65.1 ns，约 5 倍。方向支持
//     「lane 归约比 shared memory + barrier 便宜」，matvec 收尾该用
//     simd_sum 的结论在本机成立。
//   - atomic 差值 3.9 ns/op 反而最低，与「atomic 冲突最贵」的朴素预期
//     相反。注意口径：atomic 行按 iters × 32 摊销（32 路并发各记一
//     op），而硬件对同地址 atomicAdd 大概率有聚合/合并，32 次冲突加法
//     实际串行代价远低于 32 × 单次原子延迟；另外它的对照只有 0.40 ns
//     （LCG 循环比浮点链便宜得多），链本身也短。这行的正确读法是
//     「同地址 atomicAdd 的聚合吞吐约每 4 ns 一个」，不是「atomic 比
//     simd_sum 便宜」——simd_sum 一行测的是含广播回喂的完整归约。
//   - 反常记录：对照组没有淹没原语（三行对照都 ≤ 实测的 53%），三档
//     差值都可作原语代价的点估计，不只是下界。但 atomic 档因摊销口径
//     不同，与前两档不直接可比。
//   - 调试记录：初版两条整数对照（+= 1）被 Metal 编译器折成闭式整条
//     消掉（对照 0.00 ns），改成 LCG 递推后循环才留在计时里；这是
//     写空链对照时最容易踩的坑——对照组为 0 不是机器快，是循环没了。

#import <Metal/Metal.h>
#include <cstdio>
#include <cstdint>

static NSString *kSrc = @R"(
#include <metal_stdlib>
using namespace metal;

// ---- simd_sum 链：一个 SIMD group，结果回喂成下一轮输入 ----
kernel void simd_chain(device float *out [[buffer(0)]],
                       constant uint &iters [[buffer(1)]],
                       uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;  // 链由 lane 0 记账，但全组都得执行 simd_sum
  float prev = 1.0f;
  float local = float(tid) * 1e-6f;
  for (uint k = 0; k < iters; k++) prev = simd_sum(local + prev) * 0.999f;
  out[0] = prev;
}
// 上面的 tid != 0 会把 lane 1..31 拦在循环外，simd_sum 就凑不齐 32 个
// 参与者。正确写法是全组都进循环，只让 lane 0 写结果：
kernel void simd_chain_all(device float *out [[buffer(0)]],
                           constant uint &iters [[buffer(1)]],
                           uint tid [[thread_position_in_grid]]) {
  float prev = 1.0f;
  float local = float(tid) * 1e-6f;
  for (uint k = 0; k < iters; k++) prev = simd_sum(local + prev) * 0.999f;
  // simd_sum(...)：32 个 lane 同时执行这一条，每个交出自己的值，硬件把 32 份加起来，把同一个总和发回每个 lane
  if (tid == 0) out[0] = prev;
}
// 对照：同样的循环，归约换成本地加法（无 lane 间通信）。
kernel void ctrl_simd(device float *out [[buffer(0)]],
                      constant uint &iters [[buffer(1)]],
                      uint tid [[thread_position_in_grid]]) {
  float prev = 1.0f;
  float local = float(tid) * 1e-6f;
  for (uint k = 0; k < iters; k++) prev = (local + prev) * 0.999f;
  // 第 k+1 轮的 simd_sum 必须等第 k 轮的 simd_sum 彻底完成——1M 次归约被串成一条依赖链，总时间 ÷ 步数 = 单次归约延迟。
  if (tid == 0) out[0] = prev;
  // 对照组把 simd_sum(local + prev) 换成 (local + prev)：循环结构、回喂依赖一模一样，唯一去掉的就是跨 lane 通信那一步。实测 25.6 − 对照 13.4 = 12.2 ns，就是「让 32 份私有值变成一份全组共享值」这一个动作的价格。
}

// ---- barrier 链：64 线程，每轮一次全组集合 ----
kernel void barrier_chain(device uint *out [[buffer(0)]],
                          constant uint &iters [[buffer(1)]],
                          uint tid [[thread_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint shared[64];
  shared[lane] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint k = 0; k < iters; k++) {
    shared[lane] += 1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) out[0] = shared[0];
}
// 对照：同样的共享写循环，去掉 barrier。累加用 LCG 递推而非 += 1：
// 编译器会把仿射递推折成闭式（shared[lane] = iters）整条消掉循环，
// LCG 没有可综合的闭式，循环开销才留在计时里。
kernel void ctrl_barrier(device uint *out [[buffer(0)]],
                         constant uint &iters [[buffer(1)]],
                         uint tid [[thread_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
  threadgroup uint shared[64];
  shared[lane] = 0;
  for (uint k = 0; k < iters; k++)
    shared[lane] = shared[lane] * 1664525u + 1013904223u;
  if (tid == 0) out[0] = shared[0];
}

// ---- atomic 链：32 个 lane 对同一地址串行冲突 ----
kernel void atomic_chain(device atomic_uint *ctr [[buffer(0)]],
                         constant uint &iters [[buffer(1)]],
                         uint tid [[thread_position_in_grid]]) {
  uint acc = 0;
  for (uint k = 0; k < iters; k++)
    acc += atomic_fetch_add_explicit(ctr, 1u, memory_order_relaxed);
  // acc 只是防死代码；真正被测的是 32 路冲突的串行化。
  if (acc == 0xFFFFFFFFu) atomic_store_explicit(ctr + 1, acc, memory_order_relaxed);
}
// 对照：同样的循环，atomic 换成本地加法。同样用 LCG 防闭式折叠——
// 初版 acc += 1u 被编译器算成 acc = iters，循环整个消失，对照测出 0 ns。
kernel void ctrl_atomic(device uint *out [[buffer(0)]],
                        constant uint &iters [[buffer(1)]],
                        uint tid [[thread_position_in_grid]]) {
  uint acc = 0;
  for (uint k = 0; k < iters; k++) acc = acc * 1664525u + 1013904223u;
  if (tid == 0) out[0] = acc;
}
)";

static double run(id<MTLComputePipelineState> ps, id<MTLCommandQueue> q,
                  id<MTLBuffer> buf, id<MTLBuffer> itersBuf, uint32_t threads) {
  double ts[3];
  for (int r = 0; r < 3; r++) {
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:ps];
    [enc setBuffer:buf offset:0 atIndex:0];
    [enc setBuffer:itersBuf offset:0 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(threads, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    ts[r] = cb.GPUEndTime - cb.GPUStartTime;
  }
  return ts[0] > ts[1] ? (ts[1] > ts[2] ? ts[1] : ts[2])
                       : (ts[0] > ts[2] ? ts[0] : ts[2]);
}

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no Metal device\n"); return 1; }
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kSrc options:nil error:&err];
    if (!lib) { printf("lib: %s\n", [[err description] UTF8String]); return 1; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const uint32_t iters = 1u << 20;  // 1M 步
    id<MTLBuffer> buf =
        [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
    id<MTLBuffer> itersBuf =
        [dev newBufferWithBytes:&iters length:4
                        options:MTLResourceStorageModeShared];

    struct Case {
      const char *name;
      const char *kernel;
      const char *ctrl;
      uint32_t threads;
      double ops_mult;  // 每轮迭代的原语次数（atomic 链是 32 路并发）
    };
    Case cases[] = {
        {"simd_sum (32 lane)", "simd_chain_all", "ctrl_simd", 32, 1.0},
        {"barrier (64 线程)", "barrier_chain", "ctrl_barrier", 64, 1.0},
        {"atomic 冲突 (32 路)", "atomic_chain", "ctrl_atomic", 32, 32.0},
    };

    printf("%-22s %10s %10s %10s\n", "语义", "实测ns/op", "对照ns/op", "差值ns/op");
    for (auto &c : cases) {
      id<MTLFunction> fn = [lib newFunctionWithName:@(c.kernel)];
      id<MTLFunction> fc = [lib newFunctionWithName:@(c.ctrl)];
      id<MTLComputePipelineState> ps =
          [dev newComputePipelineStateWithFunction:fn error:&err];
      id<MTLComputePipelineState> pc =
          [dev newComputePipelineStateWithFunction:fc error:&err];
      if (!ps || !pc) { printf("ps: %s\n", [[err description] UTF8String]); return 1; }
      double t = run(ps, q, buf, itersBuf, c.threads);
      double tc = run(pc, q, buf, itersBuf, c.threads);
      double ns = t * 1e9 / (iters * c.ops_mult);
      double nsc = tc * 1e9 / (iters * c.ops_mult);
      printf("%-22s %10.2f %10.2f %10.2f\n", c.name, ns, nsc, ns - nsc);
    }
  }
  return 0;
}
