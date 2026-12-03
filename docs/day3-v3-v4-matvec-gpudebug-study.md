# v3、v4 与 matvec 的四层 gpudebug 指标与跨规模对照研究

本文把三条 decode 路线放在同一套观测尺子下对照：`vanilla v3`（`16×64`，`m = tid.x` 竖切）、`vanilla v4`（`64×16`，`k = tid.x` 横切）以及 `matvec`（`quantized_matvec_x4_fast_w4a16_g128`，32 线程沿点积维 `N` 协作计算 1 个输出并用 `simd_sum` 归约）。

观测分两套口径互补。第一套是普通运行 GPU 时间戳跨 `K` 扫描（`probes/week2/day3/16_v3_v4_matvec_gpu_ts.mm`，原始输出在 `docs/evidence/day3-v3-v4-matvec-gpu-timestamps.txt`），在 `M = 1`、`N = 2560` 下从 `K = 1` 扫到 `K = 16384`，用来界定小 `K` 与大 `K` 两个区间的耗时规律。第二套是 `gpudebug` 四层硬件计数器快照（`K = 1024`、`N = 2560`、`M = 1`、60 次连续 dispatch，原始数据在 `docs/evidence/day3-gpudebug-v3-v4-matvec-k1024.json`），逐层核对 `timeline`、`commands/disp0/counters/compute_kernel` 与 `shaders/comp0`，检验 `v3 → v4` 指标变化的预测，并拆解 `v4` 与 `matvec` 在微架构资源占用上的差异。

## 普通运行 GPU 时间戳：关键路径与带宽的分界

在 `M = 1`、`N = 2560`、`batch20` 条件下，每档取 30 个样本的中位数（单位 µs），有效带宽按每输出 1360 B 量化权重换算：

| K | 权重体积 | `v3(16,64)` µs | `v4(64,16)` µs | `matvec(32,1)` µs | `v4` 有效带宽 | `matvec` 有效带宽 | `max\|mv - v4\|` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.3 KB | 37.6 | 34.2 | 4.2 | 0.0 GB/s | 0.3 GB/s | 0.000000 |
| 256 | 0.35 MB | 74.5 | 22.2 | 4.2 | 15.7 GB/s | 83.6 GB/s | 0.000000 |
| 1024 | 1.39 MB | 124.8 | 23.0 | 11.4 | 60.5 GB/s | 122.7 GB/s | 0.000244 |
| 4096 | 5.57 MB | 429.5 | 71.9 | 69.3 | 77.4 GB/s | 80.4 GB/s | 0.000488 |
| 16384 | 22.3 MB | 1556.7 | 314.8 | 275.7 | 70.8 GB/s | 80.8 GB/s | 0.001953 |

`v4` 与 `matvec` 沿 `K` 分成两个区间。小 `K`（`K ≤ 1024`）由**关键路径 $D$ 与在途并发**主导，`matvec` 领先 2 倍到 5 倍。`K = 1` 直接量出单输出的串行路径：`v3` 与 `v4` 单线程串行跑完 `N = 2560` 步，$D$ 在 34 到 38 µs；`matvec` 把 `N = 2560` 拆给 32 条 lane 并行（每条 lane 走 80 步）再做 `simd_sum`，$D$ 压到 4.2 µs。到 `K = 256` 时，`v4` 只激活 `256 ÷ 32 = 8` 束 SIMD group，铺不满 10 个 GPU 核，停在 22.2 µs；`matvec` 派发 256 束满活 SIMD，维持在 4.2 µs。到 `K = 1024`（权重 1.39 MB，可留在 L2）时，`matvec` 跑出 122.7 GB/s（11.4 µs），是 `v4`（23.0 µs）的两倍。

大 `K`（`K ≥ 4096`）的工作集落出 L2，控制项切向**外部内存带宽**，两条路线的差距收敛到 4% 到 14%。`K = 4096` 时 `v4` 为 77.4 GB/s，接近 `matvec` 的 80.4 GB/s；`K = 16384` 时 `v4` 为 70.8 GB/s，`matvec` 为 80.8 GB/s，均贴近本机 DRAM 参考带宽（70 到 90 GB/s）。这一单算子差距与 0.6B 全模型 `projections` 归因回放吻合（`v4` 5.02 ms/tok 对 `matvec` 4.31 ms/tok，相差约 16%）。

时间戳把外部现象框定清楚了，但还留着两个需要硬件计数器作答的问题：`v3 → v4` 是否真的把 16 倍 SIMD 计费放大清零，以及在 `K = 1024` 上 `v4` 落后 `matvec` 一倍的微架构原因究竟落在哪一级资源。

## 重放口径校对与命令/静态级验证

三份 `gpudebug` trace 均采于 `K = 1024`、`N = 2560`、`M = 1`、60 次连续 dispatch：`v3` 来自已嵌入 profile 的 `capture-v3-k1024-dbg-x60b/trace.gputrace`，`v4` 与 `matvec` 于 2026-12-01 用 `gpudebug profile run --gpu-state default --exec serial` 同口径采集。读计数器前先核对 `/performance/timeline` 元信息：

| 元信息（`/performance/timeline`） | `v3 (16×64)` | `v4 (64×16)` | `matvec (32×1)` |
|---|---:|---:|---:|
| 重放 `GPU time`（60 次合计） | 2.6892 ms | 0.1987 ms | 0.2568 ms |
| 折合单次重放耗时 | 44.8 µs | 3.3 µs | 4.3 µs |
| 对比普通运行 GPU 时间戳（`K=1024`） | 124.8 µs | 23.0 µs | 11.4 µs |
| 采样核数（`Cores`） | 6 / 10 | 3 / 10 | 3 / 10 |
| `Profiled state` | default | default | default |

串行重放与普通运行在这里发生了**跨 kernel 排序反转**：重放里 `v4`（0.1987 ms）比 `matvec`（0.2568 ms）快 29%，而普通运行时间戳里 `matvec`（11.4 µs）反而是 `v4`（23.0 µs）的两倍快。两者不仅绝对耗时相差数倍，连快慢顺序也被重放环境翻转，原因是 `matvec` 单次派发 1024 个 32 线程组，在串行重放中触发了 84.98% 的 `compute_shader_launch_limiter`，而 `v4` 只有 5.09%。重放数据因此只用于读取硬件内部压力分布，跨实现排序必须以上一节的普通运行时间戳为准。

口径划清后，再对照命令级（L3）与静态编译级（L4）读数：

| 层级与指标 | `v3 (16×64)` | `v4 (64×16)` | `matvec (32×1)` |
|---|---:|---:|---:|
| L3 `kernel_invocations` | 16,384 | 16,384 | 32,768 |
| L3 `kernel_alu_instructions` | 100,505,600 | 5,063,680 | 4,315,200 |
| L3 `kernel_alu_float_instructions` | 78.26% | 77.66% | 63.91% |
| L3 `kernel_alu_integer_and_conditional` | 20.47% | 20.92% | 32.18% |
| L3 `kernel_alu_integer_and_complex` | 0.00% | 0.00% | 0.00% |
| L3 `kernel_alu_inefficiency` | 93.70% | 0.00% | 0.67% |
| L4 `Instructions`（静态机器指令） | 193 | 193 | 109 |
| L4 `ALU` / `FP32` / `Device loads` | 163 / 97 / 11 | 163 / 97 / 11 | 93 / 35 / 5 |
| L4 `Temp registers` / `Uniform registers` | 48 / 24 | 48 / 24 | 24 / 32 |
| L4 `Spilled bytes` / `Threadgroup memory` | 0 / 0 | 0 / 0 | 0 / 0 |

`v3` 与 `v4` 的 L4 编译产物逐项一致（同为 193 条静态指令、48 个临时寄存器、0 字节溢出），唯一变量是线程坐标绑定。L3 上 `kernel_alu_inefficiency` 从 93.70% 直接降到 0.00%，已发射 ALU 总指令数从 100.5 M 降到 5.06 M（降幅 19.8 倍），验证了 16 倍 SIMD 稀疏屏蔽及其余空束开销的消除。

`v4` 与 `matvec` 在 L4 上已经拉开结构差别。`matvec` 每线程只循环 80 步，静态指令（109 对 193）和临时寄存器（24 对 48）均缩减约一半；总派发线程数翻倍到 32,768（1024 输出 × 32 lane），已发射 ALU 总数略低（4.32 M 对 5.06 M），但因引入 lane 间归约与分段索引，整数条件指令占比高于 `v4`（32.18% 对 20.92%）。不过，ALU 总量只差 15%，远不足以解释 `K = 1024` 上普通运行两倍的耗时差距，答案要到时间线级的带宽与并发水位里找。

## 时间线级微架构分化与观测边界

| 指标（`/performance/timeline/counters`） | `v3 (16×64)` | `v4 (64×16)` | `matvec (32×1)` |
|---|---:|---:|---:|
| `active_cores`（%） | 98 | 100 | 100 |
| `kernel_occupancy` | 26.28% | 25.52% | 85.78% |
| `occupancy_manager_target` | 30.31% | 85.38% | 96.02% |
| `total_simd_groups_inflight`（束/核） | 25 | 25 | 82 |
| `l1_eviction_rate` | 0.00 | 0.00 | 0.00 |
| `compute_shader_launch_limiter` | 88.17% | 5.09% | 84.98% |
| `instruction_throughput` Limiter / Util | 94.15% / 27.08% | 75.52% / 23.04% | 72.14% / 25.87% |
| `f32` Limiter / Util | 87.93% / 65.86% | 73.47% / 55.28% | 67.03% / 47.83% |
| `integer_and_complex` Limiter / Util | 46.43% / 33.13% | 38.41% / 27.89% | 49.59% / 36.25% |
| `integer_and_conditional` Limiter / Util | 20.53% / 17.23% | 17.99% / 15.18% | 30.59% / 23.96% |
| `address_generation` Limiter / Util | 15.25% / 13.05% | 16.75% / 11.05% | 19.74% / 17.30% |
| `control_flow` Limiter / Util | 2.83% / 2.13% | 3.18% / 2.21% | 10.04% / 4.91% |
| `l1_cache` Limiter / Util | 3.72% / 3.72% | 14.72% / 14.72% | 17.20% / 17.20% |
| `l1_read_bandwidth`（GiB/s） | 28.64 | 161.08 | 430.10 |
| `l1_total_residency` / `l1_buffer_residency` | 55.31% / 53.29% | 61.04% / 60.47% | 37.25% / 36.77% |
| `last_level_cache` Limiter / Util | 2.36% / 2.36% | 33.29% / 32.86% | 22.02% / 21.95% |
| `last_level_cache_bandwidth`（GB/s） | 11.88 | 165.48 | 110.59 |
| `gpu_bandwidth`（外部内存，GiB/s） | 2.65 | 7.57 | 5.98 |

时间线级读数解释了两个表面意外，也把 `v4` 与 `matvec` 的资源形态完全分开。

第一，`K = 1024` 下 `v4` 的 `f32_limiter` 仍停在 73.47%，并未降到先前按 DRAM 带宽估算的 30% 左右。原因在访存带宽列里：1.39 MB 的权重在 60 次连续 dispatch 中全部命中 L2，外部内存 `gpu_bandwidth` 只有 7.57 GiB/s，而 `last_level_cache_bandwidth` 从 `v3` 的 11.88 GB/s 升到 165.48 GB/s（14 倍，`last_level_cache_limiter` 同步升到 33.29%）。L2 供给速率比 DRAM 高出一倍以上，足以继续把 F32 管线喂到七成以上压力；先前「F32 回落至约三成」的预测依赖工作集落出 L2、受限于 70 到 90 GB/s 的 DRAM 带宽（`K = 16384`）。工作集是否留在 L2，直接改变了主动服务资源的相对主次。

第二，`v4` 在 `K = 1024` 上落后 `matvec` 一倍，根源在并发水位与 L1 吞吐。`v4` 的 `occupancy_manager_target` 从 `v3` 的 30.31% 升至 85.38%，说明硬件节流器已放行，但实测 `kernel_occupancy` 仍只有 25.52%（每核 25 束在飞），因为 `v4(64,16)` 单次 dispatch 只生成 16 个 Threadgroup、32 束干活 SIMD，并行供给本身铺不满核心，48 个临时寄存器也收紧了单核驻留上限。`matvec` 单次派发 1024 束满活 SIMD 且寄存器减半至 24，`kernel_occupancy` 达到 85.78%（每核 82 束在飞）。叠加访存方式差异（`v4` 同束共享 `m`，最内层 `a` 走标量广播；`matvec` 同束 32 lane 沿 `N` 连续读取不同的 `a` 与 `b` 元素），`matvec` 的 `l1_read_bandwidth` 达到 430.10 GiB/s，是 `v4`（161.08 GiB/s）的 2.7 倍。

第三，`compute_shader_launch_limiter` 在 `v3`（88.17%）与 `matvec`（84.98%）上同时处于高位，诱因却相反。`v3` 是慢执行的 8192 束稀疏 SIMD 长期占核形成下游反压，因此 `v4` 沿用同尺寸网格、只把循环执行量削减 16 倍后，该指标就落回 5.09%；`matvec` 则是单次派发 1024 个极小 Threadgroup（60 次共 61,440 组）把发射端本身推高。单看这一个百分比不能区分上游发射瓶颈与下游执行反压，必须结合组尺寸及 L3/L1 指标交叉核对。

这套 `gpudebug` 计数器全部测于 `K = 1024`（L2 常驻区间），构成本研究的观测边界。大 `K = 16384`（DRAM 主导区间）下 `v4` 与 `matvec` 的四层计数器尚未另抓 trace，因此 `v4` 在 DRAM 受限条件下 `f32_limiter` 的实测回落幅度，以及 `K = 16384` 上 70.8 GB/s 对 80.8 GB/s 约 14% 尾差的微架构归因，仍属待实测项。
