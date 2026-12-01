# vanilla 两版 kernel 的 counter 与静态统计

数据来源是两份单 kernel 采样 trace，都是 K=1024、N=2560、60 次 dispatch、带调试行表。第 1 版采于 2026-11-22（`capture-vanilla-k1024-dbg-x60/`），第 2 版采于 2026-11-23（`capture-vanilla-rewrite-k1024-dbg-x60/`）。两个目录在 `.gitignore` 里，按 `docs/day3-kernel-deep-dive.md`「单 kernel 采样剖析：工具链怎么走通」的命令重建。

读数范围是整段时间线，包含 dispatch 之间的空档，采样只覆盖部分核。

## 时间线 counter

| counter | 第 1 版 | 第 2 版 |
|---|---|---|
| active_cores | 98 | 99 |
| kernel_occupancy / total_occupancy | 93.94% | 27.24% |
| occupancy_manager_target | 99.96% | 30.61% |
| compute_shader_launch_limiter | 89.09% | 88.87% |
| instruction_throughput_limiter | 77.32% | 95.59% |
| instruction_throughput_utilization | 22.12% | 17.06% |
| alu_utilization | 30.26% | 31.37% |
| f32_limiter / f32_utilization | 18.30% / 9.31% | 31.71% / 27.84% |
| integer_and_conditional_limiter / utilization | 40.93% / 32.59% | 10.99% / 10.49% |
| control_flow_limiter / utilization | 16.10% / 9.32% | 1.75% / 1.35% |
| address_generation_limiter / utilization | 40.38% / 37.23% | 8.76% / 8.28% |
| integer_and_complex_limiter / utilization | 56.93% / 37.24% | 96.17% / 48.84% |
| gpu_bandwidth | 0.38 GiB/s | 0.60 GiB/s |
| gpu_read_bandwidth / gpu_write_bandwidth | 0.11 / 0.27 GiB/s | 0.32 / 0.28 GiB/s |
| last_level_cache_limiter / utilization | 0.47% / 0.47% | 1.27% / 1.27% |
| mmu_limiter / utilization | 0.08% / 0.08% | 0.12% / 0.12% |
| texture_write_limiter / utilization | 0.00% / 0.00% | 0.00% / 0.00% |
| l1_eviction_rate | 无读数 | 0.00 |

时间线上共 41 个 counter，有读数的是 28 个。其余 13 个（F16、纹理读取与过滤、顶点与片元着色器相关）两版都没有读数。

## Apple 对几个 counter 的定义

`gpudebug ... -c 'info /performance/timeline/counters/<组>/<名字>'` 的输出原文（2026-11-24 读）：

- Occupancy Manager Target: The occupancy level which the occupancy throttler is attempting to achieve.
- Compute Shader Launch Limiter: The rate at which compute shader threads are launched into the shader cores or stalled launching by the shader core, normalized to the peak launch rate
- Instruction Throughput Limiter: Measures the time during which shader instructions are attempted to be processed as a percentage of peak shader execution pipeline performance. If the instruction throughput limiter is low, you can push more ALU and non-ALU instructions from the sub-blocks that are not fully limited. As an example if the instruction throughput limiter is less than 100%, but 100% F16 limited but less than 100% limited by F32, Integer and Complex or Integer and Conditional, then there is an opportunity to push ALU instructions from these ALU sub-blocks to execute in parallel
- Instruction Throughput Utilization: Measures the time during which shader instructions are processed as a percentage of peak shader execution pipeline performance
- Kernel Occupancy: Percentage of shader core resources that are occupied by the compute kernel
- GPU Bandwidth: Measures how much memory, in gigabytes per second, are read or written by the GPU to a memory external to the GPU (potentially device memory).

## 静态统计

`gpudebug --json --oneshot -t <trace>/trace.gputrace --timeout 300 -c 'profile load' -c 'info /performance/shaders/comp0'`：

| 静态量 | 第 1 版 | 第 2 版 |
|---|---|---|
| Instructions | 42 | 192 |
| ALU | 28 | 163 |
| Device loads | 4 | 11 |
| Branch | 3 | 4 |
| Temp registers | 13 | 42 |
| Uniform registers | 24 | 24 |
| Spilled bytes | 0 | 0 |
| Wait | 0 | 0 |

## 读 counter 的命令

zsh 里循环拼参数要用 `${=VAR}` 分词，否则整串当成一个词：

```sh
CG="active_cores occupancy occupancy_manager instruction_throughput shader_launch_limiter bandwidth alu f32 f16 integer_and_conditional control_flow address_generation integer_and_complex texture_read texture_filtering texture_read_cache texture_compression texture_write mmu last_level_cache"
ARGS=(-c 'profile load')
for g in ${=CG}; do ARGS+=(-c "go /performance/timeline/counters/$g"); done
for T in capture-vanilla-k1024-dbg-x60 capture-vanilla-rewrite-k1024-dbg-x60; do
  gpudebug --json --oneshot -t $T/trace.gputrace --timeout 600 "${ARGS[@]}" > "$TMPDIR/$T.counters.jsonl" 2>&1
done
```

每个 `go` 之后输出一行 JSON，`children` 里是这一组 counter 的名字和值。`info` 的路径要写全组和名字，不支持 `*`。
