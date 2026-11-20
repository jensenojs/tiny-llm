# Week 2 Day 3 — 探针复跑原始输出

采集日期：2026-11-20（CST）。机器：Apple M4 / macOS 27.2.1 / arm64 / Apple Silicon（uname `Darwin bogon 27.2.0 ... RELEASE_ARM64_T8132`）。仓库 Python `.venv` 为 3.10.18，MLX 0.32.4。git HEAD `3341e5f38675cc096c1a3cb8fdd7478e3a9fb1dc`。本次只复跑、记录，未改任何探针代码。

四个 C++ 探针均用注释头给出的命令编译，产物放 `/tmp`，未放入仓库。五个探针全部编译/运行成功（EXIT=0），无失败项。下面每个探针给出确切命令与完整原始输出，未截断。

## `probes/week2/day2/6_mtl_latency_chase.mm`

编译命令（仓库根目录）：

```
clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation probes/week2/day2/6_mtl_latency_chase.mm -o /tmp/6_mtl_latency_chase
```

编译输出：无（EXIT=0）。运行命令：

```
/tmp/6_mtl_latency_chase
```

完整原始输出（EXIT=0）：

```
32 KB  (L1 量级)     44.57 ns/步   (总时长 46.7 ms, 1048576 步)
1 MB   (L2 量级)    105.36 ns/步   (总时长 110.5 ms, 1048576 步)
256 MB (DRAM 档)     315.15 ns/步   (总时长 330.5 ms, 1048576 步)
```

## `probes/week2/day3/1_mtl_sync_latency.mm`

编译命令：

```
clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation probes/week2/day3/1_mtl_sync_latency.mm -o /tmp/1_mtl_sync_latency
```

编译输出：无（EXIT=0）。运行命令：

```
/tmp/1_mtl_sync_latency
```

完整原始输出（EXIT=0）：

```
语义                 实测ns/op 对照ns/op 差值ns/op
simd_sum (32 lane)          25.46      13.32      12.14
barrier (64 线程)         78.18      12.75      65.44
atomic 冲突 (32 路)       4.26       0.40       3.86
```

## `probes/week2/day3/2_mtl_cache_line_stride.mm`

编译命令：

```
clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation probes/week2/day3/2_mtl_cache_line_stride.mm -o /tmp/2_mtl_cache_line_stride
```

编译输出：无（EXIT=0）。运行命令：

```
/tmp/2_mtl_cache_line_stride
```

完整原始输出（EXIT=0）：

```
stride(B)  stride(words)  effective_BW(GB/s)
4          1              75.14
8          2              45.14
16         4              22.67
32         8              11.34
64         16             5.69
128        32             6.09
256        64             7.00
512        128            9.49
1024       256            10.57
2048       512            16.49
4096       1024           64.52
```

## `probes/week2/day3/3_mtl_l1_residency.mm`

编译命令：

```
clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation probes/week2/day3/3_mtl_l1_residency.mm -o /tmp/3_mtl_l1_residency
```

编译输出：无（EXIT=0）。运行命令：

```
/tmp/3_mtl_l1_residency
```

完整原始输出（EXIT=0）：

```
ws    flush  mode  time_us   cont/jump
32KB  0      jump  28.7     1.000
32KB  0      cont  30.4     1.060
32KB  512    jump  41092.1  1.000
32KB  512    cont  30804.0  0.750
1MB   0      jump  28.4     1.000
1MB   0      cont  26.4     0.930
1MB   512    jump  32156.9  1.000
1MB   512    cont  32626.0  1.015
8MB   0      jump  98.6     1.000
8MB   0      cont  84.4     0.856
8MB   512    jump  31628.1  1.000
8MB   512    cont  31409.6  0.993
```

## `probes/week2/day3/4_vanilla_vs_matvec.py`

运行命令（仓库根目录，按注释头给出的跑法）：

```
PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/4_vanilla_vs_matvec.py
```

完整原始输出（EXIT=0）：

```
decode 形状 (M=1), 不同输出维度 K:
decode                   M=1   K=512   vanilla=   0.579 ms  matvec=   0.201 ms  speedup= 2.87x  max_abs_err=0.000
decode                   M=1   K=1024  vanilla=   0.878 ms  matvec=   0.218 ms  speedup= 4.03x  max_abs_err=0.000
decode                   M=1   K=2048  vanilla=   1.414 ms  matvec=   0.256 ms  speedup= 5.52x  max_abs_err=0.000
decode                   M=1   K=4096  vanilla=   2.306 ms  matvec=   0.299 ms  speedup= 7.71x  max_abs_err=0.000

M 边界 (matvec 只支持 M<=8):
small-M                  M=2   K=2048  vanilla=   1.426 ms  matvec=   0.273 ms  speedup= 5.22x  max_abs_err=0.000
small-M                  M=4   K=2048  vanilla=   1.396 ms  matvec=   0.314 ms  speedup= 4.44x  max_abs_err=0.016
small-M                  M=8   K=2048  vanilla=   1.400 ms  matvec=   0.383 ms  speedup= 3.66x  max_abs_err=0.008
```

## 复跑状态汇总

| 探针 | 编译 | 运行 | 说明 |
| --- | --- | --- | --- |
| `6_mtl_latency_chase.mm` | 成功 | 成功 EXIT=0 | 三档延迟台阶 44.57 / 105.36 / 315.15 ns |
| `1_mtl_sync_latency.mm` | 成功 | 成功 EXIT=0 | simd_sum/barrier/atomic 差值 12.14 / 65.44 / 3.86 ns |
| `2_mtl_cache_line_stride.mm` | 成功 | 成功 EXIT=0 | stride=4B 峰值 75.14 GB/s，之后减半至 5.69 |
| `3_mtl_l1_residency.mm` | 成功 | 成功 EXIT=0 | cont/jump 多数 ≤1，8MB+512 冲刷时 0.993 |
| `4_vanilla_vs_matvec.py` | 不适用 | 成功 EXIT=0 | speedup 2.87x–7.71x；M=4/8 出现 0.016/0.008 误差 |

与源码注释头里的历史实测相比，量级一致但数值有漂移（例如 `4_vanilla_vs_matvec.py` 历史 5.34x–7.87x、本次 2.87x–7.71x；`3_mtl_l1_residency.mm` 历史数据为不同旋钮设计，本次按当前源码输出）。这里只记录本次实测原文，归因留给主 agent 与用户。
