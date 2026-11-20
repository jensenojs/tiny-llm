# Week 2 Day 3 — GPU capture 采集清单

采集日期：2026-11-20（CST）。采集者：后台 evidence 子 agent，只采集与记录，不做 GUI replay、不读源码当理由、不改任何已有文件。

## 表

所有 trace 均为同一次 workload：`phase=decode`、`tokens=4`、`prefill_logits=last`、`model=qwen3-0.6b`（resolved `Qwen/Qwen3-0.6B-MLX-4bit`）、git HEAD `3341e5f38675cc096c1a3cb8fdd7478e3a9fb1dc`（source tree `3b563ab85e98b2e8d771c856cbf81301f5173e8c`，`tracked_dirty=true`）。软件栈：`mlx 0.32.4` / `mlx_lm 0.31.3` / `python 3.10.18`。host.device：`applegpu_g16g` / `Apple M4` / `arm64` / `macOS-27.2.1-arm64-arm-64bit`。

文件数与字节数取自各 `meta.json` 的 `trace_package` 字段（`files` / `bytes`，只数普通文件，不含 63–67 个 GPU 资源别名 symlink）。

| 变体 | solution | checkpoint | 目录 | 结果 | 文件数 | 总字节数 | checkpoint features |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dense bf16（量化前） | `tiny_llm` | `kv-cache` | `captures/kv-cache-dense/` | 成功 EXIT=0 | 895 | 1,901,189,675 (≈1.77 GiB) | 全部关闭（dense bf16 路径） |
| packed weights | `tiny_llm` | `packed-weights` | `capture-v2/`（复用，未重抓） | 已有产物（主 agent 此前采集） | 645 | 681,287,083 (≈0.63 GiB) | `quantized_weights=True` |
| quantized matvec | `tiny_llm` | `quantized-matvec` | `captures/quantized-matvec-current/` | 成功 EXIT=0 | 645 | 681,082,926 (≈0.63 GiB) | `quantized_weights=True`, `simdgroup_matvec=True` |
| 参考实现 packed | `tiny_llm_ref` | `packed-weights` | `captures/ref-packed-weights/` | 成功 EXIT=0 | 610 | 646,216,195 (≈0.60 GiB) | `quantized_weights=True`（ref 黑盒，仅按 checkpoint 规格记录） |
| 参考实现 matvec | `tiny_llm_ref` | `quantized-matvec` | `captures/ref-quantized-matvec/` | 成功 EXIT=0 | 611 | 647,190,293 (≈0.60 GiB) | `quantized_weights=True`, `simdgroup_matvec=True`（ref 黑盒，仅按 checkpoint 规格记录） |

`checkpoint features` 的规格来自 `src/tiny_llm/qwen3_week2.py` 的 `WEEK2_CHECKPOINT_FEATURES`（learner）与 `src/tiny_llm_ref/qwen3_week2.py` 同名表（ref 表多三个字段 `native_online_decode` / `fused_qk_norm_rope4` / `decode_submit18`，本清单涉及的 `packed-weights`、`quantized-matvec` 三个字段均为 `False`）。ref 实现当黑盒处理，这里只记录它的 checkpoint 规格，不引用其源码解释性能差异。

## 每变体说明

### dense bf16（kv-cache 之前）—— `captures/kv-cache-dense/`

命令：

```
MTL_CAPTURE_ENABLED=1 pdm run capture-week2 --solution tiny_llm --model qwen3-0.6b --checkpoint kv-cache --phase decode --tokens 4 --prefill-logits last --trace captures/kv-cache-dense/trace.gputrace --metadata captures/kv-cache-dense/meta.json --manifest captures/kv-cache-dense/manifest.json
```

结果：成功，`run.log` 末尾 `EXIT=0`。`meta.json` 关键字段：`solution=tiny_llm`、`checkpoint=kv-cache`、`phase=decode`、`tokens=4`、`prefill_logits=last`、`workload.cache_capacity=null`；`solution/commit/source` 同上表；`host.device`、`software` 同上表。`trace_package`：`files=895`、`bytes=1,901,189,675`。这是量化前的 dense bf16 路径——`WEEK2_CHECKPOINT_FEATURES["kv-cache"]` 八个开关全为 `False`，权重在装配时被 `dequantize_linear` 展开成 dense bf16，前向走普通 `linear`。

### packed weights——`capture-v2/`（复用）

复用主 agent 已捕获的 trace，未重抓。命令（历史，供对照）：

```
MTL_CAPTURE_ENABLED=1 pdm run capture-week2 --solution tiny_llm --model qwen3-0.6b --checkpoint packed-weights --phase decode --tokens 4 --prefill-logits last --trace capture-v2/trace.gputrace --metadata capture-v2/meta.json --manifest capture-v2/manifest.json
```

`meta.json` 关键字段：`solution=tiny_llm`、`checkpoint=packed-weights`、`phase=decode`、`tokens=4`、`prefill_logits=last`、`workload.cache_capacity=4`；commit/tree/host/software 同上表。`trace_package`：`files=645`、`bytes=681,287,083`、`manifest_sha256=94d3618ae630ebbe113d8caf71fc56f4301cfb9aaee79893e2539da38fead6dd`。features：`quantized_weights=True`，其余关闭。

### quantized matvec——`captures/quantized-matvec-current/`

命令：

```
MTL_CAPTURE_ENABLED=1 pdm run capture-week2 --solution tiny_llm --model qwen3-0.6b --checkpoint quantized-matvec --phase decode --tokens 4 --prefill-logits last --trace captures/quantized-matvec-current/trace.gputrace --metadata captures/quantized-matvec-current/meta.json --manifest captures/quantized-matvec-current/manifest.json
```

结果：成功，`run.log` 末尾 `EXIT=0`。`meta.json` 关键字段：`solution=tiny_llm`、`checkpoint=quantized-matvec`、`phase=decode`、`tokens=4`、`prefill_logits=last`、`workload.cache_capacity=4`；commit/tree/host/software 同上表。`trace_package`：`files=645`、`bytes=681,082,926`、`manifest_sha256=7d2091e8f1d817c70482bf88d405abb8c574d54d86f7edff7228563428f925f9`。features：`quantized_weights=True` + `simdgroup_matvec=True`（这是 Day 3 的主角 kernel）。

### 参考实现 packed——`captures/ref-packed-weights/`

命令：

```
MTL_CAPTURE_ENABLED=1 pdm run capture-week2 --solution tiny_llm_ref --model qwen3-0.6b --checkpoint packed-weights --phase decode --tokens 4 --prefill-logits last --trace captures/ref-packed-weights/trace.gputrace --metadata captures/ref-packed-weights/meta.json --manifest captures/ref-packed-weights/manifest.json
```

结果：成功，`run.log` 末尾 `EXIT=0`（该 checkpoint 在 ref 上可用）。`meta.json` 关键字段：`solution=tiny_llm_ref`、`checkpoint=packed-weights`、`phase=decode`、`tokens=4`、`prefill_logits=last`、`workload.cache_capacity=4`；commit/tree/host/software 同上表。`trace_package`：`files=610`、`bytes=646,216,195`、`manifest_sha256=6d31f9fb853352b32ce3ca18f0b63a0fd03f7053f17a530bac12a80816de058c`。规格：ref 的 `packed-weights` 同为 `quantized_weights=True`。

### 参考实现 matvec——`captures/ref-quantized-matvec/`

命令：

```
MTL_CAPTURE_ENABLED=1 pdm run capture-week2 --solution tiny_llm_ref --model qwen3-0.6b --checkpoint quantized-matvec --phase decode --tokens 4 --prefill-logits last --trace captures/ref-quantized-matvec/trace.gputrace --metadata captures/ref-quantized-matvec/meta.json --manifest captures/ref-quantized-matvec/manifest.json
```

结果：成功，`run.log` 末尾 `EXIT=0`（该 checkpoint 在 ref 上可用，无需跳过）。`meta.json` 关键字段：`solution=tiny_llm_ref`、`checkpoint=quantized-matvec`、`phase=decode`、`tokens=4`、`prefill_logits=last`、`workload.cache_capacity=4`；commit/tree/host/software 同上表。`trace_package`：`files=611`、`bytes=647,190,293`、`manifest_sha256=e68ba1e0cccc69bc1786df8a40e51f98195b9baec716881cf309c3409cdf61c6`。规格：ref 的 `quantized-matvec` 同为 `quantized_weights=True` + `simdgroup_matvec=True`。

## MLX / Python 解包基线

`capture-week2` 没有 `--solution mlx`，也没有专门的 Python-unpack checkpoint；合法 `--solution` 只有 `tiny_llm` 与 `tiny_llm_ref`，合法 checkpoint 见 `pdm run capture-week2 --help`。因此**没有硬造**这类变体。如实记录：**MLX 与 Python 解包基线无法用此命令直接捕获，需要 Instruments 对整个进程做 Metal System Trace，本次未做。**

## 事实边界

- 这批 capture 都是普通 capture：逐目录检查，`capture-v2/` 与四份新 trace 内均**没有** `*.gpuprofiler_raw/streamData`，因此逐行 source-cost 解码在本次产物上跑不了（需要 profiler 型 trace 才有 streamData）。
- 本次未做 GUI replay。Summary 的 GPU Time 与各 counter 读数**不采集**，留给主 agent 与用户在 GUI（Instruments / Xcode GPU Debugger）中读取。
- 文件数口径：表格用 `meta.json.trace_package.files`（普通文件数，与 manifest.json 行数一致）。若用 `os.walk` 连 symlink 一起数，会多出 63–67 个 GPU 资源别名 link（例如 `capture-v2/` 为 647 普通文件 + 67 symlink，字节数含 symlink 文本长度；实际占用以普通文件为准）。
- 异常：`kv-cache` dense bf16 路径的 trace 明显更大（895 文件 / ≈1.90 GB，约为 packed 路径的 2.8 倍）——dense bf16 权重未打包，buffer 数量与数据量都更大，符合权重形态预期，非采集失败。

## 磁盘占用

采集前 `df -h .`：可用 49Gi。采集后：可用 45Gi（占用 4Gi，量级吻合）。

按 `os.walk` 全量（含 symlink）计算，五份 trace 目录合计 **7,599,338,961 字节 ≈ 7.077 GiB**：

- `capture-v2/`：1,344,533,251 B（≈1.252 GiB，已存在，非本次新增）
- `captures/kv-cache-dense/`：2,472,706,643 B（≈2.303 GiB）
- `captures/quantized-matvec-current/`：1,344,329,552 B（≈1.252 GiB）
- `captures/ref-packed-weights/`：1,218,921,955 B（≈1.135 GiB）
- `captures/ref-quantized-matvec/`：1,218,847,560 B（≈1.135 GiB）

本次新建四份合计 **6,254,805,710 B ≈ 5.825 GiB**。
