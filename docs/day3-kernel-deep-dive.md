# Decode Matvec 内核深度分析

## 这份文档回答什么

Day 3 的 matvec kernel 落地后，端到端 decode 从 6.88 tok/s 涨到 56.23 tok/s。把它放到两个参照里就不够用了：MLX 在同款 0.6B 模型上是 167.91 tok/s，dense kernel 实测带宽 71.7 GB/s 换算下来还有数倍空间。

这份文档围绕三个问题展开：量化后的 vanilla kernel 为什么只有 3 GB/s；现在这个最简 matvec 离上限的差距在哪里；用什么观测能把差距的定位往前推一步。三个问题都在当前带宽分解模型下提出，模型本身会随观测更新，这里的结论也随模型一起改。

## 现状：数字和它们的来路

端到端（0.6B / 128 in / 129 out / prefill-logits=last，2 次中位，`week2-day3-matvec.json`）：

```
checkpoint              prefill tok/s   decode tok/s   peak MiB
2.2 Keep W4 packed         104.05          7.35          979
2.3 Decode matvec          106.39         56.23          979
MLX                       2917.62        167.91          587
```

归因（`week2-day3-attribution.json`，decode:128，12 次中位，四类耗时）：

```
               packed-weights          matvec
projections    109259 us (94.2%)        4310 us (40.7%)
attention         1408   (1.2%)         1025   (9.7%)
norm/pos/act      4893   (4.2%)         4838   (45.7%)
KV cache           417   (0.4%)          410   (3.9%)
```

对比 Day 2（matvec 还是空壳时）的同类数据：那时 `week2-quantized-matvec` 的 decode 是 6.88 tok/s，projections 占 94.1%。名字叫 quantized-matvec，跑的却是 vanilla——名字描述的是"本该用 matvec 的阶段"，数字反映当时实际派发的 kernel。

两个关键换算（2026-11-20 核对）：

- 每 token 投影读 316 MB 量化权重。MLX 侧反推：56 GB/s ÷ 178 tok/s ≈ 315 MB；vanilla 侧正算：105.3 ms × 3.0 GB/s ≈ 316 MB。两条独立路径吻合。
- 3.0 GB/s 是 316MB ÷ 105.3ms 除出来的**结果**，不是解释。它只是个标签，机制还没拆。

## 矛盾：理论的上界和实测差一个数量级

`docs/week2-bottleneck-ladder.md` 用 Little's law 算过：M=1 时 vanilla 只有 K=2048 个有效线程，每线程乐观假设一条 4B 加载在飞，在途约 8KB，除以 280ns DRAM 延迟得带宽上界约 29 GB/s。

实测是 3.0 GB/s。反推在途字节 = 3.0 GB/s × 280ns ≈ 840B，相当于约 210 条 4B 加载同时在飞——2048 个线程里平均每个只有 0.1 条在飞。

29 GB/s 的估算假设"每线程始终有加载在飞"，这是乐观上界。真正要解释的是：为什么实际在途只有 840B，比乐观假设的 8KB 少一个数量级。这 10 倍丢在哪，是本分析的起点。

把 29 和 3 都写成在途字节，十倍缺口有个更清楚的形状：上界假设 2048 条加载持续在飞（8 KB），实测反推约 210 条（840 B），2048 / 210 ≈ 10。

这里有个逻辑陷阱要先说清。210 这个数是用实测带宽反推的：3.0 GB/s × 280ns ≈ 840 B。它是带宽的另一种写法，不是独立测出来的。拿"在途只有 210 条"去解释"带宽为什么是 3"，把同一个事实说了两遍，构不成解释。

"线程槽只占 13%"这一项可以从缺口里去掉。29 GB/s 用的就是实际派发的 2048，15360 的整机容量从未进入这个数，13% 描述的是另一件事。

反推依赖两个前提，都还没核。反推用了 DRAM 的 280ns；加载若多数命中 L1（44ns）或 L2（106ns），用 280ns 去除会把在途字节高估，真实在飞的更少。反推还把 105.3ms 全当作搬运时间；分母里若混着等待与同步，除出来的在途速率就偏低，3.0 是摊薄后的假象。

真正独立于带宽的量是每线程的加载并发度。vanilla 的循环是 acc += a[n]*w[n]，acc 循环携带依赖；加载能否在上一批还在飞时就发出，决定每线程在途是接近一条还是远低于一条。上界假设的是一条，实际若远低于一条，十倍缺口就落在这里。这一项既没测，也无法从带宽反推得到。这一段的推理默认每一步都在等 DRAM 加载，2026-11-22 的扰动三显示数据装进缓存后每步仍是 230 ns，这个默认需要重新检验，见后文「vanilla 一步的代价」。

昨天 GUI 读到 packed 常态带宽约 3.8 GiB/s、偶发尖峰 31.5，形状上支持等待主导，counter 给不出在途加载数。十倍的定量归属仍悬着。

## 为什么列候选这个方法要放弃

上一版这里列了三个候选机制：并发不足、串行依赖链、访存利用率。问题出在列表这个方法本身。

候选是枚举，枚举天然不完备。列三个和列三十个在结构上没有区别，永远可以再添一个。更关键的是，三个候选共同声称"把一次访问切成几段、每段独立测，就能不依赖白盒地定位慢因"，这句话自相矛盾。切段本身就是白盒化：你得先断定慢发生在一次访问内部，再断定它能按那几段切开。这个断定来自一个已经建好的模型，它恰恰是需要被验证的东西，不能拿来当验证的前提。

## 问题形状的当前版本

当前模型把 decode 时间写成带宽分解：每 token 字节数 ÷ 有效带宽。量化把字节数降了 3.8 倍，时间反而涨了 3.9 倍，于是有效带宽成了要解释的量。Little's law 上界 29 GB/s 与实测 3.0 GB/s 之间的十倍缺口，是当前模型内部对不上的地方。

这个模型有一批前提，每一条都可能在某些输入下不成立：时间由 kernel 执行主导，dispatch 与同步等待可忽略；瓶颈在带宽侧而非算力或解包指令侧；316MB 字节数覆盖了全部实际搬运；一次访问的几个阶段可以分别归因。

## 调试是白盒化的过程

未知问题在被解决前不是白盒。调试做的正是把它逐层变成白盒：先用量级签名把候选空间劈成两半，再用控制变量确认责任方，必要时才下探到逐行代价。每打开一层都有成本，顺序是先用便宜的量（一次除法、一个上限估算）排除大面积，再付贵的成本（capture、逐行代价）打开细节。

这里有个真实的张力：白盒化永远逼近不了系统的全部。任何一层看清之后，它下面的抽象又变成新的黑盒。M4 的 cache 行宽度靠探针实测才从"通常 128B"的传言变成可信数字，simd_sum 的 12ns 同理。彻底白盒化做不到，可行的是在需要的那一层拿到足够支撑结论的证据，并对更下面一层保持未知的标记。

## 世界开放与局部收敛

调试面对的原因集合来自无法预先穷举的世界。任何工具清单和分层表只覆盖当前模型已经表达的原因；表里没有的，得先意识到模型缺一种结构，才谈得上去找。这一点决定了诊断的基本动作：面对一个待解释的现象，构造候选因果模型，再选最能区分这些模型的观测。工具的价值取决于它能排除什么、测量会改变什么、结果能支持什么决定。多取一组数据本身没有价值，能改变候选解释排序的数据才推动诊断。

开放性不妨碍局部收敛。每轮观测只要排除一个候选、缩小残差，或者证明当前模型缺一种结构，诊断就在前进。局部收敛有明确的终点条件：同一目标工作负载下正确性保持、所改机制按预测变化、端到端收益满足要求，并经过与效应大小相称的重复测量。换规模、版本或负载后，原有依据要重新检查。

## 判断一个观测工具什么时候到头

"工具分辨率不够"要落到一个能自己操作的检验上，否则只是一句感觉。检验的对象是区分力：一个观测还有没有用，看你能否说出"若机制甲成立它会怎样、若机制乙成立它会怎样"的差别。

三步。第一，列出当下还活着、彼此不同的候选机制。第二，对每个机制，推它在这一工具里应留下的读数图景。第三，比较：若所有机制给出同一幅图景，这个工具对它们没有区分力，继续翻读数不会改变任何判断；若有两幅不同图景，去看能分开它们的那条读数。

此前的 counter 对照走完了这个过程。Compute 排满、带宽贴底、驱逐为零、Limiter 高而 Utilization 低，把"时间在 dispatch 间隔""L1 带宽瓶颈""驱逐导致占用波动""解包指令饱和"逐一排除或压下。剩下的存活机制是等待，其中 DRAM 往返与 encoder 间 fence 同步在这一套整机聚合、1/10 采样的 counter 里都呈现为"ALU 低、带宽低、占用高"，同一幅图景。工具对这两者的区分力到此耗尽，这是"到头"的具体理由。它与读数高低无关，也与"GPU 终究是黑盒"无关，后者属于过度泛化：我们的探针测出了 DRAM 280ns。

到头之后的动作是换观测源或做干预。换观测源指向能区分剩余机制的量：每线程在途加载数、每个 fence 的等待时长。这两者 counter 里都没有，前者要靠受控实验让它显形，后者 Lite 模式没有记录。诊断靠这两类动作推进，继续读同一批 counter 不会前进。

## 这套设施擅长识别什么

区分力有大小，这套 counter 对一类瓶颈看得格外清楚：某个部件的 Limiter 与 Utilization 一起顶到接近 100%，其余部件都低，图上单独点亮那一个。这类称为资源饱和型。counter 元数据本身写了对应：L1 Cache Limiter 接近满而 DRAM 带宽低，瓶颈落在 L1 服务能力，通常是访存模式或 bank conflict；F32 或 Integer 的 Limiter 与 Utilization 同高，算力饱和；GPU Bandwidth 贴 roof 而 ALU 低，带宽受限。

这批对照里 dense 属于饱和型。它的 GPU Bandwidth 76.6445 GiB/s 贴着本机 DRAM 带宽（探针复跑约 75 GB/s），Instruction Throughput Utilization 在高位，图一眼就能定位满负荷的部件。packed 属于闲置型，ALU、带宽、驱逐率全低，没有一处顶满。

有效带宽对 roof 的比值可以事先预告这套设施会不会管用：比值接近 1，有部件正在饱和，counter 会点亮它；比值远小于 1，counter 给出一片低读数，究竟卡在 DRAM 往返、解包取数的串行依赖还是 encoder 间的 fence 等待，这些整机聚合的读数分不开，换观测源更省时间。

## 模型失效的信号与应对

如果候选都被验证而 3 GB/s 仍解释不了，正确反应是判定这个带宽分解模型失效，退回去重建问题形状。再找第四个候选于事无补。失效通常指向三种情况：测的口径错了（GPU 时间戳只算 kernel 执行，真慢在 dispatch 间隔或同步等待）；分解漏了整段（解包和乘加吃满 ALU，瓶颈在算力侧，带宽工具用错了）；有隐藏串行点让所有线程排队，量级签名看不见。

判别靠观测替代猜测。`mlx.metal.start_capture(path)` / `stop_capture()`（`mlx/core/metal.pyi:24-34`）产 `.gputrace`，Xcode GPU Debugger 能看到 kernel 时间线和 occupancy、memory throughput、ALU utilization 等计数器，直接回答时间落在 kernel 内部还是间隔、指 memory 还是 ALU。仓里对应的三个命令是 `capture-week2`、`reduce-week2-gpudebug`、`source-costs-week2`（`pyproject.toml:44-46`）。

2026-11-20 复核了这条链在本机的可用性，改了两处基础设施：

- `week2_source_costs.py` 的兼容性检查原本把 Python 版本和 macOS 版本字符串写死（3.12.13 / 27.0.1）。真正保证 ABI 一致的是两个 SHA（GTShaderProfiler 二进制 + 解码器源码），它们逐字节匹配审阅版。放宽版本标签、保留两个 SHA 与 arm64 检查后，`check_compatibility()` 在 Python 3.10.18 + macOS 27.2.1 + Xcode 27.2 上实测 PASS。
- `week2_gpudebug.py` 的 `package_manifest` 原本拒绝 symlink。Apple 把重复的 MTLBuffer 写成指向包内另一文件的别名，目标会被单独打包；跳过别名后 capture 正常完成。

用 `MTL_CAPTURE_ENABLED=1 pdm run capture-week2 ...` 造出的 trace（packed-weights / decode:4）已验证完整：645 个文件、manifest 与 metadata 齐全。这份普通 capture 里没有 `*.gpuprofiler_raw/streamData`，所以 `source-costs-week2` 的逐行代价在这份上跑不了；它只对已采样的 capture 生效，采样要在 Xcode 里做 GPU Profile。时间线和 counter 树可以直接用 Xcode 打开这份 trace 看。

## 一次 GUI 观测的实际结果

2026-11-20 用 Xcode 27.2 打开上面那份 trace、replay 后逐页读。截图嵌在下面，随时可点开对照正文。packed-vanilla（`capture-v2`，Lite）四张：

![Summary 页](evidence/day3-xcode-capture-overview.png)

![Performance > Overview 页](evidence/day3-xcode-shaders.png)

![Timeline > All Counters 页](evidence/day3-xcode-timeline-counters.png)

![Timeline 下滚：L1 Cache / MMU / Last Level Cache](evidence/day3-xcode-counters-cache.png)

这个观测台分五类读数，各自答不同的问题。Summary 给工作量规模，Overview 给时间的粗分布，Timeline 给资源维度的 counter，Dependencies 给命令间的结构，Memory 给静态占用。下面逐页解释。

**Summary 页**：Effective GPU Time 157.70 ms、Command Buffers 148、Compute Encoders 93、GPU Commands 2870、Profiler Mode Lite。它回答"这次抓了多大工作量"。一个关键除法：157.70ms / 2870 dispatch ≈ 55µs 一次，而 `docs/mlx-array-lifecycle.md` 实测单个 kernel 的 CPU 编码约 3.8µs。差一个数量级，时间主要在 GPU 侧，不在 CPU 发射。

**Performance > Overview 页**：Compute 轨道整段排满，Vertex / Fragment 是图形管线的东西，LLM 推理没有几何与像素，可忽略。Top Shaders 全是 `vs_/vv_/sv_` 的 elementwise 算子，Cost 全 0.00%；`v`/`s` 指 vector/scalar。这个 0.00% 是 Lite 模式不做逐 kernel 计时，读成"没有成本"是错的。Compute 排满说明时间落在 kernel 内部，dispatch 间隔不是主因。

**Performance > Timeline 页**：这一页有大量 counter，之前"Lite 没有 memory/ALU counter"的说法被这份截图直接推翻。Lite 缺的是逐 kernel 的成本排名，counter 轨道是齐的。读到的几条：

- Active Cores（% GPU Cores）：接近满，有周期性向下的尖峰。
- Occupancy（% Shader Core Resources）：黄绿交替，波动剧烈。
- Bandwidth：刻度上限 118.670 GiB/s，光标处读数 0.0485 GiB/s，波形大多贴底、尖峰稀疏。
- ALU Utilization（% Peak）：贴底，偶有小峰。
- 往下还有 F16 / Integer / Texture / L1 Cache（接近 100%）/ L1 Read/Write Bandwidth（刻度 560+ GiB/s）/ Last Level Cache（142 GiB/s）/ MMU / SIMD Groups Inflight。

**Active Cores 贴顶与 ALU、Bandwidth 贴底怎么看**：三个计数器各指不同的侧面。Active Cores 只说明核心上有 warp 驻留，ALU Utilization 是算术吞吐占峰值的比例，Bandwidth 是实际搬运字节数。图上能确定的是三者同时出现：占用高、算术低、搬运低。这是一份"占用率高、有效利用低"的签名，它与延迟受限的预测一致。

这里要严格区分相关与因果。此前把这句话写成"芯片被 warp 占满，但 warp 大部分时间在等内存"，当成图直接给出的结论，属于过度断言。图本身不给因果方向。"等内存延迟"之所以是可信的解释，理由在 Day 2 的独立证据：Little's law 双向核对算出在途 8KB 小于 22KB 需求、指针追踪实测 DRAM 280ns、每线程一条串行依赖链。这些证据预言了在途不足会让 warp 挂在路上，而图中的三者同时低与之相符。相符是支持，不是证明；写在这里的因果链来自另一条证据链，图的贡献是独立地不与之冲突。

口径边界：Active Cores 的精确定义按计数器名字的通常含义解读，要当硬证据需核实 Apple 的定义（推断）；这些 counter 覆盖整个 GPU、可能含其他进程，0.0485 GiB/s 是单点读数，不能当整段结论。

**Dependencies 页**：画的是 compute encoder 之间的执行依赖，不是 array 的 DAG（两端都是 `MTLComputeCommandEncoder`，没有 shape 与 array 身份）。每条边是一个 MTLFence，右侧详情写 `From MTLComputeCommandEncoder 74` / `To ... 76`、`Hazard Tracking: Fence`、`Dependency: Adds synchronization`：encoder 74 写了某块 buffer，76 要读，fence 强制等待。这里有两层依赖要分清，它们都不是同一个东西：

- 线程内依赖：vanilla 循环里 `acc += a*w`，每步 acc 依赖上一步；matvec 把点积切给 32 lane，每个 lane 的链缩到 1/32，缩短的正是这一层。
- encoder 间依赖：Dependencies 图显示的这层，是不同派发单元间的命令顺序，由驱动与调度器决定。

图只显示第二层，matvec 修的是第一层。它能提出"同步点是否让本可并行的 encoder 串行"这个问题，回答不了：缺每个 fence 的等待时长，也缺"去掉依赖后怎样"的干预，Lite capture 都没有。

**Memory 页**：887.90 MiB buffer、49.50 KiB pipeline state，是捕获瞬间的静态占用，没有时间轴，答不了"慢在哪"。

### 从观测推出的结论

这是本文件第一次让 observation 走在 hypothesis 前面。按读到的次序：

1. GPU 157.70ms / 2870 dispatch ≈ 55µs 一次，对比 CPU 编码约 3.8µs：时间主要在 GPU 侧。
2. Compute 轨道整段排满：**排除**"时间落在 dispatch 间隔 / CPU 供给不足"这一整类可能，带宽分解模型里"时间由 kernel 执行主导"这个前提在此负载上成立。这是 GUI 的实质贡献，从读数推出。
3. Active Cores 贴顶而 ALU、Bandwidth 贴底：延迟受限的签名，与 Day 2 的 Little's law 结论在 GPU 侧交叉印证。单点与整机口径使其为线索，等待硬验证。
4. 大量 fence **提出**串行化疑问，缺时长与干预，不能判定；且它是 encoder 层，与 matvec 修的线程内依赖不在同一层。

确定的只有第 2 条，第 3 条是与之相符的线索。其余是观测提出的待检验问题。

### 延迟受限与带宽受限：二分和三个杠杆

有效带宽与 roof 的比值回答的是内存这一个服务台有没有被用满。有效带宽贴着 roof，这个服务台已经饱和，再抬并发不涨吞吐。有效带宽远低于 roof，这个服务台空着，时间花在别处：可能是在途请求不够，也可能是别的资源或别的依赖先卡住，比值本身分不开。packed 现场 ALU 低、带宽低、占用高，落在后一种。

**Limiter 与 Utilization 的落差怎么读**

2026-11-21 把两份 capture 的 All Counters 页纵向分屏对照（[截图](evidence/day3-all-counters-compare.png)）。单看 Limiter 页或 Utilization 页都不够，All Counters 把 Occupancy / Limiter / Utilization / Bandwidth / ALU 叠在一起，适合对照。Instruction Throughput Limiter 数的是这个 kernel 发射的指令，本机 counter 元数据把它定义为指令"被尝试处理（attempted to be processed）"的时间占峰值性能的百分比（`axpby-counter-info-run2.xml:10`）；对应的 Utilization 定义为指令"被处理（processed）"的时间占比（`:11`）。

![Utilization 页分屏：左 packed 右 dense](evidence/day3-utilization-compare.png)

差别在"尝试"和"处理"之间。用 100 拍算一遍：80 拍里发射口有指令占着位置，Limiter 记 80%；这 80 拍中只有 35 拍操作数齐、ALU 真的做了加法，Utilization 记 35%；另外 45 拍指令在而操作数没到，ALU 空着。每条指令最终都算完了，完成率 100%，ALU 有效干活的拍子只有 35。完成状态和利用率是两个维度，可以同时成立。

我们的 packed 现场就是这个形状：Instruction Throughput Limiter 持续高位，Integer and Complex Limiter 中高位（对应解包的移位、掩码、4bit 提取），ALU Utilization 与 F32 Utilization 只有三十多。指令不断往上送，操作数经常没就绪，真正做算术的拍子少。dense 那侧相反，Instruction Throughput Utilization 在几个 kernel 段里顶到平台，Limiter 和 Utilization 一起高，指令被处理掉的比例高。

这组读数比"Active Cores 高 + ALU/Bandwidth 低"更直接。后者只能说占用高、利用低，与多种解释相容；Limiter 高而 Utilization 低把等待定位在"发射了、操作数没到"这一步，和"在途请求不够、数据在路上"是同一件事的两种说法。延迟受限由签名升级成直接观测。

边界：Limiter 内部精确怎么算 Apple 没公开，上面是按定义字面加通用流水线模型的理解，落在"等数据"这个方向上自洽，当机制定论还缺证据。

杠杆分属两档，混用会导致干预归零。减字节（量化就是这个）缩的是工作量分子，抬 roof（换更快的硬件）扩的是服务台能力，这两个解的是带宽受限；Day 2 的闸门算过，带宽没灌满时减字节救不了时间。抬在途并发（更多线程、更多 SIMD lane）才是延迟受限的解：延迟压不动，就把同时挂在路上的请求抬上去。把量化当成"加带宽去解延迟受限"，是把两个档混成了一个，量化在这里动的是字节，不是带宽容量。

抬并发成为优选有物理原因，也有边界。延迟这一侧几十年压得很慢，DRAM 一次访问要经历电容的模拟充电过程；带宽和算力靠堆资源能近似线性放大。体系结构的中心策略因此是用并发把延迟藏起来：多核、超标量、同时多线程、SIMD、深流水、非阻塞缓存的未命中表项，本质是抬任意时刻的在途任务数。Little's law 给出这笔换算，吞吐等于在途除以延迟，延迟压不动就在途抬上去，把时延问题转成资源占用问题。边界在于在途不免费：线程槽、寄存器、未命中表项都有限，在途顶到资源上限后吞吐不再随并发增长，那时才必须回去碰延迟或减需求。vanilla 的现场离上限很远，2048 线程对着 15360 的驻留容量，所以 matvec 抬并发有空间。

用词上，"等带宽"这个说法会误导。带宽不是被等待的对象，等的是内存延迟。带宽受限描述的是另一种处境：带宽已经被打满，被上限卡住。当前这份 capture 属于延迟受限，对应解法是抬在途并发。

### dense 配对 capture：预测与带宽刻度的口径

2026-11-21 打开了 `captures/kv-cache-dense/`（features 全关、dense bf16 路径）做配对。截图嵌在下面。与 packed-vanilla 那份（`capture-v2`）对照：

![dense Summary 页](evidence/day3-dense-summary.png)

![dense Performance > Timeline 页](evidence/day3-dense-performance.png)

```
                    dense        packed-vanilla
GPU Time            25.09 ms     157.70 ms
Dispatch Calls      2860         2870
Compute Encoders    93           93
Profiler Mode       Full         Lite
Bandwidth 刻度      719.2637     118.670 GiB/s
Bandwidth 光标      0.0125       0.0485 GiB/s
```

Dispatch 与 encoder 数几乎相同，GPU Time 差 6.3 倍。两个数同为 replay 口径、可比，是"dense 快"在 GUI 侧的证据。它们只说明差异不在派发次数，每次派发里做了什么要看下面的 Top Shaders。这几个数的位置：Summary 页右侧 Overview 块列 `GPU Commands`（dispatch 数）与 `Encoders`；左侧导航树的 `MTLCommandBuffer` 项下列出 `MTLFence` / `MTLSharedEvent` / `MTLComputeCommandEncoder` 本体；Performance > Overview 页的 Encoders 列表给出逐 encoder 的 Cost。

![dense Overview 与 Top Shaders](evidence/day3-dense-overview-topshaders.png)

dense 这份的 Overview 页给出两条关键读数。一是 `Sampled Cores 1/10`：10 核只采了 1 核，Full 模式的 counter 是采样估计，波形一直抖动有这部分原因，瞬时值要按估计看待。二是 Top Shaders 按 shader 聚合：`gemv_bfloat16_bm4_bn1` 占 65.91%、`gemv_bfloat16_bm8_bn1` 占 26.85%，两者合计 92.76%，有明确主导 kernel。这些 `gemv_bfloat16_*` 是 MLX 自带的 Metal kernel（bm/bn 是它的分块尺寸），kv-cache checkpoint 关闭全部 features，权重在装配时展开成 dense bf16，前向走 MLX 的 linear。

这里纠正此前一个错误结论。当时读的是 Encoders 列表的 Cost 列（最高 28.81%、长尾到 1.37%），那是逐 encoder 口径，据此写过"没有单一主导 kernel"。Top Shaders 是按 shader 聚合的视图，同两份数据聚合后两个 gemv 占 92.76%。看错了列，结论跟着错。形态和讲义历史里"一个 shader 占九成多"一致，只是这份是 0.6B / M4、讲义是 4B / M4 Pro，数字不可比。

![Bandwidth tooltip 对比：dense 与 packed 的实测值](evidence/day3-bandwidth-tooltip-compare.png)

游标 tooltip 给出 counter 的实测值，这是比纵轴刻度更硬的证据。两份 capture 的 Bandwidth 组里都写着同三条子 counter（GPU Bandwidth / GPU Read Bandwidth / GPU Write Bandwidth），是同一个物理量的两次读数，可以横向比。Owner 游标的读数：

```
                          GPU Bandwidth   GPU Read    GPU Write
dense（自述"不算高的位置"）  76.6445 GiB/s   76.5055     0.1390
packed（自述"波峰"）        31.4870 GiB/s   27.7854     3.7016
```

dense 在一个非峰值位置仍比 packed 的峰值高 2.4 倍。此前"dense 带宽更高"的预测，到这里才第一次拿到合适的证据。dense 的 76.6 GiB/s 贴着本机 DRAM 带宽（探针复跑约 75 GB/s），是带宽受限的直接形状；packed 波峰 31.5、平均约 3.0 GB/s（Day 2），离 roof 远且波动剧烈，是延迟受限的形状。量化路径有短促的高带宽突发，只是被大量等待摊薄到低均值——这一层是平均值看不到的新增。

packed 常态那一段另有游标读数（[GUI 截图](evidence/day3-packed-bandwidth-steady.png)）：GPU Bandwidth 3.8260 GiB/s，其中 Read 3.3187、Write 0.5073；波形大部分时间留在这个量级，偶发尖峰到 31.5。这是单点游标加肉眼扫波形，不是选中整段时间后的区间均值，严格均值这次没取到。

这个 3.8 GiB/s ≈ 4.1 GB/s 和端到端的 3 GB/s（316 MB ÷ 105.3 ms，只算权重）同量级、略高，方向自洽：带宽 counter 记的是权重加激活加 KV 加中间结果的总流量，本来就该大于纯权重。两者分母不同（这次是 4 token 的 157.7 ms，端到端是 Day 2 的 128 token / 105.3 ms），不画等号。

对上的含义指向相反结论。3～4 离本机 roof 约 75 差二十倍；带宽若是最慢一环，读数该贴着 roof，像 dense 的 76.6。它停在 3～4，说明 DRAM 大部分时间闲着，时间主要花在等待上。3 就是 316 MB 除以一段以等待为主的时间，GUI 独立地把这段等待显示出来。尖峰是 DRAM 短暂被用起来的时刻，印证常态是等。

预测与核实的经过：最初拿刻度 719 对 118（约 6 倍）当支持，那条支持不成立，刻度是显示量程。后来推断 719 属片上缓存档、118 属 DRAM 档，6 倍来自 counter 层级不同。tooltip 证据修正了这个推断：dense 的 Bandwidth 组内同样只有 GPU Read/Write 这几条外部内存 counter，读数 76.6 正落在 DRAM 量级；若 719 是缓存档量程，读数不会是 76.6。更可能的解释是纵轴按各 capture 的观测峰值自动缩放。最终可靠的比较是 tooltip 实测值，不是刻度，也不是档位推断。

带宽刻度的口径，查证结果如下（来源见本节末）：

1. "Bandwidth / GiB per Second" 是 counter **分组**，Apple 文档把它归入 GPU Read/Write Bandwidth，即 GPU 访问系统内存。分组的纵轴上限是 Xcode 画图定的显示量程，不来自 counter 自身；本机 counter 元数据里所有带宽项的 `max-value` 都是 INT64_MAX 哨兵（`axpby-counter-info-run2.xml:53`），百分比项才是 100。所以 719 与 118 都是纵轴刻度。
2. 118 GiB/s ≈ 127 GB/s，接近 M4 标称 DRAM 带宽 120 GB/s（约 112 GiB/s），属 DRAM 档。719 GiB/s ≈ 772 GB/s，约 6 倍 DRAM，落在片上缓存带宽区间（M1/M2 微架构实测外推 438–876 GiB/s，量级吻合，精确公式未定）。Lite 捕获只采到 DRAM 档的 GPU Read/Write，纵轴按 ~118 定标；Full 捕获纳入 L1/LLC 等片上带宽子项，分组纵轴按其中最高的带宽项定标到 ~719。6 倍来自容量层级不同。另一种无法排除的机制是纵轴按各 capture 的观测峰值自动缩放；只读条件下两者无法区分，且两份 workload 不同（packed 量化 vs dense bf16），逐点更不可比。
3. 光标是单点瞬时读数，dense 0.0125 低于 packed 0.0485，落在不同 workload 的不同阶段，单挑一点会得出相反结论。

正确的比较方式（Apple 文档）：选中 counter track 后，侧栏给出该组内各 counter 在选中时间区间的均值。要比较带宽，须在相同 counter 集合、相同时间区间取均值，本文件的两份 capture 没做到，因此不做带宽数值比较。

因此带宽的定量结论仍用 Day 2 的字节除以墙钟时间：dense 71.7 GB/s、vanilla 3.0 GB/s，约 24 倍。GUI counter 的角色是看形状与成本分布；这次把刻度当实测、拿它验证平均有效带宽，是选错了工具。另有单位歧义：counter 元数据写 "gigabytes per second"，GUI 显示 "GiB / Second"（`docs/metal-counter-investigation.md` 已记），跨工具换算先核定义。

counter 定义锚点：`docs/evidence/axpby-counters/axpby-counter-info-run2.xml:3,53,57,73,74,75,86`（本机 84 项 counter 官方定义）：L1 Read/Write Bandwidth 是 "L1 read/write bandwidth in GiB/s"，GPU Bandwidth 是 "memory external to the GPU (potentially device memory)"，Last Level Cache Bandwidth 是 "read or written by the GPU's last level cache"。调研结论来源：Apple 文档 *Analyzing Apple GPU performance using a visual timeline*（Bandwidth 组归 GPU Read/Write）、WWDC20 10603（SLC 可出现高于 DRAM 的突发吞吐）、`philipturner/metal-benchmarks`（片上带宽量级）。719 那条的精确公式仍未定，量级归属（片上缓存档）已定。

### L1 Residency 与 Eviction Rate：一个被证伪的推断

此前看到 packed 的 L1 Residency 比 dense 低（约 38% 对 67%），据此推过一条链：驻留低说明缓存行被频繁踢出，驱逐率高，Occupancy Manager 因此压低 simdgroup 占用，占用率上下波动。

2026-11-21 在 GUI 里把两份 capture 的 `L1 Eviction Rate` 单独过滤出来对照（[分屏](evidence/day3-l1-eviction-compare.png)、[packed 单页](evidence/day3-l1-eviction-packed.png)），结果两边都贴近 0，packed 只在末尾有几个极小尖峰，dense 全程 0。这条链的第一环不成立：驱逐没有发生，占用管理器没有因为驱逐去压低占用。前面那个推断作废，占用率波动另有来源，当前没有证据指向哪里。

两个量也不是镜像。Eviction Rate 是事件频率（单位时间踢出多少行），元数据有明确定义（`axpby-counter-info-run2.xml:9`：L1 行被 shader core 私有访存驱逐的比例，越接近 100% 越触发占用管理）。Residency 在元数据里只有一个名字，没有说明文字，它量什么按名字推断，精确语义未知。实测里一个低一个为零，说明它们之间没有恒等关系。

### L1 命中、L1 带宽、等 DRAM 是三件事

2026-11-21 的 L1 Cache Reads 分屏（[截图](evidence/day3-l1-access-composition.png)）澄清了几处读错的地方。图上标 100% 那一行的单位是 "% Total L1 Read Accesses"，指 L1 收到的读请求按来源的构成：Buffer / ThreadGroup / ImageBlock / Stack / RT Scratch / Register / Other 各占多少，加起来为 100%。这是"谁在访问 L1"，跟复用率无关。复用率要看命中与缺失，`Buffer L1 Miss Rate` 才量这个（元数据 `axpby-counter-info-run2.xml:46`：buffer 访问里 miss 的比例），这一轮没读它的值。

构成两边不同：dense 的读几乎全来自 Buffer，packed 里 Buffer 约 26.7%、Other 约 33.2%、ImageBlock 约 9.6%。Other 在元数据里只写 "other shader core sub-blocks"，含义没展开，不拿它下结论。

三件事彼此独立。L1 命中指这份数据最近有没有在每核的小缓存里；L1 带宽指 L1 服务读写的速率；等 DRAM 指请求 miss 后去内存的那一趟往返。decode 读权重是一次性的：一个字节这个 token 读一遍，下一个 token 再来时中间已隔着整层数据，几乎不命中 L1。

这里要分清两张图，此前把它们的结论混着写了。L1 Cache Reads 那张构成图给的只是访问来源占比（Buffer / ImageBlock / Other 各多少），看不出 L1 忙闲，盯着它当然读不出"闲"。"L1 闲"来自另一条带宽轨道：L1 Read/Write Bandwidth 波形贴底，纵轴刻度是显示量程。大量 miss 把请求推到 DRAM，L1 没多少命中可服务，带宽贴底属正常。L1 带宽低与计算在等 DRAM 同向，两者不冲突。

再看"时间究竟花在哪"。这是一次排除法：Compute 轨道整段排满，排除了时间落在 dispatch 间隔；ALU Utilization 只有三十多，排除了时间在算术；L1 与 DRAM 带宽都贴底，排除了时间在搬运。排除之后剩下的是一段既没在算、也没在搬的时间，它的名字叫等待。反事实是：若 L1 真把数据接住，命中多，会看到 L1 带宽高、DRAM 带宽低、时间短；实测三者一起低，与接住相反。

排除法到这里为止。它能确认时间在等待，指认等的是 DRAM 往返、解包取数还是别的，这几条 counter 分不开——它们是整机聚合、1/10 采样的读数，没有每线程在途加载数这个量。此前写"这正说明卡点在请求发出后数据尚未返回的路上"，把排除法的剩余项说成了定位，收回来：等待是剩余项的名字， DRAM 往返是候选之一，尚未被这些 counter 证实。

`L1 Total Residency` 在元数据里只有名字、没有定义文字，精确语义未知，不拿它判 L1 够不够。有定义的 `Buffer L1 Miss Rate` 是 capture 里还能查的一条。

### 观测台与探针的关系

探针量的是每一层存储的往返延迟（L1 44ns / L2 106ns / DRAM 280ns），GUI 的 counter 量的是同几层在一段时间里的利用率（L1 Cache、Last Level Cache、Bandwidth 轨道）。

探针也能借这套设施增强，要分清两种 capture：MLX 的 `mx.metal.start_capture` 只抓 MLX 的命令队列；`probes/week2/day2/6_mtl_latency_chase.mm` 这类是独立 C++ 二进制、直接用 Metal、不走 MLX，抓它们要在探针里加 `MTLCaptureManager`，或用 Instruments 对整个进程做 Metal System Trace。加 counter 能把同一段时间里的延迟与各层利用率对齐看，这一步尚未做。

## vanilla 一步的代价：扰动、尺子与单 kernel 采样

2026-11-22 这一轮回到 vanilla。前面所有数字（3.0 GB/s、在途 840 B、每线程 0.1 条加载）都是同一次测量换算出来的，一个数对任何假说都对得上，产生不了矛盾。这一节换一种取证方式：固定其余条件，只让一个输入尺寸变化，看时间曲线的形状是否符合某个说法的预测。曲线形状是独立于那一个数的新信息。kernel 源码一行没改，所有实验都只改输入。

### 扰动一：只改线程数

vanilla 一个线程算一个输出 `y[k] = Σ_n w[k][n]·x[n]`。权重表有 K 行、每行 N 个数，所以 K 是输出个数、也是干活的线程数，N 是每个线程要做的乘加步数。读的字节数与 K×N 成正比。

N=2560 固定，只改 K（`probes/week2/day3/4_vanilla_vs_matvec.py`，2026-11-20，50 轮中位，耗时含约 0.2 ms 调用开销）：

```
K       读的字节   vanilla 耗时
512        1×       1.130 ms
1024       2×       1.178 ms
2048       4×       1.425 ms
4096       8×       2.253 ms
```

带宽受限的意思是共享的内存系统已经按上限速率搬运字节，此时时间 = 字节 ÷ 上限速率，与并发多少无关。K 翻倍同时带来两倍字节和两倍线程，多出来的线程分不到更多带宽，时间跟着字节翻倍。实测 K 从 512 到 1024 字节翻倍，时间只多 4%，「时间由搬运总量决定」在这一段不成立。按字节算也对得上：K=1024 时 1.3 MB 用了约 1.0 ms（1.178 ms 扣掉约 0.2 ms 调用开销），约 1.4 GB/s，离 roof 很远。

时间由什么决定，换一种计数方式来看。把一次 dispatch 看成一个系统，进来 K 个点积任务，第 i 个从开始到算完耗时 W_i。时间轴上每一刻数一数正在算的点积个数 L(t)，把它在整个 dispatch 时长 T 上积分，等于全部任务耗时之和：∫L(t)dt = ΣW_i = K·W̄。于是

```
T = K · W̄ / L̄        L̄ 是 T 内的平均并发数
```

这是 Little 定律 L = λW 在一批任务上的写法（λ = K/T）。它是一条恒等式，只用平均值，不要求 K 个线程同时驻留、同时开始。恒等式自己不指出哪个量出了问题，它的用处是把总时间拆成三个能分别去测的因子：任务数 K、平均并发 L̄、单个任务时长 W̄。每做一次扰动，先看总时间的变化归到哪个因子上，再针对那个因子设计下一个探针。

带入实测：K 翻倍而 T 几乎不变，等式要求 K·W̄/L̄ 不变。与之相容的有两类情况，一类是 L̄ 跟着 K 翻倍、W̄ 不变，另一类是 L̄ 与 W̄ 一起变动的组合；只看总时间分不开它们。若 K 个任务基本都能同时在算，L̄ ≈ K，T ≈ W̄，总时间就是一个点积从头算到尾的时长。K 到 4096 时时间上涨，说明 L̄ 在这里跟不上 K，或者 W̄ 被拉长，从这一档起 T ≈ W̄ 不再成立。在 T ≈ W̄ 的一段里，下一个要测的因子就是 W̄，扰动二针对的正是它。

同一条恒等式也可以用在内存系统上：L 是在途的加载字节，W 是一次访存往返，λ 是带宽。前面「矛盾」一节的 22 KB 需求与 840 B 反推都按这个系统算。两种划法的 L 量的是不同的东西：按点积划，回答一次 dispatch 的时间由哪个因子决定；按内存系统划，回答带宽为什么上不去。

### 扰动二：只改每个线程的步数

K=1024 固定，只改 N。另测一次只给 4 个数加 1 的调用，作为 Python 到 GPU 再返回的固定开销参照（2026-11-22，50 轮中位，跑一次）：

```
调用开销参照 0.199 ms
N        耗时       扣调用开销
640      0.479 ms   0.28 ms
1280     0.683 ms   0.48 ms
2560     1.018 ms   0.82 ms
5120     1.472 ms   1.27 ms
10240    2.709 ms   2.51 ms
```

N 每翻一倍，扣掉开销后的时间乘 1.55 到 1.97，基本跟着 N 走。K=1024 落在 T ≈ W̄ 那一段，再假设 L̄ 不随 N 变化，两次扰动合起来就是：一个点积的耗时 W̄ ≈ 步数 × 每步代价，每步代价约 230 到 320 ns（640→10240 多走 9600 步、多花 2.23 ms，平均 232 ns；分段落在 230 到 320 之间）。同条件下 K=1024、N=2560 在 11-20 测得 1.178 ms，今天 1.018 ms，两次相差约 14%，读数按量级用。

复跑命令（仓库根目录）：

```sh
PYTHONPATH=$PWD:$PWD/src .venv/bin/python - <<'PY'
import statistics, time
import mlx.core as mx
from tiny_llm.quantize import quantized_matmul_vanilla

def bench(fn, warmup=5, iters=50):
    for _ in range(warmup): mx.eval(fn())
    s = []
    for _ in range(iters):
        mx.synchronize(); t0 = time.perf_counter()
        mx.eval(fn()); mx.synchronize()
        s.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(s)

with mx.stream(mx.gpu):
    tiny = mx.zeros((4,)); mx.eval(tiny)
    print(f"调用开销 {bench(lambda: tiny + 1):.3f} ms")
    K = 1024
    for N in (640, 1280, 2560, 5120, 10240):
        mx.random.seed(0)
        w = mx.random.normal((K, N)).astype(mx.bfloat16)
        x = mx.random.normal((1, N)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=128, bits=4)
        mx.eval(wq, sc, bi, x)
        t = bench(lambda: quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True))
        print(f"K={K} N={N:<6d} vanilla={t:7.3f} ms")
PY
```

改 K 扫描时把外层循环换成 K、固定 N 即可。`group_size=128` 要求 N 是 128 的倍数。

### 一把本机实测的尺子

「每步 230 ns」需要对照才知道是多是少。`probes/week2/day2/6_mtl_latency_chase.mm` 在 2026-11-22 扩成两头：原有的取数链（单线程，下一次取数的地址藏在上一次取回的数据里，每步必须完整等一次往返），新增的运算链（单线程，连续乘加、每步用上一步结果、不碰内存）。同时修了旧版取中位数的三元表达式，它在部分排列下取到最大值；2026-11-18 那组 44.10 / 105.98 / 280.04 出自旧写法。连跑两次：

```
一步做的事                第一次      第二次
float 乘加 (fma)         2.00 ns     2.00 ns
uint 乘加 (imad)         3.28 ns     3.28 ns
取数，数据在 L1 (32 KB)  44.55 ns    44.05 ns
取数，数据在 L2 (1 MB)  112.21 ns   110.81 ns
取数，数据在 DRAM       306.83 ns   274.29 ns
```

编译与运行：

```sh
clang++ -fobjc-arc -std=c++17 -framework Metal -framework Foundation \
  probes/week2/day2/6_mtl_latency_chase.mm -o "$TMPDIR/6_mtl_latency_chase"
"$TMPDIR/6_mtl_latency_chase"
```

尺子的边界：两条链都是一个线程单独跑，没有其他线程争用；运算链只测了 1M 圈一个长度，没有扫长度确认总时长与步数成正比。

vanilla 主循环（`src/extensions/src/quantized_matmul.metal:51-68`）每一步有 4 次取数（打包权重、scale、bias、激活）和七八条运算。按尺子算，运算部分约 20 ns，占 230 ns 的零头。

### 扰动三：缩小数据，检验「每步等一次 DRAM 往返」

230 到 320 ns 与尺子上 DRAM 一档在同一量级，很容易读成「每一步都完整等了一次 DRAM 往返」。这个说法有一个可检验的预测：数据缩到能装进 L2 甚至 L1 时，每步时间应掉到 110 ns 或 44 ns 一档。N=2560 固定，缩小 K（每步 = (耗时 − 0.192 ms 调用开销) ÷ 2560，2026-11-22，50 轮中位，跑一次）：

```
K       数据总量     耗时       每步
16       26.2 KB    0.781 ms   230.0 ns
64       90.0 KB    0.926 ms   287.0 ns
256     345.0 KB    0.828 ms   248.5 ns
1024   1365.0 KB    0.960 ms   299.9 ns
4096   5445.0 KB    2.556 ms   923.3 ns
```

26 KB 时每步仍是 230 ns，没有掉档。每步时间与数据住在哪一层无关，「每步等一次 DRAM 往返」被这组数据推翻；280 与 230 的接近属于量级巧合。从代码也能看出同一件事：每 8 步才换一个打包字，每 128 步才换一组 scale，一个线程连续几步读的多半是同一个字。

尚未验证：K=16 时时间是否仍与 N 成正比。

到这里矛盾落在一个数上：数据都在缓存里，一步仍要两三百纳秒，而尺子上纯运算一步几纳秒、L1 取数 44 ns。

### 单 kernel 采样剖析：工具链怎么走通

扰动给出「每步多贵」，回答不了「一步之内时间去了哪」。这一问交给 Apple 的采样剖析。2026-11-20 那次失败的原因是抓了整段 decode：几千次 dispatch 的样本全部写进 `streamData`，25.6 MB / 7.5 MB 都超过解码器 4 MiB 的上限（`benches/week2_source_costs.py:45-46`、`benches/_metal_profile_decoder.py:232`）。这次只抓 vanilla 一个 kernel，整条链分五步。

第一步，带调试行表重编 extension。不带行表时采样数据映射不到源码行，解码器报 `capture has no nonzero mapped source costs`。MLX 的 `mlx_build_metallib` 在 `MLX_METAL_DEBUG=ON` 时给 metal 编译加 `-gline-tables-only -frecord-sources`（`.venv/.../mlx/share/cmake/MLX/extension.cmake`）。本机 CMake 缓存里的 sysroot 指向已删除的 `MacOSX27.0.sdk`，直接编会报 `'stdio.h' file not found`，要显式传入当前 SDK：

```sh
cd src/extensions
CMAKE_ARGS="-DMLX_METAL_DEBUG=ON -DCMAKE_OSX_SYSROOT=$(xcrun --show-sdk-path)" \
  ../../.venv/bin/python build.py
```

构建日志不回显 metal 编译参数，核对方式是看 `build/tiny_llm_ext._ext/CMakeFiles/tiny_llm_ext_metallib.dir/build.make` 里 metal 那一行含 `-gline-tables-only`。当前 `src/extensions` 装的就是这份带行表的构建；回到普通构建去掉 `-DMLX_METAL_DEBUG=ON` 重编即可。

第二步，只抓 vanilla 的 dispatch。`mx.metal.start_capture` 需要环境变量 `MTL_CAPTURE_ENABLED=1`，目录名以 `capture-` 开头会被 `.gitignore` 的 `/capture-*/` 忽略：

```sh
d=capture-vanilla-k1024-dbg-x60; mkdir -p $d
MTL_CAPTURE_ENABLED=1 PYTHONPATH=$PWD:$PWD/src .venv/bin/python - "$d" 60 <<'PY'
import sys, mlx.core as mx
from tiny_llm.quantize import quantized_matmul_vanilla
d, R = sys.argv[1], int(sys.argv[2])
with mx.stream(mx.gpu):
    K, N = 1024, 2560
    mx.random.seed(0)
    w = mx.random.normal((K, N)).astype(mx.bfloat16); x = mx.random.normal((1, N)).astype(mx.bfloat16)
    wq, sc, bi = mx.quantize(w, group_size=128, bits=4); mx.eval(wq, sc, bi, x)
    for _ in range(3): mx.eval(quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True))
    mx.synchronize()
    mx.metal.start_capture(f"{d}/trace.gputrace")
    mx.eval([quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True) for _ in range(R)])
    mx.synchronize()
    mx.metal.stop_capture()
PY
```

dispatch 次数有一个窗口。单次和 20 次的 trace 采样后都解不出逐行代价（同样报 `no nonzero mapped source costs`），60 次可以；200 次的 `streamData` 达到 7.5 MB，又超出 4 MiB。单次、20 次失败的原因没有查清，Xcode 显示这份 trace 只采了 2/10 个核（`Sampled Cores 2 / 10`），推测是工作量太小、样本没落进来。

第三步，在设备上重放并采样，把结果嵌进 trace：

```sh
gpudebug --json --oneshot -t $d/trace.gputrace --timeout 900 \
  -c 'profile run --gpu-state default --exec serial --embed' -c 'wait' \
  > $d/collect.jsonl 2> $d/collect.stderr
```

成功时 `collect.jsonl` 里有 `"Profile data collected."`，trace 包里多出 `trace_stream_0.gpuprofiler_raw/streamData`。`profile run` 会改写 trace 包，要保留原件就先复制。

第四步，读静态编译统计，不依赖采样：

```sh
gpudebug --json --oneshot -t $d/trace.gputrace --timeout 300 \
  -c 'profile load' -c 'info /performance/shaders/comp0'
```

第五步，解逐行代价：

```sh
.venv/bin/python -m benches.week2_source_costs $d/trace.gputrace --out $d/source-costs
```

输出目录必须不存在。下一节的逐行代价表全部出自这一步的命令行输出，Xcode 界面上读不到同样的表（原因见后面 Cost Graph 一段）。`source-costs.csv` 每行是一个源码行的加权代价；`line-cost-data.json` 的 `binaries[].leaf_rows` 里有每行的 `alu_cost` 与 `non_alu_cost`，可以拆成两类。单位是 Apple 的加权指令代价，不是周期，也不是请求时间的百分比。

### 采样剖析读到了什么

静态统计（`info /performance/shaders/comp0`）：整个 shader 42 条指令，device load 4 条、device store 1 条、ALU 28 条（INT32 9、INT16 4、FP32 3）、branch 3 条，临时寄存器 13 个，spill 0。Xcode Overview 另给出这份 60 次 dispatch 的 trace：Effective GPU Time 12.70 ms、GPU Commands 19、SIMD Groups 9876、Allocated Registers 25。

逐行代价（`docs/evidence/day3-vanilla-k1024-x60-source-costs/line-cost-data.json` 的 `binaries[].leaf_rows`，原件在 `capture-vanilla-k1024-dbg-x60/source-costs/`，那个目录不进 git；outer-callsite 口径，可相加；每行百分比 = 该行 `alu_cost` 或 `non_alu_cost` ÷ 全部行两项之和）：

```
行   代码                          占比    alu_cost  non_alu_cost  指令数
65   w = q*scale…，含读 scale      27.2%    26.5       0.7          4
67   acc += a*w，含读激活           24.5%    23.5       1.0          6
51   for (n = 0; n < N; ++n)       24.4%    11.8      12.7          9
59   packed = b[…]，读权重         18.0%    14.7       3.3          3
66   + bias，含读 bias               5.1%     2.9       2.1          2
0    无源码行的编译器指令            0.9%     0.0       0.9         11
合计                                         79.4      20.6
```

行号对应采样时的源码，即提交 `54d4abc` 里的 `src/extensions/src/quantized_matmul.metal`；之后文件里加过注释，现在的行号整体后移。指令数是归到这一行的静态机器指令条数，各行合计 40 条，与静态统计的 42 条接近。这份 trace 里几乎只有 vanilla 一个 kernel，占比按时间占比读。

表把每一行在 2560 次迭代里的代价积成一个数，相邻迭代之间谁等谁被积掉了。`alu_cost` / `non_alu_cost` 是原解码器作者给 Apple 未命名的两个代价分量起的名字，作者在 `benches/_metal_profile_decoder.py` 里注明这两个通道尚未独立核对；下面的分析只用每行两列之和。第 60 行的移位与掩码 `(packed >> (4*(n%8))) & 0xF` 在表里没有出现，它的指令被编译器归到了别的行，归到哪一行这张表给不出。

### Xcode 的 Heat Map 与 Shader Execution History

Apple 在 M3 / A17 Pro 起的 GPU 上提供三样按线程看执行的工具（来源：Apple tech talk「Discover new Metal profiling tools for M3 and A17 Pro」）：Shader Cost Graph 给逐行代价并按指令类别拆开；Performance Heat Maps 按线程或 SIMD group 着色，其中 Shader Execution Cost 由执行时间与延迟隐藏情况算出；Shader Execution History 选中一个 SIMD group，按时间线显示它从头到尾的推进，自动识别循环迭代，展开 Thread States 能看到每个线程的状态条。前两样属于积分视图，第三样是按时间展开的视图，最接近「一步之内在干什么」的问题。以上是 Apple 的描述，在这份 trace 上实际走通了多少，下面分开写。

Cost Graph 在这份 trace 上只有上半部分可用。2026-11-23 打开时，调用图显示一根 `quantized_matmul_vanilla_w4a16_g128 <quantized_matmul.metal>` 的条，下方本该带逐行注释的源码栏只显示空白的第 1、2 行。在 trace 包里搜 `quantized_matmul.metal` 能在 metallib、`device-resources-*` 和 `streamData` 三处找到文件名，搜源码正文里的 `words_per_row` 一处都没有：包里只记了源码路径，没有源码文本，Xcode 没有可标注的内容。编译时加了 `-frecord-sources`，源码为什么没进包，未查。Cost Graph 与命令行解码器读的是同一份 `streamData`，修好它多得到的是按指令类别更细的拆分和逐行弹窗，逐行的总代价与命令行表相同。

重新打开的路径：

```sh
open -a Xcode capture-vanilla-k1024-dbg-x60/trace.gputrace
```

窗口里点 Open Performance（profile 已嵌入，不需要再重放）→ 顶部 Heat Map → 左侧选中 `MTLComputeCommandEncoder 1`，上方出现 Shader Execution Cost 的热力图 → 点热力图上的一个红色像素（灰色格表示该 SIMD group 没有被采样，tooltip 显示 `Not sampled`）→ 下方出现该 SIMD group 的执行历史 → 展开 Thread States 看逐线程状态条。热力图只对单个 dispatch 有效：左侧若选中的是 pipeline state 那一行，页面提示 `Heat map unavailable for compute pipeline states`，要选它下面某一条 `[dispatchThreadgroups:…]`。Cost Graph 页在左侧选中 pipeline state 后显示调用图。2026-11-23 在 Cost Graph 页点源码栏上方的导航下拉、再切 Shaders 页时 Xcode 崩溃一次（SIGABRT，报告 `~/Library/Logs/DiagnosticReports/Xcode-2026-11-23-102324.ips`，异常原因未记录），这两个控件慎点。

![Heat Map 与 Shader Execution History：vanilla，K=1024，选中 SIMD group 25](evidence/day3-vanilla-execution-history.png)

读到的事实：

- 热力图 tooltip 显示一个 SIMD group 覆盖 Thread X 0→15、Thread Y 两行，共 32 个线程。kernel 第 45 行 `m >= M` 即返回，M=1，所以 32 个线程里只有 x=0 的 2 个在算点积。
- 每个 SIMD group 的执行历史都有一段 `Loop (2560 Iterations)`，起点各不相同（看到过约 0%、31%、65%），起点之前的一段标为 `Deactivated`。
- 展开 Thread States 后，循环段内每一行都是黄、灰交错的细条纹。截图里 x=0 到 x=5 的行都有条纹，而按代码 x≠0 的线程应在循环开始前返回。

没读到的：时间轴 0–100% 是整个 dispatch 的区间还是该 SIMD group 自身的区间；黄、灰条纹各代表哪种线程状态。读状态名要把真实鼠标停在条纹上看 tooltip，Xcode 不响应后台注入的悬停。这两项是下一步最直接的取数点：状态名一旦确认，「一个线程在一步里是在执行还是在等」就从推断变成读数；x≠0 的行为什么也有条纹，也要靠它解释。

### 这一轮的产物

以下目录都在 `.gitignore` 范围内，只在本机，按上面的命令可以重建：

- `capture-vanilla-k1024-dbg-x60/`：带行表、60 次 dispatch，逐行代价与 Xcode 执行历史都出自这份。
- `capture-vanilla-k1024-dbg-x20/`、`capture-vanilla-k16-dbg/`：带行表但解不出逐行代价，留作 dispatch 次数窗口的反例。
- `capture-vanilla-k16/`、`capture-vanilla-k1024/`、`capture-vanilla-k1024x200/`：不带行表的单 kernel 采样；x200 那份用于读静态统计，`streamData` 7.5 MB 超限。

## 一步两三百纳秒：矛盾与逐项清点

把前面几组实测接起来，矛盾落在一个点上。扰动一说明总时间约等于一个线程走完自己那串活的时间，线程数翻倍时间几乎不动，硬件远没有被用满。扰动二说明这串活的长度与步数 N 成正比，一步 230 到 320 ns。扰动三把数据缩到 26 KB，全部能留在缓存里，一步仍是 230 ns。而一步的内容是四次取数加七八条运算，尺子上一次乘加 2 到 3 ns、一次 L1 取数 44 ns。运算部分合计二三十纳秒，取数即使四次都去 L1 也只有一百多纳秒。一步该花的时间和实际花的时间对不上，这是往下追的对象。

### 把逐行占比换算成每步的纳秒

这份 trace 里几乎只有 vanilla 一个 kernel，逐行占比可以直接当时间占比用：某一行的占比乘以一步的时间，就是这一行在每一步里花掉的时间。以一步 230 ns 计（一步 300 ns 时各项按比例放大约 1.3 倍）：

| 行（`54d4abc` 行号） | 这一行在一步里做什么 | 占比 | 每步约 |
|---|---|---|---|
| 65 | 取 scale，q 与 scale 转 float，相乘 | 27.2% | 62 ns |
| 67 | 取 a，转 float，乘 w，累加进 acc | 24.5% | 56 ns |
| 51 | `n < N` 比较、`++n`、跳回循环头 | 24.4% | 56 ns |
| 59 | 算字下标 `n/8`，取 packed | 18.0% | 41 ns |
| 66 | 取 bias，转 float，相加 | 5.1% | 12 ns |

这一步换算到行为止。一行里同时有取数和运算，表只给整行的总量；要把一行再拆成取数多少、运算多少，需要看这一行编译出了哪几条指令，再分别对照尺子。`alu_cost` / `non_alu_cost` 两列看起来像是这种拆分，但它们的口径还没有校准，这里不用。

### 一步里取了什么：逐项数

静态统计显示整个 shader 只有 4 条 device load，逐行表里这 4 条落在第 59、65、66、67 行，全在循环体内。所以每走一步，这 4 次取数都执行一遍。下面数一个线程（固定 k）走完 N = 2560 步时，每次取数读的是哪个地址：

| 取数 | 地址 | 地址随 n 怎么变 | 2560 步里执行次数 | 其中不同地址个数 |
|---|---|---|---|---|
| packed | `b[k*words_per_row + n/8]` | n 每走 8 步才变一次 | 2560 | 320 |
| scale | `scales[k*groups_per_row + n/128]` | n 每走 128 步才变一次 | 2560 | 20 |
| bias | `biases[k*groups_per_row + n/128]` | 同 scale | 2560 | 20 |
| a | `a[m*N + n]` | 每步都变 | 2560 | 2560 |
| 合计 | | | 10240 | 2920 |

缩到 N = 16 自己数一遍：n = 0..7 时 `n/8 = 0`，读的都是第 0 个字；n = 8..15 读第 1 个字。16 步读了 16 次 packed，地址只有 2 个。

10240 次取数里只有 2920 次读到这个线程之前没读过的地址，其余 7320 次（约 71%）读的是它上一步刚读过的同一个地址。这是从源码数出来的事实，与任何性能假设无关。这些重复取数花了多少时间，要看它们在硬件上是怎么执行的：每次都完整等一次 L1 往返，还是能被更近的地方接住、或者和别的取数重叠。这一点还没有测。

### 矛盾该不该成立

上面两张表把矛盾落到了工作量上：一步里一个线程发 4 次取数、做一串运算，花 230 到 320 ns。这个点积每一步在业务上真正需要的新数据只有两样：一个新的激活 a[n]，和一个 4bit 码；scale 与 bias 每 128 步才换一组，4bit 码每 8 个共用一个字。按业务需要，一步该付的代价和代码实际付的代价之间有一段差，这段差有多大、能不能去掉，是下一步要回答的问题。

能否在保持 vanilla「一线程一输出」结构的前提下去掉这段差，下一节「把重复取数提出循环」做了改写并实测。当前的 matvec 早于这条推理写成，它改了线程组织，取数的重复在它里面还剩多少，没有核对。

## 把重复取数提出循环

上一节数出第 1 版每一步执行 4 次取数，其中 packed 每 8 步才换一个字，scale 与 bias 每 128 步才换一组。两版循环体现在并列在 `src/extensions/src/quantized_matmul.metal` 里：`quantized_matmul_vanilla_w4a16_g128` 是第 1 版，Day 2 的逐 n 循环；`quantized_matmul_vanilla_w4a16_g128_v2` 是第 2 版。两版的编译产物、数值核对、每步时间、逐行代价、端到端吞吐分五小节记录。

### 编译产物里的取数

`probes/week2/day3/6_vanilla_air.py` 把工作区里的 `quantized_matmul.metal` 带调试行表（`-gline-tables-only`）编成 AIR（`xcrun metal -S -emit-llvm`）。编译器给每条指令记下它来自源码哪一行，脚本把这个出处换成源码原文写在指令前面，同一行连续的指令只写一次，不需要手写说明。产物在 `docs/evidence/day3-vanilla-air/`：`v1.ll`（第 1 版）、`v2.ll`（第 2 版）各含一个函数，`summary.txt` 是每个基本块的 device load 条数。IR 的读法写在 `.ll` 文件开头。

```
== v1 (quantized_matmul_vanilla_w4a16_g128) ==
  block %34: 4 device load(s)  [loop header, exit when counter == %18]
== v2 (quantized_matmul_vanilla_w4a16_g128_v2) ==
  block %40: 2 device load(s)  [loop header, exit when counter == %20]    scale, bias
  block %54: 1 device load(s)  [loop header, exit when counter == 16]     packed
  block %65: 1 device load(s)  [loop header, exit when counter == 8]      a
```

第 1 版只有一个循环，四条 load 都在循环体里，每次迭代各执行一次。循环体（`v1.ll` 的 34 号块）：

```
  %35 = phi float [ 0.000000e+00, %20 ], [ %62, %34 ]
  %36 = phi i32 [ 0, %20 ], [ %63, %34 ]
  ; ── 源码第 68 行: uint32_t packed = b[k * words_per_row + n / 8];
  %37 = lshr i32 %36, 3
  %38 = add i32 %37, %23
  %39 = zext i32 %38 to i64
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %39
  %41 = load i32, i32 addrspace(1)* %40, align 4
  ; ── 源码第 69 行: uint q = (packed >> (4 * (n % 8))) & 0xF;  // 0xF 就是 Python 的 mask
  %42 = shl i32 %36, 2
  %43 = and i32 %42, 28
  %44 = lshr i32 %41, %43
  %45 = and i32 %44, 15
  ; ── 源码第 87 行: float w = float(q) * float(scales[k * groups_per_row + n / 128])
  %46 = tail call float @air.convert.f.f32.u.i32(i32 %45) #6
  %47 = lshr i32 %36, 7
  %48 = add i32 %47, %24
  %49 = zext i32 %48 to i64
  %50 = getelementptr inbounds bfloat, bfloat addrspace(1)* %0, i64 %49
  %51 = load bfloat, bfloat addrspace(1)* %50, align 2
  %52 = fpext bfloat %51 to float
  ; ── 源码第 88 行: + float(biases[k * groups_per_row + n / 128]);
  %53 = getelementptr inbounds bfloat, bfloat addrspace(1)* %1, i64 %49
  %54 = load bfloat, bfloat addrspace(1)* %53, align 2
  %55 = fpext bfloat %54 to float
  %56 = tail call float @llvm.fmuladd.f32(float %46, float %52, float %55)
  ; ── 源码第 89 行: acc += float(a[m * N + n]) * w;
  %57 = add i32 %36, %25
  %58 = zext i32 %57 to i64
  %59 = getelementptr inbounds bfloat, bfloat addrspace(1)* %2, i64 %58
  %60 = load bfloat, bfloat addrspace(1)* %59, align 2
  %61 = fpext bfloat %60 to float
  %62 = tail call float @llvm.fmuladd.f32(float %61, float %56, float %35)
  ; ── 源码第 60 行: for (int n = 0; n < N; ++n) {
  %63 = add nuw nsw i32 %36, 1
  %64 = icmp eq i32 %63, %18
  br i1 %64, label %26, label %34
```

四条 load 的地址各自现算：packed 的下标是 `n >> 3` 加行首，scale 与 bias 的下标是 `n >> 7` 加行首，a 的下标是 n 加行首，两个移位都留在循环里。循环里只有两个 phi，携带的是 acc 和 n，没有任何指令把上一次迭代取回的值带到下一次迭代。

第 2 版的内层循环（`v2.ll` 的 65 号块）：

```
  %66 = phi float [ %55, %54 ], [ %78, %65 ]
  %67 = phi i32 [ 0, %54 ], [ %79, %65 ]
  ; ── 源码第 161 行: const float q = float((packed >> (4 * s)) & 0xF);
  %68 = shl nuw nsw i32 %67, 2
  %69 = lshr i32 %60, %68
  %70 = and i32 %69, 15
  %71 = tail call float @air.convert.f.f32.u.i32(i32 %70) #6
  ; ── 源码第 162 行: const float w = q * scale + bias;          // 与 Python 版 w = q*scale + bias 同式
  %72 = tail call float @llvm.fmuladd.f32(float %71, float %46, float %49)
  ; ── 源码第 163 行: acc += float(a_row[word * 8 + s]) * w;
  %73 = add nuw nsw i32 %67, %61
  %74 = zext i32 %73 to i64
  %75 = getelementptr inbounds bfloat, bfloat addrspace(1)* %30, i64 %74
  %76 = load bfloat, bfloat addrspace(1)* %75, align 2
  %77 = fpext bfloat %76 to float
  %78 = tail call float @llvm.fmuladd.f32(float %77, float %72, float %66)
  ; ── 源码第 156 行: for (int s = 0; s < 8; ++s) {                 // 每步: 字里第 s 个码
  %79 = add nuw nsw i32 %67, 1
  %80 = icmp eq i32 %79, 8
  br i1 %80, label %62, label %65
```

内层每步只剩一条 load，取的是 a。packed、scale、bias 的 load 分别在中层、外层的循环头里，一个线程各执行 `16 × groups_per_row` 次和 `groups_per_row` 次。

这段读数的范围是这份 Metal AIR。AIR 是前端优化后的结果，GPU 驱动加载 metallib 时还会再编译一次，那一层的机器码 Apple 不公开。换成 CPU 结论会变：同一形状的循环用 Apple clang 21 在 `-O2` 下编译，汇编里每 128 个元素只剩 48 条取数（原始写法、关掉向量化时是 512 条），实测记录在仓库外笔记《循环中跨迭代重复取数的消除边界》。

### 第 2 版的循环

循环按数据换新的节奏拆成三层：外层按组 g 走，每组取一次 scale、bias；中层按字走，一组 16 个字，每个字取一次 packed；内层从寄存器里的 packed 解出 8 个码，每步只取一次 a。累加顺序仍是 n = 0..N−1，运算式不变。每步取数从 4 次降到 1 + 1/8 + 2/128 ≈ 1.14 次。

模型默认派发第 2 版：`quantized_matmul.cpp` 的 vanilla 分支按 `vanilla_version` 选 kernel 名，默认 2。`quantized_matmul_vanilla(..., vanilla_version=1)` 走回第 1 版，只有对照探针 `probes/week2/day3/5_vanilla_step_scan.py` 用它。

数值核对：先对 5 组形状（M/K/N 为 1/1024/640、1/1024/2560、1/1024/10240、4/512/2560、16/256/1024，seed 0）存下第 1 版的输出，两版重编后各自与它逐位比较，全部逐位相等。Day 2、Day 3 测试各 9 个通过，Day 4 测试 6 个通过。

### 每步时间

`probes/week2/day3/5_vanilla_step_scan.py` 固定 K=1024，扫 N，每步 =（耗时 − 调用开销）÷ N，50 轮取中位，两版在同一进程里走同一条派发路径各测一遍。调用开销约 0.2 ms，本身抖 0.02 ms，除到每步上在 N=640 处就是 30 ns，读数以 N ≥ 5120 为准。三次运行：

| N | 第 1 版 | 第 2 版 |
|---|---|---|
| 5120 | 280 / 242 / 249 ns | 88 / 85 / 85 ns |
| 10240 | 249 / 257 / 246 ns | 85 / 76 / 82 ns |

完整的表在脚本的注释头里。每步从约 250 ns 降到约 83 ns，约 3 倍。改写前写下的预测是「如果时间主要花在等取数上，每步降到 60 到 80 ns，约三倍」，实测 76 到 88 ns，贴着预测区间的上沿。更早的两次单版测量（第 1 版约 240 ns，第 2 版约 86 ns）与这里的数一致。

### 逐行代价

两版各抓一次单 kernel 采样（K=1024、N=2560、60 次 dispatch、带调试行表）。第 1 版采于 2026-11-22，结果在 `docs/evidence/day3-vanilla-k1024-x60-source-costs/`；第 2 版采于 2026-11-23，结果在 `docs/evidence/day3-vanilla-rewrite-k1024-x60-source-costs/`。60 次 dispatch 的 pipeline 时间从 12.70 ms 降到 4.26 ms。两次采样时源文件的行号不同，下面按代码内容对照；占比按时间读，每步约 = 占比 × 该版每步时间（第 1 版取 230 ns，第 2 版取 86 ns）；指令数是归到这一行的静态机器指令条数。

| 这一行在一步里做什么 | 第 1 版占比 | 每步约 | 指令数 | 第 2 版占比 | 每步约 | 指令数 |
|---|---|---|---|---|---|---|
| 解码：移位、掩码、转 float | 记在下一行 | | | 48.0% | 41 ns | 44 |
| 取 scale、bias，w = q*scale + bias | 32.3% | 74 ns | 6 | 24.0% | 21 ns | 45 |
| 取 a，转 float，乘 w，累加进 acc | 24.5% | 56 ns | 6 | 25.0% | 22 ns | 60 |
| 循环控制与下标 | 24.4% | 56 ns | 9 | 2.1% | 2 ns | 16 |
| 算字下标，取 packed | 18.0% | 41 ns | 3 | 0.3% | 0.3 ns | 2 |
| 没有源码行的指令 | 0.9% | 2 ns | 11 | 0.5% | 0.4 ns | 18 |

第 1 版里解码的指令被编译器归到了别的行，表里没有单独的一行。取 packed、scale、bias 的代价从合计约 50% 降到不足 1%。解码器报的静态指令数从 53 条涨到 213 条，第 2 版的三行主循环各挂四五十条指令；AIR 里最内层仍是 8 次的循环，静态指令数涨了四倍，推断是驱动那一层的编译把内层循环展开了，没有读到驱动产物，未核实。

第 2 版现在最大的一行是解码，占 48%，折算每步约 41 ns，而尺子上一次整数或浮点运算是 2 到 3 ns。这个 41 ns 落在哪里，表本身给不出。采样落在哪条指令上，取决于 Apple 的采样器记的是正在执行的指令还是在等操作数的指令；`alu_cost` / `non_alu_cost` 两列的口径也还没有校准。尺子上量过的只有乘加链、整数乘加链和取数链，移位、掩码、整数转 float 这几种运算的单条代价没有单独量过。

### 投影时间与端到端

`profile_week2_kernels`（packed-weights decode 128，warmup 4，iterations 12）的 projections 类从 109259.2 µs（`week2-day3-attribution.json`，第 1 版）降到 40972.8 µs（`docs/evidence/day3-vanilla-rewrite-attribution.json`，第 2 版），2.7 倍。按每 token 约 316 MB 权重算，有效带宽从 3.0 GB/s 升到约 7.7 GB/s，离 roof 70 到 90 仍差约十倍。

端到端用 `bench_course_progression --suite week2`，与 Day 2 基线同配置（input 128、output 129、prefill_logits last、warmup 2、repeats 2）：

| checkpoint | Day 2 基线，第 1 版（`week2-day2-packed.json`） | 第 2 版（`docs/evidence/day3-vanilla-rewrite-e2e.json`） |
|---|---|---|
| packed-weights decode | 6.88 tok/s | 16.35 tok/s |
| kv-cache decode（dense，未改） | 26.70 tok/s | 32.19 tok/s |

没动过的 kv-cache 两次相差约 20%，说明机器状态在两次之间有漂移，跨日比较只看量级。同一次运行里 packed 与 dense 的比值从 0.26 升到 0.51：量化路径仍比 dense 慢一倍，权重字节却只有 dense 的 1/3.8。

## 第 2 版的核心矛盾：硬件没有吃满

第 2 版一步约 83 ns。把一步的 AIR 指令按尺子的数相加：最内层 65 号块共 16 条，去掉 2 个 phi 和 1 条跳转，剩 1 条取 a 和 12 条运算，运算按 2.0 到 3.3 ns、一次 L1 取数按 44 ns 算，合计 68 到 83 ns，与实测 76 到 88 ns 吻合。这个相加默认一步里的指令首尾相接，没有互相重叠，吻合支持它但不证明它。

这笔相加回答了「83 ns 由什么构成」，没有回答「硬件为什么在做这点事时没有吃满」。同一份 60 次 dispatch 的采样 trace（K=1024、N=2560，第 1 版采于 2026-11-22，第 2 版采于 2026-11-23），用 `gpudebug` 读时间线上的整段读数：

| counter | 第 1 版 | 第 2 版 |
|---|---|---|
| GPU Bandwidth | 0.38 GiB/s | 0.60 GiB/s |
| ALU Utilization | 30.26% | 31.37% |
| Instruction Throughput Limiter | 77.32% | 95.59% |
| Instruction Throughput Utilization | 22.12% | 17.06% |
| Integer and Complex Limiter | 56.93% | 96.17% |
| Integer and Complex Utilization | 37.24% | 48.84% |
| Kernel Occupancy | 93.94% | 27.24% |

读数的范围是整段时间线，包含 dispatch 之间的空档，也只采样了部分核，所以 GPU Bandwidth 的绝对值（不到 1 GiB/s）与前面端到端折算的约 7.7 GB/s 不可比，只能在这两份同口径的 trace 之间比较。

两份读数里带宽离 roof 都差两个数量级，ALU Utilization 都停在 30% 出头。第 2 版的 Instruction Throughput Limiter 升到 95.59%，Utilization 却降到 17.06%：按 Apple 对两个名字的定义字面读，指令几乎总在被尝试处理，真正被处理的时间只有六分之一。这与第 1 版的形状相同，只是落差更大。第 2 版的取数少了很多，带宽、ALU、指令处理三条线却都没有被填满，这就是眼下要追的矛盾。

第 2 版的 Kernel Occupancy 从 93.94% 降到 27.24%，两版派发的几何相同，这个变化没有解释。它是这次读数里唯一与第 1 版差别很大的量，原因未查。

这几个读数只说明「没有吃满」。它们不指出哪一处限制了发射，指出这一点需要一个在不同解释下取值不同、且独立于这些整机读数的观测量，目前没有选定。

## 当前实现的位置

现在这版 matvec 是学习过程中逐步简化的结果：一个 threadgroup = 一个 SIMD group = 一个输出（32 线程），每 lane 每拍取 1 字。它是个正确、最简的纯 GEMV，没有任何跨输出或跨行的复用。

已知的设计选择有三处：每 SIMD group 的输出数取 1、每拍取字数取 1、每 threadgroup 的 SIMD group 数取 1。它们都是可调旋钮，各自的效果还没单独测过。差距由哪处贡献、如何调，属于待测问题，不在这里预判。

## 接下来的取证据顺序

参考实现作为黑盒，不打开、不照抄、不作为理由。

到 2026-11-23 为止，vanilla 的第 2 版把一步从约 250 ns 降到约 83 ns，有效带宽约 7.7 GB/s，离 roof 仍差约十倍。还没有解释的是两处：解码那一行（移位、掩码、转 float）占 48%，折算每步约 41 ns，而尺子上一次运算 2 到 3 ns；一步里只剩一次取 a 和十几条运算，合计仍要 83 ns。往下追的顺序：

1. 给尺子补上缺的几格：移位、掩码、整数转 float 的单条代价，做法同 `probes/week2/day2/6_mtl_latency_chase.mm` 里的乘加链。
2. 校准逐行代价的口径：用 `mx.fast.metal_kernel` 写只做相互依赖的乘加、只做相互依赖的取数两个 kernel，走同一套 `start_capture` 与采样流程，看采样落在哪一行、`alu_cost` / `non_alu_cost` 各装什么。解码那一行的 41 ns 要等这一步之后才能解读。
3. 读出 Shader Execution History 里黄、灰条纹的状态名和时间轴口径，看一个线程在一步里处于执行还是等待。这一步要真实鼠标悬停，由人来做。

上一节的矛盾（带宽、ALU、指令处理三条线都没有填满）需要一个独立于整机读数的观测量，选哪一个由推理决定，这里不预设。

每个改 kernel 的实验事先写下对每步时间的预测，用 N 扫描检验；落地后回跑 `profile-week2-kernels` 与 `bench_course_progression`，确认 projections 下降、端到端 decode 跟着上去。

## 待验证 / 未知

- 带宽分解模型在 vanilla 上是否成立：2026-11-22 的扰动三显示每步时间与数据所在层级无关，「每步等一次 DRAM 往返」已被推翻；一步 230 到 320 ns 由什么构成：第 2 版去掉重复取数后降到约 83 ns（约 3 倍）；剩下的 83 ns 中解码一行占 48%，它与尺子上几纳秒一次运算之间的差，未解释。
- 一步里的四次取数在硬件上是否依次等待：推断，未直接测。
- 第 1 版采样里循环控制那一行（源码只有 `for (int n = 0; n < N; ++n)`）挂 9 条机器指令、占 24.4%，解码的移位掩码被归到了别的行：驱动生成的机器码看不到。AIR 里一步是 4 条取数加 26 条其他指令（含 2 个 phi 和跳转），和这 9 条对不上。
- 采样落在哪条指令上，是正在执行的指令还是在等操作数的指令：未校准。
- 尺子上移位、掩码、整数转 float 的单条代价：未量，现在只有乘加链、整数乘加链和取数链。
- 第 2 版的静态指令数从 53 条涨到 213 条，是否因为驱动把内层循环展开：未核实。
- Shader Execution History 里黄、灰条纹对应的线程状态，以及时间轴 0–100% 的口径：未读。
- x≠0 的线程按代码在循环前返回，执行历史里却有条纹：未解释。
- 逐行代价中 `alu_cost` 是否包含等操作数的时间：Apple 定义未核实。
- 单次、20 次 dispatch 的 trace 采样后解不出逐行代价的原因：未查。
- 3 GB/s 的十倍缺口落在哪个前提上：未测。
- 我们这版离上限的差距由每 SIMD group 输出数 / 每拍字数 / 每 threadgroup 的 SIMD group 数各占多少：未拆。
- 56 tok/s 到 MLX 的 167.91 之间可追回的那部分：未定位。
- 全文标"预测"的段落记为推断，实验后用实测数字替换或推翻。
