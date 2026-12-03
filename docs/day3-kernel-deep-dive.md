# Decode Matvec 内核深度分析

## 这份文档回答什么

这份文档记录一条自举的优化路线：量化矩阵乘在 decode 形状（M=1）下，从一个朴素实现出发，每一版的改动都由上一版暴露出的、可以复核的证据推出。证据来自自己写的探针、本机实测的尺子和现有的剖析工具；改动由 owner 提出，先写预测，再用测量判定。

路线上有两类参照，作用不同。MLX 自带的量化 kernel 是性能基准：同一台机器、同一个 0.6B 模型上，它的 decode 是 167.91 tok/s，这个数说明当前实现离一个已经被做到的速度还有多远。它的源码不打开，设计不照抄，也不拿来当某次改动的理由；标准库的实现也不代表这台机器的上限。上限由本机硬件给出：参考带宽 70 到 90 GB/s，参考浮点吞吐 3.22 TFLOPS，都来自 `docs/week2-bottleneck-ladder.md` 的实测。每一版的好坏最终用「工作量 ÷ 实测时间」与这两个上限的比值衡量。

文档按时间记录了两段工作。「现状」到「这一轮的产物」是一个 matvec kernel（一个 SIMD group 算一个输出）：它把端到端 decode 从 6.88 提到 56.23 tok/s，但设计直接取自讲义，没有经过自己的推导，不符合上面的路线，所以回退。「vanilla 一步的代价」到末尾是回到朴素实现之后自己走的路：先量出单线程一步的代价，数出重复取数，改出第 2 版；再把 counter、逐行代价和 AIR 合起来，换掉整数转 float，得到第 3 版。文末的三版对照记录每次判断怎样被下一份证据修正。

走到第 3 版的位置是：用 GPU 时间戳实测，K=16384、N=2560、M=1 时一次 dispatch 在 GPU 上执行 1.51 到 1.71 ms，有用字节 22.3 MB，GPU 端有效带宽约 13 到 15 GB/s，离参考带宽差 5 到 7 倍。这段差距落在 kernel 自身的 GPU 执行里，调用路径另占约 0.3 到 0.5 ms。随后按 32-lane SIMD 发射粒度重算下界并补读 command 级 counter，定位到 M=1 下每束仅 2/32 lane 活跃；第 4 版仅对调 `tid.x/tid.y` 绑定与派发维度，将 K=16384、M=1 的 GPU 时间压到 0.26 到 0.33 ms（有效带宽 68 到 87 GB/s），0.6B 端到端 decode 从 26.97 升至 61.14 tok/s、prefill 从 494.33 升至 821.01 tok/s，见「第 4 版：按硬件计费粒度重算下界与对调线程映射」。

端到端与单 kernel 微基准在文中承担不同职责。端到端时间包含模型里的全部 kernel、CPU 工作和 dispatch 之间的空档，用来判断哪类部件值得继续优化。单 kernel 微基准只包含指定形状下的目标算子，用来计算工作量、下界和有效速率。第 3 版的下界分析采用后一种口径；其中 K=16384 是扫描探针人为选择的最大档，用来让 kernel 时间明显超过调用开销，不表示模型中的每层都有这个形状。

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

第 1 版的诊断本应从多资源执行下界开始：

$$\text{总时间} \ge \max\left(\max_{r=1..s} \frac{W_r}{C_r},\; D\right)$$

其中 $C_r$ 是第 $r$ 项主动服务资源的整机供给速率，$W_r$ 是整批任务在该资源上的累计工作量，$D$ 是单条最长串行依赖链（关键路径）的时间。对任意一版 vanilla，M 是激活行数，N 是每个输出的点积长度，K 是输出个数；一个输出使用 1360 B 的 packed 权重、scale 与 bias，内层循环的浮点运算条数从对应版本的 AIR 数出。按有用工作量先算出两条硬件下界：

```text
内存下界 = M、K、N 所决定的有用字节数 ÷ 本机参考带宽
算力下界 = 每个输出的步数 × 每步 FLOP × 输出总数 ÷ 本机参考浮点吞吐
```

实测 kernel 时间分别除以这两个下界，得到有效带宽与有效浮点吞吐；它们再与本机在合适负载下测得的 70 到 90 GB/s、3.22 TFLOPS 对照。这个对照先回答「当前实现距离机器已经展示过的能力有多远」，后续的 counter、逐行代价与源码干预再回答「哪项机制造成了差距」。

下界分两层。上面两条按有用工作量算，给出问题本身的硬件下界；要判断当前写法贴在哪条资源上限上，还需按硬件实际计费单位算当前实现下界。外部内存按 128 B cache line 计费，GPU 算术流水线按 32-lane SIMD group 发射，一条指令无论组内有多少 lane 活跃都占一次发射槽。第 1 版起 `quantized_matmul.cpp` 在 M≤16 时就把线程组设为 16×64（x 沿 m，y 沿 k），M=1 时每个 SIMD group 里只有 2 个活跃 lane、30 个被屏蔽，同一份 trace 的 command 级 counter 也一直记录着约 93.7% 的 `Kernel ALU Inefficiency`。第 1 版当时直接进入在途字节与 timeline 级 counter 分析，缺了计费下界估算，也未枚举全部工具层级，直到第 3 版才补齐，诊断顺序在这里失置。推导与数据见文末「第 4 版：按硬件计费粒度重算下界与对调线程映射」。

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

这里补一条事后核出的查证边界：上面判定「工具区分力耗尽」时，只检查了 `timeline` 这一层的整机聚合 counter，尚未枚举同一份 trace 在 `gpudebug` 里暴露的 `command` 级 counter（含 `Kernel ALU Inefficiency`）与热力图视图（含 `Thread Divergence`）。否定一个工具还有可用读数之前，必须先列出它暴露的全部层级，并把结论限定在已核对的层级之内，见文末「command 级 counter 补读与查证边界」。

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

## 第 2 版：单线程一步已精简，整机吞吐停在 roof 的十分之一

第 2 版一步约 83 ns。把一步的 AIR 指令按尺子的数相加：最内层 65 号块共 16 条，去掉 2 个 phi 和 1 条跳转，剩 1 条取 a 和 12 条运算，运算按 2.0 到 3.3 ns、一次 L1 取数按 44 ns 算，合计 68 到 83 ns，与实测 76 到 88 ns 吻合。这个吻合有两个前提。其一，相加默认一步里的指令首尾相接，没有互相重叠。其二，实测值来自 K=1024 的改步数扫描，是「一步的时间 ÷ 平均并发」乘 1024，只有平均并发等于 1024 时才是一个线程单独走一步的时间（见下文「每多一个输出多花 155 ns 由什么构成」）。从代码看，一步之内已经没有多余的取数，运算也都是解码和乘加本身要做的。

同一时间的整机读数来自单 kernel 采样 trace（K=1024、N=2560、60 次 dispatch，两版各一份）：

| counter | 第 1 版 | 第 2 版 |
|---|---|---|
| Kernel Occupancy | 93.94% | 27.24% |
| Occupancy Manager Target | 99.96% | 30.61% |
| Instruction Throughput Limiter / Utilization | 77.32% / 22.12% | 95.59% / 17.06% |
| Integer and Complex Limiter / Utilization | 56.93% / 37.24% | 96.17% / 48.84% |
| ALU Utilization | 30.26% | 31.37% |
| GPU Bandwidth | 0.38 GiB/s | 0.60 GiB/s |

读数的范围是整段时间线，包含 dispatch 之间的空档，所以带宽的绝对值与端到端折算的数不可比。全部 28 个有读数的 counter、Apple 的定义和静态统计在 `docs/evidence/day3-vanilla-counters.md`。

ALU Utilization 两版都在 30% 出头，带宽都远离 roof。按 Apple 的定义，Limiter 是指令被尝试处理的时间占比，Utilization 是指令被处理的时间占比；第 2 版的 Instruction Throughput Utilization 约为 Limiter 的六分之一。两版之间变化最大的是 Kernel Occupancy，与 Occupancy Manager Target 一起从 94% 和 100% 降到 27% 和 31%，实际占用略低于各自的目标，降的是目标本身。同一份采样的静态统计里 Temp registers 从 13 变成 42。

Occupancy 在这里是一个中间状态：寄存器、线程组资源、网格规模与调度决定能驻留多少工作，驻留量再影响可以隐藏多少等待。这个读数没有指出上游由哪项资源决定，也没有证明下游性能受驻留量限制。第 1 版的 Occupancy 接近 94% 却仍然最慢，已经说明高占用不能保证高性能；第 2 版占用大降而时间缩短，说明这次改动减少的工作量和等待超过了驻留下降的影响。目标为什么降、与寄存器数有没有关系，以及第 2 版提高驻留后能否继续变快，都没有测。跨版本差值只能把这个现象留成待解释项，因果判断需要同一版本里只改变驻留条件的干预。

这些 counter 是整段采样的平均，只在 K=1024 一个点上采过。线程数变化时时间怎样变化，由下面的扫描回答。

### 一次 dispatch 启动多少线程

两版走同一段派发代码（`src/extensions/src/quantized_matmul.cpp:220-222`）：

```
组数     = (⌈M/16⌉, ⌈K/y⌉)
每组线程 = (16, y)，y = 每组线程上限 ÷ 16
```

一次 dispatch 是调用一次 `dispatch_threadgroups`，它把全部线程一次交给 GPU。K 是 b 的行数（代码里的 `b.shape()[0]`），一行是一个输出，一个输出由一个线程算完。N 是 a 的列数（`a.shape()[1]`），也是一个线程要走的步数。代码只决定启动多少线程，哪些先跑、同时驻留多少由驱动和硬件决定。

### 第 2 版的 K 扫描：时间先平，后随 K 线性增长

固定 N=2560、M=1，只改 K。每个线程的活不变（2560 步），变的是输出个数。事前预测（owner，2026-11-24）：两版形状相近，吞吐先涨后平，总时间先平后涨；单个任务的时延变短后，平台比第 1 版高。

每个 dispatch 的时间这样量：连续发 20 次的总时间除以 20，25 批取中位数，独立跑三次再取中位。表里是不扣调用开销的原始墙钟时间，单位 µs。同一协议下一次空调用（4 个数加 1）三次分别是 169、152、130 µs。

| K | 第 1 版 µs | 第 2 版 µs | 第 2 版每多一个输出多花 ns |
|---|---|---|---|
| 1 | 338.0 | 191.2 |  |
| 4 | 344.9 | 173.8 |  |
| 16 | 314.9 | 171.8 |  |
| 64 | 506.6 | 252.1 |  |
| 256 | 528.4 | 270.1 |  |
| 1024 | 849.9 | 372.7 | 134 |
| 2048 | 1424.4 | 595.3 | 217 |
| 4096 | 2301.3 | 915.0 | 156 |
| 8192 | 4103.0 | 1517.6 | 147 |
| 16384 | 7885.8 | 2788.9 | 155 |

最后一列是相邻两行的时间差除以 K 的差。

![K 扫描：上图横轴按 K 的比例，下图横轴按 log2(K)](evidence/day3-vanilla-kscan.svg)

图由 `probes/week2/day3/7_kscan_plot.py` 从三版并排运行的原始输出 `docs/evidence/day3-vanilla-kscan-v123.txt` 直接生成，每个点取 2026-11-25 两次运行的中位数；这轮没有测 K=4 与 K=64，图中不补这两个点。复跑扫描用 `PYTHONPATH=$PWD:$PWD/src .venv/bin/python probes/week2/day3/11_vanilla_kscan.py`。前面的两版表格来自较早的三次运行，保留在 `docs/evidence/day3-vanilla-kscan.txt`，两套采集批次分开解释。

K 从 1 到 256，第 2 版每次 170 到 270 µs，与空调用同量级。墙钟包含 CPU 发起一次调用的固定开销，这一段的 GPU 时间被它盖住，只读得出一个上界：墙钟里包含 GPU 时间，所以 K=16 时 GPU 上的全部工作在 172 µs 内做完。

K 不小于 1024，时间随 K 线性增长。用这五个点做最小二乘，第 2 版每多一个输出多花 155 ns，直线延长到 K=0 处是 254 µs，五个点离直线最远 40 µs；第 1 版每多一个输出多花 454 ns，延长到 K=0 处是 429 µs，最远 65 µs。每多一个输出多花的时间取倒数就是吞吐的上限：第 2 版约 6453 个输出/ms，第 1 版约 2202 个。每个输出读约 1360 B（packed 1280 B，scale 与 bias 共 80 B），第 2 版约 8.8 GB/s，是 roof（70 到 90 GB/s）的十分之一。

第 2 版把一步从 250 ns 降到 83 ns，每多一个输出多花的时间从 454 ns 降到 155 ns，两者都降了约三倍。

复跑命令（仓库根目录）：

```sh
PYTHONPATH=$PWD:$PWD/src .venv/bin/python - <<'PY'
import statistics, time
import mlx.core as mx
from tiny_llm.quantize import quantized_matmul_vanilla

R = 20   # 每批连续 dispatch 次数
def t_batch(fn):
    mx.synchronize(); t0 = time.perf_counter()
    for _ in range(R): fn()
    mx.synchronize()
    return (time.perf_counter() - t0) * 1e3 / R

def bench(fn, warmup=3, iters=25):
    for _ in range(warmup): fn()
    s = sorted(t_batch(fn) for _ in range(iters))
    return statistics.median(s), s[6], s[18]

N = 2560
tiny = lambda: mx.eval(mx.zeros((4,)) + 1)
with mx.stream(mx.gpu):
    for rep in range(3):
        o = bench(tiny)[0]
        print(f"--- run {rep + 1}  empty call {o * 1e3:.1f} us")
        print("     K       v1 us (p25-p75)          v2 us (p25-p75)")
        for K in (1, 4, 16, 64, 256, 1024, 2048, 4096, 8192, 16384):
            mx.random.seed(0)
            w = mx.random.normal((K, N)).astype(mx.bfloat16)
            x = mx.random.normal((1, N)).astype(mx.bfloat16)
            wq, sc, bi = mx.quantize(w, group_size=128, bits=4); mx.eval(wq, sc, bi, x)
            f = lambda v: mx.eval(quantized_matmul_vanilla(sc, bi, 128, 4, x, wq, transpose_b=True, vanilla_version=v))
            a = bench(lambda: f(1)); b = bench(lambda: f(2))
            q = lambda s: f"{s[0] * 1e3:8.1f} ({s[1] * 1e3:6.1f}-{s[2] * 1e3:6.1f})"
            print(f"  {K:>6}  {q(a)}   {q(b)}")
PY
```

更早的两次扫描（200 轮和 300 轮，每次调用单独计时再扣开销）形状相同；K 不超过 256 时那两次的净时间落在开销的抖动里，所以换成现在的协议。

### 每多一个输出多花 155 ns 由什么构成

一次 dispatch 有 K 个输出要算。「扰动一」用 Little 定律把它的时间写成 T = K·W̄/L̄，这条关系按定义成立，L̄ 就是由另外三个量算出的平均并发。换成本节的说法：

```
一次 dispatch 的时间 = 输出个数 × 一个输出从开始到算完的时间 ÷ 平均同时在算的输出个数
```

K 不小于 1024 那段，时间随 K 线性增长。在平均并发不再随 K 变化的区间里，对相邻两个 K 用这条关系相减：

```
每多一个输出多花的时间 = 一个输出从开始到算完的时间 ÷ 平均同时在算的输出个数
```

155 ns 是这样一个比值。它可以是「一个输出算 0.2 ms，同时算约 1300 个」，也可以是「一个输出算 0.4 ms，同时算约 2600 个」，两种情况下需要修改的地方不同。

改步数的扫描（K 固定 1024，改 N）给出的每步 83 ns 也是同一种比值：一次 dispatch 的时间 = 1024 × N × 一步的时间 ÷ 平均并发，对 N 求斜率得到的是「一步的时间 ÷ 平均并发」再乘 1024。只有平均并发恰好等于 1024 时，83 ns 才是一个线程单独走一步的时间。所以 2560 × 83 ns = 0.21 ms 也只在这个前提下是一个输出单独算完的时间。

两条扫描都只给出比值。比值本身没有可以对照的硬件上限，单凭它无法判断 155 ns 偏大还是偏小。拆成两个因子以后，每个因子各有对照：一个输出算完要多久可以对尺子（步数 × 每条指令的代价），同时在算几个可以对硬件能驻留的线程数。目前两个因子都没有测，吞吐停在约 6453 个输出/ms 是其中哪一个造成的，没有证据。

拆开比值需要只含其中一个因子的读数，可选的有三种：

- 只派 1 个输出（K=1）。同时在算的按构造只有 1 个，trace 里这次 dispatch 的 GPU 时间就是一个输出单独算完的时间。墙钟读不出它，因为墙钟的主要部分是约 150 µs 的 CPU 调用开销。本机读单个 dispatch GPU 时间的先例有两个：`gpudebug` 重放（条件与普通运行不同）和 `probes/week2/day1/4_axpby_control.mm` 那样直接用 Metal 派发，都还没有在第 2 版上用过。
- 让线程自己记下进入和退出的时间，直接得到负载下一个输出算完的时间。这需要改 kernel；Metal 里线程内读时钟的函数在本机能否使用，未核对。
- 在 K 大的 trace 里读同时驻留的线程数，得到平均并发。现成的读数是 Kernel Occupancy，它是占用 shader core 资源的百分比，与同时在算的输出个数怎样换算没有核对；M=1 时每个 SIMD group 的 32 个线程只有 2 个在算（「Xcode 的 Heat Map 与 Shader Execution History」），占用与平均并发之间至少隔着这一层。

第一种读数要和负载下的时间配合使用：用它除以 155 ns 得到平均并发，前提是负载下一个输出算完的时间与单独跑时相同。这个前提由第二、三种读数检验。

owner 的判断（2026-11-24）：左段受单个输出的时延限制，右段受吞吐上限限制；第 2 版的取数已经很少，大部分是运算。如果负载下一个线程走完全程的时间不随 K 增加，右段吞吐停住，与「指令已经精简、ALU 与带宽都没有吃满」放在一起解释不通。这条判断依赖「负载下单个输出的时间不变」，这个前提还没有读数。

这一节的诊断为什么在这里停住、第 1 版那几步为什么推得动，以及同一套步骤放到 Go 服务里怎么走，写在 `docs/performance-attribution-layers.md`「vanilla 与一个 Go 服务里的逐轮观测」。

## 第 3 版：一条执行流水线占满，解码不再做整数转 float

拆两个因子的三种读数都要新工具或改 kernel。在那之前，已有的 counter 里有一项与「第 2 版各项资源都低」的说法对不上：Integer and Complex Limiter 96.17%。Apple 对它的定义原文是「100% 表示 Integer and Complex 执行流水线已满载，不能再并行处理更多 Integer and Complex 指令」。它是第 2 版读数里唯一贴近上限的执行部件，ALU Utilization 31%、带宽离 roof 两个数量级都是在它旁边读到的。这个读数此前只在 K=1024 一个点上采过，K=1024 时第 2 版是否已到吞吐停住的那一段，也只有 K 扫描的直线可以参照。

### 同一个 counter 在 K=16384 上

2026-11-24 对模型路径的第 2 版另抓 K=1024 与 K=16384 两份单 kernel trace（N=2560、M=1、60 次 dispatch），按「单 kernel 采样剖析：工具链怎么走通」的命令重放采样。K=1 那份重放在 `profile run` 上 40 分钟没有输出，被手动终止，原因未查。

| counter | K=1024 | K=16384 |
|---|---|---|
| Integer and Complex Limiter / Utilization | 96.09% / 48.79% | 97.87% / 49.66% |
| Instruction Throughput Limiter / Utilization | 95.75% / 17.04% | 97.66% / 17.34% |
| Compute Shader Launch Limiter | 88.81% | 99.29% |
| Kernel Occupancy / Occupancy Manager Target | 26.44% / 29.99% | 28.57% / 28.78% |
| ALU Utilization | 31.34% | 31.90% |
| F32 Limiter / Utilization | 31.69% / 27.81% | 32.25% / 28.31% |
| GPU Bandwidth（读） | 0.60（0.32）GiB/s | 6.21（5.93）GiB/s |

K=1024 一列与 2026-11-23 那份 trace 的读数相差不到 1%。两个 K 都落在 K 扫描的右段，读数几乎不变，这一组对照只说明右段内部各处压力稳定，区分不了 Integer and Complex 与吞吐停住是否有关。

### 只换掉整数转 float

区分要靠干预。`docs/evidence/day3-vanilla-air/v2.ll` 的 65 号块里，解码一行编出四条指令：`shl`、`lshr`、`and` 三条整数运算，加一条整数转 float `air.convert.f.f32.u.i32`。整数运算已在 Integer and Conditional 子块里另有计数（第 2 版 11%），所以先换的是转 float 这一条。float 2²³ 的位模式是 `0x4B000000`（指数 150、尾数全 0），在这个指数下尾数最低位代表 1.0；把 0 到 15 的码按位或进尾数低 4 位，得到的 float 恰好是 2²³ + q，再减去 2²³ 得到 q。两步都没有舍入，结果与 `float(q)` 逐位相同。

`probes/week2/day3/8_decode_convert.py` 用 `mx.fast.metal_kernel` 复刻第 2 版，派发几何照抄扩展，A 是原写法，B 只换这一处。四档 K 上 A、B 与扩展的输出逐位相等，A 的时间与扩展一致：

| K | 扩展第 2 版 µs | A µs | B µs | B/A |
|---|---|---|---|---|
| 1024 | 400 / 332 | 360 / 350 | 288 / 280 | 0.80 |
| 4096 | 922 / 901 | 893 / 917 | 681 / 655 | 0.71 到 0.76 |
| 16384 | 2785 / 2924 | 2880 / 2890 | 2085 / 1989 | 0.69 到 0.72 |

每格两次运行，协议同 K 扫描（连续 20 次 dispatch 取平均，25 批取中位）。K=256 一格两次是 712 与 1029 µs，落在调用开销的抖动里，不列。右段每多一个输出多花的时间从约 161 ns 降到 109 到 114 ns。

B 在 K=16384 的 counter（`capture-v2probeB-k16384-x60/`）：

| counter | 第 2 版（A） | B |
|---|---|---|
| Integer and Complex Limiter / Utilization | 97.87% / 49.66% | 48.12% / 34.55% |
| F32 Limiter / Utilization | 32.25% / 28.31% | 89.47% / 68.85% |
| ALU Utilization | 31.90% | 52.07% |
| Instruction Throughput Utilization | 17.34% | 28.29% |
| GPU Bandwidth | 6.21 GiB/s | 9.91 GiB/s |
| Kernel Occupancy | 28.57% | 30.51% |
| 静态 Instructions / Temp registers | 192 / 42 | 186 / 45 |

只动一条指令，Integer and Complex Limiter 减半，时间降约三成，ALU 与带宽跟着上升。由此推断两件事：本机的整数转 float 走 Integer and Complex 流水线，Apple 的文档里没有查到明写；第 2 版右段的吞吐受这条流水线限制。压力随即移到 F32：Limiter 89.47%。带宽 9.91 GiB/s 仍离 roof 很远。

### 从读数缩到一条指令

缩小范围用到的三份读数在 2026-11-23 都已存在，各自缩小一层。counter 缩到一条流水线：Integer and Complex Limiter 96% 到 98%，同一张表里 Integer and Conditional 只有 11%。逐行代价缩到一行源码：第 2 版占比最高的是解码 `q = float((packed >> (4*s)) & 0xF)`，48%，「待验证 / 未知」里一直挂着它与尺子上一次运算 2 到 3 ns 的差。AIR 缩到指令：这一行在 `v2.ll` 的 65 号块里编成 `shl`、`lshr`、`and` 三条整数运算和一条 `air.convert.f.f32.u.i32`。

从四条里挑出转换一条是推断。移位与掩码属于简单整数运算，推断记在 Integer and Conditional 上，那条只有 11%；类型转换在一般 GPU 上的吞吐低于普通算术（NVIDIA 公开的指令吞吐表如此），Apple 没有公开 M4 上的归类。推断由上面的干预检验：只换这一条，读数按预测移动；若读数不动，下一个候选是移位。逐行占比单独用不够稳，第 1 版的采样把解码的指令归到了别的行；AIR 补上的是这一行确实编出了一条独立的转换指令，编译器没有把它消掉。

这几份读数此前没有放在一起看，原因在叙述：第 2 版一节把整张 counter 表概括成「各项资源都低」，96% 被这个概括吸收，没有被当作与之对不上的读数去追。

### 吞吐受限：一条流水线的服务速率先到顶

`docs/performance-attribution-layers.md`「划分从哪里来」把 Little's law 用在一个服务部件上，区分出延迟受限与吞吐受限：在途数低于「服务速率 × 延迟」时，加并发能抬吞吐；超过以后吞吐钉在服务速率上，多出来的在途数只延长停留时间。这里把 Integer and Complex 流水线当作那个部件。

第 2 版右段落在吞吐受限一侧。按「每多一个输出多花 155 ns 由什么构成」的关系，斜率等于一个输出算完的时间除以平均并发。吞吐被一条共享流水线钉住时，这个比值等于每个输出占用该流水线的时间，由服务速率决定；驻留更多线程只让每个线程排更长的队，一个输出算完的时间随平均并发一起变长，比值不变。所以在这一段，拆开「一个输出的时间」与「平均并发」两个因子不再决定下一步，决定下一步的是哪条流水线的服务速率先到顶。这个读法与三个读数相容：K=1024 与 K=16384 两份 counter 几乎相同；右段时间与 K 成正比；ALU Utilization 31% 与 Integer and Complex 98% 并存，因为 ALU Utilization 是几条子流水线合起来的平均，窄的一条占满时，宽的 F32 有大半时间等发射，平均值偏低。「发射按程序顺序进行、排在转换后面的乘加也跟着等」这一前提来自一般 GPU 知识，Apple 没有公开 M4 的发射规则。

第 1 版没有暴露这条流水线：每步 4 次取数，Integer and Complex Limiter 只有 57%。去掉重复取数以后，每步剩下的几乎都是运算，下一个占满的部件才露出来。

### 第 3 版落地

`src/extensions/src/quantized_matmul.metal` 新增 `quantized_matmul_vanilla_w4a16_g128_v3`，循环与第 2 版相同，解码一行改成按位或加浮点减法；`vanilla_version` 接受 1 到 3，默认 3，模型路径派发第 3 版。`docs/evidence/day3-vanilla-air/v3.ll` 的 65 号块里，`air.convert.f.f32.u.i32` 换成了 `or i32 %70, 1258291200`、`bitcast`、`fadd float %72, -2^23` 三条，其余指令与第 2 版相同；`bitcast` 只改类型解释。

`probes/week2/day3/5_vanilla_step_scan.py` 三版并排，K=1024，三次运行：

| N | 第 1 版每步 ns | 第 2 版每步 ns | 第 3 版每步 ns |
|---|---|---|---|
| 5120 | 251 / 242 / 251 | 90 / 100 / 89 | 61 / 68 / 54 |
| 10240 | 247 / 258 / 244 | 85 / 82 / 82 | 60 / 57 / 56 |

三版输出逐位相等，第 3 版对 `mx.quantized_matmul` 的最大绝对误差不超过 0.0005。每步从约 83 ns 降到约 58 ns。这些「每步」与第 2 版一样，是 K=1024 时由总时间除出来的平均，只有平均并发等于 1024 时才是一个线程单独走一步的时间。Day 2、Day 3、Day 4 测试各 9、9、6 个通过。

端到端用同一配置（`bench_course_progression --solution tiny_llm --suite week2`，input 128、output 129、prefill_logits last、warmup 2、repeats 2）测于 2026-11-24：packed-weights decode 26.58 tok/s（`docs/evidence/day3-vanilla-v3-e2e.json`）。第 2 版的 16.35 tok/s 测于 2026-11-23，前文记过两次运行之间未改动的 kv-cache 相差约 20%，所以这两个历史读数只按量级比较。

2026-11-25 用临时 `sitecustomize` 设置 `VANILLA_VERSION`，在同一台机器上交替运行第 2、3 版。packed decode 依次为第 2 版 14.88、第 3 版 23.35、第 2 版 17.04、第 3 版 24.45 tok/s；相邻两组的比例分别为 1.57 和 1.44。同期 dense 对照在 23 到 37 tok/s 之间漂移，因此这里只采用交替组的方向和量级。第 3 版的 kernel 归因仍显示 projections 占 75.9%（24021 µs，`docs/evidence/day3-vanilla-v3-attribution.json`），所以下一轮的诊断对象仍是这个 kernel。

## 三版对照：数据怎样改变下一次决策

三版在同一个工况 K=1024、N=2560、M=1、60 次 dispatch 下各有一份带采样的 trace。时间与 counter 必须放在一起，才能看见一次改动同时推动了哪些读数。时间列来自 K 扫描和 `probes/week2/day3/10_v3_dependency.py` 的扩展调用计时，不与 counter 共用采样窗口；三份 trace 也在不同时间采集，机器上的其他负载没有统一控制，所以跨版本只读方向和量级。

| 读数 | 第 1 版 | 第 2 版 | 第 3 版 |
|---|---:|---:|---:|
| K=1024 墙钟时间（µs） | 849.9 | 372.7 | 334.2 / 348.4 |
| Active Cores | 98 | 99 | 98 |
| Kernel Occupancy | 93.94% | 27.24% | 26.28% |
| Occupancy Manager Target | 99.96% | 30.61% | 30.31% |
| Instruction Throughput Limiter / Utilization | 77.32% / 22.12% | 95.59% / 17.06% | 94.15% / 27.08% |
| Compute Shader Launch Limiter | 89.09% | 88.87% | 88.17% |
| F32 Limiter / Utilization | 18.30% / 9.31% | 31.71% / 27.84% | 87.93% / 65.86% |
| Integer and Complex Limiter / Utilization | 56.93% / 37.24% | 96.17% / 48.84% | 46.43% / 33.13% |
| Integer and Conditional Limiter / Utilization | 40.93% / 32.59% | 10.99% / 10.49% | 20.53% / 17.23% |
| Address Generation Limiter / Utilization | 40.38% / 37.23% | 8.76% / 8.28% | 15.25% / 13.05% |
| Control Flow Limiter / Utilization | 16.10% / 9.32% | 1.75% / 1.35% | 2.83% / 2.13% |
| ALU Utilization | 30.26% | 31.37% | 49.83% |
| GPU Bandwidth（GiB/s） | 0.38 | 0.60 | 2.65 |
| GPU Read / Write Bandwidth（GiB/s） | 0.11 / 0.27 | 0.32 / 0.28 | 0.53 / 2.12 |
| MMU Limiter / Utilization | 0.08% / 0.08% | 0.12% / 0.12% | 0.53% / 0.53% |
| Last Level Cache Limiter / Utilization | 0.47% / 0.47% | 1.27% / 1.27% | 2.36% / 2.36% |
| L1 Eviction Rate | 未读到 | 0.00 | 0.00 |

counter 原件分别是 `capture-vanilla-k1024-dbg-x60/`、`capture-vanilla-rewrite-k1024-dbg-x60/`、`capture-v3-k1024-dbg-x60b/`。读数覆盖整段采样时间线，包含 dispatch 之间的空档；带宽列不能与端到端有效带宽直接比较。

第 1 版到第 2 版的决策来自工作量的变化。源码计数发现 10240 次取数中有 7320 次重复读取上一步的地址，于是把 packed、scale、bias 的取数提出最内层循环。事前预测每步降到 60 到 80 ns，实测 76 到 88 ns，输出逐位相等。这个改动把每步时间降到约三分之一，同时把 Integer and Complex Limiter 从 56.93% 推到 96.17%，下一条窄流水线因此暴露。Occupancy 同期从 93.94% 降到 27.24%，它与性能变化方向相反，不能解释这次加速；目标下降的上游原因仍待查。

第 2 版到第 3 版的决策来自三层读数的收敛。Integer and Complex 接近满载，逐行代价把 48% 归到解码一行，AIR 显示这一行含一条独立的整数转 float。单变量干预只换掉这条转换，K=16384 的时间下降约三成，Integer and Complex Limiter 从 97.87% 降到 48.12%，F32、ALU、Instruction Throughput Utilization 与带宽随吞吐上升。这组干预确认了转换对第 2 版右段吞吐的因果作用。第 2、3 版的 Occupancy 都约为 27%，Compute Shader Launch Limiter 都约为 89%，说明这次收益不要求这两个读数先发生变化；它们是否还限制第 3 版的剩余性能，需要另外的干预回答。

### 第 3 版仍未解释的差距

下界计算从微基准的张量形状开始。`probes/week2/day3/11_vanilla_kscan.py` 固定 N=2560、M=1，扫描时构造 `(K,N)` 的权重和 `(M,N)` 的激活，所以 K=16384 这一档计算 `(1,2560) × (2560,16384)`，得到 16384 个输出，每个输出走完长度为 2560 的点积。扩展在 `quantized_matmul.cpp:146-150` 也从数组形状读取同一组定义：M 是激活行数，N 是点积长度，K 是权重转置存放后的行数。

`docs/evidence/day3-vanilla-air/v3.ll` 的 65 号块显示，每个点积元素有一条解码 `fadd` 和两条 `fmuladd`。一次 FMA 记作两次浮点运算，因此每步是 1+2+2=5 FLOP；`fpext` 是类型转换，取数、整数运算和循环控制也不计入。于是：

```text
总步数       = M × K × N = 1 × 16384 × 2560 = 41,943,040
总浮点运算量 = 41,943,040 × 5 = 209,715,200 FLOP ≈ 210 MFLOP
```

每个输出使用 packed 权重 1280 B，scale 与 bias 合计 80 B，共 1360 B；16384 个输出对应 22,282,240 B，约 22.3 MB。M=1 的激活和输出合计约 38 KB，不改变这个量级。

原始计时来自 `docs/evidence/day3-vanilla-kscan-v123.txt`。每次运行扣除当次各自测得的空调用开销：

| 运行 | 墙钟 | 当次空调用开销 | 相减后的 kernel 时间 | 浮点吞吐 | 有效带宽 |
|---|---:|---:|---:|---:|---:|
| 第一次 | 1910.5 µs | 125.0 µs | 1.7855 ms | 0.1175 TFLOPS | 12.48 GB/s |
| 第二次 | 2211.2 µs | 185.0 µs | 2.0262 ms | 0.1035 TFLOPS | 11.00 GB/s |

这里采用 22.3 MB 除以相减后的时间得到有效带宽。它只表示这批有用字节的搬运速率；另一份 K=16384 trace 的 GPU Bandwidth 为 10.21 GiB/s，时间窗口不同且混有其他图形负载，只能作同量级的粗核对。

把这批工作代回 `docs/week2-bottleneck-ladder.md` 的本机参考测量：

| 资源 | 工作量 | 参考速率 | 时间下界 | 当前有效速率 |
|---|---:|---:|---:|---:|
| 外部内存 | 22.3 MB | 70 到 90 GB/s | 0.25 到 0.32 ms | 11.00 到 12.48 GB/s，约为参考速率的 12% 到 18% |
| 浮点运算 | 210 MFLOP | 3.22 TFLOPS | 约 0.065 ms | 0.10 到 0.12 TFLOPS，约为参考峰值的 3.2% 到 3.6% |

两个百分比承担的解释不同。这个形状的算术强度约为 `210 MFLOP ÷ 22.3 MB = 9.4 FLOP/B`，低于本机参考测量中带宽与算力下界相交的约 40 FLOP/B，所以 M=1 时先追求接近带宽上限。即使达到 70 到 90 GB/s，按当前每字节的运算量折算，浮点吞吐也只有约 0.66 到 0.85 TFLOPS，即 3.22 TFLOPS 的约 20% 到 26%。当前最清楚的差距因此是有效带宽只有参考速率的约 12% 到 18%；浮点峰值在这个形状下本来就不会被吃完。

K=1 时整次调用为 202 到 211 µs，其中包含调用开销，因此它只给单个输出的串行链提供一个上界，不能充当整批计算的时间下界。缺少负载下的单输出时间和平均并发读数时，不能把这个数与 K=16384 的总时间直接相除来估计并发。

另一份 trace 的 F32 Utilization 为 65.20%，它与上述 3.2% 到 3.6% 来自不同运行和不同时间窗口。Apple 的定义是 F32 工作执行时间相对峰值 F32 性能的百分比，但活跃 lane、类型转换和指令差异怎样进入归一化尚未核实，因此这两个百分比不能直接相除，也不能据此指定线程映射问题。带宽差距在墙钟口径下由同一组工作量和墙钟时间确立，这一口径本身与 GPU 重放计时对不上，见下文「两种计时口径给出的 kernel 时间对不上」；造成这段差距的当前机制仍未定案。

第 3 版的逐行代价把 Apple 加权代价归到四行：解码转换 `q = as_type<float>(...) - 2^23` 占 37.7%，`w = q*scale + bias` 占 31.3%，`acc += a*w` 占 18.8%，移位与掩码占 7.5%。数据在 `docs/evidence/day3-vanilla-v3-k1024-x60-source-costs/`，行号按采样时源码与 `v3.ll` 对照。这些比例说明代价分布，尚未校准成时间，也不指出哪一行受哪种资源限制。

`probes/week2/day3/10_v3_dependency.py` 另做了两种最内层改动。四个累加器的 split 写法没有变快，这个结果与「等待上一步 acc 是主要限制」的预测不相符；split 同时改变了代码生成，其他依赖链仍待检查。每步增加一条独立浮点乘加的 extra 写法慢 13% 到 33%，第二次运行 K=16384 的 base 自身从 2046 跳到 2469 µs，该档受机器负载影响，不作定量依据。extra 同时增加 F32 工作与指令发射需求，不能区分两者，更不能据此断言第 3 版慢在指令总数。到这里，第 3 版的当前限制仍未定案。

### 两种计时口径给出的 kernel 时间对不上

上面每一个有效带宽和下界倍数，分母都是「墙钟减空调用开销」，这一口径默认随 K 增长的那部分墙钟全部是 kernel 在 GPU 上执行。2026-11-25 拿 GPU 重放计时去核对有效率时，这个默认第一次与一份独立计时并列，两者对不上。

两份读数测的是同一件事：第 3 版在 K=1024、N=2560、M=1 下一次 dispatch 的执行时间。

墙钟一侧来自 `docs/evidence/day3-vanilla-kscan-v123.txt`。第 3 版两次运行的中位数在 K=1024 是 339.0 µs，K=16384 是 2060.8 µs，两点连线的斜率约 112 ns/输出，延长到 K=0 约 224 µs；同批空调用开销是 125 与 185 µs。按斜率算，K=1024 时随 K 增长的部分约 115 µs；直接扣空调用，两次运行分别得到 211 与 157 µs。

重放一侧来自 `capture-v3-k1024-dbg-x60b/source-costs/summary.json` 的 `pipeline_timings`：`gpudebug profile run --gpu-state default --exec serial` 重放 60 次 dispatch，共 2,689,250 ns，每次 44.8 µs。同一字段在另外两份同形状 trace 里给出第 1 版 211.7 µs（`docs/evidence/day3-vanilla-k1024-x60-source-costs/summary.json`，12,703,125 ns / 60）与第 2 版 70.9 µs（`docs/evidence/day3-vanilla-rewrite-k1024-x60-source-costs/summary.json`，4,256,333 ns / 60）。

| 第 3 版，K=1024 | 每次 dispatch | 1.39 MB 有用字节对应的速率 |
|---|---:|---:|
| 墙钟斜率 × 1024 | 约 115 µs | 约 12 GB/s |
| 墙钟减空调用 | 157 到 211 µs | 约 6.6 到 8.9 GB/s |
| GPU 重放 | 44.8 µs | 约 31 GB/s |

两类口径相差 2.6 到 4.7 倍，而结论的方向取决于哪一个接近普通运行下的 GPU 执行时间。若接近重放的 44.8 µs，第 3 版在 K=1024 已经用到参考带宽的三到四成，墙钟斜率里有一大部分不是这个 kernel 的执行，下一步要找的是墙钟里随 K 增长的其他部分。若接近墙钟斜率的约 115 µs，前面「有效带宽 11 到 12.5 GB/s、约为带宽下界的 6 到 8 倍」成立，诊断继续留在 kernel 内部，同时还要解释重放为什么快了两倍多。

两边各有一个未核实的前提。重放在 serial 模式、指定 GPU 性能状态下执行，条件与普通运行不同，样本也只有这一份带调试行表的构建。墙钟斜率把随 K 增长的全部时间算作 kernel 执行，这一点从未用 GPU 端时间戳直接验证过；截距 224 µs 比空调用的 125 到 185 µs 多出几十微秒，也说明墙钟里存在空调用之外、与 K 无关的部分，它的来源未查。K=16384 的两份 trace 拿不到重放计时：第 3 版那份解码结果为空（`"binaries": []`），第 2 版那份 `streamData` 4.7 MB，超过解码器 4 MiB 的上限。

因此，本节之前所有以「墙钟减空调用」作分母的速率与倍数，在这个矛盾解决之前都只代表墙钟口径。核对方法是在普通运行条件下读 command buffer 的 `GPUStartTime` 与 `GPUEndTime`（本机先例 `probes/week2/day1/4_axpby_control.mm` 直接用 Metal 派发），在几档 K 上与墙钟、重放计时并列记录。GPU 时间戳贴近墙钟斜率时，回到 kernel 内部继续诊断；贴近重放计时时，转去查墙钟里随 K 增长的其他部分。

`probes/week2/day3/12_v3_gpu_timestamps.mm` 按这个方法测了一遍：直接用 Metal 加载扩展的 metallib，派发 `quantized_matmul_vanilla_w4a16_g128_v3`，槽位与派发几何照抄 `quantized_matmul.cpp`（线程组 16×64），N=2560、M=1。每档 K 两种提交方式：一个 command buffer 只含一次 dispatch，以及一个 command buffer 连续 20 次再除以 20；每种 30 个样本取中位。输出与 CPU 参考的最大相对误差 0.25% 到 0.39%，属 bf16 舍入量级。2026-11-25 连跑四次，原始输出全部在 `docs/evidence/day3-vanilla-v3-gpu-timestamps.txt`：

| K | 单次 dispatch 的 GPU 时间 µs | 20 次一批的 GPU 时间 ÷ 20，µs |
|---:|---:|---:|
| 1 | 25 到 63 | 19 到 48 |
| 1024 | 127 到 131 | 123 到 131 |
| 16384 | 1511 到 1595 | 1545 到 1707 |

GPU 时间戳贴近墙钟斜率。K=1024 的 123 到 131 µs 与斜率推算的约 115 µs 同量级，是重放计时 44.8 µs 的约 2.8 倍；K=1 到 K=16384 的 GPU 时间斜率约 90 到 100 ns/输出。K=16384 时有用字节 22.3 MB 除以 1.51 到 1.71 ms，GPU 端有效带宽约 13 到 15 GB/s，离参考带宽 70 到 90 GB/s 仍差 5 到 7 倍。所以差距在 kernel 的 GPU 执行之内，诊断回到 kernel 内部；墙钟减空调用的口径比 GPU 时间高出约 0.3 到 0.5 ms，属于调用路径，不影响这个结论。

重放计时偏快约 2.8 倍的原因未查。重放走的是 `--gpu-state default --exec serial`，与这里的普通派发在 GPU 性能状态、重放方式上都不同；在原因查清之前，重放给出的 `pipeline_timings` 只用于同一份 trace 内部的相对比较，不作为绝对执行时间。

## 第 4 版：按硬件计费粒度重算下界与对调线程映射

### 按 SIMD 发射重算下界

GPU 时间戳把第 3 版在 K=16384、N=2560、M=1 下的执行时间核定在 1.51 到 1.71 ms。回到文首的多资源执行下界：

$$\text{总时间} \ge \max\left(\max_{r=1..s} \frac{W_r}{C_r},\; D\right)$$

对每一项主动服务资源 $r$，按硬件真实最小计费粒度计算 $W_r$（脱离源码标量 FLOP 计数），才能看出当前实现贴在哪条下界上。前文按有用工作量算出的两条下界（内存 0.25 到 0.32 ms、标量浮点约 0.065 ms）远低于实测，正是因为标量浮点那一行脱离了 GPU 的发射粒度。

GPU 上软件划分与硬件发射处于两个不同层级（括号内为 CUDA 对应术语）：

- **Threadgroup（Thread Block）**：调度与协作单位。由派发参数指定尺寸，整组驻留到同一个 Shader Core（SM），组内共享片上 `threadgroup` 内存并可做 barrier 同步。
- **SIMD group（Warp）**：硬件锁步发指令的最小单位。Apple GPU 上固定为 32 条 lane，硬件把每个 Threadgroup 按 32 个一束切开；发一条指令时，无论束内有多少条 lane 处于活跃状态，都占一次指令发射槽。

先把参考浮点吞吐 3.22 TFLOPS 换算成满 lane 时的 SIMD-FMA 发射速率 $C_{F32}$：1 条满载 SIMD-FMA 覆盖 32 个 lane、每 lane 计 2 FLOP，共 64 FLOP，于是 `C_F32 = 3.22 × 10¹² ÷ (2 × 32) ≈ 50.3 G` 条/秒。

再数第 3 版在 K=16384、N=2560、M=1（`11_vanilla_kscan.py` 为压过调用开销构造的最大档）下实际发出的 F32 SIMD 指令条数 $W_{F32}$。vanilla 第 1 版到第 3 版共用同一套派发网格与单线程串行点积映射（`src/extensions/src/quantized_matmul.cpp:221-226`、`src/extensions/src/quantized_matmul.metal:252-278`），按常规矩阵方向（竖着为行 `m`，横着为列 `k`）拆成四步看：

数据形状与单个线程的工作范围（点积维度 `N = 2560` 在线程内部靠循环串行完成，不参与并行网格划分）：

```text
a (M x N) = (1 x 2560)           b (K x N) = (16384 x 2560)         out (M x K) = (1 x 16384)
                                     (内存按行存放每条权重)
       N = 2560                          N = 2560                          K = 16384
   +--------------+                  +--------------+                  +--------------------+
M=1| a[0, 0..N-1] |               k=0| b[0, 0..N-1] |               m=0| out[0,0] out[0,1]..|
   +--------------+               k=1| b[1, 0..N-1] |                  +--------------------+
                                     |     ...      |
                                k=...|(共 16384 行) |
                                     +--------------+

每个存活线程负责一个输出:  out[m, k] = dot( a[m, 0..2559], b[k, 0..2559] )
                                        └──── N = 2560 在单线程 for 循环里串行跑完 ────┘
```

逻辑任务划分：`M ≤ 16` 时每个 Threadgroup 尺寸为 `(x_size, y_size) = (16, 64)`，共 1024 线程；kernel 将 `tid.x` 绑到 `m`（竖边，高 16）、`tid.y` 绑到 `k`（横边，宽 64）。`M = 1` 时每组只有顶上一行 `m = 0` 通过 `m < M` 检查，下方 15 行在入口处返回；`K = 16384` 沿 `k` 方向需要 `ceil(16384 / 64) = 256` 个 Threadgroup（K=1024 时为 `1024 ÷ 64 = 16` 个）：

```text
保持矩阵方向: 竖边为 m (tid.x, 长 16), 横边为 k (tid.y, 长 64)

            k = 0..63         k = 64..127               k = 16320..16383
          +-----------+      +-----------+             +----------------+
m=0  (活) | ● ● ● ● ● |      | ● ● ● ● ● |             | ● ● ● ● ● ● ●  | <-- out (1 x 16384) 仅此一行
m=1  (废) | . . . . . |      | . . . . . |     ...     | . . . . . . .  |
  ...     |    ...    |      |    ...    |  (横排256组) |      ...       | <-- m = 1..15 越界返回
m=15 (废) | . . . . . |      | . . . . . |             | . . . . . . .  |
          +-----------+      +-----------+             +----------------+
          Threadgroup 0      Threadgroup 1              Threadgroup 255
          (高 16 x 宽 64)    (高 16 x 宽 64)            (高 16 x 宽 64)
```

硬件执行打包：`probes/week2/day3/12_v3_gpu_timestamps.mm` 打印的 `threadExecutionWidth` 为 32。Metal 将单个 Threadgroup 内的 1024 个线程按 `tid.x`（竖边 `m`）优先线性编号 `idx = k_local * 16 + m_local`，每 32 个捆成 1 个 SIMD group（相邻两列 `k`，各 16 个 `m`），与前文 Heat Map tooltip 读到的「Thread X 0→15、Thread Y 两行」一致：

```text
放大单个 Threadgroup (仅展示 256 组里的第 0 组; 高 16 行 m, 宽 64 列 k, 组内编号 0..1023, SIMD 0..31):

           |<--- SIMD 0 --->| |<--- SIMD 1 --->|       |<--- SIMD 31 --->|
            k=0      k=1       k=2      k=3      ...    k=62     k=63
          +--------+--------+ +--------+--------+     +--------+--------+
m=0  x=0  |  0  ●  | 16  ●  | | 32  ●  | 48  ●  |     |992  ●  |1008 ●  | <-- 每组仅 2 个活跃 lane
m=1  x=1  |  1  .  | 17  .  | | 33  .  | 49  .  |     |993  .  |1009 .  |
m=2  x=2  |  2  .  | 18  .  | | 34  .  | 50  .  |     |994  .  |1010 .  |
 ...      |  ...   |  ...   | |  ...   |  ...   | ... |  ...   |  ...   | <-- 其余 15x2 = 30 个屏蔽
m=15 x=15 | 15  .  | 31  .  | | 47  .  | 63  .  |     |1007 .  |1023 .  |
          +--------+--------+ +--------+--------+     +--------+--------+
            (编号 0 .. 31)     (编号 32 .. 63)         (编号 992 .. 1023)

每 Threadgroup SIMD group 数 = 64 ÷ 2 = 32 (等价于 1024 ÷ 32)
整次 dispatch 总数          = 256 × 32 = 8192 (等价于 16384 个输出 ÷ 每组 2 个)
```

时间轴上的指令计费：每个 SIMD group 内的 2 个活跃 lane 锁步走完 `N = 2560` 步内层循环（`groups_per_row × 16 × 8`）。`docs/evidence/day3-vanilla-air/v3.ll` 65 号块显示每步含 3 条 F32 算术指令（1 条解码 `fadd` + 2 条 `fmuladd`；`fadd` 虽只计 1 FLOP，发射时仍占 1 条指令槽）；如果 `fpext`（bf16 转 f32）也走 F32 流水线，每步为 4 条：

```text
单个 SIMD group 的 32 条 lane 锁步执行 (仅 lane 0 与 lane 16 活跃):

lane:    0   1   2 ... 15 | 16  17  18 ... 31
状态:  [ ●   ·   · ...  · |  ●   ·   · ...  · ]
         │                   │
         ▼                   ▼
  n = 0:    发 1 条 fadd     (解码 q = ... - 2^23, 整束占 1 个 F32 发射槽)
            发 1 条 fmuladd  (w = q * scale + bias, 整束占 1 个发射槽)
            发 1 条 fmuladd  (acc += a * w,         整束占 1 个发射槽)
  n = 1:    重复 3 条 F32 ...
   ...
  n = 2559: 重复 3 条 F32 ...
         │
         └─ 每 SIMD group = 2560 × 3 = 7680 条 F32 SIMD 指令 (计入 fpext 为 10240 条)
```

将外部内存、有效标量 FLOP 与硬件计费 SIMD 指令放进同一张 $W_r / C_r$ 对照表（K=16384、N=2560、M=1，GPU 实测 1.51 到 1.71 ms）：

| 符号 | 外部内存（DRAM） | F32（按有效标量 FLOP，旧表） | F32（按硬件计费 SIMD 指令，新表） |
|---|---|---|---|
| 计费单位 | 字节（B） | 1 个有效标量 FLOP | 1 条 32-lane F32 SIMD 指令 |
| 供给速率 $C_r$ | 70 到 90 GB/s | 3.22 TFLOPS | 约 50.3 G 条/秒 |
| 计费工作量 $W_r$ | 22.3 MB | 210 MFLOP | `8192 × 2560 × 3 ≈ 62.9 M` 条（计 `fpext` 为 `83.9 M` 条） |
| 下界 $W_r / C_r$ | 0.25 到 0.32 ms | 约 0.065 ms | 约 1.25 ms（计 `fpext` 约 1.67 ms） |

这张对照表直接给出两项判断：

- **当前实现下界对照实测**：按 SIMD 计费的 F32 下界（1.25 到 1.67 ms）紧贴 GPU 实测（1.51 到 1.71 ms）。在现有线程映射下，不减少已发射 SIMD 指令条数的改动（例如 `split` 拆累加器）无法把耗时压过 1.25 ms。
- **当前实现下界对照问题硬件下界**：这批计算本身的物理底线由外部内存决定（0.25 到 0.32 ms），F32 有效下界只有约 0.065 ms；当前写法把 F32 计费放大了约 20 倍（主要来自 30/32 空 lane 的 16 倍放大），盖过了带宽底线。若所有已列资源的 $W_r / C_r$ 仍远低于实测，多出的时间落回四类未计入项：已列资源漏算计费放大、资源清单漏列窄资源、关键路径 $D$ 或等待延迟、调度与调用路径开销。

上述估算依赖两处尚未独立核实的推断：

1. **推断一**：一条 F32 SIMD 指令在仅 2 个 lane 活跃时占用的发射槽，与 32 个 lane 全活跃时相同（SIMD 锁步常规规则，Apple 未公开微架构细节）。
2. **推断二**：换算速率所用的 3.22 TFLOPS 来自 `docs/week2-bottleneck-ladder.md:70-97` 的 `bfloat16` 矩阵乘 `x @ W`（`(512, 4096) × (4096, 4096)`），可能走了矩阵指令路径，不同于纯标量 F32 `fmuladd` 流水线的独立标定。

### command 级 counter 补读与查证边界

同一批 K=1024 trace（`capture-vanilla-k1024-dbg-x60/`、`capture-vanilla-rewrite-k1024-dbg-x60/`、`capture-v3-k1024-dbg-x60b/`）里，通过 `gpudebug` 补读 command 级 counter（`/performance/commands/disp0/counters/compute_kernel`），得到一份不依赖读源码的独立观测：

| command 级读数（K=1024, N=2560, M=1） | 第 1 版 | 第 2 版 | 第 3 版 |
|---|---:|---:|---:|
| Kernel ALU Inefficiency | 93.73% | 93.68% | 93.70% |
| Kernel ALU Instructions | 157,372,400 | 73,472,000 | 100,505,600 |
| Kernel Invocations | 16,384 | 16,384 | 16,384 |
| 线程组尺寸 / 组数 | 16×64×1 / 1×16×1 | 16×64×1 / 1×16×1 | 16×64×1 / 1×16×1 |

Apple 对 `Kernel ALU Inefficiency` 的定义是「因控制流分歧或 SIMD group 未填满而被屏蔽掉的 ALU 指令，占已发射 ALU 指令的百分比」。三版约 93.7% 的读数与 `30/32 = 93.75%` 一致；三份 trace 的 `Thread Divergence` 热力图中，分歧率 100% 的前十个线程都落在 `X=1..15`。

将这组读数接入下界估算时，需要守住两条推理边界：

- 异常读数只说明浪费存在，它能否卡住总时间取决于当前实现是否撞上对应资源的计费下界。第 1、2、3 版的 `Kernel ALU Inefficiency` 都是约 93.7%，第 1 版到第 3 版的时间仍缩短了约 4 倍，说明在第 1 版与第 2 版中时间主要落在重复取数与整数转 float 上，尚未撞到稀疏 SIMD 发射下界。直到第 3 版移除前两项代价，实测时间才落到 1.25 到 1.67 ms 附近，稀疏 SIMD 发射由此成为高优先级候选。
- 观测吻合不构成因果定案。此处维持前文的跨窗口纪律，不把 K=1024 trace 的 `F32 Utilization = 65.20%` 与 K=16384 墙钟有效率 `3.2% 到 3.6%` 直接相乘或相除；因果确认必须由单变量干预完成。

### 单变量干预设计：对调 `tid.x` 与 `tid.y`

保持点积循环与总线程数全部不变，仅将坐标绑定与派发维度对调为 `k = tid.x`（`x_size = 64`）、`m = tid.y`（`y_size = 16`），网格仍为 256 个 Threadgroup、每组仍为 32 个 SIMD group。由于硬件依然按 `tid.x` 优先打包，单个 Threadgroup 内的切分从竖切变成横切：

```text
对调后单个 Threadgroup (256 组里的第 0 组; 竖边 m = tid.y 长 16, 横边 k = tid.x 长 64, 横着切):

           |<------ SIMD (前半行, 32个) ----->| |<------ SIMD (后半行, 32个) ----->|
            k=0   k=1   ...             k=31    k=32  k=33  ...             k=63
          +-----------------------------------+-----------------------------------+
m=0  y=0  | 0 ● | 1 ● | ...           | 31 ● | 32 ● | 33 ● | ...          | 63 ● |  <-- SIMD 0, SIMD 1 (各 32/32 满活)
          +-----------------------------------+-----------------------------------+
m=1  y=1  |64 . |65 . | ...           | 95 . | 96 . | 97 . | ...          |127 . |  <-- SIMD 2, SIMD 3 (整束 return)
          +-----------------------------------+-----------------------------------+
 ...      |               ...                 |               ...                 |
          +-----------------------------------+-----------------------------------+
m=15 y=15 |960. |961. | ...           |991 . |992 . |993 . | ...          |1023. |  <-- SIMD 30, SIMD 31 (整束 return)
          +-----------------------------------+-----------------------------------+
```

事前预测：

1. **M=1 单变量对调**：每个 Threadgroup 进循环的 SIMD group 从 32 个降到 2 个（`SIMD 0`、`SIMD 1`），且均为 32/32 满活；其余 30 束在入口 `if (m >= M) return;` 整束退出。全网格进循环的 SIMD group 总数从 8192 降到 `256 × 2 = 512`（降为 1/16），F32 发射下界从 1.25 到 1.67 ms 降到约 0.078 到 0.104 ms，落到外部内存下界（0.25 到 0.32 ms）之下。若稀疏 SIMD 发射是第 3 版的主导限制，实测时间应从 1.5 到 1.7 ms 掉向 0.25 到 0.32 ms。
2. **M 扫描（M = 1, 2, 4, 8, 16）**：在 `v3(16,64)` 上，只要 `M ≤ 16`，总 SIMD group 数仍固定为 8192，总时间应随 M 保持平坦；在 `v4(64,16)` 上，进循环的满活 SIMD group 数随 M 成比例增长（512 → 1024 → 2048 → 4096 → 8192），因此时间应先在 `M = 1, 2` 贴住内存平台（0.25 到 0.32 ms），到 `M = 4` 后转入线性增长，并在 `M = 16`（8192 束满活）与 `v3(M=1)`（8192 束稀疏）重合，借此直接检验推断一。

### GPU 时间戳实测：decode 与 M 扫描

按上述切法实现第 4 版 `quantized_matmul_vanilla_w4a16_g128_v4`（`src/extensions/src/quantized_matmul.metal:280-322`、`src/extensions/src/quantized_matmul.cpp:184-215`）：点积循环与第 3 版逐字相同，只对调 `k = tid.x`、`m = tid.y` 及派发维度。24 组边界形状（`M ∈ {1,2,8,16,17,33}`、`K ∈ {1,64,65,1024}`）下与第 3 版逐位相等（`max |v4 - v3| = 0.0`），Day 2（9/9）与 Day 3（9/9）测试全部通过。

`probes/week2/day3/13_v3_v4_gpu_timestamps.mm` 在同一进程中并排测量 GPU 时间戳（`batch20` 每组 30 个样本取中位数，单位 µs），2026-12-01 连续运行两次，原始记录见 `docs/evidence/day3-vanilla-v3-v4-gpu-timestamps.txt`：

实验一（`M = 1`、`N = 2560`，扫 `K`，两次独立运行中位数，单位 µs）：

| K | `v3(16,64)` | `v4(64,16)` 纯对调 | `v4(64,1)` 去空线程 | `v4(256,1)` | `v4(1024,1)` |
|---:|---:|---:|---:|---:|---:|
| 1 | 56.1 / 47.9 | 49.0 / 48.8 | 39.2 / 37.9 | 38.1 / 32.5 | 34.1 / 30.5 |
| 256 | 70.2 / 82.4 | 26.0 / 23.5 | 31.6 / 22.1 | 32.0 / 22.6 | 27.1 / 22.5 |
| 1024 | 125.5 / 130.6 | 22.7 / 20.9 | 22.0 / 22.4 | 22.9 / 24.9 | 67.3 / 68.4 |
| 4096 | 441.9 / 413.3 | 50.7 / 45.9 | 50.6 / 45.4 | 49.5 / 44.6 | 72.3 / 70.2 |
| 16384 | 1578.7 / 1528.1 | 329.0 / 265.6 | 308.4 / 324.8 | 293.1 / 279.1 | 270.8 / 348.2 |

实验二（`K = 16384`、`N = 2560`，扫 `M = 1, 2, 4, 8, 16`，两次运行中位数，单位 µs）：

| M | `v3(16,64)` | `v4(64,16)` | 加速比 `v3 / v4` | `v4` 进循环 SIMD group 数 |
|---:|---:|---:|---:|---:|
| 1 | 1559.1 / 1552.9 | 287.0 / 256.4 | 5.43× / 6.06× | 512 |
| 2 | 1584.9 / 1546.4 | 292.8 / 271.0 | 5.41× / 5.71× | 1024 |
| 4 | 1561.0 / 1627.1 | 423.7 / 393.7 | 3.68× / 4.13× | 2048 |
| 8 | 1541.3 / 1522.0 | 772.0 / 883.0 | 2.00× / 1.72× | 4096 |
| 16 | 3028.8 / 1853.6 | 1546.5 / 1756.3 | 1.96× / 1.06× | 8192 |

核对结果：

- **因果确认第 3 版 M=1 的主导限制**：仅对调 `x/y` 绑定（线程组总数、总线程数与循环体不变），`K=16384, M=1` 的 GPU 时间从 1528 到 1579 µs 降到 256 到 329 µs，有效带宽从约 14 GB/s 升至 68 到 87 GB/s，落入本机参考带宽 70 到 90 GB/s 与内存下界 0.25 到 0.32 ms。`v4(64,16)` 与去掉空线程的 `v4(64,1)`、`v4(256,1)` 在 K=16384 处于同一带宽区间（266 到 329 µs），说明入口直接返回的 30 束空 SIMD 在大 K 下不构成主要开销。
- **验证下界拐点与推断一**：`v3(16,64)` 在 `M = 1, 2, 4, 8` 保持平坦（1522 到 1627 µs），有效输出增至 8 倍而 GPU 时间不变。`v4(64,16)` 在 `M = 1, 2` 贴在内存下界平台（256 到 293 µs），到 `M = 4`（394 到 424 µs）跨过拐点，随后 `M = 4 → 8 → 16` 近线性增长至 1547 到 1756 µs。8192 束满活的 `v4(M=16)`（1547 到 1756 µs）与 8192 束稀疏的 `v3(M=1)`（1553 到 1559 µs）耗时重合，直接支持推断一。线性斜率反推每束满载 SIMD group 走完 2560 步约 189 到 215 ns，与按 50.3 G/s 估算的 153 到 204 ns 同量级（推断二仍待纯标量 F32 微基准独立校准）。
- **小 K 下的多核铺满约束**：`K = 1024` 时 `v4(1024,1)` 耗时 67.3 到 68.4 µs，约为 `v4(64,16)`（20.9 到 22.7 µs）的 3 倍，因为 `1024 ÷ 1024 = 1` 个 Threadgroup 只能占用单个 Shader Core。
- **异常波动留痕**：`v3(16,64)` 在 `M = 16` 两次运行分别测得 3028.8 µs 与 1853.6 µs，离散度远高于其他档，原因未查。

### 端到端复测与 prefill 1.66× 增速的因果排查

同日并排测量了 0.6B 端到端（`128 in / 129 out / prefill-logits=last / repeats=2`，`docs/evidence/day3-vanilla-v3-e2e-20261201.json` 与 `day3-vanilla-v4-e2e.json`）与算子归因回放（`decode:128`，`docs/evidence/day3-vanilla-v3-attribution-20261201.json` 与 `day3-vanilla-v4-attribution.json`）：

| 0.6B 同机对照（2026-12-01） | 第 3 版 | 第 4 版（仅对调 `x/y`） | 变化 |
|---|---:|---:|---:|
| 端到端 Decode | 26.97 tok/s（37.08 ms/tok） | 61.14 tok/s（16.36 ms/tok） | 2.27× |
| 端到端 Prefill | 494.33 tok/s（258.9 ms） | 821.01 tok/s（155.9 ms） | 1.66× |
| 归因回放 `projections` | 23,128.8 µs（76.8%） | 5,019.3 µs（44.3%） | 快 4.61× |
| 归因回放 `norm/pos/act` | 5,205.7 µs（17.3%） | 4,797.2 µs（42.4%） | 占比升至 42.4% |
| 归因回放 `attention` | 1,341.1 µs（4.5%） | 1,096.2 µs（9.7%） | 1.22× |
| 归因回放 `KV cache` | 440.7 µs（1.5%） | 409.6 µs（3.6%） | 1.08× |
| 归因回放合计 | 30.12 ms/tok | 11.32 ms/tok | 2.66× |

事前按 316 MB 权重与参考带宽预测 `projections` 落在 4.5 到 7.0 ms/tok、回放合计 11 到 14 ms/tok（70 到 90 tok/s）。实测 `projections` 为 5.02 ms/tok（折算全模型投影有效带宽约 63.0 GB/s），回放合计 11.32 ms/tok（对应约 88 tok/s），与预测吻合；端到端实测 61.14 tok/s（16.36 ms/tok）低于预测，多出的约 5.04 ms/tok 落在归因回放之外的整条请求路径（`v3` 同样存在 6.96 ms/tok 的同向差额，逐项拆解未测）。

一个超出原模型预测的现象是 **Prefill（`M = 128`）也提升了 1.66×（节省约 103 ms）**。在 `M = 128` 下，`v3` 与 `v4` 的线程组尺寸均为 `(32, 32)`、活跃 lane 均为 32/32、F32 指令条数完全相同，原有稀疏 SIMD 模型预言两版在 prefill 耗时相等。为定位多出来的 103 ms，按两步单变量排查：

**第一步：逐层切分 `M = 128` 投影与 `M = 1` 的 `lm_head`**。`probes/week2/day3/14_prefill_v3_v4.mm` 测量 0.6B 全部投影形状的 GPU 时间戳（`docs/evidence/day3-vanilla-prefill-v3-v4.txt`）：

| 层 | M | K | N | 次数 | `v3` µs | `v4` µs | `v3 / v4` | `v3×次数` ms | `v4×次数` ms | 节省 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `q_proj` | 128 | 2048 | 1024 | 28 | 1351.7 | 779.0 | 1.74× | 37.85 | 21.81 | 16.03 |
| `k/v_proj` | 128 | 1024 | 1024 | 56 | 666.0 | 376.8 | 1.77× | 37.30 | 21.10 | 16.19 |
| `o_proj` | 128 | 1024 | 2048 | 28 | 1227.2 | 729.8 | 1.68× | 34.36 | 20.43 | 13.93 |
| `gate/up_proj` | 128 | 3072 | 1024 | 56 | 1654.7 | 928.2 | 1.78× | 92.66 | 51.98 | 40.69 |
| `down_proj` | 128 | 1024 | 3072 | 28 | 2453.9 | 1094.1 | 2.24× | 68.71 | 30.63 | 38.08 |
| `lm_head` | 1 | 151936 | 1024 | 1 | 6315.5 | 1152.5 | 5.48× | 6.32 | 1.15 | 5.16 |

`prefill_logits = last` 末尾的 `lm_head`（`M = 1`）只贡献了 5.16 ms；96% 的节省（124.92 ms，1.86×）全部来自 28 层 `M = 128` 投影，且点积最长、行跨度最大的 `down_proj`（`N = 3072`）加速最大（2.24×）。

**第二步：单变量干预定位最内层激活 `a` 的访存模式**。三层循环内部存在 8:1 的取数频率不对称：`b_row[word]` 每 8 步只取 1 次，而 `a_row[word * 8 + s]` 每步取 1 次（频率是 `b` 的 8 倍）。在 `v3`（`m = tid.x`）中，同一 SIMD group 的 32 条 lane 对应 32 个不同的 `m`，每步都对 `a[m * N + n]` 做 32 路大跨步聚集读（相邻 lane 隔 `2 × N` 字节，`down_proj` 为 6144 B）；`v4`（`k = tid.x`）把同一 SIMD group 绑定到同一个 `m`，于是每步 1 次的 `a` 读取变成 32 条 lane 共享的 2 B 标量广播，而 32 路跨步读被挪到每 8 步才触发 1 次的 `b_row[word]` 上。

`probes/week2/day3/15_prefill_cause.mm` 在 `down_proj`（`M=128, K=1024, N=3072`，全组 `(32, 32)`）上做了单变量干预（`docs/evidence/day3-vanilla-prefill-cause.txt`）：保持 `v3` 的线程映射、`b` 广播和 `out` 写出方式全部不动，只改变最内层对 `a` 的取数方式：

| 变体（`M=128, K=1024, N=3072`，线程组 `(32, 32)`） | `a` 访存模式（每步 1 次） | `b` 访存模式（每 8 步 1 次） | batch10 GPU 中位数 |
|---|---|---|---:|
| `v3_base` | 32 路跨步 `a[m*N + n]`（跨 6144 B） | 广播 | 3069.5 µs |
| `v3_a_coalesced` | 连续合并 `a_t[n*M + m]`（跨 2 B） | 广播 | 1810.1 µs |
| `v3_a_broadcast` | 统一标量广播 `a[n]` | 广播 | 1300.5 µs |
| `v4_base` | 统一标量广播 `a[m*N + n]` | 32 路跨步 `b[k*wpr + word]` | 1360.6 µs |

仅把 `v3` 里 `a` 的取数改成连续合并就砍掉 1259 µs，再改成统一标量广播降到 1300.5 µs，与 `v4_base` 的 1360.6 µs 基本重合（`v4` 里每 8 步 1 次的 `b` 跨步读仅多花约 60 µs）。这从因果上证实：prefill 的 1.66× 提速来自把 8 倍高频的激活读取从「每步 32 路大跨步聚集」换成「每步 1 次标量广播」。

### 第 4 版的新瓶颈分析：decode 与 prefill 拆开看

第 4 版把两处严重放大（decode 的 16× 空 lane 发射、prefill 的每步 32 路跨步读 `a`）清掉后，仍用同一套多资源下界 $\max(\max_r W_r/C_r, D)$ 与端到端归因审视第 4 版自身的新瓶颈。

在 decode（`M = 1`）上，投影算子已经贴近外部内存带宽底线，端到端主瓶颈移出了投影 kernel。单 kernel 口径下（`K=16384, N=2560, M=1`），外部内存下界 0.25 到 0.32 ms，F32 发射下界 0.078 到 0.104 ms，GPU 实测 0.26 到 0.33 ms（68 到 87 GB/s），已进入本机参考带宽区间 70 到 90 GB/s；按全模型 316 MB 权重折算，归因回放中的 `projections` 为 5.02 ms/tok（约 63.0 GB/s），距离纯搬运理论底线 3.5 到 4.5 ms/tok 仅剩约 0.5 到 1.5 ms/tok 的小 K 派发与延迟余量。放回 0.6B 端到端 decode（61.14 tok/s = 16.36 ms/tok），整条请求时间近乎三等分：`projections` 占 5.02 ms（31%），`norm/pos/act` 占 4.80 ms（29%），归因回放之外的请求路径开销占 5.04 ms（31%），其余 `attention + KV cache` 占 1.51 ms（9%）。按 Amdahl 定律，继续打磨 `M = 1` 投影 kernel 最多再省约 1 ms（上限约 65 tok/s）；要向 MLX 的 167.91 tok/s（5.96 ms/tok）靠近，下一批高杠杆目标依次是融合 `RMSNorm / RoPE / SwiGLU`（压缩 4.80 ms）和拆解回放之外的 5.04 ms 请求路径开销。

在 prefill（`M = 128`）上，第 4 版已经撞上标量 F32 SIMD 发射天花板。以 `down_proj`（`M=128, K=1024, N=3072`）为例套入 $W_r / C_r$：权重约 1.67 MB、激活 0.79 MB、输出 0.26 MB，合计约 2.7 MB，除以 70 到 90 GB/s 得到外部内存下界仅约 0.03 到 0.04 ms，完全不受带宽限制；而总输出 `128 × 1024 = 131,072` 个在满活 32 lane 下需要 `4096` 束 SIMD group，每束走 `3072` 步 × 3 到 4 条 F32 指令 = `37.7 M` 到 `50.3 M` 条 SIMD 指令，除以 50.3 G/s 得标量 F32 发射下界 0.75 到 1.00 ms，实测 GPU 时间正是 1.094 ms（28 层合计 145.96 ms，端到端 821 tok/s）。其余四类 `M = 128` 层换算每千次 SIMD 步均为 74 到 93 ns，全部紧贴 60 到 80 ns 的标量 F32 发射地板。因此第 4 版在 prefill 上仍落后 MLX（2917 tok/s）约 3.5 倍，原因是标量 F32 发射流水线已满，且每份权重仍被 128 行激活各自重复反量化。要突破 821 tok/s，单靠标量循环微调已经触顶，必须换用更高供给速率 $C_r$ 的矩阵指令单元（`simdgroup_multiply_accumulate`）并在线程组内复用反量化权重，即 Week 2 Day 4（`simd-matmul`）要解决的物理问题。

## 当前实现的位置

模型默认派发的是 vanilla 第 4 版（`vanilla_version = 4`，见 `src/extensions/src/tiny_llm_ext.h:24`、`src/extensions/bindings.cpp:38`、`src/tiny_llm/quantize.py:113,289`）：与第 3 版共用同一套三层点积循环和按位或解码，仅将坐标绑定与派发维度对调为 `k = tid.x`、`m = tid.y`。第 1 到第 3 版仍保留在 metallib 中作对照。本文前后两段工作的分界和回退 matvec 的原因见「这份文档回答什么」；回退前 matvec 的那些 trace 至今仍是 dense 与 packed 对照的来源。

## 接下来的取证据顺序

参考实现作为黑盒，不打开、不照抄、不作为理由。每个实验先写下它要改变的决定，以及不同结果各自对应的下一步，再写下预测并运行。

第 1 版到第 4 版依次由「源码工作量计数 → 三层读数缩至单条转换指令 → 按 SIMD 发射粒度重算下界 + command 级补读 → 单变量 `x/y` 对调与 prefill 访存归因」推进。目前第 4 版在 decode（61.14 tok/s）与 prefill（821.01 tok/s）上的新瓶颈已由 $W_r / C_r$ 与归因回放分别框定。下一步按两件事推进：

1. 用命令行 `gpudebug` 系统枚举现有 trace 暴露的全部层级（`timeline`、`command`、`shader`、`heatmap`），映射到性能诊断状态机，并补采第 4 版 `M = 1` 的 counter 核对 `Kernel ALU Inefficiency`、`F32 Limiter` 与 `GPU Bandwidth` 是否按预测翻转（已完成，见 `docs/day3-v3-v4-matvec-gpudebug-study.md`）。
2. 按上节的新瓶颈图谱决定下一阶段优化主线：decode 侧转向非投影算子融合与 5.04 ms 请求路径拆解，prefill 侧转向矩阵指令（Day 4 `simd-matmul`）。

## 待验证 / 未知

- 每多一个输出多花的 155 ns 里，一个输出算完的时间与平均并发各是多少：未测。
- 负载下一个输出算完的时间是否等于单独跑的时间：未测。owner 判断里的矛盾依赖这一条。
- K 不超过 256 时每个 dispatch 的 GPU 时间：被每次调用 110 到 170 µs 的固定开销盖住，只有一个上界（K=16 时 172 µs）。
- Kernel Occupancy 与 Occupancy Manager Target 为什么从第 1 版的 93.94% 与 99.96% 降到第 2、3 版的约 27% 与 30%，是否与 Temp registers 从 13 变成 42 有关：未测。这是三版演进中的一项历史读数，不作为第 3 版当前限制的候选排序依据。
- 第 1 版直线的拟合偏差（最大 65 µs）比第 2 版（40 µs）大，454 ns 这个数的不确定度没有估。
- Integer and Complex 子块包含哪些指令，96.17% 的 Limiter 与 48.84% 的 Utilization 之间的落差落在哪里：未查。
- 第 3 版一次 dispatch 在普通运行下的 GPU 执行时间已用 GPU 时间戳测得（K=1024 约 123 到 131 µs，K=16384 约 1.51 到 1.71 ms），与墙钟斜率一致；GPU 重放计时（K=1024 为 44.8 µs）偏快约 2.8 倍的原因未查；墙钟截距 224 µs 中空调用之外的几十微秒来源未查。
- 第 3 版在 decode（M=1）与 prefill（M=128）上的两处限制均已由第 4 版与 `15_prefill_cause.mm` 单变量干预确认（见「第 4 版：按硬件计费粒度重算下界与对调线程映射」），第 4 版与 `matvec` 的 `gpudebug` 全层级 counter 及正常执行 GPU 时间戳复核见 `docs/day3-v3-v4-matvec-gpudebug-study.md`；`v3(16,64)` 在 `M=16` 两次运行间的较大波动（3028.8 vs 1853.6 µs）以及 0.6B decode 端到端相对算子回放多出的约 5.04 ms/tok 构成待查。
- F32 发射下界的推断一已由 `v3(M=1..8)` 与 `v4(M=16)` 交叉验证；纯标量 F32 满 lane 独立微基准（校准 `3.22 TFLOPS` 近似）尚未另测。
- 第 2 版解码一行占 48%（每步约 41 ns）的来源：第 2 版到第 3 版的干预已经确认整数转 float 对右段吞吐有因果作用；这条转换的单条延迟、整机服务速率以及剩余行的代价仍未定量核对。
- 一步里的指令是否首尾相接、没有重叠：按尺子相加与实测吻合（吻合以平均并发等于 1024 为前提），没有单独测。
- 第 1 版采样里循环控制那一行挂 9 条机器指令、占 24.4%，解码的移位掩码被归到了别的行：驱动生成的机器码看不到。
- 采样落在哪条指令上，是正在执行的指令还是在等操作数的指令：未校准。
- 尺子上移位、掩码、整数转 float 的单条代价与整机吞吐：未量。
- 第 2 版的静态指令数从 53 条涨到 213 条，是否因为驱动把内层循环展开：未核实。
- Shader Execution History 里黄、灰条纹对应的线程状态，以及时间轴 0–100% 的口径：未读。
- x≠0 的线程按代码在循环前返回，执行历史里却有条纹：未解释。
- 逐行代价中 `alu_cost` 是否包含等操作数的时间：Apple 定义未核实。
- 单次、20 次 dispatch 的 trace 采样后解不出逐行代价的原因：未查。
- 第 2、3 版端到端已在 2026-11-25 交替测量，比例约 1.44 到 1.57；同期 dense 对照在 23 到 37 tok/s 之间漂移，精确收益仍需在负载稳定时复测。2026-11-24 的 26.58 tok/s 保留为历史读数。
- 全文标"预测"的段落记为推断，实验后用实测数字替换或推翻。
