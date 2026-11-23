; quantized_matmul_vanilla_w4a16_g128
; 源码: src/extensions/src/quantized_matmul.metal
; 读法 (只列这个文件里出现的写法)
;
; 名字和标号
;   %12、%41 这类名字是虚拟寄存器: 数量不限, 每个名字只被赋值一次 (x86 的 rax、rbx 是物理寄存器, 可以反复改写)。
;   「34:」「20:」是基本块的标号。一个基本块是一段只从头进入、从尾离开的指令, 跳转只出现在最后一条。
;   标号和虚拟寄存器共用同一个编号序列, 块 20 在跳转和 phi 里写作 %20, 它是块号, 不是第 20 号寄存器。
;   标号后面的 "preds = %20, %34" 列出能跳进这个块的块。
;   函数开头的第一个块不写标号, 隐含的名字是它之前最后一个编号 (这里 17: 的 preds = %9 指的就是它)。
;
; 取数和地址空间
;   %41 = load i32, i32 addrspace(1)* %40
;       从地址 %40 读一个 i32 放进 %41。load 是这里唯一碰内存的指令。
;       addrspace(N) 写明被读的内存属于哪一类。本文件里 (1) 是 device: 权重、激活、输出这些 buffer;
;       (2) 是 constant: M、N、K 这类很小的只读参数。其余编号 (比如 threadgroup 共享存储) 本文件没有用到。
;       Apple 的统一内存指 CPU 与 GPU 共用同一块物理内存; GPU 一侧仍按用途分成几类空间,
;       各类的访问路径和速度不同, 所以每条 load 都写明读的是哪一类。
;   getelementptr T, T* %p, %i    算地址: 基址 %p 向后偏移 i 个 T。只算地址, 不读内存。
;   store T %v, T* %p             把 %v 写到地址 %p。
;
; 整数、类型转换和乘加
;   lshr / shl / and              逻辑右移 / 左移 / 按位与。n>>3 就是 n/8, n>>7 就是 n/128。
;   add / mul / zext              加 / 乘 / 把 32 位整数扩成 64 位 (地址计算用 64 位下标)。
;   icmp (ult, sgt, eq) / select  比较 / 按比较结果二选一。
;   extractelement                从向量里取一个分量 (tid 是 <2 x i32>, 取出 x 和 y)。
;   fpext / fptrunc               bf16 和 float 之间的转换: 变宽 / 变窄。
;   air.convert.f.f32.u.i32       无符号 32 位整数转 float (按名字读出的, 没有查文档)。
;   llvm.fmuladd.f32(a, b, c)     a*b + c。源码允许把乘和加融合成一条 FMA (只舍入一次);
;                                 驱动最终是否发出一条 FMA, 在 AIR 这一层看不到。
;
; 循环 (例子取自 v1.ll 的 34 号块)
;   源码里 acc += x 每一轮都改同一个变量。IR 不允许一个名字赋值两次, 写不出 %35 = %35 + x,
;   所以同一个 acc 在每一轮里有两个名字: 轮首的 %35, 轮末算出的 %62。phi 把它们接起来:
;       34:  ; preds = %20, %34
;         %35 = phi float [ 0.0, %20 ], [ %62, %34 ]
;   读法: 如果是从块 20 (循环之前) 跳进来的, %35 取 0.0; 如果是从块 34 (自己, 上一轮跑完跳回来) 跳进来的,
;   %35 取 %62, 即上一轮末尾算出的新 acc。phi 的名字来自希腊字母 φ, 是编译器理论里的记号, 不是缩写。
;   phi 不是一条会被执行的指令。一般的编译器在分配物理寄存器时把 %35 和 %62 放进同一个寄存器,
;   效果和 x86 里 add rax, ... 原地累加一样; Apple 驱动那一层不公开, 这里没有核对。
;   br i1 %c, label %A, label %B  %c 为真跳到 %A, 为假跳到 %B。br label %A 是无条件跳转。
;   找循环的办法: 先找 phi (跨轮携带的量, 这里是 acc 和 n), 再找跳回自己或更早的块的 br (回边),
;   回边的目标块是循环头。这是按块号看出来的经验判断, 不是 LLVM 的定义。
;
; 每段前面的「── 源码第 N 行」是编译器记下的出处; 「无源码行」表示编译器没有给这条指令记行号。

// %0 %1 %2 %3	scales biases a b（参数表的 buffer 0 到 3，%3 在 gep 里按 i32 用，对得上 b）

define void @quantized_matmul_vanilla_w4a16_g128(... 参数表略 ...) {
  ; ── 源码第 52 行: uint m = tid.x;
  %10 = extractelement <2 x i32> %8, i64 0  // m k（tid.x tid.y）
  ; ── 源码第 53 行: uint k = tid.y;
  %11 = extractelement <2 x i32> %8, i64 1
  ; ── 源码第 54 行: if (m >= uint(M) || k >= uint(K)) return;
  %12 = load i32, i32 addrspace(2)* %5, align 4
  %13 = icmp ult i32 %10, %12
  ; ── 无源码行 (编译器没有给这些指令记行号)
  %14 = load i32, i32 addrspace(2)* %7, align 4
  %15 = icmp ult i32 %11, %14
  ; ── 源码第 54 行: if (m >= uint(M) || k >= uint(K)) return;
  %16 = select i1 %13, i1 %15, i1 false
  br i1 %16, label %17, label %65


17:  ; preds = %9
  ; ── 源码第 56 行: const int words_per_row  = N / 8;    // b 每行的 uint32 数, 8 个 4bit 码一个字
  %18 = load i32, i32 addrspace(2)* %6, align 4
  ; ── 源码第 60 行: for (int n = 0; n < N; ++n) {
  %19 = icmp sgt i32 %18, 0
  br i1 %19, label %20, label %28


20:  ; preds = %17
  ; ── 源码第 57 行: const int groups_per_row = N / 128;  // scales/biases 每行的组数, 128 个元素一组
  %21 = lshr i32 %18, 7
  ; ── 源码第 56 行: const int words_per_row  = N / 8;    // b 每行的 uint32 数, 8 个 4bit 码一个字
  %22 = lshr i32 %18, 3
  ; ── 无源码行 (编译器没有给这些指令记行号)
  %23 = mul i32 %22, %11 // k * words_per_row（块 20 里算一次，循环里复用）
  %24 = mul i32 %21, %11 // k * groups_per_row（同上）
  %25 = mul i32 %18, %10 // m * N（同上）
  ; ── 源码第 60 行: for (int n = 0; n < N; ++n) {
  br label %34


26:  ; preds = %34
  ; ── 源码第 91 行: out[m * K + k] = bfloat16_t(acc);
  %27 = fptrunc float %62 to bfloat
  br label %28


28:  ; preds = %26, %17
  %29 = phi bfloat [ 0xR0000, %17 ], [ %27, %26 ]
  ; ── 源码第 91 行: out[m * K + k] = bfloat16_t(acc);
  %30 = mul i32 %14, %10
  %31 = add i32 %30, %11
  %32 = zext i32 %31 to i64
  %33 = getelementptr inbounds bfloat, bfloat addrspace(1)* %4, i64 %32
  store bfloat %29, bfloat addrspace(1)* %33, align 2
  ; ── 源码第 92 行: }
  br label %65


34:  ; preds = %20, %34
  %35 = phi float [ 0.000000e+00, %20 ], [ %62, %34 ] // acc 和 n（两个 phi，这个块的循环变量）
  %36 = phi i32 [ 0, %20 ], [ %63, %34 ]
  ; ── 源码第 68 行: uint32_t packed = b[k * words_per_row + n / 8];
  %37 = lshr i32 %36, 3          // n / 8             （右移 3 位 = 除以 8）
  %38 = add i32 %37, %23         // n/8 + k*words_per_row   完整下标
  %39 = zext i32 %38 to i64      // 32 位下标扩成 64 位
  %40 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %39   // 地址 = b + 下标 × 4 字节
  %41 = load i32, i32 addrspace(1)* %40, align 4 // 读内存，得到 packed       ← 碰内存
  ; ── 源码第 69 行: uint q = (packed >> (4 * (n % 8))) & 0xF;  // 0xF 就是 Python 的 mask
  %42 = shl i32 %36, 2     // 4n, 源码写的是 4*(n%8)，编译器换成了 (4n) & 28
  %43 = and i32 %42, 28    // (4n) & 0b11100, 取 n=13 验算：4n = 52 = 0b110100，& 0b011100 = 0b010100 = 20，等于槽位 5 乘 4。
  %44 = lshr i32 %41, %43  // packed >> 移位量
  %45 = and i32 %44, 15    // & 0xF
  ; ── 源码第 87 行: float w = float(q) * float(scales[k * groups_per_row + n / 128])
  %46 = tail call float @air.convert.f.f32.u.i32(i32 %45) #6              // q 转成 float
  %47 = lshr i32 %36, 7                                                   // n / 128
  %48 = add i32 %47, %24                                                  // n/128 + k*groups_per_row
  %49 = zext i32 %48 to i64                                               // 扩成 64 位
  %50 = getelementptr inbounds bfloat, bfloat addrspace(1)* %0, i64 %49   // scales 的地址
  %51 = load bfloat, bfloat addrspace(1)* %50, align 2                    // 读 scale ← 碰内存
  %52 = fpext bfloat %51 to float                                         // bf16 变宽成 float
  ; ── 源码第 88 行: + float(biases[k * groups_per_row + n / 128]);
  %53 = getelementptr inbounds bfloat, bfloat addrspace(1)* %1, i64 %49   // biases 的地址，下标沿用 %49
  %54 = load bfloat, bfloat addrspace(1)* %53, align 2                    // 读内存：bias
  %55 = fpext bfloat %54 to float
  %56 = tail call float @llvm.fmuladd.f32(float %46, float %52, float %55)// q*scale + bias，即 w
  ; ── 源码第 89 行: acc += float(a[m * N + n]) * w;
  %57 = add i32 %36, %25          // n + m*N
  %58 = zext i32 %57 to i64
  %59 = getelementptr inbounds bfloat, bfloat addrspace(1)* %2, i64 %58   // a 的地址
  %60 = load bfloat, bfloat addrspace(1)* %59, align 2                    // 读内存：a[n]
  %61 = fpext bfloat %60 to float
  %62 = tail call float @llvm.fmuladd.f32(float %61, float %56, float %35)  // a*w + acc，新的 acc
  ; ── 源码第 60 行: for (int n = 0; n < N; ++n) {
  %63 = add nuw nsw i32 %36, 1      // n+1
  %64 = icmp eq i32 %63, %18        // n+1 是否等于 N
  br i1 %64, label %26, label %34   // 相等去 26（循环外，写回 out），否则回到本块


65:  ; preds = %9, %28
  ; ── 源码第 92 行: }
  ret void
}
