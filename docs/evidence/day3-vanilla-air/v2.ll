; quantized_matmul_vanilla_w4a16_g128_v2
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

define void @quantized_matmul_vanilla_w4a16_g128_v2(... 参数表略 ...) {
  ; ── 源码第 133 行: uint m = tid.x;
  %10 = extractelement <2 x i32> %8, i64 0
  ; ── 源码第 134 行: uint k = tid.y;
  %11 = extractelement <2 x i32> %8, i64 1
  ; ── 源码第 135 行: if (m >= uint(M) || k >= uint(K)) return;
  %12 = load i32, i32 addrspace(2)* %5, align 4
  %13 = icmp ult i32 %10, %12
  ; ── 无源码行 (编译器没有给这些指令记行号)
  %14 = load i32, i32 addrspace(2)* %7, align 4
  %15 = icmp ult i32 %11, %14
  ; ── 源码第 135 行: if (m >= uint(M) || k >= uint(K)) return;
  %16 = select i1 %13, i1 %15, i1 false
  br i1 %16, label %17, label %81


17:  ; preds = %9
  ; ── 源码第 137 行: const int words_per_row  = N / 8;    // b 每行的 uint32 数, 8 个 4bit 码一个字
  %18 = load i32, i32 addrspace(2)* %6, align 4
  %19 = sdiv i32 %18, 8
  ; ── 源码第 138 行: const int groups_per_row = N / 128;  // scales/biases 每行的组数, 128 个元素一组
  %20 = sdiv i32 %18, 128
  ; ── 源码第 144 行: const device uint32_t*   b_row = b + k * words_per_row;
  %21 = mul i32 %19, %11
  %22 = zext i32 %21 to i64
  %23 = getelementptr inbounds i32, i32 addrspace(1)* %3, i64 %22
  ; ── 源码第 145 行: const device bfloat16_t* s_row = scales + k * groups_per_row;
  %24 = mul i32 %20, %11
  %25 = zext i32 %24 to i64
  %26 = getelementptr inbounds bfloat, bfloat addrspace(1)* %0, i64 %25
  ; ── 源码第 146 行: const device bfloat16_t* z_row = biases + k * groups_per_row;
  %27 = getelementptr inbounds bfloat, bfloat addrspace(1)* %1, i64 %25
  ; ── 源码第 147 行: const device bfloat16_t* a_row = a + m * N;
  %28 = mul i32 %18, %10
  %29 = zext i32 %28 to i64
  %30 = getelementptr inbounds bfloat, bfloat addrspace(1)* %2, i64 %29
  ; ── 源码第 150 行: for (int g = 0; g < groups_per_row; ++g) {            // 每 128 步: 一组
  %31 = icmp sgt i32 %18, 127
  br i1 %31, label %40, label %34


32:  ; preds = %51
  ; ── 源码第 167 行: out[m * K + k] = bfloat16_t(acc);
  %33 = fptrunc float %78 to bfloat
  br label %34


34:  ; preds = %32, %17
  %35 = phi bfloat [ 0xR0000, %17 ], [ %33, %32 ]
  ; ── 源码第 167 行: out[m * K + k] = bfloat16_t(acc);
  %36 = mul i32 %14, %10
  %37 = add i32 %36, %11
  %38 = zext i32 %37 to i64
  %39 = getelementptr inbounds bfloat, bfloat addrspace(1)* %4, i64 %38
  store bfloat %35, bfloat addrspace(1)* %39, align 2
  ; ── 源码第 168 行: }
  br label %81


40:  ; preds = %17, %51
  %41 = phi float [ %78, %51 ], [ 0.000000e+00, %17 ]
  %42 = phi i32 [ %52, %51 ], [ 0, %17 ]
  ; ── 源码第 151 行: const float scale = float(s_row[g]);
  %43 = zext i32 %42 to i64
  %44 = getelementptr inbounds bfloat, bfloat addrspace(1)* %26, i64 %43
  %45 = load bfloat, bfloat addrspace(1)* %44, align 2
  %46 = fpext bfloat %45 to float
  ; ── 源码第 152 行: const float bias  = float(z_row[g]);
  %47 = getelementptr inbounds bfloat, bfloat addrspace(1)* %27, i64 %43
  %48 = load bfloat, bfloat addrspace(1)* %47, align 2
  %49 = fpext bfloat %48 to float
  ; ── 无源码行 (编译器没有给这些指令记行号)
  %50 = shl nsw i32 %42, 4
  ; ── 源码第 153 行: for (int wi = 0; wi < 16; ++wi) {                 // 每 8 步: 一组 128 个码 = 16 个字
  br label %54


51:  ; preds = %62
  ; ── 源码第 150 行: for (int g = 0; g < groups_per_row; ++g) {            // 每 128 步: 一组
  %52 = add nuw nsw i32 %42, 1
  %53 = icmp eq i32 %52, %20
  br i1 %53, label %32, label %40


54:  ; preds = %40, %62
  %55 = phi float [ %41, %40 ], [ %78, %62 ]
  %56 = phi i32 [ 0, %40 ], [ %63, %62 ]
  ; ── 源码第 154 行: const int word = g * 16 + wi;
  %57 = add nuw nsw i32 %56, %50
  ; ── 源码第 155 行: const uint32_t packed = b_row[word];
  %58 = zext i32 %57 to i64
  %59 = getelementptr inbounds i32, i32 addrspace(1)* %23, i64 %58
  %60 = load i32, i32 addrspace(1)* %59, align 4
  ; ── 无源码行 (编译器没有给这些指令记行号)
  %61 = shl nsw i32 %57, 3
  ; ── 源码第 156 行: for (int s = 0; s < 8; ++s) {                 // 每步: 字里第 s 个码
  br label %65


62:  ; preds = %65
  ; ── 源码第 153 行: for (int wi = 0; wi < 16; ++wi) {                 // 每 8 步: 一组 128 个码 = 16 个字
  %63 = add nuw nsw i32 %56, 1
  %64 = icmp eq i32 %63, 16
  br i1 %64, label %51, label %54


65:  ; preds = %54, %65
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


81:  ; preds = %9, %34
  ; ── 源码第 168 行: }
  ret void
}
