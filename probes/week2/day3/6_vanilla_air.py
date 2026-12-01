"""把 vanilla 各版 kernel 编成 LLVM IR (AIR), 每条指令前面标出它来自哪一行源码。

跑法 (仓库根目录): .venv/bin/python probes/week2/day3/6_vanilla_air.py [输出目录]
产物 (默认 docs/evidence/day3-vanilla-air/):
  v1.ll       第 1 版 quantized_matmul_vanilla_w4a16_g128   的 IR, 穿插源码行
  v2.ll       第 2 版 quantized_matmul_vanilla_w4a16_g128_v2 的 IR, 穿插源码行
  v3.ll       第 3 版 quantized_matmul_vanilla_w4a16_g128_v3 的 IR, 穿插源码行
              (以后有 v4, 在下面的 FUNCS 里加一行即可; 已存在的 .ll 跳过, 只生成缺的)
  summary.txt 每个基本块有几条 device load, 哪个块是循环头

源码行从哪来: 编译时加 -gline-tables-only, 编译器给每条指令挂一个 !dbg 标记, 标记指向
文件末尾的 !DILocation(line: N)。这里把标记换成「源码第 N 行」的原文, 同一行连续的指令只写一次。
所以不需要任何手写的说明表: 对照关系是编译器自己记下的。

AIR 是 Metal 前端 (xcrun metal) 的产物, GPU 驱动加载 metallib 时还会再编译成机器码, 那一层
Apple 不公开; 这里能回答的是「源码里的取数在编译后还剩几条、在哪一层循环里」。
"""

import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src/extensions/src/quantized_matmul.metal"
INC = ROOT / ".venv/lib/python3.10/site-packages/mlx/include"
FUNCS = {"v1": "quantized_matmul_vanilla_w4a16_g128",
         "v2": "quantized_matmul_vanilla_w4a16_g128_v2",
         "v3": "quantized_matmul_vanilla_w4a16_g128_v3"}

GUIDE = """\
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
"""


def compile_ir(work: Path) -> str:
    """复制一份源文件到临时目录, 带调试行表编成 IR。行号与工作区文件一致。"""
    metal = work / "q.metal"
    metal.write_text(SRC.read_text())
    out = work / "q.ll"
    cmd = ["xcrun", "-sdk", "macosx", "metal",
           f"-I{ROOT / 'src/extensions'}", f"-I{INC}", f"-I{INC / 'metal_cpp'}",
           f"-I{INC / 'mlx/backend/metal/kernels/metal_3_1'}",
           "-fno-fast-math", "-Wno-c++17-extensions", "-Wno-c++20-extensions",
           "-gline-tables-only", "-S", "-emit-llvm", str(metal), "-o", str(out)]
    subprocess.run(cmd, check=True, stderr=subprocess.DEVNULL)
    return out.read_text()


def locations(ir: str) -> dict[str, int]:
    """!DILocation 表: 标记编号 -> 我们这个文件里的源码行。
    被内联进来的头文件函数 (带 inlinedAt) 一路追到调用它的那一行。"""
    raw = {}
    for m in re.finditer(r"^!(\d+) = (?:distinct )?!DILocation\(line: (\d+),[^\n]*?(?:inlinedAt: !(\d+))?\)", ir, re.M):
        raw[m.group(1)] = (int(m.group(2)), m.group(3))
    out = {}
    for k in raw:
        line, at = raw[k]
        while at:
            line, at = raw[at]
        out[k] = line
    return out


def annotate(ir: str, fn: str, locs: dict[str, int], source: list[str]):
    """切出函数体, 返回 (带源码行的文本, 每个基本块的 device load 数, 循环头及其回边计数)。"""
    m = re.search(r"^define [^\n]*@" + re.escape(fn) + r"\(", ir, re.M)
    body = ir[m.start(): ir.index("\n}", m.start()) + 2].splitlines()
    out = [f"define void @{fn}(... 参数表略 ...) {{"]
    blocks: dict[str, list[str]] = {}
    block, shown = "entry", None
    for line in body[1:]:
        head = re.match(r"^(\d+):", line)
        if head:
            block, shown = head.group(1), None
            out.append("")
            out.append(re.sub(r"\s{3,}", "  ", line))
            continue
        if not line.strip() or line.strip() == "}":
            out.append(line)
            continue
        dbg = re.search(r"!dbg !(\d+)", line)
        src_line = locs.get(dbg.group(1)) if dbg else None
        if src_line != shown:
            shown = src_line
            if src_line is None:
                out.append("  ; ── 无源码行 (编译器没有给这些指令记行号)")
            else:
                out.append(f"  ; ── 源码第 {src_line} 行: {source[src_line - 1].strip()}")
        clean = re.sub(r",? !(?:dbg|tbaa|alias\.scope|noalias|llvm\.loop|range|nonnull) !\d+", "", line)
        out.append(clean)
        blocks.setdefault(block, []).append(clean)
    headers = {}
    for src, lines in blocks.items():
        br = next((l for l in reversed(lines) if l.strip().startswith("br ")), "")
        cmp = next((l for l in reversed(lines) if "icmp eq" in l), "")
        bound = re.search(r"icmp eq i32 %\d+, (\S+)$", cmp.strip())
        for t in re.findall(r"label %(\d+)", br):
            if src != "entry" and int(t) <= int(src):
                headers[t] = bound.group(1) if bound else "?"
    return "\n".join(out) + "\n", blocks, headers


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "docs/evidence/day3-vanilla-air"
    out_dir.mkdir(parents=True, exist_ok=True)
    source = SRC.read_text().splitlines()
    # 已存在的 .ll 可能带手写批注 (v1.ll 就有), 重新生成会覆盖掉, 所以跳过。
    # summary.txt 仍覆盖所有版本, 它只从 IR 数出来, 不含批注。
    existing = {tag for tag in FUNCS if (out_dir / f"{tag}.ll").exists()}
    if existing:
        print("已存在, 不覆盖: " + ", ".join(sorted(f"{t}.ll" for t in existing)))
    with tempfile.TemporaryDirectory(prefix="vanilla-air.") as tmp:
        ir = compile_ir(Path(tmp))
    locs = locations(ir)
    summary = []
    for tag, fn in FUNCS.items():
        text, blocks, headers = annotate(ir, fn, locs, source)
        if tag not in existing:
            (out_dir / f"{tag}.ll").write_text(f"; {fn}\n; 源码: src/extensions/src/quantized_matmul.metal\n{GUIDE}\n{text}")
        summary.append(f"== {tag} ({fn}) ==")
        for name, lines in blocks.items():
            loads = [l for l in lines if " = load " in l and "addrspace(1)" in l]
            if loads:
                loop = f"  [loop header, exit when counter == {headers[name]}]" if name in headers else ""
                summary.append(f"  block %{name}: {len(loads)} device load(s){loop}")
    (out_dir / "summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
