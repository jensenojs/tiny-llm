"""读一份已嵌入采样数据的 Metal trace，把 Apple 给出的指令代价归到源码行上。

入口是 benches/week2_source_costs.py；本文件由它在版本核对之后加载，单独运行时
需要设置环境变量 FORGE_RUN（输出目录），参数是 streamData 文件路径。

数据走的路径。下面每个类和方法都来自 Xcode 私有框架 GTShaderProfiler，没有公开
文档；类名、方法签名、结构体布局取自已安装框架的 Objective-C 运行时类型编码，
换 Xcode 版本后需要重新核对：

    streamData 所在目录
      -> GTShaderProfilerStreamData             读入采样归档
      -> GTShaderProfilerStreamDataProcessor    处理采样，产出 result 与 mioData
      -> mioData.costTimeline                   GTMioTraceTimelineData
           -> binaries[i]                       每个被采到的 shader 二进制
                -> instructionCost(k)           第 k 条机器指令的代价 (CostInfo)
                -> debugRangeForInstruction(k)  第 k 条指令来自哪一行源码

输出写到 $FORGE_RUN：
    decoded-profile-types.json  各对象的类名与方法表、pipeline 计时，用来核对私有 API 的形状
    line-cost-data.json         代价数据，字段见 extract()

只读已有的采样，不新建 capture，不向 GPU 提交工作。
"""
import ctypes as C
import json
import os
import sys
import time
from pathlib import Path

FRAMEWORK = '/Applications/Xcode.app/Contents/PlugIns/GPUDebugger.ideplugin/Contents/Frameworks/GTShaderProfiler.framework/Versions/A/GTShaderProfiler'

# 从 Python 调 Objective-C：一次方法调用 [obj selector:arg] 在 C 层就是
# objc_msgSend(obj, selector, arg)。下面加载 Foundation 与 GTShaderProfiler，
# 声明要用到的 Objective-C 运行时函数的参数与返回类型。
C.CDLL('/System/Library/Frameworks/Foundation.framework/Foundation', mode=C.RTLD_GLOBAL)
framework = C.CDLL(FRAMEWORK, mode=C.RTLD_GLOBAL)
objc = C.CDLL('/usr/lib/libobjc.A.dylib')
objc.objc_getClass.argtypes = [C.c_char_p]
objc.objc_getClass.restype = C.c_void_p
objc.sel_registerName.argtypes = [C.c_char_p]
objc.sel_registerName.restype = C.c_void_p
objc.object_getClassName.argtypes = [C.c_void_p]
objc.object_getClassName.restype = C.c_char_p
objc.class_copyMethodList.argtypes = [C.c_void_p, C.POINTER(C.c_uint)]
objc.class_copyMethodList.restype = C.POINTER(C.c_void_p)
objc.method_getName.argtypes = [C.c_void_p]
objc.method_getName.restype = C.c_void_p
objc.sel_getName.argtypes = [C.c_void_p]
objc.sel_getName.restype = C.c_char_p
objc.method_getTypeEncoding.argtypes = [C.c_void_p]
objc.method_getTypeEncoding.restype = C.c_char_p
objc.object_getClass.argtypes = [C.c_void_p]
objc.object_getClass.restype = C.c_void_p
libc = C.CDLL('/usr/lib/libSystem.B.dylib')
libc.free.argtypes = [C.c_void_p]
address = C.cast(objc.objc_msgSend, C.c_void_p).value

def cls(name):
    """按类名取 Objective-C 类对象。"""
    ptr = objc.objc_getClass(name.encode())
    assert ptr, name
    return ptr

def call(obj, selector, result=C.c_void_p, args=()):
    """执行 [obj selector...]。

    result 是返回值的 ctypes 类型，args 是 (ctypes 类型, 值) 序列。每次调用按这组
    类型把 objc_msgSend 转成对应的函数指针。类型写错时调用照样返回，读到的是错位
    的内存，所以结构体大小在 extract() 开头用 assert 核对。
    """
    assert obj, selector
    func = C.CFUNCTYPE(result, C.c_void_p, C.c_void_p, *(t for t, _ in args))(address)
    return func(obj, objc.sel_registerName(selector.encode()), *(v for _, v in args))

def string(text):
    return call(cls('NSString'), 'stringWithUTF8String:', args=((C.c_char_p, text.encode()),))

def text(obj):
    if not obj:
        return None
    return call(obj, 'UTF8String', C.c_char_p).decode()

def cname(obj):
    return objc.object_getClassName(obj).decode() if obj else None

def methods(obj):
    n = C.c_uint()
    ptr = objc.class_copyMethodList(objc.object_getClass(obj), C.byref(n))
    result = []
    for i in range(n.value):
        result.append({'selector': objc.sel_getName(objc.method_getName(ptr[i])).decode(),
                       'encoding': objc.method_getTypeEncoding(ptr[i]).decode()})
    libc.free(ptr)
    return result

def safe_summary(obj):
    """对象的类名与方法表，写进 decoded-profile-types.json 供核对 API 形状。"""
    if not obj:
        return None
    return {'class': cname(obj), 'methods': methods(obj)}

# 以下结构体的字段顺序与大小取自已安装框架的类型编码，字段名除 value/channels
# 的编号外都沿用原解码器的命名，含义未逐一核实。

class CostContext(C.Structure):
    # 代价的作用范围。extract() 把 binary 自身的 scope 原样传回给逐行、逐指令查询，
    # 保证三种查询问的是同一个范围。
    _fields_ = [('level', C.c_ushort), ('scope', C.c_ushort),
                ('level_identifier', C.c_uint), ('scope_identifier', C.c_uint64)]

class CostInfo(C.Structure):
    # 一份代价，304 字节。
    # value0、value1：两个代价分量，两者之和是这一项的总代价，单位是加权指令代价，
    #   不是周期。Apple 的类型编码里没有字段名；原解码器作者在 leaf_rows 里把它们
    #   叫作 alu_cost、non_alu_cost，同时在这里注明这些通道尚未独立核对。
    #   用组成已知的 kernel 采样后对照，可以核对这个命名。
    # channels0、channels1：value0、value1 各自再拆成 10 个通道，同样没有名字。
    # count0、counts、tail：计数类字段，含义未核实。
    _fields_ = [('context', CostContext), ('value0', C.c_double),
                ('channels0', C.c_double * 10), ('value1', C.c_double),
                ('channels1', C.c_double * 10), ('count0', C.c_uint64),
                ('counts', C.c_uint64 * 10), ('tail', C.c_uint64 * 3)]

class DebugLocation(C.Structure):
    # 一个源码位置。line 为 0 表示编译器生成的指令，没有对应源码行。
    _fields_ = [('function_index', C.c_uint), ('path_index', C.c_uint),
                ('line', C.c_uint), ('column', C.c_uint)]

class DebugRange(C.Structure):
    # 一段机器指令对应的源码位置。本文件只用 location_index，它是 debugLocations
    # 数组的下标。要求编译 shader 时带 -gline-tables-only，否则没有这张表。
    _pack_ = 4
    _fields_ = [('instruction_index', C.c_uint), ('address', C.c_uint64),
                ('length', C.c_uint64), ('location_index', C.c_uint),
                ('parent_range_index', C.c_uint)]

class BuilderOptions(C.Structure):
    # 只在 main() 的 direct 模式使用；week2_source_costs.py 走的是 processor 模式。
    _fields_ = [('filter_by_command_buffer_times', C.c_bool),
                ('generate_standalone_config', C.c_bool),
                ('use_legacy_LLVM_processing', C.c_bool),
                ('use_legacy_clique_processing', C.c_bool)]

def extract(mio):
    """从 costTimeline 取出每个 shader 二进制的代价。

    每个二进制给出两种逐行口径：

    rows       对每个源码行调用 costForLine，由 Apple 汇总这一行的代价。内联展开
               的指令会同时计入被内联函数的行和调用处的行，各行互相重叠，不能相加。
    leaf_rows  对每条机器指令调用 instructionCost，按 debugRange 归到一行后累加。
               每条指令只计一次，各行之和加上 unmapped_cost 等于该二进制的总代价，
               函数末尾的两个 assert 检查这条守恒。

    两种口径的每行都保留两个分量（含义见 CostInfo）：rows 里叫 value0、value1，
    leaf_rows 里叫 alu_cost、non_alu_cost。
    """
    # ctypes 布局和框架里的真实布局对不上时，后面读到的全是错位数据，先在这里拦下。
    assert C.sizeof(CostInfo) == 304 and C.sizeof(DebugLocation) == 16
    array = call(mio, 'binaries')
    n = call(array, 'count', C.c_uint64)
    assert n < 256
    # 整个 trace 的总代价。
    gpu = CostInfo.from_buffer_copy(call(mio, 'gpuCost', C.POINTER(CostInfo)).contents)
    result = {'gpu_value0': gpu.value0, 'gpu_value1': gpu.value1,
              'gpu_channels0': list(gpu.channels0), 'gpu_channels1': list(gpu.channels1),
              'gpu_instruction_count': gpu.count0,
              'gpu_context': [gpu.context.level, gpu.context.scope,
                              gpu.context.level_identifier, gpu.context.scope_identifier],
              'binaries': []}
    result['trace_counts'] = {name: call(mio, name, C.c_uint64)
                              for name in ('drawCount', 'costCount', 'kicksCount', 'drawTraceCount', 'totalCliqueCost')}
    for i in range(n):
        binary = call(array, 'objectAtIndex:', args=((C.c_uint64, i),))
        count = call(binary, 'debugLocationCount', C.c_uint64)
        assert count < 100000
        # 这个二进制自身的总代价；own.context 是后面所有查询共用的范围。
        own = CostInfo.from_buffer_copy(call(binary, 'cost', C.POINTER(CostInfo)).contents)
        api_total = call(binary, 'totalCostForScope:scopeIdentifier:dataMaster:', C.c_double,
                         args=((C.c_ushort, own.context.scope), (C.c_uint64, own.context.scope_identifier),
                               (C.c_ushort, 2)))
        locations = call(binary, 'debugLocations', C.POINTER(DebugLocation))

        # 口径一 rows：按源码行查询。同一行可能出现在多个 location 里，只问一次。
        # sample_locations 记前 8 个原始 location，用来人工核对字段是否读对。
        rows = []
        sample_locations = []
        unique = set()
        for j in range(count):
            loc = locations[j]
            if j < 8:
                sample_locations.append({'raw': [loc.function_index, loc.path_index, loc.line, loc.column],
                                         'file': text(call(binary, 'debugFilePathForDebugLocationAtIndex:', args=((C.c_uint, j),))),
                                         'function': text(call(binary, 'debugFunctionNameForDebugLocationAtIndex:', args=((C.c_uint, j),)))})
            if not loc.line or (loc.path_index, loc.line) in unique:
                continue
            unique.add((loc.path_index, loc.line))
            fullpath = text(call(binary, 'debugFilePathForDebugLocationAtIndex:', args=((C.c_uint, j),)))
            function = text(call(binary, 'debugFunctionNameForDebugLocationAtIndex:', args=((C.c_uint, j),)))
            mapped_path_index = call(binary, 'fullPathIndexForFilePath:', C.c_uint,
                                     args=((C.c_void_p, string(fullpath)),))
            assert mapped_path_index != 0xffffffff
            cost = CostInfo()
            instructions = C.c_uint()
            ok = call(binary, 'costForLine:fullPathIndex:scope:scopeIdentifier:cost:numInstructions:', C.c_bool,
                      args=((C.c_uint, loc.line), (C.c_uint, mapped_path_index),
                            (C.c_ushort, own.context.scope),
                            (C.c_uint64, own.context.scope_identifier),
                            (C.POINTER(CostInfo), C.byref(cost)),
                            (C.POINTER(C.c_uint), C.byref(instructions))))
            if ok:
                rows.append({'file': fullpath, 'function': function, 'line': loc.line,
                             'path_index': loc.path_index, 'value0': cost.value0,
                             'value1': cost.value1, 'channels0': list(cost.channels0),
                             'num_instructions': instructions.value})
        # 口径二 leaf_rows：逐条机器指令取代价，再按源码行累加。
        # summed 是全部指令代价之和；unmapped 是找不到源码位置的那部分。
        leaf = {}
        instruction_count = call(binary, 'instructionInfoCount', C.c_uint64)
        assert instruction_count < 100000 and C.sizeof(DebugRange) == 28
        summed = 0.0
        unmapped = 0.0
        for k in range(instruction_count):
            cost = CostInfo()
            ok = call(binary, 'instructionCost:scope:scopeIdentifier:cost:', C.c_bool,
                      args=((C.c_uint, k), (C.c_ushort, own.context.scope),
                            (C.c_uint64, own.context.scope_identifier),
                            (C.POINTER(CostInfo), C.byref(cost))))
            value = cost.value0 + cost.value1
            if not ok or not value:
                continue  # 没被采到的指令代价为 0，跳过
            summed += value
            pointer = call(binary, 'debugRangeForInstructionAtIndex:', C.POINTER(DebugRange), args=((C.c_uint, k),))
            if not pointer or pointer.contents.location_index >= count:
                unmapped += value
                continue
            index = pointer.contents.location_index
            loc = locations[index]
            file = text(call(binary, 'debugFilePathForDebugLocationAtIndex:', args=((C.c_uint, index),)))
            function = text(call(binary, 'debugFunctionNameForDebugLocationAtIndex:', args=((C.c_uint, index),)))
            key = (file, function, loc.line)
            # instruction_sites 数的是这一行对应几条静态指令，不是执行次数。
            # alu_cost / non_alu_cost 是原解码器作者给 value0 / value1 起的名字。
            entry = leaf.setdefault(key, {'file': file, 'function': function, 'line': loc.line,
                                          'alu_cost': 0.0, 'non_alu_cost': 0.0, 'instruction_sites': 0})
            entry['alu_cost'] += cost.value0
            entry['non_alu_cost'] += cost.value1
            entry['instruction_sites'] += 1
        # 守恒检查：逐指令之和等于二进制总代价；各行之和加未映射部分等于逐指令之和。
        assert abs(summed - (own.value0 + own.value1)) < 1e-7, 'INSTRUCTION_COST_TOTAL_MISMATCH'
        assert abs(sum(x['alu_cost'] + x['non_alu_cost'] for x in leaf.values()) + unmapped - summed) < 1e-7
        result['binaries'].append({'index': i, 'class': cname(binary),
                                   'debug_location_count': count,
                                   'value0': own.value0, 'value1': own.value1,
                                   'API_compute_total': api_total,
                                   'static_instruction_count': instruction_count,
                                   'instruction_cost_sum': summed, 'unmapped_cost': unmapped,
                                   'leaf_rows': list(leaf.values()),
                                   'channels0': list(own.channels0), 'channels1': list(own.channels1),
                                   'instruction_count': own.count0, 'tail': list(own.tail),
                                   'sample_locations': sample_locations,
                                   'context': [own.context.level, own.context.scope,
                                               own.context.level_identifier, own.context.scope_identifier],
                                   'rows': rows})
    return result

def pipeline_timings(result):
    """每个 pipeline state 的 shader 函数名与计时，和代价数据是两份独立的记录。"""
    if not result:
        return []
    shader_result = call(result, 'shaderProfilerResult')
    pipelines = call(shader_result, 'pipelineStates')
    def array_values(value):
        if call(value, 'isKindOfClass:', C.c_bool, args=((C.c_void_p, cls('NSDictionary')),)):
            return call(value, 'allValues')
        assert call(value, 'isKindOfClass:', C.c_bool, args=((C.c_void_p, cls('NSArray')),))
        return value
    values = array_values(pipelines)
    n = call(values, 'count', C.c_uint64)
    assert n < 256
    rows = []
    for i in range(n):
        pipeline = call(values, 'objectAtIndex:', args=((C.c_uint64, i),))
        timing = call(pipeline, 'timingInfo')
        functions = call(pipeline, 'shaderFunctions')
        function_values = array_values(functions)
        nf = call(function_values, 'count', C.c_uint64)
        assert nf < 32
        names = [text(call(call(function_values, 'objectAtIndex:', args=((C.c_uint64, j),)), 'name')) for j in range(nf)]
        rows.append({'object_id': call(pipeline, 'objectId', C.c_uint64),
                     'shader_functions': names,
                     'time_ns': call(timing, 'time', C.c_uint64),
                     'compute_time_ns': call(timing, 'computeTime', C.c_uint64)})
    return rows

def main():
    """argv[1] 是 streamData 路径，可选 argv[2] 为 direct 或 direct-filter。

    默认走 processor：先由 GTShaderProfilerStreamDataProcessor 处理采样，再从它取
    mioData。direct 跳过 processor，直接用 GTMioTraceData 构造 mioData，此时没有
    pipeline 计时。两条路最后都从 mioData 读 costTimeline 交给 extract()。
    """
    pool = call(cls('NSAutoreleasePool'), 'new')
    run = Path(os.environ['FORGE_RUN'])
    source = Path(sys.argv[1])
    # 4 MiB 上限沿用原解码器，来由未查；超过它的 streamData 在本机没有验证过。
    assert source.name == 'streamData' and source.stat().st_size < 4 * 1024**2
    # The saved APS metadata names its existing raw profiling files relatively.
    # Preserve the archive and resolve those references from their own directory.
    os.chdir(source.parent)
    # The directory form of Apple's loader binds dataFileURL, resolving the
    # existing Profiling_f_N.raw references. The plain-file form does not.
    url = call(cls('NSURL'), 'fileURLWithPath:', args=((C.c_void_p, string(str(source.parent))),))
    stream = call(cls('GTShaderProfilerStreamData'), 'dataFromArchivedDataURL:', args=((C.c_void_p, url),))
    assert stream, 'STREAM_DECODE_NIL'
    helper = Path('/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/Library/GPUToolsPlatform/PlugIns/GTLLVMHelper')
    helper_value = string(str(helper)) if helper.is_file() else None
    direct = len(sys.argv) > 2 and sys.argv[2].startswith('direct')
    if direct:
        options = BuilderOptions(sys.argv[2] == 'direct-filter', False, False, False)
        processor, result = None, None
        mio = call(cls('GTMioTraceData'), 'alloc')
        mio = call(mio, 'initWithStreamData:llvmHelperPath:options:',
                   args=((C.c_void_p, stream), (C.c_void_p, helper_value), (BuilderOptions, options)))
        call(mio, 'loadTimeline', None)
    else:
        processor = call(cls('GTShaderProfilerStreamDataProcessor'), 'alloc')
        processor = call(processor, 'initWithStreamData:llvmHelperPath:', args=((C.c_void_p, stream), (C.c_void_p, helper_value)))
        assert processor
        call(processor, 'processStreamData', None)
        call(processor, 'waitUntilFinished', None)
        result = call(processor, 'result')
        mio = call(processor, 'mioData')
    # loadCostTimeline 在后台加载，这里轮询到加载结束，最多等 12 秒。
    print('LOAD_COST_TIMELINE_BEGIN', flush=True)
    call(mio, 'loadCostTimeline', None)
    deadline = time.monotonic() + 12
    while call(mio, 'loadingCostTimeline', C.c_bool):
        assert time.monotonic() < deadline, 'COST_TIMELINE_TIMEOUT'
        time.sleep(.01)
    print('LOAD_COST_TIMELINE_END', flush=True)
    cost_timeline = call(mio, 'costTimeline')
    print('COST_TIMELINE_CLASS', cname(cost_timeline), flush=True)
    facts = {'stream': cname(stream), 'processor': cname(processor),
             'result': safe_summary(result), 'mio': safe_summary(mio),
             'helper': str(helper) if helper_value else None,
             'has_separate_costs': call(mio, 'hasSeparateCostsTimeline', C.c_bool)}
    file_url = call(stream, 'dataFileURL')
    facts['data_file_URL'] = text(call(file_url, 'absoluteString')) if file_url else None
    facts['cost_timeline'] = safe_summary(cost_timeline)
    facts['pipeline_timings'] = pipeline_timings(result)
    if result:
        selectors = {x['selector'] for x in facts['result']['methods']}
        for key in ('mioData', 'shaderProfilerResult'):
            if key in selectors:
                value = call(result, key)
                facts[key] = safe_summary(value)
    # 两个输出文件各有大小上限，防止意外把大块数据写进输出目录。
    raw = json.dumps(facts, indent=2).encode()
    assert len(raw) < 1024**2
    (run / 'decoded-profile-types.json').write_bytes(raw)
    assert cname(cost_timeline) == 'GTMioTraceTimelineData'
    extracted = extract(cost_timeline)
    payload = json.dumps(extracted, indent=2).encode()
    assert len(payload) < 2 * 1024**2
    (run / 'line-cost-data.json').write_bytes(payload)
    print(json.dumps({'gpu_weighted_cost': extracted['gpu_value0'] + extracted['gpu_value1'],
                      'binaries': [{'index': b['index'], 'cost': b['value0'] + b['value1'],
                                    'inclusive_source_rows': len(b['rows']),
                                    'instruction_sum_matches': abs(b['instruction_cost_sum'] - b['value0'] - b['value1']) < 1e-7}
                                   for b in extracted['binaries']]}))
    print(json.dumps({k: v if not isinstance(v, dict) else v.get('class') for k, v in facts.items()}))
    call(mio if direct else processor, 'release', None)
    call(pool, 'drain', None)

if __name__ == '__main__':
    main()
