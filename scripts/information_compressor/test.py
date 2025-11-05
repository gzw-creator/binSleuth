import idapro
import re
from collections import defaultdict

# 全局变量：存储导入函数信息
IMPORT_FUNCS = {}

def collect_import_funcs():
    """收集所有导入函数的信息"""
    global IMPORT_FUNCS
    IMPORT_FUNCS.clear()
    
    num_modules = idapro.get_import_module_qty()
    for i in range(num_modules):
        module_name = idapro.get_import_module_name(i)
        if not module_name:
            continue
        
        def imp_cb(ea, name, _ord):
            if name:
                IMPORT_FUNCS[ea] = [name, module_name]
            return True
        
        idapro.enum_import_names(i, imp_cb)

def is_import_or_thunk(ea):
    """检查地址是否为导入函数或thunk"""
    if ea in IMPORT_FUNCS:
        return True
    
    func = idapro.get_func(ea)
    if func and (func.flags & idapro.FUNC_THUNK):
        # 尝试解析thunk目标
        thunk_target = idapro.calc_thunk_func_target(func)
        if thunk_target and thunk_target != idapro.BADADDR:
            return thunk_target in IMPORT_FUNCS
    return False

class VarUsage:
    """记录变量使用信息"""
    def __init__(self, var_name, var_type, pcode_line, 
                 alias_name=None, access_type='r',
                 func_name=None, line_addr=0, context_depth=0):
        self.var_name = var_name
        self.var_type = var_type
        self.pcode_line = pcode_line
        self.alias_name = alias_name
        self.access_type = access_type  # 'r'=读, 'w'=写, 'call'=调用
        self.func_name = func_name
        self.line_addr = line_addr
        self.context_depth = context_depth  # 正数=callee方向, 负数=caller方向
    
    def __str__(self):
        indent = '\t' * abs(self.context_depth)
        alias_info = f" // alias: {self.alias_name}" if self.alias_name else ""
        return f"{indent}{self.func_name}@L{hex(self.line_addr)}| {self.pcode_line}{alias_info}"

class FunctionContext:
    """函数调用上下文"""
    def __init__(self, func_ea, caller_ea=None):
        self.func_ea = func_ea
        self.caller_ea = caller_ea
        self.var_mappings = {}  # callee变量 -> caller变量的映射
        self.depth = 0

class DataFlowAnalyzer:
    """数据流分析器"""
    def __init__(self, max_callee_depth=3, max_caller_depth=3):
        self.max_callee_depth = max_callee_depth
        self.max_caller_depth = max_caller_depth
        self.usage_lines = []
        self.analyzed_funcs = set()
        self.current_cfunc = None
    
    def analyze_forward(self, func_ea, context=None):
        """前向分析：追踪变量如何传递给被调用函数"""
        if context is None:
            context = FunctionContext(func_ea)
        
        # 深度检查
        if context.depth > self.max_callee_depth:
            return
        
        # 避免重复分析
        if func_ea in self.analyzed_funcs and context.depth != 0:
            return
        
        # 获取反编译结果
        cfunc = idapro.decompile(func_ea)
        if not cfunc:
            return
        
        self.analyzed_funcs.add(func_ea)
        self.current_cfunc = cfunc
        func_name = idapro.get_func_name(func_ea)
        
        # 确定要追踪的变量
        tracked_vars = set()
        if context.var_mappings:
            tracked_vars.update(context.var_mappings.keys())
        else:
            # 初始调用：追踪所有局部变量
            for lvar in cfunc.lvars:
                tracked_vars.add(lvar.name)
        
        # 记录变量声明
        for var_name in tracked_vars:
            lvar = self._find_lvar(cfunc, var_name)
            if lvar:
                alias = context.var_mappings.get(var_name, var_name)
                usage = VarUsage(
                    var_name=var_name,
                    var_type=str(lvar.type),
                    pcode_line="[DECLARATION]",
                    alias_name=alias if alias != var_name else None,
                    access_type='decl',
                    func_name=func_name,
                    line_addr=func_ea,
                    context_depth=context.depth
                )
                self.usage_lines.append(usage)
        
        # 遍历伪代码，查找变量使用和函数调用
        alias_map = {}
        for line_idx, line in enumerate(cfunc.pseudocode):
            line_text = idapro.tag_remove(line)
            
            # 检查赋值语句（别名跟踪）
            self._track_aliases(line_text, tracked_vars, alias_map)
            
            # 检查变量使用
            for var_name in tracked_vars:
                if var_name in line_text:
                    final_alias = self._resolve_alias(var_name, alias_map, context.var_mappings)
                    usage = VarUsage(
                        var_name=var_name,
                        var_type=self._get_var_type(cfunc, var_name),
                        pcode_line=line_text.strip(),
                        alias_name=final_alias if final_alias != var_name else None,
                        access_type='r',
                        func_name=func_name,
                        line_addr=func_ea + line_idx,
                        context_depth=context.depth
                    )
                    self.usage_lines.append(usage)
            
            # 检查函数调用
            call_match = re.search(r'(\w+)\s*\(([^)]*)\)', line_text)
            if call_match:
                callee_name = call_match.group(1)
                args_str = call_match.group(2)
                
                callee_ea = idapro.get_name_ea(callee_name)
                if callee_ea != idapro.BADADDR and not is_import_or_thunk(callee_ea):
                    # 分析参数传递
                    self._analyze_call(callee_ea, args_str, tracked_vars, 
                                     context, alias_map, func_name)
    
    def analyze_backward(self, func_ea, context=None):
        """后向分析：追踪变量来源于哪些调用者"""
        if context is None:
            context = FunctionContext(func_ea)
        
        # 深度检查
        if abs(context.depth) > self.max_caller_depth:
            return
        
        # 获取反编译结果
        cfunc = idapro.decompile(func_ea)
        if not cfunc:
            return
        
        func_name = idapro.get_func_name(func_ea)
        
        # 确定要追踪的变量
        tracked_vars = set()
        if context.var_mappings:
            tracked_vars.update(context.var_mappings.keys())
        else:
            for lvar in cfunc.lvars:
                tracked_vars.add(lvar.name)
        
        # 记录当前函数中的变量使用
        for line_idx, line in enumerate(cfunc.pseudocode):
            line_text = idapro.tag_remove(line)
            for var_name in tracked_vars:
                if var_name in line_text:
                    final_alias = context.var_mappings.get(var_name, var_name)
                    usage = VarUsage(
                        var_name=var_name,
                        var_type=self._get_var_type(cfunc, var_name),
                        pcode_line=line_text.strip(),
                        alias_name=final_alias if final_alias != var_name else None,
                        access_type='r',
                        func_name=func_name,
                        line_addr=func_ea + line_idx,
                        context_depth=context.depth
                    )
                    self.usage_lines.append(usage)
        
        # 查找所有调用者
        for caller_ea in idapro.CodeRefsTo(func_ea, 1):
            caller_func = idapro.get_func(caller_ea)
            if not caller_func:
                continue
            
            caller_cfunc = idapro.decompile(caller_func.start_ea)
            if not caller_cfunc:
                continue
            
            # 在调用者中查找调用点
            for line in caller_cfunc.pseudocode:
                line_text = idapro.tag_remove(line)
                if func_name in line_text:
                    # 提取传递的参数
                    call_match = re.search(rf'{func_name}\s*\(([^)]*)\)', line_text)
                    if call_match:
                        args = [arg.strip() for arg in call_match.group(1).split(',')]
                        
                        # 建立参数映射
                        new_context = FunctionContext(caller_func.start_ea, func_ea)
                        new_context.depth = context.depth - 1
                        
                        for idx, arg in enumerate(args):
                            if idx < len(cfunc.lvars):
                                param_name = cfunc.lvars[idx].name
                                if param_name in tracked_vars:
                                    # 从参数映射到调用者的变量
                                    new_context.var_mappings[arg] = context.var_mappings.get(param_name, param_name)
                        
                        if new_context.var_mappings:
                            self.analyze_backward(caller_func.start_ea, new_context)
    
    def _analyze_call(self, callee_ea, args_str, tracked_vars, 
                     context, alias_map, caller_func_name):
        """分析函数调用中的参数传递"""
        args = [arg.strip() for arg in args_str.split(',') if arg.strip()]
        
        callee_cfunc = idapro.decompile(callee_ea)
        if not callee_cfunc:
            return
        
        # 建立新的上下文
        new_context = FunctionContext(callee_ea, context.func_ea)
        new_context.depth = context.depth + 1
        
        # 映射参数
        for idx, arg in enumerate(args):
            # 检查参数是否包含被追踪的变量
            for var_name in tracked_vars:
                if var_name in arg:
                    if idx < len(callee_cfunc.lvars):
                        callee_param = callee_cfunc.lvars[idx].name
                        final_alias = self._resolve_alias(var_name, alias_map, context.var_mappings)
                        new_context.var_mappings[callee_param] = final_alias
        
        if new_context.var_mappings:
            self.analyze_forward(callee_ea, new_context)
    
    def _track_aliases(self, line_text, tracked_vars, alias_map):
        """追踪别名关系（a = b）"""
        assign_match = re.match(r'\s*(\w+)\s*=\s*(\w+)\s*;', line_text)
        if assign_match:
            lhs = assign_match.group(1)
            rhs = assign_match.group(2)
            if rhs in tracked_vars:
                alias_map[lhs] = rhs
    
    def _resolve_alias(self, var_name, alias_map, context_mappings):
        """解析变量的最终别名"""
        seen = {var_name}
        current = var_name
        
        # 先查找本地别名
        while current in alias_map and alias_map[current] not in seen:
            current = alias_map[current]
            seen.add(current)
        
        # 再查找上下文映射
        if current in context_mappings:
            return context_mappings[current]
        
        return current
    
    def _find_lvar(self, cfunc, var_name):
        """查找局部变量"""
        for lvar in cfunc.lvars:
            if lvar.name == var_name:
                return lvar
        return None
    
    def _get_var_type(self, cfunc, var_name):
        """获取变量类型"""
        lvar = self._find_lvar(cfunc, var_name)
        return str(lvar.type) if lvar else "unknown"
    
    def get_dataflow(self, func_ea, var_names=None):
        """获取数据流分析结果"""
        self.usage_lines.clear()
        self.analyzed_funcs.clear()
        
        # 准备初始上下文
        initial_context = FunctionContext(func_ea)
        
        if var_names is None:
            # 追踪所有局部变量
            cfunc = idapro.decompile(func_ea)
            if not cfunc:
                return "Failed to decompile function"
            var_names = [lvar.name for lvar in cfunc.lvars]
        elif isinstance(var_names, str):
            var_names = [var_names]
        
        initial_context.var_mappings = {v: v for v in var_names}
        
        # 执行双向分析
        print(f"[*] Forward analysis (callee direction)...")
        self.analyze_forward(func_ea, initial_context)
        
        self.analyzed_funcs.clear()
        print(f"[*] Backward analysis (caller direction)...")
        self.analyze_backward(func_ea, initial_context)
        
        # 格式化输出
        return self._format_results(func_ea, var_names)
    
    def _format_results(self, func_ea, var_names):
        """格式化分析结果"""
        func_name = idapro.get_func_name(func_ea)
        result = []
        
        result.append("=" * 80)
        result.append(f"Data Flow Analysis for: {func_name} @ {hex(func_ea)}")
        result.append(f"Tracked variables: {', '.join(var_names)}")
        result.append("=" * 80)
        
        # 分离callee和caller结果
        callee_usages = [u for u in self.usage_lines if u.context_depth >= 0]
        caller_usages = [u for u in self.usage_lines if u.context_depth < 0]
        
        result.append("\n---- Callee Trace (Forward) ----")
        for usage in sorted(callee_usages, key=lambda x: (x.context_depth, x.func_name, x.line_addr)):
            result.append(str(usage))
        
        result.append("\n---- Caller Trace (Backward) ----")
        for usage in sorted(caller_usages, key=lambda x: (x.context_depth, x.func_name, x.line_addr)):
            result.append(str(usage))
        
        result.append("\n" + "=" * 80)
        return "\n".join(result)

def main():
    binary_path = "/home/zzw/Desktop/binSleuth/binary/x86_64/O0/units-2.22/units"
    db_opened = False
    
    try:
        print("[*] Opening database...")
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        print("[*] Collecting import functions...")
        collect_import_funcs()
        
        # === 配置分析目标 ===
        target_func_name = "main"  # 修改为目标函数名
        func_ea = idapro.get_name_ea(target_func_name)
        
        if func_ea == idapro.BADADDR:
            print(f"[!] Function '{target_func_name}' not found")
            return
        
        print(f"[*] Target function: {target_func_name} @ {hex(func_ea)}")
        
        # === 配置要追踪的变量 ===
        # 选项1: 追踪特定变量
        # var_names = ["buffer", "size"]
        
        # 选项2: 追踪所有局部变量
        var_names = None
        
        # === 执行数据流分析 ===
        analyzer = DataFlowAnalyzer(
            max_callee_depth=3,   # 向下追踪深度
            max_caller_depth=3    # 向上追踪深度
        )
        
        result = analyzer.get_dataflow(func_ea, var_names)
        
        # === 输出结果 ===
        print(result)
        
        # === 保存到文件 ===
        output_file = "/home/zzw/Desktop/binSleuth/dataflow_result.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"\n[*] Results saved to: {output_file}")
        
    except Exception as e:
        print(f"[!] Error: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        if db_opened:
            print("[*] Closing database...")
            idapro.close_database()

if __name__ == "__main__":
    main()
