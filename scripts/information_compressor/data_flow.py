import idapro
import re
import idaapi
import ida_funcs
import ida_hexrays
import ida_name
import ida_lines
import idautils
from collections import defaultdict


IMPORT_FUNCS = {}

def collect_import_funcs():
    global IMPORT_FUNCS
    IMPORT_FUNCS.clear()
    
    num_modules = idaapi.get_import_module_qty()
    for i in range(num_modules):
        module_name = idaapi.get_import_module_name(i)
        if not module_name:
            continue
        
        def imp_cb(ea, name, _ord):
            if name:
                IMPORT_FUNCS[ea] = [name, module_name]
            return True
        
        idaapi.enum_import_names(i, imp_cb)

def is_import_or_thunk(ea):
    if ea in IMPORT_FUNCS:
        return True
    
    func = ida_funcs.get_func(ea)
    if func and (func.flags & ida_funcs.FUNC_THUNK):
        thunk_info = ida_funcs.calc_thunk_func_target(func)
        if thunk_info and thunk_info != idaapi.BADADDR:
            return thunk_info in IMPORT_FUNCS
    return False

class VarUsage:
    def __init__(self, var_name, var_type, pcode_line, 
                 alias_name=None, access_type='r',
                 func_name=None, line_addr=0, context_depth=0):
        self.var_name = var_name
        self.var_type = var_type
        self.pcode_line = pcode_line
        self.alias_name = alias_name
        self.access_type = access_type  
        self.func_name = func_name
        self.line_addr = line_addr
        self.context_depth = context_depth 
    
    def __str__(self):
        indent = '\t' * abs(self.context_depth)
        alias_info = f" // alias: {self.alias_name}" if self.alias_name else ""
        return f"{indent}{self.func_name}@L{hex(self.line_addr)}| {self.pcode_line}{alias_info}"

class CodeSnippet:
    def __init__(self, code, func_name, row_num, line_addr, depth=0):
        self.code = code.strip()
        self.func_name = func_name
        self.row_num = row_num
        self.line_addr = line_addr
        self.depth = depth 
    
    def __str__(self):
        return f"{{{self.code}, {self.func_name}-row{self.row_num}}}"
    
    def to_dict(self):
        return {
            'code': self.code,
            'func_name': self.func_name,
            'row_num': self.row_num,
            'line_addr': hex(self.line_addr),
            'depth': self.depth
        }

class FunctionContext:
    def __init__(self, func_ea, caller_ea=None):
        self.func_ea = func_ea
        self.caller_ea = caller_ea
        self.var_mappings = {} 
        self.depth = 0

class DataFlowAnalyzer:
    def __init__(self, max_callee_depth=3, max_caller_depth=3):
        self.max_callee_depth = max_callee_depth
        self.max_caller_depth = max_caller_depth
        self.usage_lines = []
        self.analyzed_funcs = set()
        self.current_cfunc = None
        self.variable_snippets = {} 
    
    def analyze_forward(self, func_ea, context=None):
        
        if context is None:
            context = FunctionContext(func_ea)
        
        if context.depth > self.max_callee_depth:
            return
        
        if func_ea in self.analyzed_funcs and context.depth != 0:
            return
        
        func = ida_funcs.get_func(func_ea)
        if not func:
            return
        
        try:
            cfunc = ida_hexrays.decompile(func)
        except:
            return
        
        if not cfunc:
            return
        
        self.analyzed_funcs.add(func_ea)
        self.current_cfunc = cfunc
        func_name = ida_funcs.get_func_name(func_ea)
        
        tracked_vars = set()
        if context.var_mappings:
            tracked_vars.update(context.var_mappings.keys())
        else:
            lvars = cfunc.get_lvars()
            if lvars:
                for lvar in lvars:
                    if lvar.name:
                        tracked_vars.add(lvar.name)
        
        for var_name in tracked_vars:
            lvar = self._find_lvar(cfunc, var_name)
            if lvar:
                alias = context.var_mappings.get(var_name, var_name)
                usage = VarUsage(
                    var_name=var_name,
                    var_type=str(lvar.type()),
                    pcode_line="[DECLARATION]",
                    alias_name=alias if alias != var_name else None,
                    access_type='decl',
                    func_name=func_name,
                    line_addr=func_ea,
                    context_depth=context.depth
                )
                self.usage_lines.append(usage)
        
        alias_map = {}
        pseudocode = cfunc.get_pseudocode()
        for line_idx in range(len(pseudocode)):
            line_text = ida_lines.tag_remove(pseudocode[line_idx].line)
            
            self._track_aliases(line_text, tracked_vars, alias_map)
            
            vars_in_line = set()
            for var_name in tracked_vars:
                if var_name in line_text and var_name not in vars_in_line:
                    vars_in_line.add(var_name)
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
            
            call_match = re.search(r'(\w+)\s*\(([^)]*)\)', line_text)
            if call_match:
                callee_name = call_match.group(1)
                args_str = call_match.group(2)
                
                callee_ea = ida_name.get_name_ea(idaapi.BADADDR, callee_name)
                if callee_ea != idaapi.BADADDR and not is_import_or_thunk(callee_ea):
                    self._analyze_call(callee_ea, args_str, tracked_vars, 
                                     context, alias_map, func_name)
    
    def analyze_backward(self, func_ea, context=None):
        
        if context is None:
            context = FunctionContext(func_ea)
        
        if abs(context.depth) > self.max_caller_depth:
            return
        
        func = ida_funcs.get_func(func_ea)
        if not func:
            return
        
        try:
            cfunc = ida_hexrays.decompile(func)
        except:
            return
        
        if not cfunc:
            return
        
        func_name = ida_funcs.get_func_name(func_ea)
        
        tracked_vars = set()
        if context.var_mappings:
            tracked_vars.update(context.var_mappings.keys())
        else:
            lvars = cfunc.get_lvars()
            if lvars:
                for lvar in lvars:
                    if lvar.name:
                        tracked_vars.add(lvar.name)
        
        pseudocode = cfunc.get_pseudocode()
        for line_idx in range(len(pseudocode)):
            line_text = ida_lines.tag_remove(pseudocode[line_idx].line)
            
            vars_in_line = set()
            for var_name in tracked_vars:
                if var_name in line_text and var_name not in vars_in_line:
                    vars_in_line.add(var_name)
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
        
        for caller_ea in idautils.CodeRefsTo(func_ea, 1):
            caller_func = ida_funcs.get_func(caller_ea)
            if not caller_func:
                continue
            
            try:
                caller_cfunc = ida_hexrays.decompile(caller_func)
            except:
                continue
            
            if not caller_cfunc:
                continue
            
            caller_pseudocode = caller_cfunc.get_pseudocode()
            for line_idx in range(len(caller_pseudocode)):
                line_text = ida_lines.tag_remove(caller_pseudocode[line_idx].line)
                if func_name in line_text:
                    call_match = re.search(rf'{re.escape(func_name)}\s*\(([^)]*)\)', line_text)
                    if call_match:
                        args = [arg.strip() for arg in call_match.group(1).split(',')]
                        
                        new_context = FunctionContext(caller_func.start_ea, func_ea)
                        new_context.depth = context.depth - 1
                        
                        callee_lvars = cfunc.get_lvars()
                        for idx, arg in enumerate(args):
                            if idx < len(callee_lvars):
                                param_name = callee_lvars[idx].name
                                if param_name in tracked_vars:
                                    new_context.var_mappings[arg] = context.var_mappings.get(param_name, param_name)
                        
                        if new_context.var_mappings:
                            self.analyze_backward(caller_func.start_ea, new_context)
    
    def _analyze_call(self, callee_ea, args_str, tracked_vars, 
                     context, alias_map, caller_func_name):
        
        args = [arg.strip() for arg in args_str.split(',') if arg.strip()]
        
        callee_func = ida_funcs.get_func(callee_ea)
        if not callee_func:
            return
        
        try:
            callee_cfunc = ida_hexrays.decompile(callee_func)
        except:
            return
        
        if not callee_cfunc:
            return
        
        new_context = FunctionContext(callee_ea, context.func_ea)
        new_context.depth = context.depth + 1
        
        callee_lvars = callee_cfunc.get_lvars()
        for idx, arg in enumerate(args):
            for var_name in tracked_vars:
                if var_name in arg:
                    if idx < len(callee_lvars):
                        callee_param = callee_lvars[idx].name
                        final_alias = self._resolve_alias(var_name, alias_map, context.var_mappings)
                        new_context.var_mappings[callee_param] = final_alias
        
        if new_context.var_mappings:
            self.analyze_forward(callee_ea, new_context)
    
    def _track_aliases(self, line_text, tracked_vars, alias_map):
        assign_match = re.match(r'\s*(\w+)\s*=\s*(\w+)\s*;', line_text)
        if assign_match:
            lhs = assign_match.group(1)
            rhs = assign_match.group(2)
            if rhs in tracked_vars:
                alias_map[lhs] = rhs
    
    def _resolve_alias(self, var_name, alias_map, context_mappings):
        seen = {var_name}
        current = var_name
        
        while current in alias_map and alias_map[current] not in seen:
            current = alias_map[current]
            seen.add(current)
        
        if current in context_mappings:
            return context_mappings[current]
        
        return current
    
    def _find_lvar(self, cfunc, var_name):
        lvars = cfunc.get_lvars()
        if lvars:
            for lvar in lvars:
                if lvar.name == var_name:
                    return lvar
        return None
    
    def _get_var_type(self, cfunc, var_name):
        lvar = self._find_lvar(cfunc, var_name)
        return str(lvar.type()) if lvar else "unknown"
    
    def get_dataflow(self, func_ea, var_names=None): 
        self.usage_lines.clear()
        self.analyzed_funcs.clear()
        
        initial_context = FunctionContext(func_ea)
        
        if var_names is None:
            func = ida_funcs.get_func(func_ea)
            if not func:
                return "Failed to get function"
            
            try:
                cfunc = ida_hexrays.decompile(func)
            except:
                return "Failed to decompile function"
            
            if not cfunc:
                return "Failed to decompile function"
            
            lvars = cfunc.get_lvars()
            var_names = [lvar.name for lvar in lvars if lvar.name] if lvars else []
        elif isinstance(var_names, str):
            var_names = [var_names]
        
        initial_context.var_mappings = {v: v for v in var_names}
        
        self.analyze_forward(func_ea, initial_context)
        
        self.analyzed_funcs.clear()
        self.analyze_backward(func_ea, initial_context)
        
        return self._format_results(func_ea, var_names)
    
    def _format_results(self, func_ea, var_names):
        
        func_name = ida_funcs.get_func_name(func_ea)
        result = []
        
        result.append("=" * 80)
        result.append(f"Data Flow Analysis for: {func_name} @ {hex(func_ea)}")
        result.append(f"Tracked variables: {', '.join(var_names)}")
        result.append("=" * 80)
        
        unique_usages = {}
        for usage in self.usage_lines:
            key = (usage.func_name, usage.line_addr, usage.pcode_line, usage.context_depth)
            if key not in unique_usages:
                unique_usages[key] = usage
            else:
                existing = unique_usages[key]
                if usage.alias_name and not existing.alias_name:
                    existing.alias_name = usage.alias_name
        
        all_usages = list(unique_usages.values())
        callee_usages = [u for u in all_usages if u.context_depth >= 0]
        caller_usages = [u for u in all_usages if u.context_depth < 0]
        
        result.append("\n---- Callee Trace (Forward) ----")
        for usage in sorted(callee_usages, key=lambda x: (x.context_depth, x.func_name, x.line_addr)):
            result.append(str(usage))
        
        result.append("\n---- Caller Trace (Backward) ----")
        for usage in sorted(caller_usages, key=lambda x: (x.context_depth, x.func_name, x.line_addr)):
            result.append(str(usage))
        
        result.append("\n" + "=" * 80)
        return "\n".join(result)
    
    def get_dataflow_summary(self, func_ea, var_names=None):
        self.usage_lines.clear()
        self.analyzed_funcs.clear()
        
        initial_context = FunctionContext(func_ea)
        
        if var_names is None:
            func = ida_funcs.get_func(func_ea)
            if not func:
                return []
            
            try:
                cfunc = ida_hexrays.decompile(func)
            except:
                return []
            
            if not cfunc:
                return []
            
            lvars = cfunc.get_lvars()
            var_names = [lvar.name for lvar in lvars if lvar.name] if lvars else []
        elif isinstance(var_names, str):
            var_names = [var_names]
        
        initial_context.var_mappings = {v: v for v in var_names}
        
        self.analyze_forward(func_ea, initial_context)
        
        self.analyzed_funcs.clear()
        self.analyze_backward(func_ea, initial_context)
        
        return self._extract_summary()
    
    def _extract_summary(self):
        summary_dict = {}
        
        for usage in self.usage_lines:
            key = (usage.func_name, usage.context_depth)
            if key not in summary_dict:
                direction = 'callee' if usage.context_depth >= 0 else 'caller'
                summary_dict[key] = {
                    'func_name': usage.func_name,
                    'depth': usage.context_depth,
                    'direction': direction
                }
        
        summary_list = list(summary_dict.values())
        summary_list.sort(key=lambda x: (x['depth'], x['func_name']))
        
        return summary_list
    
    def collect_variable_code_snippets(self, func_ea, var_names=None):
        self.usage_lines.clear()
        self.analyzed_funcs.clear()
        self.variable_snippets = {}
        
        initial_context = FunctionContext(func_ea)
        
        if var_names is None:
            func = ida_funcs.get_func(func_ea)
            if not func:
                return {}
            
            try:
                cfunc = ida_hexrays.decompile(func)
            except:
                return {}
            
            if not cfunc:
                return {}
            
            lvars = cfunc.get_lvars()
            var_names = [lvar.name for lvar in lvars if lvar.name] if lvars else []
        elif isinstance(var_names, str):
            var_names = [var_names]
        
        for var_name in var_names:
            self.variable_snippets[var_name] = []
        
        initial_context.var_mappings = {v: v for v in var_names}
        
        self._collect_forward(func_ea, initial_context, var_names)
        
        self.analyzed_funcs.clear()
        self._collect_backward(func_ea, initial_context, var_names)
        
        filtered_snippets = {}
        for var_name in self.variable_snippets:
            snippets = self.variable_snippets[var_name]
            
            has_non_zero_depth = any(snippet.depth != 0 for snippet in snippets)
            
            if has_non_zero_depth:
                unique_snippets = {}
                for snippet in snippets:
                    key = (snippet.code, snippet.func_name, snippet.line_addr)
                    if key not in unique_snippets:
                        unique_snippets[key] = snippet
                
                filtered_snippets[var_name] = sorted(
                    unique_snippets.values(),
                    key=lambda x: (x.depth, x.func_name, x.line_addr)
                )
        
        self.variable_snippets = filtered_snippets
        return self.variable_snippets
    
    def _is_variable_referenced(self, var_name, line_text):
        pattern = r'\b' + re.escape(var_name) + r'\b'
        return re.search(pattern, line_text) is not None
    
    def _is_control_flow_statement(self, line_text):
        """
        检查是否是控制流语句
        """
        stripped = line_text.strip()
        return (
            stripped.startswith('if ') or 
            stripped.startswith('if(') or
            stripped.startswith('else if ') or
            stripped.startswith('else if(') or
            stripped.startswith('while ') or
            stripped.startswith('while(') or
            stripped.startswith('for ') or
            stripped.startswith('for(') or
            stripped.startswith('switch ') or
            stripped.startswith('switch(')
        )
    
    def _collect_code_block(self, pseudocode, start_idx, var_name, func_name, func_ea, context_depth, original_var_names, alias_map, context_mappings):
        """
        从start_idx开始收集完整的代码块
        
        Returns:
            tuple: (end_idx, collected_lines) - 结束索引和收集的代码行列表
        """
        collected_lines = []
        line_text = ida_lines.tag_remove(pseudocode[start_idx].line)
        
        if not self._is_control_flow_statement(line_text):
            return (start_idx, [line_text])
        
        collected_lines.append(line_text)
        
        brace_count = 0
        found_opening_brace = False
        current_idx = start_idx
        
        if '{' in line_text:
            brace_count = line_text.count('{') - line_text.count('}')
            found_opening_brace = True
            if brace_count == 0:
                return (start_idx, collected_lines)
        
        if not found_opening_brace:
            current_idx += 1
            if current_idx < len(pseudocode):
                next_line = ida_lines.tag_remove(pseudocode[current_idx].line)
                collected_lines.append(next_line)
                if '{' in next_line:
                    brace_count = next_line.count('{') - next_line.count('}')
                    found_opening_brace = True
                    if brace_count == 0:
                        return (current_idx, collected_lines)
        
        if found_opening_brace and brace_count > 0:
            current_idx += 1
            max_lines = 50 
            lines_collected = 0
            
            while current_idx < len(pseudocode) and brace_count > 0 and lines_collected < max_lines:
                block_line = ida_lines.tag_remove(pseudocode[current_idx].line)
                
                open_count = block_line.count('{')
                close_count = block_line.count('}')
                brace_count += open_count - close_count
                
                collected_lines.append(block_line)
                lines_collected += 1
                
                if brace_count == 0:
                    break
                
                current_idx += 1
            
            if brace_count > 0 and lines_collected >= max_lines:
                collected_lines.append("    // ... (more lines omitted)")
        
        return (current_idx, collected_lines)
    
    def _collect_forward(self, func_ea, context, original_var_names):
        if context.depth > self.max_callee_depth:
            return
        
        if func_ea in self.analyzed_funcs and context.depth != 0:
            return
        
        func = ida_funcs.get_func(func_ea)
        if not func:
            return
        
        try:
            cfunc = ida_hexrays.decompile(func)
        except:
            return
        
        if not cfunc:
            return
        
        self.analyzed_funcs.add(func_ea)
        func_name = ida_funcs.get_func_name(func_ea)
        
        tracked_vars = set()
        if context.var_mappings:
            tracked_vars.update(context.var_mappings.keys())
        else:
            lvars = cfunc.get_lvars()
            if lvars:
                for lvar in lvars:
                    if lvar.name:
                        tracked_vars.add(lvar.name)
        
        alias_map = {}
        pseudocode = cfunc.get_pseudocode()
        
        line_idx = 0
        processed_lines = set()  
        
        while line_idx < len(pseudocode):
            line_text = ida_lines.tag_remove(pseudocode[line_idx].line)
            
            self._track_aliases(line_text, tracked_vars, alias_map)
            
            for var_name in tracked_vars:
                if self._is_variable_referenced(var_name, line_text) and line_idx not in processed_lines:
                    original_var = self._resolve_to_original(
                        var_name, alias_map, context.var_mappings, original_var_names
                    )
                    
                    if original_var:
                        if self._is_control_flow_statement(line_text):
                            end_idx, code_lines = self._collect_code_block(
                                pseudocode, line_idx, var_name, func_name, 
                                func_ea, context.depth, original_var_names,
                                alias_map, context.var_mappings
                            )
                            
                            combined_code = '\n'.join(code_lines)
                            
                            snippet = CodeSnippet(
                                code=combined_code,
                                func_name=func_name,
                                row_num=line_idx + 1,
                                line_addr=func_ea + line_idx,
                                depth=context.depth
                            )
                            self.variable_snippets[original_var].append(snippet)
                            
                            for i in range(line_idx, end_idx + 1):
                                processed_lines.add(i)
                        else:
                            snippet = CodeSnippet(
                                code=line_text,
                                func_name=func_name,
                                row_num=line_idx + 1,
                                line_addr=func_ea + line_idx,
                                depth=context.depth
                            )
                            self.variable_snippets[original_var].append(snippet)
                            processed_lines.add(line_idx)
            
            call_match = re.search(r'(\w+)\s*\(([^)]*)\)', line_text)
            if call_match:
                callee_name = call_match.group(1)
                args_str = call_match.group(2)
                
                callee_ea = ida_name.get_name_ea(idaapi.BADADDR, callee_name)
                if callee_ea != idaapi.BADADDR and not is_import_or_thunk(callee_ea):
                    self._analyze_call_for_snippets(
                        callee_ea, args_str, tracked_vars, context, 
                        alias_map, original_var_names
                    )
            
            line_idx += 1
    
    def _collect_backward(self, func_ea, context, original_var_names):
        if abs(context.depth) > self.max_caller_depth:
            return
        
        func = ida_funcs.get_func(func_ea)
        if not func:
            return
        
        try:
            cfunc = ida_hexrays.decompile(func)
        except:
            return
        
        if not cfunc:
            return
        
        func_name = ida_funcs.get_func_name(func_ea)
        
        tracked_vars = set()
        if context.var_mappings:
            tracked_vars.update(context.var_mappings.keys())
        else:
            lvars = cfunc.get_lvars()
            if lvars:
                for lvar in lvars:
                    if lvar.name:
                        tracked_vars.add(lvar.name)
        
        pseudocode = cfunc.get_pseudocode()
        line_idx = 0
        processed_lines = set()
        
        while line_idx < len(pseudocode):
            line_text = ida_lines.tag_remove(pseudocode[line_idx].line)
            
            for var_name in tracked_vars:
                if self._is_variable_referenced(var_name, line_text) and line_idx not in processed_lines:
                    original_var = self._resolve_to_original(
                        var_name, {}, context.var_mappings, original_var_names
                    )
                    
                    if original_var:
                        if self._is_control_flow_statement(line_text):
                            end_idx, code_lines = self._collect_code_block(
                                pseudocode, line_idx, var_name, func_name,
                                func_ea, context.depth, original_var_names,
                                {}, context.var_mappings
                            )
                            
                            combined_code = '\n'.join(code_lines)
                            
                            snippet = CodeSnippet(
                                code=combined_code,
                                func_name=func_name,
                                row_num=line_idx + 1,
                                line_addr=func_ea + line_idx,
                                depth=context.depth
                            )
                            self.variable_snippets[original_var].append(snippet)
                            
                            for i in range(line_idx, end_idx + 1):
                                processed_lines.add(i)
                        else:
                            snippet = CodeSnippet(
                                code=line_text,
                                func_name=func_name,
                                row_num=line_idx + 1,
                                line_addr=func_ea + line_idx,
                                depth=context.depth
                            )
                            self.variable_snippets[original_var].append(snippet)
                            processed_lines.add(line_idx)
            
            line_idx += 1
        
        for caller_ea in idautils.CodeRefsTo(func_ea, 1):
            caller_func = ida_funcs.get_func(caller_ea)
            if not caller_func:
                continue
            
            try:
                caller_cfunc = ida_hexrays.decompile(caller_func)
            except:
                continue
            
            if not caller_cfunc:
                continue
            
            caller_pseudocode = caller_cfunc.get_pseudocode()
            for line_idx in range(len(caller_pseudocode)):
                line_text = ida_lines.tag_remove(caller_pseudocode[line_idx].line)
                if func_name in line_text:
                    call_match = re.search(rf'{re.escape(func_name)}\s*\(([^)]*)\)', line_text)
                    if call_match:
                        args = [arg.strip() for arg in call_match.group(1).split(',')]
                        
                        new_context = FunctionContext(caller_func.start_ea, func_ea)
                        new_context.depth = context.depth - 1
                        
                        callee_lvars = cfunc.get_lvars()
                        for idx, arg in enumerate(args):
                            if idx < len(callee_lvars):
                                param_name = callee_lvars[idx].name
                                if param_name in tracked_vars:
                                    new_context.var_mappings[arg] = context.var_mappings.get(
                                        param_name, param_name
                                    )
                        
                        if new_context.var_mappings:
                            self._collect_backward(caller_func.start_ea, new_context, original_var_names)
    
    def _analyze_call_for_snippets(self, callee_ea, args_str, tracked_vars, 
                                   context, alias_map, original_var_names):
        args = [arg.strip() for arg in args_str.split(',') if arg.strip()]
        
        callee_func = ida_funcs.get_func(callee_ea)
        if not callee_func:
            return
        
        try:
            callee_cfunc = ida_hexrays.decompile(callee_func)
        except:
            return
        
        if not callee_cfunc:
            return
        
        new_context = FunctionContext(callee_ea, context.func_ea)
        new_context.depth = context.depth + 1
        
        callee_lvars = callee_cfunc.get_lvars()
        for idx, arg in enumerate(args):
            for var_name in tracked_vars:
                if var_name in arg:
                    if idx < len(callee_lvars):
                        callee_param = callee_lvars[idx].name
                        final_alias = self._resolve_alias(var_name, alias_map, context.var_mappings)
                        new_context.var_mappings[callee_param] = final_alias
        
        if new_context.var_mappings:
            self._collect_forward(callee_ea, new_context, original_var_names)
    
    def _resolve_to_original(self, var_name, alias_map, context_mappings, original_var_names):
        """解析变量名到原始变量"""
        current = self._resolve_alias(var_name, alias_map, context_mappings)
        
        # 检查是否是我们要追踪的原始变量之一
        if current in original_var_names:
            return current
        
        # 通过上下文映射查找
        for orig_var in original_var_names:
            if current == context_mappings.get(orig_var, None):
                return orig_var
        
        return None
    
    def format_variable_snippets(self, snippets_dict):
        """格式化变量代码片段为可读字符串"""
        result = []
        result.append("=" * 80)
        result.append("Variable Code Snippets Collection")
        result.append("=" * 80)
        
        for var_name, snippets in sorted(snippets_dict.items()):
            result.append(f"\n[Variable: {var_name}]")
            result.append(f"Total snippets: {len(snippets)}")
            result.append("-" * 60)
            
            for idx, snippet in enumerate(snippets, 1):
                depth_indicator = "  " * abs(snippet.depth)
                direction = "→" if snippet.depth >= 0 else "←"
                result.append(
                    f"{depth_indicator}{direction} [{idx}] {snippet.func_name}-row{snippet.row_num}: {snippet.code}"
                )
        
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
        
        target_func_name = "main" 
        func_ea = ida_name.get_name_ea(idaapi.BADADDR, target_func_name)
        
        if func_ea == idaapi.BADADDR:
            print(f"[!] Function '{target_func_name}' not found")
            return
        
        print(f"[*] Target function: {target_func_name} @ {hex(func_ea)}")
        
        # === 配置要追踪的变量 ===
        # 选项1: 追踪特定变量
        # var_names = ["argc", "argv"]  # 示例：追踪main函数的参数
        
        # 选项2: 追踪所有局部变量
        var_names = None
        
        analyzer = DataFlowAnalyzer(
            max_callee_depth=3,
            max_caller_depth=3
        )
        
        # === 新功能：收集变量代码片段 ===
        print("\n" + "="*80)
        print("Collecting Variable Code Snippets...")
        print("="*80)
        
        snippets_dict = analyzer.collect_variable_code_snippets(func_ea, var_names)
        
        # 打印结果
        formatted_output = analyzer.format_variable_snippets(snippets_dict)
        print(formatted_output)
        
        # 保存到文件
        snippets_file = "/home/zzw/Desktop/binSleuth/variable_snippets.txt"
        with open(snippets_file, 'w', encoding='utf-8') as f:
            f.write(formatted_output)
        print(f"\n[*] Variable snippets saved to: {snippets_file}")
        
        # 保存为JSON格式（便于程序处理）
        import json
        json_file = "/home/zzw/Desktop/binSleuth/variable_snippets.json"
        json_data = {
            var_name: [snippet.to_dict() for snippet in snippets]
            for var_name, snippets in snippets_dict.items()
        }
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(json_data, f, indent=2, ensure_ascii=False)
        print(f"[*] Variable snippets (JSON) saved to: {json_file}")
        
        # === 原有功能保持不变 ===
        print("\n" + "="*80)
        print("Getting Data Flow Summary...")
        print("="*80)
        
        summary = analyzer.get_dataflow_summary(func_ea, var_names)
        
        print(f"\n[*] Total functions involved: {len(summary)}")
        
        print("\n=== Callee Functions (Forward Trace) ===")
        callee_funcs = [item for item in summary if item['direction'] == 'callee']
        for item in callee_funcs:
            indent = '  ' * item['depth']
            print(f"{indent}[Depth {item['depth']}] {item['func_name']}")
        
        print("\n=== Caller Functions (Backward Trace) ===")
        caller_funcs = [item for item in summary if item['direction'] == 'caller']
        for item in caller_funcs:
            indent = '  ' * abs(item['depth'])
            print(f"{indent}[Depth {item['depth']}] {item['func_name']}")
        
        summary_file = "/home/zzw/Desktop/binSleuth/dataflow_summary.txt"
        with open(summary_file, 'w', encoding='utf-8') as f:
            f.write(f"Data Flow Summary for: {target_func_name}\n")
            f.write("="*80 + "\n\n")
            f.write(f"Total functions: {len(summary)}\n\n")
            
            f.write("Callee Functions:\n")
            for item in callee_funcs:
                indent = '  ' * item['depth']
                f.write(f"{indent}[Depth {item['depth']}] {item['func_name']}\n")
            
            f.write("\nCaller Functions:\n")
            for item in caller_funcs:
                indent = '  ' * abs(item['depth'])
                f.write(f"{indent}[Depth {item['depth']}] {item['func_name']}\n")
        
        print(f"\n[*] Summary saved to: {summary_file}")
        
        print("\n" + "="*80)
        print("Getting Full Data Flow Analysis...")
        print("="*80)
        
        result = analyzer.get_dataflow(func_ea, var_names)
        
        print(result)
        
        output_file = "/home/zzw/Desktop/binSleuth/dataflow_result.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"\n[*] Full results saved to: {output_file}")
        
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
    main()
