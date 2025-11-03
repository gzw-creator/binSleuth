import idc
import idaapi
import idautils
import ida_funcs
import ida_xref
from collections import defaultdict
from ida_hexrays import decompile, DecompilationFailure
import ida_segment

def get_callee_name(inst_head_ea):
    """
    Gets the name of the callee function(s) from a call instruction.
    Returns a list of (address, name) tuples for identified callees.
    """
    callees = []
    
    # Iterate over xrefs from the instruction
    for xref in idautils.XrefsFrom(inst_head_ea, ida_xref.XREF_ALL):
        # Check for call/jump cross-references
        # These are common call/jump types in IDA
        if xref.type in (ida_xref.fl_CN, ida_xref.fl_CF, ida_xref.fl_JN, ida_xref.fl_JF):
            callee_ea = xref.to

            # Resolve thunk targets
            if is_thunk(callee_ea):
                thunk_target_ea = ida_funcs.calc_thunk_func_target(callee_ea)[0]
                if thunk_target_ea != idaapi.BADADDR:
                    callee_ea = thunk_target_ea
            
            callee_name = idc.get_func_name(callee_ea)
            if callee_name:
                callees.append((callee_ea, callee_name))
            else:
                # If no function name, try to find xrefs to this address
                # This could be for data references or non-function calls
                # The original bytecode has a fallback to `XrefsTo` if `get_func_name` fails.
                for back_xref in idautils.XrefsTo(callee_ea, ida_xref.XREF_ALL):
                    back_callee_name = idc.get_func_name(back_xref.frm) # Get name of function calling into the callee
                    if back_callee_name:
                        callees.append((back_xref.frm, back_callee_name))
                        break # Take first good name
    return callees

def is_thunk(ea):
    """
    Checks if a given address 'ea' points to a thunk function.
    A thunk function often acts as a trampoline to another function.
    """
    func_flags = idc.get_func_flags(ea)
    if func_flags < 0: # Check if get_func_flags failed or returned an invalid flag
        return False
    return (func_flags & ida_funcs.FUNC_THUNK) != 0


def is_thunk_func(func):
    """
    Checks if a given function object 'func' is a thunk function.
    """
    if func.flags < 0: # Assuming func has a 'flags' attribute
        return False
    return (func.flags & ida_funcs.FUNC_THUNK) != 0

IMPORT_FUNCS = {} # This is likely initialized by collect_import_funcs

def collect_import_funcs():
    """
    Collects information about imported functions in the IDA database.
    Stores them in the global IMPORT_FUNCS dictionary.
    """
    global IMPORT_FUNCS
    
    # Initialize IMPORT_FUNCS as a dictionary before updating it
    # This might have been a global declaration initially, but assuming it's cleared or initialized here.
    IMPORT_FUNCS = {} 

    mod_qty = idaapi.get_import_module_qty()
    for i in range(mod_qty):
        mod_name = idaapi.get_import_module_name(i)
        if not mod_name:
            print(f"[!] Err: fail to get import module {i} name")
            continue

        # Using a defaultdict to store names per module might be more robust
        # based on the original structure implied by `update`.
        module_imports = defaultdict(lambda: None) # Default value could be anything, or perhaps a list if multiple imports per name

        def imp_cb(ea, name, _ord):
            """
            Callback function for enumerating imported names.
            Adds imported function EAs and names to the module_imports dict.
            """
            if name: # Only add if name is not None/empty
                module_imports[ea] = name
            return True # Continue enumeration

        idaapi.enum_import_names(i, imp_cb)
        IMPORT_FUNCS.update(module_imports)

    return True

class RecoveryPriorityScorer:
    """
    函数名恢复优先级评分系统
    """
    
    def __init__(self):
        # 权重配置（可调参数）
        self.WEIGHT_IDENTIFIABILITY = 1.0      # 可识别性权重
        self.WEIGHT_DEPENDENCY = 1.0           # 依赖惩罚权重
        self.WEIGHT_PROPAGATION = 0.8          # 传播价值权重
        self.WEIGHT_STRATEGIC = 0.6            # 战略重要性权重
        self.WEIGHT_COMPLEXITY = 0.5           # 复杂度惩罚权重
        
    def measure_informative_score_strings(func, pcode_line_cnt):
        """
        Measures the informative score based on string references within a function.
        Score increases with unique string references, normalized by pcode line count.
        """
        score = 0
        strings_found = 0
        
        # Iterate over all instructions in the function
        for head_ea in idautils.Heads(func.start_ea, func.end_ea):
            # Find string references from each instruction
            for xref in idautils.XrefsFrom(head_ea, ida_xref.XREF_DATA):
                # Check if the target is a string literal
                flags = idc.get_full_flags(xref.to)
                if idc.is_strlit(flags):
                    str_content = idc.get_strlit_contents(xref.to)
                    if str_content is not None:
                        strings_found += 1
        
        # Calculate score based on strings found, normalized by code size
        # Assuming the constant '25' is a scaling factor or threshold
        # The bytecode implies min(strings_found / pcode_line_cnt * 25, 1)
        if pcode_line_cnt > 0:
            score = min(strings_found / pcode_line_cnt * 25, 1) # Simplified interpretation
        else:
            score = 0
        return score

    def measure_informative_score_callees(func):
        """
        Measures the informative score based on calls to named functions within a function.
        Score increases with unique named callees, normalized by function count.
        """
        score = 0
        callees_found = [] # List to store (callee_ea, callee_name) tuples
        
        # Iterate over all instructions in the function
        for head_ea in idautils.Heads(func.start_ea, func.end_ea):
            
            flags = idc.get_full_flags(head_ea)
            if idc.is_code(flags):
                callee_list = get_callee_name(head_ea)
                callees_found.extend(callee_list)

        # Filter for unique and named callees
        unique_named_callees_count = 0
        processed_callees = set()
        for callee_ea, callee_name in callees_found:
            # Ensure it's a function and has a meaningful name
            func = ida_funcs.get_func(callee_ea)
            if func and idaapi.has_name(idc.get_full_flags(func.start_ea)): # Check if func has a non-auto-generated name
                if callee_ea not in processed_callees: # Count unique callees
                    unique_named_callees_count += 1
                    processed_callees.add(callee_ea)
                    
        if unique_named_callees_count > 0:
            score = min(unique_named_callees_count / 2, 1) # Simplified based on numerical constants like 2
        else:
            score = 0
            
        return score

    def calculate_recovery_priority_score(self, func_ea):
        """
        计算函数恢复的综合优先级得分
        
        Args:
            func_ea: 函数地址
            
        Returns:
            float: 综合得分（越高越优先）
        """
        func = ida_funcs.get_func(func_ea)
        if not func:
            return -999
        
        score = 0.0
        
        # 1. 可识别性得分 (0-10分) - 借用现有函数
        identifiability = self._measure_identifiability(func_ea, func)
        score += identifiability * self.WEIGHT_IDENTIFIABILITY
        
        # 2. 依赖复杂度惩罚 (-5 到 0分)
        dependency_penalty = self._measure_dependency_penalty(func_ea, func)
        score += dependency_penalty * self.WEIGHT_DEPENDENCY
        
        # 3. 传播价值奖励 (0-8分)
        propagation_value = self._measure_propagation_value(func_ea, func)
        score += propagation_value * self.WEIGHT_PROPAGATION
        
        # 4. 战略重要性奖励 (0-5分)
        strategic_importance = self._measure_strategic_importance(func_ea, func)
        score += strategic_importance * self.WEIGHT_STRATEGIC
        
        # 5. 复杂度惩罚 (-3 到 0分)
        complexity_penalty = self._measure_complexity_penalty(func_ea, func)
        score += complexity_penalty * self.WEIGHT_COMPLEXITY
        
        return score
    
    # ========== 维度 1: 可识别性得分 (借用现有函数) ==========
    def _measure_identifiability(self, func_ea, func):
        """
        评估函数的可识别性（特征明显程度）
        复用 measure_informative_score_strings 和 measure_informative_score_callees
        """
        try:
            cfunc = decompile(func_ea)
            if cfunc is None:
                raise DecompilationFailure
            
            pcode_line_cnt = len(cfunc.get_pseudocode())
            
            # === 子维度 1: 字符串特征 (0-5分) ===
            # 直接复用 measure_informative_score_strings
            string_score = self.measure_informative_score_strings(func, pcode_line_cnt)
            string_score *= 5  # 归一化到 0-5 分
            
            # === 子维度 2: 调用模式特征 (0-5分) ===
            # 直接复用 measure_informative_score_callees
            callee_score = self.measure_informative_score_callees(func)
            callee_score *= 5  # 归一化到 0-5 分
            
            return min(string_score + callee_score, 10.0)
            
        except DecompilationFailure:
            return -999
        except Exception:
            return -50
    
    # ========== 维度 2: 依赖复杂度惩罚 ==========
    def _measure_dependency_penalty(self, func_ea, func):
        """
        评估函数对未知函数的依赖程度
        依赖未命名函数越多，惩罚越大
        """
        unnamed_callee_count = 0
        total_callee_count = 0
        
        for head_ea in idautils.Heads(func.start_ea, func.end_ea):
            callee_list = get_callee_name(head_ea)
            for callee_ea, callee_name in callee_list:
                total_callee_count += 1
                
                # 检查是否是未命名函数（排除库函数）
                if not self.is_import_name(callee_ea):
                    flags = idc.get_full_flags(callee_ea)
                    if not idaapi.has_name(flags):
                        unnamed_callee_count += 1
        
        if total_callee_count == 0:
            return 0.0  # 叶子节点函数无惩罚
        
        # 依赖率越高，惩罚越大
        dependency_ratio = unnamed_callee_count / total_callee_count
        penalty = -dependency_ratio * 5.0
        
        return penalty
    
    def is_import_name(ea):
        """
        Checks if an address 'ea' is an imported name (function or data).
        Handles thunk functions by resolving their target.
        """
        target_ea = ea
        if is_thunk(ea):
            # Resolve thunk target if it's a thunk
            target_ea = ida_funcs.calc_thunk_func_target(ea)[0]
            if target_ea == idaapi.BADADDR:
                target_ea = ea # Fallback to original if target not found

        return target_ea in IMPORT_FUNCS

    # ========== 维度 3: 传播价值奖励 ==========
    def _measure_propagation_value(self, func_ea, func):
        """
        评估函数被恢复后的信息传播价值
        被调用次数越多、调用者越"重要"，价值越高
        """
        score = 0.0
        
        # === 子维度 1: 被调用次数 (0-4分) ===
        unique_callers = set()
        for xref_ea in idautils.CodeRefsTo(func_ea, 1):
            caller_func = ida_funcs.get_func(xref_ea)
            if caller_func and caller_func.start_ea != idaapi.BADADDR:
                unique_callers.add(caller_func.start_ea)
        
        # 被调用越多，传播价值越大
        score += min(len(unique_callers) * 0.5, 4.0)
        
        # === 子维度 2: 调用者质量 (0-4分) ===
        named_caller_count = 0
        for caller_ea in unique_callers:
            if idaapi.has_name(idc.get_full_flags(caller_ea)):
                named_caller_count += 1
        
        # 被已命名函数调用，说明它在已知上下文中很重要
        if len(unique_callers) > 0:
            named_ratio = named_caller_count / len(unique_callers)
            score += named_ratio * 4.0
        
        return min(score, 8.0)
    
    # ========== 维度 4: 战略重要性奖励 ==========
    def _measure_strategic_importance(self, func_ea, func):
        """
        评估函数在程序架构中的战略地位
        """
        score = 0.0
        
        # === 子维度 1: 入口点检测 (0-3分) ===
        # 检查是否是程序入口点
        if func_ea == idaapi.get_inf_structure().start_ip:
            score += 3.0  # 主入口点最优先
        
        # 检查是否在 .init/.fini 段（初始化/清理函数）
        seg_name = idc.get_segm_name(func_ea)
        if seg_name:
            seg_name_lower = seg_name.lower()
            if 'init' in seg_name_lower:
                score += 2.0
            elif 'fini' in seg_name_lower:
                score += 1.5
        
        # === 子维度 2: 调用图中心性 (0-2分) ===
        # 统计调用和被调用的总次数（高中心性 = 枢纽函数）
        callee_count = sum(1 for _ in idautils.CodeRefsFrom(func_ea, True))
        caller_count = sum(1 for _ in idautils.CodeRefsTo(func_ea, True))
        
        centrality = callee_count + caller_count
        score += min(centrality / 20.0, 2.0)
        
        return min(score, 5.0)
    
    # ========== 维度 5: 复杂度惩罚 ==========
    def _measure_complexity_penalty(self, func_ea, func):
        """
        评估函数恢复的难度
        越复杂的函数，难度越大
        """
        try:
            cfunc = decompile(func_ea)
            if cfunc is None:
                raise DecompilationFailure
            
            penalty = 0.0
            
            pcode_line_cnt = len(cfunc.get_pseudocode())
            var_count = len(cfunc.lvars)
            
            # 代码行数惩罚
            if pcode_line_cnt > 50:
                penalty -= min((pcode_line_cnt - 50) / 100.0, 2.0)
            
            # 变量数量惩罚
            if var_count > 10:
                penalty -= min((var_count - 10) / 20.0, 1.0)
            
            return max(penalty, -3.0)
            
        except DecompilationFailure:
            return -999
        except Exception:
            return -1.0


# ========== 主函数：生成恢复顺序 ==========
def generate_recovery_order(binary_funcs):
    """
    为二进制文件中的所有函数生成恢复顺序
    
    Args:
        binary_funcs: 所有待恢复函数的EA列表
    
    Returns:
        List[Tuple]: [(func_ea, score, details), ...] 按优先级排序
    """
    scorer = RecoveryPriorityScorer()
    recovery_plan = []
    
    for func_ea in binary_funcs:
        # 跳过已有名字的函数
        func_name = idc.get_func_name(func_ea)
        if not func_name.startswith('sub_'):
            continue
        
        # 计算综合得分
        score = scorer.calculate_recovery_priority_score(func_ea)
        
        # 收集详细信息用于调试
        func = ida_funcs.get_func(func_ea)
        if not func:
            continue
        
        try:
            cfunc = decompile(func_ea)
            pcode_lines = len(cfunc.get_pseudocode()) if cfunc else 0
        except:
            pcode_lines = 0
        
        details = {
            'ea': hex(func_ea),
            'name': func_name,
            'pcode_lines': pcode_lines,
            'total_score': score,
            'identifiability': scorer._measure_identifiability(func_ea, func),
            'dependency_penalty': scorer._measure_dependency_penalty(func_ea, func),
            'propagation_value': scorer._measure_propagation_value(func_ea, func),
            'strategic_importance': scorer._measure_strategic_importance(func_ea, func),
            'complexity_penalty': scorer._measure_complexity_penalty(func_ea, func),
        }
        
        recovery_plan.append((func_ea, score, details))
    
    # 按得分降序排序
    recovery_plan.sort(key=lambda x: x[1], reverse=True)
    
    return recovery_plan


# ========== 迭代式恢复策略 ==========
def iterative_recovery(binary_funcs, score_threshold=15.0, max_iterations=10):
    """
    迭代式恢复策略：优先恢复高分函数，每轮重新评分
    
    Args:
        binary_funcs: 所有待恢复函数的EA列表
        score_threshold: 恢复阈值（初始值）
        max_iterations: 最大迭代次数
    
    Returns:
        List[Tuple]: 恢复记录 [(func_ea, recovered_name, iteration), ...]
    """
    unrecovered_funcs = set(binary_funcs)
    recovered_log = []
    iteration = 1
    
    while unrecovered_funcs and iteration <= max_iterations:
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}: {len(unrecovered_funcs)} functions remaining")
        print(f"Current threshold: {score_threshold:.2f}")
        print(f"{'='*60}")
        
        # 重新计算所有未恢复函数的得分
        recovery_order = generate_recovery_order(list(unrecovered_funcs))
        
        # 筛选高分函数
        high_priority_funcs = [
            (ea, score, details) 
            for ea, score, details in recovery_order 
            if score >= score_threshold
        ]
        
        if not high_priority_funcs:
            # 降低阈值继续
            score_threshold *= 0.8
            print(f"No functions above threshold. Lowering to {score_threshold:.2f}")
            continue
        
        print(f"\n[+] Processing {len(high_priority_funcs)} high-priority functions...")
        
        # 恢复这批函数
        for func_ea, score, details in high_priority_funcs:
            print(f"\n[*] Processing {details['name']} (Score: {score:.2f})")
            print(f"    ├─ Identifiability: {details['identifiability']:.2f}")
            print(f"    ├─ Dependency: {details['dependency_penalty']:.2f}")
            print(f"    ├─ Propagation: {details['propagation_value']:.2f}")
            print(f"    ├─ Strategic: {details['strategic_importance']:.2f}")
            print(f"    └─ Complexity: {details['complexity_penalty']:.2f}")
            
            # TODO: 调用 LLM 进行函数名恢复
            # recovered_name = recover_function_name_with_llm(func_ea)
            recovered_name = f"recovered_func_{iteration}_{len(recovered_log)}"  # 占位符
            
            # 应用预测结果
            if recovered_name:
                if idc.set_name(func_ea, recovered_name):
                    unrecovered_funcs.remove(func_ea)
                    recovered_log.append((func_ea, recovered_name, iteration))
                    print(f"    [✓] Renamed to: {recovered_name}")
                else:
                    print(f"    [✗] Failed to rename")
        
        iteration += 1
    
    print(f"\n{'='*60}")
    print(f"Recovery Complete!")
    print(f"Total recovered: {len(recovered_log)} functions")
    print(f"{'='*60}")
    
    return recovered_log


def get_functions_in_text_like_seg():
    """
    Retrieves a list of all function EAs within text-like segments.
    """
    funcs = []
    seg_ea = ida_segment.get_first_seg()
    while seg_ea != idaapi.BADADDR:
        seg_name = ida_segment.get_segm_name(seg_ea)
        if "text" in seg_name: # Simple check for "text" in segment name
            # Functions in this segment
            for func_ea in idautils.Functions(idc.get_segm_start(seg_ea), idc.get_segm_end(seg_ea)):
                funcs.append(func_ea)
        seg_ea = ida_segment.get_next_seg(seg_ea)
    return funcs

# ========== 使用示例 ==========
if __name__ == "__main__":
   
    # 获取所有文本段函数
    all_funcs = get_functions_in_text_like_seg()
    
    # 生成恢复计划
    recovery_order = generate_recovery_order(all_funcs)
    
    # 打印前20个应该优先恢复的函数
    print("=" * 60)
    print("Top 20 Functions to Recover (Priority Order)")
    print("=" * 60)
    
    for rank, (func_ea, score, details) in enumerate(recovery_order[:20], 1):
        print(f"\n[{rank}] {details['name']} @ {details['ea']}")
        print(f"    Total Score: {score:.2f}")
        print(f"    ├─ Identifiability: {details['identifiability']:.2f}")
        print(f"    ├─ Dependency Penalty: {details['dependency_penalty']:.2f}")
        print(f"    ├─ Propagation Value: {details['propagation_value']:.2f}")
        print(f"    ├─ Strategic Importance: {details['strategic_importance']:.2f}")
        print(f"    └─ Complexity Penalty: {details['complexity_penalty']:.2f}")
        print(f"    └─ Lines: {details['pcode_lines']}")
    
    # 可选：执行迭代式恢复
    # recovered_functions = iterative_recovery(all_funcs, score_threshold=12.0)