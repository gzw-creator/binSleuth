import idapro
import idautils
import idc
import idaapi
import ida_segment
import ida_funcs
import ida_xref
from collections import defaultdict

# IDA 9.0+ 需要导入 ida_ida 模块
try:
    import ida_ida
except ImportError:
    ida_ida = None

from ida_hexrays import decompile, DecompilationFailure


IMPORT_FUNCS = {}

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

def get_functions_in_text_like_seg():
    """
    获取所有文本段中的函数
    """
    funcs = []
    for seg_idx in range(ida_segment.get_segm_qty()):
        seg = ida_segment.getnseg(seg_idx)
        if seg:
            seg_name = ida_segment.get_segm_name(seg)
            if "text" in seg_name.lower():
                for func_ea in idautils.Functions(seg.start_ea, seg.end_ea):
                    funcs.append(func_ea)
    return funcs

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
    

    def is_import_name(self, ea):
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
    
    # ========== 维度 3: 传播价值奖励 ==========
    def _measure_propagation_value(self, func_ea, func):
        """
        评估函数被恢复后的信息传播价值
        改进：使用对数函数增加区分度，区分不同类型的调用者
        """
        import math
        
        score = 0.0
        
        # 收集所有调用者信息
        unique_callers = set()
        named_callers = set()      # 已命名的调用者（非 sub_）
        library_callers = set()    # 库函数调用者
        unnamed_callers = set()    # 未命名的调用者（sub_）
        
        for xref_ea in idautils.CodeRefsTo(func_ea, 1):
            caller_func = ida_funcs.get_func(xref_ea)
            if caller_func and caller_func.start_ea != idaapi.BADADDR:
                caller_ea = caller_func.start_ea
                unique_callers.add(caller_ea)
                
                # 分类调用者
                caller_name = idc.get_func_name(caller_ea)
                if caller_name:
                    if not caller_name.startswith('sub_'):
                        named_callers.add(caller_ea)
                        # 进一步区分是否是库函数
                        if self.is_import_name(caller_ea):
                            library_callers.add(caller_ea)
                    else:
                        unnamed_callers.add(caller_ea)
        
        total_callers = len(unique_callers)
        if total_callers == 0:
            return 0.0
        
        # === 子维度 1: 被调用广度（对数评分，0-3分）===
        # 使用对数函数避免线性增长过快
        # log2(1+n) / log2(17) -> 被16个函数调用才接近满分
        breadth_score = (math.log2(1 + total_callers) / math.log2(17)) * 3.0
        score += breadth_score
        
        # === 子维度 2: 调用者质量（0-3分）===
        # 加权评分：库函数调用者 > 已命名调用者 > 未命名调用者
        quality_weight = (
            len(library_callers) * 2.0 +      # 库函数调用，权重最高
            len(named_callers) * 1.5 +        # 已命名函数调用
            len(unnamed_callers) * 0.3        # 未命名函数调用，权重很低
        )
        # 归一化：假设10个加权调用为参考满分
        quality_score = (math.log2(1 + quality_weight) / math.log2(11)) * 3.0
        score += quality_score
        
        # === 子维度 3: 调用者命名率（0-2分）===
        # 如果大部分调用者都已命名，说明这个函数在已知上下文中
        if total_callers > 0:
            named_ratio = len(named_callers) / total_callers
            naming_score = named_ratio * 2.0
            score += naming_score
        
        return min(score, 8.0)
    

    # ========== 维度 4: 战略重要性奖励 ==========
    def _measure_strategic_importance(self, func_ea, func):
        """
        评估函数在程序架构中的战略地位
        """
        score = 0.0
        
        # === 子维度 1: 入口点检测 (0-3分) ===
        # 检查是否是程序入口点（兼容不同 IDA 版本）
        try:
            # IDA 9.0+: 使用 ida_ida 模块
            if ida_ida is not None:
                entry_point = ida_ida.inf_get_start_ip()
            # IDA 7.4-8.x
            elif hasattr(idaapi, 'get_inf_structure'):
                entry_point = idaapi.get_inf_structure().start_ip
            # IDA 7.0-7.3
            else:
                entry_point = idc.get_inf_attr(idc.INF_START_IP)
        except Exception as e:
            # 如果上述方法都失败，尝试使用 idc
            try:
                entry_point = idc.get_inf_attr(idc.INF_START_IP)
            except:
                entry_point = idaapi.BADADDR
        
        if func_ea == entry_point and entry_point != idaapi.BADADDR:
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
        
    def measure_informative_score_strings(self, func, pcode_line_cnt):
        """
        Measures the informative score based on string references within a function.
        Score increases with unique string references, normalized by pcode line count.
        使用对数函数增加区分度，避免饱和
        """
        import math
        
        strings_found = 0
        unique_strings = set()
        
        # Iterate over all instructions in the function
        for head_ea in idautils.Heads(func.start_ea, func.end_ea):
            # Find string references from each instruction
            for xref in idautils.XrefsFrom(head_ea, ida_xref.XREF_DATA):
                # Check if the target is a string literal
                flags = idc.get_full_flags(xref.to)
                if idc.is_strlit(flags):
                    str_content = idc.get_strlit_contents(xref.to)
                    if str_content is not None:
                        unique_strings.add(str_content)
                        strings_found += 1
        
        # 使用对数函数计算得分，增加区分度
        # 公式: log(1 + strings_found) * weight_factor
        if strings_found > 0 and pcode_line_cnt > 0:
            # 字符串密度（每行代码的字符串数）
            string_density = strings_found / pcode_line_cnt
            # 唯一字符串数量（更多唯一字符串说明信息更丰富）
            unique_factor = len(unique_strings) / max(strings_found, 1)
            # 对数评分，避免饱和
            score = (math.log10(1 + strings_found * 2) * 2.0) * string_density * unique_factor
        else:
            score = 0
        
        return min(score, 1.0)  # 归一化到 0-1

    def measure_informative_score_callees(self, func):
        """
        Measures the informative score based on calls to named functions within a function.
        Score increases with unique named callees, normalized by function count.
        改进：区分库函数、自定义函数，使用对数函数增加区分度
        """
        import math
        
        callees_found = [] # List to store (callee_ea, callee_name) tuples
        
        # Iterate over all instructions in the function
        for head_ea in idautils.Heads(func.start_ea, func.end_ea):
            
            flags = idc.get_full_flags(head_ea)
            if idc.is_code(flags):
                callee_list = get_callee_name(head_ea)
                callees_found.extend(callee_list)

        # Filter for unique and named callees
        unique_named_callees = set()
        library_callees = set()  # 库函数（通常更有信息量）
        custom_callees = set()   # 自定义函数
        
        for callee_ea, callee_name in callees_found:
            # Ensure it's a function and has a meaningful name
            func_obj = ida_funcs.get_func(callee_ea)
            if func_obj and idaapi.has_name(idc.get_full_flags(func_obj.start_ea)):
                if callee_ea not in unique_named_callees:
                    unique_named_callees.add(callee_ea)
                    # 区分库函数和自定义函数
                    # 库函数通常不以 sub_ 开头
                    if not callee_name.startswith('sub_'):
                        library_callees.add(callee_ea)
                    else:
                        custom_callees.add(callee_ea)
        
        # 计算得分：库函数权重更高
        library_count = len(library_callees)
        custom_count = len(custom_callees)
        
        if library_count + custom_count > 0:
            # 库函数权重 1.5，自定义函数权重 0.5
            weighted_count = library_count * 1.5 + custom_count * 0.5
            # 使用对数函数增加区分度
            score = math.log10(1 + weighted_count) / math.log10(1 + 10)  # 归一化，假设10个加权调用为满分参考
        else:
            score = 0
            
        return min(score, 1.0)  # 归一化到 0-1
        
    def _measure_identifiability(self, func_ea, func):
        """
        评估函数的可识别性（特征明显程度）
        改进：使用更细粒度的评分，避免饱和
        """
        try:
            cfunc = decompile(func_ea)
            if cfunc is None:
                raise DecompilationFailure
            
            pcode_line_cnt = len(cfunc.get_pseudocode())
            
            # === 子维度 1: 字符串特征 (0-6分) ===
            # measure_informative_score_strings 返回 0-1
            string_score = self.measure_informative_score_strings(func, pcode_line_cnt)
            string_score *= 6  # 归一化到 0-6 分，权重更高
            
            # === 子维度 2: 调用模式特征 (0-4分) ===
            # measure_informative_score_callees 返回 0-1
            callee_score = self.measure_informative_score_callees(func)
            callee_score *= 4  # 归一化到 0-4 分
            
            # 总分 0-10，但由于使用了对数函数，很难达到满分
            total_score = string_score + callee_score
            
            # 添加额外的区分维度：代码行数因子
            # 中等长度的函数（20-100行）更容易识别
            if 20 <= pcode_line_cnt <= 100:
                size_bonus = 0.5
            elif pcode_line_cnt < 20:
                size_bonus = 0.2  # 太短可能信息不足
            else:
                size_bonus = 0.0  # 太长可能复杂度高
            
            total_score = total_score + size_bonus

            return min(total_score, 10.0)
            
        except DecompilationFailure:
            return -999
        except Exception:
            return -50
        
    def calculate_recovery_priority_score(self, func_ea):
        """
        计算函数恢复的综合优先级得分
        
        Args:
            func_ea: 函数地址
            
        Returns:
            tuple: (total_score, identifiability, dependency_penalty, propagation_value, strategic_importance, complexity_penalty)
        """
        func = ida_funcs.get_func(func_ea)
        if not func:
            return -999, 0, 0, 0, 0, 0
        
        score = 0.0
        
        # 1. 可识别性得分 (0-10分) - 借用现有函数
        identifiability = self._measure_identifiability(func_ea, func)
        identifiability = identifiability * self.WEIGHT_IDENTIFIABILITY
        score += identifiability

        # 2. 依赖复杂度惩罚 (-5 到 0分)
        dependency_penalty = self._measure_dependency_penalty(func_ea, func)
        dependency_penalty = dependency_penalty * self.WEIGHT_DEPENDENCY
        score += dependency_penalty

        # # 3. 传播价值奖励 (0-8分)
        propagation_value = self._measure_propagation_value(func_ea, func)
        propagation_value_score = propagation_value * self.WEIGHT_PROPAGATION
        score += propagation_value_score
        
        # 4. 战略重要性奖励 (0-5分)
        strategic_importance = self._measure_strategic_importance(func_ea, func)
        strategic_importance_score = strategic_importance * self.WEIGHT_STRATEGIC
        score += strategic_importance_score
        # strategic_importance = 0.0
        
        # 5. 复杂度惩罚 (-3 到 0分)
        complexity_penalty = self._measure_complexity_penalty(func_ea, func)
        complexity_penalty_score = complexity_penalty * self.WEIGHT_COMPLEXITY
        score += complexity_penalty_score
        # complexity_penalty = 0.0
        
        return score, identifiability, dependency_penalty, propagation_value, strategic_importance, complexity_penalty
        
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
        score, identifiability, dependency_penalty, propagation_value, strategic_importance, complexity_penalty = scorer.calculate_recovery_priority_score(func_ea)

        # score = 0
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
            'identifiability':identifiability,
            'dependency_penalty': dependency_penalty,
            'propagation_value': propagation_value,
            'strategic_importance': strategic_importance,
            'complexity_penalty': complexity_penalty,
        }
        
        recovery_plan.append((func_ea, score, details))
    
    # 按得分降序排序
    recovery_plan.sort(key=lambda x: x[1], reverse=True)
    
    return recovery_plan

def main():
    binary_path = "/home/zzw/Desktop/binSleuth/binary/x86_64/O0/units-2.22/units"
    db_opened = False
    
    try:
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        all_funcs = get_functions_in_text_like_seg()
        print(f"[✓] Found {len(all_funcs)} functions in text segments")
        
        collect_import_funcs()

        recovery_order = generate_recovery_order(all_funcs)
        # print("=" * 60)
        # print("Top 20 Functions to Recover (Priority Order)")
        # print("=" * 60)
    
        for rank, (func_ea, score, details) in enumerate(recovery_order[:1], 1):
            # 为了保证一致性，先计算显示的四舍五入值
            id_rounded = round(details['identifiability'], 2)
            dep_rounded = round(details['dependency_penalty'], 2)
            prop_rounded = round(details['propagation_value'], 2)
            strat_rounded = round(details['strategic_importance'], 2)
            comp_rounded = round(details['complexity_penalty'], 2)
            # 计算显示的总分（基于四舍五入后的值，保证一致性）
            display_total = id_rounded + dep_rounded + prop_rounded + strat_rounded + comp_rounded
            
            print(f"\n[{rank}] {details['name']} @ {details['ea']}")
            print(f"    Total Score: {display_total:.2f}")
            print(f"    ├─ Identifiability: {id_rounded:.2f}")
            print(f"    ├─ Dependency Penalty: {dep_rounded:.2f}")
            print(f"    ├─ Propagation Value: {prop_rounded:.2f}")
            print(f"    ├─ Strategic Importance: {strat_rounded:.2f}")
            print(f"    └─ Complexity Penalty: {comp_rounded:.2f}")
            print(f"    └─ Lines: {details['pcode_lines']}")
            
    finally:
        if db_opened:
            print("[*] Closing database...")
            idapro.close_database()


if __name__ == "__main__":
    main()
