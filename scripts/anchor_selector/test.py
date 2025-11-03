import idapro
import idautils
import idc
import idaapi
import ida_segment
import ida_funcs
import ida_xref

from ida_hexrays import decompile, DecompilationFailure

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
    
    
    def measure_informative_score_strings(self, func, pcode_line_cnt):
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

    def measure_informative_score_callees(self, func):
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
        
        # # 2. 依赖复杂度惩罚 (-5 到 0分)
        # dependency_penalty = self._measure_dependency_penalty(func_ea, func)
        # score += dependency_penalty * self.WEIGHT_DEPENDENCY
        
        # # 3. 传播价值奖励 (0-8分)
        # propagation_value = self._measure_propagation_value(func_ea, func)
        # score += propagation_value * self.WEIGHT_PROPAGATION
        
        # # 4. 战略重要性奖励 (0-5分)
        # strategic_importance = self._measure_strategic_importance(func_ea, func)
        # score += strategic_importance * self.WEIGHT_STRATEGIC
        
        # # 5. 复杂度惩罚 (-3 到 0分)
        # complexity_penalty = self._measure_complexity_penalty(func_ea, func)
        # score += complexity_penalty * self.WEIGHT_COMPLEXITY
        
        return score   
        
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
            'total_score': 0,
            'identifiability': scorer._measure_identifiability(func_ea, func),
            'dependency_penalty': 0,
            'propagation_value': 0,
            'strategic_importance': 0,
            'complexity_penalty': 0,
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
        
        
        recovery_order = generate_recovery_order(all_funcs)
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
            
    finally:
        if db_opened:
            print("[*] Closing database...")
            idapro.close_database()


if __name__ == "__main__":
    main()
