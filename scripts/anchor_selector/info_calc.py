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

# 新增：decompile 缓存，避免对同一函数重复 decompile
DECACHE = {}  # func_ea -> (cfunc_or_None, err_kind_or_None) err_kind in (None, 'decomp', 'other')

def get_decompiled(func_ea):
	"""
	返回 (cfunc, err_kind)
	cfunc: decompile 返回的对象或 None
	err_kind: None 表示成功，'decomp' 表示 DecompilationFailure，'other' 表示其他异常
	"""
	if func_ea in DECACHE:
		return DECACHE[func_ea]
	try:
		cfunc = decompile(func_ea)
		DECACHE[func_ea] = (cfunc, None)
		return DECACHE[func_ea]
	except DecompilationFailure:
		DECACHE[func_ea] = (None, 'decomp')
		return DECACHE[func_ea]
	except Exception:
		DECACHE[func_ea] = (None, 'other')
		return DECACHE[func_ea]

def collect_import_funcs():
    global IMPORT_FUNCS
    IMPORT_FUNCS = {} 

    mod_qty = idaapi.get_import_module_qty()
    for i in range(mod_qty):
        mod_name = idaapi.get_import_module_name(i)
        if not mod_name:
            print(f"[!] Err: fail to get import module {i} name")
            continue

        module_imports = defaultdict(lambda: None) 

        def imp_cb(ea, name, _ord):
            if name: # Only add if name is not None/empty
                module_imports[ea] = name
            return True # Continue enumeration

        idaapi.enum_import_names(i, imp_cb)
        IMPORT_FUNCS.update(module_imports)

    return True

def is_thunk(ea):
    func_flags = idc.get_func_flags(ea)
    if func_flags < 0: # Check if get_func_flags failed or returned an invalid flag
        return False
    return (func_flags & ida_funcs.FUNC_THUNK) != 0

def get_callee_name(inst_head_ea):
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
                for back_xref in idautils.XrefsTo(callee_ea, ida_xref.XREF_ALL):
                    back_callee_name = idc.get_func_name(back_xref.frm) # Get name of function calling into the callee
                    if back_callee_name:
                        callees.append((back_xref.frm, back_callee_name))
                        break # Take first good name
    return callees

def get_caller_name(func_ea):
    callers = []
    
    # Iterate over xrefs to the function
    for xref in idautils.XrefsTo(func_ea, ida_xref.XREF_ALL):
        # Check for call/jump cross-references
        if xref.type in (ida_xref.fl_CN, ida_xref.fl_CF, ida_xref.fl_JN, ida_xref.fl_JF):
            caller_ea = xref.frm
            
            # Get the function containing this call instruction
            caller_func_ea = idc.get_func_attr(caller_ea, idc.FUNCATTR_START)
            if caller_func_ea != idaapi.BADADDR:
                # Resolve thunk targets for caller
                if is_thunk(caller_func_ea):
                    thunk_target_ea = ida_funcs.calc_thunk_func_target(caller_func_ea)[0]
                    if thunk_target_ea != idaapi.BADADDR:
                        caller_func_ea = thunk_target_ea
                
                # Filter out recursive calls (Check AFTER thunk resolution)
                if caller_func_ea == func_ea:
                    continue
                
                caller_name = idc.get_func_name(caller_func_ea)
                if caller_name:
                    # Avoid duplicates
                    if (caller_func_ea, caller_name) not in callers:
                        callers.append((caller_func_ea, caller_name))
    
    return callers

def get_functions_in_text_like_seg():
    funcs = []
    for seg_idx in range(ida_segment.get_segm_qty()):
        seg = ida_segment.getnseg(seg_idx)
        if seg:
            seg_name = ida_segment.get_segm_name(seg)
            if "text" in seg_name.lower():
                for func_ea in idautils.Functions(seg.start_ea, seg.end_ea):
                    # 只保留未命名/默认命名的函数（以 sub_ 开头）
                    try:
                        name = idc.get_func_name(func_ea) or ""
                    except:
                        name = ""
                    if name.startswith("sub_"):
                        funcs.append(func_ea)
    return funcs

class RecoveryPriorityScorer:
    def __init__(self):
        # 权重配置（可调参数）
        self.WEIGHT_IDENTIFIABILITY = 1.0      # 可识别性权重
        self.WEIGHT_DEPENDENCY = 1.0           # 依赖惩罚权重
        self.WEIGHT_PROPAGATION = 1.0          # 传播价值权重
    

    def is_import_name(self, ea):
        target_ea = ea
        if is_thunk(ea):
            # Resolve thunk target if it's a thunk
            target_ea = ida_funcs.calc_thunk_func_target(ea)[0]
            if target_ea == idaapi.BADADDR:
                target_ea = ea # Fallback to original if target not found

        return target_ea in IMPORT_FUNCS
    
    
    def _measure_named_callers(self, func_ea):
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
                        if self.is_import_name(caller_ea):  # 修改：传递 caller_ea 而不是 caller_name
                            library_callers.add(caller_ea)
                    else:
                        unnamed_callers.add(caller_ea)
        
        total_callers = len(unique_callers)
        if total_callers == 0:
            return 0.0
        
        return (total_callers-len(unnamed_callers))/total_callers
        
    def _measure_strings_num(self, func,func_ea):        
        # 使用缓存的 decompile 结果
        strings_found = 0
        unique_strings = set()

        cfunc, err = get_decompiled(func_ea)
        if err == 'decomp':
            return -999
        if err == 'other':
            return -50
        if not cfunc:
            # 未预期的情况，按失败处理
            return -50

        try:
            pcode_line_cnt = len(cfunc.get_pseudocode()) if cfunc else 0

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

            if strings_found > 0:
                unique_factor = len(unique_strings) / max(strings_found, 1)
                # 避免除以 0 的情况
                return unique_factor / max(pcode_line_cnt, 1)
            else:
                return 0

        except Exception:
            return -50
        
    def _measure_unamed_callees(self, func):        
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
        named_custom_callees = set()  # 已命名的自定义函数
        unamed_custom_callees = set()   # 自定义函数
        
        for callee_ea, callee_name in callees_found:
            # Ensure it's a function and has a meaningful name
            func_obj = ida_funcs.get_func(callee_ea)
            if func_obj and idaapi.has_name(idc.get_full_flags(func_obj.start_ea)):
                if callee_ea not in unique_named_callees:
                    unique_named_callees.add(callee_ea)
                    if not callee_name.startswith('sub_'):
                        if self.is_import_name(callee_ea):  # 修改：传递 callee_ea 而不是 callee_name
                            library_callees.add(callee_ea)
                        else:
                            named_custom_callees.add(callee_ea)
                    else:
                        unamed_custom_callees.add(callee_ea)
        
        library_count = len(library_callees)
        unnamed_custom_count = len(unamed_custom_callees)
        
        return - unnamed_custom_count/max(len(unique_named_callees),1) + library_count/max(len(unique_named_callees),1)
        
        
    def calculate_recovery_priority_score(self, func_ea):
        func = ida_funcs.get_func(func_ea)
        if not func:
            return -999, 0, 0, 0, 0, 0
        
        has_sub_score = 0.0
        # 0.如果函数没有以sub_开头的callee函数，给最高分，优先恢复该函数
        has_sub_callee = False
        for head_ea in idautils.Heads(func.start_ea, func.end_ea):
            try:
                callees = get_callee_name(head_ea)
            except Exception:
                callees = []
            for callee_ea, callee_name in callees:
                if callee_name and callee_name.startswith('sub_'):
                    has_sub_callee = True
                    break
            if has_sub_callee:
                break

        if not has_sub_callee:
            # 该函数只调用已命名/库函数，信息价值高，直接给很高的优先级（可调整）
            has_sub_score = 100.0
                    
        # 1. 字符串得分
        identifiability = self._measure_strings_num(func,func_ea)

        # 2. 未命名callee函数数量惩罚
        dependency_penalty = self._measure_unamed_callees(func)

        # # 3. 邻居函数增益
        propagation_value = self._measure_named_callers(func_ea)

        
        score = has_sub_score + (self.WEIGHT_IDENTIFIABILITY * max(0, identifiability)
                 - self.WEIGHT_DEPENDENCY * dependency_penalty
                 + self.WEIGHT_PROPAGATION * propagation_value)
        
        return score, identifiability, dependency_penalty, propagation_value
        
def generate_recovery_order(binary_funcs):
    scorer = RecoveryPriorityScorer()
    recovery_plan = []
    
    for func_ea in binary_funcs:
        # 跳过已有名字的函数
        func_name = idc.get_func_name(func_ea)
        if not func_name.startswith('sub_'):
            continue
        
        # 计算综合得分
        score, identifiability, dependency_penalty, propagation_value = scorer.calculate_recovery_priority_score(func_ea)
        # print(f"Function {func_name} @ {hex(func_ea)} scored {score:.2f}")
        # score = 0
        func = ida_funcs.get_func(func_ea)
        if not func:
            continue
        
        try:
            # 使用缓存 decompile，避免重复
            cfunc, err = get_decompiled(func_ea)
            pcode_lines = len(cfunc.get_pseudocode()) if cfunc else 0
            # # 获取伪代码字符串
            # if cfunc:
            #     decom_code = str(cfunc)
            # else:
            #     decom_code = ""
        except:
            pcode_lines = 0
            # decom_code = ""
        
        # # 收集 callers 信息
        # callers = []
        # caller_list = get_caller_name(func_ea)
        # for caller_ea, caller_name in caller_list:
        #     try:
        #         caller_cfunc, caller_err = get_decompiled(caller_ea)
        #         caller_code = str(caller_cfunc) if caller_cfunc else ""
        #     except:
        #         caller_code = ""
        #     callers.append({
        #         'name': caller_name,
        #         'ea': hex(caller_ea),
        #         'decom_code': caller_code
        #     })
        
        # # 收集 callees 信息
        # callees = []
        # for head_ea in idautils.Heads(func.start_ea, func.end_ea):
        #     try:
        #         callee_list = get_callee_name(head_ea)
        #     except:
        #         callee_list = []
        #     for callee_ea, callee_name in callee_list:
        #         # 避免重复添加
        #         if not any(c['ea'] == hex(callee_ea) for c in callees):
        #             try:
        #                 callee_cfunc, callee_err = get_decompiled(callee_ea)
        #                 callee_code = str(callee_cfunc) if callee_cfunc else ""
        #             except:
        #                 callee_code = ""
        #             callees.append({
        #                 'name': callee_name,
        #                 'ea': hex(callee_ea),
        #                 'decom_code': callee_code
        #             })
        
        details = {
            'ea': hex(func_ea),
            'name': func_name,
            'pcode_lines': pcode_lines,
            'total_score': score,
            'identifiability':identifiability,
            'dependency_penalty': dependency_penalty,
            'propagation_value': propagation_value,
            # 'decom_code': decom_code,
            # 'callers': callers,
            # 'callees': callees
        }
        
        recovery_plan.append((func_ea, score, details))
    # 按得分降序排序
    recovery_plan.sort(key=lambda x: x[1], reverse=True)
    
    return recovery_plan

def main():
    binary_path = "/mnt/data/binsleuth/binSleuth/binary/x86_64/O0/units-2.22/units"
    db_opened = False
    
    try:
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        all_funcs = get_functions_in_text_like_seg()
        print(f"[✓] Found {len(all_funcs)} functions in text segments")
        
        collect_import_funcs()

        recovery_order = generate_recovery_order(all_funcs)
                
        print("=" * 80)
        print("Top 5 Functions to Recover (Priority Order)")
        print("=" * 80)
    
        for rank, (func_ea, score, details) in enumerate(recovery_order[5:10], 1):
            id_rounded = round(details['identifiability'], 2)
            dep_rounded = round(details['dependency_penalty'], 2)
            prop_rounded = round(details['propagation_value'], 2)
            
            print(f"\n{'='*80}")
            print(f"[{rank}] {details['name']} @ {details['ea']}")
            # print(f"{'='*80}")
            
            # # 打印函数伪代码
            # print(f"\n--- Function Decompiled Code ---")
            # print(details['decom_code'] if details['decom_code'] else "(No decompiled code available)")
            
            # 打印评分信息
            print(f"\n--- Scoring Details ---")
            print(f"Total Score: {score:.2f}")
            print(f"├─ Identifiability: {id_rounded:.2f}")
            print(f"├─ Dependency Penalty: {dep_rounded:.2f}")
            print(f"├─ Propagation Value: {prop_rounded:.2f}")
            print(f"└─ Pseudocode Lines: {details['pcode_lines']}")
            
            # # 打印 callers 信息
            # print(f"\n--- Callers ({len(details['callers'])}) ---")
            # if details['callers']:
            #     for i, caller in enumerate(details['callers'], 1):
            #         print(f"\n  [{i}] {caller['name']} @ {caller['ea']}")
            #         if caller['decom_code']:
            #             print(f"  Code Preview (first 200 chars):")
            #             print(f"  {caller['decom_code'][:1000]}...")
            #         else:
            #             print(f"  (No decompiled code available)")
            # else:
            #     print("  (No callers found)")
            
            # # 打印 callees 信息
            # print(f"\n--- Callees ({len(details['callees'])}) ---")
            # if details['callees']:
            #     for i, callee in enumerate(details['callees'], 1):
            #         print(f"\n  [{i}] {callee['name']} @ {callee['ea']}")
            #         if callee['decom_code']:
            #             print(f"  Code Preview (first 200 chars):")
            #             print(f"  {callee['decom_code'][:200]}...")
            #         else:
            #             print(f"  (No decompiled code available)")
            # else:
            #     print("  (No callees found)")
            
            # print(f"\n{'='*80}\n")
            
    finally:
        if db_opened:
            print("[*] Closing database...")
            idapro.close_database()


if __name__ == "__main__":
    main()