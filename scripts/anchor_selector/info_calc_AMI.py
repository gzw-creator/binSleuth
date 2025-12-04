import idapro
import idautils
import idc
import idaapi
import ida_segment
import ida_funcs
import ida_xref
import ida_lines

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

try:
    from metrics import Metrics
except ImportError:
    print("[!] Warning: 'metrics' module not found. Using fallback Metrics stub.")
    class Metrics:
        def __init__(self, llm=None):
            self.llm = llm
        def internal_gain(self, cfunc):
            return 0.0
        def ppl_gain(self, before_code, after_code):
            return 0.0

from binSleuth.scripts.llm_config.LLM_backend import LLMQueryHandler

from collections import defaultdict

# IDA 9.0+ 需要导入 ida_ida 模块
try:
    import ida_ida
except ImportError:
    ida_ida = None

from ida_hexrays import decompile, DecompilationFailure


def get_pseudocode_str(cfunc):
    pseudocode_lines = cfunc.get_pseudocode()
    lines_text = [ida_lines.tag_remove(line.line) for line in pseudocode_lines]
    code_str = "\n".join(lines_text)
    return code_str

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
    if func_flags < 0:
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

def get_caller_name(func_ea):
    """
    Gets the name of the caller function(s) that call the specified function.
    Returns a list of (address, name) tuples for identified callers.
    """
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
    """
    获取所有文本段中的函数，仅返回名称以 'sub_' 开头的函数地址
    """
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
    
    def ppl_Calc(self,func_name,cfunc,func_ea):
        # 1.计算IG
        IG = 0.0
        llm = LLMQueryHandler()
        metrics = Metrics(llm)
        pescode = get_pseudocode_str(cfunc)
        # print(f"target pseudocode:{pescode}")
        candidate_names = llm.generate_candidate_names(pescode)

        IG = metrics.internal_gain(candidate_names,pescode)
        # print(cfunc)
        print(f"[i] Function: {func_name}, Internal Gain (IG): {IG:.4f}")
        
        #2.计算PG
        PG = 0.0
        candidate_name = candidate_names[0] if candidate_names else "UNKNOWN"
        # 获取func_ea的callers
        callers = get_caller_name(func_ea)
        # print(callers)
        real_len_callers = 0
        for caller_ea, caller_name in callers:
            if not caller_name.startswith('sub_'):
                continue
            
            # 获取每个caller的伪代码
            try:
                caller_cfunc = decompile(caller_ea)
                if caller_cfunc is None:
                    continue
                # Extract pseudocode text
                # pseudocode_lines = caller_cfunc.get_pseudocode()
                # lines_text = [ida_lines.tag_remove(line.line) for line in pseudocode_lines]
                # caller_code_str = "\n".join(lines_text)
                caller_code_str = get_pseudocode_str(caller_cfunc)
                before_code = caller_code_str
                after_code = caller_code_str.replace(func_name, candidate_name)
                
                # print(f"before_code:{before_code}")
                # print(f"after_code:{after_code}")
                # print(f"[i] Calculating PG for caller: {caller_name} at {hex(caller_ea)}")
                
                PG += metrics.ppl_gain(before_code, after_code)
                real_len_callers += 1
            except DecompilationFailure:
                continue
            
        print(f"[i] Function: {func_name}, Found {real_len_callers} callers for PG calculation")

        print(f"[i] Function: {func_name}, Propagation Gain (PG): {PG:.4f}")
        return min(IG+PG, 10.0)
             
   
    def calculate_recovery_priority_score(self, func_name,cfunc,func_ea):
        score = 0.0
        #
        score = self.ppl_Calc(func_name,cfunc,func_ea)
        
        print(f"[i] Function: {func_name}, Total Recovery Priority Score: {score:.4f}")
        return score
        
def generate_recovery_order(binary_funcs):
    scorer = RecoveryPriorityScorer()
    recovery_plan = []
    
    tlen = 0
    for func_ea in binary_funcs:
        # 跳过已有名字的函数
        func_name = idc.get_func_name(func_ea)
        # print(f"[i] Evaluating function at {hex(func_ea)}: {func_name}")
        if not func_name.startswith('sub_'):
            continue
        
        # 收集详细信息用于调试
        func = ida_funcs.get_func(func_ea)
        if not func:
            continue
        
        try:
            cfunc = decompile(func_ea)
            pcode_lines = len(cfunc.get_pseudocode()) if cfunc else 0
        except:
            pcode_lines = 0
        
        # 计算综合得分
        score = 0.0
        score = scorer.calculate_recovery_priority_score(func_name,cfunc,func_ea)
                
        details = {
            'ea': hex(func_ea),
            'name': func_name,
            'pcode_lines': pcode_lines,
            'total_score': score
        }
        
        recovery_plan.append((func_ea, score, details))
        tlen += 1
        # if tlen>2:
        #     break
    # 按得分降序排序
    recovery_plan.sort(key=lambda x: x[1], reverse=True)
    
    return recovery_plan

def main():
    binary_path = "/home/zzw/Desktop/binSleuth/binary/diffutils-3.8/cmp"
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
            total_score = round(details['total_score'], 2)
            # 计算显示的总分（基于四舍五入后的值，保证一致性）
            
            print(f"\n[{rank}] {details['name']} @ {details['ea']}")
            print(f"    Total Score: {total_score:.2f}")
            print(f"    └─ Lines: {details['pcode_lines']}")
            
    finally:
        if db_opened:
            print("[*] Closing database...")
            idapro.close_database()


if __name__ == "__main__":
    main()
