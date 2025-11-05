import idapro
import sys
import os

# 导入 get_context.py 中的分析类
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from get_conetxt import DataFlowAnalyzer, collect_import_funcs

def analyze_variable_dataflow(func_ea, var_names=None, max_callee_depth=3, max_caller_depth=3):
    """
    对指定函数中的变量进行双向数据流分析
    
    Args:
        func_ea: 函数地址
        var_names: 要追踪的变量名列表，None表示追踪所有局部变量
        max_callee_depth: 向下追踪深度（callee方向）
        max_caller_depth: 向上追踪深度（caller方向）
    
    Returns:
        数据流分析结果字符串
    """
    print(f"\n[*] Analyzing function at {hex(func_ea)}")
    print(f"[*] Trace callee depth: {max_callee_depth}, caller depth: {max_caller_depth}")
    
    # 创建数据流分析器
    analyzer = DataFlowAnalyzer(
        max_trace_callee_depth=max_callee_depth,
        max_trace_caller_depth=max_caller_depth,
        limit_funcs=None  # 不限制分析范围
    )
    
    # 执行数据流分析
    result = analyzer.get_var_dataflow(
        func_ea=func_ea,
        var_name_or_list=var_names,  # None表示所有变量
        verbose=True  # 使用彩色输出
    )
    
    return result

def main():
    binary_path = "/home/zzw/Desktop/binSleuth/binary/x86_64/O0/units-2.22/units"
    db_opened = False
    
    try:
        print("[*] Opening database...")
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        # 收集导入函数信息（必需的初始化步骤）
        print("[*] Collecting import functions...")
        collect_import_funcs()
        
        # === 配置分析参数 ===
        # 方式1: 指定函数名进行分析
        target_func_name = "main"  # 修改为你想分析的函数名
        func_ea = idapro.get_name_ea_simple(target_func_name)
        
        # 方式2: 直接使用函数地址
        # func_ea = 0x401000  # 替换为实际的函数地址
        
        if func_ea == idapro.BADADDR:
            print(f"[!] Error: Function '{target_func_name}' not found")
            return
        
        # === 配置追踪变量 ===
        # 选项1: 追踪特定变量
        var_names_to_track = ["buffer", "size"]  # 修改为你关心的变量名
        
        # 选项2: 追踪所有局部变量（推荐用于初步分析）
        # var_names_to_track = None
        
        # === 执行数据流分析 ===
        result = analyze_variable_dataflow(
            func_ea=func_ea,
            var_names=var_names_to_track,
            max_callee_depth=3,   # 向下追踪3层调用
            max_caller_depth=3    # 向上追踪3层调用
        )
        
        # === 输出结果 ===
        print("\n" + "="*80)
        print(result)
        
        # === 可选：结果过滤 ===
        # 如果只想看特定函数范围内的数据流
        # context_funcs = [0x401000, 0x401500]  # 感兴趣的函数地址列表
        # analyzer = DataFlowAnalyzer()
        # filtered_result = analyzer.filter_data_flow_by_context_func(result, context_funcs)
        # print("\n[*] Filtered result:")
        # print(filtered_result)
        
        # === 可选：保存结果到文件 ===
        output_file = "/home/zzw/Desktop/binSleuth/dataflow_result.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(result)
        print(f"\n[*] Results saved to: {output_file}")
        
    except Exception as e:
        print(f"[!] Error occurred: {e}")
        import traceback
        traceback.print_exc()
        
    finally:
        if db_opened:
            print("[*] Closing database...")
            idapro.close_database()

if __name__ == "__main__":
    main()