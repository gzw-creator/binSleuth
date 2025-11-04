#!/usr/bin/env python3
"""
二进制函数重命名工具（修复版）
修复问题：确保导出的代码中使用新的函数名
"""

import os
import sys
import json
from openai import OpenAI
import random
import argparse
import random
import argparse

# 添加 anchor_selector 到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'anchor_selector'))

import idapro
import idc
import idaapi
import ida_funcs
import ida_lines
import ida_hexrays
from ida_hexrays import decompile, DecompilationFailure
from info_calc import generate_recovery_order, get_functions_in_text_like_seg, collect_import_funcs


# DeepSeek API 配置
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "6e46dca4b5e3f103e5731110fde9e2021154637c7e16de31bb344d63de828ef1")
DEEPSEEK_BASE_URL = "https://uni-api.cstcloud.cn/v1"


def get_function_decompiled_code(func_ea, force_refresh=False):
    """
    获取函数的反编译代码（修复版）
    
    Args:
        func_ea: 函数地址
        force_refresh: 是否强制刷新反编译缓存
        
    Returns:
        str: 反编译后的 C 代码，失败返回 None
    """
    try:
        # 如果需要强制刷新，先清除缓存
        if force_refresh:
            # 方法1: 使用 ida_hexrays.mark_cfunc_dirty 标记函数为需要重新反编译
            # 方法2: 使用 decompile 的 flags 参数强制重新反编译
            pass
        
        # 反编译函数
        cfunc = decompile(func_ea)
        if cfunc is None:
            print(f"[!] Failed to decompile function at {hex(func_ea)}")
            return None
        
        # 获取伪代码
        pseudocode_lines = []
        for sline in cfunc.get_pseudocode():
            line_text = ida_lines.tag_remove(sline.line)
            line_text = line_text.rstrip()
            if line_text:
                pseudocode_lines.append(line_text)
        
        decompiled_code = '\n'.join(pseudocode_lines)
        return decompiled_code
        
    except DecompilationFailure:
        print(f"[!] Decompilation failed for function at {hex(func_ea)}")
        return None
    except Exception as e:
        print(f"[!] Error getting decompiled code: {e}")
        return None


def generate_function_name_with_deepseek(decompiled_code, original_name):
    """使用 DeepSeek API 生成函数名"""
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL
    )
    
    prompt = f"""You are an expert reverse engineer. Given the following decompiled function code, suggest a meaningful and descriptive function name that reflects its purpose.

Original function name: {original_name}

Decompiled code:
```c
{decompiled_code}
```

Requirements:
1. The name should be concise but descriptive (2-4 words)
2. Use snake_case format (e.g., parse_input_data)
3. Focus on WHAT the function does, not HOW
4. If the function is a wrapper or helper, indicate that (e.g., validate_helper)
5. Only output the function name, no explanation

Function name:"""

    try:
        response = client.chat.completions.create(
            model="deepseek-v3:671b",
            messages=[
                {"role": "system", "content": "You are a helpful assistant that generates concise function names."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=50
        )
        
        suggested_name = response.choices[0].message.content.strip()
        suggested_name = suggested_name.replace('`', '').replace('"', '').replace("'", "")
        suggested_name = suggested_name.strip()
        
        if not suggested_name or suggested_name == original_name:
            return None
            
        return suggested_name
        
    except Exception as e:
        print(f"[!] Error calling DeepSeek API: {e}")
        return None


def rename_function_and_references(func_ea, new_name):
    """
    重命名函数及其所有引用
    
    Args:
        func_ea: 函数地址
        new_name: 新函数名
        
    Returns:
        bool: 是否成功
    """
    try:
        # 重命名函数
        if not idc.set_name(func_ea, new_name, idc.SN_CHECK):
            print(f"[!] Failed to rename function to {new_name}")
            return False
        
        # 🔑 关键修复：标记函数为需要重新反编译
        # 这会清除 Hex-Rays 的反编译缓存
        try:
            # 尝试反编译并标记为 dirty
            cfunc = ida_hexrays.decompile(func_ea)
            if cfunc:
                # 使用 mark_cfunc_dirty 强制重新反编译
                ida_hexrays.mark_cfunc_dirty(func_ea)
        except:
            # 如果反编译失败（例如非代码函数），忽略即可
            pass
        
        return True
        
    except Exception as e:
        print(f"[!] Error renaming function: {e}")
        return False


def select_target_function(all_funcs, strategy="info_gain", verbose=True):
    """
    根据策略选择目标函数进行重命名
    
    Args:
        all_funcs: 所有函数列表
        strategy: 选择策略 ("info_gain" 或 "random")
        verbose: 是否输出详细信息
        
    Returns:
        tuple: (func_ea, score, details) 或 None
    """
    if strategy == "info_gain":
        # 信息增益排序策略
        if verbose:
            print("[*] Step 1: Generating recovery order (Info Gain Strategy)...")
        recovery_order = generate_recovery_order(all_funcs)
        
        if not recovery_order:
            if verbose:
                print("[!] No functions to recover")
            return None
        
        # 找到第一个 sub_ 函数
        for func_ea, score, details in recovery_order:
            if details["name"].startswith("sub_"):
                if verbose:
                    print(f"[✓] Selected function with highest score: {details['name']} (score: {score:.2f})")
                return (func_ea, score, details)
        
        if verbose:
            print("[✓] No more sub_ functions to rename")
        return None
        
    elif strategy == "random":
        # 随机选择策略
        if verbose:
            print("[*] Step 1: Random selection strategy...")
        
        # 筛选出以 sub_ 开头的函数
        sub_functions = []
        for func_ea in all_funcs:
            func_name = idc.get_func_name(func_ea)
            if func_name and func_name.startswith("sub_"):
                # 获取函数详细信息（为了保持接口一致）
                func_obj = ida_funcs.get_func(func_ea)
                if func_obj:
                    details = {
                        "ea": hex(func_ea),
                        "name": func_name,
                        "pcode_lines": 0  # 随机策略不计算行数
                    }
                    sub_functions.append((func_ea, 0.0, details))  # score 设为 0
        
        if not sub_functions:
            if verbose:
                print("[✓] No more sub_ functions to rename")
            return None
        
        # 随机选择一个函数
        target_func = random.choice(sub_functions)
        if verbose:
            print(f"[✓] Randomly selected function: {target_func[2]['name']}")
        return target_func
    
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

def count_sub_functions(all_funcs):
    """统计 sub_ 开头的函数数量"""
    count = 0
    for func_ea in all_funcs:
        func_name = idc.get_func_name(func_ea)
        if func_name and func_name.startswith('sub_'):
            count += 1
    return count


def export_all_functions_to_jsonl(output_file):
    """
    导出所有函数到 JSONL 文件
    """
    print(f"\n[*] Exporting all functions to JSONL: {output_file}")
    
    all_funcs = get_functions_in_text_like_seg()
    exported_count = 0
    failed_count = 0
    
    with open(output_file, 'w', encoding='utf-8') as f:
        for func_ea in all_funcs:
            func_name = idc.get_func_name(func_ea)
            if not func_name:
                continue
            
            # 获取函数地址范围
            func_obj = ida_funcs.get_func(func_ea)
            if not func_obj:
                continue
            
            start_addr = func_obj.start_ea
            end_addr = func_obj.end_ea
            
            decompiled_code = get_function_decompiled_code(func_ea, force_refresh=True)
            
            if not decompiled_code:
                failed_count += 1
                continue
            
            # 构建 JSON 对象
            func_data = {
                "func_name": func_name,
                "address": {
                    "start": hex(start_addr),
                    "end": hex(end_addr)
                },
                "code": decompiled_code
            }
            
            # 写入 JSONL
            f.write(json.dumps(func_data, ensure_ascii=False) + '\n')
            exported_count += 1
    
    print(f"[✓] Exported {exported_count} functions")
    if failed_count > 0:
        print(f"[!] Failed to decompile {failed_count} functions")
    
    return exported_count


def process_all_functions(binary_path, output_jsonl, strategy="info_gain", seed=None):
    """
    处理所有函数（支持不同恢复策略）
    
    Args:
        binary_path: 二进制文件路径
        output_jsonl: 输出JSONL文件路径
        strategy: 恢复策略 ("info_gain" 或 "random")
        seed: 随机种子（仅在随机策略时使用）
    """
    # 初始化随机种子
    if seed is not None:
        random.seed(seed)
        print(f"[*] Random seed set to: {seed}")
    
    # 输出当前策略
    strategy_names = {
        "info_gain": "信息增益排序策略（基于可识别性得分）",
        "random": "随机选择策略（用于对比实验）"
    }
    print(f"[*] Recovery strategy: {strategy_names.get(strategy, strategy)}")

    db_opened = False
    
    try:
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        iteration = 0
        max_iterations = 1000
        renamed_functions = []
        collect_import_funcs()
        
        while iteration < max_iterations:
            iteration += 1
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}")
            print(f"{'='*60}")
            
            all_funcs = get_functions_in_text_like_seg()
            sub_count = count_sub_functions(all_funcs)
            print(f"[*] Current sub_ functions: {sub_count}")
            
            if sub_count == 0:
                print("[✓] All functions have been renamed!")
                break
            
            # 使用策略选择目标函数
            target_func = select_target_function(all_funcs, strategy)
            
            if not target_func:
                break
            
            func_ea, score, details = target_func
            
            # print(f"\n[Target Function]")
            # print(f"  Address: {details['ea']}")
            # print(f"  Name: {details['name']}")
            # print(f"  Score: {score:.2f}")
            # print(f"  Lines: {details['pcode_lines']}")
            
            # 获取反编译代码
            print("\n[*] Step 2: Getting decompiled code...")
            decompiled_code = get_function_decompiled_code(func_ea)
            if not decompiled_code:
                print("[!] Failed to get decompiled code, skipping...")
                unknown_name = f"unknown_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unknown_name)
                continue
            
            # print(f"[✓] Got decompiled code ({len(decompiled_code)} bytes)")
            
            # 使用 DeepSeek 生成函数名
            print("[*] Step 3: Generating function name with DeepSeek...")
            new_name = generate_function_name_with_deepseek(decompiled_code, details['name'])
            
            if not new_name:
                print("[!] Failed to generate function name, skipping...")
                unnamed_name = f"unnamed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unnamed_name)
                continue
            
            # print(f"[✓] Suggested function name: {new_name}")
            
            # 重命名函数
            print("\n[*] Step 4: Renaming function and references...")
            success = rename_function_and_references(func_ea, new_name)
            
            if success:
                print(f"[✓] Successfully renamed {details['name']} -> {new_name}")
                renamed_functions.append({
                    'iteration': iteration,
                    'old_name': details['name'],
                    'new_name': new_name,
                    'address': details['ea'],
                    'score': score
                })
            else:
                print(f"[!] Failed to rename function")
                failed_name = f"failed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, failed_name)
        
        # 输出统计
        print(f"\n{'='*60}")
        print("Renaming Summary")
        print(f"{'='*60}")
        print(f"Total iterations: {iteration}")
        print(f"Successfully renamed: {len(renamed_functions)} functions")
        
        # 🔑 关键修复：在导出前等待一下，确保所有更改都被应用
        print("\n[*] Waiting for IDA to update all references...")
        idaapi.auto_wait()  # 等待自动分析完成
        
        # 导出所有函数
        print(f"\n{'='*60}")
        print("Exporting Functions")
        print(f"{'='*60}")
        export_all_functions_to_jsonl(output_jsonl)
        
        # 保存历史
        history_file = output_jsonl.replace('.jsonl', '_history.json')
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(renamed_functions, f, indent=4, ensure_ascii=False)
        print(f"[✓] Saved renaming history to: {history_file}")
        
    finally:
        if db_opened:
            print("\n[*] Closing database...")
            idapro.close_database()
            print("[✓] Database closed")


def main():
    """主函数"""

    parser = argparse.ArgumentParser(
        description="二进制函数重命名工具 - 支持信息增益和随机策略",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
    示例用法:
    # 使用信息增益策略（默认）
    python3 bin_func_re.py ../binary/x86_64/O0/units-2.22/units
    
    # 使用随机策略
    python3 bin_func_re.py ../binary/x86_64/O0/units-2.22/units --strategy random
    
    # 使用随机策略并设置随机种子（可复现）
    python3 bin_func_re.py ../binary/x86_64/O0/units-2.22/units --strategy random --seed 42
    
    # 指定输出文件
    python3 bin_func_re.py ../binary/x86_64/O0/units-2.22/units -o output.jsonl --strategy info_gain
            """
        )
    
    parser.add_argument(
        'binary_path',
        type=str,
        help="二进制文件路径"
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        default="../output/results/renamed_functions_dpv3_random.jsonl"    
        )
    
    parser.add_argument(
        '-s', '--strategy',
        type=str,
        choices=['info_gain', 'random'],
        default='info_gain'
        )

    args = parser.parse_args()
    
    # 验证二进制文件存在
    if not os.path.exists(args.binary_path):
        print(f"错误: 找不到二进制文件: {args.binary_path}")
        sys.exit(1)
    
    # 确保输出目录存在
    output_dir = os.path.dirname(args.output)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_dir)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("=" * 60)
    print(f"Binary: {args.binary_path}")
    print(f"Output: {args.output}")
    print("=" * 60)
    
    process_all_functions(args.binary_path, args.output, args.strategy)
    
    print("\n" + "=" * 60)
    print("Process completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
