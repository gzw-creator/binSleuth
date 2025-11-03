#!/usr/bin/env python3
"""
二进制函数重命名工具
使用 DeepSeek API 为反编译的函数生成有意义的名称
"""

import os
import sys
import json
from openai import OpenAI

# 添加 anchor_selector 到 Python 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'anchor_selector'))

import idapro
import idc
import idaapi
import ida_funcs
import ida_lines
from ida_hexrays import decompile, DecompilationFailure
from info_calc import generate_recovery_order, get_functions_in_text_like_seg, collect_import_funcs


# DeepSeek API 配置
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "6e46dca4b5e3f103e5731110fde9e2021154637c7e16de31bb344d63de828ef1")
DEEPSEEK_BASE_URL = "https://uni-api.cstcloud.cn/v1"


def get_function_decompiled_code(func_ea):
    """
    获取函数的反编译代码
    
    Args:
        func_ea: 函数地址
        
    Returns:
        str: 反编译后的 C 代码，失败返回 None
    """
    try:
        cfunc = decompile(func_ea)
        if cfunc is None:
            print(f"[!] Failed to decompile function at {hex(func_ea)}")
            return None
        
        # 获取伪代码 - 使用 tag_remove 去除所有颜色和格式标签
        pseudocode_lines = []
        for sline in cfunc.get_pseudocode():
            # 使用 ida_lines.tag_remove 去除所有 IDA 的格式标签
            line_text = ida_lines.tag_remove(sline.line)
            # 清理多余空格
            line_text = line_text.rstrip()
            if line_text:  # 跳过空行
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
    """
    使用 DeepSeek API 为函数生成名称
    
    Args:
        decompiled_code: 反编译的 C 代码
        original_name: 原始函数名（如 sub_1234）
        
    Returns:
        str: 建议的函数名，失败返回 None
    """
    if not DEEPSEEK_API_KEY:
        print("[!] Error: DEEPSEEK_API_KEY environment variable not set")
        return None
    
    try:
        # 打印调试信息
        print(f"[*] Using API endpoint: {DEEPSEEK_BASE_URL}")
        print(f"[*] API Key (first 10 chars): {DEEPSEEK_API_KEY[:10]}...")
        
        client = OpenAI(
            api_key=DEEPSEEK_API_KEY,
            base_url=DEEPSEEK_BASE_URL
        )
        
        # 构建 prompt
        prompt = f"""You are a reverse engineering expert. Analyze the following decompiled C code and suggest a concise, descriptive function name.

Requirements:
1. The name should be in snake_case (e.g., parse_config, init_network)
2. The name should be descriptive but concise (max 3-4 words)
3. The name should reflect the main purpose of the function
4. Only return the function name, no explanations

Original function name: {original_name}

Decompiled code:
```c
{decompiled_code}
```

Suggested function name:"""

        print(f"[*] Sending request to API...")
        
        # 调用 DeepSeek API
        response = client.chat.completions.create(
            model="gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are a helpful reverse engineering assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=50
        )
        
        print(f"[✓] Received response from API")
        
        suggested_name = response.choices[0].message.content.strip()
        
        # 清理返回的名称（去除可能的反引号、引号等）
        suggested_name = suggested_name.strip('`"\' \n')
        
        # 验证名称格式（只包含字母、数字、下划线）
        if not suggested_name.replace('_', '').isalnum():
            print(f"[!] Warning: Invalid function name format: {suggested_name}")
            return None
        
        return suggested_name
        
    except Exception as e:
        print(f"[!] Error calling DeepSeek API: {e}")
        print(f"[!] Error type: {type(e).__name__}")
        
        # 如果是 OpenAI 的特定错误，提供更详细的信息
        if hasattr(e, 'response'):
            print(f"[!] Response status: {getattr(e.response, 'status_code', 'N/A')}")
            print(f"[!] Response body: {getattr(e.response, 'text', 'N/A')}")
        
        # 提供解决建议
        if "401" in str(e) or "Unauthorized" in str(e):
            print("\n[!] Authentication failed. Please check:")
            print("    1. API Key is correct and not expired")
            print("    2. API endpoint URL is correct")
            print("    3. For uni-api.cstcloud.cn, verify the key format and permissions")
            print(f"    Current endpoint: {DEEPSEEK_BASE_URL}")
            print(f"    Current key starts with: {DEEPSEEK_API_KEY[:20]}...")
        
        return None


def rename_function_and_references(func_ea, new_name):
    """
    重命名函数及其所有引用
    
    Args:
        func_ea: 函数地址
        new_name: 新的函数名
        
    Returns:
        bool: 是否成功
    """
    try:
        # 1. 重命名函数本身
        if not idc.set_name(func_ea, new_name, idc.SN_CHECK):
            print(f"[!] Failed to rename function at {hex(func_ea)} to {new_name}")
            return False
        
        print(f"[✓] Renamed function at {hex(func_ea)} to {new_name}")
        
        # 2. IDA 会自动更新所有引用，但我们可以手动刷新视图
        idaapi.refresh_idaview_anyway()
        
        return True
        
    except Exception as e:
        print(f"[!] Error renaming function: {e}")
        return False


def count_sub_functions(all_funcs):
    """
    统计当前以 sub_ 开头的函数数量
    
    Returns:
        int: sub_ 函数的数量
    """
    count = 0
    for func_ea in all_funcs:
        func_name = idc.get_func_name(func_ea)
        if func_name and func_name.startswith('sub_'):
            count += 1
    return count


def export_all_functions_to_jsonl(output_file):
    """
    导出所有函数到 JSONL 文件
    格式：每行一个 JSON 对象，包含 func_name, address, code
    
    Args:
        output_file: 输出文件路径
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
            
            # 获取反编译代码
            decompiled_code = get_function_decompiled_code(func_ea)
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
            
            # 写入 JSONL（每行一个 JSON 对象）
            f.write(json.dumps(func_data, ensure_ascii=False) + '\n')
            exported_count += 1
    
    print(f"[✓] Exported {exported_count} functions")
    if failed_count > 0:
        print(f"[!] Failed to decompile {failed_count} functions")
    
    return exported_count


def process_all_functions(binary_path, output_jsonl):
    """
    循环处理所有以 sub_ 开头的函数，直到全部恢复
    
    Args:
        binary_path: 二进制文件路径
        output_jsonl: 输出 JSONL 文件路径
    """
    db_opened = False
    
    try:
        # 打开数据库
        print(f"[*] Opening database: {binary_path}")
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        iteration = 0
        max_iterations = 1000  # 防止无限循环
        renamed_functions = []
        collect_import_funcs()
        while iteration < max_iterations:
            iteration += 1
            print(f"\n{'='*60}")
            print(f"Iteration {iteration}")
            print(f"{'='*60}")
            
            # 统计当前 sub_ 函数数量
            all_funcs = get_functions_in_text_like_seg()
            sub_count = count_sub_functions(all_funcs)
            print(f"[*] Current sub_ functions: {sub_count}")
            
            if sub_count == 0:
                print("[✓] All functions have been renamed!")
                break
            
            # 步骤 1: 获取恢复顺序列表
            print("[*] Step 1: Generating recovery order...")
            recovery_order = generate_recovery_order(all_funcs)
            
            if not recovery_order:
                print("[!] No functions to recover")
                break
            
            # 找到第一个以 sub_ 开头的函数
            target_func = None
            for func_ea, score, details in recovery_order:
                if details['name'].startswith('sub_'):
                    target_func = (func_ea, score, details)
                    break
            
            if not target_func:
                print("[✓] No more sub_ functions to rename")
                break
            
            func_ea, score, details = target_func
            
            print(f"\n[Target Function]")
            print(f"  Address: {details['ea']}")
            print(f"  Name: {details['name']}")
            print(f"  Score: {score:.2f}")
            print(f"  Lines: {details['pcode_lines']}")
            
            # 步骤 2: 获取反编译代码
            print("\n[*] Step 2: Getting decompiled code...")
            decompiled_code = get_function_decompiled_code(func_ea)
            if not decompiled_code:
                print("[!] Failed to get decompiled code, skipping...")
                # 手动重命名为 unknown_XXX 以跳过此函数
                unknown_name = f"unknown_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unknown_name)
                continue
            
            print(f"[✓] Got decompiled code ({len(decompiled_code)} bytes)")
            
            # 步骤 3: 使用 DeepSeek API 生成函数名
            print("[*] Step 3: Generating function name with DeepSeek...")
            new_name = generate_function_name_with_deepseek(decompiled_code, details['name'])
            
            if not new_name:
                print("[!] Failed to generate function name, skipping...")
                # 手动重命名为 unnamed_XXX 以跳过此函数
                unnamed_name = f"unnamed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unnamed_name)
                continue
            
            print(f"[✓] Suggested function name: {new_name}")
            
            # 步骤 4: 重命名函数及其引用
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
                # 手动重命名为 failed_XXX 以跳过此函数
                failed_name = f"failed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, failed_name)
        
        # 输出统计信息
        print(f"\n{'='*60}")
        print("Renaming Summary")
        print(f"{'='*60}")
        print(f"Total iterations: {iteration}")
        print(f"Successfully renamed: {len(renamed_functions)} functions")
        
        # 导出所有函数到 JSONL
        print(f"\n{'='*60}")
        print("Exporting Functions")
        print(f"{'='*60}")
        export_all_functions_to_jsonl(output_jsonl)
        
        # 保存重命名历史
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
    # 检查 API key
    if not DEEPSEEK_API_KEY:
        print("[!] Error: Please set DEEPSEEK_API_KEY environment variable")
        print("    Example: export DEEPSEEK_API_KEY='your-api-key-here'")
        sys.exit(1)
    
    # 二进制文件路径和输出路径
    binary_path = "/home/zzw/Desktop/binSleuth/binary/x86_64/O0/units-2.22/units"
    output_jsonl = "/home/zzw/Desktop/binSleuth/output/results/renamed_functions.jsonl"
    
    if not os.path.exists(binary_path):
        print(f"[!] Error: Binary file not found: {binary_path}")
        sys.exit(1)
    
    # 确保输出目录存在
    output_dir = os.path.dirname(output_jsonl)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    print("=" * 60)
    print("Binary Function Renaming Tool")
    print("Using DeepSeek API for intelligent naming")
    print("=" * 60)
    print(f"Binary: {binary_path}")
    print(f"Output: {output_jsonl}")
    print("=" * 60)
    
    process_all_functions(binary_path, output_jsonl)
    
    print("\n" + "=" * 60)
    print("Process completed")
    print("=" * 60)


if __name__ == "__main__":
    main()