#!/usr/bin/env python3
import os
import sys
import json
from openai import OpenAI
import random
import argparse
from pathlib import Path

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

# 🔧 模型配置（手动修改此处即可更换模型）
MODEL_NAME = "deepseek-v3:671b"  # 可选: "deepseek-chat", "gpt-4", "claude-3" 等


def get_function_decompiled_code(func_ea, force_refresh=False):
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


def generate_function_name_with_deepseek(decompiled_code, original_name, model=MODEL_NAME):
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
            model=model,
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

    try:
        # 清理函数名：移除非法字符
        # IDA 函数名只能包含字母、数字、下划线
        import re
        clean_name = re.sub(r'[^\w]', '_', new_name)
        clean_name = re.sub(r'^(\d)', r'_\1', clean_name)  # 不能以数字开头
        
        # 如果清理后的名称为空或只有下划线，使用原始名称
        if not clean_name or clean_name.strip('_') == '':
            print(f"[!] Invalid function name after cleaning: '{new_name}'")
            return False
        
        # 检查名称是否已存在
        existing_ea = idc.get_name_ea_simple(clean_name)
        if existing_ea != idc.BADADDR and existing_ea != func_ea:
            # 名称冲突，添加地址后缀
            clean_name = f"{clean_name}_{hex(func_ea)[2:]}"
            print(f"[*] Name conflict, using: {clean_name}")
        
        # 重命名函数
        if not idc.set_name(func_ea, clean_name, idc.SN_CHECK):
            print(f"[!] Failed to rename function to {clean_name}")
            return False
        
        # 🔑 关键修复：标记函数为需要重新反编译
        try:
            cfunc = ida_hexrays.decompile(func_ea)
            if cfunc:
                ida_hexrays.mark_cfunc_dirty(func_ea)
        except:
            pass
        
        return True
        
    except Exception as e:
        print(f"[!] Error renaming function: {e}")
        return False


def select_target_function(all_funcs, strategy="info_gain", verbose=True):
    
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
    count = 0
    for func_ea in all_funcs:
        func_name = idc.get_func_name(func_ea)
        if func_name and func_name.startswith('sub_'):
            count += 1
    return count


def export_all_functions_to_jsonl(output_file):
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


def find_binary_files(root_dir):
    binary_files = []
    
    # 常见的二进制文件扩展名（可以根据需要调整）
    # 无扩展名或常见的可执行文件
    skip_extensions = {'.py', '.txt', '.md', '.json', '.jsonl', '.log', 
                      '.c', '.cpp', '.h', '.hpp', '.s', '.asm',
                      '.i64', '.idb', '.id0', '.id1', '.id2', '.nam', '.til'}
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            file_path = os.path.join(root, file)
            
            # 跳过隐藏文件
            if file.startswith('.'):
                continue
            
            # 获取文件扩展名
            _, ext = os.path.splitext(file)
            
            # 跳过已知的非二进制文件
            if ext.lower() in skip_extensions:
                continue
            
            # 检查是否是二进制文件（简单判断：可执行权限或无扩展名）
            if os.access(file_path, os.X_OK) or not ext:
                # 进一步验证是否是 ELF 文件
                try:
                    with open(file_path, 'rb') as f:
                        magic = f.read(4)
                        # ELF magic: 7f 45 4c 46
                        # PE magic: 4d 5a (MZ)
                        if magic[:4] == b'\x7fELF' or magic[:2] == b'MZ':
                            binary_files.append(file_path)
                except:
                    pass
    
    return sorted(binary_files)


def get_relative_path(file_path, root_dir):
    return os.path.relpath(file_path, root_dir)


def get_model_short_name(model_name):
    # 移除端口号或版本后缀（:671b）
    short_name = model_name.split(':')[0]
    return short_name


def create_output_path(binary_path, binary_root, output_root, strategy='info_gain', model=MODEL_NAME, suffix='.jsonl'):
    # 获取相对路径
    rel_path = get_relative_path(binary_path, binary_root)
    
    # 获取模型简短名称
    model_short = get_model_short_name(model)
    
    # 构建输出路径，格式: units_info_gain_deepseek-v3.jsonl
    base_path = os.path.join(output_root, rel_path)
    output_path = f"{base_path}_{strategy}_{model_short}{suffix}"
    
    # 创建输出目录
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    return output_path


def cleanup_ida_database(binary_path):
    """
    删除 IDA 生成的数据库文件
    
    Args:
        binary_path: 二进制文件路径
    """
    # IDA 可能生成的数据库文件扩展名
    db_extensions = ['.i64', '.idb', '.id0', '.id1', '.id2', '.nam', '.til']
    
    deleted_files = []
    for ext in db_extensions:
        db_file = binary_path + ext
        if os.path.exists(db_file):
            try:
                os.remove(db_file)
                deleted_files.append(os.path.basename(db_file))
            except Exception as e:
                print(f"Failed to delete {db_file}: {e}")
    
    if deleted_files:
        print(f"Cleaned up: {', '.join(deleted_files)}")


def process_all_functions(binary_path, output_jsonl, strategy="info_gain", model=MODEL_NAME):
    """
    处理所有函数（支持不同恢复策略）
    
    Args:
        binary_path: 二进制文件路径
        output_jsonl: 输出JSONL文件路径
        strategy: 恢复策略 ("info_gain" 或 "random")
        model: 使用的模型名称
    """
    db_opened = False
    
    try:
        print(f"[*] Opening database: {binary_path}")
        idapro.open_database(binary_path, run_auto_analysis=True)
        db_opened = True
        
        iteration = 0
        max_iterations = 1000
        renamed_functions = []
        collect_import_funcs()
        
        # 获取初始统计
        all_funcs = get_functions_in_text_like_seg()
        initial_sub_count = count_sub_functions(all_funcs)
        print(f"[*] Initial sub_ functions: {initial_sub_count}")
        print(f"[*] Using model: {model}")
        
        while iteration < max_iterations:
            iteration += 1
            
            all_funcs = get_functions_in_text_like_seg()
            sub_count = count_sub_functions(all_funcs)
            
            if sub_count == 0:
                print("[✓] All functions have been renamed!")
                break
            
            # 显示进度（每10次迭代或第一次）
            if iteration == 1 or iteration % 10 == 0:
                print(f"[*] Iteration {iteration}: {sub_count} sub_ functions remaining")
            
            # 使用策略选择目标函数
            target_func = select_target_function(all_funcs, strategy, verbose=False)
            
            if not target_func:
                break
            
            func_ea, score, details = target_func
            
            # 获取反编译代码
            decompiled_code = get_function_decompiled_code(func_ea)
            if not decompiled_code:
                print(f"[!] Failed to decompile {details['name']}")
                unknown_name = f"unknown_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unknown_name)
                continue
            
            # 使用指定模型生成函数名
            new_name = generate_function_name_with_deepseek(decompiled_code, details['name'], model)
            
            if not new_name:
                print(f"[!] Failed to generate name for {details['name']}")
                unnamed_name = f"unnamed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unnamed_name)
                continue
            
            # 重命名函数
            print(f"[*] Renaming {details['name']} -> {new_name}")
            
            success = rename_function_and_references(func_ea, new_name)
            
            if success:
                renamed_functions.append({
                    'iteration': iteration,
                    'old_name': details['name'],
                    'new_name': new_name,
                    'address': details['ea'],
                    'score': score,
                    'model': model  # 记录使用的模型
                })
                print(f"[✓] Successfully renamed to {new_name}")
            else:
                print(f"[!] Failed to rename {details['name']}")
        
        print(f"[✓] Renamed {len(renamed_functions)} functions in {iteration} iterations")
        
        # 等待自动分析完成
        idaapi.auto_wait()
        
        # 导出所有函数
        export_all_functions_to_jsonl(output_jsonl)
        
        # 保存历史（history文件名也包含策略和模型）
        history_file = output_jsonl.replace('.jsonl', '_history.json')
        with open(history_file, 'w', encoding='utf-8') as f:
            json.dump(renamed_functions, f, indent=4, ensure_ascii=False)
        
        return True
        
    except Exception as e:
        print(f"[!] Error processing {binary_path}: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
        
    finally:
        if db_opened:
            idapro.close_database()
        
        # 🗑️ 自动清理 IDA 数据库文件
        try:
            cleanup_ida_database(binary_path)
        except Exception as e:
            print(f"[!] Error during cleanup: {e}")


def process_batch(binary_root, output_root, strategy="info_gain", model=MODEL_NAME):
    """
    批量处理二进制文件
    
    Args:
        binary_root: 二进制文件根目录
        output_root: 输出根目录
        strategy: 恢复策略
        model: 使用的模型名称
    """
    # 查找所有二进制文件
    print(f"[*] Scanning for binary files in: {binary_root}")
    binary_files = find_binary_files(binary_root)
    
    if not binary_files:
        print("[!] No binary files found!")
        return
    
    print(f"[*] Found {len(binary_files)} binary files")
    print(f"[*] Strategy: {strategy}")
    print(f"[*] Model: {model}")
    
    # 统计信息
    total = len(binary_files)
    success_count = 0
    failed_count = 0
    
    # 处理每个二进制文件
    for idx, binary_path in enumerate(binary_files, 1):
        rel_path = get_relative_path(binary_path, binary_root)
        print(f"\n{'='*60}")
        print(f"[{idx}/{total}] Processing: {rel_path}")
        print(f"{'='*60}")
        
        # 创建输出路径（包含策略和模型名称）
        output_jsonl = create_output_path(binary_path, binary_root, output_root, strategy, model, '.jsonl')
        
        # 处理二进制文件
        success = process_all_functions(binary_path, output_jsonl, strategy, model)
        
        if success:
            success_count += 1
            print(f"[✓] Successfully processed: {rel_path}")
        else:
            failed_count += 1
            print(f"[!] Failed to process: {rel_path}")
    
    # 输出总结
    print(f"\n{'='*60}")
    print("Batch Processing Summary")
    print(f"{'='*60}")
    print(f"Total files:      {total}")
    print(f"Successfully:     {success_count}")
    print(f"Failed:           {failed_count}")
    print(f"Output directory: {output_root}")
    print(f"{'='*60}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="二进制函数重命名工具 - 支持批量处理",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        'binary_path',
        type=str,
        help="二进制文件根目录（将递归查找所有二进制文件）"
    )
    
    parser.add_argument(
        '-o', '--output',
        type=str,
        required=True,
        help="输出根目录（将保持与输入相同的目录结构）"
    )
    
    parser.add_argument(
        '-s', '--strategy',
        type=str,
        choices=['info_gain', 'random'],
        default='info_gain',
        help="函数选择策略（默认: info_gain）"
    )
    
    args = parser.parse_args()
    
    # 验证输入目录存在
    if not os.path.exists(args.binary_path):
        print(f"[!] Error: Directory not found: {args.binary_path}")
        sys.exit(1)
    
    if not os.path.isdir(args.binary_path):
        print(f"[!] Error: Not a directory: {args.binary_path}")
        sys.exit(1)
    
    # 创建输出目录
    os.makedirs(args.output, exist_ok=True)
    
    print("=" * 60)
    print(f"Binary Root: {args.binary_path}")
    print(f"Output Root: {args.output}")
    print(f"Strategy:    {args.strategy}")
    print(f"Model:       {MODEL_NAME}")
    print("=" * 60)
    
    # 批量处理
    process_batch(args.binary_path, args.output, args.strategy, MODEL_NAME)
    
    print("\n" + "=" * 60)
    print("[✓] Batch processing completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
