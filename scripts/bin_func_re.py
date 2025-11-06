#!/usr/bin/env python3
import os
import sys
import json
from openai import OpenAI
import random
import argparse
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'anchor_selector'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'information_compressor'))

import idapro
import idc
import idaapi
import ida_funcs
import ida_lines
import ida_hexrays
from ida_hexrays import decompile, DecompilationFailure
from info_calc import generate_recovery_order, get_functions_in_text_like_seg, collect_import_funcs

try:
    from data_flow import DataFlowAnalyzer
except ImportError:
    print("[!] Warning: Could not import DataFlowAnalyzer from data_flow.py")
    DataFlowAnalyzer = None


DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "6e46dca4b5e3f103e5731110fde9e2021154637c7e16de31bb344d63de828ef1")
DEEPSEEK_BASE_URL = "https://uni-api.cstcloud.cn/v1"

MODEL_NAME = "deepseek-v3:671b"


def get_function_decompiled_code(func_ea, force_refresh=False):
    try:
        if force_refresh:
            pass
        
        cfunc = decompile(func_ea)
        if cfunc is None:
            print(f"[!] Failed to decompile function at {hex(func_ea)}")
            return None
        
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


def get_dataflow_context(func_ea, max_callee_depth=2, max_caller_depth=2):

    print(f"[*] Getting dataflow context for function at {hex(func_ea)}...")
    if DataFlowAnalyzer is None:
        return None
    try:
        analyzer = DataFlowAnalyzer(
            max_callee_depth=max_callee_depth,
            max_caller_depth=max_caller_depth
        )
        
        summary = analyzer.get_dataflow_summary(func_ea, var_names=None)
        
        if not summary:
            return None
        
        callee_funcs = [
            {'name': item['func_name'], 'depth': item['depth']}
            for item in summary if item['direction'] == 'callee'
        ]
        
        caller_funcs = [
            {'name': item['func_name'], 'depth': item['depth']}
            for item in summary if item['direction'] == 'caller'
        ]
        
        return {
            'callee_funcs': callee_funcs,
            'caller_funcs': caller_funcs
        }
        
    except Exception as e:
        print(f"[!] Error getting dataflow context: {e}")
        return None


def format_dataflow_context(dataflow_context):
    if not dataflow_context:
        return "No dataflow context available."
    
    lines = []
    
    callee_funcs = dataflow_context.get('callee_funcs', [])
    callee_funcs = [f for f in callee_funcs if f['depth'] > 0]
    
    if callee_funcs:
        lines.append("Functions called by this function (callee):")
        for func in callee_funcs:
            indent = '  ' * (func['depth'] - 1)
            lines.append(f"{indent}- {func['name']}")
    
    caller_funcs = dataflow_context.get('caller_funcs', [])
    if caller_funcs:
        if lines:
            lines.append("")
        lines.append("Functions that call this function (caller):")
        for func in caller_funcs:
            indent = '  ' * (abs(func['depth']) - 1)
            lines.append(f"{indent}- {func['name']}")
    
    return '\n'.join(lines) if lines else "No dataflow context available."


def format_variable_snippets(snippets_dict):
    if not snippets_dict:
        return "No variable code snippets available."
    
    lines = []
    
    for var_name, snippets in sorted(snippets_dict.items()):
        lines.append(f"\nVariable: {var_name}")
        lines.append("-" * 40)
        
        for idx, snippet in enumerate(snippets, 1):
            depth_indicator = "  " * abs(snippet.depth)
            direction = "→" if snippet.depth >= 0 else "←"
            
            # 格式化代码片段
            code_lines = snippet.code.split('\n')
            if len(code_lines) == 1:
                lines.append(f"{depth_indicator}{direction} [{snippet.func_name}] {snippet.code}")
            else:
                lines.append(f"{depth_indicator}{direction} [{snippet.func_name}]")
                for code_line in code_lines:
                    lines.append(f"{depth_indicator}  {code_line}")
    
    return '\n'.join(lines)


def generate_function_name_with_deepseek(decompiled_code, original_name, dataflow_context=None, variable_snippets=None, model=MODEL_NAME):
    client = OpenAI(
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL
    )
    
    context_section = ""
    if dataflow_context:
        context_str = format_dataflow_context(dataflow_context)
        context_section = f"""

Dataflow Context:
{context_str}
"""
    
    variable_section = ""
    if variable_snippets:
        var_snippet_str = format_variable_snippets(variable_snippets)
        variable_section = f"""

Variable Code Snippets (showing how variables are used across functions):
{var_snippet_str}
"""
    
    prompt = f"""You are an expert reverse engineer. Given the following decompiled function code{', its dataflow context' if dataflow_context else ''}{', and variable usage patterns' if variable_snippets else ''}, suggest a meaningful and descriptive function name that reflects its purpose.

Original function name: {original_name}
{context_section}{variable_section}
Decompiled code:
```c
{decompiled_code}
```

Requirements:
1. The name should be concise but descriptive (2-4 words)
2. Use snake_case format (e.g., parse_input_data)
3. Focus on WHAT the function does, not HOW
4. If the function is a wrapper or helper, indicate that (e.g., validate_helper)
5. Consider the dataflow context when naming (e.g., if it calls parse_* functions, it might be a parser)
6. Consider how variables flow through the function and related functions
7. Only output the function name, no explanation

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

        import re
        clean_name = re.sub(r'[^\w]', '_', new_name)
        clean_name = re.sub(r'^(\d)', r'_\1', clean_name) 
        
        if not clean_name or clean_name.strip('_') == '':
            print(f"[!] Invalid function name after cleaning: '{new_name}'")
            return False
        
        existing_ea = idc.get_name_ea_simple(clean_name)
        if existing_ea != idc.BADADDR and existing_ea != func_ea:
            clean_name = f"{clean_name}_{hex(func_ea)[2:]}"
            print(f"[*] Name conflict, using: {clean_name}")
        
        if not idc.set_name(func_ea, clean_name, idc.SN_CHECK):
            print(f"[!] Failed to rename function to {clean_name}")
            return False
        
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
        if verbose:
            print("[*] Step 1: Generating recovery order (Info Gain Strategy)...")
        recovery_order = generate_recovery_order(all_funcs)
        
        if not recovery_order:
            if verbose:
                print("[!] No functions to recover")
            return None
        
        for func_ea, score, details in recovery_order:
            if details["name"].startswith("sub_"):
                if verbose:
                    print(f"[✓] Selected function with highest score: {details['name']} (score: {score:.2f})")
                return (func_ea, score, details)
        
        if verbose:
            print("[✓] No more sub_ functions to rename")
        return None
        
    elif strategy == "random":
        if verbose:
            print("[*] Step 1: Random selection strategy...")
        
        sub_functions = []
        for func_ea in all_funcs:
            func_name = idc.get_func_name(func_ea)
            if func_name and func_name.startswith("sub_"):
                func_obj = ida_funcs.get_func(func_ea)
                if func_obj:
                    details = {
                        "ea": hex(func_ea),
                        "name": func_name,
                        "pcode_lines": 0  
                    }
                    sub_functions.append((func_ea, 0.0, details))
        
        if not sub_functions:
            if verbose:
                print("[✓] No more sub_ functions to rename")
            return None
        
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
            
            func_obj = ida_funcs.get_func(func_ea)
            if not func_obj:
                continue
            
            start_addr = func_obj.start_ea
            end_addr = func_obj.end_ea
            
            decompiled_code = get_function_decompiled_code(func_ea, force_refresh=True)
            
            if not decompiled_code:
                failed_count += 1
                continue
            
            func_data = {
                "func_name": func_name,
                "address": {
                    "start": hex(start_addr),
                    "end": hex(end_addr)
                },
                "code": decompiled_code
            }
            
            f.write(json.dumps(func_data, ensure_ascii=False) + '\n')
            exported_count += 1
    
    print(f"[✓] Exported {exported_count} functions")
    if failed_count > 0:
        print(f"[!] Failed to decompile {failed_count} functions")
    
    return exported_count


def find_binary_files(root_dir):
    binary_files = []
    
    skip_extensions = {'.py', '.txt', '.md', '.json', '.jsonl', '.log', 
                      '.c', '.cpp', '.h', '.hpp', '.s', '.asm',
                      '.i64', '.idb', '.id0', '.id1', '.id2', '.nam', '.til'}
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            file_path = os.path.join(root, file)
            
            if file.startswith('.'):
                continue
            
            _, ext = os.path.splitext(file)
            
            if ext.lower() in skip_extensions:
                continue
            
            if os.access(file_path, os.X_OK) or not ext:
                try:
                    with open(file_path, 'rb') as f:
                        magic = f.read(4)

                        if magic[:4] == b'\x7fELF' or magic[:2] == b'MZ':
                            binary_files.append(file_path)
                except:
                    pass
    
    return sorted(binary_files)


def get_relative_path(file_path, root_dir):
    return os.path.relpath(file_path, root_dir)


def get_model_short_name(model_name):
    short_name = model_name.split(':')[0]
    return short_name


def create_output_path(binary_path, binary_root, output_root, strategy='info_gain', model=MODEL_NAME, suffix='.jsonl'):
    rel_path = get_relative_path(binary_path, binary_root)
    
    model_short = get_model_short_name(model)
    
    base_path = os.path.join(output_root, rel_path)
    output_path = f"{base_path}_{strategy}_{model_short}{suffix}"
    
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    return output_path


def cleanup_ida_database(binary_path):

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
    db_opened = False
    
    try:
        # 1.为binary创建临时目录
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp(prefix="binSleuth_")
        temp_binary_path = os.path.join(temp_dir, os.path.basename(binary_path))
        shutil.copy2(binary_path, temp_binary_path)
        print(f"[*] Copied binary to temp dir: {temp_binary_path}")

        # 2.检测binary的架构，然后对binary_path进行strip -s操作，注意不同架构strip命令不同
        import subprocess

        def detect_architecture(binary_path):
            """
            使用 file 命令检测二进制文件的架构
            返回: 'x86_64', 'x86_32', 'arm_32', 'mips_32', 或 None
            """
            try:
                result = subprocess.run(['file', binary_path], 
                                    capture_output=True, text=True, timeout=5)
                output = result.stdout.lower()
                
                if 'x86-64' in output or 'x86_64' in output:
                    return 'x86_64'
                elif '80386' in output or 'i386' in output or 'x86' in output:
                    return 'x86_32'
                elif 'arm' in output and '32-bit' in output:
                    return 'arm_32'
                elif 'mips' in output and '32-bit' in output:
                    return 'mips_32'
                else:
                    return None
            except Exception as e:
                print(f"  ! Warning: Failed to detect architecture: {e}")
                return None

        arch = detect_architecture(temp_binary_path)
        print(f"[*] Detected architecture: {arch}")

        strip_cmd = None
        if arch == 'x86_64' or arch == 'x86_32':
            strip_cmd = ['strip', '-s', temp_binary_path]
        elif arch == 'arm_32':
            strip_cmd = ['arm-linux-gnueabi-strip', '-s', temp_binary_path]
        elif arch == 'mips_32':
            strip_cmd = ['mips-linux-gnu-strip', '-s', temp_binary_path]
        else:
            print("[!] Unknown architecture, skipping strip.")
        
        if strip_cmd:
            try:
                subprocess.check_call(strip_cmd)
                print(f"[*] Stripped binary: {' '.join(strip_cmd)}")
            except Exception as e:
                print(f"[!] Strip failed: {e}")

        print(f"[*] Opening database: {binary_path}")
        idapro.open_database(temp_binary_path, run_auto_analysis=True)
        db_opened = True
        
        iteration = 0
        max_iterations = 1000
        renamed_functions = []
        collect_import_funcs()
        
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
            
            if iteration == 1 or iteration % 10 == 0:
                print(f"[*] Iteration {iteration}: {sub_count} sub_ functions remaining")
            
            target_func = select_target_function(all_funcs, strategy, verbose=False)
            
            if not target_func:
                break
            
            func_ea, score, details = target_func
            
            decompiled_code = get_function_decompiled_code(func_ea)
            if not decompiled_code:
                print(f"[!] Failed to decompile {details['name']}")
                unknown_name = f"unknown_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unknown_name)
                continue
            
            dataflow_context = None
            if DataFlowAnalyzer is not None:
                try:
                    dataflow_context = get_dataflow_context(func_ea, max_callee_depth=2, max_caller_depth=2)
                    if dataflow_context:
                        print(f"[*] Dataflow context: {len(dataflow_context.get('callee_funcs', []))} callees, "
                              f"{len(dataflow_context.get('caller_funcs', []))} callers")
                except Exception as e:
                    print(f"[!] Failed to get dataflow context: {e}")
            
            variable_snippets = None
            if DataFlowAnalyzer is not None:
                try:
                    analyzer = DataFlowAnalyzer(max_callee_depth=2, max_caller_depth=2)
                    variable_snippets = analyzer.collect_variable_code_snippets(func_ea, var_names=None)
                    
                    if variable_snippets:
                        total_snippets = sum(len(snippets) for snippets in variable_snippets.values())
                        print(f"[*] Collected {len(variable_snippets)} variables with {total_snippets} code snippets")
                    else:
                        print("[*] No variable snippets collected (function may not have cross-function variable flow)")
                        
                except Exception as e:
                    print(f"[!] Failed to collect variable snippets: {e}")
                    import traceback
                    traceback.print_exc()
            
            new_name = generate_function_name_with_deepseek(
                decompiled_code, 
                details['name'], 
                dataflow_context=dataflow_context,
                variable_snippets=variable_snippets,
                model=model
            )
            
            if not new_name:
                print(f"[!] Failed to generate name for {details['name']}")
                unnamed_name = f"unnamed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unnamed_name)
                continue
            
            print(f"[*] Renaming {details['name']} -> {new_name}")
            
            success = rename_function_and_references(func_ea, new_name)
            
            if success:
                renamed_functions.append({
                    'iteration': iteration,
                    'old_name': details['name'],
                    'new_name': new_name,
                    'address': details['ea'],
                    'score': score,
                    'model': model,
                    'dataflow_context': dataflow_context,
                    'variable_count': len(variable_snippets) if variable_snippets else 0
                })
                print(f"[✓] Successfully renamed to {new_name}")
            else:
                print(f"[!] Failed to rename {details['name']}")
        
        print(f"[✓] Renamed {len(renamed_functions)} functions in {iteration} iterations")
        
        idaapi.auto_wait()
        
        export_all_functions_to_jsonl(output_jsonl)
        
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
        
        try:
            cleanup_ida_database(binary_path)
        except Exception as e:
            print(f"[!] Error during cleanup: {e}")
        # 清理临时目录
        try:
            shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"[!] Failed to remove temp dir: {e}")


def process_batch(binary_root, output_root, strategy="info_gain", model=MODEL_NAME):

    print(f"[*] Scanning for binary files in: {binary_root}")
    binary_files = find_binary_files(binary_root)
    
    if not binary_files:
        print("[!] No binary files found!")
        return
    
    print(f"[*] Found {len(binary_files)} binary files")
    print(f"[*] Strategy: {strategy}")
    print(f"[*] Model: {model}")
    
    total = len(binary_files)
    success_count = 0
    failed_count = 0
    
    for idx, binary_path in enumerate(binary_files, 1):
        rel_path = get_relative_path(binary_path, binary_root)
        print(f"\n{'='*60}")
        print(f"[{idx}/{total}] Processing: {rel_path}")
        print(f"{'='*60}")
        
        output_jsonl = create_output_path(binary_path, binary_root, output_root, strategy, model, '.jsonl')
        
        success = process_all_functions(binary_path, output_jsonl, strategy, model)
        
        if success:
            success_count += 1
            print(f"[✓] Successfully processed: {rel_path}")
        else:
            failed_count += 1
            print(f"[!] Failed to process: {rel_path}")
    
    print(f"\n{'='*60}")
    print("Batch Processing Summary")
    print(f"{'='*60}")
    print(f"Total files:      {total}")
    print(f"Successfully:     {success_count}")
    print(f"Failed:           {failed_count}")
    print(f"Output directory: {output_root}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="二进制函数重命名工具 - 支持批量处理",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '-i', '--input',
        required=True,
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
    
    if not os.path.exists(args.input):
        print(f"[!] Error: Directory not found: {args.input}")
        sys.exit(1)
    
    os.makedirs(args.output, exist_ok=True)
    
    print("=" * 60)
    print(f"Binary Root: {args.input}")
    print(f"Output Root: {args.output}")
    print(f"Strategy:    {args.strategy}")
    print(f"Model:       {MODEL_NAME}")
    print("=" * 60)
    
    process_batch(args.input, args.output, args.strategy, MODEL_NAME)
    
    print("\n" + "=" * 60)
    print("[✓] Batch processing completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
