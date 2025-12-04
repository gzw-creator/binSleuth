#!/usr/bin/env python3
import os
import sys
import json
import random
import argparse
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'anchor_selector'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'information_compressor'))
sys.path.append(os.path.join(os.path.dirname(__file__), "llm_config"))

import idapro
import idc
import idaapi
import ida_funcs
import ida_lines
import ida_hexrays
from ida_hexrays import decompile, DecompilationFailure
from info_calc import generate_recovery_order, get_functions_in_text_like_seg, collect_import_funcs
from llm_client import LLMClient

try:
    from data_flow import DataFlowAnalyzer
except ImportError:
    DataFlowAnalyzer = None


MODEL_NAME = "deepseek-v3:671b"


def get_function_decompiled_code(func_ea, force_refresh=False):
    try:
        if force_refresh:
            pass
        
        cfunc = decompile(func_ea)
        if cfunc is None:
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
        return None
    except Exception as e:
        return None


def get_dataflow_context(func_ea, max_callee_depth=2, max_caller_depth=2):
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
        return None


def format_dataflow_context(dataflow_context):
    if not dataflow_context:
        return "No dataflow context available."
    
    lines = []
    
    callee_funcs = dataflow_context.get('callee_funcs', [])
    # 过滤掉 depth > 0 且名称不以 "sub_" 开头的函数
    callee_funcs = [f for f in callee_funcs if f['depth'] > 0 and not f['name'].startswith('sub_')]
    
    
    if callee_funcs:
        lines.append("Functions called by this function (callee):")
        for func in callee_funcs:
            indent = '  ' * (func['depth'] - 1)
            lines.append(f"{indent}- {func['name']}")
    
    caller_funcs = dataflow_context.get('caller_funcs', [])
    # 过滤掉名称以 "sub_" 开头的函数
    caller_funcs = [f for f in caller_funcs if not f['name'].startswith('sub_')]
    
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


def rename_function_and_references(func_ea, new_name):
    try:
        import re
        clean_name = re.sub(r'[^\w]', '_', new_name)
        clean_name = re.sub(r'^(\d)', r'_\1', clean_name) 
        
        if not clean_name or clean_name.strip('_') == '':
            return False
        
        existing_ea = idc.get_name_ea_simple(clean_name)
        if existing_ea != idc.BADADDR and existing_ea != func_ea:
            clean_name = f"{clean_name}_{hex(func_ea)[2:]}"
        
        if not idc.set_name(func_ea, clean_name, idc.SN_CHECK):
            return False
        
        try:
            cfunc = ida_hexrays.decompile(func_ea)
            if cfunc:
                ida_hexrays.mark_cfunc_dirty(func_ea)
        except:
            pass
        
        return True
        
    except Exception as e:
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
                    'ea': hex(func_ea),
                    'name': func_name,
                    'pcode_lines': 0,
                    'total_score': 0,
                    'identifiability':0,
                    'dependency_penalty': 0,
                    'propagation_value': 0,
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
    
    print(f"  Exported {exported_count} functions")
    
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
    if os.path.isdir(root_dir):
        return os.path.relpath(file_path, root_dir)
    else:
        # root_dir 是文件路径，提取 /binary 与文件名之间的部分
        abs_path = os.path.abspath(file_path)
        
        # 查找 'binary' 在路径中的位置
        path_parts = Path(abs_path).parts
        try:
            binary_idx = path_parts.index('binary')
            # 获取 binary 之后到文件名之前的部分
            relative_parts = path_parts[binary_idx + 1:]
            return os.path.join(*relative_parts)
        except (ValueError, IndexError):
            # 如果找不到 'binary'，返回文件名
            return os.path.basename(file_path)


def get_model_short_name(model_name):
    short_name = model_name.split(':')[0]
    return short_name


def create_output_path(binary_path, binary_root, output_root, strategy='info_gain', model=MODEL_NAME, use_context=True, suffix='.jsonl'):
    rel_path = get_relative_path(binary_path, binary_root)
    
    model_short = get_model_short_name(model)
    
    # 添加 context 标识
    context_suffix = '_ctx' if use_context else '_no_ctx'
    
    base_path = os.path.join(output_root, rel_path)
    output_path = f"{base_path}_{strategy}_{model_short}{context_suffix}{suffix}"
    
    output_dir = os.path.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    return output_path


def cleanup_ida_database(binary_path):
    db_extensions = ['.i64', '.idb', '.id0', '.id1', '.id2', '.nam', '.til']
    
    for ext in db_extensions:
        db_file = binary_path + ext
        if os.path.exists(db_file):
            try:
                os.remove(db_file)
            except:
                pass


def process_all_functions(binary_path, output_jsonl, strategy="info_gain", model=MODEL_NAME, use_context=True):
    db_opened = False
    
    try:
        # 1.为binary创建临时目录
        import tempfile
        import shutil

        temp_dir = tempfile.mkdtemp(prefix="binSleuth_")
        temp_binary_path = os.path.join(temp_dir, os.path.basename(binary_path))
        shutil.copy2(binary_path, temp_binary_path)

        # 2.检测binary的架构，然后对binary_path进行strip -s操作，注意不同架构strip命令不同
        import subprocess

        def detect_architecture(binary_path):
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
            except:
                return None

        arch = detect_architecture(temp_binary_path)

        strip_cmd = None
        if arch == 'x86_64' or arch == 'x86_32':
            strip_cmd = ['strip', '-s', temp_binary_path]
        elif arch == 'arm_32':
            strip_cmd = ['arm-linux-gnueabi-strip', '-s', temp_binary_path]
        elif arch == 'mips_32':
            strip_cmd = ['mips-linux-gnu-strip', '-s', temp_binary_path]
        
        if strip_cmd:
            try:
                subprocess.check_call(strip_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except:
                pass

        idapro.open_database(temp_binary_path, run_auto_analysis=True)
        db_opened = True
        
        iteration = 0
        max_iterations = 1000
        renamed_functions = []
        collect_import_funcs()
        
        # 初始化 LLM 客户端
        llm_client = LLMClient(model=model)
        
        # 准备输出文件路径
        history_file = output_jsonl.replace('.jsonl', '_history.json')
        
        # 创建输出文件，如果文件存在则清空
        with open(history_file, 'w', encoding='utf-8') as f:
            f.write('[\n')  # JSON 数组开始
        
        first_entry = True  # 标记是否是第一个条目（用于处理 JSON 逗号）
        
        while iteration < max_iterations:
            iteration += 1
            
            all_funcs = get_functions_in_text_like_seg()
            sub_count = len(all_funcs)
            
            if sub_count == 0:
                break
            
            if iteration % 10 == 0:
                print(f"  Progress: {iteration} iterations, {sub_count} remaining")
            
            target_func = select_target_function(all_funcs, strategy, verbose=False)
            
            if not target_func:
                break
            
            func_ea, score, details = target_func
            
            decompiled_code = get_function_decompiled_code(func_ea)
            if not decompiled_code:
                unknown_name = f"unknown_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unknown_name)
                continue
            
            dataflow_context = None
            variable_snippets = None
            
            # 只有在 use_context=True 时才构建上下文
            if use_context and DataFlowAnalyzer is not None:
                try:
                    dataflow_context = get_dataflow_context(func_ea, max_callee_depth=2, max_caller_depth=2)
                except:
                    pass
                
                try:
                    analyzer = DataFlowAnalyzer(max_callee_depth=2, max_caller_depth=2)
                    variable_snippets = analyzer.collect_variable_code_snippets(func_ea, var_names=None)
                except:
                    pass
            
            # 使用 LLM 客户端生成函数名
            new_name = llm_client.generate_function_name(
                decompiled_code, 
                details['name'], 
                dataflow_context=dataflow_context,
                variable_snippets=variable_snippets
            )
            
            if not new_name:
                unnamed_name = f"unnamed_{hex(func_ea)[2:]}"
                rename_function_and_references(func_ea, unnamed_name)
                continue
            
            success = rename_function_and_references(func_ea, new_name)
            
            if success:
                # 打印重命名信息和过滤后的调用关系
                context_info = ""
                if dataflow_context:
                    callee_funcs = [f for f in dataflow_context.get('callee_funcs', []) 
                                   if f['depth'] > 0 and not f['name'].startswith('sub_')]
                    caller_funcs = [f for f in dataflow_context.get('caller_funcs', [])
                                   if not f['name'].startswith('sub_')]
                    
                    if callee_funcs or caller_funcs:
                        context_info = f" | Callees: {[f['name'] for f in callee_funcs[:3]]} | Callers: {[f['name'] for f in caller_funcs[:3]]}"
                
                print(f"  [{iteration}] {details['name']} -> {new_name}{context_info}")
                
                # 构建函数重命名记录
                func_obj = ida_funcs.get_func(func_ea)
                func_record = {
                    'iteration': iteration,
                    'old_name': details['name'],
                    'new_name': new_name,
                    'address': {
                        'start': details['ea'],
                        'end': hex(func_obj.end_ea) if func_obj else None
                    },
                    'score': score,
                    'model': model,
                    'decompiled_code': decompiled_code,
                    'dataflow_context': dataflow_context,
                    'variable_count': len(variable_snippets) if variable_snippets else 0
                }
                
                # 立即追加到文件
                with open(history_file, 'a', encoding='utf-8') as f:
                    if not first_entry:
                        f.write(',\n')  # 添加 JSON 数组分隔符
                    else:
                        first_entry = False
                    
                    json.dump(func_record, f, indent=4, ensure_ascii=False)
                
                renamed_functions.append(func_record)
        
        # 关闭 JSON 数组
        with open(history_file, 'a', encoding='utf-8') as f:
            f.write('\n]')
        
        print(f"  Renamed {len(renamed_functions)} functions in {iteration} iterations")
        
        idaapi.auto_wait()
        
        print(f"  Saved history to: {history_file}")
        
        return True
        
    except Exception as e:
        print(f"  Error: {str(e)}")
        return False
        
    finally:
        if db_opened:
            idapro.close_database()
        
        try:
            cleanup_ida_database(binary_path)
        except:
            pass
        # 清理临时目录
        try:
            shutil.rmtree(temp_dir)
        except:
            pass


def process_batch(binary_root, output_root, strategy="info_gain", model=MODEL_NAME, use_context=True):
    # 判断输入是文件还是目录
    if os.path.isfile(binary_root):
        binary_files = [binary_root]
    elif os.path.isdir(binary_root):
        binary_files = find_binary_files(binary_root)
    else:
        print(f"[!] Error: Path not found: {binary_root}")
        return
    
    if not binary_files:
        print("[!] No binary files found!")
        return
    
    print(f"[*] Found {len(binary_files)} binary file(s)")
    print(f"[*] Strategy: {strategy} | Model: {model} | Use Context: {use_context}")
    
    total = len(binary_files)
    success_count = 0
    
    for idx, binary_path in enumerate(binary_files, 1):
        rel_path = get_relative_path(binary_path, binary_root)
        print(f"\n[{idx}/{total}] Processing: {rel_path}")
        
        output_jsonl = create_output_path(binary_path, binary_root, output_root, strategy, model, use_context, '.jsonl')
        
        success = process_all_functions(binary_path, output_jsonl, strategy, model, use_context)
        
        if success:
            success_count += 1
            print(f"  ✓ Completed")
        else:
            print(f"  ✗ Failed")
    
    print(f"\n{'='*60}")
    print(f"Batch Complete: {success_count}/{total} successful")
    print(f"Output: {output_root}")
    print(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(
        description="二进制函数重命名工具 - 支持批量处理和单文件处理",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '-i', '--input',
        required=True,
        type=str,
        help="二进制文件路径或根目录（目录将递归查找所有二进制文件）"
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
    
    parser.add_argument(
        '--use-context',
        action='store_true',
        default=False,
        help="是否使用上下文构建方法（dataflow context 和 variable snippets）"
    )
    
    args = parser.parse_args()
    
    if not os.path.exists(args.input):
        print(f"[!] Error: Path not found: {args.input}")
        sys.exit(1)
    
    os.makedirs(args.output, exist_ok=True)
    
    print("=" * 60)
    print(f"Binary Input: {args.input}")
    print(f"Output Root:  {args.output}")
    print(f"Strategy:     {args.strategy}")
    print(f"Model:        {MODEL_NAME}")
    print(f"Use Context:  {args.use_context}")
    print("=" * 60)
    
    process_batch(args.input, args.output, args.strategy, MODEL_NAME, args.use_context)

if __name__ == "__main__":
    main()
